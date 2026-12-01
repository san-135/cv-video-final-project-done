"""Часть 1: реализуйте функции для мяча, бросков и обучения модели.

Начните с track_ball и find_candidates, затем перейдите к обучению.
Загрузка данных, сохранение весов, оценка и видео уже готовы.
"""
import copy
import numpy as np
import torch
from torch import nn


class FrameBaseline(nn.Module):
    """Готовый пример: модель исхода по последнему кадру окна."""

    def __init__(self):
        """Создать небольшую сеть: 70 признаков → 32 числа → один logit."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(70, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, features):
        """Преобразовать тензор [пачка, время, 70] в logits [пачка]."""
        last_frame = features[:, -1]
        return self.net(last_frame).squeeze(-1)



class TemporalOutcomeModel(nn.Module):
    """Модели исхода броска: last, mean и GRU."""

    def __init__(self, kind="gru"):
        super().__init__()

        if kind not in ("last", "mean", "gru"):
            raise ValueError(f"Unknown model: {kind}")

        self.kind = kind

        if kind in ("last", "mean"):
            self.net = nn.Sequential(
                nn.Linear(70, 32),
                nn.ReLU(),
                nn.Linear(32, 1)
            )

        else:
            self.projection = nn.Sequential(
                nn.Linear(70, 32),
                nn.ReLU()
            )

            self.gru = nn.GRU(
                input_size=32,
                hidden_size=32,
                num_layers=1,
                batch_first=True
            )

            self.head = nn.Linear(32, 1)

    def forward(self, features):

        if self.kind == "last":
            x = features[:, -1, :]
            return self.net(x).squeeze(-1)

        if self.kind == "mean":
            x = features.mean(dim=1)
            return self.net(x).squeeze(-1)

        x = self.projection(features)

        sequence, hidden = self.gru(x)

        x = hidden[-1]

        return self.head(x).squeeze(-1)




def build_training_windows(features, time_s, attempts, length):
    """Формирование окон с известными исходами бросков."""

    features = np.asarray(features, dtype=np.float32)
    time_s = np.asarray(time_s, dtype=float)

    windows = []
    labels = []

    known_attempts = [
        attempt for attempt in attempts
        if attempt["outcome"] in ("made", "missed")
    ]

    for end in range(length - 1, len(features), 2):

        current_time = time_s[end]

        for attempt in known_attempts:
            reference = float(attempt["reference_time_s"])

            if reference + 0.8 <= current_time <= reference + 1.8:

                start = end - length + 1

                window = features[start:end + 1]

                label = float(
                    attempt["outcome"] == "made"
                )

                windows.append(window.copy())
                labels.append(label)

                break

    if not windows:
        return (
            np.empty(
                (0, length, features.shape[1]),
                dtype=np.float32
            ),
            np.empty((0,), dtype=np.float32)
        )

    X = np.stack(windows).astype(np.float32)
    y = np.asarray(labels, dtype=np.float32)

    return X, y




def train_model(model, train_data, validation_data, config):
    """Обучение на CPU с выбором весов по validation Brier."""

    seed = int(config["seed"])
    epochs = int(config["epochs"])
    lr = float(config["lr"])

    batch_size = int(config.get("batch_size", 64))
    patience = int(config.get("patience", 20))

    torch.manual_seed(seed)
    np.random.seed(seed)

    model = model.to("cpu")

    tx, ty = train_data
    vx, vy = validation_data

    tx = torch.as_tensor(tx, dtype=torch.float32)
    ty = torch.as_tensor(ty, dtype=torch.float32)

    vx = torch.as_tensor(vx, dtype=torch.float32)
    vy = torch.as_tensor(vy, dtype=torch.float32)

    if len(tx) == 0 or len(vx) == 0:
        raise ValueError("Empty training or validation data")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=0.01
    )

    criterion = nn.BCEWithLogitsLoss()

    generator = torch.Generator()
    generator.manual_seed(seed)

    curve = []

    best_brier = float("inf")
    best_epoch = 0

    best_state = copy.deepcopy(model.state_dict())

    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):

        # Обучение.
        model.train()

        permutation = torch.randperm(
            len(tx), generator=generator
        )

        total_loss = 0.0

        for start in range(0, len(tx), batch_size):

            indices = permutation[start:start + batch_size]

            xb = tx[indices]
            yb = ty[indices]

            optimizer.zero_grad()

            logits = model(xb)

            loss = criterion(logits, yb)

            loss.backward()

            optimizer.step()

            total_loss += loss.item() * len(indices)

        train_loss = total_loss / len(tx)

   
        model.eval()

        with torch.no_grad():

            logits = model(vx)

            probabilities = torch.sigmoid(logits)

            validation_brier = (
                (probabilities - vy)**2
            ).mean().item()

        curve.append({
            "epoch": epoch,
            "train_loss": float(train_loss),
            "validation_brier": float(validation_brier)
        })


        if validation_brier < best_brier:

            best_brier = validation_brier
            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

            epochs_without_improvement = 0

        else:
            epochs_without_improvement += 1


        if epochs_without_improvement >= patience:
            break


    model.load_state_dict(best_state)
    model.eval()

    return {
        "curve": curve,
        "best_epoch": best_epoch
    }


def track_ball(detections,
    rim,
    *,
    measurement_std=8.0,
    acceleration_std=3000.0,
    gate=16.0,
    max_gap_s=0.3):
    """Причинное сопровождение мяча фильтром Калмана."""


    H = np.array([
        [1., 0., 0., 0.],
        [0., 1., 0., 0.]
    ])

    R = np.eye(2) * measurement_std**2
    I = np.eye(4)

    state = None
    P = None
    previous_time = None
    last_observed_time = None

    tracks = []

    for frame, time_s, objects in detections:
        time_s = float(time_s)
        observed = False

        dt = (
            time_s - previous_time
            if previous_time is not None
            else 0.0
        )
        previous_time = time_s


        measurements = []

        for obj in objects:
            if obj["class_name"] != "ball":
                continue

            box = np.asarray(obj["box"], dtype=float)
            confidence = float(obj["confidence"])

            if not np.all(np.isfinite(box)):
                continue

            if not np.isfinite(confidence):
                continue

            center = np.array([
                (box[0] + box[2]) / 2,
                (box[1] + box[3]) / 2
            ])

            measurements.append((center, confidence))


        if (
            state is not None
            and time_s - last_observed_time > max_gap_s
        ):
            state = None
            P = None

        if state is not None:
            F = np.array([
                [1., 0., dt, 0.],
                [0., 1., 0., dt],
                [0., 0., 1., 0.],
                [0., 0., 0., 1.]
            ])

            G = np.array([
                [dt**2 / 2, 0.],
                [0., dt**2 / 2],
                [dt, 0.],
                [0., dt]
            ])

            Q = acceleration_std**2 * (G @ G.T)

            state = F @ state
            P = F @ P @ F.T + Q

  
        if state is None and measurements:
            z, _ = max(
                measurements,
                key=lambda item: item[1]
            )

            state = np.array([
                z[0], z[1], 0., 0.
            ])

            P = np.diag([
                measurement_std**2,
                measurement_std**2,
                500.0**2,
                500.0**2
            ])

            observed = True

   
        elif state is not None and measurements:
            S = H @ P @ H.T + R

            best = None
            best_score = float("inf")

            for z, confidence in measurements:
                residual = z - H @ state

                distance = float(
                    residual @ np.linalg.solve(
                        S, residual
                    )
                )

  
                if distance > gate:
                    continue

                score = distance - 2.0 * confidence

                if score < best_score:
                    best_score = score
                    best = z

            if best is not None:
                residual = best - H @ state

                K = np.linalg.solve(
                    S, H @ P
                ).T

                state = state + K @ residual

                A = I - K @ H
                P = A @ P @ A.T + K @ R @ K.T

                observed = True

        if observed:
            last_observed_time = time_s


        row = {
            "frame": int(frame),
            "time_s": time_s,
            "observed": observed,
            "x": None,
            "y": None,
            "vx": None,
            "vy": None
        }

        if state is not None:
            row.update({
                "x": float(state[0]),
                "y": float(state[1]),
                "vx": float(state[2]),
                "vy": float(state[3])
            })

        tracks.append(row)

    return tracks




def find_candidates(tracks, rim):
    """Поиск попыток броска по пересечению линии подлёта."""

    x1, y1, x2, y2 = map(float, rim)

    width = x2 - x1
    center_x = (x1 + x2) / 2


    approach_y = y1 - 0.5 * width
    horizontal_limit = 1.5 * width
    cooldown_s = 1.2

    candidates = []
    previous = None
    last_candidate_time = -float("inf")

    for row in tracks:
        x = row["x"]
        y = row["y"]
        t = float(row["time_s"])

  
        if x is None or y is None:
            previous = None
            continue

     
        if not row["observed"]:
            continue

        if previous is not None:

            crossed_down = (
                previous["y"] < approach_y <= y
            )

            near_rim = (
                abs(x - center_x) <= horizontal_limit
            )

            cooldown_passed = (
                t - last_candidate_time >= cooldown_s
            )

            continuous = (
                t - previous["time_s"] <= 0.3
            )

            if (
                crossed_down
                and near_rim
                and cooldown_passed
                and continuous
            ):
                candidates.append(t)
                last_candidate_time = t

        previous = row

    return candidates

