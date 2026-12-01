"""Часть 2: сравните признаки внешности и подключите DeepSORT.

Реализуйте три функции. Загрузка данных, метрики и видео уже готовы.
После базового запуска исследуйте ошибки и проверьте своё улучшение.
"""
import math
import numpy as np

from players.people_metrics import iou
from deep_sort_realtime.deepsort_tracker import DeepSort
from deep_sort_realtime.deep_sort.detection import Detection


def cosine_distances(queries, gallery):
    """Вычисление матрицы косинусных расстояний."""

    queries = np.asarray(queries, dtype=np.float64)
    gallery = np.asarray(gallery, dtype=np.float64)


    if queries.ndim != 2 or gallery.ndim != 2:
        raise ValueError("Expected two-dimensional arrays")

    if queries.shape[1] != gallery.shape[1]:
        raise ValueError("Embedding dimensions must match")


    if not np.all(np.isfinite(queries)):
        raise ValueError("Invalid query embeddings")

    if not np.all(np.isfinite(gallery)):
        raise ValueError("Invalid gallery embeddings")


    query_norms = np.linalg.norm(
        queries, axis=1, keepdims=True
    )

    gallery_norms = np.linalg.norm(
        gallery, axis=1, keepdims=True
    )

    if np.any(query_norms == 0):
        raise ValueError("Zero query embedding")

    if np.any(gallery_norms == 0):
        raise ValueError("Zero gallery embedding")


    q = queries / query_norms
    g = gallery / gallery_norms


    similarity = q @ g.T


    distances = 1.0 - similarity

    return np.clip(distances, 0.0, 2.0)



def identify_people(
    queries,
    gallery,
    gallery_ids,
    threshold=0.3
):
    """Распознавание игрока или возврат unknown."""

    distances = cosine_distances(
        queries, gallery
    )

    gallery_ids = np.asarray(
        gallery_ids, dtype=int
    )

    q_count, g_count = distances.shape

    if gallery_ids.shape != (g_count,):
        raise ValueError("Invalid gallery IDs")


    result = np.full(
        q_count, -1, dtype=int
    )

    if g_count == 0:
        return result


    nearest = np.argmin(
        distances, axis=1
    )

    minimum = distances[
        np.arange(q_count), nearest
    ]

    accepted = minimum <= threshold

    result[accepted] = gallery_ids[
        nearest[accepted]
    ]

    return result



def track_with_deepsort(
    data,
    fps,
    max_age_s=1.0,
    cosine_threshold=0.3
):
    """DeepSORT с готовыми признаками внешности OSNet."""

    frames = np.asarray(data["frames"])
    det_frames = np.asarray(data["det_frame"])
    boxes = np.asarray(data["bbox"], dtype=float)
    confidences = np.asarray(data["confidence"])
    embeddings = np.asarray(data["embeddings"])

    if len(frames) == 0:
        return []


    stride = (
        int(frames[1] - frames[0])
        if len(frames) > 1
        else 2
    )


    max_age = math.ceil(
        max_age_s * fps / stride
    )


    tracker = DeepSort(
        max_age=max_age,
        n_init=3,
        max_iou_distance=0.7,
        max_cosine_distance=cosine_threshold,
        nn_budget=50,
        embedder=None
    )

    rows = []

    for frame in frames:

        frame = int(frame)

        indices = np.flatnonzero(
            det_frames == frame
        )

        detections = []


        for idx in indices:

            idx = int(idx)

            x1, y1, x2, y2 = boxes[idx]

  
            ltwh = np.array([
                x1,
                y1,
                x2 - x1,
                y2 - y1
            ], dtype=float)

            detection = Detection(
                ltwh,
                float(confidences[idx]),
                embeddings[idx].copy(),
                class_name="person",
                others=idx
            )

            detections.append(detection)


        tracker.tracker.predict()

  
        tracker.tracker.update(detections)

        frame_tracks = []

        for tr in tracker.tracker.tracks:

            if tr.is_deleted():
                continue

            missed_steps = int(
                tr.time_since_update
            )

            observed = missed_steps == 0

            detection_index = None

            if observed:

                detection_index = int(
                    tr.get_det_supplementary()
                )


                bbox = boxes[
                    detection_index
                ].copy()

            else:


                bbox = np.asarray(
                    tr.to_ltrb(),
                    dtype=float
                )


            valid = (
                bbox.shape == (4,)
                and np.all(np.isfinite(bbox))
                and bbox[2] > bbox[0]
                and bbox[3] > bbox[1]
            )

            bbox = (
                bbox.tolist()
                if valid
                else None
            )

            frame_tracks.append({
                "track_id": str(tr.track_id),
                "bbox": bbox,
                "confirmed": bool(
                    tr.is_confirmed()
                ),
                "observed": bool(observed),
                "missed_steps": missed_steps,
                "detection_index": detection_index
            })

        rows.append({
            "frame": frame,
            "time_s": float(frame / fps),
            "tracks": frame_tracks
        })

    return rows



def track_with_iou(
    data,
    fps,
    max_age_s=0.5,
    iou_threshold=0.3
):
    """Собственный трекер по пересечению рамок."""

    frames = np.asarray(data["frames"])
    det_frames = np.asarray(data["det_frame"])
    boxes = np.asarray(data["bbox"], dtype=float)

    active = {}
    next_id = 1
    rows = []

    for step, frame in enumerate(frames):

        frame = int(frame)
        time_s = frame / fps

        indices = np.flatnonzero(
            det_frames == frame
        )


        expired = [
            tid for tid, tr in active.items()
            if time_s - tr["last_time"] > max_age_s
        ]

        for tid in expired:
            del active[tid]

        for tr in active.values():
            tr["observed"] = False
            tr["detection_index"] = None

        track_ids = list(active)

        matched_tracks = set()
        matched_detections = set()


        if track_ids and len(indices):

            previous_boxes = [
                active[tid]["bbox"]
                for tid in track_ids
            ]

            overlaps = iou(
                previous_boxes,
                boxes[indices]
            )

            pairs = []

            for a in range(len(track_ids)):
                for b in range(len(indices)):

                    value = float(overlaps[a, b])

                    if value >= iou_threshold:
                        pairs.append((value, a, b))

  
            pairs.sort(
                key=lambda p: p[0],
                reverse=True
            )

            for value, a, b in pairs:

                tid = track_ids[a]
                det_idx = int(indices[b])

                if tid in matched_tracks:
                    continue

                if det_idx in matched_detections:
                    continue

                active[tid].update({
                    "bbox": boxes[det_idx].copy(),
                    "last_time": time_s,
                    "last_step": step,
                    "observed": True,
                    "detection_index": det_idx
                })

                matched_tracks.add(tid)
                matched_detections.add(det_idx)


        for idx in indices:

            idx = int(idx)

            if idx in matched_detections:
                continue

            active[next_id] = {
                "bbox": boxes[idx].copy(),
                "last_time": time_s,
                "last_step": step,
                "observed": True,
                "detection_index": idx
            }

            next_id += 1


        frame_tracks = []

        for tid, tr in active.items():

            frame_tracks.append({
                "track_id": str(tid),
                "bbox": tr["bbox"].tolist(),
                "confirmed": True,
                "observed": tr["observed"],
                "missed_steps": step - tr["last_step"],
                "detection_index": tr["detection_index"]
            })

        rows.append({
            "frame": frame,
            "time_s": float(time_s),
            "tracks": frame_tracks
        })

    return rows



def player_statistics(rows, fps, image_size, grid_size=(12, 8)):
    """Статистика движения и карта посещений каждого ID."""

    width, height = image_size
    cols, grid_rows = grid_size

    stats = {}
    previous = {}

    for step, row in enumerate(rows):

        current = {}
        time_s = float(row["time_s"])

        for tr in row["tracks"]:


            if not tr["confirmed"]:
                continue

            if not tr["observed"]:
                continue

            if tr["bbox"] is None:
                continue

            tid = str(tr["track_id"])

            x1, y1, x2, y2 = tr["bbox"]


            x = (x1 + x2) / 2
            y = y2

            position = np.array([x, y], dtype=float)

            if tid not in stats:

                stats[tid] = {
                    "observed_frames": 0,
                    "distance_px": 0.0,
                    "interval_time_s": 0.0,
                    "max_speed_px_s": 0.0,
                    "heatmap": np.zeros(
                        (grid_rows, cols),
                        dtype=int
                    )
                }

            item = stats[tid]

            item["observed_frames"] += 1


            if tid in previous:

                old_position, old_time = previous[tid]

                dt = time_s - old_time

                if dt > 0:

                    distance = float(
                        np.linalg.norm(
                            position - old_position
                        )
                    )

                    speed = distance / dt

                    item["distance_px"] += distance
                    item["interval_time_s"] += dt

                    item["max_speed_px_s"] = max(
                        item["max_speed_px_s"],
                        speed
                    )


            clipped_x = np.clip(x, 0, width - 1)
            clipped_y = np.clip(y, 0, height - 1)

            col = int(clipped_x / width * cols)
            grid_row = int(
                clipped_y / height * grid_rows
            )

            item["heatmap"][grid_row, col] += 1


            current[tid] = (position, time_s)


        previous = current


    for tid, item in stats.items():

        item["observed_time_s"] = (
            item["observed_frames"] / fps
        )

        interval_time = item.pop(
            "interval_time_s"
        )

        item["mean_speed_px_s"] = (
            item["distance_px"] / interval_time
            if interval_time > 0
            else 0.0
        )

  
        item["heatmap"] = item["heatmap"].tolist()

    return stats