
"""Эксперимент по подбору порога Re-ID."""

import json
from pathlib import Path

from players import people_student as solution
from players.people_io import (
    load_manifest,
    load_clip,
    load_labels
)
from project.retrieval import score

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
C = ROOT / "players"

OUT = ROOT / "outputs" / "re_id_experiment"
OUT.mkdir(parents=True, exist_ok=True)

BASELINE = 0.30

THRESHOLDS = [
    0.05, 0.10, 0.15, 0.20,
    0.25, 0.30, 0.35, 0.40
]

manifest = load_manifest(C)

development = []
evaluation = []

for clip in manifest["clips"]:

    record = (
        clip,
        load_clip(C, clip),
        load_labels(C, clip)
    )

    if clip["split"] == "development":
        development.append(record)

    elif clip["split"] == "evaluation":
        evaluation.append(record)


def evaluate(records, threshold):

    totals = {
        "known": 0,
        "unknown": 0,
        "top1_correct": 0,
        "accepted_correct_known": 0,
        "rejected_unknown": 0,
        "false_accept_unknown": 0
    }

    details = {}

    for clip, data, gt in records:

        report = score(
            solution,
            data,
            gt,
            threshold=threshold
        )

        m = report["controlled_unknown"]

        details[clip["name"]] = report

        for key in totals:
            totals[key] += m[key]

    k = (
        totals["accepted_correct_known"]
        / max(totals["known"], 1)
    )

    u = (
        totals["rejected_unknown"]
        / max(totals["unknown"], 1)
    )

    far = (
        totals["false_accept_unknown"]
        / max(totals["unknown"], 1)
    )

    return {
        "threshold": threshold,
        **totals,
        "known_correct_rate": k,
        "unknown_rejection_rate": u,
        "false_accept_rate": far,
        "balanced_score": (k + u) / 2,
        "details": details
    }


def print_result(r):

    print(
        f'{r["threshold"]:>9.2f}'
        f'{r["known_correct_rate"]:>12.4f}'
        f'{r["unknown_rejection_rate"]:>12.4f}'
        f'{r["false_accept_rate"]:>12.4f}'
        f'{r["balanced_score"]:>12.4f}'
    )


def print_header():

    print(
        f'{"Threshold":>9}'
        f'{"Known":>12}'
        f'{"Unknown":>12}'
        f'{"FAR":>12}'
        f'{"Balanced":>12}'
    )



dev_results = [
    evaluate(development, threshold)
    for threshold in THRESHOLDS
]

print("\nDEVELOPMENT")
print_header()

for r in dev_results:
    print_result(r)

best = max(
    dev_results,
    key=lambda r: r["balanced_score"]
)

chosen = best["threshold"]

print("\nВыбранный порог:", chosen)



baseline_eval = evaluate(
    evaluation,
    BASELINE
)

improved_eval = evaluate(
    evaluation,
    chosen
)

print("\nEVALUATION: ДО И ПОСЛЕ")
print_header()

print_result(baseline_eval)
print_result(improved_eval)

print("\nДо улучшения:")
print(
    "Правильно принято известных:",
    baseline_eval["accepted_correct_known"]
)
print(
    "Правильно отклонено неизвестных:",
    baseline_eval["rejected_unknown"]
)
print(
    "Ошибочно принято неизвестных:",
    baseline_eval["false_accept_unknown"]
)

print("\nПосле улучшения:")
print(
    "Правильно принято известных:",
    improved_eval["accepted_correct_known"]
)
print(
    "Правильно отклонено неизвестных:",
    improved_eval["rejected_unknown"]
)
print(
    "Ошибочно принято неизвестных:",
    improved_eval["false_accept_unknown"]
)


result = {
    "baseline_threshold": BASELINE,
    "selected_threshold": chosen,
    "selection_metric": "balanced_score",
    "development": dev_results,
    "evaluation_before": baseline_eval,
    "evaluation_after": improved_eval
}

path = OUT / "threshold_comparison.json"

path.write_text(
    json.dumps(result, indent=2, ensure_ascii=False),
    encoding="utf-8"
)



fig, ax = plt.subplots(figsize=(9, 5))

for key, label in [
    ("known_correct_rate", "Known correct"),
    ("unknown_rejection_rate", "Unknown rejection"),
    ("balanced_score", "Balanced score")
]:

    ax.plot(
        THRESHOLDS,
        [r[key] for r in dev_results],
        marker="o",
        linewidth=2,
        label=label
    )

ax.axvline(
    chosen,
    linestyle="--",
    color="gray",
    label=f"Selected = {chosen:.2f}"
)

ax.set_xlabel("Cosine distance threshold")
ax.set_ylabel("Score")
ax.set_title("Re-ID threshold selection: development")
ax.set_ylim(0, 1.05)
ax.grid(alpha=0.25)
ax.legend()

fig.tight_layout()

fig.savefig(
    OUT / "threshold_comparison.png",
    dpi=180
)

plt.close(fig)

print("\nРезультаты сохранены:", path)
