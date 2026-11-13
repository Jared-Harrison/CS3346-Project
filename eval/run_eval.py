"""Score a model's per-second predictions against ground truth, per held-out person and condition.

Usage:
    python -m eval.run_eval --predictions-dir data/predictions/face_presence

Each held-out person is scored on their own sessions (leave-one-person-out). For
trained models, that person's predictions must come from a model trained without
them (see eval.splits). Rows with held_out_person "ALL" pool every person. Every
row is appended to the experiment log.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from eval.metrics import DEFAULT_THRESHOLD_S, alert_flags, away_f1
from focuscam.schema import AWAY, read_labels, read_predictions
from focuscam.smoothing import moving_window_vote

LOG_COLUMNS = [
    "timestamp", "run_id", "model", "model_version", "git_commit", "settings", "seed", "split",
    "held_out_person", "condition", "n_seconds", "attending_hours", "away_f1",
    "alerts", "false_alerts", "false_alerts_per_hour", "notes",
]


def score_sessions(labels: pd.DataFrame, preds: pd.DataFrame, smoothing_window: int, threshold_s: int) -> pd.DataFrame:
    """Join labels and predictions, smooth per session, and add per-second alert flags."""
    merged = labels.merge(preds, on=["session_id", "second"], how="left", validate="one_to_one")
    missing = merged["pred_label"].isna()
    if missing.any():
        print(f"warning: {missing.sum()} labelled seconds have no prediction; counted as attending", file=sys.stderr)
    merged = merged.sort_values(["session_id", "second"]).reset_index(drop=True)
    merged["true_away"] = merged["label"] == AWAY
    merged["raw_away"] = merged["pred_label"] == AWAY

    parts = []
    for _, session in merged.groupby("session_id", sort=False):
        session = session.copy()
        session["pred_away"] = moving_window_vote(session["raw_away"].to_numpy(), smoothing_window)
        fired, false = alert_flags(session["true_away"].to_numpy(), session["pred_away"].to_numpy(), threshold_s)
        session["alert"] = fired
        session["false_alert"] = false
        parts.append(session)
    return pd.concat(parts, ignore_index=True)


def summarize(rows: pd.DataFrame) -> dict:
    attending_hours = float((~rows["true_away"]).sum()) / 3600.0
    false_alerts = int(rows["false_alert"].sum())
    return {
        "n_seconds": len(rows),
        "attending_hours": round(attending_hours, 4),
        "away_f1": round(away_f1(rows["true_away"], rows["pred_away"]), 4),
        "alerts": int(rows["alert"].sum()),
        "false_alerts": false_alerts,
        "false_alerts_per_hour": round(false_alerts / attending_hours, 3) if attending_hours > 0 else np.nan,
    }


def evaluate(scored: pd.DataFrame) -> pd.DataFrame:
    results = []
    groups = [(p, g) for p, g in scored.groupby("person_id")] + [("ALL", scored)]
    for person, person_rows in groups:
        results.append({"held_out_person": person, "condition": "all", **summarize(person_rows)})
        for condition, cond_rows in person_rows.groupby("condition"):
            results.append({"held_out_person": person, "condition": condition, **summarize(cond_rows)})
    return pd.DataFrame(results)


def to_markdown(results: pd.DataFrame) -> str:
    cols = list(results.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in results.itertuples(index=False)]
    return "\n".join(lines)


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def append_log(results: pd.DataFrame, log_path: Path, meta: dict) -> None:
    log = results.assign(**meta)[LOG_COLUMNS]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(log_path, mode="a", header=not log_path.exists() or log_path.stat().st_size == 0, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels-dir", type=Path, default=Path("data/labels"))
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--model-name", help="defaults to the predictions directory name")
    parser.add_argument("--model-version", default="v0")
    parser.add_argument("--smoothing-window", type=int, default=5, help="seconds; 1 disables smoothing")
    parser.add_argument("--threshold-s", type=int, default=DEFAULT_THRESHOLD_S)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split", default="lopo")
    parser.add_argument("--log", type=Path, default=Path("experiments/log.csv"))
    parser.add_argument("--no-log", action="store_true")
    parser.add_argument("--notes", default="")
    parser.add_argument("--markdown", action="store_true", help="print a Markdown table for the report")
    args = parser.parse_args()

    labels = read_labels(args.labels_dir)
    preds = read_predictions(args.predictions_dir)
    scored = score_sessions(labels, preds, args.smoothing_window, args.threshold_s)
    results = evaluate(scored)

    if args.markdown:
        print(to_markdown(results))
    else:
        with pd.option_context("display.max_rows", None, "display.width", 200):
            print(results.to_string(index=False))

    if not args.no_log:
        meta = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "run_id": uuid.uuid4().hex[:8],
            "model": args.model_name or args.predictions_dir.name,
            "model_version": args.model_version,
            "git_commit": git_commit(),
            "settings": json.dumps({"smoothing_window": args.smoothing_window, "threshold_s": args.threshold_s}),
            "seed": args.seed,
            "split": args.split,
            "notes": args.notes,
        }
        append_log(results, args.log, meta)
        print(f"Logged run {meta['run_id']} to {args.log}")


if __name__ == "__main__":
    main()
