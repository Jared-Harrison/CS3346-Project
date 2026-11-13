"""Shared per-second CSV formats for ground-truth labels and model predictions.

See docs/data_format.md for the human-readable spec.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ATTENDING = "attending"
AWAY = "away"
LABELS = (ATTENDING, AWAY)

CONDITIONS = ("normal", "offscreen_task", "dim", "glasses")

LABEL_COLUMNS = ["session_id", "person_id", "second", "label", "condition"]
PREDICTION_COLUMNS = ["session_id", "second", "p_away", "pred_label"]


def _check_columns(df: pd.DataFrame, required: list[str], source: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{source}: missing columns {missing}")


def _check_seconds(df: pd.DataFrame, source: str) -> None:
    for session_id, group in df.groupby("session_id"):
        seconds = group["second"].to_numpy()
        if len(set(seconds)) != len(seconds):
            raise ValueError(f"{source}: duplicate seconds in session {session_id}")


def validate_labels(df: pd.DataFrame, source: str = "labels") -> pd.DataFrame:
    _check_columns(df, LABEL_COLUMNS, source)
    bad_labels = set(df["label"]) - set(LABELS)
    if bad_labels:
        raise ValueError(f"{source}: unknown labels {sorted(bad_labels)}")
    bad_conditions = set(df["condition"]) - set(CONDITIONS)
    if bad_conditions:
        raise ValueError(f"{source}: unknown conditions {sorted(bad_conditions)}")
    _check_seconds(df, source)
    return df[LABEL_COLUMNS].astype({"session_id": str, "person_id": str, "second": int})


def validate_predictions(df: pd.DataFrame, source: str = "predictions") -> pd.DataFrame:
    _check_columns(df, PREDICTION_COLUMNS, source)
    bad_labels = set(df["pred_label"]) - set(LABELS)
    if bad_labels:
        raise ValueError(f"{source}: unknown pred_label values {sorted(bad_labels)}")
    if not df["p_away"].between(0.0, 1.0).all():
        raise ValueError(f"{source}: p_away must be in [0, 1]")
    _check_seconds(df, source)
    return df[PREDICTION_COLUMNS].astype({"session_id": str, "second": int, "p_away": float})


def read_csv_dir(directory: str | Path) -> pd.DataFrame:
    paths = sorted(Path(directory).glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"No CSV files in {directory}")
    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)


def read_labels(directory: str | Path) -> pd.DataFrame:
    return validate_labels(read_csv_dir(directory), str(directory))


def read_predictions(directory: str | Path) -> pd.DataFrame:
    return validate_predictions(read_csv_dir(directory), str(directory))


def labels_from_intervals(
    session_id: str,
    person_id: str,
    duration_s: int,
    away_intervals: list[tuple[float, float]],
    condition: str = "normal",
    condition_intervals: list[tuple[float, float, str]] | None = None,
) -> pd.DataFrame:
    """Build a per-second label table from away intervals given in seconds.

    A second is labelled away if more than half of it lies inside an away interval.
    ``condition_intervals`` overrides ``condition`` for the given (start, end, condition) spans.
    """
    rows = []
    for second in range(duration_s):
        lo, hi = second, second + 1
        overlap = sum(max(0.0, min(hi, end) - max(lo, start)) for start, end in away_intervals)
        cond = condition
        for start, end, c in condition_intervals or []:
            if start <= second + 0.5 < end:
                cond = c
        rows.append((session_id, person_id, second, AWAY if overlap > 0.5 else ATTENDING, cond))
    return validate_labels(pd.DataFrame(rows, columns=LABEL_COLUMNS))
