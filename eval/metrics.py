"""Per-second away F1 and simulated alert metrics. Definitions: docs/data_format.md."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import f1_score

DEFAULT_THRESHOLD_S = 60


def away_f1(true_away: np.ndarray, pred_away: np.ndarray) -> float:
    """F1 for the away class; 0.0 when there are no true or predicted away seconds."""
    return float(f1_score(np.asarray(true_away, bool), np.asarray(pred_away, bool), zero_division=0.0))


def simulate_alerts(pred_away: np.ndarray, threshold_s: int = DEFAULT_THRESHOLD_S) -> list[int]:
    """Return the index of each second where an alert fires.

    An alert fires when the smoothed state has been away for ``threshold_s``
    consecutive seconds, at most once per continuous away run.
    """
    alerts = []
    run = 0
    for i, away in enumerate(np.asarray(pred_away, bool)):
        run = run + 1 if away else 0
        if run == threshold_s:
            alerts.append(i)
    return alerts


@dataclass
class AlertCounts:
    alerts: int
    false_alerts: int
    attending_hours: float

    @property
    def false_alerts_per_hour(self) -> float:
        return self.false_alerts / self.attending_hours if self.attending_hours > 0 else float("nan")


def alert_flags(
    true_away: np.ndarray, pred_away: np.ndarray, threshold_s: int = DEFAULT_THRESHOLD_S
) -> tuple[np.ndarray, np.ndarray]:
    """Per-second (alert_fired, false_alert) flags for one session.

    An alert is false when most of its triggering window is attending in the ground truth.
    """
    true_away = np.asarray(true_away, bool)
    fired = np.zeros(true_away.size, bool)
    false = np.zeros(true_away.size, bool)
    for i in simulate_alerts(pred_away, threshold_s):
        fired[i] = True
        false[i] = true_away[i - threshold_s + 1 : i + 1].mean() < 0.5
    return fired, false


def alert_counts(true_away: np.ndarray, pred_away: np.ndarray, threshold_s: int = DEFAULT_THRESHOLD_S) -> AlertCounts:
    """Count alerts and false alerts for one session."""
    true_away = np.asarray(true_away, bool)
    fired, false = alert_flags(true_away, pred_away, threshold_s)
    attending_hours = float((~true_away).sum()) / 3600.0
    return AlertCounts(alerts=int(fired.sum()), false_alerts=int(false.sum()), attending_hours=attending_hours)
