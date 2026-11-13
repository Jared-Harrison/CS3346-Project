import numpy as np
import pytest

from eval.metrics import alert_counts, away_f1, simulate_alerts
from focuscam.schema import labels_from_intervals
from focuscam.smoothing import moving_window_vote


def test_away_f1_perfect_and_empty():
    y = np.array([0, 1, 1, 0], bool)
    assert away_f1(y, y) == 1.0
    assert away_f1(np.zeros(4, bool), np.zeros(4, bool)) == 0.0


def test_alert_fires_once_per_run_at_threshold():
    pred = np.array([1] * 150 + [0] * 10 + [1] * 59, bool)
    assert simulate_alerts(pred, threshold_s=60) == [59]


def test_false_alert_when_window_is_mostly_attending():
    true = np.zeros(3600, bool)
    pred = np.zeros(3600, bool)
    pred[100:200] = True
    counts = alert_counts(true, pred, threshold_s=60)
    assert counts.alerts == 1
    assert counts.false_alerts == 1
    assert counts.false_alerts_per_hour == pytest.approx(1.0)


def test_true_alert_is_not_false():
    true = np.zeros(600, bool)
    true[100:300] = True
    counts = alert_counts(true, true.copy(), threshold_s=60)
    assert counts.alerts == 1
    assert counts.false_alerts == 0


def test_smoothing_removes_brief_glances():
    x = np.zeros(20, bool)
    x[10] = True
    assert not moving_window_vote(x, window=5).any()
    x[8:13] = True
    assert moving_window_vote(x, window=5)[8:13].all()


def test_labels_from_intervals():
    df = labels_from_intervals("p_s01", "p", 10, [(2.0, 4.6)], condition_intervals=[(5, 10, "dim")])
    assert list(df["label"]) == ["attending"] * 2 + ["away"] * 3 + ["attending"] * 5
    assert list(df["condition"]) == ["normal"] * 5 + ["dim"] * 5
