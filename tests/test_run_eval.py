import pandas as pd

from eval.run_eval import evaluate, score_sessions
from eval.splits import leave_one_person_out
from focuscam.schema import labels_from_intervals


def _preds(labels: pd.DataFrame, away_seconds: set[int]) -> pd.DataFrame:
    return pd.DataFrame({
        "session_id": labels["session_id"],
        "second": labels["second"],
        "p_away": [1.0 if s in away_seconds else 0.0 for s in labels["second"]],
        "pred_label": ["away" if s in away_seconds else "attending" for s in labels["second"]],
    })


def test_lopo_never_leaks_test_person():
    folds = list(leave_one_person_out(["a", "b", "c", "d"], n_val=1, seed=0))
    assert [f.test_person for f in folds] == ["a", "b", "c", "d"]
    for f in folds:
        assert f.test_person not in f.val_persons + f.train_persons
        assert len(f.val_persons) == 1 and len(f.train_persons) == 2


def test_evaluate_per_person_and_condition():
    a = labels_from_intervals("a_s01", "a", 600, [(100, 300)])
    b = labels_from_intervals("b_s01", "b", 600, [], condition="offscreen_task")
    labels = pd.concat([a, b], ignore_index=True)
    preds = pd.concat([_preds(a, set(range(100, 300))), _preds(b, set(range(0, 120)))], ignore_index=True)

    results = evaluate(score_sessions(labels, preds, smoothing_window=5, threshold_s=60)).set_index(
        ["held_out_person", "condition"]
    )
    assert results.loc[("a", "all"), "away_f1"] == 1.0
    assert results.loc[("a", "all"), "false_alerts"] == 0
    assert results.loc[("b", "offscreen_task"), "false_alerts"] == 1
    assert results.loc[("ALL", "all"), "alerts"] == 2
