# Shared data format

Draft for sign-off by Suntae (labels) and Alex (predictions). Enforced in code by `src/focuscam/schema.py`.

All files are per-second CSVs, one file per session. Raw video never goes in git (`data/raw/` is ignored).

## Ground-truth labels: `data/labels/<session_id>.csv`

| Column | Type | Values |
|---|---|---|
| `session_id` | string | e.g. `jared_s01` (`<person>_s<NN>`) |
| `person_id` | string | e.g. `jared`; used for leave-one-person-out splits |
| `second` | int | 0, 1, 2, ... from the start of the recording |
| `label` | string | `attending` or `away` |
| `condition` | string | `normal`, `offscreen_task`, `dim`, `glasses` |

A second is `away` if the person is looking away from the screen (phone, out of frame, turned around) for more than half of that second. Reading paper notes or writing by hand is still `attending`, recorded with condition `offscreen_task`. These sessions measure false alerts on legitimate off-screen work.

Labels can be written from away intervals with `focuscam.schema.labels_from_intervals`, or with the keyboard tool `tools/label_session.py`.

## Predictions: `data/predictions/<model_name>/<session_id>.csv`

| Column | Type | Values |
|---|---|---|
| `session_id` | string | matches the label file |
| `second` | int | matches the label file |
| `p_away` | float | model probability of away, 0 to 1 (baseline: fraction of sampled frames with no face) |
| `pred_label` | string | `attending` or `away`, the per-second decision before temporal smoothing |

Every model (baseline, logistic regression, neural network) writes this format, so `eval/run_eval.py` can score any of them. For trained models, each held-out person's predictions must come from a model trained without that person's sessions (use `eval.splits.leave_one_person_out`).

## Metrics

- **Away F1**: per-second F1 for the `away` class, computed after smoothing.
- **Alert**: fires once the smoothed state has been `away` for `threshold_s` consecutive seconds (default 60). One alert per continuous away run.
- **False alert**: an alert where most of the triggering window is `attending` in the ground truth.
- **False alerts per hour**: false alerts divided by hours of ground-truth `attending` time.
- **Success target**: away F1 at least 0.15 higher than the face-presence baseline, with no more than 1 false alert per hour.

Sessions are treated as being entirely inside work blocks (15-minute recordings fit in a 25-minute block).
