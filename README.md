# CS3346-Project
FocusCam, an ai visual tracking tool to keep you productive

## Setup (Python 3.11)

```
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest
```

## Baseline workflow

1. Record a session (stays local, never committed):
   `python tools/record_session.py --session-id jared_s01 --minutes 15`
2. Label it per second (keys: `a` away, `f` attending, `1`-`4` condition, space pause, `q` save):
   `python tools/label_session.py data/raw/jared_s01.mp4 --person-id jared --speed 2`
3. Run the face-presence baseline:
   `python -m focuscam.baseline data/raw/*.mp4`
4. Score it and append to `experiments/log.csv`:
   `python -m eval.run_eval --predictions-dir data/predictions/face_presence --notes "first baseline"`
   Add `--markdown` to print a table for the report.

## Layout

| Path | Owner | Contents |
|---|---|---|
| `src/focuscam/capture.py` | | Webcam / video reader at ~5 fps |
| `src/focuscam/baseline.py` | Jared | Face-presence baseline |
| `src/focuscam/features.py` | Alex | Face-mesh features |
| `src/focuscam/smoothing.py` | | Moving-window vote |
| `src/focuscam/app/` | Jenusan | Pomodoro timer and notifications |
| `src/focuscam/schema.py` | | Label and prediction CSV formats |
| `eval/` | Jared | Metrics, leave-one-person-out splits, `run_eval.py` |
| `tools/` | Suntae / Jared | Recording and labelling tools |
| `experiments/log.csv` | Housny | Experiment log, one row per run, person and condition |
| `docs/` | | [Data format](docs/data_format.md), [failure-case sessions](docs/failure_case_sessions.md), [timeline](docs/timeline.md), [data provenance](docs/data_provenance.md) |
