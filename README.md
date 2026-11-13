# CS3346-Project
FocusCam, an ai visual tracking tool to keep you productive

## Setup (Python 3.11)

```
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Layout

| Path | Owner | Contents |
|---|---|---|
| `src/focuscam/capture.py` | | Webcam / video reader at ~5 fps |
| `src/focuscam/schema.py` | | Label and prediction CSV formats |
| `src/focuscam/smoothing.py` | | Moving-window vote |
| `src/focuscam/features.py` | Alex | Face-mesh features |
| `src/focuscam/app/` | Jenusan | Pomodoro timer and notifications |
| `experiments/log.csv` | Housny | Experiment log, one row per run, person and condition |
| `data/labels/` | Suntae | Per-second ground-truth CSVs (raw video is never committed) |
| `docs/` | | [Data format](docs/data_format.md), [timeline](docs/timeline.md), [data provenance](docs/data_provenance.md) |
