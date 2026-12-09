# FocusCam

FocusCam is a Pomodoro timer that uses your webcam to tell when you stop paying attention.
During work blocks it reads webcam frames at about 5 fps. MediaPipe pulls out head pose,
eye gaze and blink features, and a trained classifier labels each frame **attending** or
**away**. If you stay away longer than a set time (60 s by default), FocusCam sends an alert
to your desktop and, if you set it up, to your phone through [ntfy](https://ntfy.sh).

Frames stay in memory. They are never written to disk or sent over the network, and the camera
is switched off during breaks.

---

## Requirements

- **Python 3.12.** The pinned `mediapipe` and `opencv-python` wheels are built for 3.12.
- **A webcam.** The built-in FaceTime camera works fine.
- **Tkinter** for the GUI. It comes with python.org and `uv` builds. If it's missing, the app
  falls back to `--headless` mode.
- macOS, Windows or Linux. Desktop notifications use `osascript` on macOS, toast notifications
  on Windows and `notify-send` on Linux.
- Optional: the **ntfy** phone app (iOS or Android) for phone alerts.

### Python dependencies

All versions are pinned in [`requirements.txt`](requirements.txt). The main ones:

| Package | Used for |
|---|---|
| `mediapipe` | Face landmarks, gaze and blendshapes (`src/features.py`) |
| `opencv-python`, `opencv-contrib-python` | Camera capture, video decoding, labelling tool |
| `numpy`, `scipy`, `pandas` | Feature maths and datasets |
| `scikit-learn`, `xgboost`, `joblib` | Attention classifier training, evaluation and persistence |
| `hmmlearn` | HMM temporal smoother |
| `requests` | ntfy push notifications (legacy `src/app.py`) |
| `plyer`, `desktop-notifier`, `winrt-*` (Windows only) | Desktop notifications |
| `matplotlib` | Plots during evaluation |

To run the tests you also need `pytest`, which isn't in `requirements.txt`.

---

## Setup

### With uv (recommended)

```bash
git clone <repo-url> CS3346-Project
cd CS3346-Project

uv venv --python 3.12
source .venv/bin/activate          # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
uv pip install pytest              # optional, for the test suite
```

### With pip

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install pytest                 # optional
```

### First-run notes

- **MediaPipe model:** the first run downloads `models/face_landmarker.task` (about 3.7 MB)
  from Google's model storage. It's git-ignored.
- **Trained classifier:** `models/attention_clf.joblib` and `models/config.json` are already
  in the repo, so you don't have to train anything before running the app.
- **Camera permission (macOS):** the first time, macOS asks whether your terminal (Terminal,
  iTerm, VS Code, …) can use the camera. Allow it. If you denied it earlier, turn it back on in
  *System Settings → Privacy & Security → Camera*.
- **Config file:** settings are stored in `~/.focuscam/config.json`. Per-session event logs
  (timestamps and labels only, no frames) go to `~/.focuscam/sessions/`.

---

## Running the app

Run everything from the repository root with the virtual environment activated.

```bash
python -m focuscam                 # GUI with the trained model (same as `python -m focuscam run`)
```

### Pick the right camera

The default `camera_index` is `2`. On the dev Mac that's the FaceTime camera, because index 0
is an OBS virtual camera. On most machines the built-in webcam is `0`:

```bash
python -m focuscam --camera 0                  # this run only
python -m focuscam --camera 0 --save-config    # keep it in ~/.focuscam/config.json
```

### Test mode (alert after 10 seconds away)

```bash
python -m focuscam --test                      # away alert after 10 s instead of 60 s
python -m focuscam --test --realert 10         # and repeat it every 10 s while you're away
```

Test-mode overrides are never written to the config file.

### Other useful runs

```bash
python -m focuscam --headless                  # no window, status line in the terminal
python -m focuscam --work 2 --short-break 1    # short Pomodoro cycle for a demo
python -m focuscam --detector face_presence    # baseline: "away" only when no face is seen
python -m focuscam --detector simulated        # no camera, toggle attention by hand
python -m focuscam config                      # print the config path and current values
python -m focuscam --help                      # every option
```

| Flag | Meaning | Default |
|---|---|---|
| `--camera N` | OpenCV camera index | `2` |
| `--work MIN` / `--short-break MIN` / `--long-break MIN` | Phase lengths | 25 / 5 / 15 |
| `--long-every N` | Long break after N work blocks (0 = never) | `0` |
| `--away-threshold SEC` | Seconds away before the first alert | `60` |
| `--realert SEC` | Repeat the alert every N s while away (0 = once) | `60` |
| `--fps N` | Detection frame rate | `5` |
| `--no-desktop-notify` | Turn off OS notifications | |
| `--no-log` | Don't write a session event log | |
| `--save-config` | Save the overrides on this command line | |

### Phone notifications (ntfy)

Phone alerts are on by default. On the first run FocusCam makes a private random topic such as
`focuscam-1a2b3c4d5e6f7a8b`, saves it, and prints it:

```
Phone notifications: install the ntfy app and subscribe to topic 'focuscam-…' (https://ntfy.sh/focuscam-…)
```

Install the ntfy app, subscribe to that topic, then check that everything works:

```bash
python -m focuscam test-notify
```

Only the alert text is sent, never camera data. You can turn phone alerts off in the GUI's
Settings dialog.

### Replaying predictions (no camera)

This runs the alert logic over a CSV of predictions (`time_s,label[,truth]`) and reports how
many alerts fired and how many were false:

```bash
python -m focuscam replay path/to/predictions.csv
python -m focuscam replay path/to/predictions.csv --away-threshold 30 --json
```

### Legacy standalone runtime

`src/app.py` is the original OpenCV-only runtime. It uses the same features and classifier but
has no Tk GUI:

```bash
python -m src.app --preview
python -m src.app --work-min 2 --break-min 1 --away-sec 10 --preview
python -m src.app --test-alert --ntfy-topic my-focuscam-alerts
```

---

## Training pipeline (optional)

Use this only if you want to retrain the model. The shipped model already works.

1. **Record** webcam sessions into `data/raw_videos/` (git-ignored, never committed). Name
   them like `person01_session1.mp4`.
2. **Label** each second as attending (0) or away (1):
   ```bash
   python scripts/label_video.py --video data/raw_videos/person01_session1.mp4 --speed 2.0
   ```
   Keys: `SPACE` toggle, `0`/`1` set the label, `p` pause, `a`/`d` skip ±5 s, `+`/`-` speed,
   `q` save and quit. Labels go to `data/labels/<video>.csv`.
3. **Extract features** at 5 fps into `data/features/all_sessions.csv`:
   ```bash
   python scripts/extract_batch.py                              # every labelled video
   python scripts/extract_batch.py --delete-raw-after-extract   # delete the raw video afterwards
   ```
4. **Evaluate** with leave-one-person-out cross-validation, and **freeze** the best model to
   `models/`:
   ```bash
   python -m src.evaluate --data data/features/all_sessions.csv --sweep --calibrate
   python -m src.evaluate --data data/features/all_sessions.csv --sweep --calibrate --freeze
   ```
   Each run is appended to `logs/experiments.csv`.

To test the pipeline without real videos, generate synthetic multi-person data:

```bash
python scripts/generate_dummy_folds.py --synthetic
python -m src.evaluate --data data/features/dummy_multi_person.csv
```

---

## Tests

```bash
python -m pytest
```

---

## Project layout

```
focuscam/            Desktop app (python -m focuscam)
  cli.py             Command-line entry point and subcommands
  gui.py             Tkinter window: timer, attention status, camera view, settings
  engine.py          Pomodoro + attention state machine
  pomodoro.py        Work/break phase timer
  away_monitor.py    Away-time tracking and alert/re-alert logic
  camera.py          Background webcam capture + detection worker
  attention.py       Detector interface and built-in detectors (face_presence, simulated)
  model_detector.py  Adapter for the trained classifier in src/
  smoothing.py       Moving-window label smoothing
  notifier.py        Desktop, ntfy and console notifications
  replay.py          Offline alert replay over prediction CSVs
  session_log.py     Per-session event CSV
  config.py          Settings in ~/.focuscam/config.json
src/                 ML pipeline
  features.py        MediaPipe feature extraction (shared by training and runtime)
  classifier.py      Attention classifier (logreg / MLP / XGBoost / threshold)
  baseline.py        Face-presence baseline
  smoother.py        Moving-window and HMM smoothers, alert tracker
  evaluate.py        LOPO evaluation, sweeps, model freezing
  app.py             Legacy standalone runtime
scripts/             Labelling, batch extraction, synthetic data
data/                labels/ (committed), features/ (committed), raw_videos/ (ignored)
models/              Trained classifier + config (face_landmarker.task is downloaded)
logs/                experiments.csv
tests/               pytest suite
```

---

## Troubleshooting

- **Black or wrong camera feed:** try a different `--camera` index (0, 1, 2…).
- **`Could not load detector 'model'`:** check that `models/attention_clf.joblib` exists and
  that you're running from the repository root.
- **No GUI window / Tk error:** your Python was built without Tk. Use a `uv` or python.org
  Python 3.12, or run with `--headless`.
- **OpenCV fails to install on macOS:** `requirements.txt` pins `opencv-python==5.0.0.93`
  because it has wheels for macOS 14. Make sure you're on Python 3.12.
- **No phone alerts:** run `python -m focuscam test-notify` and check that the topic in the
  ntfy app matches the one printed at startup (`python -m focuscam config`).
