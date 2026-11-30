# FocusCam (CS3346 Project)

FocusCam is a lightweight, privacy-preserving Python desktop application that runs locally on a laptop CPU during 25-minute Pomodoro work blocks. It samples the webcam at 5 fps strictly in RAM, extracts 3D head pose, iris gaze ratios, Eye Aspect Ratio (EAR), and MediaPipe gaze blendshapes, smooths predictions temporally, and sends a desktop notification (plus optional `ntfy.sh` phone push) when sustained off-screen attention exceeds 60 consecutive seconds. During 5-minute breaks, the webcam is released completely.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Architecture

- `src/features.py` — Shared MediaPipe Tasks `FaceLandmarker` (`VIDEO` mode, auto-downloads `models/face_landmarker.task`), 4x4 transformation matrix Euler angles (with `solvePnP` fallback), roll-invariant iris gaze ratios, EAR, gaze blendshapes, and optional `NeutralCalibrator`.
- `src/baseline.py` — Face-presence baseline (`face_present == 0 -> away`).
- `src/classifier.py` — `AttentionClassifier` (`logreg`, `mlp`, `threshold`) with symmetric magnitude features (`|yaw|`, `|pitch|`, `|gaze_x - 0.5|`, `max(0, -pitch)`) + enhanced EAR/blendshapes and `joblib` + JSON persistence.
- `src/smoother.py` — Strictly causal `MovingWindowSmoother`, online 2-state `HMMSmoother`, and `AlertTracker` (60s threshold + 60s cooldown).
- `src/evaluate.py` — Chronological Leave-One-Person-Out (LOPO) CV, baseline comparison, false alerts per hour of genuine attending, `logs/experiments.csv` logging, and `--freeze` model export.
- `src/app.py` — Live 25/5 Pomodoro runtime using `time.monotonic()`, RAM-only frames, and non-blocking threaded alerts.
- `scripts/label_video.py` — Fast 2x-speed OpenCV toggle labeller exporting `data/labels/<session>.csv`.
- `scripts/extract_batch.py` — 5 fps batch feature extractor aligning videos and labels into `data/features/all_sessions.csv`.
- `scripts/generate_dummy_folds.py` — Synthetic / cloned multi-person fold generator for pre-data pipeline verification.

## Drop-In Workflow (When Real Videos Arrive)

1. **Place raw recordings** in `data/raw_videos/` named `personXX_sessionY.mp4` (gitignored, never committed).

2. **Label each video** (Spacebar toggles `0` attending / `1` away; `p` pause; `a`/`d` -/+5s; `q` save & quit):
   ```powershell
   python scripts/label_video.py --video data/raw_videos/person01_session1.mp4 --speed 2.0
   ```

3. **Batch extract 5 fps features** (prints attending vs away feature averages for sanity checking):
   ```powershell
   python scripts/extract_batch.py
   # Optional privacy cleanup on volunteer videos:
   # python scripts/extract_batch.py --delete-raw-after-extract
   ```

4. **Remove dummy folds** once real multi-person data is extracted:
   ```powershell
   Remove-Item data\features\dummy_multi_person.csv -ErrorAction SilentlyContinue
   ```

5. **Run LOPO evaluation sweep & log to `logs/experiments.csv`**:
   ```powershell
   # Uncalibrated sweep
   python -m src.evaluate --data data/features/all_sessions.csv --models logreg mlp threshold --smoothers moving_window hmm --sweep --note "real_uncal"

   # Calibrated ablation sweep
   python -m src.evaluate --data data/features/all_sessions.csv --models logreg mlp --smoothers moving_window hmm --sweep --calibrate --note "real_cal"
   ```

6. **Freeze final production model** (`models/attention_clf.joblib` + `models/config.json`):
   ```powershell
   python -m src.evaluate --data data/features/all_sessions.csv --models logreg mlp --smoothers moving_window hmm --sweep --freeze --note "final_freeze"
   ```

7. **Run live Pomodoro app**:
   ```powershell
   # Quick 10-second test run with live debug HUD
   python -m src.app --work-min 2 --break-min 1 --away-sec 10 --preview

   # Standard 25/5 Pomodoro with optional ntfy phone alerts
   python -m src.app --ntfy-topic your-unique-topic-name
   ```

## Privacy
- Live webcam frames in `src/app.py` are processed strictly in RAM and are never saved to disk or sent over the network.
- `data/raw_videos/`, `*.mp4`, `*.avi`, and `*.mov` are gitignored so raw training footage is never committed.
