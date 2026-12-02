"""FocusCam Live Pomodoro Desktop Application.

Runs locally on CPU at 5 fps during 25-minute WORK blocks, processing webcam
frames strictly in RAM (never written to disk or transmitted over the network).
Completely releases the webcam during 5-minute BREAK blocks.

Usage:
    python -m src.app
    python -m src.app --work-min 2 --break-min 1 --away-sec 10 --preview
    python -m src.app --ntfy-topic my-focuscam-alerts --calibrate
    python -m src.app --test-alert --ntfy-topic my-focuscam-alerts
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import requests

from src.classifier import AttentionClassifier
from src.features import FeatureExtractor, NeutralCalibrator
from src.smoother import AlertTracker, create_smoother


def _send_desktop_notification(title: str, message: str) -> bool:
    """Try plyer first, then desktop-notifier, then safe console fallback."""
    try:
        from plyer import notification as plyer_notification

        plyer_notification.notify(
            title=title,
            message=message,
            app_name="FocusCam",
            timeout=8,
        )
        return True
    except Exception:
        pass

    try:
        from desktop_notifier import DesktopNotifierSync

        notifier = DesktopNotifierSync(app_name="FocusCam")
        notifier.send(title=title, message=message)
        return True
    except Exception:
        pass

    # Guaranteed safe fallback
    print(f"\a[FocusCam ALERT] {title}: {message}", flush=True)
    return False


def _send_ntfy_notification(topic: str, title: str, message: str) -> bool:
    """Send a push notification via ntfy.sh without leaking any video/frame data."""
    url = f"https://ntfy.sh/{topic.strip('/')}"
    try:
        resp = requests.post(
            url,
            data=message.encode("utf-8"),
            headers={"Title": title, "Priority": "default", "Tags": "eyes,bell"},
            timeout=5.0,
        )
        resp.raise_for_status()
        return True
    except Exception as exc:
        print(f"[FocusCam] ntfy push failed ({url}): {exc}", flush=True)
        return False


def dispatch_alerts_async(
    title: str,
    message: str,
    ntfy_topic: Optional[str] = None,
) -> threading.Thread:
    """Dispatch desktop + optional ntfy alerts on a daemon thread (non-blocking)."""

    def _worker() -> None:
        _send_desktop_notification(title, message)
        if ntfy_topic:
            _send_ntfy_notification(ntfy_topic, title, message)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    return t


def _draw_preview_hud(
    frame,
    phase: str,
    remaining_sec: float,
    prob_away: float,
    smoothed_away: int,
    consecutive_away: float,
    away_threshold: float,
    feat: Dict[str, float],
):
    """In-RAM optional debug overlay (never saved to disk)."""
    disp = frame.copy()
    h, w = disp.shape[:2]
    color = (35, 35, 200) if smoothed_away == 1 else (40, 150, 40)
    cv2.rectangle(disp, (0, 0), (w, 86), color, -1)

    mins, secs = divmod(max(0, int(remaining_sec)), 60)
    face_present = int(feat.get("face_present", 0))
    status = "AWAY" if smoothed_away == 1 else "ATTENDING"
    if not face_present:
        status += " (NO FACE)"
    cv2.putText(
        disp,
        f"{phase} {mins:02d}:{secs:02d}  |  {status}  (p={prob_away:.2f})",
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        disp,
        f"Sustained away: {consecutive_away:.1f}s / {away_threshold:.0f}s   (Press Q to stop)",
        (12, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )

    if face_present:
        tele = (
            f"yaw:{feat.get('yaw', 0):+5.1f}  pitch:{feat.get('pitch', 0):+5.1f}  "
            f"gx:{feat.get('gaze_x', 0):.2f}  gy:{feat.get('gaze_y', 0):.2f}  "
            f"down:{feat.get('look_down', 0):.2f}  ear:{feat.get('ear', 0):.2f}"
        )
    else:
        tele = "No face landmarks detected"
    cv2.putText(
        disp,
        tele,
        (12, 76),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    return disp


def run_calibration(
    cap: cv2.VideoCapture,
    extractor: FeatureExtractor,
    calib_sec: float = 4.0,
    fps: float = 5.0,
    preview: bool = False,
) -> NeutralCalibrator:
    """Collect neutral screen-looking posture for calib_sec seconds in RAM."""
    print(f"[FocusCam] Calibrating neutral posture for {calib_sec:.1f}s — look at your screen...")
    samples: List[Dict[str, float]] = []
    period = 1.0 / fps
    t_start = time.monotonic()
    next_tick = t_start

    while True:
        now = time.monotonic()
        elapsed = now - t_start
        if elapsed >= calib_sec:
            break
        if now < next_tick:
            time.sleep(min(0.02, next_tick - now))
            continue
        next_tick += period

        ret, frame = cap.read()
        if not ret:
            continue
        ts_ms = int((now - t_start) * 1000.0)
        feat = extractor.extract(frame, timestamp_ms=ts_ms)
        if feat.get("face_present", 0) == 1:
            samples.append(feat)

        if preview:
            disp = frame.copy()
            cv2.putText(
                disp,
                f"Calibrating... look at screen ({max(0.0, calib_sec - elapsed):.1f}s)",
                (16, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 220, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("FocusCam Live", disp)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q"), 27):
                break

    cal = NeutralCalibrator().fit_from_dicts(samples)
    if cal.is_fitted:
        print(f"[FocusCam] Calibration complete ({len(samples)} frames): offsets={cal.to_dict()}")
    else:
        print("[FocusCam] Calibration found no face; continuing uncalibrated.")
    return cal


def run_pomodoro_app(args: argparse.Namespace) -> None:
    if args.test_alert:
        print("[FocusCam] Sending test alert...")
        t = dispatch_alerts_async(
            title="FocusCam Test Alert",
            message="Notifications are working! Time to refocus.",
            ntfy_topic=args.ntfy_topic,
        )
        t.join(timeout=8.0)
        print("[FocusCam] Test alert complete.")
        return

    # Load frozen model & config (or deterministic threshold fallback)
    config: Dict = {}
    if args.fallback_threshold:
        clf = AttentionClassifier(model_type="threshold")
        clf.pipeline_ = clf._build_pipeline(0)
        clf.feature_cols_ = ["yaw", "pitch", "roll", "gaze_x", "gaze_y", "look_down"]
        print("[FocusCam] Running with FixedThresholdClassifier fallback.")
    else:
        clf, config = AttentionClassifier.load(args.model, args.config)
        print(
            f"[FocusCam] Loaded frozen model ({clf.model_type}) from {args.model}"
        )

    fps = float(args.fps if args.fps is not None else config.get("fps", 5.0))
    smoother_type = args.smoother or config.get("smoother_type", "moving_window")
    window_sec = float(
        args.window_sec if args.window_sec is not None else config.get("window_sec", 5.0)
    )
    threshold = float(
        args.threshold if args.threshold is not None else config.get("threshold", 0.60)
    )
    away_threshold_sec = float(
        args.away_sec
        if args.away_sec is not None
        else config.get("away_threshold_sec", 60.0)
    )
    cooldown_sec = float(
        args.cooldown_sec
        if args.cooldown_sec is not None
        else config.get("cooldown_sec", 60.0)
    )
    use_calibration = bool(args.calibrate or config.get("calibrate", False))

    work_sec = args.work_min * 60.0
    break_sec = args.break_min * 60.0

    print(
        f"[FocusCam] Config: fps={fps}, smoother={smoother_type} ({window_sec}s, tau={threshold:.2f}), "
        f"away_alert={away_threshold_sec}s, cooldown={cooldown_sec}s, "
        f"pomodoro={args.work_min:.1f}m work / {args.break_min:.1f}m break, "
        f"calibrate={use_calibration}, ntfy={'ON' if args.ntfy_topic else 'OFF'}"
    )

    calibrator: Optional[NeutralCalibrator] = None
    period = 1.0 / fps
    stop_requested = False

    with FeatureExtractor(running_mode="VIDEO") as extractor:
        cycle = 0
        try:
            while not stop_requested and (args.cycles <= 0 or cycle < args.cycles):
                cycle += 1
                print(f"\n[FocusCam] === Cycle {cycle}: WORK ({args.work_min:.1f} min) ===")
                extractor.reset()
                smoother = create_smoother(
                    smoother_type=smoother_type,
                    window_sec=window_sec,
                    threshold=threshold,
                    fps=fps,
                )
                tracker = AlertTracker(
                    away_threshold_sec=away_threshold_sec,
                    cooldown_sec=cooldown_sec,
                    fps=fps,
                )

                cap = cv2.VideoCapture(args.camera)
                if not cap.isOpened():
                    raise RuntimeError(
                        f"Unable to open webcam index {args.camera}. "
                        "Check camera permissions or try --camera 1."
                    )

                try:
                    if use_calibration and calibrator is None:
                        calibrator = run_calibration(
                            cap,
                            extractor,
                            calib_sec=args.calib_sec,
                            fps=fps,
                            preview=args.preview,
                        )
                        extractor.reset()

                    work_start = time.monotonic()
                    next_tick = work_start
                    last_status_log = work_start

                    while not stop_requested:
                        now = time.monotonic()
                        elapsed = now - work_start
                        remaining = work_sec - elapsed
                        if remaining <= 0.0:
                            break

                        if now < next_tick:
                            time.sleep(min(0.02, next_tick - now))
                            continue

                        # Keep steady 5 fps cadence without drift
                        next_tick += period
                        if now - next_tick > period:
                            next_tick = now + period

                        ret, frame = cap.read()
                        if not ret:
                            continue

                        ts_ms = int(elapsed * 1000.0)
                        feat = extractor.extract(frame, timestamp_ms=ts_ms)
                        if calibrator is not None and calibrator.is_fitted:
                            feat = calibrator.transform_dict(feat)

                        prob_away = clf.predict_proba_frame(feat)
                        smoothed_away, smoothed_prob = smoother.update(prob_away)
                        alert_fired = tracker.update(smoothed_away, dt=period)

                        if alert_fired:
                            msg = (
                                f"You have looked away for {away_threshold_sec:.0f}s "
                                "during your Pomodoro work block. Time to refocus!"
                            )
                            print(f"[FocusCam] >>> ALERT TRIGGERED at {elapsed:.1f}s <<<")
                            dispatch_alerts_async(
                                title="FocusCam: Refocus Reminder",
                                message=msg,
                                ntfy_topic=args.ntfy_topic,
                            )

                        if now - last_status_log >= 5.0:
                            last_status_log = now
                            state_str = "AWAY" if smoothed_away else "ATTENDING"
                            pose_str = (
                                f"yaw={feat['yaw']:+.1f} pitch={feat['pitch']:+.1f} "
                                f"gy={feat['gaze_y']:.2f} down={feat['look_down']:.2f} ear={feat['ear']:.2f}"
                                if feat["face_present"]
                                else "no_face"
                            )
                            print(
                                f"[WORK {int(remaining // 60):02d}:{int(remaining % 60):02d} left] "
                                f"{pose_str} | p_raw={prob_away:.2f} p_smooth={smoothed_prob:.2f} "
                                f"state={state_str} streak={tracker.consecutive_away_sec:.1f}s"
                            )

                        if args.preview:
                            hud = _draw_preview_hud(
                                frame,
                                phase=f"WORK #{cycle}",
                                remaining_sec=remaining,
                                prob_away=smoothed_prob,
                                smoothed_away=smoothed_away,
                                consecutive_away=tracker.consecutive_away_sec,
                                away_threshold=away_threshold_sec,
                                feat=feat,
                            )
                            cv2.imshow("FocusCam Live", hud)
                            if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q"), 27):
                                stop_requested = True
                                break
                finally:
                    # Strictly release webcam immediately when WORK ends or on interrupt
                    cap.release()
                    if args.preview:
                        cv2.destroyAllWindows()

                if stop_requested or (args.cycles > 0 and cycle >= args.cycles):
                    break

                # BREAK block: webcam is completely off and detection is paused
                print(
                    f"\n[FocusCam] === Cycle {cycle}: BREAK ({args.break_min:.1f} min) "
                    "— webcam OFF, detection paused ==="
                )
                dispatch_alerts_async(
                    title="FocusCam: Break Time",
                    message=f"Great work! Take a {args.break_min:.0f}-minute break. Camera is off.",
                    ntfy_topic=args.ntfy_topic,
                )
                break_start = time.monotonic()
                while not stop_requested:
                    rem_break = break_sec - (time.monotonic() - break_start)
                    if rem_break <= 0.0:
                        break
                    time.sleep(min(1.0, rem_break))
        except KeyboardInterrupt:
            print("\n[FocusCam] Stopped by user (Ctrl+C). Webcam released.")


def _saved_ntfy_topic() -> Optional[str]:
    """Phone-alert topic saved by the FocusCam app, so both entry points notify
    the same phone. None if phone notifications are off or no topic exists."""
    path = Path.home() / ".focuscam" / "config.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not data.get("phone_notifications", True):
        return None
    topic = str(data.get("ntfy_topic", "")).strip()
    return topic or None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FocusCam live Pomodoro attention monitor.")
    parser.add_argument("--model", type=Path, default=Path("models/attention_clf.joblib"))
    parser.add_argument("--config", type=Path, default=Path("models/config.json"))
    parser.add_argument("--fallback-threshold", action="store_true", help="Use FixedThresholdClassifier.")
    parser.add_argument(
        "--camera",
        type=int,
        default=int(os.environ.get("FOCUSCAM_CAMERA", "2")),
        help="OpenCV webcam device index (or set FOCUSCAM_CAMERA env var). Default 2 = FaceTime HD "
        "camera on this Mac; index order shifts if OBS/phone cameras are connected or removed.",
    )
    parser.add_argument("--fps", type=float, default=None, help="Override sampling FPS (default: 5.0).")
    parser.add_argument("--work-min", type=float, default=25.0, help="Pomodoro work duration (minutes).")
    parser.add_argument("--break-min", type=float, default=5.0, help="Pomodoro break duration (minutes).")
    parser.add_argument("--cycles", type=int, default=0, help="Number of cycles (0 = infinite).")
    parser.add_argument("--away-sec", type=float, default=None, help="Override away alert threshold (sec).")
    parser.add_argument("--cooldown-sec", type=float, default=None, help="Override alert cooldown (sec).")
    parser.add_argument("--smoother", type=str, default=None, choices=["moving_window", "hmm"])
    parser.add_argument("--window-sec", type=float, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--calibrate", action="store_true", help="Run 4s neutral posture calibration.")
    parser.add_argument("--calib-sec", type=float, default=4.0)
    parser.add_argument(
        "--ntfy-topic",
        type=str,
        default=os.environ.get("FOCUSCAM_NTFY_TOPIC") or _saved_ntfy_topic(),
        help="ntfy.sh topic for phone alerts (default: FOCUSCAM_NTFY_TOPIC env var, else the "
        "topic saved by the FocusCam app in ~/.focuscam/config.json).",
    )
    parser.add_argument(
        "--preview",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Show the live in-RAM overlay window (on by default; disable with --no-preview).",
    )
    parser.add_argument("--test-alert", action="store_true", help="Send a test alert and exit.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_pomodoro_app(args)


if __name__ == "__main__":
    main()
