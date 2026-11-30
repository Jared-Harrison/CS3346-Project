"""Fast OpenCV video labeller for FocusCam.

Usage:
    python scripts/label_video.py --video data/raw_videos/person01_session1.mp4 --speed 2.0

Controls:
    SPACE       Toggle active label between ATTENDING (0) and AWAY (1)
    0 / 1       Explicitly set active label to ATTENDING (0) or AWAY (1)
    p           Pause / resume playback
    a / d       Rewind / forward 5 seconds (overwrites labels on re-playback)
    + / -       Increase / decrease playback speed
    q / ESC     Save labels and exit
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path
from typing import Dict

import cv2


def _format_time(seconds: float) -> str:
    mins, secs = divmod(max(0, int(seconds)), 60)
    return f"{mins:02d}:{secs:02d}"


def _draw_hud(
    frame,
    current_sec: float,
    total_sec: float,
    label: int,
    speed: float,
    paused: bool,
    labeled_count: int,
    max_width: int = 960,
):
    h, w = frame.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        display = cv2.resize(frame, (max_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        display = frame.copy()
    h, w = display.shape[:2]

    # Top banner: green for attending (0), red for away (1)
    banner_h = 68
    bg_color = (40, 150, 40) if label == 0 else (35, 35, 200)
    cv2.rectangle(display, (0, 0), (w, banner_h), bg_color, -1)

    state_text = "ATTENDING (0)" if label == 0 else "AWAY (1)"
    if paused:
        state_text += "  [PAUSED]"

    cv2.putText(
        display,
        state_text,
        (16, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    meta_text = (
        f"Time: {_format_time(current_sec)} / {_format_time(total_sec)}  |  "
        f"Speed: {speed:.1f}x  |  Seconds labeled: {labeled_count}"
    )
    cv2.putText(
        display,
        meta_text,
        (16, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )

    # Bottom controls bar
    footer_h = 32
    cv2.rectangle(display, (0, h - footer_h), (w, h), (25, 25, 25), -1)
    controls = "SPACE: Toggle 0/1 | 0/1: Set | P: Pause | A/D: -/+5s | +/-: Speed | Q: Save & Quit"
    cv2.putText(
        display,
        controls,
        (12, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    return display


def _save_labels(labels_by_sec: Dict[int, int], output_path: Path, total_seconds: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not labels_by_sec:
        print("[label_video] No seconds labeled; nothing saved.")
        return

    max_sec = max(labels_by_sec.keys())
    end_sec = min(max_sec, max(0, total_seconds - 1)) if total_seconds > 0 else max_sec

    # Forward-fill any skipped seconds so CSV is strictly contiguous from 0..end_sec
    last_val = labels_by_sec.get(0, 0)
    rows = []
    for sec in range(0, end_sec + 1):
        if sec in labels_by_sec:
            last_val = labels_by_sec[sec]
        rows.append((sec, int(last_val)))

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["second", "label"])
        writer.writerows(rows)

    away_secs = sum(v for _, v in rows)
    print(
        f"[label_video] Saved {len(rows)} seconds ({away_secs} away, "
        f"{len(rows) - away_secs} attending) -> {output_path}"
    )


def label_video(
    video_path: Path,
    output_path: Path,
    speed: float = 2.0,
) -> None:
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or math.isnan(fps):
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total_sec = total_frames / fps if total_frames > 0 else 0.0
    total_int_sec = int(math.ceil(total_sec))

    labels_by_sec: Dict[int, int] = {}
    # Pre-load existing labels if re-editing
    if output_path.exists():
        with output_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                labels_by_sec[int(row["second"])] = int(row["label"])
        print(f"[label_video] Loaded {len(labels_by_sec)} existing seconds from {output_path}")

    active_label = 0
    paused = False
    current_frame = None
    frame_pos = -1
    current_sec = 0.0
    last_recorded_sec = -1
    window_name = f"FocusCam Labeller - {video_path.name}"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    print(f"[label_video] Labelling {video_path} ({fps:.1f} fps, {total_sec:.1f}s) at {speed:.1f}x")
    print("[label_video] Press SPACE to toggle ATTENDING (0) / AWAY (1). Press Q to save & quit.")

    # Wall-clock anchor so high-res videos play at exact 2x/4x/8x speed by skipping frames via grab()
    anchor_wall = time.monotonic()
    anchor_frame = 0

    try:
        while True:
            now = time.monotonic()

            if current_frame is None:
                ret, frame = cap.read()
                if not ret:
                    print("[label_video] Reached end of video.")
                    break
                current_frame = frame
                frame_pos = max(0, int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
                current_sec = frame_pos / fps
                anchor_wall = now
                anchor_frame = frame_pos
                labels_by_sec[int(current_sec)] = active_label
                last_recorded_sec = int(current_sec)
            elif not paused:
                target_frame = anchor_frame + int((now - anchor_wall) * fps * max(0.25, speed))
                if target_frame > frame_pos:
                    # Skip intermediate frames quickly without full decode
                    frames_to_skip = target_frame - frame_pos - 1
                    eof = False
                    for _ in range(frames_to_skip):
                        if not cap.grab():
                            eof = True
                            break
                    if eof:
                        print("[label_video] Reached end of video.")
                        break
                    ret, frame = cap.read()
                    if not ret:
                        print("[label_video] Reached end of video.")
                        break
                    current_frame = frame
                    frame_pos = max(0, int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
                    current_sec = frame_pos / fps
                    sec_idx = int(current_sec)

                    # Record active label at every 1-second boundary crossed
                    if sec_idx != last_recorded_sec:
                        if last_recorded_sec >= 0 and sec_idx > last_recorded_sec + 1:
                            for fill_sec in range(last_recorded_sec + 1, sec_idx):
                                labels_by_sec[fill_sec] = active_label
                        labels_by_sec[sec_idx] = active_label
                        last_recorded_sec = sec_idx

            hud = _draw_hud(
                current_frame,
                current_sec=current_sec,
                total_sec=total_sec,
                label=active_label,
                speed=speed,
                paused=paused,
                labeled_count=len(labels_by_sec),
            )
            cv2.imshow(window_name, hud)

            if paused:
                wait_ms = 30
            else:
                next_frame_wall = anchor_wall + (frame_pos + 1 - anchor_frame) / (
                    fps * max(0.25, speed)
                )
                wait_ms = max(1, min(30, int((next_frame_wall - time.monotonic()) * 1000.0)))

            key = cv2.waitKey(wait_ms) & 0xFF
            if key in (ord("q"), ord("Q"), 27):  # q or ESC
                break
            elif key == ord(" "):
                active_label = 1 - active_label
                labels_by_sec[int(current_sec)] = active_label
            elif key == ord("0"):
                active_label = 0
                labels_by_sec[int(current_sec)] = active_label
            elif key == ord("1"):
                active_label = 1
                labels_by_sec[int(current_sec)] = active_label
            elif key in (ord("p"), ord("P")):
                paused = not paused
                if not paused:
                    anchor_wall = time.monotonic()
                    anchor_frame = frame_pos
            elif key in (ord("a"), ord("A")):  # Rewind 5s
                target_seek = max(0, int((current_sec - 5.0) * fps))
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_seek)
                ret, frame = cap.read()
                if ret:
                    current_frame = frame
                    frame_pos = max(0, int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
                    current_sec = frame_pos / fps
                    last_recorded_sec = int(current_sec)
                    labels_by_sec[last_recorded_sec] = active_label
                    anchor_wall = time.monotonic()
                    anchor_frame = frame_pos
            elif key in (ord("d"), ord("D")):  # Forward 5s
                target_seek = min(
                    max(0, total_frames - 1), int((current_sec + 5.0) * fps)
                )
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_seek)
                ret, frame = cap.read()
                if ret:
                    current_frame = frame
                    frame_pos = max(0, int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
                    current_sec = frame_pos / fps
                    last_recorded_sec = int(current_sec)
                    labels_by_sec[last_recorded_sec] = active_label
                    anchor_wall = time.monotonic()
                    anchor_frame = frame_pos
            elif key in (ord("+"), ord("=")):
                speed = min(8.0, round(speed + 0.5, 2))
                anchor_wall = time.monotonic()
                anchor_frame = frame_pos
            elif key in (ord("-"), ord("_")):
                speed = max(0.5, round(speed - 0.5, 2))
                anchor_wall = time.monotonic()
                anchor_frame = frame_pos
    finally:
        cap.release()
        cv2.destroyAllWindows()
        _save_labels(labels_by_sec, output_path, total_int_sec)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fast per-second video labeller for FocusCam.")
    parser.add_argument(
        "--video",
        type=Path,
        required=True,
        help="Path to raw video (e.g., data/raw_videos/person01_session1.mp4)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV path (defaults to data/labels/<video_stem>.csv)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=2.0,
        help="Initial playback speed multiplier (default: 2.0)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = args.output or (Path("data/labels") / f"{args.video.stem}.csv")
    label_video(args.video, output_path, speed=args.speed)


if __name__ == "__main__":
    main()
