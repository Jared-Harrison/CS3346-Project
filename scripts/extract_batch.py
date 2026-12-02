"""Batch offline 5 fps feature extractor for FocusCam.

Scans data/raw_videos/ for videos that have matching per-second label CSVs in
data/labels/, samples each video at 5 fps, runs the shared FeatureExtractor,
and writes/updates data/features/all_sessions.csv.

Usage:
    python scripts/extract_batch.py
    python scripts/extract_batch.py --video data/raw_videos/person01_session1.mp4
    python scripts/extract_batch.py --delete-raw-after-extract
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import pandas as pd

# Allow running directly via `python scripts/extract_batch.py`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import CSV_COLUMNS, FeatureExtractor

VIDEO_EXTS = (".mp4", ".avi", ".mov")
SESSION_RE = re.compile(r"^(?P<person>person\w+?)_(?P<session>session\w+)$", re.IGNORECASE)


def parse_person_session(stem: str) -> Tuple[str, str]:
    """Parse (person_id, session_id) from stems like person01_session1 or Jared-vid1."""
    m = SESSION_RE.match(stem)
    if m:
        return m.group("person"), m.group("session")
    for sep in ("_", "-"):
        if sep in stem:
            person, session = stem.split(sep, 1)
            return person.strip(), session.strip()
    return stem, "session1"


def load_label_map(label_csv: Path) -> Dict[int, int]:
    df = pd.read_csv(label_csv)
    if "second" not in df.columns or "label" not in df.columns:
        raise ValueError(f"{label_csv} must have columns: second,label")
    return {int(row["second"]): int(row["label"]) for _, row in df.iterrows()}


def extract_single_video(
    video_path: Path,
    label_csv: Path,
    extractor: FeatureExtractor,
    target_fps: float = 5.0,
) -> pd.DataFrame:
    person_id, session_id = parse_person_session(video_path.stem)
    label_map = load_label_map(label_csv)
    if not label_map:
        raise ValueError(f"Empty label file: {label_csv}")
    max_labeled_sec = max(label_map.keys())

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if not source_fps or source_fps <= 0 or math.isnan(source_fps):
        source_fps = 30.0

    # Reset MediaPipe VIDEO tracker state between distinct recordings
    extractor.reset()

    rows: List[dict] = []
    frame_idx = 0
    sample_idx = 0
    next_target_frame = 0
    next_log_sec = 300

    try:
        while True:
            if frame_idx < next_target_frame:
                if not cap.grab():
                    break
                frame_idx += 1
                continue

            ret, frame = cap.read()
            if not ret:
                break

            sec = int(frame_idx / source_fps)
            if sec > max_labeled_sec:
                break
            if sec in label_map:
                timestamp_ms = int(round((frame_idx / source_fps) * 1000.0))
                feats = extractor.extract(frame, timestamp_ms=timestamp_ms)
                rows.append(
                    {
                        "person_id": person_id,
                        "session_id": session_id,
                        "frame_idx": frame_idx,
                        "second": sec,
                        **feats,
                        "label": label_map[sec],
                    }
                )
            if sec >= next_log_sec:
                print(f"    ... {sec}s / {max_labeled_sec}s ({len(rows)} frames)", flush=True)
                next_log_sec += 300

            sample_idx += 1
            next_target_frame = int(round(sample_idx * source_fps / target_fps))
            frame_idx += 1
    finally:
        cap.release()

    return pd.DataFrame(rows, columns=CSV_COLUMNS)


def print_summary_stats(df: pd.DataFrame) -> None:
    """Print attending vs away feature averages to verify feature math & signs."""
    if df.empty:
        print("[extract_batch] No rows extracted.")
        return
    print("\n=== Feature Summary (Attending=0 vs Away=1) ===")
    summary_cols = [
        c
        for c in ["face_present", "yaw", "pitch", "roll", "gaze_x", "gaze_y", "ear", "look_down"]
        if c in df.columns
    ]
    grouped = df.groupby("label")[summary_cols].mean(numeric_only=True)
    counts = df["label"].value_counts().sort_index()
    for lbl, cnt in counts.items():
        name = "ATTENDING (0)" if lbl == 0 else "AWAY (1)"
        print(f"  {name}: {cnt} frames ({cnt / len(df) * 100:.1f}%)")
    print(grouped.round(3).to_string())
    print()


def find_video_label_pairs(
    raw_dir: Path,
    labels_dir: Path,
    single_video: Path | None = None,
) -> List[Tuple[Path, Path]]:
    if single_video is not None:
        label_csv = labels_dir / f"{single_video.stem}.csv"
        if not single_video.exists():
            raise FileNotFoundError(f"Video not found: {single_video}")
        if not label_csv.exists():
            raise FileNotFoundError(f"Matching label CSV not found: {label_csv}")
        return [(single_video, label_csv)]

    pairs: List[Tuple[Path, Path]] = []
    if not raw_dir.exists():
        return pairs
    for path in sorted(raw_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in VIDEO_EXTS:
            label_csv = labels_dir / f"{path.stem}.csv"
            if label_csv.exists():
                pairs.append((path, label_csv))
            else:
                print(f"[extract_batch] Skipping {path.name} (missing {label_csv})")
    return pairs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch extract 5 fps FocusCam features.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw_videos"))
    parser.add_argument("--labels-dir", type=Path, default=Path("data/labels"))
    parser.add_argument("--video", type=Path, default=None, help="Extract a single video only.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/features/all_sessions.csv"),
    )
    parser.add_argument("--fps", type=float, default=5.0, help="Target sampling FPS (default: 5.0)")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-extract sessions even if already present in output CSV.",
    )
    parser.add_argument(
        "--delete-raw-after-extract",
        action="store_true",
        help="Delete raw video file after its features are successfully written (privacy cleanup).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pairs = find_video_label_pairs(args.raw_dir, args.labels_dir, args.video)
    if not pairs:
        print("[extract_batch] No matched (video, label CSV) pairs found.")
        return

    combined_df = (
        pd.read_csv(args.output)
        if args.output.exists() and args.output.stat().st_size > 0
        else pd.DataFrame(columns=CSV_COLUMNS)
    )
    existing_keys = (
        set(
            zip(
                combined_df["person_id"].astype(str),
                combined_df["session_id"].astype(str),
            )
        )
        if not combined_df.empty
        else set()
    )

    extracted_dfs: List[pd.DataFrame] = []
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with FeatureExtractor(running_mode="VIDEO") as extractor:
        for video_path, label_csv in pairs:
            person_id, session_id = parse_person_session(video_path.stem)
            if not args.force and args.video is None and (person_id, session_id) in existing_keys:
                print(
                    f"[extract_batch] Skipping {video_path.name} ({person_id}, {session_id}) "
                    "— already in CSV (use --force to re-extract)."
                )
                continue

            print(f"[extract_batch] Extracting {video_path.name} ({person_id}, {session_id})...", flush=True)
            df_vid = extract_single_video(video_path, label_csv, extractor, target_fps=args.fps)
            print(f"  -> {len(df_vid)} frames extracted.", flush=True)
            extracted_dfs.append(df_vid)

            # Save incrementally after each video so progress is never lost
            if not combined_df.empty:
                keep_mask = ~(
                    (combined_df["person_id"].astype(str) == person_id)
                    & (combined_df["session_id"].astype(str) == session_id)
                )
                combined_df = pd.concat([combined_df[keep_mask], df_vid], ignore_index=True)
            else:
                combined_df = df_vid.copy()

            combined_df = combined_df[CSV_COLUMNS]
            combined_df.to_csv(args.output, index=False)
            existing_keys.add((person_id, session_id))
            print(f"  -> Saved {len(combined_df)} total rows -> {args.output}", flush=True)

            if args.delete_raw_after_extract and video_path.exists():
                video_path.unlink()
                print(f"[extract_batch] Deleted raw video for privacy: {video_path}")

    if extracted_dfs:
        print_summary_stats(pd.concat(extracted_dfs, ignore_index=True))
    elif not combined_df.empty:
        print_summary_stats(combined_df)


if __name__ == "__main__":
    main()
