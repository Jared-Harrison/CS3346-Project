"""Record a study session from the webcam to data/raw/<session_id>.mp4.

Usage:
    python tools/record_session.py --session-id jared_s01 --minutes 15

Press q in the preview window to stop early. Recordings stay on this machine
(data/raw/ is git-ignored) and must be deleted after the course.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--minutes", type=float, default=15.0)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--fps", type=float, default=15.0, help="recording frame rate")
    parser.add_argument("--no-preview", action="store_true")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RAW_DIR / f"{args.session_id}.mp4"
    if out_path.exists():
        raise SystemExit(f"{out_path} already exists; pick a new session id")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (width, height))

    duration = args.minutes * 60
    frame_interval = 1.0 / args.fps
    start = time.monotonic()
    next_t = 0.0
    print(f"Recording {args.minutes} min to {out_path} (q to stop)")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = time.monotonic() - start
            if t >= duration:
                break
            # Write at a fixed rate so video time matches wall-clock time for labelling.
            while next_t <= t:
                writer.write(frame)
                next_t += frame_interval
            if not args.no_preview:
                cv2.imshow("FocusCam recording (q to stop)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()
    print(f"Saved {out_path} ({time.monotonic() - start:.0f} s)")


if __name__ == "__main__":
    main()
