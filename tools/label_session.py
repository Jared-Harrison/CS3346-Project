"""Label a recorded session per second by toggling states while it plays.

Usage:
    python tools/label_session.py data/raw/jared_s01.mp4 --person-id jared --speed 2

Keys while the video plays:
    a      switch to away          f      switch to attending
    1-4    condition: 1 normal, 2 offscreen_task, 3 dim, 4 glasses
    space  pause / resume           q      finish and save

Writes data/labels/<session_id>.csv in the format from docs/data_format.md.
Each second gets the majority label of the frames shown during it.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import cv2
import pandas as pd

from focuscam.schema import ATTENDING, AWAY, CONDITIONS, LABEL_COLUMNS, validate_labels

LABELS_DIR = Path(__file__).resolve().parents[1] / "data" / "labels"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video")
    parser.add_argument("--person-id", required=True)
    parser.add_argument("--session-id", help="defaults to the video file name")
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed multiplier")
    parser.add_argument("--condition", default="normal", choices=CONDITIONS, help="starting condition")
    args = parser.parse_args()

    session_id = args.session_id or Path(args.video).stem
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    delay_ms = max(1, int(1000 / (fps * args.speed)))

    label, condition = ATTENDING, args.condition
    per_second: dict[int, Counter] = {}
    index = 0
    paused = False
    frame = None
    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break
            second = int(index / fps)
            per_second.setdefault(second, Counter())[(label, condition)] += 1
            index += 1
        if frame is not None:
            shown = frame.copy()
            color = (0, 0, 255) if label == AWAY else (0, 200, 0)
            text = f"{index / fps:6.1f}s  {label.upper()}  [{condition}]{'  PAUSED' if paused else ''}"
            cv2.putText(shown, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.imshow("FocusCam labelling", shown)
        key = cv2.waitKey(delay_ms if not paused else 50) & 0xFF
        if key == ord("q"):
            break
        if key == ord("a"):
            label = AWAY
        elif key == ord("f"):
            label = ATTENDING
        elif key == ord(" "):
            paused = not paused
        elif ord("1") <= key <= ord("4"):
            condition = CONDITIONS[key - ord("1")]
    cap.release()
    cv2.destroyAllWindows()

    rows = []
    for second in sorted(per_second):
        (lab, cond), _ = per_second[second].most_common(1)[0]
        rows.append((session_id, args.person_id, second, lab, cond))
    df = validate_labels(pd.DataFrame(rows, columns=LABEL_COLUMNS))

    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = LABELS_DIR / f"{session_id}.csv"
    df.to_csv(out_path, index=False)
    away = (df["label"] == AWAY).sum()
    print(f"Saved {out_path}: {len(df)} s, {away} s away")


if __name__ == "__main__":
    main()
