"""Generate multi-person dummy folds for end-to-end pipeline verification.

Two modes:
1. Clone mode (default if data/features/all_sessions.csv exists):
   Clones person01's extracted features into person02..person05 with realistic
   per-person posture offsets and Gaussian sensor noise.
2. Synthetic mode (--synthetic, or fallback if all_sessions.csv is missing):
   Synthesizes 5 realistic 15-minute sessions (5 fps) containing attending
   periods, hard negatives (keyboard/bottom-screen glances, blinks, brief 3-8s
   glances away), and genuine away episodes (phone in lap with face_present=1,
   left/right head turns, and absent-face walkaways including >60s episodes).

Usage:
    python scripts/generate_dummy_folds.py
    python scripts/generate_dummy_folds.py --synthetic
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import CSV_COLUMNS


def clone_from_real_csv(
    source_csv: Path,
    num_clones: int = 4,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base_df = pd.read_csv(source_csv)
    if base_df.empty:
        raise ValueError(f"Source CSV is empty: {source_csv}")

    first_person = base_df["person_id"].iloc[0]
    template = base_df[base_df["person_id"] == first_person].copy()
    dfs = [base_df]

    noise_scales = {
        "yaw": (3.0, 1.5),       # (person_bias_std, frame_noise_std)
        "pitch": (2.5, 1.5),
        "roll": (2.0, 1.0),
        "gaze_x": (0.03, 0.02),
        "gaze_y": (0.04, 0.025),
        "ear": (0.02, 0.01),
        "blink": (0.01, 0.02),
        "look_down": (0.03, 0.03),
        "look_side": (0.03, 0.03),
    }

    for i in range(2, 2 + num_clones):
        clone = template.copy()
        clone["person_id"] = f"person{i:02d}"
        present = clone["face_present"] == 1
        n_present = int(present.sum())
        for col, (bias_sd, frame_sd) in noise_scales.items():
            if col in clone.columns:
                bias = rng.normal(0.0, bias_sd)
                noise = rng.normal(0.0, frame_sd, size=n_present)
                clone.loc[present, col] = clone.loc[present, col].astype(float) + bias + noise
        for col in ("blink", "look_down"):
            if col in clone.columns:
                clone.loc[present, col] = clone.loc[present, col].clip(0.0, 1.0)
        if "ear" in clone.columns:
            clone.loc[present, "ear"] = clone.loc[present, "ear"].clip(0.02, 0.6)
        dfs.append(clone)

    return pd.concat(dfs, ignore_index=True)


def generate_synthetic_dataset(
    num_people: int = 5,
    duration_sec: int = 900,
    fps: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Create realistic 5-person synthetic sessions to test the entire pipeline."""
    rng = np.random.default_rng(seed)
    all_rows: List[pd.DataFrame] = []
    n_frames = duration_sec * fps

    for p_idx in range(1, num_people + 1):
        person_id = f"person{p_idx:02d}"
        session_id = "session1"

        # Per-person camera/desk posture offset (models cross-person shift in LOPO)
        yaw_bias = rng.normal(0.0, 4.0)
        pitch_bias = rng.normal(0.0, 3.5)
        roll_bias = rng.normal(0.0, 2.5)
        gaze_x_bias = rng.normal(0.0, 0.03)
        gaze_y_bias = rng.normal(0.0, 0.03)

        # Build ground-truth timeline (per-second labels + episode subtypes)
        # Subtypes:
        # 0 = screen_center, 1 = screen_bottom_hard_neg,
        # 3 = phone_down_head_and_eyes (away, face_present=1),
        # 4 = head_turn_left/right (away, face_present=1),
        # 5 = left_desk (away, face_present=0),
        # 6 = phone_down_eyes_only (away, level head + downward iris/look_down/EAR),
        # 7 = side_glance_eyes_only (away, small yaw + strong lateral iris/look_side)
        sec_label = np.zeros(duration_sec, dtype=int)
        sec_mode = np.zeros(duration_sec, dtype=int)

        # Insert realistic episodes across the 15-minute session
        # 1) Hard negative: reading bottom of screen / typing (40s) -> still attending (0)
        sec_mode[110:150] = 1
        sec_mode[520:555] = 1

        # 2) Brief 4-second distraction glances (away=1, should NOT trigger 60s alert)
        for t in (210, 420, 740):
            sec_label[t : t + 4] = 1
            sec_mode[t : t + 4] = 6

        # 3) Genuine long phone-checking episode (~75s, head tilted + eyes down)
        p_start = 240 + int(rng.integers(-10, 10))
        sec_label[p_start : p_start + 75] = 1
        sec_mode[p_start : p_start + 75] = 3

        # 4) Genuine long eyes-only phone-checking episode (~70s, head mostly level!)
        e_start = 340 + int(rng.integers(-10, 10))
        sec_label[e_start : e_start + 70] = 1
        sec_mode[e_start : e_start + 70] = 6

        # 5) Genuine long off-screen side distraction (~75s: half head turn, half eyes-only side glance)
        s_start = 590 + int(rng.integers(-10, 10))
        sec_label[s_start : s_start + 75] = 1
        sec_mode[s_start : s_start + 40] = 4
        sec_mode[s_start + 40 : s_start + 75] = 7
        turn_sign = -1.0 if (p_idx % 2 == 0) else 1.0

        # 6) Short walk-away (~70s, face_present=0 -> baseline succeeds here)
        w_start = 790 + int(rng.integers(-10, 10))
        sec_label[w_start : w_start + 70] = 1
        sec_mode[w_start : w_start + 70] = 5

        frame_indices = np.arange(n_frames) * 6  # simulate 30fps -> 5fps stride
        seconds = np.arange(n_frames) // fps
        labels = sec_label[seconds]
        modes = sec_mode[seconds]

        face_present = np.ones(n_frames, dtype=int)
        yaw = np.full(n_frames, np.nan)
        pitch = np.full(n_frames, np.nan)
        roll = np.full(n_frames, np.nan)
        gaze_x = np.full(n_frames, np.nan)
        gaze_y = np.full(n_frames, np.nan)
        ear = np.full(n_frames, np.nan)
        blink = np.full(n_frames, np.nan)
        look_down = np.full(n_frames, np.nan)
        look_side = np.full(n_frames, np.nan)

        for i in range(n_frames):
            m = modes[i]
            # Occasional 1-frame face tracking drop (0.5%)
            if m == 5 or rng.random() < 0.005:
                face_present[i] = 0
                continue

            is_blink = rng.random() < 0.04
            if m == 0:  # Normal attending
                yaw[i] = yaw_bias + rng.normal(0.0, 5.5)
                pitch[i] = pitch_bias + rng.normal(0.0, 4.5)
                roll[i] = roll_bias + rng.normal(0.0, 3.0)
                gaze_x[i] = 0.50 + gaze_x_bias + rng.normal(0.0, 0.06)
                gaze_y[i] = 0.48 + gaze_y_bias + rng.normal(0.0, 0.06)
                ear[i] = 0.28 + rng.normal(0.0, 0.03)
                look_down[i] = np.clip(rng.normal(0.18, 0.08), 0.0, 1.0)
                look_side[i] = np.clip(rng.normal(0.0, 0.12), -1.0, 1.0)
            elif m == 1:  # Hard negative: reading bottom of screen / keyboard
                yaw[i] = yaw_bias + rng.normal(0.0, 6.0)
                pitch[i] = pitch_bias + rng.normal(-9.0, 3.5)
                roll[i] = roll_bias + rng.normal(0.0, 3.0)
                gaze_x[i] = 0.50 + gaze_x_bias + rng.normal(0.0, 0.07)
                gaze_y[i] = 0.60 + gaze_y_bias + rng.normal(0.0, 0.06)
                ear[i] = 0.24 + rng.normal(0.0, 0.03)
                look_down[i] = np.clip(rng.normal(0.42, 0.09), 0.0, 1.0)
                look_side[i] = np.clip(rng.normal(0.0, 0.12), -1.0, 1.0)
            elif m == 3:  # Phone in lap (head tilt + eyes down + lower EAR)
                yaw[i] = yaw_bias + rng.normal(0.0, 6.5)
                pitch[i] = pitch_bias + rng.normal(-20.0, 5.0)
                roll[i] = roll_bias + rng.normal(0.0, 4.0)
                gaze_x[i] = 0.50 + gaze_x_bias + rng.normal(0.0, 0.07)
                gaze_y[i] = 0.72 + gaze_y_bias + rng.normal(0.0, 0.08)
                ear[i] = 0.16 + rng.normal(0.0, 0.03)
                look_down[i] = np.clip(rng.normal(0.75, 0.10), 0.0, 1.0)
                look_side[i] = np.clip(rng.normal(0.0, 0.14), -1.0, 1.0)
            elif m == 6:  # Phone held higher / eyes-only downward gaze (minimal head tilt!)
                yaw[i] = yaw_bias + rng.normal(0.0, 5.5)
                pitch[i] = pitch_bias + rng.normal(-5.0, 4.0)
                roll[i] = roll_bias + rng.normal(0.0, 3.0)
                gaze_x[i] = 0.50 + gaze_x_bias + rng.normal(0.0, 0.07)
                gaze_y[i] = 0.76 + gaze_y_bias + rng.normal(0.0, 0.06)
                ear[i] = 0.17 + rng.normal(0.0, 0.03)
                look_down[i] = np.clip(rng.normal(0.74, 0.09), 0.0, 1.0)
                look_side[i] = np.clip(rng.normal(0.0, 0.12), -1.0, 1.0)
            elif m == 4:  # Head turned away left or right (tests |yaw| symmetry!)
                yaw[i] = yaw_bias + rng.normal(turn_sign * 32.0, 6.0)
                pitch[i] = pitch_bias + rng.normal(-4.0, 5.0)
                roll[i] = roll_bias + rng.normal(0.0, 4.5)
                gaze_x[i] = 0.50 + gaze_x_bias + rng.normal(turn_sign * 0.22, 0.07)
                gaze_y[i] = 0.50 + gaze_y_bias + rng.normal(0.0, 0.07)
                ear[i] = 0.26 + rng.normal(0.0, 0.03)
                look_down[i] = np.clip(rng.normal(0.22, 0.10), 0.0, 1.0)
                look_side[i] = np.clip(rng.normal(turn_sign * 0.62, 0.15), -1.0, 1.0)
            elif m == 7:  # Side glance with eyes only (level head, strong iris/blendshape shift)
                yaw[i] = yaw_bias + rng.normal(turn_sign * 7.0, 4.5)
                pitch[i] = pitch_bias + rng.normal(-2.0, 4.0)
                roll[i] = roll_bias + rng.normal(0.0, 3.0)
                gaze_x[i] = 0.50 + gaze_x_bias + rng.normal(turn_sign * 0.25, 0.06)
                gaze_y[i] = 0.50 + gaze_y_bias + rng.normal(0.0, 0.06)
                ear[i] = 0.26 + rng.normal(0.0, 0.03)
                look_down[i] = np.clip(rng.normal(0.20, 0.08), 0.0, 1.0)
                look_side[i] = np.clip(rng.normal(turn_sign * 0.68, 0.12), -1.0, 1.0)

            if is_blink:
                ear[i] = max(0.05, ear[i] - 0.16)
                blink[i] = np.clip(rng.normal(0.82, 0.10), 0.0, 1.0)
            else:
                blink[i] = np.clip(rng.normal(0.08, 0.05), 0.0, 1.0)

        df_p = pd.DataFrame(
            {
                "person_id": person_id,
                "session_id": session_id,
                "frame_idx": frame_indices,
                "second": seconds,
                "face_present": face_present,
                "yaw": yaw,
                "pitch": pitch,
                "roll": roll,
                "gaze_x": gaze_x,
                "gaze_y": gaze_y,
                "ear": ear,
                "blink": blink,
                "look_down": look_down,
                "look_side": look_side,
                "label": labels,
            }
        )[CSV_COLUMNS]
        all_rows.append(df_p)

    return pd.concat(all_rows, ignore_index=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate dummy multi-person dataset for LOPO testing.")
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("data/features/all_sessions.csv"),
        help="Real extracted CSV to clone if available.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/features/dummy_multi_person.csv"),
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate synthetic 5-person data from scratch instead of cloning source CSV.",
    )
    parser.add_argument("--num-people", type=int, default=5)
    parser.add_argument("--duration-sec", type=int, default=900)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.synthetic and args.source.exists() and args.source.stat().st_size > 0:
        print(f"[generate_dummy_folds] Cloning {args.source} into {args.num_people} people...")
        df = clone_from_real_csv(args.source, num_clones=args.num_people - 1, seed=args.seed)
    else:
        reason = "--synthetic flag set" if args.synthetic else f"{args.source} not found yet"
        print(f"[generate_dummy_folds] Generating synthetic {args.num_people}-person dataset ({reason})...")
        df = generate_synthetic_dataset(
            num_people=args.num_people,
            duration_sec=args.duration_sec,
            seed=args.seed,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    away_rate = df["label"].mean() * 100.0
    print(
        f"[generate_dummy_folds] Wrote {len(df)} rows ({df['person_id'].nunique()} people, "
        f"{away_rate:.1f}% away) -> {args.output}"
    )


if __name__ == "__main__":
    main()
