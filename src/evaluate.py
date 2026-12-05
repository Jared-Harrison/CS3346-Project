"""Chronological Leave-One-Person-Out (LOPO) evaluation harness for FocusCam.

Evaluates baseline vs raw classifier vs smoothed classifier without shuffling
test frames, caches out-of-fold probabilities per model for fast smoother/window/
threshold sweeps, logs every run to logs/experiments.csv, and optionally freezes
the best model to models/attention_clf.joblib + models/config.json.

Usage:
    python -m src.evaluate --data data/features/dummy_multi_person.csv
    python -m src.evaluate --data data/features/all_sessions.csv --sweep --calibrate
    python -m src.evaluate --data data/features/all_sessions.csv --sweep --freeze
"""

from __future__ import annotations

import argparse
import csv
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.baseline import FacePresenceBaseline
from src.classifier import AttentionClassifier
from src.features import NeutralCalibrator
from src.smoother import AlertTracker, create_smoother

LOG_HEADERS = [
    "run_id",
    "timestamp",
    "model_type",
    "hyperparams",
    "smoother_type",
    "window_sec",
    "away_threshold_sec",
    "cv_mean_f1",
    "cv_std_f1",
    "false_alerts_per_hr",
    "notes",
]


def _apply_unsupervised_session_calibration(
    session_df: pd.DataFrame,
    calib_sec: float = 10.0,
) -> pd.DataFrame:
    """Estimate neutral posture from the first calib_sec seconds (no label leakage)."""
    out = session_df.copy()
    if out.empty:
        return out
    start_sec = float(out["second"].min())
    init_slice = out[out["second"] <= start_sec + calib_sec]
    if (init_slice["face_present"] == 1).sum() < 5:
        return out

    calibrator = NeutralCalibrator().fit_from_dicts(init_slice.to_dict(orient="records"))
    if not calibrator.is_fitted:
        return out

    present_mask = out["face_present"] == 1
    for col, offset in calibrator.offsets.items():
        if col in out.columns:
            out.loc[present_mask, col] = out.loc[present_mask, col].astype(float) - offset
    return out


def _aggregate_per_second(
    seconds: np.ndarray,
    preds: np.ndarray,
    labels: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Majority-vote 5 fps binary predictions to 1-second resolution (vectorized)."""
    df_tmp = pd.DataFrame({"second": seconds, "pred": preds, "label": labels})
    means = df_tmp.groupby("second", sort=True).mean()
    return (
        means.index.to_numpy(dtype=int),
        (means["pred"].to_numpy() >= 0.5).astype(int),
        (means["label"].to_numpy() >= 0.5).astype(int),
    )


def _find_ground_truth_away_episodes(
    secs: np.ndarray,
    gt_labels: np.ndarray,
    min_duration_sec: float,
) -> List[Tuple[int, int]]:
    """Return list of (start_sec, end_sec) for contiguous GT away episodes >= min_duration_sec."""
    episodes: List[Tuple[int, int]] = []
    start: Optional[int] = None
    prev_sec: Optional[int] = None
    for sec, lbl in zip(secs, gt_labels):
        if lbl == 1:
            if start is None:
                start = int(sec)
            elif prev_sec is not None and int(sec) > prev_sec + 1:
                if prev_sec - start + 1 >= min_duration_sec:
                    episodes.append((start, prev_sec))
                start = int(sec)
        else:
            if start is not None and prev_sec is not None:
                if prev_sec - start + 1 >= min_duration_sec:
                    episodes.append((start, prev_sec))
            start = None
        prev_sec = int(sec)
    if start is not None and prev_sec is not None:
        if prev_sec - start + 1 >= min_duration_sec:
            episodes.append((start, prev_sec))
    return episodes


def _evaluate_session_chronologically(
    seconds: np.ndarray,
    labels: np.ndarray,
    probs_away: np.ndarray,
    baseline_preds: np.ndarray,
    smoother_type: str,
    window_sec: float,
    threshold: float,
    away_threshold_sec: float,
    cooldown_sec: float,
    fps: float,
) -> Dict[str, Any]:
    """Run one session chronologically through raw threshold, smoother, and AlertTracker."""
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

    n = len(probs_away)
    raw_preds = (probs_away >= threshold).astype(int)
    smooth_preds = np.zeros(n, dtype=int)
    alert_seconds: List[int] = []

    for i in range(n):
        s_away, _ = smoother.update(float(probs_away[i]))
        smooth_preds[i] = s_away
        if tracker.update(s_away):
            alert_seconds.append(int(seconds[i]))

    secs_base, base_sec_pred, gt_sec = _aggregate_per_second(seconds, baseline_preds, labels)
    _, raw_sec_pred, _ = _aggregate_per_second(seconds, raw_preds, labels)
    _, smooth_sec_pred, _ = _aggregate_per_second(seconds, smooth_preds, labels)

    gt_map = {int(s): int(l) for s, l in zip(secs_base, gt_sec)}
    genuine_attending_secs = int(np.sum(gt_sec == 0))

    false_alerts = 0
    true_alerts = 0
    lookback = int(round(away_threshold_sec))
    for a_sec in alert_seconds:
        window_gt = [gt_map[s] for s in range(a_sec - lookback + 1, a_sec + 1) if s in gt_map]
        away_frac = float(np.mean(window_gt)) if window_gt else 0.0
        # Valid alert if user was genuinely away >= 50% of the preceding away_threshold_sec window
        if away_frac >= 0.50:
            true_alerts += 1
        else:
            false_alerts += 1

    episodes = _find_ground_truth_away_episodes(secs_base, gt_sec, away_threshold_sec)
    missed_episodes = 0
    latencies: List[float] = []
    for ep_start, ep_end in episodes:
        matching = [a for a in alert_seconds if ep_start <= a <= ep_end + 10]
        if matching:
            latencies.append(float(matching[0] - ep_start))
        else:
            missed_episodes += 1

    return {
        "gt_sec": gt_sec,
        "base_sec_pred": base_sec_pred,
        "raw_sec_pred": raw_sec_pred,
        "smooth_sec_pred": smooth_sec_pred,
        "false_alerts": false_alerts,
        "true_alerts": true_alerts,
        "genuine_attending_secs": genuine_attending_secs,
        "total_long_episodes": len(episodes),
        "missed_episodes": missed_episodes,
        "latencies": latencies,
    }


def compute_oof_predictions(
    df: pd.DataFrame,
    model_type: str = "logreg",
    use_enhanced: bool = True,
    calibrate: bool = False,
    calib_sec: float = 10.0,
    hyperparams: Optional[Dict[str, Any]] = None,
    split_by: str = "person",
    mirror_augment: bool = True,
) -> Dict[str, List[Dict[str, Any]]]:
    """Fit each CV fold once and cache chronological out-of-fold session probabilities.

    Args:
        split_by: 'person' for Leave-One-Person-Out CV (official), or 'session'
            for Leave-One-Session-Out CV when testing single-person multi-session data.
    """
    if split_by not in ("person", "session"):
        raise ValueError("split_by must be 'person' or 'session'")

    baseline_model = FacePresenceBaseline()

    if calibrate:
        cal_parts = []
        for (_, _), sdf in df.groupby(["person_id", "session_id"], sort=False):
            sdf_sorted = sdf.sort_values("frame_idx")
            cal_parts.append(_apply_unsupervised_session_calibration(sdf_sorted, calib_sec=calib_sec))
        work_df = pd.concat(cal_parts, ignore_index=True)
    else:
        work_df = df.copy()

    if split_by == "person":
        work_df["_fold_key"] = work_df["person_id"].astype(str)
    else:
        work_df["_fold_key"] = (
            work_df["person_id"].astype(str) + "__" + work_df["session_id"].astype(str)
        )

    folds = sorted(work_df["_fold_key"].unique().tolist())
    if len(folds) < 2:
        raise ValueError(
            f"CV (split_by='{split_by}') requires at least 2 distinct groups; "
            f"found {len(folds)} ({folds})."
        )

    oof_by_fold: Dict[str, List[Dict[str, Any]]] = {}
    for held_out in folds:
        train_df = work_df[work_df["_fold_key"] != held_out]
        test_df = work_df[work_df["_fold_key"] == held_out]

        clf = AttentionClassifier(
            model_type=model_type,
            use_enhanced=use_enhanced,
            hyperparams=hyperparams,
            mirror_augment=mirror_augment,
        )
        clf.fit(train_df)

        sessions_out: List[Dict[str, Any]] = []
        # CRITICAL: evaluate every held-out session strictly chronologically (never shuffle!)
        for sess_id, sess_df in test_df.groupby("session_id", sort=True):
            sess_sorted = sess_df.sort_values("frame_idx").reset_index(drop=True)
            sessions_out.append(
                {
                    "session_id": str(sess_id),
                    "seconds": sess_sorted["second"].to_numpy(dtype=int),
                    "labels": sess_sorted["label"].to_numpy(dtype=int),
                    "probs_away": clf.predict_proba_df(sess_sorted),
                    "baseline_preds": baseline_model.predict_df(sess_sorted),
                }
            )
        oof_by_fold[held_out] = sessions_out

    return oof_by_fold


def evaluate_from_oof(
    oof_by_person: Dict[str, List[Dict[str, Any]]],
    model_type: str,
    smoother_type: str = "moving_window",
    window_sec: float = 5.0,
    threshold: float = 0.60,
    away_threshold_sec: float = 60.0,
    cooldown_sec: float = 60.0,
    fps: float = 5.0,
    use_enhanced: bool = True,
    calibrate: bool = False,
    mirror_augment: bool = False,
) -> Dict[str, Any]:
    """Score one (smoother, window, threshold) config on cached out-of-fold probabilities."""
    fold_base_f1: List[float] = []
    fold_raw_f1: List[float] = []
    fold_smooth_f1: List[float] = []

    total_false_alerts = 0
    total_true_alerts = 0
    total_attending_secs = 0
    total_episodes = 0
    total_missed = 0
    all_latencies: List[float] = []

    for held_out in sorted(oof_by_person.keys()):
        person_gt: List[np.ndarray] = []
        person_base: List[np.ndarray] = []
        person_raw: List[np.ndarray] = []
        person_smooth: List[np.ndarray] = []

        for sess in oof_by_person[held_out]:
            res = _evaluate_session_chronologically(
                seconds=sess["seconds"],
                labels=sess["labels"],
                probs_away=sess["probs_away"],
                baseline_preds=sess["baseline_preds"],
                smoother_type=smoother_type,
                window_sec=window_sec,
                threshold=threshold,
                away_threshold_sec=away_threshold_sec,
                cooldown_sec=cooldown_sec,
                fps=fps,
            )
            person_gt.append(res["gt_sec"])
            person_base.append(res["base_sec_pred"])
            person_raw.append(res["raw_sec_pred"])
            person_smooth.append(res["smooth_sec_pred"])

            total_false_alerts += res["false_alerts"]
            total_true_alerts += res["true_alerts"]
            total_attending_secs += res["genuine_attending_secs"]
            total_episodes += res["total_long_episodes"]
            total_missed += res["missed_episodes"]
            all_latencies.extend(res["latencies"])

        y_true = np.concatenate(person_gt)
        y_base = np.concatenate(person_base)
        y_raw = np.concatenate(person_raw)
        y_smooth = np.concatenate(person_smooth)

        fold_base_f1.append(float(f1_score(y_true, y_base, pos_label=1, zero_division=0)))
        fold_raw_f1.append(float(f1_score(y_true, y_raw, pos_label=1, zero_division=0)))
        fold_smooth_f1.append(float(f1_score(y_true, y_smooth, pos_label=1, zero_division=0)))

    attending_hours = total_attending_secs / 3600.0
    false_alerts_per_hr = (
        float(total_false_alerts / attending_hours) if attending_hours > 0 else 0.0
    )

    return {
        "model_type": model_type,
        "smoother_type": smoother_type,
        "window_sec": window_sec,
        "threshold": threshold,
        "away_threshold_sec": away_threshold_sec,
        "use_enhanced": use_enhanced,
        "calibrate": calibrate,
        "mirror_augment": mirror_augment,
        "num_folds": len(oof_by_person),
        "baseline_mean_f1": float(np.mean(fold_base_f1)),
        "baseline_std_f1": float(np.std(fold_base_f1)),
        "raw_mean_f1": float(np.mean(fold_raw_f1)),
        "raw_std_f1": float(np.std(fold_raw_f1)),
        "cv_mean_f1": float(np.mean(fold_smooth_f1)),
        "cv_std_f1": float(np.std(fold_smooth_f1)),
        "delta_vs_baseline": float(np.mean(fold_smooth_f1) - np.mean(fold_base_f1)),
        "false_alerts": total_false_alerts,
        "true_alerts": total_true_alerts,
        "attending_hours": attending_hours,
        "false_alerts_per_hr": false_alerts_per_hr,
        "total_long_episodes": total_episodes,
        "missed_episodes": total_missed,
        "mean_latency_sec": float(np.mean(all_latencies)) if all_latencies else float("nan"),
    }


def run_lopo_experiment(
    df: pd.DataFrame,
    model_type: str = "logreg",
    smoother_type: str = "moving_window",
    window_sec: float = 5.0,
    threshold: float = 0.60,
    away_threshold_sec: float = 60.0,
    cooldown_sec: float = 60.0,
    fps: float = 5.0,
    use_enhanced: bool = True,
    calibrate: bool = False,
    calib_sec: float = 10.0,
    hyperparams: Optional[Dict[str, Any]] = None,
    mirror_augment: bool = True,
) -> Dict[str, Any]:
    """Convenience single-config LOPO evaluation."""
    oof = compute_oof_predictions(
        df=df,
        model_type=model_type,
        use_enhanced=use_enhanced,
        calibrate=calibrate,
        calib_sec=calib_sec,
        hyperparams=hyperparams,
        mirror_augment=mirror_augment,
    )
    return evaluate_from_oof(
        oof_by_person=oof,
        model_type=model_type,
        smoother_type=smoother_type,
        window_sec=window_sec,
        threshold=threshold,
        away_threshold_sec=away_threshold_sec,
        cooldown_sec=cooldown_sec,
        fps=fps,
        use_enhanced=use_enhanced,
        calibrate=calibrate,
        mirror_augment=mirror_augment,
    )


def append_experiment_log(
    result: Dict[str, Any],
    log_path: Path = Path("logs/experiments.csv"),
    extra_note: str = "",
) -> str:
    """Append one evaluation run to logs/experiments.csv using the strict schema."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not log_path.exists() or log_path.stat().st_size == 0

    run_id = f"run_{uuid.uuid4().hex[:8]}"
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    hyperparams_str = json.dumps(
        {
            "tau": result["threshold"],
            "enhanced": result["use_enhanced"],
            "calibrated": result["calibrate"],
            "mirrored": result.get("mirror_augment", False),
        },
        separators=(",", ":"),
    )
    notes_parts = [
        f"base_f1={result['baseline_mean_f1']:.3f}",
        f"raw_f1={result['raw_mean_f1']:.3f}",
        f"delta={result['delta_vs_baseline']:+.3f}",
        f"missed={result['missed_episodes']}/{result['total_long_episodes']}",
    ]
    if extra_note:
        notes_parts.append(extra_note)

    row = {
        "run_id": run_id,
        "timestamp": timestamp,
        "model_type": result["model_type"],
        "hyperparams": hyperparams_str,
        "smoother_type": result["smoother_type"],
        "window_sec": result["window_sec"],
        "away_threshold_sec": result["away_threshold_sec"],
        "cv_mean_f1": round(result["cv_mean_f1"], 4),
        "cv_std_f1": round(result["cv_std_f1"], 4),
        "false_alerts_per_hr": round(result["false_alerts_per_hr"], 3),
        "notes": "; ".join(notes_parts),
    }

    with log_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_HEADERS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    return run_id


def print_result_table(results: Sequence[Dict[str, Any]]) -> None:
    print("\n=== Leave-One-Person-Out Evaluation Results ===")
    header = (
        f"{'Model':<10} {'Smoother':<14} {'Win(s)':>6} {'Tau':>5} "
        f"{'Base F1':>8} {'Raw F1':>8} {'Smth F1':>13} {'Delta':>7} "
        f"{'FA/hr':>6} {'Missed':>7} {'Lat(s)':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        lat_str = f"{r['mean_latency_sec']:.1f}" if not np.isnan(r["mean_latency_sec"]) else "-"
        smth_str = f"{r['cv_mean_f1']:.3f}+/-{r['cv_std_f1']:.3f}"
        missed_str = f"{r['missed_episodes']}/{r['total_long_episodes']}"
        print(
            f"{r['model_type']:<10} {r['smoother_type']:<14} {r['window_sec']:>6.1f} "
            f"{r['threshold']:>5.2f} {r['baseline_mean_f1']:>8.3f} {r['raw_mean_f1']:>8.3f} "
            f"{smth_str:>13} {r['delta_vs_baseline']:>+7.3f} {r['false_alerts_per_hr']:>6.2f} "
            f"{missed_str:>7} {lat_str:>7}"
        )
    print()


def freeze_model(
    df: pd.DataFrame,
    best_cfg: Dict[str, Any],
    model_path: Path = Path("models/attention_clf.joblib"),
    config_path: Path = Path("models/config.json"),
    cooldown_sec: float = 60.0,
    fps: float = 5.0,
    calib_sec: float = 10.0,
) -> None:
    """Train final classifier on ALL sessions and export joblib + JSON config."""
    if best_cfg["calibrate"]:
        parts = [
            _apply_unsupervised_session_calibration(sdf.sort_values("frame_idx"), calib_sec=calib_sec)
            for (_, _), sdf in df.groupby(["person_id", "session_id"], sort=False)
        ]
        train_df = pd.concat(parts, ignore_index=True)
    else:
        train_df = df

    mirror_augment = bool(best_cfg.get("mirror_augment", False))
    clf = AttentionClassifier(
        model_type=best_cfg["model_type"],
        use_enhanced=best_cfg["use_enhanced"],
        mirror_augment=mirror_augment,
    )
    clf.fit(train_df)
    config = {
        "smoother_type": best_cfg["smoother_type"],
        "window_sec": best_cfg["window_sec"],
        "threshold": best_cfg["threshold"],
        "away_threshold_sec": best_cfg["away_threshold_sec"],
        "cooldown_sec": cooldown_sec,
        "fps": fps,
        "calibrate": best_cfg["calibrate"],
        "mirror_augment": mirror_augment,
        "cv_mean_f1": round(best_cfg["cv_mean_f1"], 4),
        "false_alerts_per_hr": round(best_cfg["false_alerts_per_hr"], 3),
    }
    m_path, c_path = clf.save(model_path=model_path, config_path=config_path, config=config)
    print(f"[evaluate] Frozen model saved -> {m_path} and {c_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LOPO chronological evaluation for FocusCam.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/features/all_sessions.csv"),
        help="Path to extracted feature CSV.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["logreg", "mlp", "xgb"],
        choices=["logreg", "mlp", "xgb", "threshold"],
        help="Model types to evaluate.",
    )
    parser.add_argument(
        "--smoothers",
        nargs="+",
        default=["moving_window", "hmm"],
        choices=["moving_window", "hmm"],
        help="Smoothers to evaluate.",
    )
    parser.add_argument(
        "--windows",
        nargs="+",
        type=float,
        default=[5.0],
        help="Window lengths in seconds (use --sweep for 3, 5, 10).",
    )
    parser.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=[0.60],
        help="Probability thresholds tau (use --sweep for 0.50, 0.60, 0.70).",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Run full grid over windows [3, 5, 10] and thresholds [0.50, 0.60, 0.70].",
    )
    parser.add_argument("--away-threshold-sec", type=float, default=60.0)
    parser.add_argument("--cooldown-sec", type=float, default=60.0)
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument(
        "--core-only",
        action="store_true",
        help="Use only core 5 features (for ablation vs enhanced features).",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Apply unsupervised per-session neutral posture calibration.",
    )
    parser.add_argument("--calib-sec", type=float, default=10.0)
    parser.add_argument(
        "--mirror-augment",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Augment training folds with horizontally reflected left/right poses (default: enabled).",
    )
    parser.add_argument(
        "--split-by",
        type=str,
        default="person",
        choices=["person", "session"],
        help="CV grouping: 'person' for LOPO (official) or 'session' for single-person testing.",
    )
    parser.add_argument("--log-csv", type=Path, default=Path("logs/experiments.csv"))
    parser.add_argument("--no-log", action="store_true", help="Do not append to experiments.csv.")
    parser.add_argument("--note", type=str, default="", help="Optional note for experiments.csv.")
    parser.add_argument(
        "--freeze",
        action="store_true",
        help="Train best evaluated config on all data and save to models/attention_clf.joblib.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data.exists():
        raise FileNotFoundError(
            f"Feature CSV not found: {args.data}. Run scripts/extract_batch.py or "
            "scripts/generate_dummy_folds.py first."
        )

    df = pd.read_csv(args.data)
    windows = [3.0, 5.0, 10.0] if args.sweep else args.windows
    thresholds = [0.50, 0.60, 0.70] if args.sweep else args.thresholds
    use_enhanced = not args.core_only

    results: List[Dict[str, Any]] = []
    for model_type in args.models:
        oof = compute_oof_predictions(
            df=df,
            model_type=model_type,
            use_enhanced=use_enhanced,
            calibrate=args.calibrate,
            calib_sec=args.calib_sec,
            split_by=args.split_by,
            mirror_augment=args.mirror_augment,
        )
        for smoother_type in args.smoothers:
            for win in windows:
                for tau in thresholds:
                    res = evaluate_from_oof(
                        oof_by_person=oof,
                        model_type=model_type,
                        smoother_type=smoother_type,
                        window_sec=win,
                        threshold=tau,
                        away_threshold_sec=args.away_threshold_sec,
                        cooldown_sec=args.cooldown_sec,
                        fps=args.fps,
                        use_enhanced=use_enhanced,
                        calibrate=args.calibrate,
                        mirror_augment=args.mirror_augment,
                    )
                    results.append(res)
                    if not args.no_log:
                        append_experiment_log(res, log_path=args.log_csv, extra_note=args.note)

    print_result_table(results)

    feasible = [r for r in results if r["false_alerts_per_hr"] <= 1.0]
    pool = feasible if feasible else results
    best = max(
        pool,
        key=lambda r: (
            round(r["cv_mean_f1"], 4),
            -r["missed_episodes"],
            -r["false_alerts_per_hr"],
        ),
    )
    print(
        f"[evaluate] Best config: model={best['model_type']}, smoother={best['smoother_type']}, "
        f"window={best['window_sec']}s, tau={best['threshold']:.2f} | "
        f"F1={best['cv_mean_f1']:.3f} (+/-{best['cv_std_f1']:.3f}), "
        f"Delta={best['delta_vs_baseline']:+.3f}, FA/hr={best['false_alerts_per_hr']:.2f}"
    )

    if args.freeze:
        freeze_model(
            df=df,
            best_cfg=best,
            cooldown_sec=args.cooldown_sec,
            fps=args.fps,
            calib_sec=args.calib_sec,
        )


if __name__ == "__main__":
    main()
