from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import DEFAULT_CONFIG_PATH, Config, generate_ntfy_topic

SUBCOMMANDS = ("run", "replay", "test-notify", "config")
TEST_AWAY_THRESHOLD_SECONDS = 10.0


def _add_config_overrides(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("settings (override the config file for this run)")
    g.add_argument(
        "--detector", help="alias (model, face_presence, simulated) or module:ClassName"
    )
    g.add_argument("--camera", type=int, dest="camera_index")
    g.add_argument("--fps", type=float)
    g.add_argument("--work", type=float, dest="work_minutes", metavar="MIN")
    g.add_argument("--short-break", type=float, dest="short_break_minutes", metavar="MIN")
    g.add_argument("--long-break", type=float, dest="long_break_minutes", metavar="MIN")
    g.add_argument("--long-every", type=int, dest="work_blocks_before_long_break", metavar="N")
    g.add_argument("--away-threshold", type=float, dest="away_threshold_seconds", metavar="SEC")
    g.add_argument("--realert", type=float, dest="realert_interval_seconds", metavar="SEC")
    g.add_argument("--window", type=float, dest="smoothing_window_seconds", metavar="SEC")
    g.add_argument("--away-fraction", type=float, dest="smoothing_away_fraction")
    g.add_argument("--ntfy-topic", dest="ntfy_topic")
    g.add_argument("--ntfy-server", dest="ntfy_server")
    g.add_argument(
        "--no-desktop-notify", action="store_false", dest="desktop_notifications", default=None
    )
    g.add_argument("--no-log", action="store_true", help="don't write a session event log")
    g.add_argument("--save-config", action="store_true", help="persist these overrides")


_OVERRIDE_KEYS = (
    "detector",
    "camera_index",
    "fps",
    "work_minutes",
    "short_break_minutes",
    "long_break_minutes",
    "work_blocks_before_long_break",
    "away_threshold_seconds",
    "realert_interval_seconds",
    "smoothing_window_seconds",
    "smoothing_away_fraction",
    "ntfy_topic",
    "ntfy_server",
    "desktop_notifications",
)


def mmss(seconds: float) -> str:
    s = max(0, int(seconds + 0.999))
    return f"{s // 60:02d}:{s % 60:02d}"


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, default=None, help=f"default: {DEFAULT_CONFIG_PATH}")
    common.add_argument("-v", "--verbose", action="store_true")

    parser = argparse.ArgumentParser(
        prog="focuscam", description="Webcam attention-aware Pomodoro timer."
    )
    sub = parser.add_subparsers(dest="command")

    run = sub.add_parser("run", parents=[common], help="start FocusCam (default)")
    run.add_argument("--headless", action="store_true", help="no window; status in the terminal")
    run.add_argument(
        "-test",
        "--test",
        action="store_true",
        dest="test_mode",
        help=f"test startup: alert after {TEST_AWAY_THRESHOLD_SECONDS:g}s away instead of the "
        "configured threshold (not saved to the config file)",
    )
    _add_config_overrides(run)

    rp = sub.add_parser("replay", parents=[common], help="run alert logic over a predictions CSV")
    rp.add_argument("csv", type=Path, nargs="+", help="columns: time_s,label[,truth]")
    rp.add_argument("--json", action="store_true", help="machine-readable output")
    _add_config_overrides(rp)

    tn = sub.add_parser("test-notify", parents=[common], help="send a test notification")
    _add_config_overrides(tn)

    sub.add_parser("config", parents=[common], help="print config path and values")
    return parser


def resolve_config(args: argparse.Namespace) -> Config:
    cfg = Config.load(args.config)
    for key in _OVERRIDE_KEYS:
        val = getattr(args, key, None)
        if val is not None:
            setattr(cfg, key, val)
    if getattr(args, "no_log", False):
        cfg.session_log_dir = ""
    cfg.validate()
    if getattr(args, "save_config", False):
        path = cfg.save(args.config)
        print(f"Saved config to {path}")
    return cfg


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in SUBCOMMANDS + ("-h", "--help"):
        argv.insert(0, "run")
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        cfg = resolve_config(args)
    except ValueError as exc:
        print(f"Invalid settings: {exc}", file=sys.stderr)
        return 2

    if args.command == "config":
        print(f"# {args.config or DEFAULT_CONFIG_PATH}")
        print(json.dumps(asdict(cfg), indent=2))
        return 0
    if args.command in ("run", "test-notify"):
        ensure_phone_topic(cfg, args.config)
    if args.command == "test-notify":
        return cmd_test_notify(cfg)
    if args.command == "replay":
        return cmd_replay(cfg, args.csv, args.json)
    # Runtime-only overrides: applied to the running engine, never written to
    # the config file (not by --save-config, not by the Settings dialog).
    overrides: Dict[str, Any] = {}
    if args.test_mode:
        overrides["away_threshold_seconds"] = TEST_AWAY_THRESHOLD_SECONDS
        print(f"TEST MODE: away alert after {TEST_AWAY_THRESHOLD_SECONDS:g}s")
    return cmd_run(cfg, args.config, args.headless, overrides, test_mode=args.test_mode)


def ensure_phone_topic(cfg: Config, config_path: Optional[Path]) -> None:
    """Give phone notifications a topic, creating and saving one on first run.

    Only the topic is written to the config file, so one-off command-line
    overrides (e.g. -test) are never persisted.
    """
    if not cfg.phone_notifications:
        print("Phone notifications: off (enable in Settings)")
        return
    if not cfg.ntfy_topic.strip():
        stored = Config.load(config_path)
        if not stored.ntfy_topic.strip():
            stored.ntfy_topic = generate_ntfy_topic()
            stored.save(config_path)
        cfg.ntfy_topic = stored.ntfy_topic
    print(
        "Phone notifications: install the ntfy app and subscribe to topic "
        f"'{cfg.ntfy_topic.strip()}' ({cfg.ntfy_subscribe_url})"
    )


# --- commands ---------------------------------------------------------------


def cmd_test_notify(cfg: Config) -> int:
    from .notifier import build_notifier

    n = build_notifier(cfg, console=True)
    n.notify("FocusCam: test", "Notifications are working.", urgent=True)
    time.sleep(3)  # let background senders finish
    return 0


def cmd_replay(cfg: Config, paths: List[Path], as_json: bool) -> int:
    from .replay import load_csv, replay

    results = []
    for path in paths:
        try:
            res = replay(load_csv(path), cfg)
        except (OSError, ValueError) as exc:
            print(f"{path}: {exc}", file=sys.stderr)
            return 1
        results.append((path, res))

    if as_json:
        out = [
            {
                "file": str(p),
                "duration_s": r.duration_seconds,
                "alerts": r.alerts,
                "alert_times_s": r.alert_times,
                "alerts_per_hour": r.alerts_per_hour,
                "false_alerts": r.false_alerts,
                "attending_truth_s": r.attending_truth_seconds,
                "false_alerts_per_hour": r.false_alerts_per_hour,
            }
            for p, r in results
        ]
        print(json.dumps(out, indent=2))
        return 0

    print(
        f"threshold={cfg.away_threshold_seconds:g}s realert={cfg.realert_interval_seconds:g}s "
        f"window={cfg.smoothing_window_seconds:g}s fraction={cfg.smoothing_away_fraction:g}"
    )
    for p, r in results:
        line = (
            f"{p}: {r.duration_seconds / 60:.1f} min, {r.alerts} alerts "
            f"({r.alerts_per_hour:.2f}/h)"
        )
        if r.false_alerts is not None:
            fph = r.false_alerts_per_hour
            line += f", {r.false_alerts} false ({'n/a' if fph is None else f'{fph:.2f}'}/h of work)"
        print(line)
    return 0


def _build_runtime(cfg: Config, console_notify: bool, overrides: Dict[str, Any]):
    """Build engine + worker. ``overrides`` is updated in place with any
    runtime-only settings the detector needs; ``cfg`` itself is not modified."""
    from .attention import load_detector
    from .camera import DetectionWorker
    from .engine import FocusEngine
    from .notifier import build_notifier
    from .session_log import SessionLog

    detector = load_detector(cfg.detector)
    if getattr(detector, "self_smoothing", False):
        # The trained model already applies its tuned temporal smoother, so the
        # app uses its labels directly instead of smoothing twice.
        overrides["smoothing_window_seconds"] = 0.0
    cfg = replace(cfg, **overrides)
    worker = DetectionWorker(
        detector,
        camera_index=cfg.camera_index,
        fps=cfg.fps,
        release_when_idle=cfg.release_camera_when_idle,
    )
    log = SessionLog(cfg.session_log_dir or None)
    engine = FocusEngine(cfg, build_notifier(cfg, console=console_notify), log)
    if log.path:
        logging.getLogger("focuscam").info("Session log: %s", log.path)
    return engine, worker


def cmd_run(
    cfg: Config,
    config_path: Optional[Path],
    headless: bool,
    overrides: Optional[Dict[str, Any]] = None,
    test_mode: bool = False,
) -> int:
    overrides = dict(overrides or {})
    try:
        engine, worker = _build_runtime(cfg, console_notify=headless, overrides=overrides)
    except (
        ImportError,
        AttributeError,
        ValueError,
        TypeError,
        RuntimeError,
        FileNotFoundError,
    ) as exc:
        print(f"Could not load detector '{cfg.detector}': {exc}", file=sys.stderr)
        return 1
    worker.start()
    if headless:
        return _run_headless(engine, worker)
    try:
        from .gui import run_gui
    except ImportError as exc:  # e.g. Python built without Tk
        print(f"GUI unavailable ({exc}); falling back to --headless", file=sys.stderr)
        return _run_headless(engine, worker)
    run_gui(engine, worker, cfg, config_path, test_mode=test_mode, overrides=overrides)
    return 0


def _run_headless(engine, worker) -> int:
    import queue

    engine.start()
    print("FocusCam running headless. Ctrl+C to quit.")
    try:
        while True:
            while True:
                try:
                    engine.on_sample(worker.samples.get_nowait())
                except queue.Empty:
                    break
            s = engine.tick()
            worker.set_active(engine.detection_active)
            att = s.attention.value if s.detection_active else "paused"
            if s.camera_error and s.detection_active:
                att = "camera error"
            line = (
                f"[{s.phase.title:<11}] {mmss(s.remaining_seconds)}  {att:<12} "
                f"away {int(s.away_seconds):>3}s  blocks {s.completed_work_blocks}  "
                f"alerts {s.total_alerts}"
            )
            print("\r" + line.ljust(78), end="", flush=True)
            time.sleep(0.25)
    except KeyboardInterrupt:
        print()
    finally:
        worker.stop()
        engine.close()
    s = engine.snapshot()
    print(
        f"Done. Work blocks: {s.completed_work_blocks}, alerts: {s.total_alerts}, "
        f"focused {s.focus_seconds / 60:.1f} min, away {s.away_total_seconds / 60:.1f} min."
    )
    return 0
