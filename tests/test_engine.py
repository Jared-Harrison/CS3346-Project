import json
import time

import pytest

from focuscam import cli
from focuscam.attention import AttentionResult, Label, SimulatedDetector, load_detector
from focuscam.camera import DetectionSample, DetectionWorker
from focuscam.config import Config
from focuscam.engine import FocusEngine, format_duration
from focuscam.notifier import NtfyNotifier, RecordingNotifier, build_notifier
from focuscam.pomodoro import Phase
from focuscam.replay import load_csv, parse_label, replay
from focuscam.session_log import SessionLog
from focuscam.smoothing import AttentionState


def make_engine(clock, **cfg_kw):
    cfg_kw.setdefault("realert_interval_seconds", 0)
    cfg = Config(**cfg_kw)
    notifier = RecordingNotifier()
    return FocusEngine(cfg, notifier, clock=clock), notifier


def run(engine, clock, label, seconds, fps=5):
    """Feed `seconds` of identical detections at `fps`, ticking each frame."""
    for _ in range(int(seconds * fps)):
        clock.advance(1 / fps)
        engine.on_sample(DetectionSample(clock(), AttentionResult(label)))
        engine.tick()


def titles(notifier):
    return [t for t, _, _ in notifier.sent]


# --- Engine -----------------------------------------------------------------


def test_detection_only_during_running_work(clock):
    e, _ = make_engine(clock)
    assert not e.detection_active
    e.start()
    assert e.detection_active
    e.pause()
    assert not e.detection_active
    e.toggle()
    e.skip()  # -> break
    assert e.timer.phase == Phase.SHORT_BREAK and not e.detection_active


def test_alert_after_sixty_seconds_away(clock):
    e, n = make_engine(clock)
    e.start()
    run(e, clock, Label.ATTENDING, 10)
    assert e.tick().attention == AttentionState.ATTENDING
    run(e, clock, Label.AWAY, 50)
    assert n.sent == []
    run(e, clock, Label.AWAY, 15)  # smoothing delay ~2 s + 60 s threshold
    assert titles(n) == ["FocusCam: eyes back on your work"]
    assert n.sent[0][2] is True  # urgent
    snap = e.tick()
    assert snap.alert_active and snap.total_alerts == 1
    run(e, clock, Label.ATTENDING, 5)
    assert not e.tick().alert_active


def test_brief_glances_never_alert(clock):
    e, n = make_engine(clock)
    e.start()
    for _ in range(60):  # 10 min of 8 s focus + 2 s glance
        run(e, clock, Label.ATTENDING, 8)
        run(e, clock, Label.AWAY, 2)
    assert n.sent == []
    assert e.tick().total_alerts == 0
    assert e.tick().away_seconds < 5  # at most a short streak in progress


def test_no_alerts_during_break(clock):
    e, n = make_engine(clock, work_minutes=1, short_break_minutes=5)
    e.start()
    run(e, clock, Label.ATTENDING, 61)
    assert e.timer.phase == Phase.SHORT_BREAK
    assert titles(n) == ["FocusCam: break time"]
    run(e, clock, Label.AWAY, 120)
    assert titles(n) == ["FocusCam: break time"]


def test_away_streak_cleared_when_break_starts(clock):
    e, n = make_engine(clock, work_minutes=1, away_threshold_seconds=30)
    e.start()
    run(e, clock, Label.ATTENDING, 40)
    run(e, clock, Label.AWAY, 25)  # break starts at 60 s, before alert at ~42+30
    assert e.timer.phase == Phase.SHORT_BREAK
    assert e.monitor.away_since is None
    assert "FocusCam: eyes back on your work" not in titles(n)


def test_back_to_work_notification(clock):
    e, n = make_engine(clock, work_minutes=1, short_break_minutes=1)
    e.start()
    clock.advance(60)
    e.tick()
    clock.advance(60)
    e.tick()
    assert titles(n) == ["FocusCam: break time", "FocusCam: back to work"]


def test_phase_notifications_can_be_disabled(clock):
    e, n = make_engine(clock, work_minutes=1, notify_phase_changes=False)
    e.start()
    clock.advance(61)
    e.tick()
    assert n.sent == []


def test_camera_error_notifies_once(clock):
    e, n = make_engine(clock)
    e.start()
    for _ in range(5):
        e.on_sample(DetectionSample(clock(), error="Could not open camera 0"))
    assert titles(n) == ["FocusCam: camera unavailable"]
    assert e.tick().camera_error
    e.on_sample(DetectionSample(clock(), AttentionResult(Label.ATTENDING)))
    assert e.tick().camera_error is None


def test_stats_accumulate(clock):
    e, _ = make_engine(clock)
    e.start()
    run(e, clock, Label.ATTENDING, 30)
    run(e, clock, Label.AWAY, 30)
    s = e.tick()
    assert s.focus_seconds == pytest.approx(32, abs=2)
    assert s.away_total_seconds == pytest.approx(28, abs=2)
    assert 0.4 < s.focus_ratio < 0.6


def test_apply_config_changes_threshold(clock):
    e, n = make_engine(clock)
    e.start()
    e.apply_config(Config(away_threshold_seconds=10, realert_interval_seconds=0))
    run(e, clock, Label.AWAY, 15)
    assert len(n.sent) == 1


def test_session_log_written(clock, tmp_path):
    cfg = Config(work_minutes=1, realert_interval_seconds=0, away_threshold_seconds=5)
    log = SessionLog(str(tmp_path), clock)
    e = FocusEngine(cfg, RecordingNotifier(), log, clock=clock)
    e.start()
    run(e, clock, Label.AWAY, 10)
    e.close()
    text = log.path.read_text().splitlines()
    assert text[0] == "wall_time,session_s,event,phase,detail"
    events = [line.split(",")[2] for line in text[1:]]
    for expected in ("phase_change", "detection_on", "away_started", "alert", "app_closed"):
        assert expected in events


def test_format_duration():
    assert format_duration(5) == "5 s"
    assert format_duration(60) == "1 min"
    assert format_duration(125) == "2 min 5 s"


# --- Notifier ---------------------------------------------------------------


def test_ntfy_request():
    n = NtfyNotifier("https://ntfy.sh/", "my topic/x")
    req = n.build_request("FocusCam: hi", "You've been away 1 min", urgent=True)
    assert req.full_url == "https://ntfy.sh/my%20topic%2Fx"
    assert req.get_method() == "POST"
    assert req.data == "You've been away 1 min".encode()
    assert req.get_header("Priority") == "high"
    assert req.get_header("Title") == "FocusCam: hi"


def test_build_notifier_channels():
    assert build_notifier(Config(desktop_notifications=False)).notifiers == []
    n = build_notifier(Config(desktop_notifications=False, ntfy_topic="t"))
    assert len(n.notifiers) == 1 and isinstance(n.notifiers[0], NtfyNotifier)


# --- Detectors / worker -----------------------------------------------------


def test_load_detector_aliases_and_paths():
    assert isinstance(load_detector("simulated"), SimulatedDetector)
    assert isinstance(load_detector("focuscam.attention:SimulatedDetector"), SimulatedDetector)
    with pytest.raises(ValueError):
        load_detector("nonsense")


class FakeCapture:
    def __init__(self, ok=True):
        self.ok = ok
        self.released = False

    def isOpened(self):
        return self.ok

    def read(self):
        return True, object()

    def release(self):
        self.released = True


class CountingDetector:
    def __init__(self):
        self.frames = 0
        self.closed = False

    def predict(self, frame):
        assert frame is not None
        self.frames += 1
        return AttentionResult(Label.ATTENDING)

    def close(self):
        self.closed = True


def _drain(q):
    out = []
    while not q.empty():
        out.append(q.get_nowait())
    return out


def test_worker_runs_only_when_active_and_releases_camera():
    caps = []

    def factory(i):
        caps.append(FakeCapture())
        return caps[-1]

    det = CountingDetector()
    w = DetectionWorker(det, fps=50, capture_factory=factory)
    w.start()
    time.sleep(0.15)
    assert det.frames == 0 and not caps  # idle: camera never opened
    w.set_active(True)
    time.sleep(0.3)
    assert det.frames > 3
    assert all(s.result is not None for s in _drain(w.samples))
    w.set_active(False)
    time.sleep(0.4)
    assert caps[0].released
    w.stop()
    assert det.closed


def test_worker_reports_camera_open_failure():
    w = DetectionWorker(CountingDetector(), fps=50, capture_factory=lambda i: FakeCapture(ok=False))
    w.start()
    w.set_active(True)
    time.sleep(0.2)
    w.stop()
    samples = _drain(w.samples)
    assert samples and samples[0].error.startswith("Could not open camera")


def test_worker_with_simulated_detector_needs_no_camera():
    def factory(i):
        raise AssertionError("camera should not be opened")

    det = SimulatedDetector()
    det.away = True
    w = DetectionWorker(det, fps=50, capture_factory=factory)
    w.start()
    w.set_active(True)
    time.sleep(0.15)
    w.stop()
    samples = _drain(w.samples)
    assert samples and all(s.result.label == Label.AWAY for s in samples)


# --- Replay / CLI -----------------------------------------------------------


def write_csv(path, rows, truth=None):
    lines = ["time_s,label" + (",truth" if truth else "")]
    for i, lab in enumerate(rows):
        lines.append(f"{i},{lab}" + (f",{truth[i]}" if truth else ""))
    path.write_text("\n".join(lines) + "\n")


def test_parse_label():
    assert parse_label(" Away ") == Label.AWAY
    assert parse_label("0") == Label.ATTENDING
    with pytest.raises(ValueError):
        parse_label("maybe")


def test_replay_counts_alerts_and_false_alerts(tmp_path):
    # 10 min at 1 Hz: genuinely away 100-200 s; detector also wrongly says
    # away 300-400 s while the person is actually reading notes.
    preds, truth = [], []
    for t in range(600):
        truly_away = 100 <= t < 200
        preds.append("away" if truly_away or 300 <= t < 400 else "attending")
        truth.append("away" if truly_away else "attending")
    p = tmp_path / "s.csv"
    write_csv(p, preds, truth)
    res = replay(load_csv(p), Config(realert_interval_seconds=0))
    assert res.alerts == 2
    assert res.false_alerts == 1
    assert res.duration_seconds == 600
    assert res.attending_truth_seconds == 500
    assert res.false_alerts_per_hour == pytest.approx(1 / (500 / 3600))


def test_replay_cli_json(tmp_path, capsys):
    p = tmp_path / "s.csv"
    write_csv(p, ["away"] * 120)
    rc = cli.main(["replay", str(p), "--json", "--config", str(tmp_path / "none.json")])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out[0]["alerts"] == 1  # 2nd alert would be at 60 + 60 = 120 s; rows end at 119 s


def test_default_realert_every_60s_while_still_away(tmp_path):
    p = tmp_path / "s.csv"
    write_csv(p, ["away"] * 181)  # t = 0..180 s, continuously away
    res = replay(load_csv(p), Config())
    assert Config().realert_interval_seconds == 60
    assert res.alert_times == [60, 120, 180]


def test_replay_cli_bad_file(tmp_path, capsys):
    p = tmp_path / "bad.csv"
    p.write_text("foo,bar\n1,2\n")
    assert cli.main(["replay", str(p), "--config", str(tmp_path / "none.json")]) == 1


def test_cli_config_overrides(tmp_path):
    args = cli.build_parser().parse_args(
        ["run", "--work", "50", "--away-threshold", "30", "--no-log", "--config", str(tmp_path / "c.json")]
    )
    cfg = cli.resolve_config(args)
    assert cfg.work_minutes == 50 and cfg.away_threshold_seconds == 30
    assert cfg.session_log_dir == ""
    assert cfg.short_break_minutes == 5
