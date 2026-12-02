import json

import pytest

from focuscam.attention import Label
from focuscam.away_monitor import AwayMonitor, MonitorEventKind
from focuscam.config import Config
from focuscam.pomodoro import Phase, PomodoroTimer
from focuscam.smoothing import AttentionState, MovingWindowSmoother

A, W, U = AttentionState.AWAY, AttentionState.ATTENDING, AttentionState.UNKNOWN


# --- Pomodoro ---------------------------------------------------------------


def make_timer(clock, **kw):
    kw.setdefault("work_seconds", 25 * 60)
    kw.setdefault("short_break_seconds", 5 * 60)
    return PomodoroTimer(clock=clock, **kw)


def test_idle_shows_full_work_duration(clock):
    t = make_timer(clock)
    assert t.phase == Phase.IDLE
    assert t.remaining() == 25 * 60
    assert t.update() == []


def test_work_then_break_then_work(clock):
    t = make_timer(clock)
    changes = t.start()
    assert [c.current for c in changes] == [Phase.WORK]
    clock.advance(25 * 60 - 1)
    assert t.update() == []
    assert t.remaining() == pytest.approx(1)
    clock.advance(1)
    (ch,) = t.update()
    assert (ch.previous, ch.current, ch.completed) == (Phase.WORK, Phase.SHORT_BREAK, True)
    assert t.completed_work_blocks == 1
    assert t.remaining() == 5 * 60
    clock.advance(5 * 60)
    (ch,) = t.update()
    assert ch.current == Phase.WORK


def test_no_drift_when_update_is_late(clock):
    t = make_timer(clock)
    t.start()
    clock.advance(25 * 60 + 10)  # tick arrives 10 s late
    t.update()
    assert t.phase == Phase.SHORT_BREAK
    assert t.remaining() == pytest.approx(5 * 60 - 10)


def test_multiple_phases_elapse_at_once(clock):
    t = make_timer(clock)
    t.start()
    clock.advance(25 * 60 + 5 * 60 + 25 * 60 + 1)  # e.g. laptop asleep
    changes = t.update()
    assert [c.current for c in changes] == [Phase.SHORT_BREAK, Phase.WORK, Phase.SHORT_BREAK]
    assert t.completed_work_blocks == 2


def test_pause_and_resume(clock):
    t = make_timer(clock)
    t.start()
    clock.advance(60)
    t.pause()
    assert t.is_paused
    clock.advance(1000)
    assert t.remaining() == pytest.approx(24 * 60)
    assert t.update() == []
    t.resume()
    clock.advance(60)
    assert t.remaining() == pytest.approx(23 * 60)


def test_toggle(clock):
    t = make_timer(clock)
    t.toggle()
    assert t.is_running and t.phase == Phase.WORK
    t.toggle()
    assert t.is_paused
    t.toggle()
    assert t.is_running


def test_skip_does_not_count_block(clock):
    t = make_timer(clock)
    t.start()
    (ch,) = t.skip()
    assert ch.current == Phase.SHORT_BREAK and not ch.completed
    assert t.completed_work_blocks == 0
    assert t.remaining() == 5 * 60


def test_skip_while_paused_stays_paused(clock):
    t = make_timer(clock)
    t.start()
    t.pause()
    t.skip()
    assert t.phase == Phase.SHORT_BREAK and t.is_paused


def test_reset(clock):
    t = make_timer(clock)
    t.start()
    clock.advance(25 * 60)
    t.update()
    (ch,) = t.reset()
    assert ch.current == Phase.IDLE
    assert t.phase == Phase.IDLE and t.completed_work_blocks == 0
    assert t.reset() == []


def test_long_break_every_n_blocks(clock):
    t = make_timer(clock, long_break_seconds=15 * 60, work_blocks_before_long_break=2)
    t.start()
    phases = []
    for _ in range(4):
        clock.advance(t.remaining())
        phases += [c.current for c in t.update()]
    assert phases == [Phase.SHORT_BREAK, Phase.WORK, Phase.LONG_BREAK, Phase.WORK]


def test_no_auto_start_pauses_at_next_phase(clock):
    t = make_timer(clock, auto_start_next_phase=False)
    t.start()
    clock.advance(25 * 60 + 30)
    t.update()
    assert t.phase == Phase.SHORT_BREAK and t.is_paused
    assert t.remaining() == 5 * 60


# --- Smoothing --------------------------------------------------------------


def feed(s, start, labels, dt=0.2):
    t = start
    for lab in labels:
        s.add(t, lab)
        t += dt
    return t - dt


def test_smoother_unknown_without_data():
    assert MovingWindowSmoother().state(0.0) == U


def test_brief_glance_does_not_flip_state():
    s = MovingWindowSmoother(window_seconds=3.0, away_fraction=0.6)
    labels = [Label.ATTENDING] * 10 + [Label.AWAY] * 3 + [Label.ATTENDING] * 2
    last = feed(s, 0.0, labels)
    assert s.state(last) == W


def test_sustained_away_flips_state():
    s = MovingWindowSmoother(window_seconds=3.0, away_fraction=0.6)
    last = feed(s, 0.0, [Label.ATTENDING] * 15 + [Label.AWAY] * 15)
    assert s.state(last) == A


def test_stale_data_becomes_unknown():
    s = MovingWindowSmoother(window_seconds=3.0, stale_after_seconds=3.0)
    s.add(0.0, Label.AWAY)
    assert s.state(1.0) == A
    assert s.state(10.0) == U


def test_window_zero_passes_through():
    s = MovingWindowSmoother(window_seconds=0)
    s.add(0.0, Label.AWAY)
    assert s.state(0.0) == A
    s.add(0.2, Label.ATTENDING)
    assert s.state(0.2) == W


# --- Away monitor -----------------------------------------------------------


def kinds(events):
    return [e.kind for e in events]


def test_alert_after_threshold_only_once_without_realert():
    m = AwayMonitor(threshold_seconds=60, realert_interval_seconds=0)
    assert kinds(m.observe(A, 0)) == [MonitorEventKind.AWAY_STARTED]
    assert m.observe(A, 59.9) == []
    (ev,) = m.observe(A, 60)
    assert ev.kind == MonitorEventKind.ALERT and ev.alert_count == 1
    assert m.observe(A, 500) == []
    assert m.alert_active
    (ret,) = m.observe(W, 501)
    assert ret.kind == MonitorEventKind.RETURNED and ret.away_seconds == 501 and ret.alert_count == 1
    assert not m.alert_active


def test_realert_interval():
    m = AwayMonitor(threshold_seconds=60, realert_interval_seconds=120)
    m.observe(A, 0)
    times = [t for t in range(0, 400) if any(e.kind == MonitorEventKind.ALERT for e in m.observe(A, t))]
    assert times == [60, 180, 300]
    assert m.total_alerts == 3


def test_return_before_threshold_resets():
    m = AwayMonitor(threshold_seconds=60)
    m.observe(A, 0)
    m.observe(A, 50)
    m.observe(W, 51)
    m.observe(A, 52)
    assert m.observe(A, 100) == []  # only 48 s into the new streak
    assert kinds(m.observe(A, 112)) == [MonitorEventKind.ALERT]


def test_unknown_neither_starts_nor_ends_streak():
    m = AwayMonitor(threshold_seconds=60)
    assert m.observe(U, 0) == []
    m.observe(A, 1)
    assert m.observe(U, 30) == []
    assert m.away_since == 1
    assert kinds(m.observe(A, 61)) == [MonitorEventKind.ALERT]


def test_clear():
    m = AwayMonitor(threshold_seconds=60)
    assert m.clear(0) == []
    m.observe(A, 0)
    (ev,) = m.clear(30)
    assert ev.kind == MonitorEventKind.CLEARED
    assert m.away_since is None


# --- Config -----------------------------------------------------------------


def test_config_defaults_match_proposal():
    c = Config()
    assert (c.work_minutes, c.short_break_minutes, c.away_threshold_seconds, c.fps) == (25, 5, 60, 5)
    c.validate()


def test_config_roundtrip_and_unknown_keys(tmp_path):
    p = tmp_path / "c.json"
    Config(work_minutes=50, ntfy_topic="abc").save(p)
    data = json.loads(p.read_text())
    data["bogus"] = 1
    p.write_text(json.dumps(data))
    c = Config.load(p)
    assert c.work_minutes == 50 and c.ntfy_topic == "abc"


def test_config_missing_or_corrupt_uses_defaults(tmp_path):
    assert Config.load(tmp_path / "nope.json") == Config()
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert Config.load(bad) == Config()


@pytest.mark.parametrize(
    "kw", [{"work_minutes": 0}, {"away_threshold_seconds": -1}, {"smoothing_away_fraction": 1.5}]
)
def test_config_validation(kw):
    with pytest.raises(ValueError):
        Config(**kw).validate()
