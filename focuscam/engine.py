from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, List, Optional

from .away_monitor import AwayMonitor, MonitorEvent, MonitorEventKind
from .camera import DetectionSample
from .config import Config
from .notifier import Notifier
from .pomodoro import Phase, PhaseChange, PomodoroTimer
from .session_log import SessionLog
from .smoothing import AttentionState, MovingWindowSmoother


@dataclass(frozen=True)
class EngineSnapshot:
    phase: Phase
    running: bool
    remaining_seconds: float
    phase_seconds: float
    attention: AttentionState
    detection_active: bool
    away_seconds: float
    alert_active: bool
    completed_work_blocks: int
    total_alerts: int
    focus_seconds: float  # work time observed as attending (smoothed)
    away_total_seconds: float  # work time observed as away (smoothed)
    camera_error: Optional[str]

    @property
    def focus_ratio(self) -> Optional[float]:
        total = self.focus_seconds + self.away_total_seconds
        return None if total <= 0 else self.focus_seconds / total


def format_duration(seconds: float) -> str:
    s = int(round(seconds))
    m, s = divmod(s, 60)
    if m and s:
        return f"{m} min {s} s"
    if m:
        return f"{m} min"
    return f"{s} s"


class FocusEngine:
    def __init__(
        self,
        config: Config,
        notifier: Notifier,
        session_log: Optional[SessionLog] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._clock = clock
        self.config = config
        self.notifier = notifier
        self.log = session_log or SessionLog(None, clock)
        self.timer = PomodoroTimer(
            work_seconds=config.work_seconds,
            short_break_seconds=config.short_break_seconds,
            long_break_seconds=config.long_break_seconds,
            work_blocks_before_long_break=config.work_blocks_before_long_break,
            auto_start_next_phase=config.auto_start_next_phase,
            clock=clock,
        )
        self.smoother = MovingWindowSmoother(
            window_seconds=config.smoothing_window_seconds,
            away_fraction=config.smoothing_away_fraction,
            stale_after_seconds=max(3.0, 5.0 / config.fps),
        )
        self.monitor = AwayMonitor(
            threshold_seconds=config.away_threshold_seconds,
            realert_interval_seconds=config.realert_interval_seconds,
        )
        # Callbacks for UI: called with each MonitorEvent / PhaseChange.
        self.monitor_listeners: List[Callable[[MonitorEvent], None]] = []
        self.phase_listeners: List[Callable[[PhaseChange], None]] = []

        self.focus_seconds = 0.0
        self.away_total_seconds = 0.0
        self.camera_error: Optional[str] = None
        self._camera_error_notified = False
        self._detection_was_active = False
        self._last_tick: Optional[float] = None
        self._attention = AttentionState.UNKNOWN

    # --- state --------------------------------------------------------------
    @property
    def detection_active(self) -> bool:
        """Detection only runs during a running work block."""
        return self.timer.phase == Phase.WORK and self.timer.is_running

    # --- controls -----------------------------------------------------------
    def start(self) -> None:
        self._apply(self.timer.start())

    def toggle(self) -> None:
        self._apply(self.timer.toggle())

    def pause(self) -> None:
        self.timer.pause()
        self._apply([])

    def skip(self) -> None:
        self._apply(self.timer.skip())

    def reset(self) -> None:
        self._apply(self.timer.reset())
        self.focus_seconds = 0.0
        self.away_total_seconds = 0.0

    def apply_config(self, config: Config, notifier: Optional[Notifier] = None) -> None:
        """Apply edited settings. The current phase keeps its end time; new
        durations take effect from the next phase. Detector, camera and fps
        changes need an app restart."""
        config.validate()
        self.config = config
        if notifier is not None:
            self.notifier = notifier
        t = self.timer
        t.work_seconds = config.work_seconds
        t.short_break_seconds = config.short_break_seconds
        t.long_break_seconds = config.long_break_seconds
        t.work_blocks_before_long_break = config.work_blocks_before_long_break
        t.auto_start_next_phase = config.auto_start_next_phase
        self.smoother.window_seconds = config.smoothing_window_seconds
        self.smoother.away_fraction = config.smoothing_away_fraction
        self.monitor.threshold_seconds = config.away_threshold_seconds
        self.monitor.realert_interval_seconds = config.realert_interval_seconds
        self.log.log("config_changed", t.phase.value)

    # --- inputs -------------------------------------------------------------
    def on_sample(self, sample: DetectionSample) -> None:
        if sample.error:
            self._on_camera_error(sample.error)
            return
        if sample.result is None:
            return
        if self.camera_error is not None:
            self.log.log("camera_ok", self.timer.phase.value)
        self.camera_error = None
        self._camera_error_notified = False
        if self.detection_active:
            self.smoother.add(sample.timestamp, sample.result.label)

    def tick(self) -> EngineSnapshot:
        self._apply(self.timer.update())
        now = self._clock()
        if self.detection_active:
            self._attention = self.smoother.state(now)
            self._handle_monitor_events(self.monitor.observe(self._attention, now))
            if self._last_tick is not None:
                dt = max(0.0, now - self._last_tick)
                if self._attention == AttentionState.ATTENDING:
                    self.focus_seconds += dt
                elif self._attention == AttentionState.AWAY:
                    self.away_total_seconds += dt
            self._last_tick = now
        else:
            self._attention = AttentionState.UNKNOWN
            self._last_tick = None
        return self.snapshot()

    def snapshot(self) -> EngineSnapshot:
        now = self._clock()
        t = self.timer
        phase_for_duration = Phase.WORK if t.phase == Phase.IDLE else t.phase
        return EngineSnapshot(
            phase=t.phase,
            running=t.is_running,
            remaining_seconds=t.remaining(),
            phase_seconds=t.duration(phase_for_duration),
            attention=self._attention,
            detection_active=self.detection_active,
            away_seconds=self.monitor.away_seconds(now),
            alert_active=self.monitor.alert_active,
            completed_work_blocks=t.completed_work_blocks,
            total_alerts=self.monitor.total_alerts,
            focus_seconds=self.focus_seconds,
            away_total_seconds=self.away_total_seconds,
            camera_error=self.camera_error,
        )

    def close(self) -> None:
        s = self.snapshot()
        self.log.log(
            "app_closed",
            s.phase.value,
            f"blocks={s.completed_work_blocks} alerts={s.total_alerts} "
            f"focus_s={s.focus_seconds:.0f} away_s={s.away_total_seconds:.0f}",
        )
        self.log.close()

    # --- internals ----------------------------------------------------------
    def _apply(self, changes: List[PhaseChange]) -> None:
        for ch in changes:
            self.log.log(
                "phase_change",
                ch.current.value,
                f"from={ch.previous.value} completed={ch.completed}",
            )
            for cb in self.phase_listeners:
                cb(ch)
        # After e.g. waking from sleep several phases may elapse at once;
        # only notify about where we ended up.
        if changes and self.config.notify_phase_changes:
            last = changes[-1]
            if last.completed:
                self._notify_phase(last)
        self._sync_detection()

    def _notify_phase(self, ch: PhaseChange) -> None:
        if ch.current.is_break:
            mins = format_duration(self.timer.duration(ch.current))
            self.notifier.notify(
                "FocusCam: break time",
                f"Work block done. Take a {mins} break.",
            )
        elif ch.current == Phase.WORK:
            msg = "Break's over. Time to focus."
            if not self.timer.is_running:
                msg += " Press Start when you're ready."
            self.notifier.notify("FocusCam: back to work", msg)

    def _sync_detection(self) -> None:
        active = self.detection_active
        if active == self._detection_was_active:
            return
        self._detection_was_active = active
        now = self._clock()
        if active:
            self.smoother.reset()
            self.log.log("detection_on", self.timer.phase.value)
        else:
            # Breaks / pauses: stop judging attention, drop any away streak.
            self.smoother.reset()
            self._handle_monitor_events(self.monitor.clear(now))
            self.log.log("detection_off", self.timer.phase.value)
        self._last_tick = None

    def _handle_monitor_events(self, events: List[MonitorEvent]) -> None:
        phase = self.timer.phase.value
        for ev in events:
            self.log.log(
                ev.kind.value, phase, f"away_s={ev.away_seconds:.1f} alerts={ev.alert_count}"
            )
            if ev.kind == MonitorEventKind.ALERT:
                self.notifier.notify(
                    "FocusCam: eyes back on your work",
                    f"You've been looking away for {format_duration(ev.away_seconds)}.",
                    urgent=True,
                )
            elif (
                ev.kind == MonitorEventKind.RETURNED
                and ev.alert_count > 0
                and self.config.notify_welcome_back
            ):
                self.notifier.notify("FocusCam: welcome back", "Nice, you're back on task.")
            for cb in self.monitor_listeners:
                cb(ev)

    def _on_camera_error(self, error: str) -> None:
        if self.camera_error != error:
            self.log.log("camera_error", self.timer.phase.value, error)
        self.camera_error = error
        if not self._camera_error_notified and self.detection_active:
            self._camera_error_notified = True
            self.notifier.notify(
                "FocusCam: camera unavailable",
                f"{error}. Attention tracking is paused; the timer keeps running.",
            )
