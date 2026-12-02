from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable, List, Optional


class Phase(str, Enum):
    IDLE = "idle"
    WORK = "work"
    SHORT_BREAK = "short_break"
    LONG_BREAK = "long_break"

    @property
    def is_break(self) -> bool:
        return self in (Phase.SHORT_BREAK, Phase.LONG_BREAK)

    @property
    def title(self) -> str:
        return {
            Phase.IDLE: "Ready",
            Phase.WORK: "Focus",
            Phase.SHORT_BREAK: "Short break",
            Phase.LONG_BREAK: "Long break",
        }[self]


@dataclass(frozen=True)
class PhaseChange:
    previous: Phase
    current: Phase
    at: float
    # True if the previous phase ran its full length, False if skipped/reset.
    completed: bool


class PomodoroTimer:
    def __init__(
        self,
        work_seconds: float = 25 * 60,
        short_break_seconds: float = 5 * 60,
        long_break_seconds: float = 15 * 60,
        work_blocks_before_long_break: int = 0,
        auto_start_next_phase: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.work_seconds = work_seconds
        self.short_break_seconds = short_break_seconds
        self.long_break_seconds = long_break_seconds
        self.work_blocks_before_long_break = work_blocks_before_long_break
        self.auto_start_next_phase = auto_start_next_phase
        self._clock = clock

        self.phase: Phase = Phase.IDLE
        self.completed_work_blocks = 0
        self._running = False
        self._deadline: Optional[float] = None  # set while running
        self._remaining: float = 0.0  # set while paused

    # --- queries ------------------------------------------------------------
    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def is_paused(self) -> bool:
        return self.phase != Phase.IDLE and not self._running

    def duration(self, phase: Phase) -> float:
        return {
            Phase.IDLE: 0.0,
            Phase.WORK: self.work_seconds,
            Phase.SHORT_BREAK: self.short_break_seconds,
            Phase.LONG_BREAK: self.long_break_seconds,
        }[phase]

    def remaining(self) -> float:
        if self.phase == Phase.IDLE:
            return self.work_seconds
        if self._running:
            assert self._deadline is not None
            return max(0.0, self._deadline - self._clock())
        return self._remaining

    # --- controls -----------------------------------------------------------
    def start(self) -> List[PhaseChange]:
        """Start a session from idle, or resume if paused."""
        if self.phase == Phase.IDLE:
            now = self._clock()
            self._enter(Phase.WORK, start_time=now, running=True)
            return [PhaseChange(Phase.IDLE, Phase.WORK, now, completed=False)]
        self.resume()
        return []

    def pause(self) -> None:
        if not self._running:
            return
        self._remaining = self.remaining()
        self._running = False
        self._deadline = None

    def resume(self) -> None:
        if self._running or self.phase == Phase.IDLE:
            return
        self._deadline = self._clock() + self._remaining
        self._running = True

    def toggle(self) -> List[PhaseChange]:
        if self._running:
            self.pause()
            return []
        return self.start()

    def skip(self) -> List[PhaseChange]:
        """End the current phase now and move to the next one.

        The running/paused state is kept: skipping while paused leaves the
        next phase paused at its full length.
        """
        if self.phase == Phase.IDLE:
            return self.start()
        now = self._clock()
        prev = self.phase
        nxt = self._next_phase(completed=False)
        self._enter(nxt, start_time=now, running=self._running)
        return [PhaseChange(prev, nxt, now, completed=False)]

    def reset(self) -> List[PhaseChange]:
        prev = self.phase
        self.phase = Phase.IDLE
        self.completed_work_blocks = 0
        self._running = False
        self._deadline = None
        self._remaining = 0.0
        if prev == Phase.IDLE:
            return []
        return [PhaseChange(prev, Phase.IDLE, self._clock(), completed=False)]

    def update(self) -> List[PhaseChange]:
        """Advance through any phases whose time has run out."""
        changes: List[PhaseChange] = []
        now = self._clock()
        while self._running and self._deadline is not None and now >= self._deadline:
            end = self._deadline
            prev = self.phase
            nxt = self._next_phase(completed=True)
            # Next phase starts exactly when the previous ended (no drift).
            self._enter(nxt, start_time=end, running=self.auto_start_next_phase)
            changes.append(PhaseChange(prev, nxt, end, completed=True))
        return changes

    # --- internals ----------------------------------------------------------
    def _next_phase(self, completed: bool) -> Phase:
        if self.phase == Phase.WORK:
            if completed:
                self.completed_work_blocks += 1
            n = self.work_blocks_before_long_break
            if completed and n > 0 and self.completed_work_blocks % n == 0:
                return Phase.LONG_BREAK
            return Phase.SHORT_BREAK
        return Phase.WORK

    def _enter(self, phase: Phase, start_time: float, running: bool) -> None:
        self.phase = phase
        dur = self.duration(phase)
        if running:
            self._running = True
            self._deadline = start_time + dur
        else:
            self._running = False
            self._deadline = None
            self._remaining = dur
