from __future__ import annotations

from collections import deque
from enum import Enum
from typing import Deque, Tuple

from .attention import Label


class AttentionState(str, Enum):
    ATTENDING = "attending"
    AWAY = "away"
    UNKNOWN = "unknown"  # no recent observations (camera off, paused, error)


class MovingWindowSmoother:
    def __init__(
        self,
        window_seconds: float = 3.0,
        away_fraction: float = 0.6,
        stale_after_seconds: float = 3.0,
    ) -> None:
        self.window_seconds = window_seconds
        self.away_fraction = away_fraction
        # If no observation arrives for this long, the state becomes UNKNOWN.
        self.stale_after_seconds = max(stale_after_seconds, window_seconds)
        self._obs: Deque[Tuple[float, bool]] = deque()  # (timestamp, is_away)
        self._last_time: float | None = None

    def reset(self) -> None:
        self._obs.clear()
        self._last_time = None

    def add(self, timestamp: float, label: Label) -> None:
        self._obs.append((timestamp, label == Label.AWAY))
        self._last_time = timestamp
        self._evict(timestamp)

    def state(self, now: float) -> AttentionState:
        if self._last_time is None or now - self._last_time > self.stale_after_seconds:
            return AttentionState.UNKNOWN
        self._evict(now)
        if not self._obs:
            return AttentionState.UNKNOWN
        if self.window_seconds <= 0:
            # Pass-through: latest label wins.
            return AttentionState.AWAY if self._obs[-1][1] else AttentionState.ATTENDING
        away = sum(1 for _, a in self._obs if a)
        if away / len(self._obs) >= self.away_fraction:
            return AttentionState.AWAY
        return AttentionState.ATTENDING

    def _evict(self, now: float) -> None:
        if self.window_seconds <= 0:
            # Keep only the most recent observation.
            while len(self._obs) > 1:
                self._obs.popleft()
            return
        cutoff = now - self.window_seconds
        while self._obs and self._obs[0][0] <= cutoff:
            self._obs.popleft()
