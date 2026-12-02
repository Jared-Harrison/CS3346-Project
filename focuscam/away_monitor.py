from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional

from .smoothing import AttentionState


class MonitorEventKind(str, Enum):
    AWAY_STARTED = "away_started"
    ALERT = "alert"
    RETURNED = "returned"  # user came back after an away streak
    CLEARED = "cleared"  # streak discarded because detection paused (break/pause)


@dataclass(frozen=True)
class MonitorEvent:
    kind: MonitorEventKind
    at: float
    away_seconds: float = 0.0
    # Alerts sent during this away streak (including this one, for ALERT).
    alert_count: int = 0


class AwayMonitor:
    def __init__(self, threshold_seconds: float = 60.0, realert_interval_seconds: float = 0.0):
        self.threshold_seconds = threshold_seconds
        self.realert_interval_seconds = realert_interval_seconds
        self.away_since: Optional[float] = None
        self.alert_count = 0
        self.total_alerts = 0

    @property
    def alert_active(self) -> bool:
        return self.away_since is not None and self.alert_count > 0

    def away_seconds(self, now: float) -> float:
        return 0.0 if self.away_since is None else max(0.0, now - self.away_since)

    def observe(self, state: AttentionState, now: float) -> List[MonitorEvent]:
        """Feed the current smoothed state; returns any events it triggers.

        UNKNOWN (no recent camera data) neither starts nor ends a streak.
        """
        events: List[MonitorEvent] = []
        if state == AttentionState.AWAY:
            if self.away_since is None:
                self.away_since = now
                self.alert_count = 0
                events.append(MonitorEvent(MonitorEventKind.AWAY_STARTED, now))
            away = now - self.away_since
            if away >= self._next_alert_at():
                self.alert_count += 1
                self.total_alerts += 1
                events.append(
                    MonitorEvent(MonitorEventKind.ALERT, now, away, self.alert_count)
                )
        elif state == AttentionState.ATTENDING and self.away_since is not None:
            events.append(
                MonitorEvent(
                    MonitorEventKind.RETURNED,
                    now,
                    now - self.away_since,
                    self.alert_count,
                )
            )
            self.away_since = None
            self.alert_count = 0
        return events

    def clear(self, now: float) -> List[MonitorEvent]:
        """Discard the current streak without counting it as a return."""
        if self.away_since is None:
            return []
        ev = MonitorEvent(
            MonitorEventKind.CLEARED, now, now - self.away_since, self.alert_count
        )
        self.away_since = None
        self.alert_count = 0
        return [ev]

    def _next_alert_at(self) -> float:
        if self.alert_count == 0:
            return self.threshold_seconds
        if self.realert_interval_seconds <= 0:
            return float("inf")
        return self.threshold_seconds + self.alert_count * self.realert_interval_seconds
