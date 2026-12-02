from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

from .attention import Label
from .away_monitor import AwayMonitor, MonitorEventKind
from .config import Config
from .smoothing import MovingWindowSmoother

Row = Tuple[float, Label, Optional[Label]]

_AWAY = {"away", "1", "true", "yes", "y"}
_ATTENDING = {"attending", "attend", "0", "false", "no", "n", "present"}
_TIME_COLS = ("time_s", "timestamp", "time", "t")
_LABEL_COLS = ("label", "pred", "prediction")
_TRUTH_COLS = ("truth", "ground_truth", "gt")


def parse_label(value: str) -> Label:
    v = value.strip().lower()
    if v in _AWAY:
        return Label.AWAY
    if v in _ATTENDING:
        return Label.ATTENDING
    raise ValueError(f"Unrecognised label {value!r}")


def _pick(header: Sequence[str], options: Sequence[str]) -> Optional[str]:
    lower = {h.strip().lower(): h for h in header}
    for opt in options:
        if opt in lower:
            return lower[opt]
    return None


def load_csv(path: Path) -> List[Row]:
    with Path(path).open(newline="") as fh:
        reader = csv.DictReader(fh)
        header = reader.fieldnames or []
        tcol = _pick(header, _TIME_COLS)
        lcol = _pick(header, _LABEL_COLS)
        gcol = _pick(header, _TRUTH_COLS)
        if tcol is None or lcol is None:
            raise ValueError(
                f"{path}: need a time column ({'/'.join(_TIME_COLS)}) "
                f"and a label column ({'/'.join(_LABEL_COLS)})"
            )
        rows: List[Row] = []
        for i, rec in enumerate(reader, start=2):
            try:
                truth = parse_label(rec[gcol]) if gcol and rec.get(gcol, "").strip() else None
                rows.append((float(rec[tcol]), parse_label(rec[lcol]), truth))
            except (ValueError, KeyError) as exc:
                raise ValueError(f"{path}:{i}: {exc}") from exc
    rows.sort(key=lambda r: r[0])
    return rows


@dataclass
class ReplayResult:
    duration_seconds: float
    alert_times: List[float] = field(default_factory=list)
    false_alert_times: Optional[List[float]] = None
    attending_truth_seconds: Optional[float] = None

    @property
    def alerts(self) -> int:
        return len(self.alert_times)

    @property
    def alerts_per_hour(self) -> float:
        return self.alerts / (self.duration_seconds / 3600) if self.duration_seconds > 0 else 0.0

    @property
    def false_alerts(self) -> Optional[int]:
        return None if self.false_alert_times is None else len(self.false_alert_times)

    @property
    def false_alerts_per_hour(self) -> Optional[float]:
        if self.false_alert_times is None or not self.attending_truth_seconds:
            return None
        return len(self.false_alert_times) / (self.attending_truth_seconds / 3600)


def replay(rows: Iterable[Row], cfg: Config) -> ReplayResult:
    rows = list(rows)
    if not rows:
        return ReplayResult(0.0)
    smoother = MovingWindowSmoother(cfg.smoothing_window_seconds, cfg.smoothing_away_fraction)
    monitor = AwayMonitor(cfg.away_threshold_seconds, cfg.realert_interval_seconds)
    has_truth = all(r[2] is not None for r in rows)

    alerts: List[float] = []
    false_alerts: List[float] = []
    for t, label, truth in rows:
        smoother.add(t, label)
        for ev in monitor.observe(smoother.state(t), t):
            if ev.kind == MonitorEventKind.ALERT:
                alerts.append(t)
                if truth == Label.ATTENDING:
                    false_alerts.append(t)

    times = [r[0] for r in rows]
    gaps = [b - a for a, b in zip(times, times[1:])]
    last_gap = sorted(gaps)[len(gaps) // 2] if gaps else 1.0  # median sample period
    gaps.append(last_gap)
    duration = sum(gaps)

    attending_truth = None
    if has_truth:
        attending_truth = sum(g for g, r in zip(gaps, rows) if r[2] == Label.ATTENDING)

    return ReplayResult(
        duration_seconds=duration,
        alert_times=alerts,
        false_alert_times=false_alerts if has_truth else None,
        attending_truth_seconds=attending_truth,
    )
