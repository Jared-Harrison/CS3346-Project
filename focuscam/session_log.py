from __future__ import annotations

import csv
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional, TextIO

FIELDS = ["wall_time", "session_s", "event", "phase", "detail"]


class SessionLog:
    def __init__(
        self,
        directory: Optional[str],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._clock = clock
        self._t0 = clock()
        self._fh: Optional[TextIO] = None
        self._writer = None
        self.path: Optional[Path] = None
        if directory:
            d = Path(directory).expanduser()
            d.mkdir(parents=True, exist_ok=True)
            self.path = d / f"focuscam_{datetime.now():%Y%m%d_%H%M%S}.csv"
            self._fh = self.path.open("w", newline="")
            self._writer = csv.writer(self._fh)
            self._writer.writerow(FIELDS)
            self._fh.flush()

    def log(self, event: str, phase: str = "", detail: str = "") -> None:
        if self._writer is None or self._fh is None:
            return
        self._writer.writerow(
            [
                datetime.now().isoformat(timespec="seconds"),
                f"{self._clock() - self._t0:.1f}",
                event,
                phase,
                detail,
            ]
        )
        self._fh.flush()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
            self._writer = None
