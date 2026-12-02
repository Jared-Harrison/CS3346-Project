"""User settings, persisted as JSON in ``~/.focuscam/config.json``."""

from __future__ import annotations

import json
import logging
import secrets
from dataclasses import asdict, dataclass, fields
from pathlib import Path

log = logging.getLogger(__name__)

DEFAULT_CONFIG_DIR = Path.home() / ".focuscam"
DEFAULT_CONFIG_PATH = DEFAULT_CONFIG_DIR / "config.json"


def generate_ntfy_topic() -> str:
    """Random, hard-to-guess ntfy topic (public-server topics are readable by
    anyone who knows the name)."""
    return "focuscam-" + secrets.token_hex(8)


@dataclass
class Config:
    # --- Pomodoro -----------------------------------------------------------
    work_minutes: float = 25.0
    short_break_minutes: float = 5.0
    long_break_minutes: float = 15.0
    # Take a long break after this many work blocks. 0 disables long breaks
    # (plain 25/5 cycle, as in the proposal's minimum deliverable).
    work_blocks_before_long_break: int = 0
    # Start the next phase automatically when one ends. If False the timer
    # pauses at the start of the next phase until the user resumes it.
    auto_start_next_phase: bool = True

    # --- Detection ----------------------------------------------------------
    # Dotted path "package.module:ClassName" of the attention detector, or one
    # of the built-in aliases: "model" (trained classifier in src/, default),
    # "face_presence" (baseline), "simulated" (manual checkbox, no camera).
    detector: str = "model"
    # OpenCV device index. 2 = FaceTime HD camera on the dev Mac (0 is the OBS
    # virtual camera there); the order shifts when cameras are added/removed.
    camera_index: int = 2
    fps: float = 5.0
    # Moving-window vote smoothing. Set smoothing_window_seconds to 0 to use
    # the detector's labels directly (e.g. if the model does its own HMM).
    smoothing_window_seconds: float = 3.0
    smoothing_away_fraction: float = 0.6
    # Release the webcam during breaks / pauses (camera light goes off).
    release_camera_when_idle: bool = True

    # --- Alerts -------------------------------------------------------------
    away_threshold_seconds: float = 60.0
    # Repeat the alert every N seconds while the user stays away (0 = once).
    realert_interval_seconds: float = 60.0
    notify_phase_changes: bool = True
    notify_welcome_back: bool = False
    desktop_notifications: bool = True
    sound: bool = True
    # ntfy push notifications to your phone (install the ntfy app and
    # subscribe to ntfy_topic). When enabled and the topic is blank, a private
    # random topic is generated on first run and saved to the config file.
    phone_notifications: bool = True
    ntfy_server: str = "https://ntfy.sh"
    ntfy_topic: str = ""

    # --- Logging ------------------------------------------------------------
    # Event log CSV per session (no frames are ever stored). Empty disables.
    session_log_dir: str = str(DEFAULT_CONFIG_DIR / "sessions")

    # ------------------------------------------------------------------------
    @property
    def work_seconds(self) -> float:
        return self.work_minutes * 60.0

    @property
    def short_break_seconds(self) -> float:
        return self.short_break_minutes * 60.0

    @property
    def long_break_seconds(self) -> float:
        return self.long_break_minutes * 60.0

    def validate(self) -> None:
        """Raise ValueError if any setting is out of range."""
        positive = ("work_minutes", "short_break_minutes", "long_break_minutes", "fps")
        for name in positive:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0")
        non_negative = (
            "away_threshold_seconds",
            "realert_interval_seconds",
            "smoothing_window_seconds",
            "work_blocks_before_long_break",
            "camera_index",
        )
        for name in non_negative:
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        if not 0.0 < self.smoothing_away_fraction <= 1.0:
            raise ValueError("smoothing_away_fraction must be in (0, 1]")

    # --- persistence --------------------------------------------------------
    @classmethod
    def load(cls, path: Path | None = None) -> "Config":
        path = path or DEFAULT_CONFIG_PATH
        if not path.exists():
            return cls()
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("Could not read config %s (%s); using defaults", path, exc)
            return cls()
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            log.warning("Ignoring unknown config keys: %s", ", ".join(sorted(unknown)))
        cfg = cls(**{k: v for k, v in data.items() if k in known})
        cfg.validate()
        return cfg

    @property
    def ntfy_subscribe_url(self) -> str:
        return f"{self.ntfy_server.rstrip('/')}/{self.ntfy_topic.strip()}"

    def save(self, path: Path | None = None) -> Path:
        path = path or DEFAULT_CONFIG_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")
        return path
