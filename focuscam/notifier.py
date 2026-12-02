from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable, List, Protocol, Tuple

from .config import Config

log = logging.getLogger(__name__)


class Notifier(Protocol):
    def notify(self, title: str, message: str, urgent: bool = False) -> None: ...


def _in_background(fn: Callable[[], None]) -> None:
    def runner() -> None:
        try:
            fn()
        except Exception:  # noqa: BLE001 - notification failures must not crash the app
            log.exception("Notification failed")

    threading.Thread(target=runner, daemon=True, name="focuscam-notify").start()


def _applescript_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


# Text is passed through environment variables, never spliced into the script.
_WINDOWS_TOAST_PS = r"""
[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null
$t = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02)
$x = $t.GetElementsByTagName("text")
$x.Item(0).AppendChild($t.CreateTextNode($env:FOCUSCAM_TITLE)) > $null
$x.Item(1).AppendChild($t.CreateTextNode($env:FOCUSCAM_MESSAGE)) > $null
$appId = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe'
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($appId).Show([Windows.UI.Notifications.ToastNotification]::new($t))
"""


class DesktopNotifier:
    """Native OS notification (macOS, Windows, Linux)."""

    def __init__(self, sound: bool = True) -> None:
        self.sound = sound

    def notify(self, title: str, message: str, urgent: bool = False) -> None:
        _in_background(lambda: self._send(title, message, urgent))

    def _send(self, title: str, message: str, urgent: bool) -> None:
        if sys.platform == "darwin":
            script = (
                f"display notification {_applescript_str(message)} "
                f"with title {_applescript_str(title)}"
            )
            if self.sound:
                script += ' sound name "Glass"'
            subprocess.run(["osascript", "-e", script], check=False, capture_output=True, timeout=10)
        elif sys.platform == "win32":
            try:
                from plyer import notification  # type: ignore

                notification.notify(title=title, message=message, app_name="FocusCam", timeout=10)
                return
            except Exception:  # noqa: BLE001 - fall back to a PowerShell toast
                pass
            env = dict(os.environ, FOCUSCAM_TITLE=title, FOCUSCAM_MESSAGE=message)
            subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", _WINDOWS_TOAST_PS],
                env=env,
                check=False,
                capture_output=True,
                timeout=15,
            )
        elif shutil.which("notify-send"):
            cmd = ["notify-send", "-a", "FocusCam"]
            if urgent:
                cmd += ["-u", "critical"]
            subprocess.run(cmd + [title, message], check=False, capture_output=True, timeout=10)
        else:
            log.info("[notification] %s: %s", title, message)


class NtfyNotifier:
    """Phone push via ntfy (https://ntfy.sh or a self-hosted server).

    Subscribe to the same topic in the ntfy phone app. Topics on the public
    server are readable by anyone who knows the name, so use a hard-to-guess
    topic. Only the alert text is sent - never camera data.
    """

    def __init__(self, server: str, topic: str, timeout: float = 5.0) -> None:
        if not topic:
            raise ValueError("ntfy topic is required")
        self.url = f"{server.rstrip('/')}/{urllib.parse.quote(topic, safe='')}"
        self.timeout = timeout

    def notify(self, title: str, message: str, urgent: bool = False) -> None:
        _in_background(lambda: self._send(title, message, urgent))

    def build_request(self, title: str, message: str, urgent: bool) -> urllib.request.Request:
        headers = {
            # HTTP headers must be latin-1; drop anything else from the title.
            "Title": title.encode("latin-1", "ignore").decode("latin-1"),
            "Priority": "high" if urgent else "default",
            "Tags": "eyes" if urgent else "hourglass_flowing_sand",
        }
        return urllib.request.Request(
            self.url, data=message.encode("utf-8"), headers=headers, method="POST"
        )

    def _send(self, title: str, message: str, urgent: bool) -> None:
        req = self.build_request(title, message, urgent)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                resp.read()
        except urllib.error.URLError as exc:
            log.warning("ntfy push to %s failed: %s", self.url, exc)


class ConsoleNotifier:
    def notify(self, title: str, message: str, urgent: bool = False) -> None:
        print(f"\n*** {title}: {message}", flush=True)


class RecordingNotifier:
    """Keeps notifications in memory (tests, replay)."""

    def __init__(self) -> None:
        self.sent: List[Tuple[str, str, bool]] = []

    def notify(self, title: str, message: str, urgent: bool = False) -> None:
        self.sent.append((title, message, urgent))


class CompositeNotifier:
    def __init__(self, notifiers: List[Notifier]) -> None:
        self.notifiers = list(notifiers)

    def notify(self, title: str, message: str, urgent: bool = False) -> None:
        for n in self.notifiers:
            try:
                n.notify(title, message, urgent)
            except Exception:  # noqa: BLE001
                log.exception("Notifier %r failed", n)


def build_notifier(cfg: Config, console: bool = False) -> CompositeNotifier:
    notifiers: List[Notifier] = []
    if cfg.desktop_notifications:
        notifiers.append(DesktopNotifier(sound=cfg.sound))
    if cfg.phone_notifications and cfg.ntfy_topic.strip():
        notifiers.append(NtfyNotifier(cfg.ntfy_server, cfg.ntfy_topic.strip()))
    if console:
        notifiers.append(ConsoleNotifier())
    return CompositeNotifier(notifiers)
