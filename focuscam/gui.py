"""Tkinter desktop window: timer, attention status, alerts, settings."""

from __future__ import annotations

import queue
import tkinter as tk
from dataclasses import replace
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any, Callable, Dict, Optional, Tuple

from .attention import SimulatedDetector
from .away_monitor import MonitorEvent, MonitorEventKind
from .camera import DetectionWorker
from .config import Config, generate_ntfy_topic
from .engine import EngineSnapshot, FocusEngine
from .notifier import build_notifier
from .pomodoro import Phase
from .smoothing import AttentionState

POLL_MS = 200

PHASE_COLORS = {
    Phase.IDLE: "#5b6472",
    Phase.WORK: "#c0392b",
    Phase.SHORT_BREAK: "#2e8b57",
    Phase.LONG_BREAK: "#2c6fbb",
}
STATE_COLORS = {
    AttentionState.ATTENDING: "#2ea043",
    AttentionState.AWAY: "#d64545",
    AttentionState.UNKNOWN: "#9aa0a6",
}


def mmss(seconds: float) -> str:
    s = max(0, int(seconds + 0.999))  # round up so 24:59.2 shows 25:00
    return f"{s // 60:02d}:{s % 60:02d}"


# (label, field name, type) for the settings dialog.
SETTINGS_FIELDS: Tuple[Tuple[str, str, type], ...] = (
    ("Work (min)", "work_minutes", float),
    ("Short break (min)", "short_break_minutes", float),
    ("Long break (min)", "long_break_minutes", float),
    ("Long break every N blocks (0 = never)", "work_blocks_before_long_break", int),
    ("Auto-start next phase", "auto_start_next_phase", bool),
    ("Alert after away for (s)", "away_threshold_seconds", float),
    ("Repeat alert every (s, 0 = once)", "realert_interval_seconds", float),
    ("Smoothing window (s, 0 = off)", "smoothing_window_seconds", float),
    ("Smoothing away fraction (0-1]", "smoothing_away_fraction", float),
    ("Desktop notifications", "desktop_notifications", bool),
    ("Notification sound", "sound", bool),
    ("Notify on phase changes", "notify_phase_changes", bool),
    ("Notify when back after an alert", "notify_welcome_back", bool),
    ("Phone notifications (ntfy app)", "phone_notifications", bool),
    ("ntfy server", "ntfy_server", str),
    ("ntfy topic (blank = off)", "ntfy_topic", str),
    ("Detector (restart needed)", "detector", str),
    ("Camera index (restart needed)", "camera_index", int),
)


class FocusCamApp:
    def __init__(
        self,
        root: tk.Tk,
        engine: FocusEngine,
        worker: DetectionWorker,
        config: Config,
        config_path: Optional[Path],
        test_mode: bool = False,
        overrides: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.root = root
        self.engine = engine
        self.worker = worker
        # self.config is the persisted config (what Settings shows and saves);
        # overrides are runtime-only (e.g. -test) and re-applied on every save.
        self.config = config
        self.overrides: Dict[str, Any] = dict(overrides or {})
        self.config_path = config_path
        self._closing = False

        root.title("FocusCam - TEST MODE" if test_mode else "FocusCam")
        root.resizable(False, False)
        root.protocol("WM_DELETE_WINDOW", self.quit)
        root.bind("<space>", lambda _e: self.toggle())

        outer = tk.Frame(root, padx=20, pady=16)
        outer.pack()

        if test_mode:
            tk.Label(
                outer,
                text=f"TEST MODE - alert after {engine.monitor.threshold_seconds:g} s away",
                bg="#f0ad4e",
                fg="black",
                font=("Helvetica", 11, "bold"),
                padx=8,
                pady=3,
            ).pack(fill="x", pady=(0, 8))

        self._camera_view: Optional[CameraView] = None
        if callable(getattr(worker.detector, "latest_preview", None)):
            try:
                self._camera_view = CameraView(outer, worker.detector)
            except ImportError:  # Pillow missing: run without the camera view
                self._camera_view = None

        self.phase_var = tk.StringVar()
        self.phase_label = tk.Label(outer, textvariable=self.phase_var, font=("Helvetica", 16, "bold"))
        self.phase_label.pack()

        self.time_var = tk.StringVar()
        tk.Label(outer, textvariable=self.time_var, font=("Helvetica", 60)).pack()

        self.progress = ttk.Progressbar(outer, length=340, maximum=1000, mode="determinate")
        self.progress.pack(pady=(0, 10))

        status = tk.Frame(outer)
        status.pack()
        self.dot = tk.Canvas(status, width=16, height=16, highlightthickness=0)
        self._dot_id = self.dot.create_oval(
            2, 2, 14, 14, fill=STATE_COLORS[AttentionState.UNKNOWN], width=0
        )
        self.dot.pack(side="left", padx=(0, 6))
        self.status_var = tk.StringVar()
        tk.Label(status, textvariable=self.status_var, font=("Helvetica", 13)).pack(side="left")

        self.away_var = tk.StringVar()
        tk.Label(outer, textvariable=self.away_var, fg="#666").pack()

        self.banner = tk.Label(
            outer,
            text="You've been looking away. Eyes back on your work!",
            bg="#d64545",
            fg="white",
            font=("Helvetica", 13, "bold"),
            padx=10,
            pady=6,
        )
        self._banner_shown = False

        self.stats_var = tk.StringVar()
        self.stats_label = tk.Label(outer, textvariable=self.stats_var, fg="#444")
        self.stats_label.pack(pady=(8, 8))

        buttons = tk.Frame(outer)
        buttons.pack()
        self.start_btn = ttk.Button(buttons, text="Start", width=9, command=self.toggle)
        self.start_btn.grid(row=0, column=0, padx=3)
        ttk.Button(buttons, text="Skip", width=7, command=self.skip).grid(row=0, column=1, padx=3)
        ttk.Button(buttons, text="Reset", width=7, command=self.reset).grid(row=0, column=2, padx=3)
        ttk.Button(buttons, text="Settings", width=8, command=self.open_settings).grid(
            row=0, column=3, padx=3
        )

        if isinstance(worker.detector, SimulatedDetector):
            self.sim_var = tk.BooleanVar(value=False)
            ttk.Checkbutton(
                outer,
                text="Simulate looking away (demo detector)",
                variable=self.sim_var,
                command=lambda: setattr(worker.detector, "away", self.sim_var.get()),
            ).pack(pady=(10, 0))

        self.phone_var = tk.StringVar()
        tk.Label(outer, textvariable=self.phone_var, fg="#555", font=("Helvetica", 11)).pack(
            pady=(10, 0)
        )
        self._update_phone_label()

        tk.Label(
            outer,
            text="Camera runs only during focus blocks. Frames are never saved.",
            fg="#888",
            font=("Helvetica", 10),
        ).pack(pady=(10, 0))

        engine.monitor_listeners.append(self._on_monitor_event)
        self._poll()

    # --- controls -----------------------------------------------------------
    def toggle(self) -> None:
        self.engine.toggle()
        self._refresh()

    def skip(self) -> None:
        self.engine.skip()
        self._refresh()

    def reset(self) -> None:
        if self.engine.timer.phase != Phase.IDLE and not messagebox.askyesno(
            "Reset", "Stop the current session and reset the timer?", parent=self.root
        ):
            return
        self.engine.reset()
        self._refresh()

    def quit(self) -> None:
        if self._closing:
            return
        self._closing = True
        self.worker.stop()
        self.engine.close()
        self.root.destroy()

    # --- loop ---------------------------------------------------------------
    def _poll(self) -> None:
        if self._closing:
            return
        while True:
            try:
                sample = self.worker.samples.get_nowait()
            except queue.Empty:
                break
            self.engine.on_sample(sample)
        self._refresh()
        self.root.after(POLL_MS, self._poll)

    def _refresh(self) -> None:
        snap = self.engine.tick()
        self.worker.set_active(self.engine.detection_active)
        self._render(snap)

    def _on_monitor_event(self, ev: MonitorEvent) -> None:
        if ev.kind == MonitorEventKind.ALERT:
            self.root.bell()

    def _render(self, s: EngineSnapshot) -> None:
        title = s.phase.title
        if s.phase != Phase.IDLE and not s.running:
            title += " (paused)"
        self.phase_var.set(title)
        self.phase_label.configure(fg=PHASE_COLORS[s.phase])
        self.time_var.set(mmss(s.remaining_seconds))
        done = 0.0 if s.phase == Phase.IDLE else 1 - s.remaining_seconds / max(1e-9, s.phase_seconds)
        self.progress["value"] = int(done * 1000)

        self.start_btn.configure(
            text="Pause" if s.running else ("Start" if s.phase == Phase.IDLE else "Resume")
        )

        grey = STATE_COLORS[AttentionState.UNKNOWN]
        if s.camera_error and s.detection_active:
            status, color = f"Camera problem: {s.camera_error}", grey
        elif s.detection_active:
            status = {
                AttentionState.ATTENDING: "Focused",
                AttentionState.AWAY: "Looking away",
                AttentionState.UNKNOWN: "Starting camera...",
            }[s.attention]
            color = STATE_COLORS[s.attention]
        elif s.phase.is_break:
            status, color = "On break - detection paused", grey
        elif s.phase == Phase.IDLE:
            status, color = "Press Start (or Space) to begin", grey
        else:
            status, color = "Paused - detection off", grey
        self.status_var.set(status)
        self.dot.itemconfigure(self._dot_id, fill=color)

        if s.away_seconds > 0:
            self.away_var.set(
                f"Away for {int(s.away_seconds)} s "
                f"(alert at {int(self.engine.monitor.threshold_seconds)} s)"
            )
        else:
            self.away_var.set("")

        if s.alert_active and not self._banner_shown:
            self.banner.pack(before=self.stats_label, pady=(6, 0), fill="x")
            self._banner_shown = True
        elif not s.alert_active and self._banner_shown:
            self.banner.pack_forget()
            self._banner_shown = False

        ratio = s.focus_ratio
        focus = "-" if ratio is None else f"{ratio:.0%}"
        self.stats_var.set(
            f"Blocks done: {s.completed_work_blocks}   Alerts: {s.total_alerts}   Focused: {focus}"
        )

        if self._camera_view is not None:
            if s.camera_error and s.detection_active:
                self._camera_view.show_message(f"Camera problem:\n{s.camera_error}")
            elif s.detection_active:
                self._camera_view.show_live()
            elif s.phase.is_break:
                self._camera_view.show_message("Camera off - on break")
            elif s.phase == Phase.IDLE:
                self._camera_view.show_message("Camera starts with the focus block")
            else:
                self._camera_view.show_message("Camera off - paused")

    # --- settings -----------------------------------------------------------
    def open_settings(self) -> None:
        SettingsDialog(self.root, self.config, self._apply_settings)

    def _update_phone_label(self) -> None:
        cfg = self.config
        if cfg.phone_notifications and cfg.ntfy_topic.strip():
            text = f"Phone alerts: subscribe to '{cfg.ntfy_topic.strip()}' in the ntfy app"
        else:
            text = "Phone alerts: off (turn on in Settings)"
        self.phone_var.set(text)

    def _apply_settings(self, cfg: Config) -> None:
        restart = (cfg.detector, cfg.camera_index) != (self.config.detector, self.config.camera_index)
        if cfg.phone_notifications and not cfg.ntfy_topic.strip():
            cfg = replace(cfg, ntfy_topic=generate_ntfy_topic())
        self.config = cfg
        self._update_phone_label()
        self.engine.apply_config(replace(cfg, **self.overrides), build_notifier(cfg))
        path = cfg.save(self.config_path)
        msg = f"Saved to {path}."
        if restart:
            msg += "\nDetector/camera changes take effect after restarting FocusCam."
        messagebox.showinfo("Settings", msg, parent=self.root)


class CameraView:
    """Live camera panel fed from the detector's in-RAM annotated preview."""

    WIDTH, HEIGHT = 360, 203

    def __init__(self, parent: tk.Widget, detector: Any) -> None:
        from PIL import Image, ImageTk  # optional dependency (Pillow)

        self._Image = Image
        self._ImageTk = ImageTk
        self._detector = detector
        self._blank = ImageTk.PhotoImage(Image.new("RGB", (self.WIDTH, self.HEIGHT), "#22262b"))
        self._photo: Any = None
        self._last_frame: Any = None
        self._message: Optional[str] = None
        self.label = tk.Label(
            parent,
            image=self._blank,
            compound="center",
            fg="#d0d4d9",
            font=("Helvetica", 13),
            bd=0,
        )
        self.label.pack(pady=(0, 10))

    def show_live(self) -> None:
        frame = self._detector.latest_preview()
        if frame is None:
            self._set_message("Starting camera...")
            return
        if frame is self._last_frame:
            return  # no new frame since the last poll
        self._last_frame = frame
        self._message = None
        self._photo = self._ImageTk.PhotoImage(self._Image.fromarray(frame))
        self.label.configure(image=self._photo, text="")

    def show_message(self, text: str) -> None:
        # Drop the last frame so a stale image never shows when detection resumes.
        clear = getattr(self._detector, "clear_preview", None)
        if callable(clear):
            clear()
        self._last_frame = None
        self._photo = None
        self._set_message(text)

    def _set_message(self, text: str) -> None:
        if text != self._message:
            self._message = text
            self.label.configure(image=self._blank, text=text)


class SettingsDialog:
    def __init__(self, parent: tk.Tk, config: Config, on_save: Callable[[Config], None]) -> None:
        self.config = config
        self.on_save = on_save
        self.win = tk.Toplevel(parent)
        self.win.title("FocusCam settings")
        self.win.resizable(False, False)
        self.win.transient(parent)

        frm = tk.Frame(self.win, padx=16, pady=12)
        frm.pack()
        self.vars: Dict[str, Tuple[tk.Variable, type]] = {}
        for row, (label, name, typ) in enumerate(SETTINGS_FIELDS):
            value = getattr(config, name)
            if typ is bool:
                var: tk.Variable = tk.BooleanVar(value=value)
                ttk.Checkbutton(frm, text=label, variable=var).grid(
                    row=row, column=0, columnspan=2, sticky="w", pady=2
                )
            else:
                var = tk.StringVar(value=str(value))
                tk.Label(frm, text=label).grid(row=row, column=0, sticky="w", pady=2)
                ttk.Entry(frm, textvariable=var, width=28).grid(
                    row=row, column=1, sticky="w", padx=(8, 0)
                )
            self.vars[name] = (var, typ)

        btns = tk.Frame(frm)
        btns.grid(row=len(SETTINGS_FIELDS), column=0, columnspan=2, pady=(12, 0))
        ttk.Button(btns, text="Send test notification", command=self._test).pack(side="left", padx=4)
        ttk.Button(btns, text="Cancel", command=self.win.destroy).pack(side="left", padx=4)
        ttk.Button(btns, text="Save", command=self._save).pack(side="left", padx=4)
        self.win.grab_set()

    def _collect(self) -> Optional[Config]:
        values: Dict[str, Any] = {}
        for name, (var, typ) in self.vars.items():
            raw = var.get()
            try:
                values[name] = raw if typ in (bool, str) else typ(str(raw).strip())
            except ValueError:
                messagebox.showerror("Settings", f"Invalid value for {name}: {raw!r}", parent=self.win)
                return None
        cfg = replace(self.config, **values)
        try:
            cfg.validate()
        except ValueError as exc:
            messagebox.showerror("Settings", str(exc), parent=self.win)
            return None
        return cfg

    def _test(self) -> None:
        cfg = self._collect()
        if cfg is None:
            return
        n = build_notifier(cfg)
        if not n.notifiers:
            messagebox.showwarning("Settings", "All notification channels are off.", parent=self.win)
            return
        n.notify("FocusCam: test", "Notifications are working.", urgent=True)

    def _save(self) -> None:
        cfg = self._collect()
        if cfg is None:
            return
        self.win.destroy()
        self.on_save(cfg)


def run_gui(
    engine: FocusEngine,
    worker: DetectionWorker,
    config: Config,
    config_path: Optional[Path],
    test_mode: bool = False,
    overrides: Optional[Dict[str, Any]] = None,
) -> None:
    root = tk.Tk()
    FocusCamApp(
        root, engine, worker, config, config_path, test_mode=test_mode, overrides=overrides
    )
    root.mainloop()
