from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

from .attention import AttentionResult, requires_camera

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class DetectionSample:
    timestamp: float  # monotonic clock time the frame was captured
    result: Optional[AttentionResult] = None
    error: Optional[str] = None


def _open_cv2_capture(index: int) -> Any:
    import cv2

    return cv2.VideoCapture(index)


class DetectionWorker:
    def __init__(
        self,
        detector: Any,
        camera_index: int = 0,
        fps: float = 5.0,
        release_when_idle: bool = True,
        clock: Callable[[], float] = time.monotonic,
        capture_factory: Callable[[int], Any] = _open_cv2_capture,
    ) -> None:
        self.detector = detector
        self.camera_index = camera_index
        self.interval = 1.0 / fps
        self.release_when_idle = release_when_idle
        self._clock = clock
        self._capture_factory = capture_factory
        self._needs_camera = requires_camera(detector)

        self.samples: "queue.Queue[DetectionSample]" = queue.Queue(maxsize=256)
        self._active = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="focuscam-camera")
        self._cap: Any = None

    # --- control ------------------------------------------------------------
    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        self._active.set()  # wake the loop if it is idling
        if self._thread.is_alive():
            self._thread.join(timeout)

    def set_active(self, active: bool) -> None:
        if active:
            self._active.set()
        else:
            self._active.clear()

    @property
    def active(self) -> bool:
        return self._active.is_set()

    # --- loop ---------------------------------------------------------------
    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                if not self._active.is_set():
                    if self.release_when_idle:
                        self._release()
                    self._active.wait(0.25)
                    continue
                t0 = self._clock()
                self._step(t0)
                self._stop.wait(max(0.0, self.interval - (self._clock() - t0)))
        finally:
            self._release()
            close = getattr(self.detector, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001
                    log.exception("Detector close() failed")

    def _step(self, t0: float) -> None:
        frame = None
        if self._needs_camera:
            if self._cap is None:
                cap = self._capture_factory(self.camera_index)
                if cap is None or not cap.isOpened():
                    if cap is not None:
                        cap.release()
                    self._emit(DetectionSample(t0, error=f"Could not open camera {self.camera_index}"))
                    self._stop.wait(2.0)
                    return
                self._cap = cap
            ok, frame = self._cap.read()
            if not ok or frame is None:
                self._release()
                self._emit(DetectionSample(t0, error="Camera read failed"))
                self._stop.wait(1.0)
                return
        try:
            result = self.detector.predict(frame)
        except Exception as exc:  # noqa: BLE001 - keep running if the model errors
            log.exception("Detector predict() failed")
            self._emit(DetectionSample(t0, error=f"Detector error: {exc}"))
            return
        finally:
            del frame  # never kept beyond this call
        self._emit(DetectionSample(t0, result=result))

    def _emit(self, sample: DetectionSample) -> None:
        try:
            self.samples.put_nowait(sample)
        except queue.Full:
            # Consumer is behind; drop the oldest sample.
            try:
                self.samples.get_nowait()
            except queue.Empty:
                pass
            self.samples.put_nowait(sample)

    def _release(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None
