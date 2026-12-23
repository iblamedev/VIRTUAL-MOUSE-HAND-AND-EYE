"""Threaded webcam capture with frame IDs, capture timestamps, and MJPG/FPS negotiation."""

import threading
import time
import cv2


class ThreadedCamera:
    """Continuously grabs frames in a background thread with monotonic frame IDs."""

    def __init__(self, src: int = 0, width: int = 1280, height: int = 720, fps: int = 60):
        self.cap = cv2.VideoCapture(src)
        # T9: Prefer MJPG for high-FPS 720p USB webcams & disable dynamic framerate if supported
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        try:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        self.actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.actual_fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        fourcc_int = int(self.cap.get(cv2.CAP_PROP_FOURCC))
        self.actual_fourcc = "".join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4))
        print(
            f"[Camera] Negotiated: {self.actual_width}x{self.actual_height} @ {self.actual_fps:.1f} FPS "
            f"(FOURCC={self.actual_fourcc!r})"
        )

        self._lock = threading.Lock()
        self._ret, self._frame = self.cap.read()
        self._frame_id = 1 if self._ret and self._frame is not None else 0
        self._capture_ts = time.perf_counter()
        self._running = False
        self._thread: threading.Thread | None = None

    def start(self) -> "ThreadedCamera":
        if self._running:
            return self
        self._running = True
        self._thread = threading.Thread(target=self._update, daemon=True)
        self._thread.start()
        return self

    def _update(self) -> None:
        while self._running:
            ret, frame = self.cap.read()
            if not ret or frame is None:
                continue
            ts = time.perf_counter()
            with self._lock:
                self._ret = ret
                self._frame = frame
                self._frame_id += 1
                self._capture_ts = ts

    def read(self):
        with self._lock:
            if self._frame is None:
                return False, None
            return self._ret, self._frame.copy()

    def read_latest(self) -> tuple[bool, object, int, float]:
        """Return (ret, frame_copy, frame_id, capture_timestamp)."""
        with self._lock:
            if self._frame is None:
                return False, None, 0, 0.0
            return self._ret, self._frame.copy(), self._frame_id, self._capture_ts

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.cap.release()
