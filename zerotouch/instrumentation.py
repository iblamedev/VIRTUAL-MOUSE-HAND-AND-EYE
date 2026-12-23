"""Phase 0 instrumentation: per-stage timing, debug skeleton overlay, .npz recorder & replay."""

from collections import deque
from datetime import datetime
from pathlib import Path
import time

import cv2
import numpy as np

from .gestures import HandState

# Standard MediaPipe 21-landmark hand bone connections
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


class StageTimer:
    """Rolling-window per-stage latency tracker in milliseconds."""

    STAGES = ("capture", "preprocess", "detect", "gesture", "render", "show")

    def __init__(self, window: int = 30):
        self.samples: dict[str, deque[float]] = {k: deque(maxlen=window) for k in self.STAGES}

    def record(self, stage: str, dt_sec: float) -> None:
        if stage in self.samples:
            self.samples[stage].append(dt_sec * 1000.0)

    def means_ms(self) -> dict[str, float]:
        return {k: (sum(v) / len(v) if v else 0.0) for k, v in self.samples.items()}


class LandmarkRecorder:
    """Records MediaPipe landmarks, world landmarks, handedness, confidence, and timestamps to .npz."""

    def __init__(self, out_dir: str | Path = "recordings"):
        self.out_dir = Path(out_dir)
        self.active = False
        self._frames: list[dict] = []

    def toggle(self) -> Path | None:
        if self.active:
            return self.stop()
        self.start()
        return None

    def start(self) -> None:
        self._frames.clear()
        self.active = True

    def add(
        self,
        timestamp: float,
        width: int,
        height: int,
        hand_landmarks: list | None,
        hand_world_landmarks: list | None,
        handedness: list | None,
    ) -> None:
        if not self.active:
            return
        lms = []
        worlds = []
        labels = []
        confs = []
        if hand_landmarks:
            for idx, lm_list in enumerate(hand_landmarks):
                lms.append([[lm.x, lm.y, lm.z] for lm in lm_list])
                if hand_world_landmarks and idx < len(hand_world_landmarks):
                    worlds.append([[wlm.x, wlm.y, wlm.z] for wlm in hand_world_landmarks[idx]])
                else:
                    worlds.append([[0.0, 0.0, 0.0] for _ in lm_list])
                if handedness and idx < len(handedness) and handedness[idx]:
                    labels.append(handedness[idx][0].category_name)
                    confs.append(float(handedness[idx][0].score))
                else:
                    labels.append("Right")
                    confs.append(1.0)
        self._frames.append({
            "timestamp": timestamp,
            "width": width,
            "height": height,
            "landmarks": np.array(lms, dtype=np.float32) if lms else np.zeros((0, 21, 3), dtype=np.float32),
            "world": np.array(worlds, dtype=np.float32) if worlds else np.zeros((0, 21, 3), dtype=np.float32),
            "handedness": np.array(labels, dtype=object),
            "confidence": np.array(confs, dtype=np.float32),
        })

    def stop(self) -> Path | None:
        self.active = False
        if not self._frames:
            return None
        self.out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.out_dir / f"rec_{stamp}.npz"
        np.savez_compressed(
            path,
            timestamps=np.array([f["timestamp"] for f in self._frames], dtype=np.float64),
            width=np.int32(self._frames[0]["width"]),
            height=np.int32(self._frames[0]["height"]),
            landmarks=np.array([f["landmarks"] for f in self._frames], dtype=object),
            world=np.array([f["world"] for f in self._frames], dtype=object),
            handedness=np.array([f["handedness"] for f in self._frames], dtype=object),
            confidence=np.array([f["confidence"] for f in self._frames], dtype=object),
        )
        self._frames.clear()
        return path


class _LM:
    __slots__ = ("x", "y", "z")

    def __init__(self, x: float, y: float, z: float):
        self.x, self.y, self.z = float(x), float(y), float(z)


class LandmarkReplayer:
    """Replays recorded .npz landmarks frame-by-frame."""

    def __init__(self, npz_path: str | Path):
        data = np.load(npz_path, allow_pickle=True)
        self.timestamps = data["timestamps"]
        self.width = int(data["width"])
        self.height = int(data["height"])
        self.landmarks = data["landmarks"]
        self.world = data["world"]
        self.handedness = data["handedness"]
        self.confidence = data["confidence"]
        self.idx = 0

    def __len__(self) -> int:
        return len(self.timestamps)

    def next_frame(self):
        if len(self.timestamps) == 0:
            return None
        i = self.idx
        self.idx = (self.idx + 1) % len(self.timestamps)
        lms = [[_LM(p[0], p[1], p[2]) for p in hand] for hand in self.landmarks[i]]
        worlds = [[_LM(p[0], p[1], p[2]) for p in hand] for hand in self.world[i]]
        labels = list(self.handedness[i])
        confs = [float(c) for c in self.confidence[i]]
        return float(self.timestamps[i]), lms, worlds, labels, confs


def draw_debug_overlay(
    frame: np.ndarray,
    raw_landmarks: list | None,
    hands: list[HandState],
    confidences: list[float],
    stage_ms: dict[str, float],
    recording: bool = False,
) -> None:
    """Draw 21-point skeleton (green bones, red joints), ID/handedness/confidence, pinch bar, and stage ms."""
    h, w = frame.shape[:2]

    if raw_landmarks:
        for idx, lm_list in enumerate(raw_landmarks):
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in lm_list]
            for a, b in HAND_CONNECTIONS:
                cv2.line(frame, pts[a], pts[b], (60, 235, 90), 2, lineType=cv2.LINE_AA)
            for px, py in pts:
                cv2.circle(frame, (px, py), 4, (40, 40, 255), -1, lineType=cv2.LINE_AA)

            if idx < len(hands):
                hd = hands[idx]
                conf = hd.confidence if hd.confidence else (confidences[idx] if idx < len(confidences) else 1.0)
                pinch_strength = hd.pinch_strength
                bx, by = max(10, pts[0][0] - 60), max(30, pts[0][1] + 18)
                label = f"ID:{hd.id or hd.hand_index} {hd.handedness} {hd.gesture.value} ({conf:.2f})"
                cv2.putText(frame, label, (bx, by), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
                # pinch_strength bar
                bar_w = 110
                cv2.rectangle(frame, (bx, by + 6), (bx + bar_w, by + 16), (40, 40, 48), -1)
                fill_w = int(bar_w * pinch_strength)
                bar_col = (0, 255, 140) if hd.is_pinching else (0, 210, 255)
                cv2.rectangle(frame, (bx, by + 6), (bx + fill_w, by + 16), bar_col, -1)

    # Per-stage latency box (top-right)
    lines = [
        f"cap: {stage_ms.get('capture', 0):.1f}ms  pre: {stage_ms.get('preprocess', 0):.1f}ms",
        f"det: {stage_ms.get('detect', 0):.1f}ms  ges: {stage_ms.get('gesture', 0):.1f}ms",
        f"ren: {stage_ms.get('render', 0):.1f}ms  shw: {stage_ms.get('show', 0):.1f}ms",
    ]
    x0, y0 = w - 275, 14
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (w - 14, y0 + 78), (12, 14, 20), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    for k, ln in enumerate(lines):
        cv2.putText(frame, ln, (x0 + 10, y0 + 22 + k * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 230, 255), 1, cv2.LINE_AA)

    if recording:
        cv2.circle(frame, (w - 30, y0 + 98), 7, (0, 0, 255), -1)
        cv2.putText(frame, "REC", (w - 72, y0 + 103), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2, cv2.LINE_AA)
