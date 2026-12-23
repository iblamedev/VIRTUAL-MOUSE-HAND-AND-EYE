"""CharacterForm state machine & smoothed SilhouetteEmitter + procedural LightningEngine."""

from dataclasses import dataclass
from enum import Enum
import math
import time
import cv2
import numpy as np

from .blink_grammar import BlinkEvent
from .fxcore import EmissionBuffer


class ThorForm(str, Enum):
    THOR = "THOR"
    ODINFORCE = "ODINFORCE"


class BobForm(str, Enum):
    BOB = "BOB"
    SENTRY = "SENTRY"
    VOID = "VOID"


@dataclass
class SilhouetteData:
    mask_q: np.ndarray              # smoothed float32 mask (qh, qw) in [0, 1]
    contour_px: np.ndarray          # (N, 2) float32 points in full-res coords
    normals: np.ndarray             # (N, 2) unit outward normals
    center_px: tuple[float, float]


class SilhouetteEmitter:
    """Extracts & smooths a person mask contour, providing outward-normal anchor points."""

    def __init__(self, qw: int = 160, qh: int = 90):
        self.qw = qw
        self.qh = qh
        self._ema: np.ndarray | None = None

    def update(self, seg_mask: np.ndarray | None, face_landmarks, full_w: int, full_h: int) -> SilhouetteData | None:
        raw: np.ndarray | None = None
        if seg_mask is not None:
            m = np.squeeze(seg_mask).astype(np.float32)
            if m.max() > 1.5:
                m = m / 255.0
            m = np.clip((m - 0.32) / 0.48, 0.0, 1.0)
            raw = cv2.resize(m, (self.qw, self.qh), interpolation=cv2.INTER_LINEAR)
        elif face_landmarks and len(face_landmarks) > 454:
            # Clean fallback ellipse if segmentation isn't ready yet
            m = np.zeros((self.qh, self.qw), dtype=np.uint8)
            cx = int(((face_landmarks[234].x + face_landmarks[454].x) * 0.5) * self.qw)
            cy = int(((face_landmarks[10].y + face_landmarks[152].y) * 0.5) * self.qh)
            rx = max(10, int(abs(face_landmarks[454].x - face_landmarks[234].x) * self.qw * 0.65))
            ry = max(14, int(abs(face_landmarks[152].y - face_landmarks[10].y) * self.qh * 0.72))
            cv2.ellipse(m, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
            cv2.ellipse(m, (cx, int(cy + ry * 2.5)), (int(rx * 2.5), int(ry * 1.8)), 0, 0, 360, 255, -1)
            raw = cv2.GaussianBlur(m.astype(np.float32) / 255.0, (7, 7), 0)

        if raw is None:
            return None
        if self._ema is None:
            self._ema = raw.copy()
        else:
            self._ema = self._ema * 0.58 + raw * 0.42

        bin_m = (self._ema > 0.35).astype(np.uint8) * 255
        contours, _ = cv2.findContours(bin_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return None
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < 120:
            return None

        pts_q = largest[:, 0, :].astype(np.float32)
        step = max(1, len(pts_q) // 64)
        pts_q = pts_q[::step]
        sx = full_w / float(self.qw)
        sy = full_h / float(self.qh)
        pts_px = np.column_stack([pts_q[:, 0] * sx, pts_q[:, 1] * sy]).astype(np.float32)

        center = (float(np.mean(pts_px[:, 0])), float(np.mean(pts_px[:, 1])))
        deltas = pts_px - np.array(center, dtype=np.float32)[None, :]
        norms = np.sqrt(np.sum(deltas * deltas, axis=1, keepdims=True)) + 1e-5
        normals = deltas / norms
        return SilhouetteData(mask_q=self._ema, contour_px=pts_px, normals=normals, center_px=center)


class LightningEngine:
    """Midpoint-displacement branching bolts with 40-70ms refresh, batched into EmissionBuffer."""

    def __init__(self, refresh_s: float = 0.055, seed: int = 17):
        self.refresh_s = refresh_s
        self._rng = np.random.default_rng(seed)
        self._last_gen_t = -10.0
        self._cached_bolts: list[tuple[np.ndarray, float]] = []  # (pts_half, thickness)

    def _midpoint_bolt(self, p1: np.ndarray, p2: np.ndarray, jitter: float, depth: int = 3) -> np.ndarray:
        pts = [p1, p2]
        j = jitter
        for _ in range(depth):
            new_pts = [pts[0]]
            for i in range(len(pts) - 1):
                a, b = pts[i], pts[i + 1]
                mid = (a + b) * 0.5
                d = b - a
                ln = float(np.hypot(d[0], d[1])) + 1e-5
                nx, ny = -d[1] / ln, d[0] / ln
                off = float(self._rng.uniform(-j, j))
                new_pts.append(np.array([mid[0] + nx * off, mid[1] + ny * off], dtype=np.float32))
                new_pts.append(b)
            pts = new_pts
            j *= 0.54
        return np.array(pts, dtype=np.int32)

    def draw_bolts(
        self,
        emitter: EmissionBuffer,
        segments: list[tuple[tuple[float, float], tuple[float, float]]],
        body_color: tuple[float, float, float],
        core_color: tuple[float, float, float] = (1.0, 1.0, 1.0),
        jitter_px: float = 22.0,
        branch_prob: float = 0.35,
        intensity: float = 1.6,
        body_thick: int = 3,
        now: float | None = None,
    ) -> None:
        t = time.monotonic() if now is None else float(now)
        sc = emitter.scale
        if (t - self._last_gen_t) >= self.refresh_s or not self._cached_bolts:
            self._last_gen_t = t
            bolts: list[tuple[np.ndarray, float]] = []
            for p1, p2 in segments:
                a = np.array([p1[0] * sc, p1[1] * sc], dtype=np.float32)
                b = np.array([p2[0] * sc, p2[1] * sc], dtype=np.float32)
                main_b = self._midpoint_bolt(a, b, jitter=jitter_px * sc, depth=3)
                bolts.append((main_b, 1.0))
                if branch_prob > 0.0 and self._rng.random() < branch_prob and len(main_b) > 4:
                    k = int(self._rng.integers(2, len(main_b) - 2))
                    start = main_b[k].astype(np.float32)
                    dv = (b - a) * float(self._rng.uniform(0.32, 0.55))
                    ang = float(self._rng.uniform(-0.85, 0.85))
                    ca, sa = math.cos(ang), math.sin(ang)
                    end = start + np.array([dv[0] * ca - dv[1] * sa, dv[0] * sa + dv[1] * ca], dtype=np.float32)
                    br = self._midpoint_bolt(start, end, jitter=jitter_px * sc * 0.7, depth=2)
                    bolts.append((br, 0.55))
            self._cached_bolts = bolts

        polylines_body = [b[0] for b in self._cached_bolts if b[1] >= 0.9]
        polylines_br = [b[0] for b in self._cached_bolts if b[1] < 0.9]
        bc = tuple(float(c * intensity) for c in body_color)
        cc = tuple(float(c * intensity * 1.45) for c in core_color)
        if polylines_body:
            cv2.polylines(emitter.buf, polylines_body, False, bc, body_thick, lineType=cv2.LINE_AA)
            cv2.polylines(emitter.buf, polylines_body, False, cc, max(1, body_thick // 2), lineType=cv2.LINE_AA)
        if polylines_br:
            cv2.polylines(emitter.buf, polylines_br, False, bc, max(1, body_thick - 1), lineType=cv2.LINE_AA)
            cv2.polylines(emitter.buf, polylines_br, False, cc, 1, lineType=cv2.LINE_AA)
