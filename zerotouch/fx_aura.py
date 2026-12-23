"""Silhouette aura layer (S3) with EMA smoothing, fBm modulation & rim light."""

import math
import time
import cv2
import numpy as np

from .fx_particles import _make_tileable_fbm
from .fxcore import EmissionBuffer, HeroPalette


class AuraLayer:
    """
    Silhouette aura: max(blur(mask) - mask, 0) modulated by scrolling fBm noise
    plus a crisp rim light along the silhouette edge.

    Uses a real MediaPipe ImageSegmenter mask when provided (quarter/half res),
    and falls back smoothly to a landmark-fitted head+shoulders+hands silhouette
    if the selfie_segmenter.tflite model is absent.
    """

    def __init__(self, q_width: int = 160, q_height: int = 90, tex_size: int = 128):
        self.qw = q_width
        self.qh = q_height
        self.tex_size = tex_size
        self._ema_mask: np.ndarray | None = None
        self._fbm_fast = _make_tileable_fbm(tex_size, octaves=3, seed=53)
        self._fbm_slow = _make_tileable_fbm(tex_size, octaves=3, seed=71)
        yy, xx = np.mgrid[0:q_height, 0:q_width].astype(np.float32)
        self._gx = (xx / float(q_width)) * tex_size
        self._gy = (yy / float(q_height)) * tex_size
        self._presence = 0.0
        self._t = 0.0
        self._last_t: float | None = None
        self._luts: dict[str, np.ndarray] = {}

    def _get_lut(self, palette: HeroPalette) -> np.ndarray:
        lut = self._luts.get(palette.name)
        if lut is not None:
            return lut
        t = np.linspace(0.0, 1.0, 256, dtype=np.float32)[:, None]
        dark = np.array((0.0, 0.0, 0.0), dtype=np.float32)
        prim = np.array(palette.primary, dtype=np.float32)
        core = np.array(palette.core, dtype=np.float32)
        lut = np.where(
            t < 0.72,
            dark + (prim - dark) * (t / 0.72),
            prim + (core - prim) * ((t - 0.72) / 0.28),
        ).astype(np.float32)
        self._luts[palette.name] = lut
        return lut

    def _fallback_mask(self, face_landmarks, hands, full_w: int, full_h: int) -> np.ndarray | None:
        """Build an organic head + neck + shoulders + raised-arm silhouette from landmarks."""
        if not face_landmarks or len(face_landmarks) <= 454:
            return None
        mask = np.zeros((self.qh, self.qw), dtype=np.uint8)
        sx = self.qw / float(full_w)
        sy = self.qh / float(full_h)

        # Head ellipse from face width/height landmarks
        l_cheek = face_landmarks[234]
        r_cheek = face_landmarks[454]
        top_hd = face_landmarks[10]
        chin = face_landmarks[152]

        cx = int(((l_cheek.x + r_cheek.x) * 0.5) * self.qw)
        cy = int(((top_hd.y + chin.y) * 0.5 - 0.02) * self.qh)
        rx = max(12, int(abs(r_cheek.x - l_cheek.x) * self.qw * 0.68))
        ry = max(16, int(abs(chin.y - top_hd.y) * self.qh * 0.72))
        cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)

        # Neck
        neck_w = max(8, int(rx * 0.56))
        neck_top = int(cy + ry * 0.62)
        neck_bot = int(cy + ry * 1.45)
        cv2.rectangle(mask, (cx - neck_w, neck_top), (cx + neck_w, neck_bot), 255, -1)

        # Broad shoulders / upper torso
        sh_cx = cx
        sh_cy = int(cy + ry * 2.55)
        sh_rx = max(32, int(rx * 2.75))
        sh_ry = max(32, int(ry * 1.85))
        cv2.ellipse(mask, (sh_cx, sh_cy), (sh_rx, sh_ry), 0, 0, 360, 255, -1)

        # Include tracked hands/forearms lightly so aura wraps raised palms too
        if hands:
            for hd in hands:
                px = int(np.clip(hd.palm_center[0], 0.0, 1.0) * self.qw)
                py = int(np.clip(hd.palm_center[1], 0.0, 1.0) * self.qh)
                hr = max(8, int(hd.hand_size * max(sx, sy) * 0.45))
                cv2.circle(mask, (px, py), hr, 255, -1)

        mask_f = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (9, 9), 0)
        return mask_f

    def render(
        self,
        emitter: EmissionBuffer,
        palette: HeroPalette,
        face_landmarks,
        hands,
        seg_mask: np.ndarray | None = None,
        lights: list[tuple[float, float, float, float]] | None = None,
        now: float | None = None,
        intensity: float = 1.0,
    ) -> np.ndarray | None:
        """Render aura & silhouette rim light into emitter. Returns smoothed quarter-res mask."""
        if not palette.has_aura:
            return None

        t = time.monotonic() if now is None else float(now)
        dt = (1.0 / 30.0) if self._last_t is None else max(0.0, min(0.12, t - self._last_t))
        self._last_t = t
        self._t += dt

        raw_mask: np.ndarray | None = None
        if seg_mask is not None:
            m = np.squeeze(seg_mask).astype(np.float32)
            if m.max() > 1.5:
                m = m / 255.0
            # Soft-threshold confidence mask so background noise never creates aura blobs
            m = np.clip((m - 0.35) / 0.45, 0.0, 1.0)
            raw_mask = cv2.resize(m, (self.qw, self.qh), interpolation=cv2.INTER_LINEAR)
        else:
            raw_mask = self._fallback_mask(face_landmarks, hands, emitter.full_w, emitter.full_h)

        if raw_mask is not None:
            self._presence = min(1.0, self._presence + dt / 0.40)
            if self._ema_mask is None:
                self._ema_mask = raw_mask.copy()
            else:
                # Snappy EMA so standing up, sitting down, or arm waves track tightly
                blend = 0.45 if seg_mask is not None else 0.32
                self._ema_mask = self._ema_mask * (1.0 - blend) + raw_mask * blend
        else:
            self._presence = max(0.0, self._presence - dt / 0.45)

        if self._ema_mask is None or self._presence <= 0.01:
            return None

        mask = self._ema_mask
        if float(mask.max()) < 0.08:
            return None
        # Wider, softer mist falloff (R5 — less hard neon outline, more atmospheric aura)
        wide = cv2.GaussianBlur(mask, (31, 31), 0)
        aura_band = np.maximum(wide - mask * 0.72, 0.0)

        # Dual-layer scrolling fBm modulation
        ts = self.tex_size
        mx1 = (self._gx + self._t * 7.0) % ts
        my1 = (self._gy + self._t * 32.0) % ts
        mx2 = (self._gx - self._t * 5.0) % ts
        my2 = (self._gy + self._t * 16.0) % ts
        n1 = cv2.remap(self._fbm_fast, mx1, my1, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        n2 = cv2.remap(self._fbm_slow, mx2, my2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        fbm = np.clip(n1 * 0.62 + n2 * 0.52, 0.0, 1.0)

        pulse = 0.88 + 0.12 * math.sin(self._t * 2.4)
        is_scarlet = palette.name == "SCARLET_WITCH"
        aura_gain = (1.15 if is_scarlet else 0.78) * self._presence * pulse * float(intensity)
        aura_density = np.clip(aura_band * fbm * 2.1 * aura_gain, 0.0, 1.0)

        # Subtle feathered silhouette rim (soft mist, never a sharp neon sticker outline)
        tight_out = cv2.GaussianBlur(mask, (13, 13), 0)
        tight_in = cv2.GaussianBlur(mask, (5, 5), 0)
        rim = np.maximum(tight_out - tight_in * 0.90, 0.0)
        rim = np.clip(rim * (1.45 if is_scarlet else 1.05) * self._presence * pulse * float(intensity), 0.0, 1.0)

        lut = self._get_lut(palette)
        idx = np.clip((aura_density * 255.0).astype(np.int32), 0, 255)
        aura_col = lut[idx] * aura_density[:, :, None]

        rim_col = np.array(palette.core, dtype=np.float32) * 0.65 + np.array(palette.primary, dtype=np.float32) * 0.35
        total_q = aura_col + rim[:, :, None] * (rim_col[None, None, :] * (0.95 if is_scarlet else 0.72))

        total_half = cv2.resize(total_q, (emitter.w, emitter.h), interpolation=cv2.INTER_LINEAR)
        emitter.buf += total_half

        if lights is not None:
            if face_landmarks and len(face_landmarks) > 168:
                lx = float(np.clip(face_landmarks[168].x, 0.0, 1.0) * emitter.full_w)
                ly = float(np.clip(face_landmarks[168].y, 0.0, 1.0) * emitter.full_h)
                lights.append((lx, ly, 310.0, (0.34 if is_scarlet else 0.22) * self._presence * pulse))
            elif seg_mask is not None:
                mom = cv2.moments((mask > 0.35).astype(np.uint8))
                if mom["m00"] > 10.0:
                    lx = (mom["m10"] / mom["m00"]) * (emitter.full_w / float(self.qw))
                    ly = (mom["m01"] / mom["m00"]) * (emitter.full_h / float(self.qh))
                    lights.append((lx, ly, 320.0, (0.32 if is_scarlet else 0.20) * self._presence * pulse))

        return mask
