"""Shared HDR glow, multi-scale bloom pyramid, tone-mapping, light spill, and grading pipeline (S1)."""

from dataclasses import dataclass
import math
import time
import cv2
import numpy as np


@dataclass(frozen=True)
class HeroPalette:
    """Per-hero visual & grading parameters (colours in BGR float 0..1)."""

    name: str
    primary: tuple[float, float, float]       # Main emission colour (BGR 0..1)
    core: tuple[float, float, float]          # Hot core tint (BGR 0..1)
    spill: tuple[float, float, float]         # Light spill colour on skin/room (BGR 0..1)
    grade_strength: float                     # Frame-wide colour grade blend (0..1)
    ambient_dim: float                        # Ambient light multiplier (0..1)
    exposure: float                           # Tone-map exposure
    spill_strength: float                     # Palm/eye light spill intensity
    bloom_weights: tuple[float, ...] = (0.55, 0.45, 0.35, 0.25, 0.18)
    anamorphic: float = 0.22                  # Horizontal streak on brightest pixels
    has_aura: bool = True


HERO_PALETTES: dict[str, HeroPalette] = {
    "SCARLET_WITCH": HeroPalette(
        name="SCARLET_WITCH",
        primary=(0.18, 0.06, 1.0),            # Deep crimson chaos red
        core=(0.75, 0.65, 1.0),               # Pink-white hot core
        spill=(0.20, 0.08, 1.0),
        grade_strength=0.22,
        ambient_dim=0.62,
        exposure=1.45,
        spill_strength=0.85,
        anamorphic=0.26,
        has_aura=True,
    ),
    "DOCTOR_DOOM": HeroPalette(
        name="DOCTOR_DOOM",
        primary=(0.22, 0.92, 0.18),           # Emerald Doom green
        core=(0.75, 1.0, 0.78),               # Pale green hot core
        spill=(0.20, 0.85, 0.20),
        grade_strength=0.14,
        ambient_dim=0.66,
        exposure=1.35,
        spill_strength=0.72,
        anamorphic=0.16,
        has_aura=True,
    ),
    "DOCTOR_STRANGE": HeroPalette(
        name="DOCTOR_STRANGE",
        primary=(0.08, 0.58, 1.0),            # Orangish-golden Eldritch
        core=(0.68, 0.92, 1.0),               # Warm golden-white core
        spill=(0.12, 0.62, 1.0),
        grade_strength=0.10,
        ambient_dim=0.74,
        exposure=1.50,
        spill_strength=0.80,
        anamorphic=0.30,
        has_aura=False,
    ),
}


class EmissionBuffer:
    """Fast half-resolution float32 HDR emission buffer with 5-level bloom pyramid & tone-mapping."""

    def __init__(self, width: int = 1280, height: int = 720, scale: float = 0.5):
        self.scale = scale
        self.full_w = width
        self.full_h = height
        self.w = max(64, int(width * scale))
        self.h = max(36, int(height * scale))
        self.buf = np.zeros((self.h, self.w, 3), dtype=np.float32)
        self._vignette_half: np.ndarray | None = None
        self._vignette_shape: tuple[int, int] | None = None
        self._tint_cache: dict[tuple[int, int, int, int, int], np.ndarray] = {}
        self._grain_tile = np.random.normal(0.0, 4.0, (256, 256)).astype(np.float32)
        self._grain_idx = 0
        self._frame_count = 0

    def resize(self, width: int, height: int) -> None:
        if width != self.full_w or height != self.full_h:
            self.full_w = width
            self.full_h = height
            self.w = max(64, int(width * self.scale))
            self.h = max(36, int(height * self.scale))
            self.buf = np.zeros((self.h, self.w, 3), dtype=np.float32)
            self._vignette_half = None
            self._tint_cache.clear()

    def clear(self) -> None:
        self.buf.fill(0.0)

    def add_disc(
        self,
        fx: float,
        fy: float,
        radius_px: float,
        intensity: float,
        color: tuple[float, float, float],
    ) -> None:
        """Add a soft radial Gaussian disc (in full-res coordinates) into the half-res HDR buffer."""
        cx = fx * self.scale
        cy = fy * self.scale
        r = max(2.0, radius_px * self.scale)
        x0 = max(0, int(cx - r * 2.0))
        x1 = min(self.w, int(cx + r * 2.0) + 1)
        y0 = max(0, int(cy - r * 2.0))
        y1 = min(self.h, int(cy + r * 2.0) + 1)
        if x1 <= x0 or y1 <= y0:
            return
        yy, xx = np.ogrid[y0:y1, x0:x1]
        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
        g = np.exp(-d2 / (2.0 * (r * 0.55) ** 2)).astype(np.float32) * float(intensity)
        col = np.array(color, dtype=np.float32)
        self.buf[y0:y1, x0:x1] += g[:, :, None] * col

    def add_ring(
        self,
        fx: float,
        fy: float,
        radius_px: float,
        thickness_px: float,
        intensity: float,
        color: tuple[float, float, float],
    ) -> None:
        cx = int(fx * self.scale)
        cy = int(fy * self.scale)
        r = max(2, int(radius_px * self.scale))
        t = max(1, int(thickness_px * self.scale))
        col = tuple(float(c * intensity) for c in color)
        cv2.circle(self.buf, (cx, cy), r, col, t, lineType=cv2.LINE_AA)

    def add_line(
        self,
        p1: tuple[float, float],
        p2: tuple[float, float],
        thickness_px: float,
        intensity: float,
        color: tuple[float, float, float],
    ) -> None:
        q1 = (int(p1[0] * self.scale), int(p1[1] * self.scale))
        q2 = (int(p2[0] * self.scale), int(p2[1] * self.scale))
        t = max(1, int(thickness_px * self.scale))
        col = tuple(float(c * intensity) for c in color)
        cv2.line(self.buf, q1, q2, col, t, lineType=cv2.LINE_AA)

    def add_streak(
        self,
        fx: float,
        fy: float,
        half_len_px: float,
        sigma_y_px: float,
        intensity: float,
        color: tuple[float, float, float],
    ) -> None:
        """Add an elliptical horizontal Gaussian streak in the half-res HDR buffer."""
        cx = fx * self.scale
        cy = fy * self.scale
        sx = max(2.0, half_len_px * 0.45 * self.scale)
        sy = max(0.9, sigma_y_px * self.scale)
        x0 = max(0, int(cx - sx * 2.5))
        x1 = min(self.w, int(cx + sx * 2.5) + 1)
        y0 = max(0, int(cy - sy * 2.8))
        y1 = min(self.h, int(cy + sy * 2.8) + 1)
        if x1 <= x0 or y1 <= y0:
            return
        yy, xx = np.ogrid[y0:y1, x0:x1]
        g = np.exp(-((xx - cx) ** 2) / (2.0 * sx * sx) - ((yy - cy) ** 2) / (2.0 * sy * sy)).astype(np.float32)
        col = np.array(color, dtype=np.float32)
        self.buf[y0:y1, x0:x1] += (g * float(intensity))[:, :, None] * col

    def bloom_pyramid(
        self,
        weights: tuple[float, ...] = (0.55, 0.45, 0.35, 0.25),
        anamorphic: float = 0.22,
    ) -> np.ndarray:
        """Fast 4-level bloom pyramid from a quarter-res base + 1/8-res anamorphic streak."""
        qw = max(32, self.full_w // 4)
        qh = max(18, self.full_h // 4)
        base_q = cv2.resize(self.buf, (qw, qh), interpolation=cv2.INTER_AREA)

        levels = [base_q]
        cur = base_q
        for _ in range(3):
            if cur.shape[0] < 8 or cur.shape[1] < 8:
                break
            cur = cv2.pyrDown(cur)
            levels.append(cv2.GaussianBlur(cur, (5, 5), 0))

        acc = base_q.copy()
        for i in range(1, len(levels)):
            w_lvl = weights[i] if i < len(weights) else 0.22
            acc += cv2.resize(levels[i], (qw, qh), interpolation=cv2.INTER_LINEAR) * w_lvl

        if anamorphic > 0.0:
            ew, eh = max(16, qw // 2), max(9, qh // 2)
            bright_e = np.maximum(cv2.resize(base_q, (ew, eh), interpolation=cv2.INTER_LINEAR) - 0.85, 0.0)
            streak_e = cv2.GaussianBlur(bright_e, (17, 3), 0)
            acc += cv2.resize(streak_e, (qw, qh), interpolation=cv2.INTER_LINEAR) * anamorphic
        return acc

    def _get_vignette_half(self, h: int, w: int) -> np.ndarray:
        if self._vignette_half is None or self._vignette_shape != (h, w):
            self._vignette_shape = (h, w)
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            nx = (xx - w * 0.5) / (w * 0.5)
            ny = (yy - h * 0.5) / (h * 0.5)
            r2 = nx * nx + ny * ny
            vig = np.clip(1.0 - r2 * 0.26, 0.62, 1.0)
            self._vignette_half = np.repeat(vig[:, :, None], 3, axis=2)
        return self._vignette_half

    def _get_tint(self, h: int, w: int, color: tuple[float, float, float]) -> np.ndarray:
        key = (h, w, int(color[0] * 255), int(color[1] * 255), int(color[2] * 255))
        arr = self._tint_cache.get(key)
        if arr is None:
            arr = np.full((h, w, 3), key[2:], dtype=np.uint8)
            self._tint_cache[key] = arr
        return arr

    def composite(
        self,
        frame_u8: np.ndarray,
        palette: HeroPalette,
        lights: list[tuple[float, float, float, float]],  # (x_px, y_px, radius_px, intensity)
        pulse: float = 1.0,
        chroma_shift_px: int = 0,
        grain_strength: float = 0.016,
    ) -> np.ndarray:
        """Fast half-res HDR bloom, tone-map, light spill & vignette + single full-res add."""
        h, w = frame_u8.shape[:2]
        self._frame_count += 1

        # 1. Quarter-res 4-level bloom & exponential HDR tone-map
        hdr_q = self.bloom_pyramid(weights=palette.bloom_weights, anamorphic=palette.anamorphic)
        qh, qw = hdr_q.shape[:2]
        glow_q = 1.0 - np.exp(-hdr_q * palette.exposure)
        glow_u8 = cv2.resize((glow_q * 255.0).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)

        # 2. Quarter-res light spill & vignette gain map (cached mgrid shape, 4x faster than half-res)
        vig_q = self._get_vignette_half(qh, qw)
        if lights and palette.spill_strength > 0.0:
            scx = qw / float(w)
            scy = qh / float(h)
            spill_map = np.zeros((qh, qw), dtype=np.float32)
            for lx, ly, lrad, lint in lights:
                cx = lx * scx
                cy = ly * scy
                r = max(4.0, lrad * scx)
                x0 = max(0, int(cx - r * 2.2))
                x1 = min(qw, int(cx + r * 2.2) + 1)
                y0 = max(0, int(cy - r * 2.2))
                y1 = min(qh, int(cy + r * 2.2) + 1)
                if x1 <= x0 or y1 <= y0:
                    continue
                yy, xx = np.ogrid[y0:y1, x0:x1]
                d2 = (xx - cx) ** 2 + (yy - cy) ** 2
                spill_map[y0:y1, x0:x1] += np.exp(-d2 / (2.0 * (r * 0.75) ** 2)).astype(np.float32) * lint
            spill_col = np.array(palette.spill, dtype=np.float32) * (palette.spill_strength * pulse)
            gain_q = np.clip((1.0 + spill_map[:, :, None] * spill_col) * vig_q, 0.5, 2.2)
        else:
            gain_q = vig_q

        # Scale gain around 1.0 -> uint8 (scale=1/128.0 in cv2.multiply avoids full-res float32!)
        gain_u8_q = np.clip(gain_q * 128.0, 0, 255).astype(np.uint8)
        gain_u8 = cv2.resize(gain_u8_q, (w, h), interpolation=cv2.INTER_LINEAR)

        # 3. Grade + dim frame using cached tint + fast uint8 OpenCV multiply
        tint_u8 = self._get_tint(h, w, palette.primary)
        graded = cv2.addWeighted(
            frame_u8,
            palette.ambient_dim * (1.0 - palette.grade_strength),
            tint_u8,
            palette.ambient_dim * palette.grade_strength,
            0,
        )
        cv2.multiply(graded, gain_u8, dst=graded, scale=1.0 / 128.0)

        # 4. Additive HDR bloom composite
        out = cv2.add(graded, glow_u8)

        # 5. Optional chromatic aberration during blast
        if chroma_shift_px > 0:
            b, g, r = cv2.split(out)
            out = cv2.merge([np.roll(b, -chroma_shift_px, axis=1), g, np.roll(r, chroma_shift_px, axis=1)])

        return out


# MediaPipe FaceMesh eye landmark indices: (iris_center, outer_corner, inner_corner, upper_lid, lower_lid)
_EYE_LANDMARKS = (
    (468, 33, 133, 159, 145),
    (473, 362, 263, 386, 374),
)


class EyeGlow:
    """Physically scaled, blink-aware eye glow with iris screen-tint and dropout hold (S2)."""

    def __init__(
        self,
        ease_in_s: float = 0.40,
        hold_s: float = 0.20,
        fade_out_s: float = 0.35,
    ):
        self.ease_in_s = ease_in_s
        self.hold_s = hold_s
        self.fade_out_s = fade_out_s
        self.presence = 0.0
        self._last_seen = -10.0
        self._last_t: float | None = None
        self._cached_eyes: list[tuple[float, float, float, float]] = []  # (cx, cy, eye_w, openness)
        self._smoothed_open: list[float] = [1.0, 1.0]
        self._phase = 0.0

    def update(self, face_landmarks, w: int, h: int, now: float | None = None) -> list[tuple[float, float, float, float]]:
        """Update eye geometry, blink openness, and presence envelope. Returns active eyes."""
        t = time.monotonic() if now is None else now
        if self._last_t is None:
            dt = 1.0 / 30.0
        else:
            dt = max(0.0, min(0.15, t - self._last_t))
        self._last_t = t
        self._phase += dt

        has_face = bool(face_landmarks) and len(face_landmarks) > 473
        if has_face:
            self._last_seen = t
            self.presence = min(1.0, self.presence + dt / max(0.05, self.ease_in_s))
            eyes: list[tuple[float, float, float, float]] = []
            for i, (iris_i, c1_i, c2_i, top_i, bot_i) in enumerate(_EYE_LANDMARKS):
                ir = face_landmarks[iris_i]
                c1 = face_landmarks[c1_i]
                c2 = face_landmarks[c2_i]
                top = face_landmarks[top_i]
                bot = face_landmarks[bot_i]

                cx = float(np.clip(ir.x, 0.0, 1.0) * w)
                cy = float(np.clip(ir.y, 0.0, 1.0) * h)
                eye_w = max(8.0, math.hypot((c2.x - c1.x) * w, (c2.y - c1.y) * h))
                eye_h = math.hypot((top.x - bot.x) * w, (top.y - bot.y) * h)

                ear = eye_h / eye_w
                raw_open = float(np.clip((ear - 0.11) / (0.26 - 0.11), 0.0, 1.0))
                # Smoothstep for soft blink shutoff
                raw_open = raw_open * raw_open * (3.0 - 2.0 * raw_open)
                alpha = 0.55 if raw_open < self._smoothed_open[i] else 0.35
                self._smoothed_open[i] = self._smoothed_open[i] * (1.0 - alpha) + raw_open * alpha
                eyes.append((cx, cy, eye_w, self._smoothed_open[i]))
            self._cached_eyes = eyes
        else:
            missing_for = t - self._last_seen
            if missing_for > self.hold_s:
                self.presence = max(0.0, self.presence - dt / max(0.05, self.fade_out_s))

        if self.presence <= 0.005:
            return []
        return self._cached_eyes

    def _flicker(self) -> float:
        return 0.93 + 0.05 * math.sin(self._phase * 17.3) + 0.02 * math.sin(self._phase * 41.7)

    def apply_iris_tint(self, frame_u8: np.ndarray, palette: HeroPalette, eyes: list[tuple[float, float, float, float]]) -> None:
        """Screen-blend a soft hero-colour tint over each iris disc directly onto the frame (in-place)."""
        if not eyes or self.presence <= 0.005:
            return
        h, w = frame_u8.shape[:2]
        flick = self._flicker()
        col_f = np.array(palette.primary, dtype=np.float32) * 0.72 + np.array(palette.core, dtype=np.float32) * 0.28

        for cx, cy, eye_w, openness in eyes:
            strength = self.presence * openness * flick
            if strength < 0.02:
                continue
            r = max(3.0, eye_w * 0.26)
            x0 = max(0, int(cx - r * 1.4))
            x1 = min(w, int(cx + r * 1.4) + 1)
            y0 = max(0, int(cy - r * 1.4))
            y1 = min(h, int(cy + r * 1.4) + 1)
            if x1 <= x0 or y1 <= y0:
                continue
            yy, xx = np.ogrid[y0:y1, x0:x1]
            d2 = (xx - cx) ** 2 + (yy - cy) ** 2
            mask = np.exp(-d2 / (2.0 * (r * 0.58) ** 2)).astype(np.float32) * (strength * 0.85)
            roi = frame_u8[y0:y1, x0:x1].astype(np.float32) / 255.0
            tint = col_f[None, None, :] * mask[:, :, None]
            # Screen blend: 1 - (1 - base) * (1 - tint)
            blended = 1.0 - (1.0 - roi) * (1.0 - np.clip(tint, 0.0, 1.0))
            frame_u8[y0:y1, x0:x1] = np.clip(blended * 255.0, 0, 255).astype(np.uint8)

    def render_emission(
        self,
        emitter: EmissionBuffer,
        palette: HeroPalette,
        eyes: list[tuple[float, float, float, float]],
        lights: list[tuple[float, float, float, float]],
    ) -> None:
        """Emit width-scaled Gaussian eye glow + hot core + tiny horizontal streak + eye light spill."""
        if not eyes or self.presence <= 0.005:
            return
        flick = self._flicker()
        for cx, cy, eye_w, openness in eyes:
            strength = self.presence * openness * flick
            if strength < 0.02:
                continue
            # Soft outer hero falloff
            emitter.add_disc(cx, cy, radius_px=eye_w * 0.52, intensity=1.15 * strength, color=palette.primary)
            # Mid tight iris glow
            emitter.add_disc(cx, cy, radius_px=eye_w * 0.28, intensity=1.85 * strength, color=palette.primary)
            # White-hot core
            emitter.add_disc(cx, cy, radius_px=eye_w * 0.14, intensity=2.60 * strength, color=palette.core)
            # Tiny horizontal streak (reads as cinematic lens glint, not a dot on glasses)
            emitter.add_streak(
                cx,
                cy,
                half_len_px=eye_w * 0.95,
                sigma_y_px=max(1.2, eye_w * 0.06),
                intensity=0.85 * strength,
                color=palette.core,
            )
            # Subtle local spill onto eyelids, brow, and glasses rims
            lights.append((cx, cy, eye_w * 3.4, 0.36 * strength))
