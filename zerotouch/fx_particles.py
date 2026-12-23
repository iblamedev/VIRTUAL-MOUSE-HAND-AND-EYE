"""Vectorized SoA curl-noise particle pool (S5) & tileable fBm smoke layer (S6)."""

import math
import cv2
import numpy as np

from .fxcore import EmissionBuffer, HeroPalette


def _make_tileable_fbm(size: int = 256, octaves: int = 4, seed: int = 7) -> np.ndarray:
    """Generate a seamless tileable fBm noise texture in [0, 1] using periodic upsampling."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), dtype=np.float32)
    amp = 0.5
    norm = 0.0
    for o in range(octaves):
        grid = max(4, 4 << o)
        base = rng.random((grid, grid), dtype=np.float32)
        # Pad with wrap before bicubic resize to keep borders seamless
        pad = 2
        wrapped = np.pad(base, pad, mode="wrap")
        up = cv2.resize(wrapped, ((grid + 2 * pad) * (size // grid), (grid + 2 * pad) * (size // grid)), interpolation=cv2.INTER_CUBIC)
        off = pad * (size // grid)
        crop = up[off : off + size, off : off + size]
        if crop.shape != (size, size):
            crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)
        acc += crop * amp
        norm += amp
        amp *= 0.5
    acc /= max(1e-6, norm)
    mn, mx = float(acc.min()), float(acc.max())
    return np.clip((acc - mn) / max(1e-6, mx - mn), 0.0, 1.0)


def _make_curl_field(size: int = 128, seed: int = 19) -> tuple[np.ndarray, np.ndarray]:
    """Build a divergence-free tileable 2D curl-noise field (cx, cy) from a scalar potential."""
    pot = _make_tileable_fbm(size=size, octaves=3, seed=seed)
    pot = np.pad(pot, 2, mode="wrap")
    pot = cv2.GaussianBlur(pot, (5, 5), 0)[2:-2, 2:-2]
    dp_dy = (np.roll(pot, -1, axis=0) - np.roll(pot, 1, axis=0)) * 0.5
    dp_dx = (np.roll(pot, -1, axis=1) - np.roll(pot, 1, axis=1)) * 0.5
    # Curl = (dP/dy, -dP/dx)
    cx = dp_dy.astype(np.float32)
    cy = (-dp_dx).astype(np.float32)
    mag = float(np.max(np.sqrt(cx * cx + cy * cy))) + 1e-6
    return cx / mag, cy / mag


class ParticlePool:
    """Preallocated 24k SoA ring buffer advected by curl noise, splatted via np.bincount (S5)."""

    def __init__(self, capacity: int = 24000, seed: int = 42):
        self.cap = capacity
        self._cursor = 0
        self._rng = np.random.default_rng(seed)

        self.px = np.zeros(capacity, dtype=np.float32)
        self.py = np.zeros(capacity, dtype=np.float32)
        self.vx = np.zeros(capacity, dtype=np.float32)
        self.vy = np.zeros(capacity, dtype=np.float32)
        self.life = np.zeros(capacity, dtype=np.float32)
        self.max_life = np.ones(capacity, dtype=np.float32)
        self.size = np.ones(capacity, dtype=np.float32)
        self.seed = self._rng.random(capacity, dtype=np.float32)
        self.is_soot = np.zeros(capacity, dtype=np.bool_)
        self.is_spark = np.zeros(capacity, dtype=np.bool_)

        self._curl_size = 128
        self._curl_x, self._curl_y = _make_curl_field(self._curl_size, seed=seed)
        self._scroll_t = 0.0

    def _alloc(self, count: int) -> np.ndarray:
        count = min(count, self.cap)
        end = self._cursor + count
        if end <= self.cap:
            idx = np.arange(self._cursor, end)
        else:
            p1 = np.arange(self._cursor, self.cap)
            p2 = np.arange(0, end - self.cap)
            idx = np.concatenate([p1, p2])
        self._cursor = end % self.cap
        return idx

    def spawn_burst(
        self,
        cx: float,
        cy: float,
        count: int,
        speed: float = 260.0,
        life_range: tuple[float, float] = (0.45, 1.35),
        spark_ratio: float = 0.0,
        soot_ratio: float = 0.0,
    ) -> None:
        idx = self._alloc(count)
        n = len(idx)
        ang = self._rng.uniform(0.0, 2.0 * math.pi, n).astype(np.float32)
        r0 = self._rng.uniform(2.0, 24.0, n).astype(np.float32)
        spd = self._rng.uniform(0.25, 1.35, n).astype(np.float32) * float(speed)
        lf = self._rng.uniform(life_range[0], life_range[1], n).astype(np.float32)

        self.px[idx] = cx + np.cos(ang) * r0
        self.py[idx] = cy + np.sin(ang) * r0
        self.vx[idx] = np.cos(ang) * spd
        self.vy[idx] = np.sin(ang) * spd
        self.life[idx] = lf
        self.max_life[idx] = lf
        self.size[idx] = self._rng.uniform(0.6, 1.6, n).astype(np.float32)
        rolls = self._rng.random(n)
        self.is_soot[idx] = rolls < soot_ratio
        self.is_spark[idx] = (rolls >= soot_ratio) & (rolls < soot_ratio + spark_ratio)

    def spawn_gather(
        self,
        cx: float,
        cy: float,
        count: int,
        radius: float = 95.0,
        swirl_speed: float = 160.0,
    ) -> None:
        """Spawn particles on a ring around the fist that spiral inward."""
        idx = self._alloc(count)
        n = len(idx)
        ang = self._rng.uniform(0.0, 2.0 * math.pi, n).astype(np.float32)
        rad = self._rng.uniform(radius * 0.35, radius, n).astype(np.float32)
        lf = self._rng.uniform(0.35, 0.75, n).astype(np.float32)

        self.px[idx] = cx + np.cos(ang) * rad
        self.py[idx] = cy + np.sin(ang) * rad
        # Tangent + slight inward pull
        self.vx[idx] = (-np.sin(ang) * swirl_speed - np.cos(ang) * (swirl_speed * 0.55))
        self.vy[idx] = (np.cos(ang) * swirl_speed - np.sin(ang) * (swirl_speed * 0.55))
        self.life[idx] = lf
        self.max_life[idx] = lf
        self.size[idx] = self._rng.uniform(0.5, 1.3, n).astype(np.float32)
        self.is_soot[idx] = False
        self.is_spark[idx] = False

    def spawn_plume(
        self,
        cx: float,
        cy: float,
        count: int,
        spread_px: float = 28.0,
        rise_speed: float = 90.0,
        soot_ratio: float = 0.0,
        spark_ratio: float = 0.0,
    ) -> None:
        idx = self._alloc(count)
        n = len(idx)
        self.px[idx] = cx + self._rng.normal(0.0, spread_px * 0.5, n).astype(np.float32)
        self.py[idx] = cy + self._rng.normal(0.0, spread_px * 0.35, n).astype(np.float32)
        self.vx[idx] = self._rng.normal(0.0, rise_speed * 0.45, n).astype(np.float32)
        self.vy[idx] = -self._rng.uniform(rise_speed * 0.3, rise_speed * 1.3, n).astype(np.float32)
        lf = self._rng.uniform(0.45, 1.15, n).astype(np.float32)
        self.life[idx] = lf
        self.max_life[idx] = lf
        self.size[idx] = self._rng.uniform(0.6, 1.5, n).astype(np.float32)
        rolls = self._rng.random(n)
        self.is_soot[idx] = rolls < soot_ratio
        self.is_spark[idx] = (rolls >= soot_ratio) & (rolls < soot_ratio + spark_ratio)

    def step(
        self,
        dt: float,
        attractors: list[tuple[float, float, float]] | None = None,  # (x, y, pull_strength)
        curl_strength: float = 165.0,
        drag: float = 0.94,
        buoyancy_y: float = -22.0,
    ) -> int:
        alive = np.flatnonzero(self.life > 0.0)
        if alive.size == 0:
            return 0
        self._scroll_t += dt * 16.0

        # Tileable curl-noise lookup
        cs = self._curl_size
        gx = ((self.px[alive] * 0.14 + self._scroll_t).astype(np.int32)) % cs
        gy = ((self.py[alive] * 0.14 - self._scroll_t * 0.6).astype(np.int32)) % cs
        fx = self._curl_x[gy, gx] * curl_strength
        fy = self._curl_y[gy, gx] * curl_strength + buoyancy_y

        self.vx[alive] = self.vx[alive] * drag + fx * dt
        self.vy[alive] = self.vy[alive] * drag + fy * dt

        if attractors:
            for ax, ay, strength in attractors:
                dx = ax - self.px[alive]
                dy = ay - self.py[alive]
                dist2 = dx * dx + dy * dy + 225.0
                inv = (strength * dt) / dist2
                self.vx[alive] += dx * inv
                self.vy[alive] += dy * inv

        self.px[alive] += self.vx[alive] * dt
        self.py[alive] += self.vy[alive] * dt
        self.life[alive] -= dt
        return int(alive.size)

    def render_emission(
        self,
        emitter: EmissionBuffer,
        palette: HeroPalette,
        brightness: float = 1.0,
        max_spark_streaks: int = 380,
    ) -> None:
        """Splat all live emissive particles into the half-res HDR buffer using np.bincount."""
        alive = np.flatnonzero((self.life > 0.0) & (~self.is_soot))
        if alive.size == 0:
            return

        w, h = emitter.w, emitter.h
        sx = (self.px[alive] * emitter.scale).astype(np.int32)
        sy = (self.py[alive] * emitter.scale).astype(np.int32)
        valid = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
        if not np.any(valid):
            return

        idx = alive[valid]
        sx = sx[valid]
        sy = sy[valid]
        t = np.clip(self.life[idx] / self.max_life[idx], 0.0, 1.0)
        weight = (t ** 0.85) * self.size[idx] * float(brightness) * 0.52

        flat = sy * w + sx
        acc = np.bincount(flat, weights=weight, minlength=w * h).reshape(h, w).astype(np.float32)

        # Hot vs primary mix: brighter/newer particles push toward core colour
        hot_mask = t > 0.55
        if np.any(hot_mask):
            acc_hot = np.bincount(flat[hot_mask], weights=weight[hot_mask], minlength=w * h).reshape(h, w).astype(np.float32)
            col_c = np.array(palette.core, dtype=np.float32)
            emitter.buf += acc_hot[:, :, None] * (col_c * 0.65)

        col_p = np.array(palette.primary, dtype=np.float32)
        emitter.buf += acc[:, :, None] * col_p

        # Strange velocity-streak sparks (capped for stable 30+ fps)
        sparks = idx[self.is_spark[idx]]
        if sparks.size > 0 and max_spark_streaks > 0:
            if sparks.size > max_spark_streaks:
                sparks = sparks[:max_spark_streaks]
            col_s = tuple(float(c * 2.1 * brightness) for c in palette.core)
            sc = emitter.scale
            for k in sparks:
                x1 = int(self.px[k] * sc)
                y1 = int(self.py[k] * sc)
                x2 = int((self.px[k] - self.vx[k] * 0.035) * sc)
                y2 = int((self.py[k] - self.vy[k] * 0.035) * sc)
                cv2.line(emitter.buf, (x1, y1), (x2, y2), col_s, 1, lineType=cv2.LINE_AA)

    def render_soot(self, frame_u8: np.ndarray, max_soot: int = 550) -> None:
        """Draw dark Doom soot flecks directly onto the frame (normal darkening, not additive)."""
        soot = np.flatnonzero((self.life > 0.0) & self.is_soot)
        if soot.size == 0:
            return
        if soot.size > max_soot:
            soot = soot[:max_soot]
        h, w = frame_u8.shape[:2]
        sx = np.clip(self.px[soot].astype(np.int32), 0, w - 1)
        sy = np.clip(self.py[soot].astype(np.int32), 0, h - 1)
        frame_u8[sy, sx] = (frame_u8[sy, sx].astype(np.float32) * 0.18).astype(np.uint8)
        # Tiny 2x2 stamp for readability
        sx2 = np.clip(sx + 1, 0, w - 1)
        sy2 = np.clip(sy + 1, 0, h - 1)
        frame_u8[sy2, sx] = (frame_u8[sy2, sx].astype(np.float32) * 0.28).astype(np.uint8)
        frame_u8[sy, sx2] = (frame_u8[sy, sx2].astype(np.float32) * 0.28).astype(np.uint8)


class SmokeLayer:
    """Cheap volumetric quarter-res domain-warped fBm smoke/mist with 1D gradient LUT (S6)."""

    def __init__(self, tex_size: int = 256, q_width: int = 320, q_height: int = 180):
        self.tex_size = tex_size
        self.qw = q_width
        self.qh = q_height
        self._fbm = _make_tileable_fbm(tex_size, octaves=4, seed=11)
        self._warp_x = _make_tileable_fbm(tex_size, octaves=3, seed=23) - 0.5
        self._warp_y = _make_tileable_fbm(tex_size, octaves=3, seed=37) - 0.5
        yy, xx = np.mgrid[0:q_height, 0:q_width].astype(np.float32)
        self._grid_x = (xx / float(q_width)) * tex_size
        self._grid_y = (yy / float(q_height)) * tex_size
        self._t = 0.0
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
            t < 0.62,
            dark + (prim - dark) * (t / 0.62),
            prim + (core - prim) * ((t - 0.62) / 0.38),
        ).astype(np.float32)
        self._luts[palette.name] = lut
        return lut

    def sample_and_apply(
        self,
        dt: float,
        emitters: list[tuple[float, float, float, float]],  # (fx, fy, radius_px, density)
        emitter_buf: EmissionBuffer,
        work_frame: np.ndarray,
        palette: HeroPalette,
        silhouette_mask: np.ndarray | None = None,
        darken_strength: float = 0.0,
        scroll_speed: float = 28.0,
    ) -> None:
        if not emitters and silhouette_mask is None:
            return
        self._t += dt
        ts = self.tex_size

        # Scroll + domain warp at quarter-res
        wx = cv2.resize(self._warp_x, (self.qw, self.qh), interpolation=cv2.INTER_LINEAR)
        wy = cv2.resize(self._warp_y, (self.qw, self.qh), interpolation=cv2.INTER_LINEAR)
        map_x = (self._grid_x + wx * 34.0 + self._t * scroll_speed * 0.35) % ts
        map_y = (self._grid_y + wy * 34.0 + self._t * scroll_speed) % ts
        noise = cv2.remap(self._fbm, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

        mask = np.zeros((self.qh, self.qw), dtype=np.float32)
        scale_x = self.qw / float(emitter_buf.full_w)
        scale_y = self.qh / float(emitter_buf.full_h)
        for fx, fy, rad_px, dens in emitters:
            if dens <= 0.01:
                continue
            cx = fx * scale_x
            cy = fy * scale_y
            r = max(10.0, rad_px * scale_x)
            yy, xx = np.ogrid[0:self.qh, 0:self.qw]
            d2 = (xx - cx) ** 2 + (yy - cy) ** 2
            mask = np.maximum(mask, np.exp(-d2 / (2.0 * (r * 0.58) ** 2)).astype(np.float32) * float(dens))

        if silhouette_mask is not None:
            sm = cv2.resize(silhouette_mask, (self.qw, self.qh), interpolation=cv2.INTER_LINEAR)
            mask = np.maximum(mask, sm)

        density = np.clip(noise * mask * 1.35, 0.0, 1.0)

        # Optional dark soot darkening (Doctor Doom) via fast uint8 cv2.multiply
        if darken_strength > 0.01:
            dark_q = (np.clip(1.0 - density * darken_strength, 0.25, 1.0) * 255.0).astype(np.uint8)
            dark_full = cv2.resize(dark_q, (work_frame.shape[1], work_frame.shape[0]), interpolation=cv2.INTER_LINEAR)
            dark_3 = cv2.cvtColor(dark_full, cv2.COLOR_GRAY2BGR)
            cv2.multiply(work_frame, dark_3, dst=work_frame, scale=1.0 / 255.0)

        # Colourise through 1D LUT and add into half-res emission buffer
        lut = self._get_lut(palette)
        idx = np.clip((density * 255.0).astype(np.int32), 0, 255)
        smoke_q = lut[idx] * (density[:, :, None] * 1.4)
        smoke_half = cv2.resize(smoke_q, (emitter_buf.w, emitter_buf.h), interpolation=cv2.INTER_LINEAR)
        emitter_buf.buf += smoke_half
