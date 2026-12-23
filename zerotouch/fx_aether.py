"""Scarlet Witch (Aether) hero VFX: feedback trail buffer, ragged fBm body, dark multiply pass & flow fibres."""

import cv2
import numpy as np

from .fxcore import EmissionBuffer, HeroPalette
from .fx_particles import ParticlePool, SmokeLayer, _make_curl_field, _make_tileable_fbm
from .gestures import HandState
from .power_state import HandPowerState


WANDA_CFG: dict = {
    "core_color": (0.84, 0.72, 1.0),        # Soft pink-white core (BGR 0..1)
    "body_color": (0.14, 0.02, 0.72),       # Deep dark crimson body
    "bright_color": (0.24, 0.07, 1.0),      # Glowing crimson edge
    "dark_tint": (0.18, 0.04, 0.28),        # Multiply-pass dark crimson strand tint
    "fb_decay": 0.90,                       # Feedback buffer persistence (0.90-0.94)
    "gather_particles": 110,
    "emit_particles": 160,
    "release_particles": 1200,
    "release_speed": 290.0,
    "buoyancy_y": -14.0,
    "curl_strength": 240.0,
    "drag": 0.965,
    "lights_radius_idle": 110.0,
    "lights_radius_emit": 255.0,
}


class AetherHero:
    """
    Isolated Scarlet Witch / Aether material:
    - Persistent half-res feedback buffer warped by curl flow for viscous torn-cloth strands
    - Ragged fBm-thresholded body (never a plain Gaussian circle)
    - Dark crimson multiply pass so strands are partly dark and partly glowing
    - Flow-field fingertip strands (no fixed cos/sin geometry)
    """

    def __init__(self, cfg: dict | None = None):
        self.cfg = dict(WANDA_CFG if cfg is None else cfg)
        self._impulse_t = 0.0
        self._t = 0.0

        # Persistent quarter/half-res feedback & ragged body maps
        self._qw, self._qh = 320, 180
        self._fb = np.zeros((self._qh, self._qw), dtype=np.float32)
        self._fbm = _make_tileable_fbm(256, octaves=4, seed=61)
        self._curl_x, self._curl_y = _make_curl_field(128, seed=89)
        yy, xx = np.mgrid[0:self._qh, 0:self._qw].astype(np.float32)
        self._grid_x = xx
        self._grid_y = yy
        self._fbm_gx = (xx / float(self._qw)) * 256.0
        self._fbm_gy = (yy / float(self._qh)) * 256.0
        self._active_blobs: list[tuple[float, float, float, float, float]] = []  # (px, py, rad, density, core_gain)
        self._attractors: list[tuple[float, float, float]] = []
        self._smoke_emitters: list[tuple[float, float, float, float]] = []

    @property
    def input_locked(self) -> bool:
        return False

    @property
    def suppress_eyes(self) -> bool:
        return False

    def begin_frame(self, dt: float) -> None:
        self._t += dt
        self._impulse_t = max(0.0, self._impulse_t - dt)
        self._active_blobs.clear()
        self._attractors.clear()
        self._smoke_emitters.clear()

    def _deposit_ragged_mass(self, px: float, py: float, radius_px: float, density: float, core_gain: float) -> None:
        self._active_blobs.append((px, py, radius_px, density, core_gain))

    def _deposit_fingertip_strands(self, hd: HandState, w: int, h: int, px: float, py: float, energy: float) -> None:
        """Advect 5 fingertip-anchored strands directly through the curl-noise flow field."""
        if hd.landmarks_px is None or hd.landmarks_px.shape != (21, 2):
            return
        sx_scale = self._qw / float(w)
        sy_scale = self._qh / float(h)
        cs = 128
        for tid in (4, 8, 12, 16, 20):
            fx = float(hd.landmarks_px[tid, 0])
            fy = float(hd.landmarks_px[tid, 1])
            if fx <= 1.0 and fy <= 1.0:
                continue
            cx = fx * sx_scale
            cy = fy * sy_scale
            prev = (int(round(cx)), int(round(cy)))
            for step_i in range(7):
                gx = int(cx + self._t * 22.0) % cs
                gy = int(cy - self._t * 14.0) % cs
                vx = float(self._curl_x[gy, gx]) * 5.2
                vy = float(self._curl_y[gy, gx]) * 5.2
                # Gentle pull toward palm core
                tx = px * sx_scale - cx
                ty = py * sy_scale - cy
                cx += vx + tx * 0.16
                cy += vy + ty * 0.16
                cur = (int(round(cx)), int(round(cy)))
                val = float((0.85 - step_i * 0.09) * energy)
                if 0 <= cur[0] < self._qw and 0 <= cur[1] < self._qh and 0 <= prev[0] < self._qw and 0 <= prev[1] < self._qh:
                    cv2.line(self._fb, prev, cur, min(1.8, val), 1, lineType=cv2.LINE_AA)
                prev = cur

    def idle(
        self,
        emitter: EmissionBuffer,
        palette: HeroPalette,
        particles: ParticlePool,
        hd: HandState,
        st: HandPowerState,
        px: float,
        py: float,
        lights: list,
        pscale: float,
    ) -> None:
        self._deposit_ragged_mass(px, py, 36.0, 0.48, 0.35)
        lights.append((px, py, self.cfg["lights_radius_idle"], 0.20))

    def gather(
        self,
        emitter: EmissionBuffer,
        palette: HeroPalette,
        particles: ParticlePool,
        hd: HandState,
        st: HandPowerState,
        px: float,
        py: float,
        lights: list,
        pscale: float,
    ) -> None:
        # W3: Fibres stream inward like liquid drawn into the fist; mass tightens & pulses. No ring.
        c = st.charge
        self._deposit_ragged_mass(px, py, 48.0 + 28.0 * c, 0.85 + 0.45 * c, 0.85 + 0.9 * c)
        self._deposit_fingertip_strands(hd, emitter.full_w, emitter.full_h, px, py, 0.45 + 0.55 * c)
        particles.spawn_gather(
            px, py,
            count=max(30, int(self.cfg["gather_particles"] * (0.5 + c) * pscale)),
            radius=92.0 + 34.0 * c,
            swirl_speed=175.0 + 130.0 * c,
        )
        self._attractors.append((px, py, 30000.0 + 32000.0 * c))
        lights.append((px, py, 145.0 + 105.0 * c, 0.40 + 0.55 * c))

    def release(
        self,
        emitter: EmissionBuffer,
        palette: HeroPalette,
        particles: ParticlePool,
        hd: HandState,
        st: HandPowerState,
        px: float,
        py: float,
        lights: list,
        pscale: float,
    ) -> None:
        # W4: NO ring, NO 18 radial streaks, NO full-frame flash. Tight core flash + 150ms flow impulse.
        self._impulse_t = 0.16
        burst_n = max(200, int(self.cfg["release_particles"] * (0.65 + 0.65 * st.release_strength) * pscale))
        particles.spawn_burst(
            px, py,
            count=burst_n,
            speed=self.cfg["release_speed"] * (0.7 + 0.6 * st.release_strength),
            life_range=(0.55, 1.35),
            spark_ratio=0.14,
            soot_ratio=0.0,
        )
        self._deposit_ragged_mass(px, py, 95.0, 1.5, 2.2 * st.release_strength)
        emitter.add_disc(px, py, 24.0, 3.2 * st.release_strength, self.cfg["core_color"])

    def emit(
        self,
        emitter: EmissionBuffer,
        palette: HeroPalette,
        particles: ParticlePool,
        hd: HandState,
        st: HandPowerState,
        px: float,
        py: float,
        lights: list,
        pscale: float,
    ) -> None:
        # W5: Hovering ragged aether mass above palm with strands coiling around fingers.
        e = max(0.0, st.energy)
        self._deposit_ragged_mass(px, py - 10.0 * e, 66.0 + 46.0 * e, 1.05 * e, 1.35 * e)
        self._deposit_fingertip_strands(hd, emitter.full_w, emitter.full_h, px, py, e)
        if e > 0.20:
            particles.spawn_plume(
                px, py,
                count=max(26, int(self.cfg["emit_particles"] * e * pscale)),
                spread_px=38.0,
                rise_speed=48.0,
                spark_ratio=0.08,
            )
            self._attractors.append((px, py - 10.0 * e, 9500.0 * e))
        lights.append((px, py, self.cfg["lights_radius_emit"], 0.95 * e))

    def decay(
        self,
        emitter: EmissionBuffer,
        palette: HeroPalette,
        particles: ParticlePool,
        hd: HandState,
        st: HandPowerState,
        px: float,
        py: float,
        lights: list,
        pscale: float,
    ) -> None:
        # W6: Strands retract smoothly into core, then dim.
        e = max(0.0, st.energy)
        self._deposit_ragged_mass(px, py, 30.0 + 36.0 * e, 0.78 * e, 0.65 * e)
        self._attractors.append((px, py, 16000.0))
        lights.append((px, py, 155.0, 0.48 * e))

    def finish_frame(
        self,
        dt: float,
        work_frame: np.ndarray,
        emitter: EmissionBuffer,
        palette: HeroPalette,
        particles: ParticlePool,
        smoke: SmokeLayer,
        use_smoke: bool,
    ) -> None:
        # 1. Advect feedback buffer by curl flow & decay
        cs = 128
        fx = cv2.resize(self._curl_x, (self._qw, self._qh), interpolation=cv2.INTER_LINEAR)
        fy = cv2.resize(self._curl_y, (self._qw, self._qh), interpolation=cv2.INTER_LINEAR)
        flow_amp = 4.6 if self._impulse_t > 0.0 else 2.2
        map_x = np.clip(self._grid_x - fx * flow_amp, 0, self._qw - 1)
        map_y = np.clip(self._grid_y - fy * flow_amp, 0, self._qh - 1)
        self._fb = cv2.remap(self._fb, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        self._fb *= float(self.cfg["fb_decay"])

        # 2. Step particles & splat low-drag swarm into feedback buffer for silky trails
        particles.step(
            dt=dt,
            attractors=self._attractors,
            curl_strength=self.cfg["curl_strength"] * (2.6 if self._impulse_t > 0.0 else 1.0),
            drag=self.cfg["drag"],
            buoyancy_y=self.cfg["buoyancy_y"],
        )
        alive = np.flatnonzero(particles.life > 0.0)
        if alive.size > 0:
            sx = (particles.px[alive] * (self._qw / float(emitter.full_w))).astype(np.int32)
            sy = (particles.py[alive] * (self._qh / float(emitter.full_h))).astype(np.int32)
            valid = (sx >= 0) & (sx < self._qw) & (sy >= 0) & (sy < self._qh)
            if np.any(valid):
                idx = alive[valid]
                t_life = np.clip(particles.life[idx] / particles.max_life[idx], 0.0, 1.0)
                flat = sy[valid] * self._qw + sx[valid]
                splat = np.bincount(flat, weights=t_life * 0.42, minlength=self._qw * self._qh).reshape(self._qh, self._qw).astype(np.float32)
                self._fb = np.clip(self._fb + splat, 0.0, 2.4)

        # 3. Ragged-edge domain-warped fBm mass (never a plain Gaussian circle!)
        ragged_q = np.zeros((self._qh, self._qw), dtype=np.float32)
        core_q = np.zeros((self._qh, self._qw), dtype=np.float32)
        if self._active_blobs:
            mx = (self._fbm_gx + self._t * 16.0) % 256.0
            my = (self._fbm_gy + self._t * 28.0) % 256.0
            noise = cv2.remap(self._fbm, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            scx = self._qw / float(emitter.full_w)
            scy = self._qh / float(emitter.full_h)
            for bx, by, brad, dens, cgain in self._active_blobs:
                cx = bx * scx
                cy = by * scy
                r = max(8.0, brad * scx)
                yy, xx = np.ogrid[0:self._qh, 0:self._qw]
                dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
                radial = np.clip(1.0 - dist / (r * 1.35), -0.5, 1.0)
                # smoothstep(t0, t1, noise + radial_falloff)
                v = np.clip((radial + (noise - 0.5) * 0.85 - 0.08) / 0.45, 0.0, 1.0)
                v = v * v * (3.0 - 2.0 * v)
                ragged_q = np.maximum(ragged_q, v * float(dens))
                c_rad = np.exp(-((dist) ** 2) / (2.0 * (r * 0.24) ** 2)).astype(np.float32)
                core_q = np.maximum(core_q, c_rad * float(cgain))

        # 4. Dark crimson multiply pass so strands are partly dark & partly glowing (W1)
        fibre_dark = np.clip(self._fb * 0.42 + ragged_q * 0.58, 0.0, 1.0)
        if float(fibre_dark.max()) > 0.04:
            dark_q = (np.clip(1.0 - fibre_dark * 0.52, 0.36, 1.0) * 255.0).astype(np.uint8)
            dark_full = cv2.resize(dark_q, (work_frame.shape[1], work_frame.shape[0]), interpolation=cv2.INTER_LINEAR)
            cv2.multiply(work_frame, cv2.cvtColor(dark_full, cv2.COLOR_GRAY2BGR), dst=work_frame, scale=1.0 / 255.0)

        # 5. Glowing crimson + soft white-pink core pass into half-res HDR buffer
        col_b = np.array(self.cfg["body_color"], dtype=np.float32)
        col_h = np.array(self.cfg["bright_color"], dtype=np.float32)
        col_c = np.array(self.cfg["core_color"], dtype=np.float32)
        glow_q = (
            ragged_q[:, :, None] * col_b * 1.15
            + np.clip(self._fb, 0.0, 1.8)[:, :, None] * col_h * 0.72
            + core_q[:, :, None] * col_c * 1.25
        )
        emitter.buf += cv2.resize(glow_q, (emitter.w, emitter.h), interpolation=cv2.INTER_LINEAR)
        particles.render_emission(emitter, palette, brightness=0.45, max_spark_streaks=40)

    def post_composite(self, out: np.ndarray, dt: float, face_landmarks, hands) -> np.ndarray:
        return out
