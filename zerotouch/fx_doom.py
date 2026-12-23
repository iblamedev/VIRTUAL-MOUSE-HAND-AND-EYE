"""Doctor Doom hero VFX: clod sprites, matter transition, cream blast, full SMOTHER/BLACKOUT/MASK_REVEAL sequence."""

from enum import Enum
import math
import cv2
import numpy as np

from .fxcore import EmissionBuffer, HeroPalette
from .fx_particles import ParticlePool, SmokeLayer, _make_tileable_fbm
from .gestures import HandState
from .power_state import HandPowerState


class DoomPhase(str, Enum):
    ARMED = "ARMED"
    BLAST = "BLAST"
    SMOTHER = "SMOTHER"
    BLACKOUT = "BLACKOUT"
    CLEAR = "CLEAR"
    UNLOCK = "UNLOCK"


DOOM_CFG: dict = {
    # Colours (BGR float 0..1)
    "primary_color": (0.18, 0.90, 0.16),
    "spark_color": (0.78, 1.0, 0.80),
    "cream_color": (0.80, 0.96, 1.0),
    "dust_tint": (0.32, 0.42, 0.48),      # Subtle tan dust on leading smother edge only
    # Sequence durations (seconds)
    "blast_dur": 0.25,
    "smother_dur": 1.35,
    "blackout_dur": 0.50,
    "clear_dur": 0.90,
    "unlock_dur": 0.30,
    # Material / clods
    "max_clods": 280,
    "gravity": 560.0,
    "clod_drag": 0.985,
    "smoke_scroll": 36.0,
    "smoke_darken": 0.62,
    "wisp_count": 6,
    "buoyancy_y": -64.0,
    "curl_strength": 155.0,
    "drag": 0.94,
}


def _bake_clod_sprites(count: int = 10, seed: int = 31) -> list[np.ndarray]:
    """Pre-render noisy irregular dark dirt/soot clod RGBA sprites (albedo 0.08-0.20)."""
    rng = np.random.default_rng(seed)
    sprites: list[np.ndarray] = []
    for k in range(count):
        # Heavy-tailed size: mostly 6-12px, a few chunky 16-22px
        sz = int(rng.choice([7, 8, 9, 10, 11, 12, 14, 17, 20, 22]))
        c = sz * 0.5
        rgba = np.zeros((sz, sz, 4), dtype=np.uint8)
        n_verts = int(rng.integers(6, 10))
        angles = np.linspace(0.0, 2.0 * math.pi, n_verts, endpoint=False)
        pts = []
        for a in angles:
            r = c * float(rng.uniform(0.50, 0.92))
            pts.append([int(round(c + math.cos(a) * r)), int(round(c + math.sin(a) * r))])
        poly = np.array(pts, dtype=np.int32)
        alpha = np.zeros((sz, sz), dtype=np.uint8)
        cv2.fillPoly(alpha, [poly], 255, lineType=cv2.LINE_AA)
        luma = rng.uniform(18.0, 48.0, (sz, sz)).astype(np.uint8)
        rgba[:, :, 0] = (luma * 0.92).astype(np.uint8)
        rgba[:, :, 1] = luma
        rgba[:, :, 2] = (luma * 0.90).astype(np.uint8)
        rgba[:, :, 3] = alpha
        sprites.append(rgba)
    return sprites


class DoomHero:
    """Isolated Doctor Doom hero: matter-transition clods, calm wisps & full loop sequence."""

    def __init__(self, cfg: dict | None = None):
        self.cfg = dict(DOOM_CFG if cfg is None else cfg)
        self._sprites = _bake_clod_sprites(10)
        self._rng = np.random.default_rng(101)

        # Master sequence state
        self.seq_phase: DoomPhase = DoomPhase.ARMED
        self.seq_t = 0.0
        self.cycle_count = 0
        self._blast_origin = (0.5, 0.56)
        self._last_core_px = (640.0, 400.0)
        self._flash_frames = 0
        self._shake = 0.0

        # Ballistic dirt clods (SoA)
        cap = int(self.cfg["max_clods"])
        self._clod_cap = cap
        self._clod_cursor = 0
        self._cx = np.zeros(cap, dtype=np.float32)
        self._cy = np.zeros(cap, dtype=np.float32)
        self._cvx = np.zeros(cap, dtype=np.float32)
        self._cvy = np.zeros(cap, dtype=np.float32)
        self._clife = np.zeros(cap, dtype=np.float32)
        self._cdepth = np.ones(cap, dtype=np.float32)
        self._cidx = np.zeros(cap, dtype=np.int32)

        # Quarter-res ragged smother noise
        self._qw, self._qh = 320, 180
        self._fbm = _make_tileable_fbm(256, octaves=4, seed=43)
        yy, xx = np.mgrid[0:self._qh, 0:self._qw].astype(np.float32)
        self._gx = (xx / float(self._qw)) * 256.0
        self._gy = (yy / float(self._qh)) * 256.0
        self._t = 0.0

        self._smoke_emitters: list[tuple[float, float, float, float]] = []
        self._attractors: list[tuple[float, float, float]] = []
        self._wisp_emitters: list[tuple[float, float, float]] = []

    @property
    def input_locked(self) -> bool:
        return self.seq_phase in (DoomPhase.BLAST, DoomPhase.SMOTHER, DoomPhase.BLACKOUT, DoomPhase.CLEAR)

    @property
    def suppress_eyes(self) -> bool:
        return self.seq_phase in (DoomPhase.BLAST, DoomPhase.SMOTHER, DoomPhase.BLACKOUT, DoomPhase.CLEAR)

    def trigger_sequence(self, palm_norm: tuple[float, float] = (0.5, 0.56)) -> None:
        """Debug trigger: start the Doom BLAST -> SMOTHER -> BLACKOUT -> CLEAR -> UNLOCK loop."""
        self._blast_origin = palm_norm
        self.seq_phase = DoomPhase.BLAST
        self.seq_t = 0.0
        self._flash_frames = 3
        self._shake = 5.5
        self._spawn_clods(palm_norm[0] * 1280.0, palm_norm[1] * 720.0, count=190, speed=420.0, fly_to_cam=True)

    def jump_next_phase(self) -> DoomPhase:
        order = (
            DoomPhase.ARMED,
            DoomPhase.BLAST,
            DoomPhase.SMOTHER,
            DoomPhase.BLACKOUT,
            DoomPhase.CLEAR,
            DoomPhase.UNLOCK,
        )
        nxt = order[(order.index(self.seq_phase) + 1) % len(order)]
        self.seq_phase = nxt
        self.seq_t = 0.0
        if nxt == DoomPhase.BLAST:
            self._flash_frames = 3
            self._shake = 5.5
            self._spawn_clods(self._blast_origin[0] * 1280.0, self._blast_origin[1] * 720.0, count=180, speed=420.0, fly_to_cam=True)
        return self.seq_phase

    def _spawn_clods(self, cx: float, cy: float, count: int, speed: float, fly_to_cam: bool = False) -> None:
        n = min(count, self._clod_cap)
        for _ in range(n):
            i = self._clod_cursor
            self._clod_cursor = (i + 1) % self._clod_cap
            ang = float(self._rng.uniform(-math.pi * 0.92, math.pi * 0.12))
            if fly_to_cam:
                ang = float(self._rng.uniform(0.0, 2.0 * math.pi))
            spd = float(self._rng.uniform(0.28, 1.35)) * speed
            self._cx[i] = cx + float(self._rng.uniform(-18.0, 18.0))
            self._cy[i] = cy + float(self._rng.uniform(-14.0, 14.0))
            self._cvx[i] = math.cos(ang) * spd
            self._cvy[i] = math.sin(ang) * spd - (60.0 if fly_to_cam else 20.0)
            self._clife[i] = float(self._rng.uniform(0.75, 1.75))
            self._cdepth[i] = float(self._rng.uniform(0.7, 1.7)) if fly_to_cam else 1.0
            self._cidx[i] = int(self._rng.integers(0, len(self._sprites)))

    def begin_frame(self, dt: float) -> None:
        self._t += dt
        self.seq_t += dt
        self._shake = max(0.0, self._shake * math.exp(-dt * 10.0))
        self._smoke_emitters.clear()
        self._attractors.clear()
        self._wisp_emitters.clear()

        # Advance master sequence state machine
        if self.seq_phase == DoomPhase.BLAST and self.seq_t >= self.cfg["blast_dur"]:
            self.seq_phase = DoomPhase.SMOTHER
            self.seq_t = 0.0
        elif self.seq_phase == DoomPhase.SMOTHER and self.seq_t >= self.cfg["smother_dur"]:
            self.seq_phase = DoomPhase.BLACKOUT
            self.seq_t = 0.0
        elif self.seq_phase == DoomPhase.BLACKOUT and self.seq_t >= self.cfg["blackout_dur"]:
            self.seq_phase = DoomPhase.CLEAR
            self.seq_t = 0.0
        elif self.seq_phase == DoomPhase.CLEAR and self.seq_t >= self.cfg["clear_dur"]:
            self.seq_phase = DoomPhase.UNLOCK
            self.seq_t = 0.0
        elif self.seq_phase == DoomPhase.UNLOCK and self.seq_t >= self.cfg["unlock_dur"]:
            self.cycle_count += 1
            self.seq_phase = DoomPhase.ARMED
            self.seq_t = 0.0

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
        # D-a: 6 thin green flame-like wisps curling up from palm + tiny core + lower-face spill
        self._last_core_px = (px, py)
        emitter.add_disc(px, py, 8.0, 1.35, self.cfg["spark_color"])
        for k in range(self.cfg["wisp_count"]):
            phase = self._t * (3.1 + 0.45 * k) + k * 1.15
            prev = (px + math.sin(phase) * 8.0, py)
            for seg in range(1, 5):
                u = seg / 4.0
                nx = px + math.sin(phase + u * 2.4) * (10.0 + 18.0 * u)
                ny = py - u * (38.0 + 16.0 * (k % 3))
                emitter.add_line(prev, (nx, ny), max(1.2, 2.8 * (1.0 - 0.6 * u)), (1.1 - 0.65 * u), self.cfg["primary_color"])
                prev = (nx, ny)
        lights.append((px, py, 145.0, 0.34))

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
        # D-b: Column of dense green smoke above fist, dark ash peeling off, bright spark inside
        c = st.charge
        self._last_core_px = (px, py)
        emitter.add_disc(px, py, 7.0 + 10.0 * c, 2.0 + 1.8 * c, self.cfg["spark_color"])
        self._smoke_emitters.append((px, py - 38.0 * c, 95.0 + 55.0 * c, 0.55 + 0.40 * c))
        particles.spawn_gather(px, py, count=max(24, int(95 * (0.4 + c) * pscale)), radius=70.0 + 30.0 * c, swirl_speed=120.0 + 95.0 * c)
        if self._rng.random() < 0.45 + 0.35 * c:
            self._spawn_clods(px, py - 24.0 * c, count=3, speed=110.0, fly_to_cam=False)
        self._attractors.append((px, py, 18000.0 + 22000.0 * c))
        lights.append((px, py, 145.0 + 115.0 * c, 0.40 + 0.62 * c))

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
        # Trigger full Doom sequence!
        self._last_core_px = (px, py)
        self.trigger_sequence((hd.palm_center[0], hd.palm_center[1]))
        emitter.add_disc(px, py, 68.0, 4.2, self.cfg["cream_color"])
        particles.spawn_burst(
            px, py,
            count=max(220, int(1400 * pscale)),
            speed=320.0,
            life_range=(0.35, 1.0),
            spark_ratio=0.06,
            soot_ratio=0.35,
        )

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
        # D-e: Volumetric green plume at top, shedding black clods from lower edge
        e = max(0.0, st.energy)
        self._last_core_px = (px, py)
        emitter.add_disc(px, py, 8.0 + 8.0 * e, 2.7 * e, self.cfg["spark_color"])
        self._smoke_emitters.append((px, py - 42.0 * e, 160.0 + 90.0 * e, 0.85 * e))
        if e > 0.18:
            particles.spawn_plume(px, py - 14.0, count=max(24, int(145 * e * pscale)), spread_px=38.0, rise_speed=125.0, soot_ratio=0.22, spark_ratio=0.05)
            if self._rng.random() < 0.55:
                self._spawn_clods(px, py + 8.0, count=4, speed=135.0, fly_to_cam=False)
        lights.append((px, py, 240.0, 0.90 * e))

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
        e = max(0.0, st.energy)
        emitter.add_disc(px, py, 10.0 * e + 4.0, 1.3 * e, self.cfg["primary_color"])
        lights.append((px, py, 130.0, 0.42 * e))

    def _step_and_render_clods(self, frame_u8: np.ndarray, dt: float) -> None:
        h, w = frame_u8.shape[:2]
        alive = np.flatnonzero(self._clife > 0.0)
        if alive.size == 0:
            return
        g = float(self.cfg["gravity"])
        drag = float(self.cfg["clod_drag"])
        self._cvx[alive] *= drag
        self._cvy[alive] = self._cvy[alive] * drag + g * dt
        self._cx[alive] += self._cvx[alive] * dt
        self._cy[alive] += self._cvy[alive] * dt
        self._clife[alive] -= dt
        # Clods flying toward camera grow slightly
        cam_mask = self._cdepth[alive] > 1.05
        if np.any(cam_mask):
            self._cdepth[alive[cam_mask]] += dt * 1.15

        core_x, core_y = self._last_core_px
        for i in alive[: self._clod_cap]:
            x = int(round(self._cx[i]))
            y = int(round(self._cy[i]))
            if x < -24 or x >= w + 24 or y < -24 or y >= h + 24:
                continue
            sp = self._sprites[int(self._cidx[i])]
            scale = float(np.clip(self._cdepth[i], 0.7, 2.8))
            if scale > 1.18:
                sh, sw = sp.shape[:2]
                sp = cv2.resize(sp, (max(4, int(sw * scale)), max(4, int(sh * scale))), interpolation=cv2.INTER_LINEAR)
            sh, sw = sp.shape[:2]
            # Proximity-lit green rim only when close to energy core
            dist = math.hypot(x - core_x, y - core_y)
            lit = float(np.clip(1.0 - dist / 240.0, 0.0, 1.0))

            # Stamp 2 positions along velocity vector for cheap motion blur
            for mb in (0.0, 0.016):
                bx = int(round(x - self._cvx[i] * mb)) - sw // 2
                by = int(round(y - self._cvy[i] * mb)) - sh // 2
                x0, y0 = max(0, bx), max(0, by)
                x1, y1 = min(w, bx + sw), min(h, by + sh)
                if x1 <= x0 or y1 <= y0:
                    continue
                sx0, sy0 = x0 - bx, y0 - by
                patch = sp[sy0 : sy0 + (y1 - y0), sx0 : sx0 + (x1 - x0)]
                alpha = (patch[:, :, 3].astype(np.float32) / 255.0) * (1.0 if mb == 0.0 else 0.45)
                col = patch[:, :, :3].astype(np.float32)
                if lit > 0.05:
                    col[:, :, 1] += lit * 130.0
                roi = frame_u8[y0:y1, x0:x1].astype(np.float32)
                a3 = alpha[:, :, None]
                frame_u8[y0:y1, x0:x1] = np.clip(roi * (1.0 - a3) + col * a3, 0, 255).astype(np.uint8)

    def _compute_smother_cover(self, progress: float, reverse: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Ragged advancing (or receding) quarter-res smoke front using fBm + smoothstep."""
        p = float(np.clip(progress, 0.0, 1.0))
        ox = self._blast_origin[0] * self._qw
        oy = self._blast_origin[1] * self._qh
        if reverse:
            ox, oy = self._qw * 0.5, self._qh * 0.46
        yy, xx = np.ogrid[0:self._qh, 0:self._qw]
        dist = np.sqrt((xx - ox) ** 2 + (yy - oy) ** 2)
        max_d = math.hypot(self._qw, self._qh) * 1.05
        # Animated scrolling fBm breaks up the circular front
        mx = (self._gx + self._t * 18.0) % 256.0
        my = (self._gy + self._t * 32.0) % 256.0
        n = cv2.remap(self._fbm, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        norm_d = dist / max_d
        front = (p * 1.38) - 0.14 if not reverse else (1.15 - p * 1.30)
        val = (front - norm_d + (n - 0.5) * 0.42)
        cover = np.clip(val / 0.24, 0.0, 1.0)
        cover = cover * cover * (3.0 - 2.0 * cover)
        if reverse:
            cover = np.clip(cover, 0.0, 1.0)
        # Leading edge band (emerald + subtle tan dust tint)
        edge = np.exp(-((val - 0.10) ** 2) / 0.018).astype(np.float32) * (0.65 if p < 0.96 else 0.0)
        return cover.astype(np.float32), edge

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
        if self.seq_phase == DoomPhase.BLAST and self._flash_frames > 0:
            self._flash_frames -= 1
            ox = self._blast_origin[0] * emitter.full_w
            oy = self._blast_origin[1] * emitter.full_h
            emitter.add_disc(ox, oy, 115.0, 4.5, self.cfg["cream_color"])

        if use_smoke and self._smoke_emitters and self.seq_phase == DoomPhase.ARMED:
            smoke.sample_and_apply(
                dt=dt,
                emitters=self._smoke_emitters,
                emitter_buf=emitter,
                work_frame=work_frame,
                palette=palette,
                darken_strength=self.cfg["smoke_darken"],
                scroll_speed=self.cfg["smoke_scroll"],
            )
        particles.step(
            dt=dt,
            attractors=self._attractors,
            curl_strength=self.cfg["curl_strength"],
            drag=self.cfg["drag"],
            buoyancy_y=self.cfg["buoyancy_y"],
        )
        particles.render_emission(emitter, palette, brightness=0.80, max_spark_streaks=35)
        self._step_and_render_clods(work_frame, dt)

    def post_composite(self, out: np.ndarray, dt: float, face_landmarks, hands) -> np.ndarray:
        h, w = out.shape[:2]

        # 1. Full-screen SMOTHER (fast quarter-res smoke + uint8 OpenCV multiply/add)
        if self.seq_phase == DoomPhase.SMOTHER:
            p = float(np.clip(self.seq_t / self.cfg["smother_dur"], 0.0, 1.0))
            cover_q, edge_q = self._compute_smother_cover(p, reverse=False)
            body_col = np.array([10.0, 22.0, 10.0], dtype=np.float32)
            edge_col = np.array([45.0, 185.0, 75.0], dtype=np.float32) + np.array(self.cfg["dust_tint"], dtype=np.float32) * 90.0
            smoke_q = (body_col * (1.0 - edge_q[:, :, None]) + edge_col * edge_q[:, :, None]) * cover_q[:, :, None]
            inv_q = (np.clip(1.0 - cover_q, 0.0, 1.0) * 255.0).astype(np.uint8)
            inv_full = cv2.cvtColor(cv2.resize(inv_q, (w, h), interpolation=cv2.INTER_LINEAR), cv2.COLOR_GRAY2BGR)
            smoke_full = cv2.resize(np.clip(smoke_q, 0, 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
            cv2.multiply(out, inv_full, dst=out, scale=1.0 / 255.0)
            cv2.add(out, smoke_full, dst=out)

        # 2. BLACKOUT (≥98% hidden, drifting faint green wisps)
        elif self.seq_phase == DoomPhase.BLACKOUT:
            mx = (self._gx + self._t * 14.0) % 256.0
            my = (self._gy + self._t * 28.0) % 256.0
            n = cv2.remap(self._fbm, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            wisp_q = np.clip((n - 0.58) * 1.8, 0.0, 1.0)[:, :, None]
            wisp_col_q = np.clip(wisp_q * np.array([8.0, 46.0, 10.0], dtype=np.float32), 0, 255).astype(np.uint8)
            wisp_full = cv2.resize(wisp_col_q, (w, h), interpolation=cv2.INTER_LINEAR)
            out = cv2.add(cv2.multiply(out, np.full_like(out, 5), scale=1.0 / 255.0), wisp_full)

        # 3. CLEAR: smoke clears outward back to the live camera feed
        elif self.seq_phase == DoomPhase.CLEAR:
            p = float(np.clip(self.seq_t / self.cfg["clear_dur"], 0.0, 1.0))
            cover_q, edge_q = self._compute_smother_cover(p, reverse=True)
            cov96 = cover_q * 0.96
            smoke_q = (np.array([10.0, 24.0, 10.0], dtype=np.float32) + edge_q[:, :, None] * np.array([25.0, 95.0, 25.0], dtype=np.float32)) * cov96[:, :, None]
            inv_q = (np.clip(1.0 - cov96, 0.0, 1.0) * 255.0).astype(np.uint8)
            inv_full = cv2.cvtColor(cv2.resize(inv_q, (w, h), interpolation=cv2.INTER_LINEAR), cv2.COLOR_GRAY2BGR)
            smoke_full = cv2.resize(np.clip(smoke_q, 0, 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
            cv2.multiply(out, inv_full, dst=out, scale=1.0 / 255.0)
            cv2.add(out, smoke_full, dst=out)

        # Short shake on BLAST
        if self._shake > 0.4:
            sx = int(round(np.random.uniform(-self._shake, self._shake)))
            sy = int(round(np.random.uniform(-self._shake, self._shake)))
            M = np.float32([[1, 0, sx], [0, 1, sy]])
            out = cv2.warpAffine(out, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        return out
