"""Restored pre-rework Scarlet Witch baseline (strong white-hot core, red spill, fingertip tendrils & readable palm glow)."""

import math
import numpy as np

from .fxcore import EmissionBuffer, HeroPalette
from .fx_particles import ParticlePool, SmokeLayer
from .gestures import HandState
from .power_state import HandPowerState


class AetherBaselineHero:
    """
    Restored Wanda baseline from the realism pass (before the per-hero Aether rework):
    - Strong glowing crimson mist ball + white-hot core
    - Red light spill lighting skin/face & readable palm glow
    - Fingertip tendrils + 2 orbiting spiral filaments
    - Smoke plume + particle burst + radial chaos streaks on release
    """

    def __init__(self):
        self._angle = 0.0
        self._smoke_emitters: list[tuple[float, float, float, float]] = []
        self._attractors: list[tuple[float, float, float]] = []
        self._blast_rings: list[list[float]] = []
        self._blast_streaks: list[tuple[float, float, float, float]] = []

    @property
    def input_locked(self) -> bool:
        return False

    @property
    def suppress_eyes(self) -> bool:
        return False

    def begin_frame(self, dt: float) -> None:
        self._angle += dt * 1.45
        self._smoke_emitters.clear()
        self._attractors.clear()

    def _draw_scarlet_tendrils(
        self,
        emitter: EmissionBuffer,
        palette: HeroPalette,
        hd: HandState,
        px: float,
        py: float,
        energy: float,
    ) -> None:
        w, h = emitter.full_w, emitter.full_h
        if hd.landmarks_px is not None and hd.landmarks_px.shape == (21, 2):
            for k, tid in enumerate((4, 8, 12, 16, 20)):
                tx = float(np.clip(hd.landmarks_px[tid, 0], 0.0, w - 1))
                ty = float(np.clip(hd.landmarks_px[tid, 1], 0.0, h - 1))
                if tx == 0.0 and ty == 0.0:
                    continue
                phase = self._angle * 3.8 + k * 1.25
                prev = (tx, ty)
                for seg in range(1, 5):
                    u = seg / 4.0
                    swirl_r = (10.0 + 22.0 * u) * energy
                    nx = tx + (px - tx) * (0.28 * u) + math.cos(phase + u * 2.6) * swirl_r
                    ny = ty + (py - ty) * (0.28 * u) + math.sin(phase + u * 2.6) * swirl_r
                    emitter.add_line(
                        prev,
                        (nx, ny),
                        max(1.5, 3.2 * (1.0 - 0.55 * u)),
                        (1.25 - 0.65 * u) * energy,
                        palette.core if seg == 1 else palette.primary,
                    )
                    prev = (nx, ny)

        for loop_i in range(2):
            base = self._angle * (2.8 if loop_i == 0 else -3.4) + loop_i * math.pi
            prev = None
            for seg in range(12):
                u = seg / 11.0
                ang = base + u * 2.9
                rad = (20.0 + 36.0 * energy) * (0.55 + 0.55 * math.sin(u * math.pi))
                pt = (px + math.cos(ang) * rad, py + math.sin(ang) * rad)
                if prev is not None:
                    emitter.add_line(prev, pt, 2.0, 0.95 * energy * (1.0 - 0.35 * u), palette.primary)
                prev = pt

    def idle(self, emitter, palette, particles, hd, st, px, py, lights, pscale) -> None:
        emitter.add_disc(px, py, 20.0, 0.45, palette.primary)
        lights.append((px, py, 105.0, 0.20))

    def gather(self, emitter, palette, particles, hd, st, px, py, lights, pscale) -> None:
        c = st.charge
        jx = float(np.random.uniform(-st.jitter, st.jitter)) if st.jitter > 0.1 else 0.0
        jy = float(np.random.uniform(-st.jitter, st.jitter)) if st.jitter > 0.1 else 0.0
        emitter.add_disc(px + jx, py + jy, 28.0 + 26.0 * c, 0.9 + 1.4 * c, palette.primary)
        emitter.add_disc(px + jx, py + jy, 10.0 + 12.0 * c, 1.4 + 1.8 * c, palette.core)
        self._draw_scarlet_tendrils(emitter, palette, hd, px + jx, py + jy, 0.35 + 0.55 * c)
        particles.spawn_gather(
            px + jx,
            py + jy,
            count=max(30, int((90 + 160 * c) * pscale)),
            radius=85.0 + 35.0 * c,
            swirl_speed=150.0 + 140.0 * c,
        )
        self._attractors.append((px + jx, py + jy, 22000.0 + 28000.0 * c))
        self._smoke_emitters.append((px + jx, py + jy, 115.0 + 55.0 * c, 0.35 + 0.50 * c))
        lights.append((px + jx, py + jy, 140.0 + 110.0 * c, 0.35 + 0.65 * c))

    def release(self, emitter, palette, particles, hd, st, px, py, lights, pscale) -> None:
        self._blast_rings.append([px, py, 28.0, 1.0])
        burst_n = max(200, int((1800 + 2800 * st.release_strength) * pscale))
        particles.spawn_burst(
            px,
            py,
            count=burst_n,
            speed=210.0 + 240.0 * st.release_strength,
            life_range=(0.45, 1.45),
            spark_ratio=0.08,
            soot_ratio=0.0,
        )
        for k in range(18):
            self._blast_streaks.append((px, py, k * (2.0 * math.pi / 18.0) + float(np.random.uniform(-0.1, 0.1)), 1.0))

    def emit(self, emitter, palette, particles, hd, st, px, py, lights, pscale) -> None:
        e = max(0.0, st.energy)
        emitter.add_disc(px, py, 34.0 + 36.0 * e, 1.85 * e, palette.primary)
        emitter.add_disc(px, py, 12.0 + 16.0 * e, 2.9 * e, palette.core)
        self._draw_scarlet_tendrils(emitter, palette, hd, px, py, e)
        if e > 0.20:
            particles.spawn_plume(px, py, count=max(30, int(170 * e * pscale)), spread_px=36.0, rise_speed=65.0, spark_ratio=0.08)
        self._smoke_emitters.append((px, py - 18.0 * e, 165.0 + 95.0 * e, 0.78 * e))
        lights.append((px, py, 185.0 + 125.0 * e, 1.0 * e))

    def decay(self, emitter, palette, particles, hd, st, px, py, lights, pscale) -> None:
        e = max(0.0, st.energy)
        emitter.add_disc(px, py, 34.0 + 36.0 * e, 1.85 * e, palette.primary)
        emitter.add_disc(px, py, 12.0 + 16.0 * e, 2.9 * e, palette.core)
        self._draw_scarlet_tendrils(emitter, palette, hd, px, py, e)
        self._smoke_emitters.append((px, py - 18.0 * e, 165.0 + 95.0 * e, 0.78 * e))
        lights.append((px, py, 185.0 + 125.0 * e, 1.0 * e))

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
        next_rings = []
        for rx, ry, rad, alpha in self._blast_rings:
            if alpha > 0.05:
                emitter.add_ring(rx, ry, rad, max(2.0, 9.0 * alpha), alpha * 2.2, palette.primary)
                next_rings.append([rx, ry, rad + 22.0, alpha * 0.87])
        self._blast_rings = next_rings

        next_streaks = []
        for bx, by, ang, alpha in self._blast_streaks:
            if alpha > 0.06:
                r1 = 26.0 + (1.0 - alpha) * 180.0
                r2 = r1 + 95.0 * alpha
                emitter.add_line(
                    (bx + math.cos(ang) * r1, by + math.sin(ang) * r1),
                    (bx + math.cos(ang) * r2, by + math.sin(ang) * r2),
                    max(1.5, 4.0 * alpha),
                    alpha * 2.0,
                    palette.core,
                )
                next_streaks.append((bx, by, ang, alpha * 0.84))
        self._blast_streaks = next_streaks

        if use_smoke and self._smoke_emitters:
            smoke.sample_and_apply(
                dt=dt,
                emitters=self._smoke_emitters,
                emitter_buf=emitter,
                work_frame=work_frame,
                palette=palette,
                darken_strength=0.0,
                scroll_speed=22.0,
            )

        particles.step(dt=dt, attractors=self._attractors, curl_strength=175.0, drag=0.95, buoyancy_y=-24.0)
        particles.render_emission(emitter, palette, brightness=0.84, max_spark_streaks=50)

    def post_composite(self, out: np.ndarray, dt: float, face_landmarks, hands) -> np.ndarray:
        return out
