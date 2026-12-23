"""THOR (electric blue) <-> ODINFORCE (gold) transformation effect using LightningEngine & SilhouetteEmitter."""

import math
import time
import numpy as np

from .blink_grammar import BlinkEvent
from .char_form import LightningEngine, SilhouetteEmitter, ThorForm
from .fxcore import EmissionBuffer, EyeGlow, HeroPalette
from .fx_aura import AuraLayer
from .fx_particles import ParticlePool
from .gestures import HandState


THOR_PALETTE = HeroPalette(
    name="THOR",
    primary=(1.0, 0.58, 0.14),       # Electric blue (BGR 0..1)
    core=(1.0, 0.94, 0.85),          # White-blue core
    spill=(1.0, 0.62, 0.18),
    grade_strength=0.14,
    ambient_dim=0.68,
    exposure=1.42,
    spill_strength=0.78,
    anamorphic=0.22,
    has_aura=True,
)

ODIN_PALETTE = HeroPalette(
    name="ODINFORCE",
    primary=(0.10, 0.72, 1.0),       # Golden lightning (BGR 0..1)
    core=(0.76, 0.96, 1.0),          # White-hot gold core
    spill=(0.16, 0.75, 1.0),
    grade_strength=0.20,
    ambient_dim=0.74,
    exposure=1.55,
    spill_strength=0.95,
    anamorphic=0.30,
    has_aura=True,
)


class ThorEffect:
    """THOR (blue) <-> ODINFORCE (gold) triggered by deliberate blink."""

    def __init__(self, odin_toggle: bool = True):
        self.odin_toggle = odin_toggle
        self.form: ThorForm = ThorForm.THOR
        self.emitter = EmissionBuffer(1280, 720, scale=0.5)
        self.eye_glow = EyeGlow()
        self.aura = AuraLayer()
        self.silhouette = SilhouetteEmitter()
        self.lightning = LightningEngine(refresh_s=0.055)
        self.particles = ParticlePool(capacity=6000)
        self._transition_t = -1.0
        self._transition_dur = 0.80
        self._last_t: float | None = None
        self._crackle_t = 0.0
        self._rng = np.random.default_rng(202)

    def reset(self) -> None:
        self.form = ThorForm.THOR
        self._transition_t = -1.0

    def handle_blink(self, event: BlinkEvent) -> None:
        if event != BlinkEvent.DELIBERATE_BLINK:
            return
        if self.form == ThorForm.THOR:
            self.form = ThorForm.ODINFORCE
            self._transition_t = 0.0
        elif self.odin_toggle:
            self.form = ThorForm.THOR
            self._transition_t = 0.0

    def step_and_render(
        self,
        frame: np.ndarray,
        hands: list[HandState],
        face_landmarks=None,
        seg_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        now = time.monotonic()
        dt = (1.0 / 30.0) if self._last_t is None else max(0.004, min(0.08, now - self._last_t))
        self._last_t = now
        self._crackle_t += dt

        h, w = frame.shape[:2]
        self.emitter.resize(w, h)
        self.emitter.clear()
        work_frame = frame.copy()

        is_odin = self.form == ThorForm.ODINFORCE
        pal = ODIN_PALETTE if is_odin else THOR_PALETTE
        lights: list[tuple[float, float, float, float]] = []

        # Transition surge envelope (~0.8s)
        surge = 0.0
        if self._transition_t >= 0.0:
            self._transition_t += dt
            u = self._transition_t / self._transition_dur
            if u >= 1.0:
                self._transition_t = -1.0
            else:
                surge = math.sin(u * math.pi)

        # 1. Silhouette extraction + aura
        sil = self.silhouette.update(seg_mask, face_landmarks, w, h)
        self.aura.render(
            self.emitter, pal, face_landmarks, hands, seg_mask=seg_mask, lights=lights, now=now,
            intensity=(1.25 if is_odin else 0.78) + surge * 0.55,
        )

        # 2. Eyes (white-blue for Thor, gold-white for Odinforce)
        eyes = self.eye_glow.update(face_landmarks, w, h, now=now)
        if eyes:
            self.eye_glow.apply_iris_tint(work_frame, pal, eyes)
            self.eye_glow.render_emission(self.emitter, pal, eyes, lights)

        # 3. Lightning bolts along contour + hands + between hands
        segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
        crackle_boost = 1.45 if (self._crackle_t % 3.4) < 0.18 else 1.0
        if sil is not None and len(sil.contour_px) > 8:
            pts = sil.contour_px
            n = len(pts)
            n_arcs = (10 if is_odin else 5) + (4 if crackle_boost > 1.1 else 0)
            for _ in range(n_arcs):
                i = int(self._rng.integers(0, n))
                if self._transition_t >= 0.0 and self._transition_t < 0.35:
                    # Pull bolts inward toward chest during transition start
                    segs.append(((float(pts[i, 0]), float(pts[i, 1])), sil.center_px))
                elif self._rng.random() < (0.55 if is_odin else 0.30):
                    # Outward strike
                    reach = float(self._rng.uniform(55.0, 145.0 if is_odin else 85.0))
                    ox = float(pts[i, 0] + sil.normals[i, 0] * reach)
                    oy = float(pts[i, 1] + sil.normals[i, 1] * reach)
                    segs.append(((float(pts[i, 0]), float(pts[i, 1])), (ox, oy)))
                else:
                    # Jump between nearby contour points
                    j = (i + int(self._rng.integers(4, 14))) % n
                    segs.append(((float(pts[i, 0]), float(pts[i, 1])), (float(pts[j, 0]), float(pts[j, 1]))))

        # Hand arcs & between-hand bridge
        h_pts = []
        for hd in hands:
            hx = float(np.clip(hd.palm_center[0], 0.0, 1.0) * w)
            hy = float(np.clip(hd.palm_center[1], 0.0, 1.0) * h)
            h_pts.append((hx, hy))
            lights.append((hx, hy, 185.0 if is_odin else 140.0, 0.72 if is_odin else 0.45))
            for _ in range(3 if is_odin else 2):
                ang = float(self._rng.uniform(0.0, 2.0 * math.pi))
                r = float(self._rng.uniform(45.0, 105.0 if is_odin else 70.0))
                segs.append(((hx, hy), (hx + math.cos(ang) * r, hy + math.sin(ang) * r)))
        if len(h_pts) >= 2:
            d = math.hypot(h_pts[0][0] - h_pts[1][0], h_pts[0][1] - h_pts[1][1])
            if d < 480.0:
                segs.append((h_pts[0], h_pts[1]))
                if is_odin:
                    segs.append((h_pts[0], h_pts[1]))

        if segs:
            self.lightning.draw_bolts(
                self.emitter,
                segs,
                body_color=pal.primary,
                core_color=pal.core,
                jitter_px=(28.0 if is_odin else 19.0) * crackle_boost,
                branch_prob=0.62 if is_odin else 0.28,
                intensity=(1.85 if is_odin else 1.35) * crackle_boost + surge * 0.7,
                body_thick=3 if is_odin else 2,
                now=now,
            )

        # 4. Rising golden embers for Odinforce
        if is_odin and sil is not None:
            idx = int(self._rng.integers(0, len(sil.contour_px)))
            self.particles.spawn_plume(
                float(sil.contour_px[idx, 0]),
                float(sil.contour_px[idx, 1]),
                count=28,
                spread_px=45.0,
                rise_speed=110.0,
                spark_ratio=0.5,
            )
        self.particles.step(dt=dt, attractors=[], curl_strength=110.0, drag=0.95, buoyancy_y=-48.0)
        if is_odin:
            self.particles.render_emission(self.emitter, pal, brightness=0.85, max_spark_streaks=40)

        return self.emitter.composite(work_frame, palette=pal, lights=lights, pulse=0.94 + 0.06 * math.sin(now * 8.0))
