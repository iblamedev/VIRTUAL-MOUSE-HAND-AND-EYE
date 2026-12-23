"""BOB (plain) -> SENTRY (golden plasma + god-rays + veins) -> VOID (black figure + shadow palm & blackout)."""

import math
import time
import cv2
import numpy as np

from .blink_grammar import BlinkEvent, BlinkState
from .char_form import BobForm, LightningEngine, SilhouetteEmitter
from .fxcore import EmissionBuffer, EyeGlow, HeroPalette
from .fx_aura import AuraLayer
from .fx_particles import ParticlePool, _make_tileable_fbm
from .gestures import HandState
from .power_state import PowerPhase, PowerStateMachine


SENTRY_PALETTE = HeroPalette(
    name="SENTRY",
    primary=(0.12, 0.78, 1.0),       # Blazing golden plasma (BGR 0..1)
    core=(0.82, 0.98, 1.0),          # White-gold exploding sun core
    spill=(0.18, 0.78, 1.0),
    grade_strength=0.22,
    ambient_dim=0.80,
    exposure=1.65,
    spill_strength=1.05,
    anamorphic=0.32,
    has_aura=True,
)


class BobEffect:
    """
    BOB (normal camera) -> DELIBERATE_BLINK -> SENTRY -> LONG_CLOSE (2s) -> VOID -> LONG_CLOSE (2s) -> BOB.
    VOID includes palm charging (lensing dark core) and release (shadow dust + fast screen blackout wipe).
    """

    def __init__(self, violet_fringe: bool = False, void_eyes: bool = False):
        self.violet_fringe = violet_fringe
        self.void_eyes = void_eyes
        self.form: BobForm = BobForm.BOB
        self.emitter = EmissionBuffer(1280, 720, scale=0.5)
        self.eye_glow = EyeGlow()
        self.aura = AuraLayer()
        self.silhouette = SilhouetteEmitter()
        self.lightning = LightningEngine(refresh_s=0.055, seed=31)
        self.particles = ParticlePool(capacity=8000, seed=55)
        self.void_fsm = PowerStateMachine()

        self._fbm = _make_tileable_fbm(128, octaves=3, seed=97)
        self._ign_t = -1.0           # Sentry ignition (~1.0s)
        self._blackout_t = -1.0      # Void palm blackout (~0.60s total: 0.15 in, 0.20 black, 0.25 back)
        self._t = 0.0
        self._last_t: float | None = None
        self._rng = np.random.default_rng(303)

    def reset(self) -> None:
        self.form = BobForm.BOB
        self._ign_t = -1.0
        self._blackout_t = -1.0

    def handle_blink(self, event: BlinkEvent) -> None:
        if self.form == BobForm.BOB and event == BlinkEvent.DELIBERATE_BLINK:
            self.form = BobForm.SENTRY
            self._ign_t = 0.0
        elif self.form == BobForm.SENTRY and event == BlinkEvent.LONG_CLOSE:
            self.form = BobForm.VOID
        elif self.form == BobForm.VOID and event == BlinkEvent.LONG_CLOSE:
            self.form = BobForm.BOB
            self._blackout_t = -1.0

    def _apply_void_lensing(self, frame_u8: np.ndarray, cx: float, cy: float, strength: float) -> np.ndarray:
        """Dark gravity core that subtly bends background inward (cv2.remap)."""
        if strength <= 0.05:
            return frame_u8
        h, w = frame_u8.shape[:2]
        rad = int(85 + 65 * strength)
        x0, y0 = max(0, int(cx - rad)), max(0, int(cy - rad))
        x1, y1 = min(w, int(cx + rad)), min(h, int(cy + rad))
        if x1 - x0 < 16 or y1 - y0 < 16:
            return frame_u8
        roi = frame_u8[y0:y1, x0:x1]
        rh, rw = roi.shape[:2]
        yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
        dx = xx - (cx - x0)
        dy = yy - (cy - y0)
        d = np.sqrt(dx * dx + dy * dy) + 1e-4
        pull = np.exp(-(d * d) / (2.0 * (rad * 0.42) ** 2)) * (18.0 * strength)
        mx = np.clip(xx + (dx / d) * pull, 0, rw - 1)
        my = np.clip(yy + (dy / d) * pull, 0, rh - 1)
        out = frame_u8.copy()
        out[y0:y1, x0:x1] = cv2.remap(roi, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        # Black core with faint violet-grey rim
        cv2.circle(out, (int(cx), int(cy)), max(8, int(22 * strength)), (16, 12, 18), -1, lineType=cv2.LINE_AA)
        cv2.circle(out, (int(cx), int(cy)), max(10, int(25 * strength)), (120, 88, 125), 2, lineType=cv2.LINE_AA)
        return out

    def step_and_render(
        self,
        frame: np.ndarray,
        hands: list[HandState],
        face_landmarks=None,
        seg_mask: np.ndarray | None = None,
        blink_state: BlinkState | None = None,
    ) -> np.ndarray:
        now = time.monotonic()
        dt = (1.0 / 30.0) if self._last_t is None else max(0.004, min(0.08, now - self._last_t))
        self._last_t = now
        self._t += dt

        # BOB: completely plain camera image
        if self.form == BobForm.BOB:
            return frame

        h, w = frame.shape[:2]
        sil = self.silhouette.update(seg_mask, face_landmarks, w, h)

        # ---- SENTRY ----
        if self.form == BobForm.SENTRY:
            self.emitter.resize(w, h)
            self.emitter.clear()
            work = frame.copy()
            lights: list[tuple[float, float, float, float]] = []

            ign_flash = 0.0
            if self._ign_t >= 0.0:
                self._ign_t += dt
                if self._ign_t < 1.0:
                    ign_flash = math.sin(self._ign_t * math.pi) * 0.45
                else:
                    self._ign_t = -1.0

            # Collapse intensity smoothly while holding eyes closed for Void transition
            collapse = 1.0
            if blink_state is not None and blink_state.eyes_closed:
                collapse = max(0.18, 1.0 - blink_state.long_close_progress * 0.85)

            self.aura.render(
                self.emitter, SENTRY_PALETTE, face_landmarks, hands, seg_mask=seg_mask, lights=lights,
                now=now, intensity=1.45 * collapse,
            )

            # Diagonal flowing plasma streaks behind/around figure
            if sil is not None:
                cx, cy = sil.center_px
                lights.append((cx, cy, 380.0, 0.85 * collapse))
                pts = sil.contour_px
                n = len(pts)
                segs = []
                for _ in range(12):
                    i = int(self._rng.integers(0, n))
                    reach = float(self._rng.uniform(45.0, 145.0)) * collapse
                    ox = float(pts[i, 0] + sil.normals[i, 0] * reach)
                    oy = float(pts[i, 1] + sil.normals[i, 1] * reach)
                    segs.append(((float(pts[i, 0]), float(pts[i, 1])), (ox, oy)))
                self.lightning.draw_bolts(
                    self.emitter, segs,
                    body_color=SENTRY_PALETTE.primary,
                    core_color=SENTRY_PALETTE.core,
                    jitter_px=26.0, branch_prob=0.58, intensity=1.9 * collapse, body_thick=3, now=now,
                )
                # Cheap radial god-ray streaks via scaled additive feedback of emission buffer
                eb_small = cv2.resize(self.emitter.buf, (self.emitter.w // 2, self.emitter.h // 2), interpolation=cv2.INTER_LINEAR)
                M = cv2.getRotationMatrix2D((eb_small.shape[1] * 0.5, eb_small.shape[0] * 0.5), 0.0, 1.14)
                rays = cv2.warpAffine(eb_small, M, (eb_small.shape[1], eb_small.shape[0]))
                self.emitter.buf += cv2.resize(rays, (self.emitter.w, self.emitter.h), interpolation=cv2.INTER_LINEAR) * (0.42 * collapse)

                # Edge sparks
                idx = int(self._rng.integers(0, n))
                self.particles.spawn_plume(float(pts[idx, 0]), float(pts[idx, 1]), count=36, spread_px=40.0, rise_speed=135.0, spark_ratio=0.65)
            self.particles.step(dt=dt, attractors=[], curl_strength=130.0, drag=0.95, buoyancy_y=-55.0)
            self.particles.render_emission(self.emitter, SENTRY_PALETTE, brightness=0.95 * collapse, max_spark_streaks=60)

            eyes = self.eye_glow.update(face_landmarks, w, h, now=now)
            if eyes:
                self.eye_glow.apply_iris_tint(work, SENTRY_PALETTE, eyes)
                self.eye_glow.render_emission(self.emitter, SENTRY_PALETTE, eyes, lights)

            out = self.emitter.composite(work, palette=SENTRY_PALETTE, lights=lights, pulse=0.95 + 0.05 * math.sin(now * 9.0))
            if ign_flash > 0.02:
                out = cv2.addWeighted(out, 1.0, np.full_like(out, 255), ign_flash, 0)
            return out

        # ---- VOID ----
        # Slightly dim & desaturate the room so the black figure reads clearly
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        desat = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        room = cv2.addWeighted(frame, 0.45, desat, 0.55, 0)
        room = (room.astype(np.float32) * 0.72).astype(np.uint8)

        # Whole figure black with dilated edge + subtle internal drifting smoke
        if sil is not None:
            m_q = sil.mask_q
            m_dil = cv2.dilate((m_q > 0.25).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
            m_soft = cv2.GaussianBlur(m_dil, (7, 7), 0)
            m_full = cv2.resize(m_soft, (w, h), interpolation=cv2.INTER_LINEAR)[:, :, None]
            # Subtle internal smoke movement (depth, not flat cutout)
            n_shift = np.roll(self._fbm, int(self._t * 14.0), axis=0)
            n_q = cv2.resize(n_shift, (w, h), interpolation=cv2.INTER_LINEAR)
            internal = np.clip((n_q - 0.35) * 26.0, 4.0, 26.0).astype(np.float32)
            void_col = np.stack([internal * 1.15, internal * 0.90, internal * 1.10], axis=2)
            room = np.clip(room.astype(np.float32) * (1.0 - m_full) + void_col * m_full, 0, 255).astype(np.uint8)

        # Optional Void eyes (default OFF)
        if self.void_eyes:
            eyes = self.eye_glow.update(face_landmarks, w, h, now=now)
            if eyes:
                for ex, ey, ew, op in eyes:
                    if op > 0.2:
                        cv2.circle(room, (int(ex), int(ey)), max(3, int(ew * 0.14)), (210, 175, 225), -1, lineType=cv2.LINE_AA)

        # Void palm power (only active in VOID)
        active_ids: set[int] = set()
        for hd in hands:
            hid = hd.id or hd.hand_index
            active_ids.add(hid)
            px = float(np.clip(hd.palm_center[0], 0.0, 1.0) * w)
            py = float(np.clip(hd.palm_center[1], 0.0, 1.0) * h)
            openness = 1.0 - float(np.mean(hd.curl))
            st = self.void_fsm.update_hand(hid, openness, (hd.palm_center[0], hd.palm_center[1]), now=now)
            if st.phase == PowerPhase.GATHER:
                room = self._apply_void_lensing(room, px, py, max(0.25, st.charge))
            elif st.just_released:
                self._blackout_t = 0.0
        self.void_fsm.prune_missing(active_ids, now=now)

        # Fast screen blackout wipe on Void palm release (~150ms in, ~200ms black, ~250ms back)
        if self._blackout_t >= 0.0:
            self._blackout_t += dt
            bt = self._blackout_t
            if bt < 0.15:
                alpha = bt / 0.15
            elif bt < 0.35:
                alpha = 1.0
            elif bt < 0.60:
                alpha = max(0.0, 1.0 - (bt - 0.35) / 0.25)
            else:
                alpha = 0.0
                self._blackout_t = -1.0
            if alpha > 0.01:
                room = (room.astype(np.float32) * (1.0 - alpha * 0.98)).astype(np.uint8)

        return room
