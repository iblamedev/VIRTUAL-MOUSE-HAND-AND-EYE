"""ZeroTouch v2 Phase 3 VFX: Portal, Stable Fluids, 20k+ Particles, Kaleidoscope, Materials & Album Covers."""

import colorsys
import math
import os
import time
import cv2
import numpy as np

from .filters import PointFilter2D
from .fxcore import HERO_PALETTES, EmissionBuffer, EyeGlow
from .fx_aether import AetherHero
from .fx_aether_baseline import AetherBaselineHero
from .fx_aura import AuraLayer
from .fx_doom import DoomHero
from .fx_particles import ParticlePool, SmokeLayer
from .fx_sigil import SigilRenderer
from .power_state import PowerPhase, PowerStateMachine
from .gestures import HandState, TwoHandState


class ParticleField:
    """20,000+ particle vectorized neon-yellow-green face/curl-noise cloud (zero Python loops)."""

    def __init__(self, width: int = 1280, height: int = 720, count: int = 20000):
        self.width = width
        self.height = height
        self.count = count
        self.pos = np.column_stack([
            np.random.uniform(0, width, count),
            np.random.uniform(0, height, count),
        ]).astype(np.float32)
        self.vel = np.random.uniform(-1.0, 1.0, (count, 2)).astype(np.float32)
        self.home = self.pos.copy()
        self.depth = np.random.uniform(0.3, 1.0, count).astype(np.float32)

    def resize(self, width: int, height: int) -> None:
        if width != self.width or height != self.height:
            self.width = width
            self.height = height
            self.pos[:, 0] = np.clip(self.pos[:, 0], 0, width - 1)
            self.pos[:, 1] = np.clip(self.pos[:, 1], 0, height - 1)

    def step_and_render(self, canvas: np.ndarray, hands: list[HandState], face_landmarks=None) -> np.ndarray:
        h, w = canvas.shape[:2]
        self.resize(w, h)

        # Update target home positions from 478 face landmarks if available
        if face_landmarks:
            pts = np.array([[lm.x * w, lm.y * h, lm.z] for lm in face_landmarks], dtype=np.float32)
            idx = np.arange(self.count) % len(pts)
            jitter = np.random.normal(0, 4.5, (self.count, 2)).astype(np.float32)
            self.home = pts[idx, :2] + jitter
            self.depth = np.clip(0.65 - pts[idx, 2] * 3.0, 0.25, 1.0)

        t = time.perf_counter() * 1.4
        curl_x = np.sin(self.pos[:, 1] * 0.014 + t) * 1.15
        curl_y = np.cos(self.pos[:, 0] * 0.014 - t) * 1.15

        pull_home = any(hd.is_pinching or hd.is_fist for hd in hands)
        if pull_home or not hands:
            self.vel += (self.home - self.pos) * 0.055
        else:
            self.vel[:, 0] += curl_x * 0.55
            self.vel[:, 1] += curl_y * 0.55
            for hand in hands:
                hx = np.clip(hand.index_tip[0], 0.0, 1.0) * w
                hy = np.clip(hand.index_tip[1], 0.0, 1.0) * h
                dx = self.pos[:, 0] - hx
                dy = self.pos[:, 1] - hy
                d2 = dx * dx + dy * dy + 250.0
                mask = d2 < 240.0 ** 2
                if np.any(mask):
                    push = 2800.0 / d2[mask]
                    self.vel[mask, 0] += dx[mask] * push * 0.06
                    self.vel[mask, 1] += dy[mask] * push * 0.06

        self.vel *= 0.88
        self.pos += self.vel
        self.pos[:, 0] = np.mod(self.pos[:, 0], w)
        self.pos[:, 1] = np.mod(self.pos[:, 1], h)

        # Vectorized splat into float buffer (zero Python per-particle loops)
        buf = np.zeros((h, w), dtype=np.float32)
        ix = np.clip(self.pos[:, 0].astype(np.int32), 0, w - 1)
        iy = np.clip(self.pos[:, 1].astype(np.int32), 0, h - 1)
        np.add.at(buf, (iy, ix), self.depth * 0.7)

        glow = np.clip(buf * 255.0, 0, 255).astype(np.uint8)
        bloom = cv2.GaussianBlur(glow, (7, 7), 0)
        energy = np.maximum(glow, bloom)

        out = canvas.copy()
        out[:, :, 0] = np.clip(out[:, :, 0].astype(np.int16) + (energy * 0.15).astype(np.int16), 0, 255).astype(np.uint8)
        out[:, :, 1] = np.clip(out[:, :, 1].astype(np.int16) + energy.astype(np.int16), 0, 255).astype(np.uint8)
        out[:, :, 2] = np.clip(out[:, :, 2].astype(np.int16) + (energy * 0.85).astype(np.int16), 0, 255).astype(np.uint8)
        return out


class AirDrawCanvas:
    """Continuous air-drawing with 5-frame pinch grace buffer and neon bloom."""

    def __init__(self, width: int = 1280, height: int = 720):
        self.width = width
        self.height = height
        self.layer = np.zeros((height, width, 3), dtype=np.uint8)
        self._prev_pts: dict[int, tuple[int, int]] = {}
        self._drop_frames: dict[int, int] = {}
        self._hue = 0.0

    def clear(self) -> None:
        self.layer.fill(0)
        self._prev_pts.clear()
        self._drop_frames.clear()

    def resize(self, width: int, height: int) -> None:
        if width != self.width or height != self.height:
            self.width = width
            self.height = height
            self.layer = np.zeros((height, width, 3), dtype=np.uint8)

    def step_and_render(self, canvas: np.ndarray, hands: list[HandState]) -> np.ndarray:
        h, w = canvas.shape[:2]
        self.resize(w, h)
        self._hue = (self._hue + 0.004) % 1.0

        active_ids = set()
        for hand in hands:
            hid = hand.id or hand.hand_index
            active_ids.add(hid)
            ix = int(np.clip(hand.index_tip[0], 0.0, 1.0) * w)
            iy = int(np.clip(hand.index_tip[1], 0.0, 1.0) * h)

            if hand.is_pinching:
                self._drop_frames[hid] = 0
                prev = self._prev_pts.get(hid)
                if prev is not None:
                    r, g, b = colorsys.hsv_to_rgb(self._hue, 0.9, 1.0)
                    color = (int(b * 255), int(g * 255), int(r * 255))
                    thickness = max(2, min(14, int(3 + hand.speed * 4)))
                    cv2.line(self.layer, prev, (ix, iy), color, thickness, lineType=cv2.LINE_AA)
                self._prev_pts[hid] = (ix, iy)
            else:
                drops = self._drop_frames.get(hid, 0) + 1
                self._drop_frames[hid] = drops
                if drops > 5:
                    self._prev_pts.pop(hid, None)
                cv2.circle(canvas, (ix, iy), 8, (255, 255, 255), 1, lineType=cv2.LINE_AA)

        for hid in list(self._prev_pts.keys()):
            if hid not in active_ids:
                drops = self._drop_frames.get(hid, 0) + 1
                self._drop_frames[hid] = drops
                if drops > 5:
                    self._prev_pts.pop(hid, None)

        return cv2.add(canvas, self.layer)


class HoloOrbField:
    """3D face-landmark holographic particle cloud (pinch = crisp face, release = disperse)."""

    def __init__(self, width: int = 1280, height: int = 720, count: int = 1600):
        self.width = width
        self.height = height
        self.count = count
        indices = np.arange(0, count, dtype=np.float32) + 0.5
        phi = np.arccos(1 - 2 * indices / count)
        theta = math.pi * (1 + 5 ** 0.5) * indices
        r = 155.0 + np.sin(phi * 4.0) * 18.0 + np.cos(theta * 3.0) * 12.0
        self.base_3d = np.column_stack([
            r * np.sin(phi) * np.cos(theta),
            r * np.cos(phi),
            r * np.sin(phi) * np.sin(theta),
        ]).astype(np.float32)
        self.offset = np.zeros_like(self.base_3d)
        self.vel = np.zeros_like(self.base_3d)
        self.angle = 0.0

    def step_and_render(self, frame: np.ndarray, hands: list[HandState], face_landmarks=None) -> np.ndarray:
        h, w = frame.shape[:2]
        out = (frame * 0.55).astype(np.uint8)
        self.angle += 0.015

        if face_landmarks:
            pts = np.array([[lm.x, lm.y, lm.z] for lm in face_landmarks], dtype=np.float32)
            pts -= pts.mean(axis=0, keepdims=True)
            pts *= 1150.0
            cloud = np.vstack([
                pts,
                pts + np.random.normal(0, 3.0, pts.shape).astype(np.float32),
                pts + np.random.normal(0, 5.5, pts.shape).astype(np.float32),
            ])
            if len(cloud) != self.count:
                self.count = len(cloud)
                self.offset = np.zeros_like(cloud)
                self.vel = np.zeros_like(cloud)
            rot_x, rot_y, rot_z = cloud[:, 0], cloud[:, 1], cloud[:, 2]
        else:
            ca, sa = math.cos(self.angle), math.sin(self.angle)
            rot_x = self.base_3d[:, 0] * ca - self.base_3d[:, 2] * sa
            rot_z = self.base_3d[:, 0] * sa + self.base_3d[:, 2] * ca
            rot_y = self.base_3d[:, 1]
            if len(rot_x) != len(self.offset):
                self.count = len(rot_x)
                self.offset = np.zeros((self.count, 3), dtype=np.float32)
                self.vel = np.zeros((self.count, 3), dtype=np.float32)

        pinching = any(hd.is_pinching for hd in hands)
        energy = 0.0 if pinching else 1.0
        if energy > 0.25:
            self.vel += np.random.normal(0, 4.5 * energy, self.vel.shape).astype(np.float32)
        self.vel += -self.offset * 0.08
        self.vel *= 0.86
        self.offset += self.vel

        px = rot_x + self.offset[:, 0]
        py = rot_y + self.offset[:, 1]
        pz = rot_z + self.offset[:, 2]
        cx, cy = int(w * 0.28), int(h * 0.48)
        scale = 420.0 / np.maximum(120.0, 420.0 + pz)
        sx = (cx + px * scale).astype(np.int32)
        sy = (cy + py * scale).astype(np.int32)

        valid = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
        sx, sy = sx[valid], sy[valid]

        glow = np.zeros_like(out)
        glow[sy, sx] = (40, 255, 220) if energy < 0.3 else (60, 255, 255)
        glow = cv2.dilate(glow, np.ones((2, 2), np.uint8), iterations=1)
        if energy >= 0.3:
            glow = cv2.GaussianBlur(glow, (7, 7), 0)
            out = cv2.addWeighted(out, 1.0, glow, 1.4, 0)
        else:
            mask = glow.any(axis=2)
            out[mask] = glow[mask]
        return out


class AsciiFigureEffect:
    """Polyhop-style luminance-sorted ASCII silhouette over pure black background."""

    def __init__(self, cell_w: int = 10, cell_h: int = 14):
        self.cell_w = cell_w
        self.cell_h = cell_h
        chars = [chr(c) for c in range(32, 127)]
        sprites, lums = [], []
        for ch in chars:
            tile = np.zeros((cell_h, cell_w), dtype=np.uint8)
            cv2.putText(tile, ch, (1, cell_h - 3), cv2.FONT_HERSHEY_PLAIN, 0.85, 255, 1, cv2.LINE_8)
            sprites.append(tile)
            lums.append(float(tile.mean()))
        order = np.argsort(lums)
        self.glyphs = np.stack([sprites[i] for i in order], axis=0)
        self.n_glyphs = len(self.glyphs)

    def step_and_render(self, frame: np.ndarray, hands: list[HandState]) -> np.ndarray:
        h, w = frame.shape[:2]
        cols, rows = max(1, w // self.cell_w), max(1, h // self.cell_h)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (cols, rows), interpolation=cv2.INTER_AREA)
        norm = np.clip((small.astype(np.float32) - 28.0) / 200.0, 0.0, 1.0)
        idx = (norm * (self.n_glyphs - 1)).astype(np.int32)
        idx[small < 32] = 0
        grid = self.glyphs[idx].transpose(0, 2, 1, 3).reshape(rows * self.cell_h, cols * self.cell_w)
        out = np.zeros((h, w, 3), dtype=np.uint8)
        if any(hd.is_pinching for hd in hands):
            out[: rows * self.cell_h, : cols * self.cell_w, 0] = grid
            out[: rows * self.cell_h, : cols * self.cell_w, 1] = (grid * 0.92).astype(np.uint8)
            out[: rows * self.cell_h, : cols * self.cell_w, 2] = (grid * 0.15).astype(np.uint8)
        else:
            out[: rows * self.cell_h, : cols * self.cell_w] = grid[:, :, None]
        return out


class PortalFrameEffect:
    """[0] Rebuilt Portal Frame: true perspective quad, feathered mask, 250ms ease-out, & 5 FX."""

    FX_MODES = ("PIXELATE", "BLUR", "THERMAL", "RGB_SPLIT", "EDGE")

    def __init__(self):
        self.fx_idx = 0
        self.was_double_pinch = False
        self.last_switch_t = 0.0
        self.corner_filters = [PointFilter2D(min_cutoff=1.8, beta=0.08) for _ in range(4)]
        self.last_quad: np.ndarray | None = None
        self.last_seen_t: float = 0.0

    def step_and_render(
        self,
        frame: np.ndarray,
        hands: list[HandState],
        two: TwoHandState | None = None,
    ) -> np.ndarray:
        h, w = frame.shape[:2]
        now = time.perf_counter()
        out = frame.copy()

        # Debounced two-hand double pinch cycles portal FX
        double_pinch = len(hands) >= 2 and hands[0].is_pinching and hands[1].is_pinching
        if double_pinch and not self.was_double_pinch and (now - self.last_switch_t) > 0.6:
            self.fx_idx = (self.fx_idx + 1) % len(self.FX_MODES)
            self.last_switch_t = now
        self.was_double_pinch = double_pinch

        quad = None
        alpha_fade = 1.0
        if two is not None and two.both_present:
            raw_q = two.portal_corners
            filt_q = np.empty((4, 2), dtype=np.float32)
            for i in range(4):
                fx, fy = self.corner_filters[i](float(raw_q[i, 0]), float(raw_q[i, 1]), now)
                filt_q[i, 0] = np.clip(fx, 0, w - 1)
                filt_q[i, 1] = np.clip(fy, 0, h - 1)
            area = cv2.contourArea(filt_q)
            if area > 1200.0:
                quad = filt_q.astype(np.int32)
                self.last_quad = quad.copy()
                self.last_seen_t = now
        elif len(hands) == 1:
            hd = hands[0]
            cx, cy = int(hd.pinch_pos[0] * w), int(hd.pinch_pos[1] * h)
            rad = int(np.clip(45 + hd.pinch_distance * 140, 40, 200))
            quad = np.array([
                [max(0, cx - rad), max(0, cy - rad)],
                [min(w - 1, cx + rad), max(0, cy - rad)],
                [min(w - 1, cx + rad), min(h - 1, cy + rad)],
                [max(0, cx - rad), min(h - 1, cy + rad)],
            ], dtype=np.int32)
            self.last_quad = quad.copy()
            self.last_seen_t = now

        if quad is None and self.last_quad is not None:
            elapsed = now - self.last_seen_t
            if elapsed < 0.25:
                quad = self.last_quad
                alpha_fade = max(0.0, 1.0 - elapsed / 0.25)
            else:
                self.last_quad = None

        if quad is not None:
            mask = np.zeros((h, w), dtype=np.float32)
            cv2.fillPoly(mask, [quad], 1.0)
            mask = cv2.GaussianBlur(mask, (15, 15), 0) * alpha_fade

            # Continuous intensity from average aperture / pinch_distance
            aperture = float(np.mean([hd.pinch_distance for hd in hands])) if hands else 0.5
            fx_name = self.FX_MODES[self.fx_idx]
            if fx_name == "PIXELATE":
                blk = int(np.clip(10 + aperture * 30, 8, 42))
                small = cv2.resize(frame, (max(1, w // blk), max(1, h // blk)), interpolation=cv2.INTER_LINEAR)
                fx = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
            elif fx_name == "BLUR":
                k = int(np.clip(9 + aperture * 32, 9, 45)) | 1
                fx = cv2.GaussianBlur(frame, (k, k), 0)
            elif fx_name == "THERMAL":
                fx = cv2.applyColorMap(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLORMAP_INFERNO)
            elif fx_name == "RGB_SPLIT":
                sh = int(np.clip(4 + aperture * 18, 4, 24))
                b, g, r = cv2.split(frame)
                fx = cv2.merge([np.roll(b, -sh, axis=1), g, np.roll(r, sh, axis=1)])
            else:
                ed = cv2.Canny(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 60, 150)
                fx = cv2.cvtColor(ed, cv2.COLOR_GRAY2BGR)

            m3 = mask[:, :, None]
            out = (out.astype(np.float32) * (1.0 - m3) + fx.astype(np.float32) * m3).astype(np.uint8)
            cv2.polylines(out, [quad], True, (255, 255, 255), 2, lineType=cv2.LINE_AA)

        cv2.putText(
            out,
            f"PORTAL FX: {self.FX_MODES[self.fx_idx]} (2-Hand Pinch to Cycle)",
            (24, h - 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return out


class LiquidWarpEffect:
    """[-] Hand-driven 160x90 Stable-Fluids-style velocity/height solver with mercury refraction."""

    def __init__(self, gw: int = 160, gh: int = 90):
        self.gw = gw
        self.gh = gh
        self.vx = np.zeros((gh, gw), dtype=np.float32)
        self.vy = np.zeros((gh, gw), dtype=np.float32)
        self.height = np.zeros((gh, gw), dtype=np.float32)

    def step_and_render(self, frame: np.ndarray, hands: list[HandState]) -> np.ndarray:
        h, w = frame.shape[:2]
        gy, gx = np.mgrid[0:self.gh, 0:self.gw].astype(np.float32)

        for hand in hands:
            if hand.is_fist:
                self.vx *= 0.5
                self.vy *= 0.5
                self.height *= 0.5
                continue
            hx = np.clip(hand.index_tip[0], 0.0, 1.0) * self.gw
            hy = np.clip(hand.index_tip[1], 0.0, 1.0) * self.gh
            dx = gx - hx
            dy = gy - hy
            d2 = dx * dx + dy * dy + 1.0
            splat = np.exp(-d2 / 55.0)
            if hand.is_pinching:
                # Drop a vortex swirl
                self.vx += -dy * splat * 0.45
                self.vy += dx * splat * 0.45
                self.height += splat * 3.5
            else:
                self.vx += hand.velocity[0] * splat * 18.0
                self.vy += hand.velocity[1] * splat * 18.0
                self.height += splat * (1.2 + hand.speed * 1.5)

        # Semi-Lagrangian advection + diffusion/decay
        src_x = np.clip(gx - self.vx * 0.6, 0, self.gw - 1)
        src_y = np.clip(gy - self.vy * 0.6, 0, self.gh - 1)
        self.vx = cv2.remap(self.vx, src_x, src_y, cv2.INTER_LINEAR) * 0.90
        self.vy = cv2.remap(self.vy, src_x, src_y, cv2.INTER_LINEAR) * 0.90
        self.height = cv2.GaussianBlur(cv2.remap(self.height, src_x, src_y, cv2.INTER_LINEAR), (5, 5), 0) * 0.92

        # Upsample height -> Sobel normal map -> refract camera feed
        h_full = cv2.resize(self.height, (w, h), interpolation=cv2.INTER_LINEAR)
        nx = cv2.Sobel(h_full, cv2.CV_32F, 1, 0, ksize=3) * 18.0
        ny = cv2.Sobel(h_full, cv2.CV_32F, 0, 1, ksize=3) * 18.0

        fy, fx = np.mgrid[0:h, 0:w].astype(np.float32)
        out = cv2.remap(frame, np.clip(fx + nx, 0, w - 1), np.clip(fy + ny, 0, h - 1), cv2.INTER_LINEAR)

        # Subtle mercury specular sheen + fingertip ripple rings
        spec = np.clip((np.abs(nx) + np.abs(ny)) * 1.8, 0, 90).astype(np.uint8)
        out = cv2.add(out, cv2.merge([spec, spec, spec]))
        for hand in hands:
            cx, cy = int(hand.index_tip[0] * w), int(hand.index_tip[1] * h)
            cv2.circle(out, (cx, cy), 18, (255, 255, 255), 1, lineType=cv2.LINE_AA)
        return out


class AlbumCoverEffect:
    """[=] Hand-tracked perspective album covers (MBDTF / SOUR / BLOND / MONO_PA)."""

    COVERS = ("MBDTF", "SOUR", "BLOND", "MONO_PA")

    def __init__(self):
        self.cover_idx = 0
        self.was_pinching = False
        pa_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "parental_advisory.png")
        pa = cv2.imread(pa_path) if os.path.exists(pa_path) else None
        self.pa_badge = cv2.resize(pa, (170, 104), interpolation=cv2.INTER_AREA) if pa is not None else None

    def step_and_render(
        self,
        frame: np.ndarray,
        hands: list[HandState],
        two: TwoHandState | None = None,
        face_landmarks=None,
    ) -> np.ndarray:
        h, w = frame.shape[:2]
        pinching = any(hd.is_pinching for hd in hands)
        if pinching and not self.was_pinching:
            self.cover_idx = (self.cover_idx + 1) % len(self.COVERS)
        self.was_pinching = pinching

        cover = self.COVERS[self.cover_idx]
        out = frame.copy()

        # Build square cover template (520x520)
        sz = 520
        tpl = np.zeros((sz, sz, 3), dtype=np.uint8)
        pad_c = min(h, w) - 100
        cx0, cy0 = (w - pad_c) // 2, (h - pad_c) // 2
        crop = cv2.resize(frame[cy0 : cy0 + pad_c, cx0 : cx0 + pad_c], (sz, sz))

        if cover == "MBDTF":
            tpl[:] = (35, 25, 215)
            p = int(sz * 0.24)
            inner = crop[p : sz - p, p : sz - p]
            pix = cv2.resize(cv2.resize(inner, (16, 16)), (sz - 2 * p, sz - 2 * p), interpolation=cv2.INTER_NEAREST)
            tpl[p : sz - p, p : sz - p] = pix
            cv2.rectangle(tpl, (p, p), (sz - p, sz - p), (60, 185, 230), 4)
        elif cover == "SOUR":
            overlay = np.full_like(crop, (210, 120, 155))
            tpl = cv2.addWeighted(crop, 0.65, overlay, 0.35, 0)
            cv2.rectangle(tpl, (0, 0), (sz - 1, sz - 1), (225, 145, 175), 6)
            # Sticker accents anchored to face landmarks if available
            if face_landmarks:
                for lm_idx, col in ((10, (255, 210, 60)), (234, (60, 220, 255)), (454, (140, 255, 120))):
                    fx = int((face_landmarks[lm_idx].x * w - cx0) * sz / max(1, pad_c))
                    fy = int((face_landmarks[lm_idx].y * h - cy0) * sz / max(1, pad_c))
                    if 0 <= fx < sz and 0 <= fy < sz:
                        cv2.circle(tpl, (fx, fy), 10, col, -1, lineType=cv2.LINE_AA)
            cv2.putText(tpl, "SOUR", (sz // 2 - 42, sz - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        elif cover == "BLOND":
            tpl[:] = (242, 242, 240)
            tpl[75 : sz - 75, 55 : sz - 55] = crop[75 : sz - 75, 55 : sz - 55]
            cv2.putText(tpl, "blond", (sz // 2 - 58, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 3, cv2.LINE_AA)
        else:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
            grain = np.random.normal(0, 8, clahe.shape).astype(np.int16)
            bw = np.clip(clahe.astype(np.int16) + grain, 0, 255).astype(np.uint8)
            tpl = cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)
            if self.pa_badge is not None:
                bh, bw_b = self.pa_badge.shape[:2]
                tpl[sz - bh - 12 : sz - 12, sz - bw_b - 12 : sz - 12] = self.pa_badge

        # Composite onto two-hand quad with perspective transform if both hands present
        if two is not None and two.both_present and cv2.contourArea(two.portal_corners) > 4000:
            src_pts = np.array([[0, 0], [sz - 1, 0], [sz - 1, sz - 1], [0, sz - 1]], dtype=np.float32)
            dst_pts = two.portal_corners.astype(np.float32)
            M = cv2.getPerspectiveTransform(src_pts, dst_pts)
            warped = cv2.warpPerspective(tpl, M, (w, h))
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [dst_pts.astype(np.int32)], 255)
            out[mask > 0] = warped[mask > 0]
            cv2.polylines(out, [dst_pts.astype(np.int32)], True, (80, 255, 120), 2, lineType=cv2.LINE_AA)
        else:
            x0, y0 = (w - sz) // 2, (h - sz) // 2
            out[y0 : y0 + sz, x0 : x0 + sz] = tpl
            cv2.rectangle(out, (x0, y0), (x0 + sz, y0 + sz), (80, 255, 120), 2)

        return out


class MarvelPowerEffect:
    """Thin dispatcher over isolated per-hero VFX classes (AetherHero / DoomHero / Strange Sigil)."""

    QUALITY_PRESETS = {
        "HIGH":   {"particle_scale": 1.0,  "smoke": True,  "aura": True,  "bloom_levels": 5},
        "MEDIUM": {"particle_scale": 0.60, "smoke": True,  "aura": True,  "bloom_levels": 4},
        "LOW":    {"particle_scale": 0.30, "smoke": False, "aura": False, "bloom_levels": 3},
    }

    def __init__(self, hero: str = "SCARLET_WITCH"):
        self.hero = hero
        self.palette = HERO_PALETTES.get(hero, HERO_PALETTES["SCARLET_WITCH"])
        self.emitter = EmissionBuffer(1280, 720, scale=0.5)
        self.eye_glow = EyeGlow()
        self.fsm = PowerStateMachine()
        self.particles = ParticlePool(capacity=24000)
        self.smoke = SmokeLayer()
        self.aura = AuraLayer()
        self.sigil = SigilRenderer() if hero == "DOCTOR_STRANGE" else None
        self.use_v2_aether = False
        if hero == "SCARLET_WITCH":
            self._aether_baseline = AetherBaselineHero()
            self._aether_v2 = AetherHero()
            self.hero_impl = self._aether_baseline
        elif hero == "SCARLET_WITCH_V2":
            self.use_v2_aether = True
            self._aether_baseline = AetherBaselineHero()
            self._aether_v2 = AetherHero()
            self.hero_impl = self._aether_v2
        elif hero == "DOCTOR_DOOM":
            self.hero_impl = DoomHero()
        else:
            self.hero_impl = None
        self._angle = 0.0
        self._last_t: float | None = None

        # Controls & telemetry
        self.quality = "HIGH"
        self.enable_eyes = True
        self.enable_aura = True
        self.enable_palm = True
        self.last_timings_ms: dict[str, float] = {}

    def toggle_aether_version(self) -> str:
        """A/B toggle between restored Wanda baseline and V2 Aether."""
        if self.hero not in ("SCARLET_WITCH", "SCARLET_WITCH_V2"):
            return self.hero
        self.use_v2_aether = not self.use_v2_aether
        self.hero_impl = self._aether_v2 if self.use_v2_aether else self._aether_baseline
        return "V2_AETHER" if self.use_v2_aether else "BASELINE"

    def cycle_quality(self) -> str:
        order = ("HIGH", "MEDIUM", "LOW")
        self.quality = order[(order.index(self.quality) + 1) % len(order)]
        return self.quality

    def step_and_render(
        self,
        frame: np.ndarray,
        hands: list[HandState],
        face_landmarks=None,
        seg_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        t_start = time.perf_counter()
        now = time.monotonic()
        dt = (1.0 / 30.0) if self._last_t is None else max(0.004, min(0.08, now - self._last_t))
        self._last_t = now

        preset = self.QUALITY_PRESETS.get(self.quality, self.QUALITY_PRESETS["HIGH"])
        pscale = float(preset["particle_scale"])

        h, w = frame.shape[:2]
        self.emitter.resize(w, h)
        self.emitter.clear()
        self._angle += dt * 1.45
        p = self.palette
        lights: list[tuple[float, float, float, float]] = []
        pulse = 0.92 + 0.08 * math.sin(self._angle * 3.7)
        work_frame = frame.copy()

        impl = self.hero_impl
        if impl is not None:
            impl.begin_frame(dt)
            input_locked = impl.input_locked
            suppress_eyes = impl.suppress_eyes
        else:
            input_locked = False
            suppress_eyes = False

        # 1. Eyes (suppressed when hero locks eye input, e.g. Doom sequence)
        t0 = time.perf_counter()
        if self.enable_eyes and not suppress_eyes:
            eyes = self.eye_glow.update(face_landmarks, w, h, now=now)
            if eyes:
                self.eye_glow.apply_iris_tint(work_frame, p, eyes)
                self.eye_glow.render_emission(self.emitter, p, eyes, lights)
        self.last_timings_ms["eyes"] = (time.perf_counter() - t0) * 1000.0

        # 2. Silhouette aura (Scarlet & Doom only; Strange has has_aura=False)
        t0 = time.perf_counter()
        if self.enable_aura and preset["aura"] and p.has_aura:
            self.aura.render(
                self.emitter,
                p,
                face_landmarks,
                hands,
                seg_mask=seg_mask,
                lights=lights,
                now=now,
            )
        self.last_timings_ms["aura"] = (time.perf_counter() - t0) * 1000.0

        # 3. Per-hand dispatch into isolated hero hooks (zero shared release code)
        t0 = time.perf_counter()
        active_ids: set[int] = set()
        if self.enable_palm and not input_locked:
            for hd in hands:
                hid = hd.id or hd.hand_index
                active_ids.add(hid)
                px = float(np.clip(hd.palm_center[0], 0.0, 1.0) * w)
                py = float(np.clip(hd.palm_center[1], 0.0, 1.0) * h)
                openness = 1.0 - float(np.mean(hd.curl))
                st = self.fsm.update_hand(hid, openness, (hd.palm_center[0], hd.palm_center[1]), now=now)

                if impl is not None:
                    if st.just_released:
                        impl.release(self.emitter, p, self.particles, hd, st, px, py, lights, pscale)
                    if st.phase == PowerPhase.IDLE:
                        impl.idle(self.emitter, p, self.particles, hd, st, px, py, lights, pscale)
                    elif st.phase == PowerPhase.GATHER:
                        impl.gather(self.emitter, p, self.particles, hd, st, px, py, lights, pscale)
                    elif st.phase in (PowerPhase.RELEASE, PowerPhase.EMIT):
                        impl.emit(self.emitter, p, self.particles, hd, st, px, py, lights, pscale)
                    elif st.phase == PowerPhase.DECAY:
                        impl.decay(self.emitter, p, self.particles, hd, st, px, py, lights, pscale)
                else:
                    # Doctor Strange (keeps fx_sigil.py intact)
                    self._step_strange_hand(hd, st, hid, px, py, dt, lights, pscale)
            self.fsm.prune_missing(active_ids, now=now)
        self.last_timings_ms["palm"] = (time.perf_counter() - t0) * 1000.0

        # 4. Hero-owned smoke & particle update
        t0 = time.perf_counter()
        if impl is not None:
            impl.finish_frame(dt, work_frame, self.emitter, p, self.particles, self.smoke, bool(preset["smoke"]))
        else:
            self.particles.step(dt=dt, attractors=[], curl_strength=95.0, drag=0.95, buoyancy_y=12.0)
            self.particles.render_emission(self.emitter, p, brightness=1.10, max_spark_streaks=320)
        self.last_timings_ms["smoke"] = 0.0
        self.last_timings_ms["particles"] = (time.perf_counter() - t0) * 1000.0

        # 5. Shared HDR bloom & light spill composite
        t0 = time.perf_counter()
        out = self.emitter.composite(
            work_frame,
            palette=p,
            lights=lights,
            pulse=pulse,
            chroma_shift_px=0,
            grain_strength=0.016,
        )
        self.last_timings_ms["bloom"] = (time.perf_counter() - t0) * 1000.0

        # 6. Hero-owned post-composite pass (shakes, smother, blackout, mask reveal)
        if impl is not None:
            out = impl.post_composite(out, dt, face_landmarks, hands)

        self.last_timings_ms["total"] = (time.perf_counter() - t_start) * 1000.0
        return out

    def _step_strange_hand(
        self,
        hd: HandState,
        st,
        hid: int,
        px: float,
        py: float,
        dt: float,
        lights: list,
        pscale: float,
    ) -> None:
        p = self.palette
        if st.just_released:
            self.particles.spawn_burst(
                px, py,
                count=max(200, int((1600 + 2400 * st.release_strength) * pscale)),
                speed=220.0 + 220.0 * st.release_strength,
                life_range=(0.45, 1.35),
                spark_ratio=0.45,
                soot_ratio=0.0,
            )
        if st.phase == PowerPhase.IDLE:
            self.emitter.add_disc(px, py, 18.0, 0.45, p.primary)
            if self.sigil is not None:
                self.sigil.render_sigil(self.emitter, p, hid, px, py, radius_px=max(90.0, hd.hand_size * 1.9), target_open=0.0, dt=dt, world_pts=hd.world, energy=0.3)
            lights.append((px, py, 105.0, 0.20))
        elif st.phase == PowerPhase.GATHER:
            c = st.charge
            if self.sigil is not None:
                self.sigil.render_gather_spiral(self.emitter, p, px, py, c)
                self.sigil.render_sigil(self.emitter, p, hid, px, py, radius_px=max(90.0, hd.hand_size * 1.9), target_open=0.0, dt=dt, world_pts=hd.world, energy=0.4)
            self.particles.spawn_gather(px, py, count=max(30, int((80 + 140 * c) * pscale)), radius=80.0 + 30.0 * c, swirl_speed=150.0 + 120.0 * c)
            lights.append((px, py, 140.0 + 100.0 * c, 0.35 + 0.55 * c))
        else:
            e = max(0.0, st.energy)
            sigil_r = max(110.0, hd.hand_size * 2.0)
            if self.sigil is not None:
                self.sigil.render_sigil(
                    self.emitter, p, hid, px, py,
                    radius_px=sigil_r,
                    target_open=1.0 if st.phase != PowerPhase.DECAY else e,
                    dt=dt, world_pts=hd.world, energy=0.65 + 0.65 * e,
                )
            self.emitter.add_disc(px, py, 22.0, 1.8 * e, p.core)
            if e > 0.25:
                ang_s = self._angle * 3.1 + np.random.uniform(0.0, 2.0 * math.pi)
                sx = px + math.cos(ang_s) * sigil_r * 0.85
                sy = py + math.sin(ang_s) * sigil_r * 0.85
                self.particles.spawn_plume(sx, sy, count=max(20, int(110 * e * pscale)), spread_px=26.0, rise_speed=135.0, spark_ratio=0.65)
            lights.append((px, py, 185.0 + 120.0 * e, 1.0 * e))
