"""Doctor Strange 6-layer procedural Eldritch sigil renderer with palm-normal tilt & unfold (S9)."""

import math
import cv2
import numpy as np

from .fxcore import EmissionBuffer, HeroPalette


def _draw_rune(canvas: np.ndarray, cx: float, cy: float, angle: float, h: float, w: float, seed: int) -> None:
    """Draw a crisp procedural Eldritch glyph stroke oriented radially on the ring."""
    rng = np.random.default_rng(seed)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    tx, ty = -sin_a, cos_a

    def pt(u: float, v: float) -> tuple[int, int]:
        return (int(round(cx + tx * u * w + cos_a * v * h)), int(round(cy + ty * u * w + sin_a * v * h)))

    # Main stem + 2-3 angular crossbars/hooks
    cv2.line(canvas, pt(0.0, -0.5), pt(0.0, 0.5), 1.0, 3, lineType=cv2.LINE_AA)
    n_strokes = int(rng.integers(2, 4))
    for _ in range(n_strokes):
        u0 = float(rng.choice([-0.45, 0.0, 0.45]))
        u1 = float(rng.choice([-0.48, 0.48]))
        v0 = float(rng.uniform(-0.48, 0.48))
        v1 = float(rng.uniform(-0.48, 0.48))
        cv2.line(canvas, pt(u0, v0), pt(u1, v1), 0.92, 2, lineType=cv2.LINE_AA)


def _draw_star_polygon(canvas: np.ndarray, cx: int, cy: int, radius: float, n: int, step: int, thickness: int, val: float) -> None:
    pts = [
        (int(round(cx + math.cos(2.0 * math.pi * k / n) * radius)),
         int(round(cy + math.sin(2.0 * math.pi * k / n) * radius)))
        for k in range(n)
    ]
    for k in range(n):
        cv2.line(canvas, pts[k], pts[(k + step) % n], val, thickness, lineType=cv2.LINE_AA)


class SigilRenderer:
    """Pre-baked 1024x1024 6-layer Doctor Strange mandala with 3D palm tilt & unfold."""

    def __init__(self, bake_size: int = 1024, work_size: int = 320):
        self.bake_size = bake_size
        self.work_size = work_size
        self._layers_work = self._bake_layers(bake_size, work_size)
        # Rotation speeds (rad/s) for each of the 6 layers
        self._speeds = (0.38, -0.52, 0.65, -0.78, 1.05, -1.65)
        self._unfold: dict[int, float] = {}
        self._pos_lag: dict[int, tuple[float, float]] = {}
        self._angle_t = 0.0

    def _bake_layers(self, sz: int, out_sz: int) -> list[np.ndarray]:
        c = sz // 2
        r = sz * 0.46

        def new_l() -> np.ndarray:
            return np.zeros((sz, sz), dtype=np.float32)

        # Layer 1: Outer ring with 42 procedural rune strokes
        l1 = new_l()
        cv2.circle(l1, (c, c), int(r), 1.0, 5, lineType=cv2.LINE_AA)
        cv2.circle(l1, (c, c), int(r * 0.90), 0.85, 3, lineType=cv2.LINE_AA)
        cv2.circle(l1, (c, c), int(r * 0.86), 0.55, 2, lineType=cv2.LINE_AA)
        n_runes = 42
        for k in range(n_runes):
            a = k * (2.0 * math.pi / n_runes)
            rc = r * 0.95
            _draw_rune(l1, c + math.cos(a) * rc, c + math.sin(a) * rc, a, h=r * 0.068, w=r * 0.048, seed=100 + k)

        # Layer 2: Ring of dashes and dots
        l2 = new_l()
        cv2.circle(l2, (c, c), int(r * 0.81), 0.72, 2, lineType=cv2.LINE_AA)
        for k in range(48):
            a = k * (2.0 * math.pi / 48.0)
            if k % 2 == 0:
                deg = math.degrees(a)
                cv2.ellipse(l2, (c, c), (int(r * 0.77), int(r * 0.77)), 0, deg, deg + 4.5, 0.95, 4, lineType=cv2.LINE_AA)
            else:
                dx = int(round(c + math.cos(a) * r * 0.77))
                dy = int(round(c + math.sin(a) * r * 0.77))
                cv2.circle(l2, (dx, dy), 4, 1.0, -1, lineType=cv2.LINE_AA)

        # Layer 3: Star polygons {8/3} and {12/5}
        l3 = new_l()
        _draw_star_polygon(l3, c, c, r * 0.72, 8, 3, 4, 0.95)
        _draw_star_polygon(l3, c, c, r * 0.64, 12, 5, 2, 0.78)
        cv2.circle(l3, (c, c), int(r * 0.72), 0.65, 2, lineType=cv2.LINE_AA)

        # Layer 4: Two counter-rotating squares & hexagram
        l4 = new_l()
        for off in (0.0, math.pi * 0.25):
            pts = np.array([
                [c + math.cos(off + k * math.pi * 0.5) * r * 0.59,
                 c + math.sin(off + k * math.pi * 0.5) * r * 0.59]
                for k in range(4)
            ], dtype=np.int32)
            cv2.polylines(l4, [pts], True, 0.95, 4, lineType=cv2.LINE_AA)
        for off in (0.0, math.pi / 3.0):
            pts = np.array([
                [c + math.cos(off + k * 2.0 * math.pi / 3.0) * r * 0.48,
                 c + math.sin(off + k * 2.0 * math.pi / 3.0) * r * 0.48]
                for k in range(3)
            ], dtype=np.int32)
            cv2.polylines(l4, [pts], True, 0.85, 3, lineType=cv2.LINE_AA)

        # Layer 5: Inner concentric thin rings with radial lines
        l5 = new_l()
        for mult in (0.42, 0.36, 0.29, 0.23):
            cv2.circle(l5, (c, c), int(r * mult), 0.80, 2, lineType=cv2.LINE_AA)
        for k in range(24):
            a = k * (2.0 * math.pi / 24.0)
            p1 = (int(round(c + math.cos(a) * r * 0.23)), int(round(c + math.sin(a) * r * 0.23)))
            p2 = (int(round(c + math.cos(a) * r * 0.42)), int(round(c + math.sin(a) * r * 0.42)))
            cv2.line(l5, p1, p2, 0.72, 2, lineType=cv2.LINE_AA)

        # Layer 6: Hot core glyph
        l6 = new_l()
        cv2.circle(l6, (c, c), int(r * 0.16), 1.0, 4, lineType=cv2.LINE_AA)
        _draw_star_polygon(l6, c, c, r * 0.14, 6, 2, 3, 0.95)
        cv2.circle(l6, (c, c), int(r * 0.06), 1.0, -1, lineType=cv2.LINE_AA)

        # Downsample cleanly with INTER_AREA (2x+ supersampling anti-aliasing)
        return [cv2.resize(layer, (out_sz, out_sz), interpolation=cv2.INTER_AREA) for layer in (l1, l2, l3, l4, l5, l6)]

    def _palm_tilt_matrix(self, world_pts: np.ndarray | None, size: float) -> np.ndarray | None:
        """Compute a 3x3 foreshortening homography from world landmarks (wrist=0, index_mcp=5, pinky_mcp=17)."""
        if world_pts is None or world_pts.shape != (21, 3):
            return None
        w0 = world_pts[0]
        v1 = world_pts[5] - w0
        v2 = world_pts[17] - w0
        if float(np.linalg.norm(v1)) < 1e-5 or float(np.linalg.norm(v2)) < 1e-5:
            return None
        normal = np.cross(v1, v2)
        n_len = float(np.linalg.norm(normal))
        if n_len < 1e-6:
            return None
        normal = normal / n_len
        # Build clamped yaw/pitch tilt so disc foreshortens realistically without collapsing to 0 width
        tilt_x = float(np.clip(normal[0], -0.78, 0.78))
        tilt_y = float(np.clip(normal[1], -0.78, 0.78))
        src = np.float32([[0, 0], [size, 0], [size, size], [0, size]])
        dx = abs(tilt_x) * size * 0.24
        dy = abs(tilt_y) * size * 0.24
        persp_x = tilt_x * size * 0.14
        persp_y = tilt_y * size * 0.14
        dst = np.float32([
            [dx - persp_x, dy - persp_y],
            [size - dx - persp_x, dy + persp_y],
            [size - dx + persp_x, size - dy + persp_y],
            [dx + persp_x, size - dy - persp_y],
        ])
        return cv2.getPerspectiveTransform(src, dst)

    def render_gather_spiral(
        self,
        emitter: EmissionBuffer,
        palette: HeroPalette,
        cx: float,
        cy: float,
        charge: float,
    ) -> None:
        """Tight golden spiral of small runes spinning inside the fist during GATHER."""
        t = self._angle_t
        arms = 3
        max_r = 18.0 + 38.0 * charge
        for a in range(arms):
            base = t * 4.5 + a * (2.0 * math.pi / arms)
            prev = None
            for k in range(14):
                u = k / 13.0
                ang = base + u * 3.8
                rad = 4.0 + u * max_r
                pt = (cx + math.cos(ang) * rad, cy + math.sin(ang) * rad)
                if prev is not None:
                    emitter.add_line(prev, pt, 2.2, (0.9 + 1.4 * charge) * (1.0 - 0.35 * u), palette.core if u < 0.5 else palette.primary)
                prev = pt
        emitter.add_disc(cx, cy, 12.0 + 14.0 * charge, 1.5 + 1.6 * charge, palette.core)

    def render_sigil(
        self,
        emitter: EmissionBuffer,
        palette: HeroPalette,
        hand_id: int,
        cx: float,
        cy: float,
        radius_px: float,
        target_open: float,
        dt: float,
        world_pts: np.ndarray | None = None,
        energy: float = 1.0,
    ) -> None:
        self._angle_t += dt * 0.55

        # Spring lag so sigil trails palm gently
        lx, ly = self._pos_lag.get(hand_id, (cx, cy))
        lx += (cx - lx) * min(1.0, dt * 16.0)
        ly += (cy - ly) * min(1.0, dt * 16.0)
        self._pos_lag[hand_id] = (lx, ly)

        # ~0.35s unfold / collapse animation
        u = self._unfold.get(hand_id, 0.0)
        speed = 1.0 / 0.35
        if target_open > u:
            u = min(target_open, u + dt * speed)
        else:
            u = max(target_open, u - dt * speed * 1.35)
        self._unfold[hand_id] = u
        if u <= 0.02:
            return

        # Slight overshoot curve on unfold
        s = 1.45
        t1 = u - 1.0
        unfold_scale = max(0.05, 1.0 + (s + 1.0) * (t1 ** 3) + s * (t1 ** 2))

        ws = self.work_size
        wc = ws * 0.5
        acc = np.zeros((ws, ws), dtype=np.float32)

        for idx, (layer, spd) in enumerate(zip(self._layers_work, self._speeds)):
            # Staggered inner->outer unfold
            l_u = np.clip((u - (5 - idx) * 0.06) / 0.70, 0.0, 1.0)
            if l_u <= 0.01:
                continue
            deg = math.degrees(self._angle_t * spd)
            M = cv2.getRotationMatrix2D((wc, wc), deg, 0.35 + 0.65 * l_u)
            rot = cv2.warpAffine(layer, M, (ws, ws), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            weight = (1.35 if idx == 5 else (1.10 if idx in (0, 2, 3) else 0.85)) * l_u
            acc += rot * weight

        # Optional 3D palm-normal tilt
        H = self._palm_tilt_matrix(world_pts, float(ws))
        if H is not None:
            acc = cv2.warpPerspective(acc, H, (ws, ws), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

        # Stamp into half-res HDR emission buffer
        half_r = int(max(16.0, radius_px * unfold_scale * emitter.scale))
        stamp_sz = max(32, half_r * 2)
        stamp = cv2.resize(acc, (stamp_sz, stamp_sz), interpolation=cv2.INTER_LINEAR)

        scx = int(round(lx * emitter.scale))
        scy = int(round(ly * emitter.scale))
        x0 = scx - stamp_sz // 2
        y0 = scy - stamp_sz // 2
        x1 = x0 + stamp_sz
        y1 = y0 + stamp_sz

        bx0, by0 = max(0, x0), max(0, y0)
        bx1, by1 = min(emitter.w, x1), min(emitter.h, y1)
        if bx1 <= bx0 or by1 <= by0:
            return

        sx0, sy0 = bx0 - x0, by0 - y0
        sx1, sy1 = sx0 + (bx1 - bx0), sy0 + (by1 - by0)
        patch = stamp[sy0:sy1, sx0:sx1] * float(energy * 1.15)

        col_p = np.array(palette.primary, dtype=np.float32)
        col_c = np.array(palette.core, dtype=np.float32)
        hot = np.clip(patch - 0.55, 0.0, 3.0)
        emitter.buf[by0:by1, bx0:bx1] += patch[:, :, None] * col_p + hot[:, :, None] * (col_c * 0.85)
