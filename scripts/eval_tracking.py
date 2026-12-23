#!/usr/bin/env python3
"""Tracking & gesture evaluation harness for ZeroTouch v2.

Evaluates either a recorded .npz file (from [R] in studio_omarchy.py) or a
built-in synthetic multi-rotation / near-far / jitter benchmark so we can measure:
  - Missed-pinch rate
  - False-positive pinch rate
  - Still-hand RMS jitter (in px at 1280x720)
  - Gesture processing latency
"""

import argparse
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from zerotouch.filters import PointFilter2D
from zerotouch.gestures import HandTracker, extract_hand_state


class _LM:
    __slots__ = ("x", "y", "z")

    def __init__(self, x: float, y: float, z: float):
        self.x, self.y, self.z = float(x), float(y), float(z)


def _make_hand(
    cx: float = 0.5,
    cy: float = 0.5,
    scale: float = 1.0,
    angle_rad: float = 0.0,
    pinch_gap: float = 0.08,
    noise_px: float = 0.0,
    w: int = 1280,
    h: int = 720,
    rng: np.random.Generator | None = None,
) -> list[_LM]:
    """Generate 21 normalized landmarks for a synthetic hand at given scale, rotation, and pinch gap."""
    # Base local coordinates (wrist at 0,0)
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[0] = [0.0, 0.0, 0.0]
    # Thumb
    pts[1] = [-0.03, -0.03, 0.0]
    pts[2] = [-0.05, -0.06, 0.0]
    pts[3] = [-0.06, -0.09, 0.0]
    pts[4] = [-0.02 - pinch_gap * 0.5, -0.15, 0.0]
    # Index
    pts[5] = [-0.02, -0.09, 0.0]
    pts[6] = [-0.02, -0.13, 0.0]
    pts[7] = [-0.02, -0.16, 0.0]
    pts[8] = [-0.02 + pinch_gap * 0.5, -0.15, 0.0]
    # Middle, Ring, Pinky
    for base, x0 in ((9, 0.0), (13, 0.025), (17, 0.05)):
        pts[base] = [x0, -0.095, 0.0]
        pts[base + 1] = [x0, -0.135, 0.0]
        pts[base + 2] = [x0, -0.165, 0.0]
        pts[base + 3] = [x0, -0.19, 0.0]

    pts *= scale
    ca, sa = np.cos(angle_rad), np.sin(angle_rad)
    # Rotate in isotropic pixel space, then map back to normalized (w, h)
    px_x = (pts[:, 0] * ca - pts[:, 1] * sa) * h
    px_y = (pts[:, 0] * sa + pts[:, 1] * ca) * h
    pts[:, 0] = cx + px_x / w
    pts[:, 1] = cy + px_y / h

    if noise_px > 0 and rng is not None:
        pts[:, 0] += rng.normal(0, noise_px / w, 21)
        pts[:, 1] += rng.normal(0, noise_px / h, 21)

    return [_LM(p[0], p[1], p[2]) for p in pts]


def run_synthetic_eval() -> None:
    rng = np.random.default_rng(42)
    w, h = 1280, 720
    rotations = [0.0, np.pi / 2, np.pi, -np.pi / 2]
    scales = [0.55, 1.0, 1.55]  # far, medium, near

    # 1. Pinch accuracy across rotations & scales
    missed_pinches = 0
    total_pinches = 0
    false_positives = 0
    total_open = 0

    for sc in scales:
        for ang in rotations:
            # Ground-truth pinch (gap scaled with hand size = 0.018 * sc)
            tr_pinch = HandTracker()
            t_sim = 0.0
            for k in range(17):
                t_sim += 1 / 60
                lms = _make_hand(scale=sc, angle_rad=ang, pinch_gap=0.018, noise_px=2.5, rng=rng)
                states, _ = tr_pinch.update([lms], None, None, w, h, t_sim, mirrored=False)
                if k < 2:
                    continue  # 2-frame debounce warmup
                st = states[0]
                total_pinches += 1
                if not st.is_pinching:
                    missed_pinches += 1

            # Ground-truth open (gap = 0.065 * sc)
            tr_open = HandTracker()
            t_sim = 0.0
            for k in range(17):
                t_sim += 1 / 60
                lms = _make_hand(scale=sc, angle_rad=ang, pinch_gap=0.065, noise_px=2.5, rng=rng)
                states, _ = tr_open.update([lms], None, None, w, h, t_sim, mirrored=False)
                if k < 2:
                    continue
                st = states[0]
                total_open += 1
                if st.is_pinching:
                    false_positives += 1

    # 2. Still-hand jitter (RMS in px) on both index_tip and thumb_tip (both filtered via HandTracker)
    tr_jit = HandTracker()
    idx_pts, thm_pts = [], []
    t0 = 0.0
    t_start = time.perf_counter()
    for i in range(180):
        t0 += 1 / 60
        lms = _make_hand(noise_px=3.0, rng=rng)
        states, _ = tr_jit.update([lms], None, None, w, h, t0, mirrored=False)
        st = states[0]
        idx_pts.append([st.index_tip[0] * w, st.index_tip[1] * h])
        thm_pts.append([st.thumb_tip[0] * w, st.thumb_tip[1] * h])
    ges_ms = (time.perf_counter() - t_start) / 180 * 1000.0

    idx_arr = np.array(idx_pts)
    thm_arr = np.array(thm_pts)
    idx_rms = float(np.sqrt(np.mean(np.sum((idx_arr - idx_arr.mean(axis=0)) ** 2, axis=1))))
    thm_rms = float(np.sqrt(np.mean(np.sum((thm_arr - thm_arr.mean(axis=0)) ** 2, axis=1))))

    print("=== ZeroTouch Tracking Evaluation (Synthetic Multi-Scale/Rotation) ===")
    print(f"Missed pinch rate   : {missed_pinches}/{total_pinches} ({100.0 * missed_pinches / total_pinches:.1f}%)")
    print(f"False-positive pinch: {false_positives}/{total_open} ({100.0 * false_positives / total_open:.1f}%)")
    print(f"Index jitter (RMS)  : {idx_rms:.2f} px")
    print(f"Thumb jitter (RMS)  : {thm_rms:.2f} px")
    print(f"Gesture avg latency : {ges_ms:.3f} ms/frame")


def run_npz_eval(npz_path: Path) -> None:
    from zerotouch.instrumentation import LandmarkReplayer

    rep = LandmarkReplayer(npz_path)
    flt = PointFilter2D()
    idx_pts, thm_pts = [], []
    pinch_frames = 0
    prev_pos = None
    prev_t = None
    for _ in range(len(rep)):
        t, lms, _, labels, _ = rep.next_frame()
        dt = (t - prev_t) if prev_t is not None else 1 / 60
        prev_t = t
        if lms:
            st = extract_hand_state(lms[0], 0, labels[0], prev_pos, max(dt, 1e-4))
            sx, sy = flt(st.index_tip[0], st.index_tip[1], t)
            prev_pos = (sx, sy)
            idx_pts.append([sx * rep.width, sy * rep.height])
            thm_pts.append([st.thumb_tip[0] * rep.width, st.thumb_tip[1] * rep.height])
            if st.is_pinching:
                pinch_frames += 1

    print(f"=== Recorded Replay Evaluation ({npz_path.name}, {len(rep)} frames) ===")
    print(f"Frames with hand    : {len(idx_pts)}/{len(rep)}")
    print(f"Pinch frames        : {pinch_frames}/{len(idx_pts) or 1}")
    if idx_pts:
        idx_arr = np.array(idx_pts)
        thm_arr = np.array(thm_pts)
        idx_rms = float(np.sqrt(np.mean(np.sum((idx_arr - idx_arr.mean(axis=0)) ** 2, axis=1))))
        thm_rms = float(np.sqrt(np.mean(np.sum((thm_arr - thm_arr.mean(axis=0)) ** 2, axis=1))))
        print(f"Index dispersion RMS: {idx_rms:.2f} px (includes deliberate motion if moving)")
        print(f"Thumb dispersion RMS: {thm_rms:.2f} px")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, default=None, help="Optional recorded .npz file to evaluate")
    args = ap.parse_args()
    if args.npz is not None:
        run_npz_eval(args.npz)
    else:
        run_synthetic_eval()


if __name__ == "__main__":
    main()
