"""Per-hand superpower state machine (S4) with Schmitt trigger, dwell, cooldown & shockwave."""

from dataclasses import dataclass, field
from enum import Enum
import math
import time
import cv2
import numpy as np


class PowerPhase(str, Enum):
    IDLE = "IDLE"
    GATHER = "GATHER"
    RELEASE = "RELEASE"
    EMIT = "EMIT"
    DECAY = "DECAY"


@dataclass
class HandPowerState:
    """Live state of a single hand's energy loop."""

    phase: PowerPhase = PowerPhase.IDLE
    openness: float = 0.5
    schmitt_open: bool = False
    charge: float = 0.0            # 0..1 built during GATHER
    energy: float = 0.0            # 0..1 emitted power in EMIT / DECAY
    release_strength: float = 0.0  # Charge captured on RELEASE
    flash: float = 0.0             # 1-2 frame exposure flash impulse
    shake: float = 0.0             # Decaying camera shake amplitude (px)
    shockwave_t: float = -1.0      # 0..1 active distortion wave (-1 = off)
    shockwave_pos: tuple[float, float] = (0.5, 0.5)
    jitter: float = 0.0            # Micro-jitter amplitude while charging
    just_released: bool = False    # True for exactly 1 frame on RELEASE
    blast_count: int = 0

    # Internal tracking
    _dwell_target: bool | None = field(default=None, repr=False)
    _dwell_count: int = field(default=0, repr=False)
    _last_blast_t: float = field(default=-10.0, repr=False)
    _last_t: float | None = field(default=None, repr=False)
    _last_seen_t: float = field(default=0.0, repr=False)
    _phase_t: float = field(default=0.0, repr=False)
    _emit_dur: float = field(default=0.0, repr=False)


class PowerStateMachine:
    """
    Independent per-hand state machine:
        IDLE -> GATHER (fist held) -> RELEASE (open w/ charge > min) -> EMIT -> DECAY -> IDLE
    Closing the fist during EMIT or DECAY smoothly returns to GATHER.
    """

    def __init__(
        self,
        open_thresh: float = 0.75,
        closed_thresh: float = 0.35,
        dwell_frames: int = 2,
        cooldown_s: float = 0.40,
        gather_time_s: float = 1.20,
        release_min_charge: float = 0.25,
        emit_drain_s: float = 2.40,
        decay_tau_s: float = 0.50,
        dropout_hold_s: float = 0.35,
    ):
        self.open_thresh = open_thresh
        self.closed_thresh = closed_thresh
        self.dwell_frames = max(1, dwell_frames)
        self.cooldown_s = cooldown_s
        self.gather_time_s = max(0.1, gather_time_s)
        self.release_min_charge = release_min_charge
        self.emit_drain_s = max(0.2, emit_drain_s)
        self.decay_tau_s = max(0.05, decay_tau_s)
        self.dropout_hold_s = dropout_hold_s
        self._hands: dict[int, HandPowerState] = {}

    @property
    def hands(self) -> dict[int, HandPowerState]:
        return self._hands

    def get(self, hand_id: int) -> HandPowerState | None:
        return self._hands.get(hand_id)

    def update_hand(
        self,
        hand_id: int,
        openness: float,
        palm_norm: tuple[float, float] = (0.5, 0.5),
        now: float | None = None,
    ) -> HandPowerState:
        t = time.monotonic() if now is None else float(now)
        openness = float(np.clip(openness, 0.0, 1.0))

        st = self._hands.get(hand_id)
        if st is None:
            st = HandPowerState(
                phase=PowerPhase.IDLE,
                openness=openness,
                schmitt_open=openness >= self.open_thresh,
                _last_t=t,
                _last_seen_t=t,
            )
            self._hands[hand_id] = st
            dt = 0.0
        else:
            dt = max(0.0, min(0.15, t - (st._last_t if st._last_t is not None else t)))
            st._last_t = t
            st._last_seen_t = t

        st.openness = openness
        st.just_released = False
        st._phase_t += dt

        # Decay transient blast impulses
        st.flash = max(0.0, st.flash - dt * 14.0)       # ~1-2 frames at 30fps
        st.shake = max(0.0, st.shake * math.exp(-dt * 11.0))
        if st.shockwave_t >= 0.0:
            st.shockwave_t += dt * 2.4                  # ~0.42s wave
            if st.shockwave_t > 1.0:
                st.shockwave_t = -1.0

        # Schmitt trigger with N-frame dwell
        prev_open = st.schmitt_open
        desired_open: bool | None = None
        if not prev_open and openness >= self.open_thresh:
            desired_open = True
        elif prev_open and openness <= self.closed_thresh:
            desired_open = False

        if desired_open is not None:
            if st._dwell_target == desired_open:
                st._dwell_count += 1
            else:
                st._dwell_target = desired_open
                st._dwell_count = 1
            if st._dwell_count >= self.dwell_frames:
                st.schmitt_open = desired_open
                st._dwell_target = None
                st._dwell_count = 0
        else:
            st._dwell_target = None
            st._dwell_count = 0

        is_open = st.schmitt_open
        is_closed = (not is_open) and (openness <= (self.closed_thresh + 0.12))
        opened_edge = (not prev_open) and is_open
        closed_edge = prev_open and (not is_open)

        # Phase transitions
        if st.phase == PowerPhase.IDLE:
            st.charge = max(0.0, st.charge - dt * 0.8)
            st.energy = max(0.0, st.energy * math.exp(-dt / self.decay_tau_s))
            st.jitter = 0.0
            if is_closed:
                st.phase = PowerPhase.GATHER
                st._phase_t = 0.0

        elif st.phase == PowerPhase.GATHER:
            st.energy = max(0.0, st.energy * math.exp(-dt / 0.25))
            if is_open:
                cooldown_ok = (t - st._last_blast_t) >= self.cooldown_s
                if opened_edge and st.charge >= self.release_min_charge and cooldown_ok:
                    self._trigger_release(st, t, palm_norm)
                else:
                    st.phase = PowerPhase.IDLE
                    st._phase_t = 0.0
            else:
                st.charge = min(1.0, st.charge + dt / self.gather_time_s)
                st.jitter = 1.5 + 5.0 * (st.charge ** 2)

        elif st.phase == PowerPhase.RELEASE:
            # RELEASE is a 1-frame impulse transition into EMIT
            st.phase = PowerPhase.EMIT
            st._phase_t = 0.0
            st._emit_dur = 0.0
            if closed_edge or is_closed:
                st.phase = PowerPhase.GATHER
                st._phase_t = 0.0

        elif st.phase == PowerPhase.EMIT:
            st.jitter = 0.0
            if closed_edge or is_closed:
                # Smoothly cancel EMIT back into GATHER
                st.phase = PowerPhase.GATHER
                st._phase_t = 0.0
                st.charge = max(st.charge, 0.08)
            else:
                st._emit_dur += dt
                drain_rate = 1.0 / self.emit_drain_s
                st.energy = max(0.0, st.energy - dt * drain_rate * 0.72)
                if st.energy <= 0.22:
                    st.phase = PowerPhase.DECAY
                    st._phase_t = 0.0

        elif st.phase == PowerPhase.DECAY:
            st.jitter = 0.0
            if closed_edge or is_closed:
                st.phase = PowerPhase.GATHER
                st._phase_t = 0.0
            else:
                st.energy *= math.exp(-dt / self.decay_tau_s)
                st.charge = max(0.0, st.charge - dt * 0.6)
                if st.energy < 0.02:
                    st.energy = 0.0
                    st.phase = PowerPhase.IDLE
                    st._phase_t = 0.0

        return st

    def _trigger_release(self, st: HandPowerState, t: float, palm_norm: tuple[float, float]) -> None:
        strength = float(np.clip(st.charge, self.release_min_charge, 1.0))
        st.phase = PowerPhase.RELEASE
        st._phase_t = 0.0
        st.release_strength = strength
        st.energy = min(1.0, 0.45 + 0.55 * strength)
        st.charge = 0.0
        st.jitter = 0.0
        st.flash = 0.45 + 0.55 * strength
        st.shake = 3.0 + 7.0 * strength
        st.shockwave_t = 0.0
        st.shockwave_pos = palm_norm
        st.just_released = True
        st.blast_count += 1
        st._last_blast_t = t

    def prune_missing(self, active_ids: set[int], now: float | None = None) -> None:
        """Let missing hands fade out cleanly after dropout_hold_s without snapping."""
        t = time.monotonic() if now is None else float(now)
        to_drop: list[int] = []
        for hid, st in self._hands.items():
            if hid in active_ids:
                continue
            dt = max(0.0, min(0.15, t - (st._last_t if st._last_t is not None else t)))
            st._last_t = t
            st.just_released = False
            st.flash = max(0.0, st.flash - dt * 14.0)
            st.shake = max(0.0, st.shake * math.exp(-dt * 11.0))
            if (t - st._last_seen_t) > self.dropout_hold_s:
                st.charge = max(0.0, st.charge - dt * 1.4)
                st.energy *= math.exp(-dt / 0.35)
                if st.energy < 0.02 and st.charge < 0.02 and st.shockwave_t < 0.0:
                    to_drop.append(hid)
        for hid in to_drop:
            del self._hands[hid]


def apply_shockwave(
    frame_u8: np.ndarray,
    cx_norm: float,
    cy_norm: float,
    progress: float,
    strength: float = 1.0,
) -> np.ndarray:
    """Fast radial-distortion shockwave via half-res displacement remap (cv2.remap)."""
    if progress < 0.0 or progress > 1.0 or strength <= 0.01:
        return frame_u8
    h, w = frame_u8.shape[:2]
    sh, sw = max(36, h // 2), max(64, w // 2)
    cx = cx_norm * sw
    cy = cy_norm * sh
    max_r = math.hypot(sw, sh) * 0.55
    wave_r = 22.0 + progress * max_r
    band = 24.0 + 30.0 * (1.0 - progress)
    amp = (1.0 - progress) * 14.0 * strength

    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    dx = xx - cx
    dy = yy - cy
    dist = np.sqrt(dx * dx + dy * dy) + 1e-4
    ring = np.exp(-((dist - wave_r) ** 2) / (2.0 * (band * 0.45) ** 2)).astype(np.float32)
    disp = ring * amp
    map_x = xx - (dx / dist) * disp
    map_y = yy - (dy / dist) * disp

    small = cv2.resize(frame_u8, (sw, sh), interpolation=cv2.INTER_LINEAR)
    warped = cv2.remap(small, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return cv2.resize(warped, (w, h), interpolation=cv2.INTER_LINEAR)
