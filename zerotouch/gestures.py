"""Scale- & rotation-invariant gesture extraction, 3D curl, hysteresis, and stable hand IDs."""

from dataclasses import dataclass, field
from enum import Enum
import math
import numpy as np

from .filters import HandLandmarkFilter21


class Gesture(str, Enum):
    TRACK = "TRACK"
    OPEN = "OPEN"
    FIST = "FIST"
    POINT = "POINT"
    PEACE = "PEACE"
    PINCH = "PINCH"


@dataclass
class HandState:
    """Filtered, scale-invariant state for a single tracked hand."""

    hand_index: int
    handedness: str
    index_tip: tuple[float, float]      # normalized (0..1), filtered
    thumb_tip: tuple[float, float]      # normalized (0..1), filtered
    palm_center: tuple[float, float]    # normalized (0..1), filtered
    pinch_distance: float               # normalized by hand_size
    is_pinching: bool
    is_fist: bool
    is_open_palm: bool
    is_peace: bool
    velocity: tuple[float, float]       # normalized units/sec (from filtered index_tip)
    speed: float
    extended_fingers: tuple[bool, bool, bool, bool, bool] = (False, False, False, False, False)
    # Phase 1-2 extended fields
    id: int = 0
    landmarks_px: np.ndarray = field(default_factory=lambda: np.zeros((21, 2), dtype=np.float32))
    world: np.ndarray = field(default_factory=lambda: np.zeros((21, 3), dtype=np.float32))
    confidence: float = 1.0
    hand_size: float = 1.0              # in pixels (wrist to middle_mcp / palm width)
    pinch_strength: float = 0.0         # 0..1 continuous
    pinch_pos: tuple[float, float] = (0.5, 0.5)  # normalized midpoint of thumb & index
    curl: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)
    gesture: Gesture = Gesture.TRACK
    roll_angle: float = 0.0             # radians
    last_seen: float = 0.0


@dataclass
class TwoHandState:
    """Two-hand geometric relationship for Portal, Materials, and Album Cover modes."""

    both_present: bool = False
    distance: float = 0.0               # normalized distance between index tips
    angle: float = 0.0                  # radians of line between hands
    portal_corners: np.ndarray = field(default_factory=lambda: np.zeros((4, 2), dtype=np.float32))


def _joint_curl_3d(pts: np.ndarray, a_idx: int, b_idx: int, c_idx: int) -> float:
    """Compute normalized finger curl in [0, 1] from 3D joint angle (0=straight, 1=curled)."""
    v1 = pts[a_idx] - pts[b_idx]
    v2 = pts[c_idx] - pts[b_idx]
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.5
    cos_ang = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    ang_deg = math.degrees(math.acos(cos_ang))  # 180 = straight, 60 = curled
    return float(np.clip((170.0 - ang_deg) / 110.0, 0.0, 1.0))


def _compute_curls(world_pts: np.ndarray) -> tuple[float, float, float, float, float]:
    # Thumb (1-2-4), Index (5-6-8), Middle (9-10-12), Ring (13-14-16), Pinky (17-18-20)
    return (
        _joint_curl_3d(world_pts, 1, 2, 4),
        _joint_curl_3d(world_pts, 5, 6, 8),
        _joint_curl_3d(world_pts, 9, 10, 12),
        _joint_curl_3d(world_pts, 13, 14, 16),
        _joint_curl_3d(world_pts, 17, 18, 20),
    )


class _TrackSlot:
    def __init__(self, track_id: int, handedness: str):
        self.id = track_id
        self.handedness = handedness
        self.filter21 = HandLandmarkFilter21()
        self.prev_index: tuple[float, float] | None = None
        self.prev_t: float | None = None
        self.last_wrist_px: np.ndarray | None = None
        self.last_seen: float = 0.0
        self.is_pinching: bool = False
        self.hold_frames: int = 0


class HandTracker:
    """Stable multi-hand tracker with T3-T8 fixes:
    - Corrects mirrored Left/Right handedness
    - Matches hands by handedness + nearest wrist (T8)
    - Filters all 21 landmarks with One-Euro (T7)
    - Computes scale- & angle-invariant pinch with Schmitt trigger + debounce (T3, T4, T5)
    - Computes 3D joint-angle finger curls (T6)
    """

    def __init__(
        self,
        enter_ratio: float = 0.28,
        exit_ratio: float = 0.44,
        min_hold: int = 2,
        loss_timeout_sec: float = 0.30,
    ):
        self.enter_ratio = enter_ratio
        self.exit_ratio = exit_ratio
        self.min_hold = min_hold
        self.loss_timeout_sec = loss_timeout_sec
        self._next_id = 1
        self._slots: dict[int, _TrackSlot] = {}

    def _expire_old(self, now: float) -> None:
        stale = [tid for tid, s in self._slots.items() if (now - s.last_seen) > self.loss_timeout_sec]
        for tid in stale:
            del self._slots[tid]

    def _match_slot(self, handedness: str, wrist_px: np.ndarray, used_ids: set[int], max_dist_px: float = 220.0) -> _TrackSlot:
        best_id = None
        best_dist = max_dist_px
        for tid, slot in self._slots.items():
            if tid in used_ids or slot.last_wrist_px is None:
                continue
            d = float(np.linalg.norm(wrist_px - slot.last_wrist_px))
            if slot.handedness == handedness and d < best_dist:
                best_dist = d
                best_id = tid
        if best_id is not None:
            return self._slots[best_id]
        slot = _TrackSlot(self._next_id, handedness)
        self._next_id += 1
        self._slots[slot.id] = slot
        return slot

    def update(
        self,
        hand_landmarks: list | None,
        hand_world_landmarks: list | None,
        handedness_list: list | None,
        frame_w: int,
        frame_h: int,
        now: float,
        mirrored: bool = True,
    ) -> tuple[list[HandState], TwoHandState]:
        self._expire_old(now)
        states: list[HandState] = []
        used_ids: set[int] = set()

        if hand_landmarks:
            for idx, lm_list in enumerate(hand_landmarks):
                raw_label = "Right"
                conf = 1.0
                if handedness_list and idx < len(handedness_list) and handedness_list[idx]:
                    raw_label = handedness_list[idx][0].category_name
                    conf = float(handedness_list[idx][0].score)

                # T8: Flip Left/Right when webcam frame was horizontally mirrored
                label = ("Left" if raw_label == "Right" else "Right") if mirrored else raw_label

                raw_px = np.array([[lm.x * frame_w, lm.y * frame_h] for lm in lm_list], dtype=np.float32)
                if hand_world_landmarks and idx < len(hand_world_landmarks):
                    world = np.array([[wlm.x, wlm.y, wlm.z] for wlm in hand_world_landmarks[idx]], dtype=np.float32)
                else:
                    world = np.array([[lm.x, lm.y, lm.z] for lm in lm_list], dtype=np.float32)

                slot = self._match_slot(label, raw_px[0], used_ids)
                used_ids.add(slot.id)
                slot.handedness = label
                slot.last_wrist_px = raw_px[0].copy()
                slot.last_seen = now

                # T7: Filter all 21 landmarks
                filt_px = slot.filter21(raw_px, now)

                # T4: Scale-invariant hand size in pixels
                wrist_to_mid = float(np.linalg.norm(filt_px[0] - filt_px[9]))
                palm_width = float(np.linalg.norm(filt_px[5] - filt_px[17]))
                hand_size = max(wrist_to_mid, palm_width, 24.0)

                # T3 & T4: Pinch ratio in pixel space (or world space if available)
                pinch_px = float(np.linalg.norm(filt_px[4] - filt_px[8]))
                pinch_ratio = pinch_px / hand_size
                pinch_strength = float(np.clip(1.0 - (pinch_ratio - self.enter_ratio) / (0.85 - self.enter_ratio), 0.0, 1.0))

                # T5: Schmitt trigger + min hold debounce
                if not slot.is_pinching:
                    if pinch_ratio <= self.enter_ratio:
                        slot.hold_frames += 1
                        if slot.hold_frames >= self.min_hold:
                            slot.is_pinching = True
                            slot.hold_frames = 0
                    else:
                        slot.hold_frames = 0
                else:
                    if pinch_ratio >= self.exit_ratio:
                        slot.hold_frames += 1
                        if slot.hold_frames >= self.min_hold:
                            slot.is_pinching = False
                            slot.hold_frames = 0
                    else:
                        slot.hold_frames = 0

                # T6: 3D joint-angle finger curls
                curls = _compute_curls(world)
                ext = tuple(c < 0.42 for c in curls)
                ext_count = sum(1 for e in ext[1:] if e)
                is_fist = ext_count == 0 and curls[0] > 0.35
                is_open = ext_count == 4 and ext[0]
                is_peace = ext[1] and ext[2] and not ext[3] and not ext[4]
                is_point = ext[1] and not ext[2] and not ext[3] and not ext[4]

                if slot.is_pinching:
                    gesture = Gesture.PINCH
                elif is_fist:
                    gesture = Gesture.FIST
                elif is_peace:
                    gesture = Gesture.PEACE
                elif is_point:
                    gesture = Gesture.POINT
                elif is_open:
                    gesture = Gesture.OPEN
                else:
                    gesture = Gesture.TRACK

                idx_norm = (float(filt_px[8, 0] / frame_w), float(filt_px[8, 1] / frame_h))
                thm_norm = (float(filt_px[4, 0] / frame_w), float(filt_px[4, 1] / frame_h))
                palm_px = (filt_px[0] + filt_px[9]) * 0.5
                palm_norm = (float(palm_px[0] / frame_w), float(palm_px[1] / frame_h))
                pinch_pos = ((idx_norm[0] + thm_norm[0]) * 0.5, (idx_norm[1] + thm_norm[1]) * 0.5)

                # T7: Unbiased velocity from filtered index_tip only
                vx, vy = 0.0, 0.0
                if slot.prev_index is not None and slot.prev_t is not None:
                    dt = max(now - slot.prev_t, 1e-4)
                    vx = (idx_norm[0] - slot.prev_index[0]) / dt
                    vy = (idx_norm[1] - slot.prev_index[1]) / dt
                slot.prev_index = idx_norm
                slot.prev_t = now
                speed = math.hypot(vx, vy)

                roll = math.atan2(float(filt_px[17, 1] - filt_px[5, 1]), float(filt_px[17, 0] - filt_px[5, 0]))

                states.append(
                    HandState(
                        hand_index=idx,
                        handedness=label,
                        index_tip=idx_norm,
                        thumb_tip=thm_norm,
                        palm_center=palm_norm,
                        pinch_distance=pinch_ratio,
                        is_pinching=slot.is_pinching,
                        is_fist=is_fist,
                        is_open_palm=is_open,
                        is_peace=is_peace,
                        velocity=(vx, vy),
                        speed=speed,
                        extended_fingers=ext,
                        id=slot.id,
                        landmarks_px=filt_px,
                        world=world,
                        confidence=conf,
                        hand_size=hand_size,
                        pinch_strength=pinch_strength,
                        pinch_pos=pinch_pos,
                        curl=curls,
                        gesture=gesture,
                        roll_angle=roll,
                        last_seen=now,
                    )
                )

        # TwoHandState
        two = TwoHandState()
        if len(states) >= 2:
            h1, h2 = states[0], states[1]
            # Order left-to-right by palm x for consistent portal corners
            if h1.palm_center[0] > h2.palm_center[0]:
                h1, h2 = h2, h1
            dx = h2.index_tip[0] - h1.index_tip[0]
            dy = h2.index_tip[1] - h1.index_tip[1]
            corners = np.array([
                h1.landmarks_px[8],
                h2.landmarks_px[8],
                h2.landmarks_px[4],
                h1.landmarks_px[4],
            ], dtype=np.float32)
            # Sort corners around centroid by polar angle to prevent bow-tie self-intersection
            cen = corners.mean(axis=0)
            angs = np.arctan2(corners[:, 1] - cen[1], corners[:, 0] - cen[0])
            corners = corners[np.argsort(angs)]
            two = TwoHandState(
                both_present=True,
                distance=math.hypot(dx, dy),
                angle=math.atan2(dy, dx),
                portal_corners=corners,
            )

        return states, two


# Backward-compatible helper for eval_tracking.py and single-frame callers
def extract_hand_state(
    landmarks,
    hand_index: int,
    handedness: str,
    prev_pos: tuple[float, float] | None,
    dt: float,
    pinch_threshold: float = 0.28,
    frame_w: int = 1280,
    frame_h: int = 720,
) -> HandState:
    """Scale- & rotation-invariant single-frame extractor (used by replay/eval)."""
    pts_px = np.array([[lm.x * frame_w, lm.y * frame_h] for lm in landmarks], dtype=np.float32)
    world = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
    wrist_to_mid = float(np.linalg.norm(pts_px[0] - pts_px[9]))
    palm_w = float(np.linalg.norm(pts_px[5] - pts_px[17]))
    hand_size = max(wrist_to_mid, palm_w, 24.0)
    pinch_ratio = float(np.linalg.norm(pts_px[4] - pts_px[8])) / hand_size
    is_pinch = pinch_ratio <= pinch_threshold
    pinch_strength = float(np.clip(1.0 - (pinch_ratio - pinch_threshold) / (0.85 - pinch_threshold), 0.0, 1.0))

    curls = _compute_curls(world)
    ext = tuple(c < 0.42 for c in curls)
    ext_count = sum(1 for e in ext[1:] if e)
    is_fist = ext_count == 0 and curls[0] > 0.35
    is_open = ext_count == 4 and ext[0]
    is_peace = ext[1] and ext[2] and not ext[3] and not ext[4]

    idx_norm = (float(landmarks[8].x), float(landmarks[8].y))
    thm_norm = (float(landmarks[4].x), float(landmarks[4].y))
    palm_norm = ((float(landmarks[0].x) + float(landmarks[9].x)) * 0.5, (float(landmarks[0].y) + float(landmarks[9].y)) * 0.5)
    vx = (idx_norm[0] - prev_pos[0]) / dt if prev_pos is not None and dt > 1e-5 else 0.0
    vy = (idx_norm[1] - prev_pos[1]) / dt if prev_pos is not None and dt > 1e-5 else 0.0

    return HandState(
        hand_index=hand_index,
        handedness=handedness,
        index_tip=idx_norm,
        thumb_tip=thm_norm,
        palm_center=palm_norm,
        pinch_distance=pinch_ratio,
        is_pinching=is_pinch,
        is_fist=is_fist,
        is_open_palm=is_open,
        is_peace=is_peace,
        velocity=(vx, vy),
        speed=math.hypot(vx, vy),
        extended_fingers=ext,
        landmarks_px=pts_px,
        world=world,
        hand_size=hand_size,
        pinch_strength=pinch_strength,
    )
