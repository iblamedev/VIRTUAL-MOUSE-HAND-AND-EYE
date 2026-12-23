"""ZeroTouch v2 Studio: Contactless Spatial Computing, Particle Field & Air-Draw."""

import argparse
import os
import threading
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

from zerotouch.blink_grammar import BlinkEvent, BlinkGrammar
from zerotouch.camera import ThreadedCamera
from zerotouch.filters import PointFilter2D
from zerotouch.fx_bob import BobEffect
from zerotouch.fx_thor import ThorEffect
from zerotouch.gestures import Gesture, HandState, HandTracker, TwoHandState, extract_hand_state
from zerotouch.instrumentation import (
    LandmarkRecorder,
    LandmarkReplayer,
    StageTimer,
    draw_debug_overlay,
)
from zerotouch.mouse import MouseController
from zerotouch.visuals import (
    AirDrawCanvas,
    AlbumCoverEffect,
    AsciiFigureEffect,
    HoloOrbField,
    LiquidWarpEffect,
    MarvelPowerEffect,
    ParticleField,
    PortalFrameEffect,
)

MODES = (
    "PARTICLES",
    "AIR_DRAW",
    "HCI_MOUSE",
    "HOLO_ORB",
    "ASCII_FIGURE",
    "PORTAL_FRAME",
    "LIQUID_WARP",
    "ALBUM_COVER",
    "SCARLET_WITCH",
    "DOCTOR_DOOM",
    "DOCTOR_STRANGE",
    "THOR",
    "BOB",
)


class AsyncDetector:
    """T10: Background latest-frame-wins MediaPipe VIDEO detector (+ optional ImageSegmenter)."""

    def __init__(self, hand_landmarker, face_landmarker=None, image_segmenter=None):
        self.hand_landmarker = hand_landmarker
        self.face_landmarker = face_landmarker
        self.image_segmenter = image_segmenter
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pending: tuple[np.ndarray, int, bool, bool, bool] | None = None
        self._latest_hand = None
        self._latest_face = None
        self._latest_seg: np.ndarray | None = None
        self._latest_detect_ms = 0.0
        self._last_ts_ms = 0
        self._seg_counter = 0
        self._running = True
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def submit(
        self,
        rgb: np.ndarray,
        ts_ms: int,
        want_face: bool,
        eye_only: bool,
        want_seg: bool = False,
    ) -> None:
        with self._lock:
            self._pending = (rgb, ts_ms, want_face, eye_only, want_seg)
            self._cond.notify()

    def get_latest(self):
        with self._lock:
            return self._latest_hand, self._latest_face, self._latest_seg, self._latest_detect_ms

    def _worker(self) -> None:
        while self._running:
            with self._lock:
                while self._pending is None and self._running:
                    self._cond.wait(timeout=0.05)
                if not self._running:
                    break
                rgb, ts_ms, want_face, eye_only, want_seg = self._pending
                self._pending = None

            # Strictly monotonic ms timestamp for MediaPipe VIDEO mode
            if ts_ms <= self._last_ts_ms:
                ts_ms = self._last_ts_ms + 1
            self._last_ts_ms = ts_ms

            t0 = time.perf_counter()
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            hand_res = None if eye_only else self.hand_landmarker.detect_for_video(mp_image, ts_ms)
            face_res = (
                self.face_landmarker.detect_for_video(mp_image, ts_ms)
                if (want_face and self.face_landmarker is not None)
                else None
            )
            seg_mask = None
            if want_seg and self.image_segmenter is not None:
                self._seg_counter += 1
                # Run selfie segmenter every 2nd frame at 160x90 for fast real-time silhouette tracking
                if self._seg_counter % 2 == 1:
                    small_rgb = cv2.resize(rgb, (160, 90), interpolation=cv2.INTER_LINEAR)
                    seg_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=small_rgb)
                    seg_res = self.image_segmenter.segment_for_video(seg_img, ts_ms)
                    if seg_res.confidence_masks:
                        seg_mask = np.squeeze(seg_res.confidence_masks[0].numpy_view()).copy()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                if hand_res is not None:
                    self._latest_hand = hand_res
                if face_res is not None:
                    self._latest_face = face_res
                if seg_mask is not None:
                    self._latest_seg = seg_mask
                self._latest_detect_ms = dt_ms

    def stop(self) -> None:
        self._running = False
        with self._lock:
            self._cond.notify_all()
        self._thread.join(timeout=1.0)


def _draw_hud(
    frame: np.ndarray,
    mode: str,
    fps: float,
    hands: list[HandState],
    eye_mode: bool = False,
    clahe_on: bool = True,
    mouse_armed: bool = True,
    luma_warn: str = "",
) -> None:
    h, w = frame.shape[:2]
    bar_h = 34
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (14, 15, 18), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.line(frame, (0, bar_h), (w, bar_h), (48, 52, 60), 1)

    src = "EYE" if eye_mode else "HAND"
    left_txt = f"ZEROTOUCH  /  {mode}  [{src}]"
    cv2.putText(frame, left_txt, (16, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 238, 242), 1, cv2.LINE_AA)

    mouse_str = "MOUSE:ON" if mouse_armed else "MOUSE:OFF"
    right_txt = f"{fps:4.1f} FPS  |  {len(hands)} TRACK  |  {mouse_str}  |  [/] Mode  [F] Full  [H] HUD  [Q] Quit"
    (tw, _), _ = cv2.getTextSize(right_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
    cv2.putText(frame, right_txt, (max(360, w - tw - 16), 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 178, 190), 1, cv2.LINE_AA)

    if luma_warn:
        cv2.putText(frame, luma_warn, (16, bar_h + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (80, 165, 255), 1, cv2.LINE_AA)


def _draw_fx_debug(frame: np.ndarray, fx: MarvelPowerEffect, hands: list[HandState]) -> None:
    """S10: Compact FX telemetry panel (state, charge, openness, quality, per-layer ms)."""
    h, w = frame.shape[:2]
    lines = [
        f"FX DEBUG: {fx.hero}  |  QUALITY: {fx.quality} [X]",
        f"LAYERS: Eyes={'ON' if fx.enable_eyes else 'OFF'} [U]  Aura={'ON' if fx.enable_aura else 'OFF'} [I]  Palm={'ON' if fx.enable_palm else 'OFF'} [O]",
    ]
    tm = fx.last_timings_ms
    if tm:
        lines.append(
            f"MS: eyes={tm.get('eyes',0):.1f} aura={tm.get('aura',0):.1f} palm={tm.get('palm',0):.1f} "
            f"smoke={tm.get('smoke',0):.1f} pts={tm.get('particles',0):.1f} bloom={tm.get('bloom',0):.1f} "
            f"tot={tm.get('total',0):.1f}"
        )
    if fx.hero == "DOCTOR_DOOM" and fx.hero_impl is not None:
        di = fx.hero_impl
        lines.append(
            f"DOOM SEQ: {di.seq_phase.value:11s}  t={di.seq_t:.2f}s  lock={di.input_locked}  cycles={di.cycle_count}"
        )
    for hd in hands:
        hid = hd.id or hd.hand_index
        st = fx.fsm.get(hid)
        if st is not None:
            lines.append(f"H{hid} ({hd.handedness}): {st.phase.value:7s}  open={st.openness:.2f}  chg={st.charge:.2f}  eng={st.energy:.2f}  blasts={st.blast_count}")

    panel_w = 560
    panel_h = 18 + 20 * len(lines)
    x0, y0 = 16, h - panel_h - 16
    ov = frame.copy()
    cv2.rectangle(ov, (x0, y0), (x0 + panel_w, y0 + panel_h), (12, 13, 16), -1)
    cv2.addWeighted(ov, 0.78, frame, 0.22, 0, frame)
    cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + panel_h), (64, 70, 82), 1)
    for i, txt in enumerate(lines):
        cv2.putText(frame, txt, (x0 + 10, y0 + 20 + i * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (225, 232, 240), 1, cv2.LINE_AA)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", type=str, default=None, help="Path to recorded .npz file")
    ap.add_argument("--debug", action="store_true", help="Start with debug skeleton & timing overlay on")
    ap.add_argument("--fx-debug", action="store_true", help="Start with Marvel FX layer telemetry overlay on")
    args = ap.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "hand_landmarker.task")
    face_model_path = os.path.join(base_dir, "face_landmarker.task")

    # T1: RunningMode.VIDEO for temporal tracking
    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.55,
        min_hand_presence_confidence=0.55,
        min_tracking_confidence=0.55,
    )
    landmarker = mp_vision.HandLandmarker.create_from_options(options)

    face_landmarker = None
    if os.path.exists(face_model_path):
        face_options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=face_model_path),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        face_landmarker = mp_vision.FaceLandmarker.create_from_options(face_options)

    seg_model_path = os.path.join(base_dir, "selfie_segmenter.tflite")
    image_segmenter = None
    if os.path.exists(seg_model_path):
        seg_options = mp_vision.ImageSegmenterOptions(
            base_options=mp_python.BaseOptions(model_asset_path=seg_model_path),
            running_mode=mp_vision.RunningMode.VIDEO,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        image_segmenter = mp_vision.ImageSegmenter.create_from_options(seg_options)
        print("[Aura] Loaded selfie_segmenter.tflite (real-time silhouette segmentation ON).")
    else:
        print("[Aura] selfie_segmenter.tflite not found — using landmark silhouette fallback.")

    replayer = LandmarkReplayer(args.replay) if args.replay else None
    cam = None if replayer is not None else ThreadedCamera(src=0, width=1280, height=720, fps=60).start()
    detector = None if replayer is not None else AsyncDetector(landmarker, face_landmarker, image_segmenter)
    timer = StageTimer()
    recorder = LandmarkRecorder(os.path.join(base_dir, "recordings"))
    tracker = HandTracker()

    mouse = MouseController()
    screen_w, screen_h = mouse.width, mouse.height

    particles = ParticleField(1280, 720, count=20000)
    air_draw = AirDrawCanvas(1280, 720)
    holo_orb = HoloOrbField(1280, 720)
    ascii_fx = AsciiFigureEffect()
    portal_fx = PortalFrameEffect()
    liquid_fx = LiquidWarpEffect()
    album_fx = AlbumCoverEffect()
    scarlet_fx = MarvelPowerEffect("SCARLET_WITCH")
    doom_fx = MarvelPowerEffect("DOCTOR_DOOM")
    strange_fx = MarvelPowerEffect("DOCTOR_STRANGE")
    thor_fx = ThorEffect()
    bob_fx = BobEffect()
    blink_clf = BlinkGrammar()

    mode_idx = 0
    show_hud = True
    is_fullscreen = True
    cv2.namedWindow("ZeroTouch Studio", cv2.WINDOW_NORMAL)
    cv2.setWindowProperty("ZeroTouch Studio", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    show_debug = args.debug
    show_fx_debug = args.fx_debug
    clahe_on = True
    mouse_armed = True
    eye_mode = False
    eye_filter = PointFilter2D()
    prev_eye_pos: tuple[float, float] | None = None
    prev_time = time.perf_counter()
    last_frame_id = -1
    was_pinching = False
    t_boot = time.perf_counter()

    try:
        while True:
            t_cap = time.perf_counter()
            if replayer is not None:
                rep = replayer.next_frame()
                if rep is None:
                    break
                _, rep_lms, rep_worlds, rep_labels, rep_confs = rep
                frame = np.zeros((replayer.height, replayer.width, 3), dtype=np.uint8)
                lit_frame = frame
                is_new_frame = True
            else:
                ret, frame, frame_id, _ = cam.read_latest()
                if not ret or frame is None:
                    continue
                is_new_frame = frame_id != last_frame_id
                last_frame_id = frame_id
                frame = cv2.flip(frame, 1)
            timer.record("capture", time.perf_counter() - t_cap)

            h, w = frame.shape[:2]
            now = time.perf_counter()
            dt = max(now - prev_time, 1e-4)
            fps = 1.0 / dt
            prev_time = now
            mode = MODES[mode_idx]

            t_pre = time.perf_counter()
            luma_warn = ""
            if replayer is None:
                gray_chk = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                mean_luma = float(gray_chk.mean())
                if mean_luma < 45.0:
                    luma_warn = f"WARN: Low light (luma={mean_luma:.0f})"
                elif mean_luma > 215.0:
                    luma_warn = f"WARN: Overexposed (luma={mean_luma:.0f})"

                if clahe_on:
                    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
                    l_ch, a_ch, b_ch = cv2.split(lab)
                    l_ch = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
                    lit_frame = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
                else:
                    lit_frame = frame

                if is_new_frame and detector is not None:
                    rgb = cv2.cvtColor(lit_frame, cv2.COLOR_BGR2RGB)
                    ts_ms = int((now - t_boot) * 1000.0)
                    want_face = eye_mode or (mode in ("PARTICLES", "HOLO_ORB", "ALBUM_COVER", "SCARLET_WITCH", "DOCTOR_DOOM", "DOCTOR_STRANGE", "THOR", "BOB"))
                    want_seg = mode in ("SCARLET_WITCH", "DOCTOR_DOOM", "THOR", "BOB")
                    detector.submit(rgb, ts_ms, want_face=want_face, eye_only=eye_mode, want_seg=want_seg)
            timer.record("preprocess", time.perf_counter() - t_pre)

            hands: list[HandState] = []
            two_hands = TwoHandState()
            raw_landmarks = None
            confidences: list[float] = []
            face_lms = None
            seg_mask = None

            if replayer is not None:
                raw_landmarks = rep_lms
                confidences = rep_confs
                timer.record("detect", 0.0)
                t_ges = time.perf_counter()
                # Replay landmarks are already mirrored
                hands, two_hands = tracker.update(
                    rep_lms, rep_worlds, [type("C", (), {"category_name": lbl, "score": c}) for lbl, c in zip(rep_labels, rep_confs)] if False else None,
                    w, h, now, mirrored=False
                )
                timer.record("gesture", time.perf_counter() - t_ges)
            else:
                hand_res, face_res, seg_mask, det_ms = detector.get_latest()
                timer.record("detect", det_ms / 1000.0)
                t_ges = time.perf_counter()

                if face_res is not None and face_res.face_landmarks:
                    face_lms = face_res.face_landmarks[0]
                l_blink = r_blink = None
                if face_res is not None and getattr(face_res, "face_blendshapes", None):
                    bs = face_res.face_blendshapes[0]
                    for cat in bs:
                        if cat.category_name == "eyeBlinkLeft":
                            l_blink = float(cat.score)
                        elif cat.category_name == "eyeBlinkRight":
                            r_blink = float(cat.score)
                blink_st = blink_clf.update(l_blink, r_blink, now=now)
                if blink_st.event != BlinkEvent.NONE:
                    if mode == "THOR":
                        thor_fx.handle_blink(blink_st.event)
                    elif mode == "BOB":
                        bob_fx.handle_blink(blink_st.event)

                if eye_mode and face_lms is not None:
                    iris = face_lms[468] if len(face_lms) > 468 else face_lms[1]
                    sx, sy = eye_filter(iris.x, iris.y, now)
                    vx = (sx - prev_eye_pos[0]) / dt if prev_eye_pos and dt > 1e-5 else 0.0
                    vy = (sy - prev_eye_pos[1]) / dt if prev_eye_pos and dt > 1e-5 else 0.0
                    prev_eye_pos = (sx, sy)
                    blink_dist = abs(face_lms[159].y - face_lms[145].y)
                    is_blink = blink_dist < 0.014
                    hands.append(
                        HandState(
                            hand_index=0,
                            handedness="Eye",
                            index_tip=(sx, sy),
                            thumb_tip=(sx, sy),
                            palm_center=(sx, sy),
                            pinch_distance=blink_dist,
                            is_pinching=is_blink,
                            is_fist=False,
                            is_open_palm=not is_blink,
                            is_peace=False,
                            velocity=(vx, vy),
                            speed=float(np.hypot(vx, vy)),
                            id=99,
                            pinch_strength=1.0 if is_blink else 0.0,
                            gesture=Gesture.PINCH if is_blink else Gesture.OPEN,
                        )
                    )
                elif hand_res is not None:
                    raw_landmarks = hand_res.hand_landmarks
                    recorder.add(
                        now,
                        w,
                        h,
                        hand_res.hand_landmarks,
                        getattr(hand_res, "hand_world_landmarks", None),
                        hand_res.handedness,
                    )
                    hands, two_hands = tracker.update(
                        hand_res.hand_landmarks,
                        getattr(hand_res, "hand_world_landmarks", None),
                        hand_res.handedness,
                        w,
                        h,
                        now,
                        mirrored=True,
                    )
                    confidences = [hd.confidence for hd in hands]
                timer.record("gesture", time.perf_counter() - t_ges)

            t_ren = time.perf_counter()
            if mode == "PARTICLES":
                canvas = (frame * 0.25).astype(np.uint8)
                output = particles.step_and_render(canvas, hands, face_lms)
            elif mode == "AIR_DRAW":
                canvas = (lit_frame * 0.62).astype(np.uint8)
                output = air_draw.step_and_render(canvas, hands)
            elif mode == "HOLO_ORB":
                output = holo_orb.step_and_render(frame, hands, face_lms)
            elif mode == "ASCII_FIGURE":
                output = ascii_fx.step_and_render(lit_frame, hands)
            elif mode == "PORTAL_FRAME":
                output = portal_fx.step_and_render(lit_frame, hands, two_hands)
            elif mode == "LIQUID_WARP":
                output = liquid_fx.step_and_render(lit_frame, hands)
            elif mode == "ALBUM_COVER":
                output = album_fx.step_and_render(lit_frame, hands, two_hands, face_lms)
            elif mode == "SCARLET_WITCH":
                output = scarlet_fx.step_and_render(lit_frame, hands, face_lms, seg_mask=seg_mask)
            elif mode == "DOCTOR_DOOM":
                output = doom_fx.step_and_render(lit_frame, hands, face_lms, seg_mask=seg_mask)
            elif mode == "DOCTOR_STRANGE":
                output = strange_fx.step_and_render(lit_frame, hands, face_lms)
            elif mode == "THOR":
                output = thor_fx.step_and_render(lit_frame, hands, face_lms, seg_mask=seg_mask)
            elif mode == "BOB":
                output = bob_fx.step_and_render(lit_frame, hands, face_lms, seg_mask=seg_mask, blink_state=blink_st if replayer is None else None)
            else:
                output = frame
                if hands and mouse_armed:
                    primary = hands[0]
                    ix = int(np.clip(primary.index_tip[0], 0.0, 1.0) * w)
                    iy = int(np.clip(primary.index_tip[1], 0.0, 1.0) * h)
                    color = (0, 255, 140) if primary.is_pinching else (0, 235, 255)
                    cv2.circle(output, (ix, iy), 14 if primary.is_pinching else 10, color, 2, lineType=cv2.LINE_AA)
                    cx = int(np.clip(primary.index_tip[0], 0.0, 1.0) * screen_w)
                    cy = int(np.clip(primary.index_tip[1], 0.0, 1.0) * screen_h)
                    mouse.move_to(cx, cy)
                    if primary.is_pinching and not was_pinching:
                        mouse.click()
                    was_pinching = primary.is_pinching
                else:
                    was_pinching = False
            timer.record("render", time.perf_counter() - t_ren)

            t_shw = time.perf_counter()
            if show_debug:
                draw_debug_overlay(output, raw_landmarks, hands, confidences, timer.means_ms(), recording=recorder.active)
            if show_fx_debug and mode in ("SCARLET_WITCH", "DOCTOR_DOOM", "DOCTOR_STRANGE"):
                active_fx = {"SCARLET_WITCH": scarlet_fx, "DOCTOR_DOOM": doom_fx, "DOCTOR_STRANGE": strange_fx}[mode]
                _draw_fx_debug(output, active_fx, hands)
            if show_hud:
                _draw_hud(
                    output,
                    mode,
                    fps,
                    hands,
                    eye_mode=eye_mode,
                    clahe_on=clahe_on,
                    mouse_armed=mouse_armed,
                    luma_warn=luma_warn,
                )

            cv2.imshow("ZeroTouch Studio", output)
            key = cv2.waitKey(1) & 0xFF
            timer.record("show", time.perf_counter() - t_shw)
            if key in (ord("q"), 27):
                break
            elif key == ord("f"):
                is_fullscreen = not is_fullscreen
                cv2.setWindowProperty(
                    "ZeroTouch Studio",
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL,
                )
            elif key == ord("["):
                mode_idx = (mode_idx - 1) % len(MODES)
            elif key == ord("]"):
                mode_idx = (mode_idx + 1) % len(MODES)
            elif key == ord("d"):
                show_debug = not show_debug
            elif key == ord("l"):
                show_fx_debug = not show_fx_debug
            elif key == ord("z"):
                lbl = scarlet_fx.toggle_aether_version()
                print(f"[WANDA] Switched to: {lbl}")
            elif key == ord("x"):
                for fx_obj in (scarlet_fx, doom_fx, strange_fx):
                    q = fx_obj.cycle_quality()
                print(f"[FX] Quality: {q}")
            elif key == ord("u"):
                for fx_obj in (scarlet_fx, doom_fx, strange_fx):
                    fx_obj.enable_eyes = not fx_obj.enable_eyes
            elif key == ord("i"):
                for fx_obj in (scarlet_fx, doom_fx, strange_fx):
                    fx_obj.enable_aura = not fx_obj.enable_aura
            elif key == ord("o"):
                for fx_obj in (scarlet_fx, doom_fx, strange_fx):
                    fx_obj.enable_palm = not fx_obj.enable_palm
            elif key == ord("p"):
                shot_dir = os.path.join(base_dir, "recordings")
                os.makedirs(shot_dir, exist_ok=True)
                shot_path = os.path.join(shot_dir, f"shot_{mode.lower()}_{int(time.time())}.png")
                cv2.imwrite(shot_path, output)
                print(f"[FX] Saved screenshot: {shot_path}")
            elif key == ord("a"):
                clahe_on = not clahe_on
            elif key == ord("k"):
                mouse_armed = not mouse_armed
            elif key == ord("r"):
                saved = recorder.toggle()
                if saved is not None:
                    print(f"Saved recording: {saved}")
            elif key == ord("1"):
                mode_idx = 0
            elif key == ord("2"):
                mode_idx = 1
            elif key == ord("3"):
                mode_idx = 2
            elif key == ord("4"):
                mode_idx = 3
            elif key == ord("5"):
                mode_idx = 4
            elif key == ord("6"):
                mode_idx = 5
            elif key == ord("7"):
                mode_idx = 6
            elif key == ord("8"):
                mode_idx = 7
            elif key == ord("9"):
                mode_idx = 8
            elif key == ord("0"):
                mode_idx = 9
            elif key == ord("-"):
                mode_idx = 10
            elif key == ord("w"):
                mode_idx = 8
            elif key == ord("g"):
                mode_idx = 9
            elif key == ord("t"):
                mode_idx = 10
            elif key == ord("="):
                mode_idx = 11
            elif key == ord("y"):
                mode_idx = 11
            elif key == ord("b"):
                mode_idx = 12
            elif key == ord("j"):
                blink_clf.inject_event(BlinkEvent.DELIBERATE_BLINK)
            elif key == ord("n"):
                blink_clf.inject_event(BlinkEvent.LONG_CLOSE)
            elif key == ord("m"):
                thor_fx.reset()
                bob_fx.reset()
            elif key == ord("e"):
                if face_landmarker is not None:
                    eye_mode = not eye_mode
            elif key == ord("h"):
                show_hud = not show_hud
            elif key == ord("c"):
                air_draw.clear()
    finally:
        saved = recorder.stop()
        if saved is not None:
            print(f"Saved recording: {saved}")
        if detector is not None:
            detector.stop()
        if cam is not None:
            cam.stop()
        landmarker.close()
        if face_landmarker is not None:
            face_landmarker.close()
        if image_segmenter is not None:
            image_segmenter.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
