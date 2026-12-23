"""ZeroTouch v2 Studio: Contactless Spatial Computing, Particle Field & Air-Draw."""

import os
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

from zerotouch.camera import ThreadedCamera
from zerotouch.filters import PointFilter2D
from zerotouch.gestures import HandState, extract_hand_state
from zerotouch.mouse import MouseController
from zerotouch.osc_bridge import OSCBridge
from zerotouch.visuals import AirDrawCanvas, ConstellationMesh, KaleidoMandala, ParticleField, WaveField

MODES = ("PARTICLES", "AIR_DRAW", "HCI_MOUSE", "PLEXUS", "MANDALA", "WAVE_GRID")


def _draw_hud(
    frame: np.ndarray,
    mode: str,
    fps: float,
    hands: list[HandState],
    osc: OSCBridge,
) -> None:
    overlay = frame.copy()
    cv2.rectangle(overlay, (14, 14), (450, 128), (12, 14, 20), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    osc_status = f"ON ({osc.port} | {osc.packets_sent} pkts)" if osc.enabled else "OFF"
    cv2.putText(frame, f"ZEROTOUCH v2  |  {mode}", (26, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 235, 255), 2)
    cv2.putText(
        frame,
        f"FPS: {fps:4.1f}  |  Hands: {len(hands)}  |  OSC: {osc_status}",
        (26, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (210, 220, 230),
        1,
    )
    gesture_str = " | ".join(
        f"H{h.hand_index}:{'PINCH' if h.is_pinching else 'FIST' if h.is_fist else 'PALM' if h.is_open_palm else 'TRACK'}"
        for h in hands
    ) or "No hands detected"
    cv2.putText(frame, gesture_str, (26, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (140, 255, 180), 1)
    cv2.putText(
        frame,
        "[1] Particles [2] Draw [3] Mouse [4] Plexus [5] Mandala [6] Wave | [C] Clear [Q] Quit",
        (26, 118),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (160, 170, 185),
        1,
    )


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "hand_landmarker.task")

    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        num_hands=2,
        min_hand_detection_confidence=0.55,
        min_hand_presence_confidence=0.55,
        min_tracking_confidence=0.55,
    )
    landmarker = mp_vision.HandLandmarker.create_from_options(options)

    cam = ThreadedCamera(src=0, width=1280, height=720, fps=60).start()
    osc = OSCBridge(host="127.0.0.1", port=9000, enabled=True)

    mouse = MouseController()
    screen_w, screen_h = mouse.width, mouse.height
    filters: dict[int, PointFilter2D] = {}
    prev_positions: dict[int, tuple[float, float]] = {}

    particles = ParticleField(1280, 720, count=900)
    air_draw = AirDrawCanvas(1280, 720)
    plexus = ConstellationMesh(1280, 720)
    mandala = KaleidoMandala(1280, 720)
    wave_grid = WaveField()

    mode_idx = 0
    show_hud = True
    prev_time = time.perf_counter()
    was_pinching = False

    try:
        while True:
            ret, frame = cam.read()
            if not ret or frame is None:
                continue

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            now = time.perf_counter()
            dt = max(now - prev_time, 1e-4)
            fps = 1.0 / dt
            prev_time = now

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(mp_image)

            hands: list[HandState] = []
            if result.hand_landmarks:
                for idx, lm_list in enumerate(result.hand_landmarks):
                    handedness = (
                        result.handedness[idx][0].category_name
                        if result.handedness and idx < len(result.handedness)
                        else "Right"
                    )
                    state = extract_hand_state(
                        lm_list,
                        hand_index=idx,
                        handedness=handedness,
                        prev_pos=prev_positions.get(idx),
                        dt=dt,
                    )
                    flt = filters.setdefault(idx, PointFilter2D())
                    sx, sy = flt(state.index_tip[0], state.index_tip[1], now)
                    state.index_tip = (sx, sy)
                    prev_positions[idx] = (sx, sy)
                    hands.append(state)

            osc.send_hands(hands)

            mode = MODES[mode_idx]
            if mode == "PARTICLES":
                # Darken camera feed for high-contrast TouchDesigner aesthetic
                canvas = (frame * 0.25).astype(np.uint8)
                output = particles.step_and_render(canvas, hands)
            elif mode == "AIR_DRAW":
                canvas = (frame * 0.45).astype(np.uint8)
                output = air_draw.step_and_render(canvas, hands)
            elif mode == "PLEXUS":
                canvas = (frame * 0.22).astype(np.uint8)
                output = plexus.step_and_render(canvas, hands)
            elif mode == "MANDALA":
                canvas = (frame * 0.2).astype(np.uint8)
                output = mandala.step_and_render(canvas, hands)
            elif mode == "WAVE_GRID":
                canvas = (frame * 0.2).astype(np.uint8)
                output = wave_grid.step_and_render(canvas, hands)
            else:
                output = frame
                if hands:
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

            if show_hud:
                _draw_hud(output, mode, fps, hands, osc)

            cv2.imshow("ZeroTouch v2 Studio", output)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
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
            elif key == ord("o"):
                osc.enabled = not osc.enabled
            elif key == ord("h"):
                show_hud = not show_hud
            elif key == ord("c"):
                air_draw.clear()
                mandala.clear()
    finally:
        cam.stop()
        osc.close()
        landmarker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
