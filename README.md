<div align="center">

# 🖐️ ZEROTOUCH
### Contactless Computer Vision HCI Controller

[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Solutions-00897B?style=for-the-badge&logo=google&logoColor=white)](https://mediapipe.dev)
[![Python](https://img.shields.io/badge/Python-60%20FPS%20Engine-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Focus](https://img.shields.io/badge/Focus-Accessibility%20%7C%20HCI-ffb703?style=for-the-badge)](https://github.com/iblamedev)
[![License](https://img.shields.io/badge/License-MIT-success?style=for-the-badge)](LICENSE)

<p align="center">
  <b>A real-time, hardware-agnostic human-computer interaction engine translating 21 3D hand landmarks and iris gaze tracking into precision cursor kinematics and gesture actions.</b>
</p>

[Pipeline](#-vision-pipeline) • [Gesture Machine](#-gesture-state-machine) • [Damping Math](#-sub-pixel-jitter-filtering) • [Quickstart](#-quickstart) • [Accessibility](#-accessibility-focus)

</div>

---

## ⚡ Overview

ZeroTouch enables touchless computing for touch-restricted environments (sterile medical operating rooms, industrial cleanrooms, public kiosks) and motor-impaired users. Utilizing standard consumer-grade webcams, ZeroTouch captures high-speed video frames, performs sub-pixel landmark triangulation, and maps spatial gestures to native OS mouse and keyboard events at 60 FPS.

---

## 🏛️ Vision Pipeline

```text
       [ Webcam Video Stream (60 FPS) ]
                       │
                       ▼
       ┌───────────────────────────────┐
       │   Preprocessing & Resizing    │  ◄── BGR to RGB, Contrast Calibration
       └───────────────┬───────────────┘
                       │
        ┌──────────────┴──────────────┐
        ▼                             ▼
┌──────────────────┐       ┌──────────────────────┐
│  Hand Landmarker │       │  Iris Face Mesh     │
│ • 21 3D Points   │       │ • 468 Keypoints      │
│ • Palm Normal    │       │ • Gaze Angle Vector  │
└────────┬─────────┘       └──────────┬───────────┘
         │                            │
         └──────────────┬─────────────┘
                        │
                        ▼
       ┌───────────────────────────────┐
       │ Exponential Moving Avg (EMA)  │  ◄── Adaptive Sub-Pixel Jitter Damping
       └───────────────┬───────────────┘
                        │
                        ▼
       ┌───────────────────────────────┐
       │    Gesture State Machine      │  ◄── Debounce & State Locking
       └───────────────┬───────────────┘
                        │
                        ▼
       ┌───────────────────────────────┐
       │   Native OS Event Injection   │  ◄── PyAutoGUI / pynput Kernel Emulation
       └───────────────────────────────┘
```

---

## 🎯 Gesture State Machine

| Gesture | Landmark Trigger | OS Action |
| :--- | :--- | :--- |
| Cursor Tracking | Index Finger Tip (`#8`) Position | Continuous Cursor Velocity Vector |
| Left Click | Thumb (`#4`) & Index (`#8`) Pinch | Single Left Click (`down + up`) |
| Right Click | Thumb (`#4`) & Middle Finger (`#12`) Pinch | Single Right Click |
| Drag & Drop | Closed Fist / Multi-Finger Grip | Mouse Down + Hold Tracking |
| Scroll Mode | Index (`#8`) + Middle (`#12`) Extended Upward | Vertical Wheel Delta (`scroll`) |

---

## 📐 Sub-Pixel Jitter Filtering

Raw hand landmark coordinates exhibit microscopic micro-tremors from optical noise. ZeroTouch implements an Adaptive Exponential Moving Average (EMA) filter:

$$\hat{x}_t = \alpha \cdot x_t + (1 - \alpha) \cdot \hat{x}_{t-1}$$

Where the smoothing parameter $\alpha$ dynamically scales based on cursor velocity:
- **Low Velocity (Precision Targeting)**: $\alpha \to 0.15$ (heavy smoothing, eliminate hand jitter when aiming for small buttons).
- **High Velocity (Flick / Navigation)**: $\alpha \to 0.85$ (low latency, instantaneous response across multi-monitor setups).

---

## 💻 Quickstart

```bash
# Clone the repository
git clone https://github.com/iblamedev/VIRTUAL-MOUSE-HAND-AND-EYE.git
cd VIRTUAL-MOUSE-HAND-AND-EYE

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Launch controller
python main.py --camera=0 --smooth=0.2
```

---

## ♿ Accessibility Focus

Designed to provide alternate control mechanisms for individuals with limited mobility, ALS, or repetitive strain injuries (RSI). Works out of the box with zero specialized sensor hardware.

---

<div align="center">

**Dev Balaji A**  
[LinkedIn](https://www.linkedin.com/in/dev-balaji) • [GitHub](https://github.com/iblamedev) • [Portfolio](https://devsky.space)

</div>


---

## TouchDesigner OSC In CHOP Recipe

ZeroTouch streams all hand & two-hand telemetry over UDP port **9000** (`127.0.0.1`).

1. Drop an **OSC In CHOP** into your TouchDesigner network:
   - **Protocol:** `UDP`
   - **Network Port:** `9000`
   - **Active:** `On`
2. Available OSC addresses:
   - `/zerotouch/hand_count` (`int`)
   - `/zerotouch/hand/{0|1}/id`, `confidence`, `hand_size`, `pinch_strength`, `gesture` (`0=TRACK, 1=OPEN, 2=FIST, 3=POINT, 4=PEACE, 5=PINCH`)
   - `/zerotouch/hand/{0|1}/index`, `palm`, `pinch`, `fist`, `open_palm`, `speed`
   - `/zerotouch/hand/{0|1}/lm/{0..20}` (`x, y, z` for all 21 landmarks)
   - `/zerotouch/two_hands/present`, `distance`, `angle`, `portal` (`8` floats: normalized quad corners)
3. Connect a **Select CHOP** (e.g. `*/pinch_strength` or `*/lm/*`) into a **Math CHOP** or **GLSL / Particle / Geometry COMP** for real-time instancing.
