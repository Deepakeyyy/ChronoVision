[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
<div align="center">

# C H R O N O V I S I O N

### Time at your fingertips.

**A real-time, two-handed gesture interface for controlling video timelines.**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand%20Tracking-0097A7)
![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?logo=numpy)
![Version](https://img.shields.io/badge/Version-1.0-00A896)

[Features](#features) · [Getting started](#getting-started) · [Controls](#controls) · [Architecture](#architecture)

</div>

---

## Overview

What if you could move time forward, rewind it, or freeze it with your hands?

ChronoVision explores that idea through computer vision and human-computer interaction. A standard webcam captures hand movements, MediaPipe estimates hand landmarks, and a temporal control engine translates gestures into video playback commands. No specialized hardware is required.

Built as a personal experiment driven by curiosity, ChronoVision evolved from basic webcam capture into a modu

lar interactive application with two-handed controls, cinematic effects and seamless scene transitions.

## 🎬 Live Demonstration

Watch ChronoVision in action — real-time gesture-based
time manipulation, scene switching and cinematic effects.

[▶ Watch the demonstration](demo/ChronoVision_demo.mp4)

## Features

| Feature | Description |
|---|---|
| Two-handed interaction | Left hand issues commands; right hand controls the timeline. |
| Position mode | Map finger separation directly to a video frame. |
| Velocity mode | Rewind or advance at variable speeds up to 3×, with a neutral zone. |
| Time lock | Freeze the current timeline using a fist gesture. |
| 3D gesture recognition | Classify finger configurations using joint angles. |
| Gesture calibration | Adapt the control range to the user's hand. |
| Smooth interaction | Exponential smoothing, deadband filtering and gesture hold timers. |
| Scene switching | Preloaded videos, preserved relative timeline position and 300 ms crossfades. |
| Temporal effects | Freeze tint, reverse glitch, temporal echo and acceleration blur. |
| Cinematic HUD | Live playback state, progress, scene, tracking FPS and hand status. |

## Architecture

```mermaid
flowchart TD
    A[Webcam] --> B[MediaPipe hand landmarks]
    B --> C[Left hand: gesture recognition]
    B --> D[Right hand: normalized finger distance]
    C --> E[Command engine]
    D --> F[Calibration and smoothing]
    F --> G[Temporal controller]
    E --> G
    E --> H[Scene manager]
    H --> G
    G --> I[Selected video frame]
    I --> J[Visual effects and crossfade]
    J --> K[Cinematic HUD]
    K --> L[ChronoVision display]
```

## Controls

### Left hand — commands

Hold each command gesture for at least 0.5 seconds. Calibrate first; scene and mode changes require an unlocked timeline.

| Gesture | Action |
|---|---|
| ✊ Fist | Lock time |
| ✋ Open palm | Unlock time |
| ✌️ Peace | Toggle position / velocity mode |
| ☝️ Index finger | Next scene |
| 🤘 Rock | Previous scene |

Release or change gestures between repeated commands.

### Right hand — timeline

| Finger separation | Position mode | Velocity mode |
|---|---|---|
| Pinch | Beginning of video | Reverse |
| Mid-range | Middle of video | Freeze near neutral |
| Spread | End of video | Forward |

Removing the right hand pauses timeline updates.

### Keyboard

| Key | Action |
|---|---|
| `M` | Capture minimum right-hand finger distance |
| `N` | Capture maximum right-hand finger distance |
| `E` | Toggle visual effects |
| `H` | Toggle HUD |
| `R` | Reset calibration and temporal state |
| `Q` | Quit |

## Getting started

Developed on Windows with Python 3.13.6 and MediaPipe 1.2.3. Other environments have not been verified. A webcam, compatible OpenCV GUI environment and sufficient RAM are required.

### 1. Clone and install

```powershell
git clone https://github.com/Deepakeyyy/ChronoVision.git
cd ChronoVision
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. Download the hand landmark model

Run from the project root:

```powershell
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -OutFile "hand_landmarker.task"
```

### 3. Add video scenes

Place your own compatible MP4 files in `videos/`:

```text
videos/
├── birds.mp4
├── sky.mp4
├── orange.mp4
└── flower.mp4
```

Use footage you have permission to use and redistribute if publishing a demo. The model and source footage are not bundled. Scene names and filenames can be changed in `config.py`.

### 4. Launch

```powershell
python main.py
```

Show your right hand, pinch your thumb and index finger and press `M`. Spread them comfortably and press `N`. Once calibration succeeds, move your fingers to control time. Use the left-hand commands to switch modes and scenes.

## Engineering behind ChronoVision

**Distance normalization:** fingertip distance divided by wrist-to-middle-finger-base distance reduces sensitivity to changes in hand size in the camera image.

**3D joint angles:** the dot product of adjacent bone vectors estimates finger extension, with a 145° threshold used to classify extended fingers.

**Exponential moving average:** `smoothed = 0.15 × raw + 0.85 × previous` reduces tracking jitter. A two-frame deadband further stabilizes position control.

**Velocity integration:** `frame_position += speed × video_fps × delta_time` converts signed playback speed into fractional frame movement. The update is bounded to the available timeline.

**Frame caching:** decoded frames are preloaded for direct access during forward and reverse playback. Time-based crossfades blend scenes without a blocking transition loop.

## Project structure

```text
ChronoVision/
├── main.py                 # Application loop and calibration
├── config.py               # Configurable parameters
├── core/
│   ├── hand_tracker.py
│   ├── gesture_recognition.py
│   ├── time_controller.py
│   └── scene_manager.py
├── effects/
│   └── distortion.py
├── interface/
│   └── hud.py
├── experiments/            # Available historical implementations
├── tests/
│   └── test_core.py
├── demo/
├── videos/
├── requirements.txt
└── README.md
```

## Development journey

| Phase | Experiments | Milestone |
|---|---|---|
| Foundations | 01–05 | Webcam capture, filters, landmarks and normalized distance |
| Temporal control | 06–11 | Video frame access, timeline mapping, smoothing and calibration |
| Gesture interaction | 12–16 | Gesture classification, 3D angles, time lock, velocity and two hands |
| Cinematic experience | 17–19 | Scene switching, crossfades, effects, HUD and quality improvements |
| Integration | 20 | Modular architecture, configuration and tests |

The `experiments/` directory contains available historical scripts, not necessarily every experiment. Some require their original file paths.

## Performance and limitations

| Setting | Default |
|---|---|
| Decoded frame resolution | 960 × 540 |
| Frame cache budget | 5 GiB |
| Crossfade duration | 300 ms |
| Maximum velocity | ±3× |
| Command hold | 0.5 seconds |

All scenes are decoded at startup. The cache budget excludes other allocations; shorten footage or reduce resolution if memory is tight. The HUD is fixed at 960 × 540. Tracking quality depends on lighting, visibility and hand orientation. Audio playback is not implemented.

## Testing

```powershell
python -m unittest discover -s tests
```

The included tests cover core logic and synthetic rendering. The developer has also reported successful local interactive testing on Windows. Other hardware and environments may behave differently.

## Future directions

- Memory-efficient high-resolution frame caching
- More robust gesture recognition and calibration
- Additional scenes and visual effects
- Optional audio synchronization

## 📄 License

ChronoVision is licensed under the MIT License.

You are free to use, modify, and distribute this project's
source code in accordance with the license terms.

See the [LICENSE](LICENSE) file for details.

Third-party models and video footage are subject to
their respective licenses.
---

<div align="center">

**Built by [Deepakeyyy](https://github.com/Deepakeyyy)**

From a webcam experiment to an interactive temporal control system.

</div>
