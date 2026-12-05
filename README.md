# ChronoVision v1.0

A webcam-driven temporal manipulation system using Python, OpenCV and MediaPipe. Control video position and playback speed with your hands, switch scenes seamlessly, and apply real-time visual effects.

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -OutFile "hand_landmarker.task"
python main.py
```

Before running, place your own `birds.mp4`, `sky.mp4`, `orange.mp4`, and `flower.mp4` in `videos/`. Use footage you have permission to publish. The model and footage are not bundled. Developed on Windows with Python 3.13.6 and MediaPipe 1.2.3; other environments are unverified.

## Controls

Calibrate with the right hand: pinch and press M, spread and press N. Right hand controls position or signed velocity. Left hand commands require a 0.5-second hold: fist locks, open palm unlocks, peace switches mode, pointing advances scene, rock returns to previous scene. Release/change gesture between scene commands. E toggles effects, H toggles HUD, R resets calibration, Q quits.

## Performance

Default 960 × 540 decoded frames, 5 GiB cache budget, 300 ms crossfade. Startup decodes all scenes. Cache budget excludes other allocations; lower it or shorten footage if memory is tight. Settings live in `config.py`. HUD is fixed at 960 × 540. No audio playback.

## Structure

`main.py` orchestrates capture, calibration and commands; `core/` contains scene loading, tracking setup, gesture recognition and temporal updates; `effects/` and `interface/` handle rendering. Historical scripts are optional and may require their original paths.

## Tests

`python -m unittest discover -s tests` checks pure logic and synthetic rendering. Live camera and video tests are required before publishing.

## License

No license selected yet. Choose one before public release.
