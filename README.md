# Hand Gesture Studio (`anira-project/mediapipe-gesture-recognizer`)

Interactive **Sign-Language Practice Coach** & **Webcam Gesture Arcade** running 100% client-side in your browser via ONNX Runtime Web, paired with a Python ONNX Runtime pipeline (foundation for the upcoming desktop companion).

Live browser app (GitHub Pages): **https://lavenai.github.io/Hand-gesture-blah-blah/**

## Modes (Browser App — `docs/`)

1. **Learn Signs (Sign-Language Practice Coach)**
   - 10-sign MVP catalog (`ASL V`, `ASL D/1`, `ASL A`, `ASL 5`, `Thumbs Up`, `ASL L`, `ASL W/3`, `ASL Y`, `ASL I Love You`, `ASL F/OK`) combining MediaPipe neural gesture classification with 3D world-landmark finger posture rules (`docs/signs.js`).
   - Live 5-finger posture checklist (`✓`/`✗` per finger), actionable correction hints, hold-steady lock, mastery progress & streaks saved in `localStorage`.
2. **Arcade Games (`docs/games.js`)**
   - **Gesture Reflex (45s Blitz)** — match target signs fast for streak multipliers (`x1`–`x4`), reaction-time stats, and persistent high scores.
   - **Rock · Paper · Scissors vs AI** — `Closed Fist` = Rock, `Open Palm` = Paper, `Victory` = Scissors, with 3-2-1 countdown and persistent W/D/L scoreboard.
3. **Sandbox (Raw Inspector & Settings)**
   - Live 8-class probability bars, multi-hand tabs, 21-point skeleton & rotated ROI overlays, threshold sliders, and WASM / WebGPU runtime toggle.

## Model Pipeline

Runs all 4 ONNX models from [`anira-project/mediapipe-gesture-recognizer`](https://huggingface.co/anira-project/mediapipe-gesture-recognizer):

1. **`hand_detector.onnx`** — SSD palm detector (`[1, 192, 192, 3]` → 2016 anchors)
2. **`hand_landmarks_detector.onnx`** — 21 3D hand landmarks, presence, handedness, world landmarks (`[1, 224, 224, 3]`)
3. **`gesture_embedder.onnx`** — 128-dim gesture embedding (also exposed for future custom-sign recording)
4. **`canned_gesture_classifier.onnx`** — 8-class classifier (`None`, `Closed_Fist`, `Open_Palm`, `Pointing_Up`, `Thumb_Down`, `Thumb_Up`, `Victory`, `ILoveYou`)

## Local Development & Python CLI

```bash
make setup   # clones Hugging Face model weights (via git-lfs) + installs Python deps
make run     # runs Python inference on bundled test images -> outputs/
make test    # verifies Python pipeline against MediaPipe/anira ground truth
make web     # serves the browser app locally on http://localhost:8000
make webcam  # live Python webcam inference (requires `pip install opencv-python`)
```
