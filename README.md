# Hand Gesture Recognizer (`anira-project/mediapipe-gesture-recognizer`)

Runnable 4-stage hand tracking and gesture recognition project powered by the ONNX models from [`anira-project/mediapipe-gesture-recognizer`](https://huggingface.co/anira-project/mediapipe-gesture-recognizer) — includes both a **zero-install Browser Studio** (`docs/`, GitHub Pages ready) and a **Python ONNX Runtime CLI**.

## Browser Demo (Live Webcam & Image Upload)

Open **Hand Gesture Studio** directly in Chrome, Edge, or Safari (via GitHub Pages at `https://lavenai.github.io/Hand-gesture-blah-blah/` once enabled, or locally with `make web`):

- Runs all 4 ONNX models client-side via **ONNX Runtime Web** (WASM / WebGPU) — camera frames never leave your PC.
- Supports **live webcam tracking**, **drag-and-drop image upload**, and **5 instant test samples**.

## Pipeline

Runs the full MediaPipe gesture recognizer chain:

1. **`hand_detector.onnx`** — SSD palm detector (`[1, 192, 192, 3]` → 2016 anchors)
2. **`hand_landmarks_detector.onnx`** — 21 3D hand landmarks, presence, handedness, world landmarks (`[1, 224, 224, 3]`)
3. **`gesture_embedder.onnx`** — 128-dim gesture embedding from normalized landmarks + handedness
4. **`canned_gesture_classifier.onnx`** — 8-class classifier (`None`, `Closed_Fist`, `Open_Palm`, `Pointing_Up`, `Thumb_Down`, `Thumb_Up`, `Victory`, `ILoveYou`)

## Python CLI Quick Start

```bash
make setup   # clones Hugging Face model weights (via git-lfs) + installs Python deps
make run     # runs inference on bundled test images and writes annotated PNGs to outputs/
make test    # verifies accuracy against MediaPipe/anira ground truth
make web     # serves the browser app locally on http://localhost:8000
```

```bash
# Run on a specific image or directory
python3 run.py path/to/image.jpg --output-dir outputs

# JSON output
python3 run.py models/mediapipe-gesture-recognizer/test --json --output-dir ""

# Live webcam mode (requires `pip install opencv-python`)
make webcam
```
