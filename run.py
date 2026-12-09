#!/usr/bin/env python3
"""CLI runner for anira-project/mediapipe-gesture-recognizer."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from src.recognizer import MediaPipeGestureRecognizer
from src.visualize import save_annotated

IMAGE_EXTENSIONS = {".ppm", ".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def collect_images(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    if target.is_dir():
        return sorted(
            p for p in target.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
    raise FileNotFoundError(f"Input path does not exist: {target}")


def run_webcam(recognizer: MediaPipeGestureRecognizer, camera_index: int) -> int:
    try:
        import cv2
        import numpy as np
    except ImportError:
        print(
            "Webcam mode requires opencv-python (`pip install opencv-python`).",
            file=sys.stderr,
        )
        return 1

    from src.visualize import annotate_image

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"Could not open camera index {camera_index}.", file=sys.stderr)
        return 1

    print("Running live hand gesture recognition. Press 'q' to quit.")
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            t0 = time.perf_counter()
            hands = recognizer.recognize(rgb)
            dt_ms = (time.perf_counter() - t0) * 1000.0

            annotated_rgb = np.asarray(annotate_image(rgb, hands))
            annotated_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
            cv2.putText(
                annotated_bgr,
                f"{dt_ms:.1f} ms | hands: {len(hands)}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 229, 168),
                2,
            )
            cv2.imshow("MediaPipe Gesture Recognizer (anira ONNX)", annotated_bgr)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run MediaPipe Gesture Recognizer (anira-project ONNX models) on images or webcam."
    )
    parser.add_argument(
        "input",
        nargs="?",
        default="models/mediapipe-gesture-recognizer/test",
        help="Image file or directory of images (default: bundled model test images).",
    )
    parser.add_argument(
        "--model-dir",
        default="models/mediapipe-gesture-recognizer",
        help="Path to cloned anira-project/mediapipe-gesture-recognizer directory.",
    )
    parser.add_argument(
        "--custom-model",
        default=None,
        help="Optional directory containing custom-trained lsl_classifier.onnx and metadata.json.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory to write annotated output PNGs (pass empty string to disable).",
    )
    parser.add_argument("--max-hands", type=int, default=4, help="Maximum hands to detect.")
    parser.add_argument(
        "--min-detection-confidence",
        type=float,
        default=0.5,
        help="Minimum palm detection confidence threshold.",
    )
    parser.add_argument(
        "--min-presence-confidence",
        type=float,
        default=0.5,
        help="Minimum hand landmark presence threshold.",
    )
    parser.add_argument(
        "--min-gesture-confidence",
        type=float,
        default=0.5,
        help="Minimum gesture classification score threshold.",
    )
    parser.add_argument("--json", action="store_true", help="Print results as JSON.")
    parser.add_argument("--webcam", action="store_true", help="Run live webcam inference.")
    parser.add_argument("--camera-index", type=int, default=0, help="Camera index for --webcam.")
    args = parser.parse_args()

    t_load = time.perf_counter()
    recognizer = MediaPipeGestureRecognizer(
        model_dir=args.model_dir,
        custom_model_dir=args.custom_model,
        max_hands=args.max_hands,
        min_detection_confidence=args.min_detection_confidence,
        min_presence_confidence=args.min_presence_confidence,
        min_gesture_confidence=args.min_gesture_confidence,
    )
    load_ms = (time.perf_counter() - t_load) * 1000.0

    if args.webcam:
        return run_webcam(recognizer, args.camera_index)

    images = collect_images(Path(args.input))
    if not images:
        print(f"No supported images found in {args.input}", file=sys.stderr)
        return 1

    output_dir = Path(args.output_dir) if args.output_dir else None
    all_records: list[dict] = []

    if not args.json:
        print(f"Loaded 4 ONNX models from {args.model_dir}/onnx in {load_ms:.1f} ms")
        print("-" * 78)

    for img_path in images:
        t0 = time.perf_counter()
        rgb, hands = recognizer.recognize_file(img_path)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        saved_path = None
        if output_dir is not None:
            saved_path = save_annotated(rgb, hands, output_dir / f"{img_path.stem}_annotated.png")

        record = {
            "image": str(img_path),
            "width": int(rgb.shape[1]),
            "height": int(rgb.shape[0]),
            "inference_ms": round(elapsed_ms, 2),
            "hands_detected": len(hands),
            "hands": [h.to_dict() for h in hands],
            "annotated_output": str(saved_path) if saved_path else None,
        }
        all_records.append(record)

        if not args.json:
            print(
                f"{img_path.name:20s} ({rgb.shape[1]}x{rgb.shape[0]}) | "
                f"{elapsed_ms:5.1f} ms | hands: {len(hands)}"
            )
            for idx, h in enumerate(hands):
                print(
                    f"  [Hand {idx}] gesture={h.gesture:<12s} score={h.gesture_score:.3f} "
                    f"handedness={h.handedness:<5s} ({h.handedness_right_score:.3f}) "
                    f"presence={h.presence:.3f} wrist=({h.landmarks[0, 0]:.3f}, {h.landmarks[0, 1]:.3f})"
                )
            if saved_path:
                print(f"  -> saved {saved_path}")

    if args.json:
        print(json.dumps(all_records, indent=2))
    else:
        print("-" * 78)
        print(f"Processed {len(images)} image(s) successfully.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
