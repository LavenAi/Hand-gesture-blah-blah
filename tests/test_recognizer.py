"""Ground-truth verification tests against anira-project/mediapipe-gesture-recognizer test images."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.recognizer import MediaPipeGestureRecognizer

MODEL_DIR = Path("models/mediapipe-gesture-recognizer")
TEST_IMAGES_DIR = MODEL_DIR / "test"

# Reference gestures and normalized wrist coordinates from MediaPipe GestureRecognizer
# (matching anira-project/models/models/handtracking/test/test_HandTracker.cpp)
SINGLE_HAND_CASES = [
    ("thumb_up.ppm", "Thumb_Up", 0.639, 0.671),
    ("victory.ppm", "Victory", 0.516, 0.804),
    ("fist.ppm", "Closed_Fist", 0.477, 0.661),
    ("pointing_up.ppm", "Pointing_Up", 0.479, 0.743),
]
WRIST_TOLERANCE = 0.03


@pytest.fixture(scope="module")
def recognizer() -> MediaPipeGestureRecognizer:
    if not (MODEL_DIR / "onnx").is_dir():
        pytest.skip("Cloned model weights missing; run `make clone-model`.")
    return MediaPipeGestureRecognizer(model_dir=MODEL_DIR)


@pytest.mark.parametrize("filename,expected_gesture,wrist_x,wrist_y", SINGLE_HAND_CASES)
def test_single_hand_gestures(
    recognizer: MediaPipeGestureRecognizer,
    filename: str,
    expected_gesture: str,
    wrist_x: float,
    wrist_y: float,
) -> None:
    _, hands = recognizer.recognize_file(TEST_IMAGES_DIR / filename)
    assert len(hands) >= 1, f"Expected at least 1 hand in {filename}"
    hand = hands[0]
    assert hand.presence > 0.5
    assert hand.gesture == expected_gesture
    assert hand.gesture_score >= 0.5
    assert hand.handedness == "Right"
    assert abs(float(hand.landmarks[0, 0]) - wrist_x) < WRIST_TOLERANCE
    assert abs(float(hand.landmarks[0, 1]) - wrist_y) < WRIST_TOLERANCE


def test_two_hands_detected(recognizer: MediaPipeGestureRecognizer) -> None:
    _, hands = recognizer.recognize_file(TEST_IMAGES_DIR / "right_hands.ppm")
    assert len(hands) == 2


def test_empty_frame_has_no_hands(recognizer: MediaPipeGestureRecognizer) -> None:
    blank = np.full((480, 640, 3), 40, dtype=np.uint8)
    hands = recognizer.recognize(blank)
    assert len(hands) == 0
