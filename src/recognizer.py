"""4-stage ONNX Runtime pipeline for anira-project/mediapipe-gesture-recognizer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import onnxruntime as ort
from PIL import Image

from .geometry import (
    DETECTOR_INPUT_SIZE,
    LANDMARK_INPUT_SIZE,
    NUM_LANDMARKS,
    decode_palm_rois,
    generate_ssd_anchors,
    letterbox_dest_to_source,
    letterbox_geometry,
    normalize_landmarks_for_embedder,
    roi_frame_to_crop,
    sample_to_tensor_rgb,
)

GESTURE_LABELS: tuple[str, ...] = (
    "None",
    "Closed_Fist",
    "Open_Palm",
    "Pointing_Up",
    "Thumb_Down",
    "Thumb_Up",
    "Victory",
    "ILoveYou",
)

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),        # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # index
    (5, 9), (9, 10), (10, 11), (11, 12),   # middle
    (9, 13), (13, 14), (14, 15), (15, 16), # ring
    (13, 17), (17, 18), (18, 19), (19, 20),# pinky
    (0, 17),                               # palm
)


@dataclass
class HandResult:
    gesture: str
    gesture_score: float
    all_gesture_scores: dict[str, float]
    handedness: str
    handedness_right_score: float
    presence: float
    detection_score: float
    landmarks: np.ndarray        # (21, 3) normalized x, y in [0, 1], relative z
    landmarks_px: np.ndarray     # (21, 2) pixel coordinates in source image
    world_landmarks: np.ndarray  # (21, 3) 3D world coordinates in meters
    roi_corners_px: np.ndarray   # (4, 2) rotated crop corners in frame pixels
    embedding: np.ndarray        # (128,) pose embedding from gesture_embedder.onnx

    def to_dict(self) -> dict:
        return {
            "gesture": self.gesture,
            "gesture_score": round(self.gesture_score, 4),
            "handedness": self.handedness,
            "handedness_right_score": round(self.handedness_right_score, 4),
            "presence": round(self.presence, 4),
            "detection_score": round(self.detection_score, 4),
            "wrist": {
                "x": round(float(self.landmarks[0, 0]), 4),
                "y": round(float(self.landmarks[0, 1]), 4),
            },
            "all_gesture_scores": {
                k: round(v, 4) for k, v in self.all_gesture_scores.items()
            },
        }


def _classify_gesture(raw_scores: np.ndarray, min_confidence: float) -> tuple[str, float, dict[str, float]]:
    scores = raw_scores.reshape(-1).astype(np.float64)
    total = float(np.sum(scores))
    if total < 0.99 or total > 1.01:
        shifted = scores - np.max(scores)
        exps = np.exp(shifted)
        scores = exps / np.sum(exps)

    score_map = {label: float(scores[i]) for i, label in enumerate(GESTURE_LABELS)}
    best_idx = int(np.argmax(scores))
    best_score = float(scores[best_idx])
    if best_idx == 0 or best_score < min_confidence:
        return "None", best_score, score_map
    return GESTURE_LABELS[best_idx], best_score, score_map


class MediaPipeGestureRecognizer:
    """Runs the 4-model MediaPipe gesture recognition chain via ONNX Runtime.

    Stages:
        1. `hand_detector.onnx` — SSD palm detection on 192x192 letterboxed RGB
        2. `hand_landmarks_detector.onnx` — 21 landmarks, presence, handedness, world landmarks on 224x224 rotated crop
        3. `gesture_embedder.onnx` — 128-d hand pose embedding
        4. `canned_gesture_classifier.onnx` — 8-class canned gesture probabilities
    """

    def __init__(
        self,
        model_dir: Path | str = "models/mediapipe-gesture-recognizer",
        *,
        custom_model_dir: Path | str | None = None,
        max_hands: int = 4,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_gesture_confidence: float = 0.5,
        providers: Sequence[str] | None = None,
    ) -> None:
        import json

        self.model_dir = Path(model_dir)
        onnx_dir = self.model_dir / "onnx"
        if not onnx_dir.is_dir():
            raise FileNotFoundError(
                f"ONNX model directory not found at {onnx_dir}. "
                "Run `make clone-model` to clone anira-project/mediapipe-gesture-recognizer."
            )

        self.max_hands = max_hands
        self.min_detection_confidence = min_detection_confidence
        self.min_presence_confidence = min_presence_confidence
        self.min_gesture_confidence = min_gesture_confidence
        self._anchors = generate_ssd_anchors()

        active_providers = list(providers) if providers is not None else ["CPUExecutionProvider"]
        opts = ort.SessionOptions()
        opts.log_severity_level = 3

        self._detector = ort.InferenceSession(
            str(onnx_dir / "hand_detector.onnx"), sess_options=opts, providers=active_providers
        )
        self._landmarks = ort.InferenceSession(
            str(onnx_dir / "hand_landmarks_detector.onnx"),
            sess_options=opts,
            providers=active_providers,
        )
        self._embedder = ort.InferenceSession(
            str(onnx_dir / "gesture_embedder.onnx"), sess_options=opts, providers=active_providers
        )
        self._classifier = ort.InferenceSession(
            str(onnx_dir / "canned_gesture_classifier.onnx"),
            sess_options=opts,
            providers=active_providers,
        )

        self._detector_in = self._detector.get_inputs()[0].name
        self._landmarks_in = self._landmarks.get_inputs()[0].name
        self._classifier_in = self._classifier.get_inputs()[0].name

        # Optional custom trained LSL / gesture ONNX classifier (192-d feature input)
        self._custom_classifier = None
        self._custom_in = None
        self._custom_labels: tuple[str, ...] = ()
        if custom_model_dir is not None:
            cdir = Path(custom_model_dir)
            meta_path = cdir / "metadata.json"
            model_path = cdir / "lsl_classifier.onnx"
            if not meta_path.is_file() or not model_path.is_file():
                raise FileNotFoundError(
                    f"Custom model files not found in {cdir} (expected lsl_classifier.onnx and metadata.json)."
                )
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self._custom_labels = tuple(meta["labels"])
            self._custom_classifier = ort.InferenceSession(
                str(model_path), sess_options=opts, providers=active_providers
            )
            self._custom_in = self._custom_classifier.get_inputs()[0].name

    def recognize(self, rgb_image: np.ndarray) -> list[HandResult]:
        """Run full 4-stage hand detection and gesture recognition on an RGB uint8 image (H, W, 3)."""
        from .features import build_feature_vector

        if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
            raise ValueError(f"Expected RGB image with shape (H, W, 3), got {rgb_image.shape}")

        height, width, _ = rgb_image.shape
        frame_w = float(width)
        frame_h = float(height)

        # Stage 1: Palm detection
        lb = letterbox_geometry(width, height)
        det_input = sample_to_tensor_rgb(
            rgb_image, letterbox_dest_to_source(lb), DETECTOR_INPUT_SIZE
        )
        boxes, scores = self._detector.run(None, {self._detector_in: det_input})

        rois = decode_palm_rois(
            boxes=boxes,
            scores=scores,
            anchors=self._anchors,
            min_detection_confidence=self.min_detection_confidence,
            max_hands=self.max_hands,
            letterbox=lb,
        )

        side = float(LANDMARK_INPUT_SIZE)
        crop_corners = np.array(
            [[0.0, 0.0], [side, 0.0], [side, side], [0.0, side]], dtype=np.float32
        )

        results: list[HandResult] = []
        for roi, det_score in rois:
            # Stage 2: 21 Hand landmarks
            crop_to_frame = roi_frame_to_crop(roi).inverted()
            crop_input = sample_to_tensor_rgb(rgb_image, crop_to_frame, LANDMARK_INPUT_SIZE)
            raw_landmarks, raw_presence, raw_handedness, raw_world = self._landmarks.run(
                None, {self._landmarks_in: crop_input}
            )

            presence = float(raw_presence.reshape(-1)[0])
            if presence < self.min_presence_confidence:
                continue

            handedness_right = float(raw_handedness.reshape(-1)[0])
            handedness_label = "Right" if handedness_right > 0.5 else "Left"

            lm_crop = raw_landmarks.reshape(NUM_LANDMARKS, 3).astype(np.float32)
            world_lm = raw_world.reshape(NUM_LANDMARKS, 3).astype(np.float32)

            pixels = crop_to_frame.transform_points(lm_crop[:, :2])
            z_scale = roi.size / side
            z_values = lm_crop[:, 2] * z_scale

            norm_landmarks = np.empty((NUM_LANDMARKS, 3), dtype=np.float32)
            norm_landmarks[:, 0] = pixels[:, 0] / frame_w
            norm_landmarks[:, 1] = pixels[:, 1] / frame_h
            norm_landmarks[:, 2] = z_values / frame_w

            roi_corners_px = crop_to_frame.transform_points(crop_corners)

            # Stage 3: Gesture embedding
            z_to_long_side = max(frame_w, frame_h) / frame_w
            embed_hand = normalize_landmarks_for_embedder(
                pixels, z_values * z_to_long_side, rotation=0.0
            )
            embed_world = normalize_landmarks_for_embedder(
                world_lm[:, :2], world_lm[:, 2], rotation=0.0
            )
            embed_handedness = np.array([[handedness_right]], dtype=np.float32)

            (embedding,) = self._embedder.run(
                None,
                {
                    "hand": embed_hand,
                    "handedness": embed_handedness,
                    "world_hand": embed_world,
                },
            )
            emb_vec = embedding.reshape(-1).astype(np.float32)

            # Stage 4: Custom LSL ONNX classifier (if loaded) or MediaPipe canned classifier
            if self._custom_classifier is not None:
                feat = build_feature_vector(emb_vec, world_lm, handedness_right)[np.newaxis, :]
                (probs_out,) = self._custom_classifier.run(None, {self._custom_in: feat})
                probs = probs_out.reshape(-1).astype(np.float64)
                all_scores = {
                    label: float(probs[i]) for i, label in enumerate(self._custom_labels)
                }
                best_idx = int(np.argmax(probs))
                gesture_score = float(probs[best_idx])
                gesture_label = (
                    self._custom_labels[best_idx]
                    if gesture_score >= self.min_gesture_confidence
                    else "None"
                )
            else:
                (gesture_scores,) = self._classifier.run(None, {self._classifier_in: embedding})
                gesture_label, gesture_score, all_scores = _classify_gesture(
                    gesture_scores, self.min_gesture_confidence
                )

            results.append(
                HandResult(
                    gesture=gesture_label,
                    gesture_score=gesture_score,
                    all_gesture_scores=all_scores,
                    handedness=handedness_label,
                    handedness_right_score=handedness_right,
                    presence=presence,
                    detection_score=det_score,
                    landmarks=norm_landmarks,
                    landmarks_px=pixels,
                    world_landmarks=world_lm,
                    roi_corners_px=roi_corners_px,
                    embedding=emb_vec,
                )
            )

        return results

    def recognize_file(self, image_path: Path | str) -> tuple[np.ndarray, list[HandResult]]:
        """Load an image file (PPM, PNG, JPG, etc.) as RGB and run recognition."""
        with Image.open(image_path) as img:
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        return rgb, self.recognize(rgb)
