"""End-to-end verification tests for the CRISP-ML Lao Sign Language pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ml.collect_from_images import build_seed_dataset
from ml.prepare_data import prepare_dataset
from ml.train_and_evaluate import train_and_evaluate
from src.features import FEATURE_DIM, augment_sample_features, build_feature_vector
from src.recognizer import MediaPipeGestureRecognizer

MODEL_DIR = Path("models/mediapipe-gesture-recognizer")


def test_feature_vector_layout_and_normalization() -> None:
    emb = np.arange(128, dtype=np.float32) * 0.01
    world = np.tile(np.array([[1.0, 2.0, 3.0]], dtype=np.float32), (21, 1))
    world[12] = [1.0, 4.0, 3.0]  # distance 2.0 from wrist (furthest landmark)

    feat = build_feature_vector(emb, world, 0.95)
    assert feat.shape == (FEATURE_DIM,)
    assert feat.dtype == np.float32
    assert np.allclose(feat[:128], emb)
    # Wrist maps to (0, 0, 0)
    assert np.allclose(feat[128:131], [0.0, 0.0, 0.0], atol=1e-5)
    # Furthest point has unit norm
    lm12 = feat[128 + 12 * 3 : 128 + 13 * 3]
    assert abs(float(np.linalg.norm(lm12)) - 1.0) < 1e-4
    assert abs(float(feat[191]) - 0.95) < 1e-6


def test_augmentation_preserves_shape_and_flips_handedness() -> None:
    rng = np.random.default_rng(7)
    emb = rng.normal(size=128).astype(np.float32)
    world = rng.normal(size=(21, 3)).astype(np.float32)

    aug_same = augment_sample_features(emb, world, 0.9, rng, mirror=False)
    aug_mirror = augment_sample_features(emb, world, 0.9, rng, mirror=True)

    assert aug_same.shape == (FEATURE_DIM,)
    assert aug_mirror.shape == (FEATURE_DIM,)
    assert np.all(np.isfinite(aug_same))
    assert np.all(np.isfinite(aug_mirror))
    assert abs(float(aug_same[191]) - 0.9) < 1e-6
    assert abs(float(aug_mirror[191]) - 0.1) < 1e-6


def test_full_crisp_ml_pipeline_and_custom_onnx_inference(tmp_path: Path) -> None:
    if not (MODEL_DIR / "onnx").is_dir():
        pytest.skip("Cloned MediaPipe ONNX models missing; run `make clone-model`.")

    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    artifacts_dir = tmp_path / "artifacts"
    reports_dir = tmp_path / "reports"

    # Phase 2: Seed collection
    seed_payload = build_seed_dataset(
        raw_dir / "seed_dataset.json", samples_per_class=16, model_dir=MODEL_DIR
    )
    assert seed_payload["total_samples"] == 80

    # Phase 3: Prepare, split, augment
    prep = prepare_dataset(
        raw_dir, processed_dir, test_size=0.25, augment_factor=2, seed=42
    )
    assert prep["num_classes"] == 5
    assert prep["train_raw_samples"] == 60
    assert prep["train_augmented_samples"] == 180
    assert prep["test_samples"] == 20

    # Phases 4-5: Train 4 models, CV, hold-out eval, charts, ONNX export
    report = train_and_evaluate(
        processed_dir,
        artifacts_dir,
        reports_dir,
        cv_folds=3,
        cv_augment_factor=1,
        seed=42,
    )
    assert len(report["models"]) == 4
    assert report["models"]["MLP Neural Net"]["test"]["accuracy"] >= 0.9
    assert report["onnx_export"]["max_parity_diff"] < 1e-4
    assert (artifacts_dir / "lsl_classifier.onnx").is_file()
    assert (artifacts_dir / "metadata.json").is_file()
    assert (reports_dir / "model_comparison.png").is_file()
    assert (reports_dir / "confusion_matrix.png").is_file()
    assert (reports_dir / "training_curves.png").is_file()

    # Phase 6: Run exported custom ONNX classifier inside MediaPipeGestureRecognizer
    rec = MediaPipeGestureRecognizer(model_dir=MODEL_DIR, custom_model_dir=artifacts_dir)
    _, hands = rec.recognize_file(MODEL_DIR / "test" / "victory.ppm")
    assert len(hands) >= 1
    assert hands[0].gesture == "lsl_v_victory"
    assert hands[0].gesture_score > 0.8
