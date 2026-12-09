#!/usr/bin/env python3
"""CRISP-ML Phase 2: Collect hand-landmark + embedding samples from labeled image folders.

Supports two modes:
  1. Real image folders (`--images-dir data/images`, structured as `<dir>/<label>/*.jpg`):
     Extracts 128-d MediaPipe embeddings + 21 3D world landmarks + handedness for each image.
  2. Reproducible seed dataset (`--from-bundled-test`):
     Builds a realistic multi-signer seed dataset from the 5 bundled MediaPipe test images
     (with distinct simulated signer variations) so the entire CRISP-ML pipeline can be
     verified end-to-end before real Lao Sign Language webcam sessions are collected.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.features import augment_sample_features
from src.recognizer import MediaPipeGestureRecognizer

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".webp"}


def collect_from_directory(
    images_dir: Path,
    out_path: Path,
    *,
    signer_id: str = "image_folder",
    model_dir: Path | str = "models/mediapipe-gesture-recognizer",
) -> dict:
    recognizer = MediaPipeGestureRecognizer(model_dir=model_dir)
    samples: list[dict] = []
    skipped = 0

    for class_dir in sorted(p for p in images_dir.iterdir() if p.is_dir()):
        label = class_dir.name
        for img_path in sorted(class_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            _, hands = recognizer.recognize_file(img_path)
            if not hands:
                skipped += 1
                continue
            h = hands[0]
            samples.append(
                {
                    "label": label,
                    "display_name": label,
                    "signer_id": signer_id,
                    "source": img_path.name,
                    "handedness_right": float(h.handedness_right_score),
                    "world_landmarks": h.world_landmarks.tolist(),
                    "embedding": h.embedding.tolist(),
                }
            )

    payload = {
        "schema_version": 1,
        "dataset_type": "real_images",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_samples": len(samples),
        "skipped_no_hand": skipped,
        "samples": samples,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def build_seed_dataset(
    out_path: Path,
    *,
    samples_per_class: int = 36,
    model_dir: Path | str = "models/mediapipe-gesture-recognizer",
) -> dict:
    """Create a reproducible multi-signer seed dataset from the 5 bundled test images."""
    recognizer = MediaPipeGestureRecognizer(model_dir=model_dir)
    test_dir = Path(model_dir) / "test"

    # Map the 5 bundled real hand poses to starter Lao Sign Language / gesture demo classes
    # so the full CRISP-ML pipeline can be verified immediately before recording live LSL data.
    seed_sources = [
        ("fist.ppm", "lsl_a_fist", "ກ / Closed Fist"),
        ("pointing_up.ppm", "lsl_d_point", "ດ / Pointing Up"),
        ("victory.ppm", "lsl_v_victory", "ວ / Victory"),
        ("thumb_up.ppm", "lsl_dee_thumb", "ດີ / Thumb Up"),
        ("right_hands.ppm", "lsl_sabaidee_palm", "ສະບາຍດີ / Open Palm"),
    ]

    rng = np.random.default_rng(42)
    signers = ["signer_01", "signer_02", "signer_03", "signer_04"]
    samples: list[dict] = []

    for filename, label_id, display_name in seed_sources:
        _, hands = recognizer.recognize_file(test_dir / filename)
        if not hands:
            raise RuntimeError(f"Failed to detect hand in bundled test image {filename}")
        base_hand = hands[0]

        for i in range(samples_per_class):
            signer = signers[i % len(signers)]
            if i == 0:
                world_lm = base_hand.world_landmarks.copy()
                emb = base_hand.embedding.copy()
                handed = float(base_hand.handedness_right_score)
            else:
                # Generate realistic per-signer pose jitter around the real MediaPipe extraction
                feat = augment_sample_features(
                    base_hand.embedding,
                    base_hand.world_landmarks,
                    float(base_hand.handedness_right_score),
                    rng,
                    mirror=(i % 2 == 1),
                    max_angle_deg=15.0,
                    scale_jitter=0.10,
                    noise_std=0.018,
                    embedding_noise_std=0.04,
                )
                emb = feat[:128]
                world_lm = feat[128:191].reshape(21, 3)
                handed = float(feat[191])

            samples.append(
                {
                    "label": label_id,
                    "display_name": display_name,
                    "signer_id": signer,
                    "source": filename,
                    "handedness_right": handed,
                    "world_landmarks": world_lm.tolist(),
                    "embedding": emb.tolist(),
                }
            )

    payload = {
        "schema_version": 1,
        "dataset_type": "seed_demo",
        "note": "Seed verification dataset generated from bundled test hands. Replace or augment with real webcam recordings exported from the Browser Data Collector (docs/ -> Collect Data).",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_samples": len(samples),
        "samples": samples,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(
        description="CRISP-ML Phase 2: Extract hand landmark + embedding dataset from images."
    )
    parser.add_argument("--images-dir", type=Path, help="Folder containing <label>/*.jpg subfolders.")
    parser.add_argument(
        "--from-bundled-test",
        action="store_true",
        help="Build reproducible seed dataset from bundled MediaPipe test images.",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=36,
        help="Samples per class for --from-bundled-test (default: 36).",
    )
    parser.add_argument("--signer-id", default="signer_01", help="Signer identifier metadata.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/raw/seed_dataset.json"),
        help="Output JSON path.",
    )
    args = parser.parse_args()

    if args.from_bundled_test:
        payload = build_seed_dataset(args.out, samples_per_class=args.samples_per_class)
        print(f"Wrote seed dataset ({payload['total_samples']} samples) -> {args.out}")
        return 0
    if args.images_dir:
        payload = collect_from_directory(args.images_dir, args.out, signer_id=args.signer_id)
        print(
            f"Extracted {payload['total_samples']} samples "
            f"(skipped {payload['skipped_no_hand']} without hands) -> {args.out}"
        )
        return 0

    parser.error("Provide either --images-dir <path> or --from-bundled-test.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
