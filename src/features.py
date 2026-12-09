"""CRISP-ML Phase 3: Unified feature construction and 3D landmark augmentation.

Feature layout (192 float32 values — matched 1-to-1 in `docs/recognizer.js`):
  - [0:128]   128-d MediaPipe `gesture_embedder` pose embedding
  - [128:191] 63-d wrist-centered, scale-normalized 3D `world_landmarks` (21 x [x, y, z])
  - [191]     1-d handedness score (0.0 = Left, 1.0 = Right)

Using normalized 3D hand geometry + pretrained pose embeddings makes the
classifier invariant to background, clothing, skin tone, and lighting—directly
addressing the single-signer/background generalization gap reported in RGB-based
Lao Sign Language studies.
"""

from __future__ import annotations

import math

import numpy as np

EMBEDDING_DIM = 128
WORLD_LM_DIM = 21 * 3
FEATURE_DIM = EMBEDDING_DIM + WORLD_LM_DIM + 1  # 192


def normalize_world_landmarks(world_landmarks: np.ndarray) -> np.ndarray:
    """Translate origin to wrist (landmark 0) and scale by max 3D palm/finger span.

    Args:
        world_landmarks: Array of shape (21, 3) or (63,) in world meters.

    Returns:
        Flattened float32 array of shape (63,).
    """
    pts = np.asarray(world_landmarks, dtype=np.float32).reshape(21, 3)
    centered = pts - pts[0:1, :]
    scale = float(np.max(np.linalg.norm(centered, axis=1))) + 1e-5
    return (centered / scale).reshape(-1).astype(np.float32)


def build_feature_vector(
    embedding: np.ndarray,
    world_landmarks: np.ndarray,
    handedness_right: float,
) -> np.ndarray:
    """Build the canonical 192-d float32 feature vector for training and ONNX inference."""
    emb = np.asarray(embedding, dtype=np.float32).reshape(EMBEDDING_DIM)
    norm_world = normalize_world_landmarks(world_landmarks)
    hand_flag = np.array([float(handedness_right)], dtype=np.float32)
    return np.concatenate([emb, norm_world, hand_flag], axis=0).astype(np.float32)


def augment_sample_features(
    embedding: np.ndarray,
    world_landmarks: np.ndarray,
    handedness_right: float,
    rng: np.random.Generator,
    *,
    mirror: bool = False,
    max_angle_deg: float = 12.0,
    scale_jitter: float = 0.08,
    noise_std: float = 0.012,
    embedding_noise_std: float = 0.025,
) -> np.ndarray:
    """Generate one augmented 192-d feature vector from a raw sample.

    Applies physically valid 3D hand-pose perturbations (optional horizontal mirror
    for left/right-handed signers, small 3D Euler rotations within +/-12 deg,
    scale jitter, and coordinate noise) plus light Gaussian regularization on the
    pretrained 128-d embedding.
    """
    pts = np.asarray(world_landmarks, dtype=np.float32).reshape(21, 3).copy()
    emb = np.asarray(embedding, dtype=np.float32).reshape(EMBEDDING_DIM).copy()
    hand_val = float(handedness_right)

    # 1. Optional horizontal mirroring (simulates opposite hand / camera flip)
    if mirror:
        pts[:, 0] = -pts[:, 0]
        hand_val = 1.0 - hand_val

    # 2. Small random 3D rotation (roll / pitch / yaw within +/- max_angle_deg)
    ax, ay, az = rng.uniform(-max_angle_deg, max_angle_deg, size=3) * (math.pi / 180.0)
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)

    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    rot = rz @ ry @ rx

    centered = pts - pts[0:1, :]
    rotated = centered @ rot.T

    # 3. Mild anisotropic scale jitter + Gaussian keypoint noise
    scales = rng.uniform(1.0 - scale_jitter, 1.0 + scale_jitter, size=(1, 3)).astype(np.float32)
    perturbed = rotated * scales + rng.normal(0.0, noise_std * float(np.max(np.abs(rotated)) + 1e-4), size=rotated.shape).astype(np.float32)

    # 4. Light embedding perturbation to prevent memorization on small signer pools
    emb_scale = float(np.std(emb)) + 1e-4
    emb_aug = emb + rng.normal(0.0, embedding_noise_std * emb_scale, size=emb.shape).astype(np.float32)

    return build_feature_vector(emb_aug, perturbed, hand_val)
