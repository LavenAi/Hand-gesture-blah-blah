"""2D affine transforms, SSD anchors, ROI decoding, and bilinear image sampling.

Matches the geometry and pre-/post-processing defined in
`anira::models::handtracking` for `anira-project/mediapipe-gesture-recognizer`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

DETECTOR_INPUT_SIZE = 192
LANDMARK_INPUT_SIZE = 224
NUM_ANCHORS = 2016
NUM_LANDMARKS = 21
NMS_IOU_THRESHOLD = 0.3


@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    width: float
    height: float

    @property
    def center_x(self) -> float:
        return self.x + self.width * 0.5

    @property
    def center_y(self) -> float:
        return self.y + self.height * 0.5

    def contains(self, px: float, py: float) -> bool:
        return (
            self.x <= px <= self.x + self.width
            and self.y <= py <= self.y + self.height
        )


@dataclass(frozen=True)
class RegionOfInterest:
    center_x: float
    center_y: float
    size: float
    rotation: float  # radians rotating hand upright in crop

    def bounding_box(self) -> Rect:
        return Rect(
            x=self.center_x - self.size * 0.5,
            y=self.center_y - self.size * 0.5,
            width=self.size,
            height=self.size,
        )


@dataclass(frozen=True)
class LetterboxGeometry:
    side: float
    pad_x: float
    pad_y: float


@dataclass(frozen=True)
class Affine2D:
    m00: float = 1.0
    m01: float = 0.0
    m02: float = 0.0
    m10: float = 0.0
    m11: float = 1.0
    m12: float = 0.0

    @staticmethod
    def translation(dx: float, dy: float) -> Affine2D:
        return Affine2D(1.0, 0.0, dx, 0.0, 1.0, dy)

    def followed_by(self, n: Affine2D) -> Affine2D:
        return Affine2D(
            m00=n.m00 * self.m00 + n.m01 * self.m10,
            m01=n.m00 * self.m01 + n.m01 * self.m11,
            m02=n.m00 * self.m02 + n.m01 * self.m12 + n.m02,
            m10=n.m10 * self.m00 + n.m11 * self.m10,
            m11=n.m10 * self.m01 + n.m11 * self.m11,
            m12=n.m10 * self.m02 + n.m11 * self.m12 + n.m12,
        )

    def translated(self, dx: float, dy: float) -> Affine2D:
        return self.followed_by(Affine2D.translation(dx, dy))

    def rotated(self, radians: float) -> Affine2D:
        c = math.cos(radians)
        s = math.sin(radians)
        return self.followed_by(Affine2D(c, -s, 0.0, s, c, 0.0))

    def scaled(self, factor: float) -> Affine2D:
        return self.followed_by(Affine2D(factor, 0.0, 0.0, 0.0, factor, 0.0))

    def inverted(self) -> Affine2D:
        det = self.m00 * self.m11 - self.m01 * self.m10
        inv_det = (1.0 / det) if det != 0.0 else 0.0
        i00 = self.m11 * inv_det
        i01 = -self.m01 * inv_det
        i10 = -self.m10 * inv_det
        i11 = self.m00 * inv_det
        return Affine2D(
            m00=i00,
            m01=i01,
            m02=-(i00 * self.m02 + i01 * self.m12),
            m10=i10,
            m11=i11,
            m12=-(i10 * self.m02 + i11 * self.m12),
        )

    def transform_point(self, x: float, y: float) -> tuple[float, float]:
        return (
            self.m00 * x + self.m01 * y + self.m02,
            self.m10 * x + self.m11 * y + self.m12,
        )

    def transform_points(self, xy: np.ndarray) -> np.ndarray:
        """Transform array of shape (..., 2) in-place-like, returning float32 (..., 2)."""
        x = xy[..., 0]
        y = xy[..., 1]
        out_x = self.m00 * x + self.m01 * y + self.m02
        out_y = self.m10 * x + self.m11 * y + self.m12
        return np.stack([out_x, out_y], axis=-1).astype(np.float32)


def intersection_over_union(a: Rect, b: Rect) -> float:
    x1 = max(a.x, b.x)
    y1 = max(a.y, b.y)
    x2 = min(a.x + a.width, b.x + b.width)
    y2 = min(a.y + a.height, b.y + b.height)
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0
    union = a.width * a.height + b.width * b.height - inter
    return inter / union if union > 0.0 else 0.0


def rotation_from_points(
    from_pt: tuple[float, float], to_pt: tuple[float, float]
) -> float:
    """Rotation turning vector from_pt -> to_pt straight up (image y-axis down)."""
    return (math.pi * 0.5) - math.atan2(-(to_pt[1] - from_pt[1]), to_pt[0] - from_pt[0])


def shift_along_rotated_y(
    center: tuple[float, float], rotation: float, shift: float, size: float
) -> tuple[float, float]:
    return (
        center[0] - math.sin(rotation) * shift * size,
        center[1] + math.cos(rotation) * shift * size,
    )


def generate_ssd_anchors() -> np.ndarray:
    """Generate the 2016 palm detector SSD anchors (strides 8, 16, 16, 16) in [0, 1]."""
    strides = (8, 16, 16, 16)
    anchors: list[tuple[float, float]] = []
    layer = 0
    while layer < len(strides):
        last_same = layer
        anchors_per_cell = 0
        while last_same < len(strides) and strides[last_same] == strides[layer]:
            last_same += 1
            anchors_per_cell += 2
        map_size = DETECTOR_INPUT_SIZE // strides[layer]
        for y in range(map_size):
            for x in range(map_size):
                cx = (x + 0.5) / map_size
                cy = (y + 0.5) / map_size
                for _ in range(anchors_per_cell):
                    anchors.append((cx, cy))
        layer = last_same
    return np.asarray(anchors, dtype=np.float32)


def letterbox_geometry(width: int, height: int) -> LetterboxGeometry:
    w = float(width)
    h = float(height)
    side = max(w, h)
    return LetterboxGeometry(
        side=side,
        pad_x=(side - w) * 0.5,
        pad_y=(side - h) * 0.5,
    )


def letterbox_dest_to_source(geometry: LetterboxGeometry) -> Affine2D:
    return (
        Affine2D.translation(geometry.pad_x, geometry.pad_y)
        .scaled(float(DETECTOR_INPUT_SIZE) / geometry.side)
        .inverted()
    )


def roi_frame_to_crop(roi: RegionOfInterest) -> Affine2D:
    side = float(LANDMARK_INPUT_SIZE)
    return (
        Affine2D.translation(-roi.center_x, -roi.center_y)
        .rotated(-roi.rotation)
        .scaled(side / roi.size)
        .translated(side * 0.5, side * 0.5)
    )


def sample_to_tensor_rgb(
    rgb_image: np.ndarray, dest_to_source: Affine2D, dest_size: int
) -> np.ndarray:
    """Bilinearly sample an RGB uint8 HxWx3 image into [1, dest_size, dest_size, 3] float32 in [0, 1].

    Out-of-bounds pixels are zero-filled (black), matching `anira::models::handtracking`.
    """
    h, w, _ = rgb_image.shape
    coords = np.arange(dest_size, dtype=np.float32) + 0.5
    grid_x, grid_y = np.meshgrid(coords, coords)

    src_x = dest_to_source.m00 * grid_x + dest_to_source.m01 * grid_y + dest_to_source.m02 - 0.5
    src_y = dest_to_source.m10 * grid_x + dest_to_source.m11 * grid_y + dest_to_source.m12 - 0.5

    x0 = np.floor(src_x).astype(np.int32)
    y0 = np.floor(src_y).astype(np.int32)
    tx = (src_x - x0)[..., np.newaxis]
    ty = (src_y - y0)[..., np.newaxis]

    def fetch(ix: np.ndarray, iy: np.ndarray) -> np.ndarray:
        valid = (ix >= 0) & (iy >= 0) & (ix < w) & (iy < h)
        cx = np.clip(ix, 0, w - 1)
        cy = np.clip(iy, 0, h - 1)
        vals = rgb_image[cy, cx].astype(np.float32) * (1.0 / 255.0)
        vals *= valid[..., np.newaxis]
        return vals

    c00 = fetch(x0, y0)
    c10 = fetch(x0 + 1, y0)
    c01 = fetch(x0, y0 + 1)
    c11 = fetch(x0 + 1, y0 + 1)

    top = c00 + (c10 - c00) * tx
    bottom = c01 + (c11 - c01) * tx
    sampled = top + (bottom - top) * ty
    return sampled[np.newaxis, ...].astype(np.float32)


def decode_palm_rois(
    boxes: np.ndarray,
    scores: np.ndarray,
    anchors: np.ndarray,
    min_detection_confidence: float,
    max_hands: int,
    letterbox: LetterboxGeometry,
) -> list[tuple[RegionOfInterest, float]]:
    """Decode SSD palm detector outputs into rotated hand ROIs + detection scores."""
    flat_scores = scores.reshape(-1).astype(np.float32)
    flat_boxes = boxes.reshape(NUM_ANCHORS, 18).astype(np.float32)

    clamped = np.clip(flat_scores, -100.0, 100.0)
    probs = 1.0 / (1.0 + np.exp(-clamped))

    candidate_indices = np.where(probs >= min_detection_confidence)[0]
    if candidate_indices.size == 0:
        return []

    order = candidate_indices[np.argsort(-probs[candidate_indices])]
    inv_scale = 1.0 / float(DETECTOR_INPUT_SIZE)

    def to_frame(nx: float, ny: float) -> tuple[float, float]:
        return (nx * letterbox.side - letterbox.pad_x, ny * letterbox.side - letterbox.pad_y)

    kept_boxes: list[Rect] = []
    results: list[tuple[RegionOfInterest, float]] = []

    for idx in order:
        if len(results) >= max_hands:
            break
        det = flat_boxes[idx]
        ax, ay = float(anchors[idx, 0]), float(anchors[idx, 1])

        cx = float(det[0]) * inv_scale + ax
        cy = float(det[1]) * inv_scale + ay
        bw = float(det[2]) * inv_scale
        bh = float(det[3]) * inv_scale
        box = Rect(x=cx - bw * 0.5, y=cy - bh * 0.5, width=bw, height=bh)

        if any(intersection_over_union(box, k) > NMS_IOU_THRESHOLD for k in kept_boxes):
            continue

        box_center = to_frame(box.center_x, box.center_y)
        box_w = box.width * letterbox.side
        box_h = box.height * letterbox.side

        # Keypoint 0: wrist, Keypoint 2: middle finger MCP
        wrist = to_frame(float(det[4]) * inv_scale + ax, float(det[5]) * inv_scale + ay)
        middle = to_frame(float(det[8]) * inv_scale + ax, float(det[9]) * inv_scale + ay)
        rotation = rotation_from_points(wrist, middle)
        center = shift_along_rotated_y(box_center, rotation, -0.5, box_h)

        roi = RegionOfInterest(
            center_x=center[0],
            center_y=center[1],
            size=max(box_w, box_h) * 2.6,
            rotation=rotation,
        )
        kept_boxes.append(box)
        results.append((roi, float(probs[idx])))

    return results


def roi_from_landmarks(pixels: np.ndarray) -> RegionOfInterest:
    """Compute a refined ROI from 21 landmark pixel coordinates (shape [21, 2])."""
    min_x = float(np.min(pixels[:, 0]))
    max_x = float(np.max(pixels[:, 0]))
    min_y = float(np.min(pixels[:, 1]))
    max_y = float(np.max(pixels[:, 1]))
    rotation = rotation_from_points(
        (float(pixels[0, 0]), float(pixels[0, 1])),
        (float(pixels[9, 0]), float(pixels[9, 1])),
    )
    size = max(max_x - min_x, max_y - min_y) * 2.0
    center = shift_along_rotated_y(
        ((min_x + max_x) * 0.5, (min_y + max_y) * 0.5),
        rotation,
        -0.1,
        size,
    )
    return RegionOfInterest(
        center_x=center[0],
        center_y=center[1],
        size=size,
        rotation=rotation,
    )


def normalize_landmarks_for_embedder(
    points_xy: np.ndarray, z_values: np.ndarray, rotation: float = 0.0
) -> np.ndarray:
    """Normalize 21 landmarks (wrist origin, scale by max bbox side) to shape [1, 21, 3]."""
    cos_r = math.cos(rotation)
    sin_r = -math.sin(rotation)  # y-axis points down
    rx = points_xy[:, 0] * cos_r - points_xy[:, 1] * sin_r
    ry = points_xy[:, 1] * cos_r + points_xy[:, 0] * sin_r

    min_x, max_x = float(np.min(rx)), float(np.max(rx))
    min_y, max_y = float(np.min(ry)), float(np.max(ry))
    scale = max(max_x - min_x, max_y - min_y) + 1e-5

    ox, oy, oz = float(rx[0]), float(ry[0]), float(z_values[0])
    out = np.empty((1, NUM_LANDMARKS, 3), dtype=np.float32)
    out[0, :, 0] = (rx - ox) / scale
    out[0, :, 1] = (ry - oy) / scale
    out[0, :, 2] = (z_values - oz) / scale
    return out
