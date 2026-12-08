"""Annotate RGB images with detected hand landmarks, ROI box, and gesture labels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .recognizer import HAND_CONNECTIONS, HandResult

HAND_COLORS: tuple[tuple[int, int, int], ...] = (
    (0, 229, 168),   # emerald/teal
    (255, 180, 50),  # amber
    (110, 175, 255), # sky blue
    (255, 110, 160), # rose
)


def annotate_image(rgb_image: np.ndarray, hands: list[HandResult]) -> Image.Image:
    """Return an annotated PIL RGB image showing hand ROIs, 21 landmarks, and gesture badges."""
    img = Image.fromarray(rgb_image, mode="RGB")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    for idx, hand in enumerate(hands):
        color = HAND_COLORS[idx % len(HAND_COLORS)]

        # Draw rotated ROI polygon
        corners = [(float(x), float(y)) for x, y in hand.roi_corners_px]
        draw.polygon(corners, outline=color, width=2)

        # Draw hand skeleton connections
        pts = hand.landmarks_px
        for a, b in HAND_CONNECTIONS:
            draw.line(
                [(float(pts[a, 0]), float(pts[a, 1])), (float(pts[b, 0]), float(pts[b, 1]))],
                fill=color,
                width=2,
            )

        # Draw 21 landmark keypoints (wrist slightly larger)
        for lm_idx, (x, y) in enumerate(pts):
            r = 4.5 if lm_idx == 0 else 3.0
            fill = (255, 70, 70) if lm_idx == 0 else (255, 255, 255)
            draw.ellipse(
                [(float(x) - r, float(y) - r), (float(x) + r, float(y) + r)],
                fill=fill,
                outline=color,
                width=1,
            )

        # Label badge near top-left of landmarks bounding box
        label = f"{hand.handedness}: {hand.gesture} ({hand.gesture_score:.2f})"
        min_x = max(4.0, float(np.min(pts[:, 0])))
        min_y = max(4.0, float(np.min(pts[:, 1])) - 22.0)
        bbox = draw.textbbox((min_x, min_y), label, font=font)
        pad = 4
        draw.rectangle(
            [(bbox[0] - pad, bbox[1] - pad), (bbox[2] + pad, bbox[3] + pad)],
            fill=(20, 24, 32),
            outline=color,
            width=1,
        )
        draw.text((min_x, min_y), label, fill=(255, 255, 255), font=font)

    return img


def save_annotated(rgb_image: np.ndarray, hands: list[HandResult], out_path: Path | str) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    annotate_image(rgb_image, hands).save(out)
    return out
