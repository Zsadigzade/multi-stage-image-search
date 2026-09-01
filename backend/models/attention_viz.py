"""Draws the heatmap overlay.

The scores come from clip_encoder, one per image patch. Here they are turned into
a small grid, stretched up to the size of the image, coloured, and blended over
the original picture.
"""

import io
import logging

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# How many patches each model splits a 224x224 image into.
PATCH_GRID = {
    "ViT-B/32": (7, 7),  # 224/32 = 7
    "ViT-B/16": (14, 14),  # 224/16 = 14
    "ViT-L/14": (16, 16),  # 224/14 is about 16
}


# CLIP's preprocessing is Resize(short side -> 224) then CenterCrop(224).
CLIP_INPUT = 224


def crop_box(width: int, height: int, input_size: int = CLIP_INPUT) -> tuple[int, int, int, int]:
    """Which part of an image the model actually receives, in image pixels.

    Returns (left, top, right, bottom). CLIP resizes the short side to 224 and
    then centre-crops 224x224, so on a landscape image the left and right thirds
    never reach the model at all. A 640x426 image loses 33.4% of its width.

    The map produced from those 224x224 pixels describes this box and nothing
    outside it. Stretching a 7x7 grid over the full image instead -- which is what
    this module used to do -- displaces the rightmost patch of a 640x426 image by
    92 px, and paints colour over regions the model never saw.
    """
    scale = input_size / min(width, height)
    # Size of the whole image once the short side is 224.
    resized_w, resized_h = width * scale, height * scale
    # The crop takes the middle input_size pixels of the long side.
    left = (resized_w - input_size) / 2 / scale
    top = (resized_h - input_size) / 2 / scale
    return (
        int(round(left)),
        int(round(top)),
        int(round(left + input_size / scale)),
        int(round(top + input_size / scale)),
    )


def patch_centre(
    row: int,
    col: int,
    grid_h: int,
    grid_w: int,
    width: int,
    height: int,
    input_size: int = CLIP_INPUT,
) -> tuple[float, float]:
    """Where the centre of one patch lands in image pixels, through the crop.

    Used by scripts/evaluate_heatmap.py to score which patch the map picked
    against the ground-truth boxes, which are in image coordinates.
    """
    left, top, right, bottom = crop_box(width, height, input_size)
    x = left + (col + 0.5) / grid_w * (right - left)
    y = top + (row + 0.5) / grid_h * (bottom - top)
    return x, y


def generate_heatmap(
    image: Image.Image,
    attention_weights: np.ndarray,
    model_name: str = "ViT-B/32",
    alpha: float = 0.45,
    colormap: int = cv2.COLORMAP_JET,
    output_size: tuple[int, int] | None = None,
) -> bytes:
    """Draw the heatmap over the image and return it as JPEG bytes.

    attention_weights is one score per patch. model_name decides the grid shape.
    alpha is how strong the overlay is, 0 invisible and 1 fully opaque. The
    default colormap is JET, so blue is low and red is high. output_size resizes
    the result, or None keeps the original size.
    """
    grid_h, grid_w = PATCH_GRID.get(model_name, (7, 7))
    n_patches = grid_h * grid_w

    weights = attention_weights.flatten()

    # The number of scores should match the grid. If it does not, try to work the
    # grid out from the count, and pad or cut as a last resort.
    if len(weights) != n_patches:
        logger.warning(
            f"Expected {n_patches} patches ({grid_h}x{grid_w}) for {model_name} "
            f"but got {len(weights)}, trying to fix it."
        )
        sqrt_patches = int(np.sqrt(len(weights)))
        if sqrt_patches * sqrt_patches == len(weights):
            grid_h, grid_w = sqrt_patches, sqrt_patches
            logger.info(f"Using a {grid_h}x{grid_w} grid instead")
        else:
            if len(weights) < n_patches:
                weights = np.pad(weights, (0, n_patches - len(weights)), mode="edge")
            else:
                weights = weights[:n_patches]
            logger.info(f"Resized attention to {len(weights)} patches")

    # Scale the scores into 0..1 so the colours always use the full range.
    w_min, w_max = weights.min(), weights.max()
    if w_max > w_min:
        weights = (weights - w_min) / (w_max - w_min)
    else:
        weights = np.zeros_like(weights)

    # Turn the flat list of scores back into a 7x7 grid.
    heatmap_small = weights.reshape(grid_h, grid_w).astype(np.float32)

    orig_w, orig_h = image.size
    orig_np = np.array(image.convert("RGB"))

    # Stretch the small grid up to the size of the image.
    heatmap_full = cv2.resize(
        heatmap_small,
        (orig_w, orig_h),
        interpolation=cv2.INTER_CUBIC,
    )
    heatmap_full = np.clip(heatmap_full, 0.0, 1.0)

    # Colour it. OpenCV works in BGR, so convert back to RGB for PIL.
    heatmap_uint8 = (heatmap_full * 255).astype(np.uint8)
    colored = cv2.applyColorMap(heatmap_uint8, colormap)
    colored_rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)

    # Mix the two pictures: alpha of the heatmap plus the rest of the original.
    blended = alpha * colored_rgb.astype(np.float32) + (1.0 - alpha) * orig_np.astype(np.float32)
    blended = np.clip(blended, 0, 255).astype(np.uint8)

    result_image = Image.fromarray(blended)

    if output_size is not None:
        result_image = result_image.resize(output_size, Image.LANCZOS)

    buf = io.BytesIO()
    result_image.save(buf, format="JPEG", quality=88)
    buf.seek(0)
    return buf.read()


def generate_heatmap_base64(
    image: Image.Image,
    attention_weights: np.ndarray,
    model_name: str = "ViT-B/32",
    alpha: float = 0.45,
) -> str:
    """Same as generate_heatmap but base64, so it fits in a JSON response."""
    import base64

    raw = generate_heatmap(image, attention_weights, model_name, alpha)
    return base64.b64encode(raw).decode("utf-8")
