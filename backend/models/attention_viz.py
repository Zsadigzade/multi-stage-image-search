import base64
import io
import logging

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

PATCH_GRID = {
    "ViT-B/32": (7, 7),
    "ViT-B/16": (14, 14),
    "ViT-L/14": (16, 16),
}


RENDER_VERSION = 2

CLIP_INPUT = 224

OUTSIDE_CROP_DIM = 0.45

MIN_TOP3_MASS = 0.20


def is_informative(attention_weights: np.ndarray, min_top3_mass: float = MIN_TOP3_MASS) -> bool:
    weights = np.asarray(attention_weights, dtype=float).flatten()
    positive = weights[weights > 0]
    if positive.size == 0:
        return False
    total = positive.sum()
    if total <= 0:
        return False
    return float(np.sort(positive)[-3:].sum() / total) >= min_top3_mass


def crop_box(
    width: int,
    height: int,
    input_size: int = CLIP_INPUT,
    resize_short: int | None = None,
) -> tuple[int, int, int, int]:
    resize_short = input_size if resize_short is None else resize_short
    scale = resize_short / min(width, height)
    resized_w, resized_h = width * scale, height * scale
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
    resize_short: int | None = None,
) -> tuple[float, float]:
    left, top, right, bottom = crop_box(width, height, input_size, resize_short)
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
    grid_h, grid_w = PATCH_GRID.get(model_name, (7, 7))
    n_patches = grid_h * grid_w

    weights = attention_weights.flatten()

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

    weights = np.clip(weights, 0.0, None)
    w_max = weights.max()
    weights = weights / w_max if w_max > 0 else np.zeros_like(weights)

    heatmap_small = weights.reshape(grid_h, grid_w).astype(np.float32)

    orig_w, orig_h = image.size
    orig_np = np.array(image.convert("RGB"))

    left, top, right, bottom = crop_box(orig_w, orig_h)
    crop_w, crop_h = right - left, bottom - top

    heatmap_crop = cv2.resize(
        heatmap_small,
        (crop_w, crop_h),
        interpolation=cv2.INTER_CUBIC,
    )
    heatmap_crop = np.clip(heatmap_crop, 0.0, 1.0)

    heatmap_uint8 = (heatmap_crop * 255).astype(np.uint8)
    colored = cv2.applyColorMap(heatmap_uint8, colormap)
    colored_rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)

    blended = (orig_np.astype(np.float32) * OUTSIDE_CROP_DIM).astype(np.float32)
    window = orig_np[top:bottom, left:right].astype(np.float32)
    blended[top:bottom, left:right] = (
        alpha * colored_rgb.astype(np.float32) + (1.0 - alpha) * window
    )
    blended = np.clip(blended, 0, 255).astype(np.uint8)

    result_image = Image.fromarray(blended)

    if output_size is not None:
        result_image = result_image.resize(output_size, Image.LANCZOS)

    buf = io.BytesIO()
    result_image.save(buf, format="JPEG", quality=88)
    buf.seek(0)
    return buf.read()


def image_to_base64(image: Image.Image, quality: int = 88) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def generate_heatmap_base64(
    image: Image.Image,
    attention_weights: np.ndarray,
    model_name: str = "ViT-B/32",
    alpha: float = 0.45,
) -> str:
    import base64

    raw = generate_heatmap(image, attention_weights, model_name, alpha)
    return base64.b64encode(raw).decode("utf-8")
