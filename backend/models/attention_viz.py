import base64
import io
import logging
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Geometry:
    grid: tuple[int, int]
    input_size: int = 224
    resize_short: int = 224


GEOMETRIES = {
    "ViT-B/32": Geometry((7, 7)),
    "ViT-B/16": Geometry((14, 14)),
    "ViT-L/14": Geometry((16, 16)),
    "dinov2": Geometry((16, 16), 224, 256),
}

DEFAULT_GEOMETRY = GEOMETRIES["ViT-B/32"]

RENDER_VERSION = 6

OUTSIDE_CROP_DIM = 0.45

TOP_PATCHES = 3

MIN_CONCENTRATION = 1.5

# Paint only what stands out from the map's own bulk. A saliency map's zero is not
# a meaningful floor -- CLIP's is not centred at all and DINOv2's is centred by
# construction -- so scaling from zero to the maximum paints every patch that is
# merely above average. Calibrated over 400 maps of each kind: at 1.5 sigma the two
# families paint the same share of the crop, 6.1% and 7.4%, so one rule serves both
# without a per-method constant.
MIN_DISPLAY_SIGMA = 1.5


def geometry_for(model_name: str) -> Geometry:
    if model_name in GEOMETRIES:
        return GEOMETRIES[model_name]
    if "dinov2" in model_name:
        return GEOMETRIES["dinov2"]
    return DEFAULT_GEOMETRY


def concentration(attention_weights: np.ndarray) -> float:
    weights = np.asarray(attention_weights, dtype=float).flatten()
    positive = weights[weights > 0]
    total = positive.sum()
    if positive.size == 0 or total <= 0:
        return 0.0

    top = min(TOP_PATCHES, positive.size)
    share = float(np.sort(positive)[-top:].sum() / total)
    return share / (top / positive.size)


def is_informative(
    attention_weights: np.ndarray, min_concentration: float = MIN_CONCENTRATION
) -> bool:
    return concentration(attention_weights) >= min_concentration


def display_scale(weights: np.ndarray, sigma: float = MIN_DISPLAY_SIGMA) -> np.ndarray:
    """Map a saliency map onto 0..1 for display, from its own bulk rather than zero.

    Monotone in the input, so the hottest patch stays the hottest and nothing this
    function does can move a measured localisation figure.
    """
    values = np.asarray(weights, dtype=np.float32)
    floor = float(values.mean() + sigma * values.std())
    ceiling = float(values.max())
    if ceiling <= floor:
        return np.zeros_like(values)
    return np.clip((values - floor) / (ceiling - floor), 0.0, 1.0)


def crop_box(
    width: int,
    height: int,
    input_size: int = 224,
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
    input_size: int = 224,
    resize_short: int | None = None,
) -> tuple[float, float]:
    left, top, right, bottom = crop_box(width, height, input_size, resize_short)
    x = left + (col + 0.5) / grid_w * (right - left)
    y = top + (row + 0.5) / grid_h * (bottom - top)
    return x, y


def _fit_to_grid(weights: np.ndarray, grid: tuple[int, int]) -> tuple[np.ndarray, tuple[int, int]]:
    grid_h, grid_w = grid
    expected = grid_h * grid_w
    if len(weights) == expected:
        return weights, grid

    logger.warning(
        f"Expected {expected} patches ({grid_h}x{grid_w}) but got {len(weights)}, trying to fix it."
    )
    side = int(np.sqrt(len(weights)))
    if side * side == len(weights):
        logger.info(f"Using a {side}x{side} grid instead")
        return weights, (side, side)

    if len(weights) < expected:
        weights = np.pad(weights, (0, expected - len(weights)), mode="edge")
    else:
        weights = weights[:expected]
    logger.info(f"Resized attention to {len(weights)} patches")
    return weights, grid


def generate_heatmap(
    image: Image.Image,
    attention_weights: np.ndarray,
    geometry: Geometry = DEFAULT_GEOMETRY,
    alpha: float = 0.45,
    colormap: int = cv2.COLORMAP_JET,
    output_size: tuple[int, int] | None = None,
) -> bytes:
    weights, (grid_h, grid_w) = _fit_to_grid(attention_weights.flatten(), geometry.grid)
    weights = display_scale(weights)

    orig_w, orig_h = image.size
    orig_np = np.array(image.convert("RGB"))

    left, top, right, bottom = crop_box(orig_w, orig_h, geometry.input_size, geometry.resize_short)

    heatmap_crop = cv2.resize(
        weights.reshape(grid_h, grid_w).astype(np.float32),
        (right - left, bottom - top),
        interpolation=cv2.INTER_CUBIC,
    )
    heatmap_crop = np.clip(heatmap_crop, 0.0, 1.0)
    colored = cv2.applyColorMap((heatmap_crop * 255).astype(np.uint8), colormap)
    colored_rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB).astype(np.float32)

    # Opacity follows the value. A fixed alpha paints every pixel of the crop, and
    # JET maps zero to solid blue, so a diffuse map came out as a blue wash with
    # mid-value blobs over the whole photograph rather than a mark on one region.
    opacity = (alpha * heatmap_crop)[..., None]

    blended = orig_np.astype(np.float32) * OUTSIDE_CROP_DIM
    window = orig_np[top:bottom, left:right].astype(np.float32)
    blended[top:bottom, left:right] = opacity * colored_rgb + (1.0 - opacity) * window

    result_image = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))
    if output_size is not None:
        result_image = result_image.resize(output_size, Image.LANCZOS)

    buf = io.BytesIO()
    result_image.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def image_to_base64(image: Image.Image, quality: int = 88) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def generate_heatmap_base64(
    image: Image.Image,
    attention_weights: np.ndarray,
    geometry: Geometry = DEFAULT_GEOMETRY,
    alpha: float = 0.45,
) -> str:
    return base64.b64encode(generate_heatmap(image, attention_weights, geometry, alpha)).decode(
        "utf-8"
    )
