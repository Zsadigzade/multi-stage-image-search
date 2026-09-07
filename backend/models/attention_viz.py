import base64
import hashlib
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

RENDER_VERSION = 7

# Saliency is a magnitude, so its colours have to run in one direction. JET is a
# rainbow: its lightness rises to cyan, falls to red, and it puts a blue-green ring
# around every peak that reads as an artefact of the drawing rather than as part of
# the map. INFERNO rises in lightness the whole way, so brighter is always more.
COLORMAP = cv2.COLORMAP_INFERNO

OUTSIDE_CROP_DIM = 0.45

TOP_PATCHES = 3

MIN_CONCENTRATION = 1.5

# Paint only what stands out from the map's own bulk. A saliency map's zero is not
# a meaningful floor -- CLIP's is not centred at all and DINOv2's is centred by
# construction -- so scaling from zero to the maximum paints every patch that is
# merely above average.
#
# The floor is the map's own 92.5th percentile, not a multiple of its standard
# deviation. Sigma describes a map's shape and the two families have very different
# shapes: CLIP's gradient x activation reaches about 5 sigma, DINOv2's patch
# similarity often only 1.5, so one sigma rule left DINOv2 a sliver of dynamic range
# above the floor and 1.7% of its maps painted under 2% of the crop while the gate had
# already judged them to localise. A share is the quantity that was wanted all along:
# the sigma rule painted a mean 6.9% and 7.9% of the crop over the two 1200-map
# benchmark populations, so 7.5% preserves the ink and removes the collapse.
# reports/metrics/runs/display-floor.json
DISPLAY_SHARE = 0.075


def geometry_for(model_name: str) -> Geometry:
    if model_name in GEOMETRIES:
        return GEOMETRIES[model_name]
    if "dinov2" in model_name:
        return GEOMETRIES["dinov2"]
    return DEFAULT_GEOMETRY


def concentration(attention_weights: np.ndarray) -> float:
    """How many times more of the map's mass the hottest patches hold than a flat map
    of the same grid would give them.

    The baseline is the whole grid, not the positive part of it. Measuring the share
    against the count of positive patches makes the statistic 1.00 -- a flat map's
    score -- whenever three or fewer patches are positive, so the sharpest map a grid
    can hold was scored identically to one carrying no information at all, and refused.
    """
    weights = np.clip(np.asarray(attention_weights, dtype=float).flatten(), 0.0, None)
    total = weights.sum()
    if weights.size == 0 or total <= 0:
        return 0.0

    top = min(TOP_PATCHES, weights.size)
    share = float(np.sort(weights)[-top:].sum() / total)
    return share / (top / weights.size)


def is_informative(
    attention_weights: np.ndarray, min_concentration: float = MIN_CONCENTRATION
) -> bool:
    return concentration(attention_weights) >= min_concentration


def display_scale(weights: np.ndarray, share: float = DISPLAY_SHARE) -> np.ndarray:
    """Map a saliency map onto 0..1 for display, from its own bulk rather than zero.

    Monotone in the input, so the hottest patch stays the hottest and nothing this
    function does can move a measured localisation figure.
    """
    values = np.asarray(weights, dtype=np.float32)
    floor = float(np.quantile(values, 1.0 - share))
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
    colormap: int = COLORMAP,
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

    # Opacity follows the value. A fixed alpha paints every pixel of the crop
    # whatever the map says there, so a diffuse map came out as a wash of the
    # colormap's cold end over the whole photograph rather than a mark on one region.
    #
    # It follows the square root of it, because the colormap already darkens towards
    # its floor: a linear alpha suppressed the low end twice over and the overlay
    # visibly marked only 4.7% of the crop where the map called 8.2% salient, and
    # 3.2% against 7.8% on DINOv2's maps -- a correct map the gate had accepted, drawn
    # as nothing. Measured over 200 maps of each family against three alternatives;
    # this is the simplest arm that reaches the salient share on both.
    # reports/metrics/runs/overlay-visibility.json
    opacity = (alpha * np.sqrt(heatmap_crop))[..., None]

    blended = orig_np.astype(np.float32) * OUTSIDE_CROP_DIM
    window = orig_np[top:bottom, left:right].astype(np.float32)
    blended[top:bottom, left:right] = opacity * colored_rgb + (1.0 - opacity) * window

    result_image = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))
    if output_size is not None:
        result_image = result_image.resize(output_size, Image.LANCZOS)

    buf = io.BytesIO()
    result_image.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


# Everything whose source decides what a cached overlay looks like. `generate_heatmap`
# calls all of these, directly or through one another, and a test pins that the list
# covers every module-level function it calls -- the first version of this listed only
# three of them and left out crop_box, which is where the 92 px misregistration lived.
# A fingerprint that would not have invalidated the cache for the bug it was built for
# is not a fingerprint.
_FINGERPRINTED = (concentration, display_scale, crop_box, _fit_to_grid, generate_heatmap)


def _render_fingerprint() -> str:
    """Identify the code and constants that decide what a cached overlay looks like.

    The cache key held only inputs -- image, query, model, mtime -- so a renderer
    change shipped while every cached overlay went on serving the old drawing, with
    nothing to say which entries were which. RENDER_VERSION was added for that and
    then not bumped on the next two renderer changes, which is what a constant a human
    has to remember does. This reads the source instead, so forgetting is not possible.
    """
    parts = [
        str(RENDER_VERSION),
        str(COLORMAP),
        str(OUTSIDE_CROP_DIM),
        str(TOP_PATCHES),
        str(MIN_CONCENTRATION),
        str(DISPLAY_SHARE),
        # The geometry table itself: changing a grid or a resize changes every overlay
        # drawn for that model without changing a line of the functions below.
        repr(
            sorted((name, g.grid, g.input_size, g.resize_short) for name, g in GEOMETRIES.items())
        ),
    ]
    try:
        import inspect

        parts.extend(inspect.getsource(fn) for fn in _FINGERPRINTED)
    except (OSError, TypeError):
        logger.info("Render source is not readable; the cache key falls back to RENDER_VERSION.")

    return hashlib.sha256("".join(parts).encode()).hexdigest()[:12]


RENDER_FINGERPRINT = _render_fingerprint()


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
