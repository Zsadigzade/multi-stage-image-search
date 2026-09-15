import base64
import hashlib
import io
import logging
from dataclasses import dataclass
from typing import Any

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

RENDER_VERSION = 9


def _build_heatmap_colormap() -> np.ndarray:
    """Build a cold-blue to warm-yellow ramp with steadily increasing luminance."""
    stops = np.array(
        [
            (8, 24, 64),
            (20, 86, 180),
            (86, 170, 224),
            (250, 214, 92),
            (255, 190, 112),
        ],
        dtype=np.float32,
    )
    positions = np.linspace(0, 255, len(stops))
    channels = [np.interp(np.arange(256), positions, stops[:, channel]) for channel in range(3)]
    rgb = np.stack(channels, axis=1).astype(np.uint8)
    return cv2.cvtColor(rgb.reshape(256, 1, 3), cv2.COLOR_RGB2BGR)


# Saliency is a magnitude, so its colours have to run in one direction. JET is a
# rainbow: its lightness rises to cyan, falls to red, and it puts a blue-green ring
# around every peak that reads as an artefact of the drawing rather than as part of
# the map. This ramp keeps that monotonic brightness while making the cold end visibly
# blue, so low-saliency regions read as cool and high-saliency regions as warm.
COLORMAP = _build_heatmap_colormap()

# The region outside the crop is not an input to the model, and saying so used to cost
# 55% of every pixel out there: over 30 val2017 images it changed by 63/255 while the
# saliency inside the crop changed by 8, across a third to a half of the frame. A hard
# bright rectangle sitting in the middle of every overlay is read as the map, which is
# what "it points at the wrong region" turned out to be -- the seventh renderer defect,
# and like six of the other seven invisible to a pointing game that scores one patch.
#
# The claim is kept and the ink is not: a gentle dim plus a two-pixel stroke on the
# boundary. Chosen by the rule pre-registered in
# reports/metrics/overlay-legibility-preregistration.md over seven arms.
# reports/metrics/runs/overlay-legibility.json
OUTSIDE_CROP_DIM = 0.85

CROP_EDGE_WIDTH = 2

# The stroke must be a colour the colormap cannot draw, or it trades one misreading for
# another. Cyan satisfied that against INFERNO -- 343 away in L1 -- and stopped
# satisfying it the moment INFERNO was replaced by the blue-to-yellow ramp above, whose
# cold half runs through (86, 170, 224). Measured against the ramp actually in use, cyan
# is 151 away and its nearest neighbour is that light blue, so the crop boundary and the
# low end of the map became the same colour on screen.
#
# Twelfth renderer defect, and the same shape as the others: a constant that was correct
# when written, justified against something that later changed underneath it.
#
# Two criteria, because the first one alone picked a worse colour than the one it
# replaced. L1 distance over the ramp entries the renderer can actually paint (index
# >= COLORMAP_FLOOR) says magenta 333, green 382, cyan 151 -- so magenta looks like the
# answer. It is not: "reads as heat" is not symmetric across channels. Magenta's red is
# 255, the same as the warm end of the ramp, so anything that locates the hot region by
# red -- which is what a reader does, and what the localisation tests do -- scores the
# crop boundary as the hottest thing in the frame. Three tests failed on exactly that.
#
# So the stroke must be far from the ramp *and* dark in red. Green is 0 in red and 382
# from anything paintable; cyan was 0 in red and only 151 away.
CROP_EDGE_RGB = (0, 255, 0)

TOP_PATCHES = 3

MIN_CONCENTRATION = 1.5

# Paint only what stands out from the map's own bulk. A saliency map's zero is not
# a meaningful floor -- CLIP's is not centred at all and DINOv2's is centred by
# construction -- so scaling from zero to the maximum paints every patch that is
# merely above average.
#
# The floor is half a standard deviation above the map's own mean, and it is adaptive
# on purpose. It replaced a fixed 92.5th percentile, which was a rank rather than a
# threshold and therefore kept the same number of patches whatever the map said: 20 of
# 256 on every DINOv2 map in the benchmark population, standard deviation 0.00000, the
# same 20 for a giraffe filling the frame and a stop sign filling 2% of it. An overlay
# that paints a constant area cannot cover an object, and a test asserted that constancy
# as the requirement, which is why it survived.
#
# The tail the percentile was introduced to fix -- 1.7% of DINOv2 maps painting under 2%
# of the crop under a bare 1.5 sigma rule -- is handled by clamping the resulting share
# into [2%, 50%] instead, so a degenerate map still gets its floor put back without
# freezing every other map to the same area. Chosen over four alternatives on Dice
# against the COCO boxes, tuning split, rule registered first: median Dice 0.19 -> 0.31
# pooled, DINOv2 object coverage 0.125 -> 0.452, and the painted share now correlates
# with the object's area at +0.33 and +0.26 where it previously could not correlate at
# all.
# reports/metrics/saliency-coverage-preregistration.md
# reports/metrics/runs/saliency-coverage.json
DISPLAY_SIGMA = 0.5

DISPLAY_SHARE_CLAMP = (0.02, 0.50)

# The smallest island of painted patches the overlay keeps. An adaptive floor covers the
# object and, on a featureless region, dithers: a flat sky's patch tokens are nearly
# identical so their similarities sit in a tight band, and wherever that band straddles
# the map's own mean, half of them cross the floor at random. Each survivor upsamples to
# a discrete tile, so the sky renders as a mosaic of squares while the animal underneath
# is drawn correctly.
#
# Expressed as a share of the grid rather than a count of patches, because a lone patch
# is 2.0% of a 7x7 crop and 0.4% of a 16x16 one -- one count would state two different
# things about two pictures. At 16x16 this removes islands below two patches; at 7x7 it
# removes nothing, because a single patch there is already larger than the threshold.
#
# Chosen by the rule pre-registered in reports/metrics/speckle-preregistration.md.
# reports/metrics/runs/speckle.json
SPECKLE_MIN_SHARE = 0.016

# How hard the overlay marks, and where the colormap starts marking in colour rather
# than in shadow. Both chosen by the rule pre-registered in
# reports/metrics/overlay-intensity-preregistration.md.
# reports/metrics/runs/overlay-intensity.json
OVERLAY_ALPHA = 0.90

COLORMAP_FLOOR = 96


def speckle_min_patches(grid: tuple[int, int], share: float = SPECKLE_MIN_SHARE) -> int:
    """The smallest island kept, in patches, for a grid of this size."""
    return max(1, int(round(share * grid[0] * grid[1])))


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


def display_scale(
    weights: np.ndarray,
    sigma: float = DISPLAY_SIGMA,
    clamp: tuple[float, float] = DISPLAY_SHARE_CLAMP,
) -> np.ndarray:
    """Map a saliency map onto 0..1 for display, from its own bulk rather than zero.

    How much gets painted follows the map: a picture whose object fills it has more
    patches above its own mean than one whose object is a speck, and the overlay is
    meant to show that difference. The clamp only catches the two ends -- a map so flat
    that nothing would be drawn, and one so diffuse that the drawing would be a wash.

    Monotone in the input, so the hottest patch stays the hottest and nothing this
    function does can move a measured localisation figure.
    """
    values = np.asarray(weights, dtype=np.float32)
    floor = float(values.mean() + sigma * values.std())

    low, high = clamp
    share = float((values > floor).mean())
    if share < low:
        floor = float(np.quantile(values, 1.0 - low))
    elif share > high:
        floor = float(np.quantile(values, 1.0 - high))

    ceiling = float(values.max())
    if ceiling <= floor:
        return np.zeros_like(values)
    return np.clip((values - floor) / (ceiling - floor), 0.0, 1.0)


def drop_speckle(
    scaled: np.ndarray,
    grid: tuple[int, int],
    min_patches: int | None = None,
) -> np.ndarray:
    """Drop painted patches that stand alone, keeping the island the peak is on.

    The peak's island is kept whatever its size, so the drawn peak cannot move away
    from the peak the published localisation figures score. Everything here happens at
    grid resolution and only to patches the floor already accepted, so nothing below
    the floor can be brought back.
    """
    if min_patches is None:
        min_patches = speckle_min_patches(grid)

    field = np.asarray(scaled, dtype=np.float32).reshape(grid)
    if min_patches <= 1 or not (field > 0).any():
        return field.reshape(-1)

    # connectivity=8 is what this has always run. It used to read `(..., 4)`, which
    # OpenCV takes as the `labels` output argument, not as connectivity, so the default of
    # 8 applied -- in this function and in scripts/measure_speckle.py, which calibrated
    # SPECKLE_MIN_SHARE. The registration says four-connected; the measurement and the
    # renderer agree with each other at eight. Found porting this to the browser.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (field > 0).astype(np.uint8), connectivity=8
    )
    keep = stats[:, cv2.CC_STAT_AREA] >= min_patches
    keep[0] = False
    keep[labels.reshape(-1)[int(np.argmax(field))]] = True

    return np.where(keep[labels], field, 0.0).astype(np.float32).reshape(-1)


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


def _draw_crop_edge(canvas: np.ndarray, box: tuple[int, int, int, int]) -> None:
    """Stroke the boundary of what the model was given, just inside it.

    Inside, because a stroke painted outside the box would claim the model saw a strip
    it did not. Skipped when the crop is the whole picture -- there is no boundary to
    mark there, and a rectangle around the entire frame states nothing.
    """
    left, top, right, bottom = box
    height, width = canvas.shape[:2]
    if (left, top, right, bottom) == (0, 0, width, height):
        return

    edge = CROP_EDGE_WIDTH
    if right - left <= 2 * edge or bottom - top <= 2 * edge:
        return

    colour = np.array(CROP_EDGE_RGB, dtype=np.float32)
    canvas[top : top + edge, left:right] = colour
    canvas[bottom - edge : bottom, left:right] = colour
    canvas[top:bottom, left : left + edge] = colour
    canvas[top:bottom, right - edge : right] = colour


def render_overlay(
    image: Image.Image,
    attention_weights: np.ndarray,
    geometry: Geometry = DEFAULT_GEOMETRY,
    alpha: float = OVERLAY_ALPHA,
    colormap: Any = COLORMAP,
    colormap_floor: int = COLORMAP_FLOOR,
) -> np.ndarray:
    """The overlay as RGB pixels, before any encoding.

    Split out of generate_heatmap so the browser's port of this function can be held to
    its exact output: a JPEG round trip would hide any difference under its own error.
    """
    weights, (grid_h, grid_w) = _fit_to_grid(attention_weights.flatten(), geometry.grid)
    weights = drop_speckle(display_scale(weights), (grid_h, grid_w))

    orig_w, orig_h = image.size
    orig_np = np.array(image.convert("RGB"))

    left, top, right, bottom = crop_box(orig_w, orig_h, geometry.input_size, geometry.resize_short)

    heatmap_crop = cv2.resize(
        weights.reshape(grid_h, grid_w).astype(np.float32),
        (right - left, bottom - top),
        interpolation=cv2.INTER_CUBIC,
    )
    heatmap_crop = np.clip(heatmap_crop, 0.0, 1.0)
    # The ramp starts at colormap_floor rather than at black. The lower range is kept
    # out of near-black so a painted patch reads as a colour instead of a shadow.
    ramp = colormap_floor + heatmap_crop * (255 - colormap_floor)
    colored = cv2.applyColorMap(ramp.astype(np.uint8), colormap)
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

    _draw_crop_edge(blended, (left, top, right, bottom))

    return np.clip(blended, 0, 255).astype(np.uint8)


def generate_heatmap(
    image: Image.Image,
    attention_weights: np.ndarray,
    geometry: Geometry = DEFAULT_GEOMETRY,
    alpha: float = OVERLAY_ALPHA,
    colormap: Any = COLORMAP,
    colormap_floor: int = COLORMAP_FLOOR,
    output_size: tuple[int, int] | None = None,
) -> bytes:
    pixels = render_overlay(image, attention_weights, geometry, alpha, colormap, colormap_floor)
    result_image = Image.fromarray(pixels)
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
_FINGERPRINTED = (
    concentration,
    display_scale,
    crop_box,
    _fit_to_grid,
    speckle_min_patches,
    drop_speckle,
    _draw_crop_edge,
    render_overlay,
    generate_heatmap,
)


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
        str(CROP_EDGE_WIDTH),
        str(CROP_EDGE_RGB),
        str(TOP_PATCHES),
        str(MIN_CONCENTRATION),
        str(DISPLAY_SIGMA),
        str(DISPLAY_SHARE_CLAMP),
        str(SPECKLE_MIN_SHARE),
        str(OVERLAY_ALPHA),
        str(COLORMAP_FLOOR),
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
    alpha: float = OVERLAY_ALPHA,
) -> str:
    return base64.b64encode(generate_heatmap(image, attention_weights, geometry, alpha)).decode(
        "utf-8"
    )
