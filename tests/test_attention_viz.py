import io

import numpy as np
import pytest
from models.attention_viz import (
    GEOMETRIES,
    generate_heatmap,
    generate_heatmap_base64,
    geometry_for,
)
from PIL import Image


@pytest.fixture
def image():
    return Image.new("RGB", (128, 96), color=(120, 140, 200))


def test_generate_heatmap_bytes(image):
    raw = generate_heatmap(image, np.random.rand(49))
    assert isinstance(raw, (bytes, bytearray))
    assert raw[:2] == b"\xff\xd8"


def test_output_matches_input_size(image):
    raw = generate_heatmap(image, np.random.rand(49))
    assert Image.open(__import__("io").BytesIO(raw)).size == image.size


def test_explicit_output_size(image):
    raw = generate_heatmap(image, np.random.rand(49), output_size=(32, 24))
    assert Image.open(__import__("io").BytesIO(raw)).size == (32, 24)


def test_vit_l14_grid(image):
    raw = generate_heatmap(image, np.random.rand(256), GEOMETRIES["ViT-L/14"])
    assert len(raw) > 0


def test_square_grid_is_auto_detected(image):
    raw = generate_heatmap(image, np.random.rand(196))
    assert len(raw) > 0


def test_non_square_mismatch_is_padded(image):
    raw = generate_heatmap(image, np.random.rand(40))
    assert len(raw) > 0


def test_non_square_mismatch_is_trimmed(image):
    raw = generate_heatmap(image, np.random.rand(60))
    assert len(raw) > 0


def test_constant_attention_does_not_divide_by_zero(image):
    raw = generate_heatmap(image, np.full(49, 0.5))
    assert len(raw) > 0


def test_negative_values_are_normalised(image):
    raw = generate_heatmap(image, np.linspace(-0.3, 0.4, 49))
    assert len(raw) > 0


def test_two_dimensional_input_is_flattened(image):
    raw = generate_heatmap(image, np.random.rand(7, 7))
    assert len(raw) > 0


def test_an_unknown_geometry_falls_back_to_the_default_grid(image):
    raw = generate_heatmap(image, np.random.rand(49), geometry_for("ViT-H/99"))
    assert len(raw) > 0


def test_base64_wrapper_decodes(image):
    import base64

    b64 = generate_heatmap_base64(image, np.random.rand(49))
    assert base64.b64decode(b64)[:2] == b"\xff\xd8"


def test_alpha_changes_output(image):
    """A map with a real peak. A map with no outlier now paints nothing at any
    alpha, which is the point of the display floor, so an unseeded random draw
    made this test flaky."""
    attention = np.full(49, 0.01)
    attention[24] = 1.0

    faint = generate_heatmap(image, attention, alpha=0.0)
    strong = generate_heatmap(image, attention, alpha=1.0)

    assert faint != strong


def test_the_crop_box_is_the_whole_image_when_it_is_square():
    from models.attention_viz import crop_box

    assert crop_box(500, 500) == (0, 0, 500, 500)


def test_the_crop_box_drops_the_sides_of_a_landscape_image():
    from models.attention_viz import crop_box

    left, top, right, bottom = crop_box(640, 426)

    assert (top, bottom) == (0, 426), "the short side is kept whole"
    assert left > 0 and right < 640, "the long side is cropped"
    assert round((right - left) / 640, 3) == 0.666


def test_a_wider_resize_crops_all_four_sides_not_only_the_long_one():
    """
    DINOv2 resizes the short side to 256 and then crops 224, so unlike CLIP it
    discards a border on every side and keeps nothing of a square image whole.
    Reusing CLIP's geometry for it would repeat the 92 px displacement in a new
    place, which is why crop_box takes the resize separately from the crop.
    """
    from models.attention_viz import crop_box

    left, top, right, bottom = crop_box(500, 500, 224, 256)

    assert left > 0 and top > 0, "a square image loses a border on all four sides"
    assert (right - left) == (bottom - top), "the crop is square"
    assert abs((right - left) / 500 - 224 / 256) < 0.002, "the crop keeps 224 of 256"


def test_the_clip_geometry_is_unchanged_by_the_new_argument():
    from models.attention_viz import crop_box

    assert crop_box(640, 426) == crop_box(640, 426, 224, 224)
    assert crop_box(500, 500) == (0, 0, 500, 500)


def test_a_patch_lands_where_the_model_saw_it_not_where_a_stretch_would_put_it():
    from models.attention_viz import patch_centre

    x, _ = patch_centre(3, 6, 7, 7, 640, 426)
    stretched = (6 + 0.5) / 7 * 640

    assert round(x) == 503
    assert round(stretched) == 594
    assert abs(x - stretched) > 90, "this gap is the bug that was fixed"


def _hot_column(rendered):
    import numpy as np

    red = rendered[..., 0].astype(float).max(axis=0)
    hot = red >= red.max() * 0.9
    return float(np.average(np.arange(red.size)[hot]))


def test_the_hot_patch_is_drawn_where_the_model_saw_it():
    import numpy as np
    from models.attention_viz import generate_heatmap, patch_centre
    from PIL import Image

    weights = np.zeros(49)
    weights[3 * 7 + 6] = 1.0
    image = Image.new("RGB", (640, 426), color=(10, 10, 10))

    out = np.array(Image.open(io.BytesIO(generate_heatmap(image, weights))).convert("RGB"))
    expected, _ = patch_centre(3, 6, 7, 7, 640, 426)

    assert abs(_hot_column(out) - expected) < 20
    assert abs(_hot_column(out) - (6 + 0.5) / 7 * 640) > 60, "this is the stretched position"


def test_the_overlay_paints_no_colour_outside_the_crop():
    import numpy as np
    from models.attention_viz import crop_box, generate_heatmap
    from PIL import Image

    weights = np.zeros(49)
    weights[3 * 7 + 6] = 1.0
    image = Image.new("RGB", (640, 426), color=(10, 10, 10))

    out = np.array(Image.open(io.BytesIO(generate_heatmap(image, weights))).convert("RGB"))
    _, _, right, _ = crop_box(640, 426)

    beyond = out[:, right + 2 :]
    assert int(beyond[..., 0].max()) < 40, "colour was painted where the model never looked"


def test_a_map_with_nothing_positive_is_not_informative():
    import numpy as np
    from models.attention_viz import is_informative

    assert is_informative(np.full(49, -0.5)) is False
    assert is_informative(np.zeros(49)) is False


def test_a_flat_positive_map_is_not_informative_either():
    import numpy as np
    from models.attention_viz import is_informative

    assert is_informative(np.full(49, 0.02)) is False


def test_a_peaked_map_is_informative():
    import numpy as np
    from models.attention_viz import is_informative

    weights = np.full(49, 0.01)
    weights[24] = 1.0

    assert is_informative(weights) is True


def test_a_geometry_carries_the_resize_not_only_the_grid():
    from models.attention_viz import GEOMETRIES

    clip = GEOMETRIES["ViT-B/32"]
    dino = GEOMETRIES["dinov2"]

    assert (clip.grid, clip.input_size, clip.resize_short) == ((7, 7), 224, 224)
    assert (dino.grid, dino.input_size, dino.resize_short) == ((16, 16), 224, 256)


def test_the_default_geometry_renders_exactly_what_the_old_signature_did(image):
    from models.attention_viz import GEOMETRIES, generate_heatmap

    attention = np.linspace(0.0, 1.0, 49)

    assert generate_heatmap(image, attention) == generate_heatmap(
        image, attention, GEOMETRIES["ViT-B/32"]
    )


def test_the_dinov2_overlay_is_inset_on_all_four_sides_of_a_square_image():
    from models.attention_viz import GEOMETRIES, crop_box, generate_heatmap

    weights = np.zeros(256)
    weights[8 * 16 + 8] = 1.0
    image = Image.new("RGB", (500, 500), color=(10, 10, 10))

    out = np.array(
        Image.open(io.BytesIO(generate_heatmap(image, weights, GEOMETRIES["dinov2"]))).convert(
            "RGB"
        )
    )
    left, top, right, bottom = crop_box(500, 500, 224, 256)

    assert left > 0 and top > 0, "the test is meaningless if the crop is the whole image"
    assert int(out[:, : left - 1, 0].max()) < 40, "colour was painted left of the crop"
    assert int(out[:, right + 2 :, 0].max()) < 40, "colour was painted right of the crop"
    assert int(out[: top - 1, :, 0].max()) < 40, "colour was painted above the crop"
    assert int(out[bottom + 2 :, :, 0].max()) < 40, "colour was painted below the crop"


def test_the_hot_dinov2_patch_lands_where_dinov2_saw_it_not_where_clip_would():
    from models.attention_viz import GEOMETRIES, generate_heatmap, patch_centre

    row, col = 4, 13
    weights = np.zeros(256)
    weights[row * 16 + col] = 1.0
    image = Image.new("RGB", (640, 426), color=(10, 10, 10))

    out = np.array(
        Image.open(io.BytesIO(generate_heatmap(image, weights, GEOMETRIES["dinov2"]))).convert(
            "RGB"
        )
    )
    expected, _ = patch_centre(row, col, 16, 16, 640, 426, 224, 256)
    clip_would, _ = patch_centre(row, col, 16, 16, 640, 426, 224, 224)

    assert abs(_hot_column(out) - expected) < 12
    assert abs(expected - clip_would) > 8, "the two geometries have to disagree here"
    assert abs(_hot_column(out) - clip_would) > 8, "drawn at CLIP's position, not DINOv2's"


def test_an_unknown_model_name_still_resolves_to_clips_geometry():
    from models.attention_viz import GEOMETRIES, geometry_for

    assert geometry_for("ViT-H/99") == GEOMETRIES["ViT-B/32"]
    assert geometry_for("facebook/dinov2-base") == GEOMETRIES["dinov2"]
    assert geometry_for("ViT-L/14").grid == (16, 16)


def test_a_flat_map_is_refused_at_every_grid_size():
    from models.attention_viz import is_informative

    assert is_informative(np.full(49, 0.02)) is False
    assert is_informative(np.full(196, 0.02)) is False
    assert is_informative(np.full(256, 0.02)) is False


def test_a_peaked_map_is_accepted_at_every_grid_size():
    from models.attention_viz import is_informative

    for n in (49, 196, 256):
        weights = np.full(n, 0.01)
        weights[n // 2] = 1.0
        assert is_informative(weights) is True, f"a clear peak was refused on {n} patches"


def _measured_dinov2_profile():
    """
    The shape a real DINOv2 patch-similarity map has, taken from the 1200-object run
    in reports/metrics/runs/dino-saliency-armb.json: 256 patches, about 74 positive,
    and the three hottest holding ~17.6% of the positive mass. That is 4.3x what a
    flat map of the same size would give them, so it localises - but it sits under
    an absolute 20% bar that only a 49-patch spiky map can clear.
    """
    return np.concatenate([np.full(182, -0.01), np.full(71, 0.01), np.full(3, 0.0506)])


def test_a_real_dinov2_map_is_judged_to_localise():
    from models.attention_viz import is_informative

    weights = _measured_dinov2_profile()
    positive = weights[weights > 0]
    top3_mass = np.sort(positive)[-3:].sum() / positive.sum()

    assert top3_mass < 0.20, "this test is pointless unless the old absolute bar refuses it"
    assert is_informative(weights) is True, (
        "every DINOv2 map was refused and served as a plain photo"
    )


def test_the_threshold_does_not_get_harder_as_the_grid_grows():
    from models.attention_viz import is_informative

    def peaked(n, peak=1.0, floor_mass=2.3):
        return np.concatenate([np.full(3, peak), np.full(n - 3, floor_mass / (n - 3))])

    assert is_informative(peaked(49)) is True
    assert is_informative(peaked(256)) is True

    def barely_above_flat(n):
        weights = np.full(n, 0.10)
        weights[:3] = 0.115
        return weights

    assert is_informative(barely_above_flat(49)) is False
    assert is_informative(barely_above_flat(256)) is False


def test_an_unconditional_clip_map_is_too_flat_to_draw():
    """
    Measured at 51.0% against a 50.4% random-patch control on large objects, so it
    carries no information about the query and must not be painted over the photo.
    Its concentration is 1.24x flat where a query-conditional map reaches 3.2x.
    """
    from models.attention_viz import is_informative

    rng = np.random.default_rng(7)
    weights = 1.0 + rng.normal(0, 0.05, size=49)

    assert is_informative(weights) is False


def test_a_map_only_slightly_above_flat_is_not_localised():
    from models.attention_viz import is_informative

    weights = np.full(256, 0.10)
    weights[:3] = 0.13

    assert is_informative(weights) is False, "a nearly flat map drew a confident overlay"


def test_a_cold_region_shows_the_photograph_not_a_blue_wash():
    """
    JET maps zero to solid blue, so a fixed alpha tinted every pixel of the crop
    regardless of salience -- the background of a diffuse map came out as a blue
    wash with mid-value blobs. Opacity has to follow the value.
    """
    from models.attention_viz import generate_heatmap

    weights = np.zeros(49)
    weights[24] = 1.0
    photo = Image.new("RGB", (224, 224), (200, 120, 60))

    out = np.array(Image.open(io.BytesIO(generate_heatmap(photo, weights))).convert("RGB"))
    corner = out[:20, :20].astype(int)

    assert abs(corner[..., 0].mean() - 200) < 12, "a cold corner was repainted"
    assert abs(corner[..., 2].mean() - 60) < 12, "a cold corner picked up blue"


def test_the_hot_region_is_still_painted():
    from models.attention_viz import generate_heatmap

    weights = np.zeros(49)
    weights[24] = 1.0
    photo = Image.new("RGB", (224, 224), (200, 120, 60))

    out = np.array(Image.open(io.BytesIO(generate_heatmap(photo, weights))).convert("RGB"))
    centre = out[100:124, 100:124].astype(int)

    assert centre[..., 0].mean() > corner_free_threshold(out), "the peak was not painted"


def corner_free_threshold(out):
    return out[:20, :20, 0].astype(float).mean() + 10


def test_opacity_rises_with_the_value():
    from models.attention_viz import generate_heatmap

    photo = Image.new("RGB", (224, 224), (200, 120, 60))
    faint = np.full(49, 0.02)
    faint[24] = 1.0
    strong = np.zeros(49)
    strong[24] = 1.0

    a = np.array(Image.open(io.BytesIO(generate_heatmap(photo, faint))).convert("RGB"))
    b = np.array(Image.open(io.BytesIO(generate_heatmap(photo, strong))).convert("RGB"))

    assert np.abs(a.astype(int) - b.astype(int)).mean() < 6, (
        "a near-flat floor changed the picture as much as a real signal would"
    )


def test_a_peak_on_a_noisy_floor_paints_only_the_peak():
    """
    The reported failure: a correct peak buried in a busy floor. Dividing by the
    max maps the floor into the middle of the colormap, so a sky full of patches
    slightly above average came out as green and yellow blobs while the aeroplane,
    which held the actual peak, was one small mark among them.
    """
    from models.attention_viz import generate_heatmap

    rng = np.random.default_rng(3)
    weights = np.abs(rng.normal(0, 0.02, 256))
    weights[8 * 16 + 8] = 0.25
    photo = Image.new("RGB", (224, 224), (30, 90, 160))

    from models.attention_viz import crop_box

    out = np.array(
        Image.open(io.BytesIO(generate_heatmap(photo, weights, GEOMETRIES["dinov2"]))).convert(
            "RGB"
        )
    )
    left, top, right, bottom = crop_box(224, 224, 224, 256)
    inside = out[top:bottom, left:right].astype(int)
    painted = np.abs(inside - np.array([30, 90, 160])).max(axis=2) > 25

    assert painted.mean() < 0.15, f"{100 * painted.mean():.0f}% of the crop was painted over"
    assert painted[80:120, 80:120].any(), "the peak itself was not painted"


def test_the_display_floor_is_relative_to_the_map_not_to_zero():
    from models.attention_viz import MIN_DISPLAY_SIGMA, display_scale

    weights = np.concatenate([np.full(48, 0.10), [0.40]])
    scaled = display_scale(weights)

    assert scaled.max() == pytest.approx(1.0)
    assert scaled[:48].max() == 0.0, "a flat floor above zero still got colour"
    assert MIN_DISPLAY_SIGMA > 0


def test_a_map_with_no_outlier_paints_nothing():
    from models.attention_viz import display_scale

    assert display_scale(np.full(49, 0.3)).max() == 0.0
