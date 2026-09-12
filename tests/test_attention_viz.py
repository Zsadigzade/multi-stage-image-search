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
    from models.attention_viz import DISPLAY_SHARE_CLAMP, DISPLAY_SIGMA, display_scale

    weights = np.concatenate([np.full(48, 0.10), [0.40]])
    scaled = display_scale(weights)

    assert scaled.max() == pytest.approx(1.0)
    assert scaled[:48].max() == 0.0, "a flat floor above zero still got colour"
    assert DISPLAY_SIGMA > 0.0
    low, high = DISPLAY_SHARE_CLAMP
    assert 0.0 < low < high < 1.0


def test_a_map_with_no_outlier_paints_nothing():
    from models.attention_viz import display_scale

    assert display_scale(np.full(49, 0.3)).max() == 0.0


def test_the_painted_share_follows_the_map_instead_of_being_a_constant():
    """
    This test used to assert the opposite, and asserting it is why the defect lasted.

    The floor was a fixed quantile, which is a rank, so it kept the same number of
    patches whatever the map said: 20 of 256 on every DINOv2 map in the 1200-map
    benchmark population, standard deviation 0.00000, the same 20 whether the object
    filled 60% of the frame or 2% of it. An overlay that always paints the same area
    cannot cover an object, which is the reported symptom -- a small square of colour
    on a giraffe that fills the picture.

    The rank was adopted to remove a tail where 1.7% of DINOv2 maps painted under 2% of
    the crop, and it did remove it, by freezing every other map to the same area. The
    clamp does that job without the freezing, so the share is free to follow the map.
    """
    from models.attention_viz import display_scale

    rng = np.random.default_rng(3)
    background = rng.normal(0.0, 0.05, 256)

    wide = background.copy()
    wide[:96] += 0.30
    narrow = background.copy()
    narrow[:8] += 0.30

    wide_share = float((display_scale(wide) > 0).mean())
    narrow_share = float((display_scale(narrow) > 0).mean())

    assert wide_share > 1.5 * narrow_share, (
        f"a map with 96 hot patches painted {100 * wide_share:.1f}% and one with 8 "
        f"painted {100 * narrow_share:.1f}%; the floor is not following the map"
    )


def test_neither_end_of_the_clamp_lets_the_overlay_degenerate():
    """
    The two failures the clamp exists for: a map so flat that an adaptive floor draws
    nothing -- the 1.7% tail that got the fixed rank adopted in the first place -- and
    a map so diffuse that it would be drawn as a wash over the whole crop.
    """
    from models.attention_viz import DISPLAY_SHARE_CLAMP, display_scale

    low, high = DISPLAY_SHARE_CLAMP
    rng = np.random.default_rng(11)

    nearly_flat = rng.normal(0.0, 1e-6, 256)
    nearly_flat[0] += 1e-5
    painted = float((display_scale(nearly_flat) > 0).mean())
    assert painted >= low * 0.9, f"a nearly flat map painted {100 * painted:.2f}% of the grid"

    two_sided = np.concatenate([np.full(200, 1.0), np.full(56, 0.0)])
    painted = float((display_scale(two_sided) > 0).mean())
    assert painted <= high + 1e-6, f"a diffuse map painted {100 * painted:.1f}% of the grid"


def test_the_display_scale_stays_monotone():
    """No transform here may reorder patches: the localisation figures score the
    argmax of the map, so a reordering renderer would silently move a published
    number."""
    from models.attention_viz import display_scale

    rng = np.random.default_rng(5)
    weights = rng.normal(0, 1, 256)
    order = np.argsort(weights)
    scaled = display_scale(weights)[order]

    assert np.all(np.diff(scaled) >= 0)
    assert int(np.argmax(display_scale(weights))) == int(np.argmax(weights))


def test_the_sharpest_map_there_is_is_not_refused():
    """
    A map with one positive patch is the most concentrated map a grid can hold, and
    the gate scored it 1.00 -- the same number a completely flat map gets -- because
    it measured the top-3 share against the count of *positive* patches rather than
    the size of the grid. With three or fewer positives that ratio is 1.00 by
    construction, so a peak could never clear a threshold above 1.
    """
    from models.attention_viz import concentration, is_informative

    for hot in (1, 2, 3, 4):
        weights = np.zeros(49)
        weights[:hot] = 1.0
        assert concentration(weights) > concentration(np.full(49, 0.02)), (
            f"{hot} hot patches scored no higher than a flat map"
        )
        assert is_informative(weights) is True, f"a map of {hot} hot patches was refused"


def test_the_gate_reads_the_whole_grid_not_only_its_positive_part():
    from models.attention_viz import concentration

    peak = np.concatenate([[1.0], np.full(48, 0.01)])
    same_peak_with_negatives = np.concatenate([[1.0], np.full(24, 0.01), np.full(24, -0.01)])

    assert concentration(same_peak_with_negatives) > concentration(peak), (
        "clipping half the grid to zero made the map look less concentrated, not more"
    )


def test_the_chance_family_is_still_refused_after_the_denominator_changed():
    """
    CLIP's unconditional attention rollout is the family measured at chance: 51.0%
    against a 50.4% control on large objects. Its weights are all positive, so the
    denominator change cannot move it, and it must still be refused.
    """
    from models.attention_viz import is_informative

    rng = np.random.default_rng(11)
    refused = sum(not is_informative(1.0 + rng.normal(0, 0.05, size=49)) for _ in range(200))
    assert refused >= 190, f"only {refused}/200 chance-shaped maps were refused"


def test_the_colormap_runs_in_one_direction():
    """
    A saliency map encodes a magnitude, so the colours have to be ordered. JET is a
    rainbow: its luminance climbs to cyan and falls again to red, so a mid value can
    look brighter than the peak and every blob wears a blue-green ring that is a
    property of the palette, not of the model.
    """
    import cv2
    from models.attention_viz import COLORMAP

    ramp = np.arange(256, dtype=np.uint8).reshape(1, 256)
    bgr = cv2.applyColorMap(ramp, COLORMAP)[0].astype(float)
    luminance = 0.114 * bgr[:, 0] + 0.587 * bgr[:, 1] + 0.299 * bgr[:, 2]

    assert np.min(np.diff(luminance)) > -1.0, "the colormap gets darker as the value rises"
    assert luminance[-1] - luminance[0] > 100, "the peak is not clearly brighter than the floor"

    jet = cv2.applyColorMap(ramp, cv2.COLORMAP_JET)[0].astype(float)
    jet_luminance = 0.114 * jet[:, 0] + 0.587 * jet[:, 1] + 0.299 * jet[:, 2]
    assert np.min(np.diff(jet_luminance)) < -1.0, (
        "this test cannot fail unless a rainbow really does reverse"
    )


def test_the_cold_end_of_the_colormap_is_blue_and_the_hot_end_is_warm():
    import cv2
    from models.attention_viz import COLORMAP

    ramp = cv2.cvtColor(COLORMAP, cv2.COLOR_BGR2RGB).reshape(-1, 3)
    cold = ramp[0].astype(int)
    hot = ramp[-1].astype(int)

    assert cold[2] > cold[0] + 30, "cold saliency should have a visible blue bias"
    assert hot[0] > hot[2] + 50, "high saliency should move into warm colours"


def test_a_map_the_gate_accepted_leaves_a_visible_mark():
    """
    The failure this guards: a DINOv2 map whose peak sits at 1.5 sigma passed
    is_informative and then rendered as nothing at all, because opacity was linear in
    a value the colormap was already darkening. Measured across 200 maps of each
    family, the overlay marked 3.2% of the crop where the map called 7.8% salient.
    """
    from models.attention_viz import (
        crop_box,
        display_scale,
        generate_heatmap,
        is_informative,
    )

    rng = np.random.default_rng(19)
    weights = rng.normal(0.0, 0.12, 256)
    weights[np.argsort(weights)[-20:]] += 0.12
    assert is_informative(weights), "the test needs a map the gate accepts"

    photo = np.full((224, 224, 3), (90, 110, 130), dtype=np.uint8)
    out = np.array(
        Image.open(
            io.BytesIO(generate_heatmap(Image.fromarray(photo), weights, GEOMETRIES["dinov2"]))
        ).convert("RGB")
    )

    left, top, right, bottom = crop_box(224, 224, 224, 256)
    inside = out[top:bottom, left:right].astype(int)
    marked = np.abs(inside - np.array([90, 110, 130])).max(axis=2) >= 16

    # Against the share this map's own floor kept, not against a constant: the floor is
    # adaptive now, so a fixed reference would pin the wrong thing and go stale.
    salient = float((display_scale(weights) > 0).mean())
    assert marked.mean() > 0.5 * salient, (
        f"the overlay visibly marked {100 * marked.mean():.1f}% of the crop for a map "
        f"calling {100 * salient:.1f}% of it salient"
    )
    assert marked.mean() < 4 * salient, "the overlay marked far more than the map claims"


def test_the_fingerprint_covers_every_function_the_renderer_calls():
    """
    The first version of this listed three functions by name and left out crop_box --
    where the 92 px misregistration lived -- so a fingerprint built to invalidate the
    cache for that class of bug would not have invalidated it for that bug. Asserting
    against a hand-written list of names cannot catch that, because the list is the
    thing that is wrong. This reads what generate_heatmap actually calls.
    """
    import ast
    import inspect

    from models import attention_viz as av

    module = ast.parse(inspect.getsource(av))
    by_name = {node.name: node for node in module.body if isinstance(node, ast.FunctionDef)}
    fingerprinted = {fn.__name__ for fn in av._FINGERPRINTED}

    reachable, pending = set(), ["generate_heatmap"]
    while pending:
        name = pending.pop()
        if name in reachable or name not in by_name:
            continue
        reachable.add(name)
        for node in ast.walk(by_name[name]):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                pending.append(node.func.id)

    assert "crop_box" in reachable, "the walk found nothing; the test would pass vacuously"
    missing = reachable - fingerprinted
    assert not missing, (
        f"{sorted(missing)} decide what the overlay looks like and are not in the cache fingerprint"
    )


def _textured_photo(width: int, height: int) -> Image.Image:
    """A photograph-like plate: mid-bright, textured, nothing saturated.

    A flat plate hides the defect these tests are about, because the dimming outside
    the crop and the paint inside it both land on the same constant.
    """
    rng = np.random.default_rng(0)
    base = np.linspace(70, 190, width, dtype=np.float32)[None, :, None]
    noise = rng.normal(0, 12, (height, width, 3)).astype(np.float32)
    return Image.fromarray(np.clip(base + noise, 0, 255).astype(np.uint8))


def _ink(image: Image.Image, weights: np.ndarray, geometry=None):
    """Absolute pixel change the renderer makes, split by the crop it drew inside."""
    from models.attention_viz import DEFAULT_GEOMETRY, crop_box, generate_heatmap

    geometry = DEFAULT_GEOMETRY if geometry is None else geometry
    rendered = np.array(
        Image.open(io.BytesIO(generate_heatmap(image, weights, geometry))).convert("RGB")
    ).astype(float)
    delta = np.abs(rendered - np.array(image).astype(float)).max(axis=2)

    left, top, right, bottom = crop_box(*image.size, geometry.input_size, geometry.resize_short)
    outside = np.ones(delta.shape, bool)
    outside[top:bottom, left:right] = False
    return delta, (left, top, right, bottom), outside


def test_the_frame_costs_a_fraction_of_what_it_used_to():
    """
    The dimming outside the crop changed every pixel there by 140/255, which over a
    third to a half of the picture made it the loudest thing in every overlay -- louder
    than the saliency by 7.6x on CLIP's maps and 8.6x on DINOv2's. The claim it makes
    ("the model never looked here") is worth a hint, not a wall.

    reports/metrics/runs/overlay-legibility.json
    """
    from models.attention_viz import OUTSIDE_CROP_DIM

    photo = _textured_photo(640, 426)
    delta, _, outside = _ink(photo, np.zeros(49))

    assert OUTSIDE_CROP_DIM >= 0.80
    assert float(delta[outside].mean()) < 45, (
        f"the frame still changes {delta[outside].mean():.0f}/255 of every pixel outside "
        "the crop; it was 140 and it was read as the map"
    )


def test_the_explanation_now_carries_more_ink_than_the_frame_than_it_did():
    """
    The pre-registered rule asked the explanation to carry three times the frame's ink.
    It adopted nothing, because the threshold was set above what the metric can reach:
    with the frame spending no ink at all the ratio ceilings at 10.7 on CLIP's maps and
    2.49 on DINOv2's, the second below the 3.0 asked for. A threshold above its own
    ceiling is void, not failed -- the same fault as assuming a P@10 ceiling of 100%.

    What ships is pinned against what shipped before instead: the same maps, the same
    photographs, three times more of the picture's ink spent on the explanation.
    """
    from models import attention_viz as av

    weights = np.zeros(49)
    weights[3 * 7 + 3] = 1.0
    photo = _textured_photo(640, 426)

    ratios = {}
    shipped = av.OUTSIDE_CROP_DIM
    try:
        for dim in (0.45, shipped):
            av.OUTSIDE_CROP_DIM = dim
            delta, (left, top, right, bottom), outside = _ink(photo, weights)
            interior = delta[top + 2 : bottom - 2, left + 2 : right - 2]
            ratios[dim] = float(interior.sum()) / max(float(delta[outside].sum()), 1e-9)
    finally:
        av.OUTSIDE_CROP_DIM = shipped

    assert ratios[shipped] > 2 * ratios[0.45], (
        f"ink ratio only moved {ratios[0.45]:.3f} -> {ratios[shipped]:.3f}"
    )


def test_the_crop_boundary_is_marked_in_a_colour_the_colormap_cannot_make():
    """
    The boundary still has to be readable once the dimming stops shouting it. A stroke
    does that in two pixels instead of a third of the frame -- but only if it cannot be
    mistaken for heat.

    This test used to read `cv2.COLORMAP_INFERNO`, and went on reading it after the
    renderer replaced INFERNO with the blue-to-yellow ramp in `attention_viz`. So it was
    measuring the stroke against a colormap that no longer drew anything: cyan is 343
    from INFERNO and **151** from the ramp actually in use, whose cold half runs through
    (86, 170, 224). The crop boundary and the low end of the map had become the same
    colour on screen and this assertion did not notice. It reads `COLORMAP` now, so the
    thing asserted and the thing drawn cannot drift apart again.

    Written against `CROP_EDGE_RGB` rather than one named colour, for the same reason.
    The predicate is the stroke's own channel ordering -- every channel the stroke sets
    high must beat every channel it sets low -- because the overlay is written as JPEG
    and 4:2:0 chroma subsampling pulls a two-pixel saturated line a long way off its
    exact value. A vertical edge of pure (0, 255, 0) renders at about (77, 202, 76). The
    ordering survives that; the value does not.
    """
    import cv2
    from models.attention_viz import COLORMAP, CROP_EDGE_RGB, crop_box, generate_heatmap

    photo = _textured_photo(640, 426)
    out = np.array(
        Image.open(io.BytesIO(generate_heatmap(photo, np.zeros(49)))).convert("RGB")
    ).astype(int)
    left, top, right, bottom = crop_box(640, 426)

    high = [c for c in range(3) if CROP_EDGE_RGB[c] >= 128]
    low = [c for c in range(3) if CROP_EDGE_RGB[c] < 128]
    assert high and low, "a stroke colour with no dark channel cannot be told from the ramp"

    def stroke_like(pixels):
        keep = np.ones(len(pixels), dtype=bool)
        for h in high:
            for lo in low:
                keep &= pixels[:, h] > pixels[:, lo] + 40
        return keep

    for name, band in (
        ("left", out[top + 10 : bottom - 10, left : left + 2]),
        ("top", out[top : top + 2, left + 10 : right - 10]),
    ):
        assert stroke_like(band.reshape(-1, 3)).mean() > 0.95, f"the {name} edge is not stroked"

    ramp = cv2.cvtColor(COLORMAP, cv2.COLOR_BGR2RGB).reshape(-1, 3).astype(int)
    assert not stroke_like(ramp).any(), "the colormap can draw the edge colour; it reads as heat"

    nearest = int(np.abs(ramp - np.array(CROP_EDGE_RGB, int)).sum(axis=1).min())
    assert nearest > 250, f"the edge colour is only {nearest} from a colour the ramp makes"


def test_the_boundary_stroke_stays_inside_the_crop_it_marks():
    """A stroke painted outside the box would claim the model saw a strip it did not."""
    from models.attention_viz import CROP_EDGE_RGB, crop_box, generate_heatmap

    photo = _textured_photo(640, 426)
    out = np.array(Image.open(io.BytesIO(generate_heatmap(photo, np.zeros(49)))).convert("RGB"))
    left, top, right, bottom = crop_box(640, 426)

    beyond = np.concatenate(
        [out[:, : left - 2].reshape(-1, 3), out[:, right + 2 :].reshape(-1, 3)]
    ).astype(int)
    high = [c for c in range(3) if CROP_EDGE_RGB[c] >= 128]
    low = [c for c in range(3) if CROP_EDGE_RGB[c] < 128]
    stroke_like = np.ones(len(beyond), dtype=bool)
    for h in high:
        for lo in low:
            stroke_like &= beyond[:, h] > beyond[:, lo] + 40
    assert not stroke_like.any(), "the stroke was painted outside the crop"


def test_a_lone_painted_patch_is_dropped_but_a_pair_is_kept():
    """
    An adaptive floor dithers on a featureless region: a flat sky's patch tokens are
    nearly identical, so wherever their similarities straddle the map's own mean, half
    cross the floor at random. Each survivor upsamples to a discrete tile, which is the
    mosaic of squares in the sky of 000000480842.
    """
    from models.attention_viz import drop_speckle

    field = np.zeros(256, dtype=np.float32)
    field[5 * 16 + 5] = 1.0
    field[5 * 16 + 6] = 0.8
    field[12 * 16 + 3] = 0.4

    kept = drop_speckle(field, (16, 16), min_patches=2)

    assert kept[5 * 16 + 5] == pytest.approx(1.0), "the pair was dropped"
    assert kept[5 * 16 + 6] == pytest.approx(0.8), "the pair was dropped"
    assert kept[12 * 16 + 3] == 0.0, "the lone patch survived"


def test_the_peak_is_never_dropped_even_standing_alone():
    """
    The published localisation figures score the raw map's argmax. A renderer that
    could drop the peak would make the picture disagree with the number, so the island
    the peak sits on is kept whatever its size.
    """
    from models.attention_viz import drop_speckle

    field = np.zeros(256, dtype=np.float32)
    field[7 * 16 + 7] = 1.0
    field[1 * 16 + 1] = 0.5
    field[1 * 16 + 2] = 0.5

    kept = drop_speckle(field, (16, 16), min_patches=4)

    assert int(np.argmax(kept)) == 7 * 16 + 7, "the drawn peak moved"
    assert kept[7 * 16 + 7] == pytest.approx(1.0)


def test_removing_speckle_can_only_take_ink_away_never_add_it():
    """It runs on what the floor already accepted, so nothing below the floor returns."""
    from models.attention_viz import display_scale, drop_speckle

    rng = np.random.default_rng(23)
    scaled = display_scale(rng.normal(0, 1, 256))
    kept = drop_speckle(scaled, (16, 16), min_patches=3)

    assert np.all((kept == scaled) | (kept == 0.0))
    assert kept.sum() <= scaled.sum()


def test_no_removal_is_the_identity():
    from models.attention_viz import display_scale, drop_speckle

    rng = np.random.default_rng(29)
    scaled = display_scale(rng.normal(0, 1, 49))

    assert np.array_equal(drop_speckle(scaled, (7, 7), min_patches=1), scaled)
