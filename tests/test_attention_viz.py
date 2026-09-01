import io

import numpy as np
import pytest
from PIL import Image

from backend.models.attention_viz import generate_heatmap, generate_heatmap_base64


@pytest.fixture
def image():
    return Image.new("RGB", (128, 96), color=(120, 140, 200))


def test_generate_heatmap_bytes(image):
    raw = generate_heatmap(image, np.random.rand(49), model_name="ViT-B/32")
    assert isinstance(raw, (bytes, bytearray))
    assert raw[:2] == b"\xff\xd8"  # JPEG magic


def test_output_matches_input_size(image):
    raw = generate_heatmap(image, np.random.rand(49), model_name="ViT-B/32")
    assert Image.open(__import__("io").BytesIO(raw)).size == image.size


def test_explicit_output_size(image):
    raw = generate_heatmap(image, np.random.rand(49), model_name="ViT-B/32", output_size=(32, 24))
    assert Image.open(__import__("io").BytesIO(raw)).size == (32, 24)


def test_vit_l14_grid(image):
    raw = generate_heatmap(image, np.random.rand(256), model_name="ViT-L/14")
    assert len(raw) > 0


def test_square_grid_is_auto_detected(image):
    """A 14x14 map on a model expecting 7x7 should be re-gridded, not truncated."""
    raw = generate_heatmap(image, np.random.rand(196), model_name="ViT-B/32")
    assert len(raw) > 0


def test_non_square_mismatch_is_padded(image):
    raw = generate_heatmap(image, np.random.rand(40), model_name="ViT-B/32")
    assert len(raw) > 0


def test_non_square_mismatch_is_trimmed(image):
    raw = generate_heatmap(image, np.random.rand(60), model_name="ViT-B/32")
    assert len(raw) > 0


def test_constant_attention_does_not_divide_by_zero(image):
    raw = generate_heatmap(image, np.full(49, 0.5), model_name="ViT-B/32")
    assert len(raw) > 0


def test_negative_values_are_normalised(image):
    """Query-conditional maps are raw cosine similarities and can be negative."""
    raw = generate_heatmap(image, np.linspace(-0.3, 0.4, 49), model_name="ViT-B/32")
    assert len(raw) > 0


def test_two_dimensional_input_is_flattened(image):
    raw = generate_heatmap(image, np.random.rand(7, 7), model_name="ViT-B/32")
    assert len(raw) > 0


def test_unknown_model_falls_back_to_default_grid(image):
    raw = generate_heatmap(image, np.random.rand(49), model_name="ViT-H/99")
    assert len(raw) > 0


def test_base64_wrapper_decodes(image):
    import base64

    b64 = generate_heatmap_base64(image, np.random.rand(49), model_name="ViT-B/32")
    assert base64.b64decode(b64)[:2] == b"\xff\xd8"


def test_alpha_changes_output(image):
    attention = np.random.rand(49)
    faint = generate_heatmap(image, attention, model_name="ViT-B/32", alpha=0.0)
    strong = generate_heatmap(image, attention, model_name="ViT-B/32", alpha=1.0)
    assert faint != strong


# ---------------------------------------------------------------------------
# Where the map is drawn
# ---------------------------------------------------------------------------
#
# CLIP preprocesses with Resize(224) on the short side then CenterCrop(224), so
# the 7x7 grid describes the centre crop and nothing else. This module used to
# stretch that grid across the whole image, which on a 640x426 photo displaced the
# rightmost patch by 92 px and painted colour over the third of the width the
# model never received. Square and portrait images were unaffected, which is why
# only some results looked wrong.


def test_the_crop_box_is_the_whole_image_when_it_is_square():
    from backend.models.attention_viz import crop_box

    assert crop_box(500, 500) == (0, 0, 500, 500)


def test_the_crop_box_drops_the_sides_of_a_landscape_image():
    from backend.models.attention_viz import crop_box

    left, top, right, bottom = crop_box(640, 426)

    assert (top, bottom) == (0, 426), "the short side is kept whole"
    assert left > 0 and right < 640, "the long side is cropped"
    # 224 of a 336-wide resize, so two thirds of the width survives.
    assert round((right - left) / 640, 3) == 0.666


def test_a_patch_lands_where_the_model_saw_it_not_where_a_stretch_would_put_it():
    from backend.models.attention_viz import patch_centre

    # Rightmost column of a 7x7 grid on the most common COCO shape.
    x, _ = patch_centre(3, 6, 7, 7, 640, 426)
    stretched = (6 + 0.5) / 7 * 640

    assert round(x) == 503
    assert round(stretched) == 594
    assert abs(x - stretched) > 90, "this gap is the bug that was fixed"


def _hot_column(rendered):
    """Centre of mass of the reddest columns of the rendered overlay.

    JET puts its strongest red on the highest weight. The peak saturates across a
    band rather than a single column, so argmax lands on whichever edge of the
    plateau comes last; the centroid of the band is the stable answer.
    """
    import numpy as np

    red = rendered[..., 0].astype(float).max(axis=0)
    hot = red >= red.max() * 0.9
    return float(np.average(np.arange(red.size)[hot]))


def test_the_hot_patch_is_drawn_where_the_model_saw_it():
    """A patch at the edge of the grid is where the two mappings disagree.

    A centre patch lands in the same place either way, so it cannot tell a
    correctly mapped overlay from a stretched one. The rightmost column of a 7x7
    grid on a 640x426 image belongs at x=503; stretching the grid over the whole
    image puts it at x=594.
    """
    import numpy as np
    from PIL import Image

    from backend.models.attention_viz import generate_heatmap, patch_centre

    weights = np.zeros(49)
    weights[3 * 7 + 6] = 1.0  # rightmost column, middle row
    image = Image.new("RGB", (640, 426), color=(10, 10, 10))

    out = np.array(Image.open(io.BytesIO(generate_heatmap(image, weights))).convert("RGB"))
    expected, _ = patch_centre(3, 6, 7, 7, 640, 426)

    assert abs(_hot_column(out) - expected) < 20
    assert abs(_hot_column(out) - (6 + 0.5) / 7 * 640) > 60, "this is the stretched position"


def test_the_overlay_paints_no_colour_outside_the_crop():
    """The side bands were never an input, so they must not look like one."""
    import numpy as np
    from PIL import Image

    from backend.models.attention_viz import crop_box, generate_heatmap

    weights = np.zeros(49)
    weights[3 * 7 + 6] = 1.0
    image = Image.new("RGB", (640, 426), color=(10, 10, 10))

    out = np.array(Image.open(io.BytesIO(generate_heatmap(image, weights))).convert("RGB"))
    _, _, right, _ = crop_box(640, 426)

    beyond = out[:, right + 2 :]
    assert int(beyond[..., 0].max()) < 40, "colour was painted where the model never looked"


def test_a_map_with_nothing_positive_is_not_informative():
    import numpy as np

    from backend.models.attention_viz import is_informative

    # This is the case that used to be min-max normalised into an inverted map:
    # the least negative patch became red and the picture looked confident.
    assert is_informative(np.full(49, -0.5)) is False
    assert is_informative(np.zeros(49)) is False


def test_a_flat_positive_map_is_not_informative_either():
    import numpy as np

    from backend.models.attention_viz import is_informative

    # Evenly spread weight points at nothing. Three patches of 49 hold 6% of the
    # mass, well under the threshold.
    assert is_informative(np.full(49, 0.02)) is False


def test_a_peaked_map_is_informative():
    import numpy as np

    from backend.models.attention_viz import is_informative

    weights = np.full(49, 0.01)
    weights[24] = 1.0

    assert is_informative(weights) is True
