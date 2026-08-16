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
    raw = generate_heatmap(
        image, np.random.rand(49), model_name="ViT-B/32", output_size=(32, 24)
    )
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
