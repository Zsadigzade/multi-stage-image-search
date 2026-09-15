import importlib.util
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
THUMBS = ROOT / "data" / "thumbnails"

PAIRS = [
    ("000000001584", "a red double decker bus"),
    ("000000001584", "the wheels of a bus"),
    ("000000157365", "a man riding a skateboard"),
]


def _load():
    path = ROOT / "scripts" / "export_clip_saliency.py"
    spec = importlib.util.spec_from_file_location("export_clip_saliency", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def encoder():
    from models.clip_encoder import CLIPEncoder

    return CLIPEncoder(model_name="ViT-B/32", device="cpu")


@pytest.mark.slow
@pytest.mark.skipif(not THUMBS.is_dir(), reason="needs the local thumbnails")
def test_basis_times_text_vector_is_the_map_the_backend_draws(encoder):
    export = _load()
    ids = sorted({image_id for image_id, _ in PAIRS})
    images = {i: Image.open(THUMBS / f"{i}.jpg").convert("RGB") for i in ids}
    bases = dict(zip(ids, export.saliency_basis(encoder, [images[i] for i in ids]), strict=True))

    for image_id, query in PAIRS:
        text = encoder.encode_text(query)
        cam = bases[image_id].astype(np.float16).astype(np.float32) @ (text / np.linalg.norm(text))
        drawn = np.clip(cam, 0, None) if cam.max() > 0 else cam
        expected, method = encoder.explain_query(images[image_id], query)

        assert method == "clip-query-conditional"
        assert np.argmax(drawn) == np.argmax(expected)
        assert np.abs(drawn - expected).max() <= 2e-3 * np.abs(expected).max()
