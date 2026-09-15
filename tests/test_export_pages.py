import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def export():
    path = ROOT / "scripts" / "export_pages.py"
    spec = importlib.util.spec_from_file_location("export_pages", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _index(export, tmp_path, vectors, ids=("a", "b")):
    export.write_site_index(
        tmp_path,
        ids=list(ids),
        filenames=[f"{i}.jpg" for i in ids],
        vectors=np.asarray(vectors, dtype=np.float64),
        stats={"indexed_images": len(ids)},
    )
    manifest = json.loads((tmp_path / "index" / "manifest.json").read_text(encoding="utf-8"))
    raw = np.fromfile(tmp_path / "index" / "clip.f32", dtype="<f4")
    return manifest, raw


def test_vectors_are_little_endian_float32_rows_in_manifest_order(export, tmp_path):
    manifest, raw = _index(export, tmp_path, [[1, 0, 0], [0, 1, 0]])

    assert manifest["ids"] == ["a", "b"]
    assert manifest["dim"] == 3
    assert raw.reshape(2, 3).tolist() == [[1, 0, 0], [0, 1, 0]]


def test_rows_are_unit_length_so_a_dot_product_is_the_cosine(export, tmp_path):
    _, raw = _index(export, tmp_path, [[3, 4, 0], [0, 0, 2]])

    assert np.allclose(np.linalg.norm(raw.reshape(2, 3), axis=1), 1.0)


def test_manifest_names_the_encoder_the_rule_adopted(export, tmp_path):
    manifest, _ = _index(export, tmp_path, [[1, 0], [0, 1]])
    run = json.loads(
        (ROOT / "reports" / "metrics" / "runs" / "browser-text-encoder.json").read_text()
    )

    assert manifest["text_encoder"]["repo"] == run["repo"]
    assert run["adopted"] == f"text_model_{manifest['text_encoder']['dtype']}.onnx"


def test_mismatched_ids_and_vectors_are_refused(export, tmp_path):
    with pytest.raises(ValueError):
        _index(export, tmp_path, [[1, 0, 0]], ids=("a", "b"))


def test_the_page_stats_never_claim_a_reranker(export):
    stats = export.page_stats({"text": {"floor": 0.26, "ceiling": 0.35}}, indexed=5000)

    assert stats["rerank_model"] is None
    assert stats["rerank_mode"] == "exact-cosine"
    assert stats["indexed_images"] == 5000
    assert stats["score_anchors"]["text"]["floor"] == 0.26
