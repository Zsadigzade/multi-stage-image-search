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


def test_image_vectors_are_written_unit_length_in_the_same_row_order(export, tmp_path):
    export.write_site_index(
        tmp_path,
        ids=["a", "b"],
        filenames=["a.jpg", "b.jpg"],
        vectors=np.eye(2),
        stats={},
        image_vectors=np.asarray([[0, 3, 4, 0], [2, 0, 0, 0]], dtype=np.float64),
    )
    manifest = json.loads((tmp_path / "index" / "manifest.json").read_text(encoding="utf-8"))
    raw = np.fromfile(tmp_path / "index" / "dinov2.f32", dtype="<f4").reshape(2, 4)

    assert manifest["image_dim"] == 4
    assert raw.tolist() == [[0, 0.6000000238418579, 0.800000011920929, 0], [1, 0, 0, 0]]


def test_no_image_encoder_is_named_without_a_run_that_adopted_one(export, tmp_path):
    assert export.adopted_image_encoder(tmp_path / "missing.json") is None

    run = tmp_path / "run.json"
    run.write_text(json.dumps({"repo": "r", "adopted": {"search": None, "heatmap": None}}))
    assert export.adopted_image_encoder(run) is None


def test_an_adopted_image_encoder_is_named_with_its_heatmap_decision(export, tmp_path):
    run = tmp_path / "run.json"
    run.write_text(json.dumps({"repo": "r", "adopted": {"search": "fp16", "heatmap": None}}))

    assert export.adopted_image_encoder(run) == {"repo": "r", "dtype": "fp16", "heatmap": False}


def test_the_quantized_arm_is_loaded_by_its_library_name(export, tmp_path):
    run = tmp_path / "run.json"
    run.write_text(
        json.dumps({"repo": "r", "adopted": {"search": "quantized", "heatmap": "quantized"}})
    )

    assert export.adopted_image_encoder(run) == {"repo": "r", "dtype": "q8", "heatmap": True}


def test_mismatched_ids_and_vectors_are_refused(export, tmp_path):
    with pytest.raises(ValueError):
        _index(export, tmp_path, [[1, 0, 0]], ids=("a", "b"))


LOCALISATION = {"strata": {"small": {"n": 200, "hit_rate": 0.175, "control": 0.015}}}


def test_the_page_stats_never_claim_a_reranker(export):
    stats = export.page_stats(
        {"text": {"floor": 0.26, "ceiling": 0.35}}, indexed=5000, text_localisation=LOCALISATION
    )

    assert stats["rerank_model"] is None
    assert stats["rerank_mode"] == "exact-cosine"
    assert stats["indexed_images"] == 5000
    assert stats["score_anchors"]["text"]["floor"] == 0.26


def test_the_text_heatmap_is_described_with_its_measured_localisation(export):
    text = export.page_stats(None, indexed=1, text_localisation=LOCALISATION)["heatmap"]["text"]

    assert text["method"] == "gradient x activation"
    assert text["depth_fraction"] == 0.75
    assert text["patch_grid"] == [7, 7]
    assert text["localisation"] == LOCALISATION


def test_no_image_heatmap_or_image_model_is_claimed_until_one_ships(export):
    stats = export.page_stats(None, indexed=1, text_localisation=LOCALISATION)

    assert stats["image_query_model"] is None
    assert stats["heatmap"]["image"]["model"] is None
    assert stats["heatmap"]["image"]["unavailable"]


def test_an_image_encoder_brings_its_map_and_its_measurement(export):
    stats = export.page_stats(
        None,
        indexed=1,
        text_localisation=LOCALISATION,
        image_localisation=LOCALISATION,
        image_model="facebook/dinov2-base",
        image_heatmap=True,
    )

    assert stats["image_query_space"] == "dinov2"
    assert stats["heatmap"]["image"]["patch_grid"] == [16, 16]
    assert stats["heatmap"]["image"]["localisation"] == LOCALISATION


def test_retrieval_without_the_heatmap_claims_no_map(export):
    stats = export.page_stats(
        None,
        indexed=1,
        text_localisation=LOCALISATION,
        image_localisation=LOCALISATION,
        image_model="facebook/dinov2-base",
        image_heatmap=False,
    )

    assert stats["image_query_model"] == "facebook/dinov2-base"
    assert stats["heatmap"]["image"]["model"] is None
    assert stats["heatmap"]["image"]["localisation"] is None
    assert stats["heatmap"]["image"]["unavailable"]


def test_replacing_the_index_keeps_the_precomputed_maps(export, tmp_path):
    kept = tmp_path / "maps" / "clip" / "a.f16"
    kept.parent.mkdir(parents=True)
    kept.write_bytes(b"\0\0")
    (tmp_path / "index").mkdir()
    (tmp_path / "index" / "stale.json").write_text("{}")

    export.clear_generated(tmp_path)

    assert kept.exists()
    assert not (tmp_path / "index").exists()
