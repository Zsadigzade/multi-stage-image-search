"""
Regression guard for the explainability pipeline.

These load the real CLIP weights (~338MB on first run), so they are marked slow
and excluded from CI. Run locally with:

    pytest -m slow

They exist because the heatmap feature silently degraded once already: CLIP's
`ResidualAttentionBlock.attention()` passes `need_weights=False`, so the forward
hooks captured nothing, every code path fell through to a luminance fallback,
and the endpoint kept returning a plausible-looking image. Nothing failed. The
only way to catch that class of bug is to assert the output actually varies.
"""
import numpy as np
import pytest
from PIL import Image

from backend.models.clip_encoder import CLIPEncoder, _fallback_image_attention

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def encoder():
    return CLIPEncoder("ViT-B/32")


@pytest.fixture(scope="module")
def image():
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 255, (224, 224, 3), dtype=np.uint8))


def test_rollout_has_the_expected_patch_count(encoder, image):
    assert encoder.get_image_attention(image).shape == (49,)


def test_rollout_is_not_the_luminance_fallback(encoder, image):
    """If the attention hooks stop firing, rollout collapses onto the fallback."""
    rollout = encoder.get_image_attention(image)
    fallback = _fallback_image_attention(image, "ViT-B/32")
    assert not np.allclose(rollout, fallback)


def test_rollout_is_not_uniform(encoder, image):
    """A real attention map varies across patches."""
    rollout = encoder.get_image_attention(image)
    assert rollout.std() > 0


def test_query_conditional_map_depends_on_the_query(encoder, image):
    """The whole point of the feature: a different query must change the map."""
    a = encoder.get_query_conditional_attention(image, "a dog on a beach")
    b = encoder.get_query_conditional_attention(image, "a red fire truck at night")
    assert not np.allclose(a, b)


def test_query_conditional_differs_from_query_agnostic(encoder, image):
    query_map = encoder.get_query_conditional_attention(image, "a dog on a beach")
    rollout = encoder.get_image_attention(image)
    assert not np.allclose(query_map, rollout)


def test_query_conditional_map_is_not_all_zero(encoder, image):
    """Grad-CAM clips negatives; clipping must never flatten the whole map."""
    relevance = encoder.get_query_conditional_attention(image, "a dog on a beach")
    assert relevance.shape == (49,)
    assert relevance.std() > 0


def test_gradcam_reads_an_intermediate_block(encoder):
    """
    At the final block the patch tokens feed nothing downstream, so their
    gradient is zero and the map would be blank. Guards GRADCAM_DEPTH.
    """
    from backend.models.clip_encoder import GRADCAM_DEPTH

    n_blocks = len(encoder.model.visual.transformer.resblocks)
    layer = int(n_blocks * GRADCAM_DEPTH)
    assert 0 < layer < n_blocks - 1


def test_backprop_leaves_no_gradients_on_the_model(encoder, image):
    """The heatmap path backpropagates; it must not leave state on a shared model."""
    encoder.get_query_conditional_attention(image, "a dog on a beach")
    assert all(p.grad is None for p in encoder.model.parameters())


def test_patch_similarity_fallback_is_query_dependent(encoder, image):
    a = encoder._patch_similarity(image, "a dog on a beach")
    b = encoder._patch_similarity(image, "a red fire truck at night")
    assert not np.allclose(a, b)


def test_patch_embeddings_are_normalised(encoder, image):
    patches = encoder._patch_embeddings(image)
    assert patches.shape == (49, 512)
    assert np.allclose(patches.norm(dim=-1).numpy(), 1.0, atol=1e-3)


def test_attention_hooks_are_restored(encoder, image):
    """The forward-patching must not leave the model mutated."""
    block = encoder.model.visual.transformer.resblocks[0]
    before = block.attn.forward
    encoder.get_image_attention(image)
    assert block.attn.forward is before


def test_encode_image_still_works_after_attention_extraction(encoder, image):
    encoder.get_image_attention(image)
    embedding = encoder.encode_image(image)
    assert embedding.shape == (512,)
    assert np.isclose(np.linalg.norm(embedding), 1.0, atol=1e-3)


# ----------------------------------------------------------------------
# Prompt templating reaches the embedding, not only the config
# ----------------------------------------------------------------------
# Standing rule: a parameter in the schema is not a parameter in the behaviour.
# `top_k` was accepted, documented, and silently discarded. These assert that
# PROMPT_TEMPLATE_MODE actually changes the vector a query produces.


def test_templating_changes_the_query_embedding():
    plain = CLIPEncoder("ViT-B/32", template_mode="off")
    single = CLIPEncoder("ViT-B/32", template_mode="single")

    a = plain.encode_text("dog")
    b = single.encode_text("dog")

    assert not np.allclose(a, b, atol=1e-4), (
        "templating produced an identical vector -- the mode is not reaching "
        "clip.tokenize"
    )
    # Same query, different wording: related, not unrelated.
    assert 0.5 < float(a @ b) < 0.999


def test_ensemble_differs_from_the_single_template():
    single = CLIPEncoder("ViT-B/32", template_mode="single")
    ensemble = CLIPEncoder("ViT-B/32", template_mode="ensemble")

    a = single.encode_text("dog")
    b = ensemble.encode_text("dog")
    assert not np.allclose(a, b, atol=1e-4)


def test_every_mode_returns_one_unit_vector():
    """Averaging seven templates must still yield a single normalised vector."""
    for mode in ("off", "single", "ensemble"):
        embedding = CLIPEncoder("ViT-B/32", template_mode=mode).encode_text("dog")
        assert embedding.shape == (512,)
        assert np.isclose(np.linalg.norm(embedding), 1.0, atol=1e-3)
