import numpy as np
import pytest
from models.dino_encoder import DINOV2_INPUT, DINOV2_PATCH_GRID, DINOV2_RESIZE_SHORT, _l2
from PIL import Image


def test_normalisation_leaves_unit_vectors_and_survives_a_zero_row():
    vectors = np.array([[3.0, 4.0], [0.0, 0.0]])

    out = _l2(vectors)

    assert np.allclose(out[0], [0.6, 0.8])
    assert np.all(np.isfinite(out[1])), "a zero vector must not divide by zero"


def test_the_patch_grid_matches_the_declared_geometry():
    """
    16 x 16 patches of 14 px is exactly the 224 px crop. If these three constants
    ever disagree, the saliency grid is being drawn against a size the model was
    not given -- the same class of defect as the CLIP misregistration.
    """
    grid_h, grid_w = DINOV2_PATCH_GRID

    assert grid_h == grid_w
    assert grid_h * 14 == DINOV2_INPUT
    assert DINOV2_RESIZE_SHORT > DINOV2_INPUT, "DINOv2 resizes wider than it crops"


@pytest.fixture(scope="module")
def encoder():
    from models.dino_encoder import DinoEncoder

    return DinoEncoder()


@pytest.fixture
def images():
    rng = np.random.default_rng(0)
    stripes = np.zeros((240, 320, 3), dtype=np.uint8)
    stripes[::8] = 255
    blobs = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
    disc = np.zeros((240, 320, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:240, 0:320]
    disc[(yy - 120) ** 2 + (xx - 160) ** 2 < 60**2] = 220
    return Image.fromarray(stripes), Image.fromarray(blobs), Image.fromarray(disc)


@pytest.mark.slow
def test_an_embedding_is_unit_length_and_the_declared_width(encoder, images):
    vector = encoder.encode_image(images[0])

    assert vector.shape == (encoder.dim,)
    assert encoder.dim == 768
    assert abs(float(np.linalg.norm(vector)) - 1.0) < 1e-4


@pytest.mark.slow
def test_an_image_is_closer_to_itself_than_to_a_different_one(encoder, images):
    first, second = (encoder.encode_image(i) for i in images[:2])

    assert encoder.compute_similarity(first, first) > encoder.compute_similarity(first, second)


@pytest.mark.slow
def test_batching_gives_the_same_vectors_as_encoding_one_at_a_time(encoder, images):
    """
    A batch that silently reorders or pads its inputs produces a plausible index
    that is wrong per row, and nothing downstream would notice.
    """
    batched = encoder.encode_images_batch(list(images), batch_size=2)
    singly = np.stack([encoder.encode_image(i) for i in images])

    assert np.allclose(batched, singly, atol=1e-4)


@pytest.mark.slow
def test_the_patch_map_has_one_score_per_patch(encoder, images):
    scores = encoder.explain_pair(images[0], images[1])

    assert scores.shape == (DINOV2_PATCH_GRID[0] * DINOV2_PATCH_GRID[1],)


@pytest.mark.slow
def test_the_patch_map_changes_when_the_reference_image_changes(encoder, images):
    """
    The check that a plausible-looking map is actually conditioned on anything.
    A map that ignores its reference still renders as a convincing picture, which
    is how the query-conditional heatmap shipped broken for months.
    """
    first, second = images[:2]

    against_self = encoder.explain_pair(first, first)
    against_other = encoder.explain_pair(first, second)

    assert not np.allclose(against_self, against_other)


@pytest.mark.slow
def test_the_patch_map_is_centred_so_a_flat_map_is_not_all_hot(encoder, images):
    scores = encoder.explain_pair(images[0], images[1])

    assert abs(float(scores.mean())) < 1e-5
    assert scores.max() > 0 > scores.min()


@pytest.mark.slow
def test_patch_correspondence_is_scored_against_patches_not_a_summary(encoder, images):
    """
    Scoring each patch of a result against the query's CLS token compares two
    different kinds of vector: every patch resembles a global summary a little, so
    about half come out positive and nearly flat, and the renderer stretches that
    across the whole colour range. The comparison has to happen patch to patch.

    That the result is a more concentrated map is a property of natural images and
    is measured over 1200 COCO objects in dino-saliency.md, not asserted here on
    two synthetic textures where no correspondence exists to find.
    """
    target, query = images[0], images[1]

    assert np.allclose(
        encoder.patch_correspondence(target, query),
        encoder.patch_similarity(target, encoder.patch_tokens(query)),
    ), "the correspondence must be scored against the query's patch tokens"

    assert not np.allclose(
        encoder.patch_correspondence(target, query),
        encoder.explain_pair(target, query),
    ), "scoring against patches gave the same answer as scoring against the summary"


@pytest.mark.slow
def test_a_single_reference_vector_is_still_accepted(encoder, images):
    """explain_pair still passes one CLS vector; the max over a 1-row reference is it."""
    scores = encoder.patch_similarity(images[0], encoder.encode_image(images[1]))

    assert scores.shape == (DINOV2_PATCH_GRID[0] * DINOV2_PATCH_GRID[1],)


@pytest.mark.slow
def test_patch_correspondence_depends_on_the_query_image(encoder, images):
    a = encoder.patch_correspondence(images[0], images[1])
    b = encoder.patch_correspondence(images[0], images[2])

    assert not np.allclose(a, b), "the map ignored which image was used as the query"


@pytest.mark.slow
def test_an_image_against_itself_is_its_own_best_match(encoder, images):
    import numpy as np

    scores = encoder.patch_correspondence(images[0], images[0])

    assert float(np.max(scores)) > 0, "a patch failed to match itself"
