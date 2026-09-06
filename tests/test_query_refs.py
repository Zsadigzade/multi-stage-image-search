import numpy as np
import pytest
from query_refs import QueryRefs


@pytest.fixture
def refs():
    return QueryRefs(capacity=3)


def test_a_stored_embedding_comes_back_unchanged(refs):
    vector = np.array([0.1, 0.2, 0.3], dtype=np.float32)

    assert np.array_equal(refs.get(refs.put(vector)), vector)


def test_an_unknown_ref_is_none_rather_than_an_error(refs):
    assert refs.get("nothing-was-ever-stored-here") is None
    assert refs.get(None) is None


def test_the_same_embedding_always_gets_the_same_ref(refs):
    vector = np.array([0.1, 0.2, 0.3], dtype=np.float32)

    assert refs.put(vector) == refs.put(vector.copy())


def test_different_embeddings_get_different_refs(refs):
    a = refs.put(np.array([0.1, 0.2, 0.3], dtype=np.float32))
    b = refs.put(np.array([0.1, 0.2, 0.4], dtype=np.float32))

    assert a != b


def test_the_oldest_entry_is_dropped_once_the_cap_is_reached(refs):
    first = refs.put(np.array([1.0], dtype=np.float32))
    for value in (2.0, 3.0, 4.0):
        refs.put(np.array([value], dtype=np.float32))

    assert refs.get(first) is None
    assert len(refs) == 3


def test_reading_an_entry_keeps_it_alive(refs):
    first = refs.put(np.array([1.0], dtype=np.float32))
    second = refs.put(np.array([2.0], dtype=np.float32))
    refs.put(np.array([3.0], dtype=np.float32))

    refs.get(first)
    refs.put(np.array([4.0], dtype=np.float32))

    assert refs.get(first) is not None, "the entry that was just read was evicted"
    assert refs.get(second) is None


def test_a_ref_is_not_the_embedding_itself(refs):
    vector = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    ref = refs.put(vector)

    assert isinstance(ref, str)
    assert "0.1" not in ref
    assert len(ref) <= 32
