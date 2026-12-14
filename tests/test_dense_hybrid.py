import numpy as np
import pytest

from nyaya.corpus import Passage
from nyaya.dense import DenseRetriever, load_vectors, normalize_rows, save_vectors
from nyaya.hybrid import HybridRetriever, rrf


def passages(n):
    return [Passage(str(i), str(i // 2), "", f"title {i}", f"text {i}") for i in range(n)]


class FakeEmbedder:
    """Maps each text to a fixed random direction (seeded by the text): equal texts, equal vectors."""

    name = "fake"

    def embed(self, texts, kind):
        rows = []
        for t in texts:
            rng = np.random.default_rng(abs(hash(t)) % (2**32))
            rows.append(rng.standard_normal(16))
        return normalize_rows(np.array(rows))


def test_dense_ranks_the_identical_vector_first_and_dedupes_articles():
    ps = passages(6)
    emb = FakeEmbedder()
    vecs = emb.embed([p.text for p in ps], "passage")
    r = DenseRetriever(ps, vecs, embedder=emb)
    hits = r.search("text 3", 3)
    assert hits[0][0].id == "3" and abs(hits[0][1] - 1.0) < 1e-5
    ranked = r.rank_articles("text 3", 3)
    assert ranked[0] == "1"  # passage 3 belongs to article 1
    assert len(ranked) == len(set(ranked)) == 3


def test_cached_query_vectors_are_used_without_an_embedder():
    ps = passages(4)
    vecs = np.eye(4, 8)
    r = DenseRetriever(ps, vecs, query_vectors={"q": np.eye(1, 8, 2)[0]})
    assert r.search("q", 1)[0][0].id == "2"
    with pytest.raises(KeyError):
        r.search("unknown query", 1)


def test_vector_cache_round_trip(tmp_path):
    ids = ["a", "b"]
    vecs = np.array([[3.0, 4.0], [0.0, 2.0]])
    save_vectors(tmp_path / "x.npz", ids, vecs)
    back_ids, back = load_vectors(tmp_path / "x.npz")
    assert back_ids == ids
    assert np.allclose(back, [[0.6, 0.8], [0.0, 1.0]], atol=1e-3)


def test_rrf_rewards_agreement():
    assert rrf([["a", "b", "c"], ["b", "a", "d"]])[:2] in (["a", "b"], ["b", "a"])
    assert rrf([["x", "y"], ["y", "z"]])[0] == "y"  # in both lists beats first in one
    assert set(rrf([["a"], ["b"]])) == {"a", "b"}


class Fixed:
    """A retriever with a fixed passage ranking."""

    def __init__(self, name, ranking, ps):
        self.name, self.ranking, self.ps = name, ranking, {p.id: p for p in ps}

    def search(self, query, k):
        return [(self.ps[i], 0.0) for i in self.ranking[:k]]


def test_hybrid_fuses_passages_and_puts_explicit_references_first():
    ps = passages(8)  # passage i belongs to article i // 2
    h = HybridRetriever([Fixed("a", ["0", "2"], ps), Fixed("b", ["2", "4"], ps)], ps)
    assert [p.id for p, _ in h.search("anything", 3)] == ["2", "0", "4"]
    assert h.rank_articles("anything", 2) == ["1", "0"]
    # "Article 3" -> passages 6 and 7 first
    assert [p.id for p, _ in h.search("What about Article 3?", 4)] == ["6", "7", "2", "0"]


def test_lazy_embedder_is_built_only_on_a_cache_miss():
    from nyaya.dense import LazyEmbedder

    built = []

    def factory():
        built.append(1)
        return FakeEmbedder()

    ps = passages(4)
    emb = FakeEmbedder()
    vecs = emb.embed([p.text for p in ps], "passage")
    r = DenseRetriever(ps, vecs, {"cached q": vecs[2]}, embedder=LazyEmbedder("fake", factory))
    assert r.search("cached q", 1)[0][0].id == "2" and built == []   # served from the cache
    assert r.search("text 1", 1)[0][0].id == "1" and built == [1]    # new query: model built once
    r.search("text 3", 1)
    assert built == [1]
