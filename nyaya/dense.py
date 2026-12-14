"""Dense retrieval: passages and queries as embedding vectors, ranked by cosine similarity.

Embeddings are computed once and cached under `embeddings/` (one .npz per model, holding the passage
vectors and the passage ids they belong to), so evaluation and CI never need to download a model.
Query vectors come from the same model at run time; for the question set they are cached too.

The index is exact (a matrix product): the corpus has 582 passages, where approximate search would
only add error. `nyaya.vecindex` can swap in vecdex's HNSW index for larger corpora.
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from nyaya.corpus import Passage

EMBED_DIR = Path(__file__).resolve().parent.parent / "embeddings"


class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str], kind: str) -> np.ndarray:
        """Unit-length float32 vectors, one row per text. `kind` is "query" or "passage", for models
        that embed the two differently (e.g. E5's "query: " / "passage: " prefixes)."""


def normalize_rows(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return m / n


class SentenceTransformerEmbedder:
    """Any sentence-transformers model. Needs `pip install sentence-transformers` and access to the
    Hugging Face hub the first time a model is used."""

    PREFIXES = {"e5": ("query: ", "passage: ")}

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.name = model.split("/")[-1]
        self.model = SentenceTransformer(model)
        self.prefix = next((p for key, p in self.PREFIXES.items() if key in model.lower()), ("", ""))

    def embed(self, texts: Sequence[str], kind: str) -> np.ndarray:
        pre = self.prefix[0] if kind == "query" else self.prefix[1]
        v = self.model.encode([pre + t for t in texts], batch_size=32, convert_to_numpy=True, normalize_embeddings=True)
        return normalize_rows(v)


# Short cache names -> Hugging Face model ids, so a query missing from the cache can be embedded.
HF_MODELS = {"all-MiniLM-L6-v2": "sentence-transformers/all-MiniLM-L6-v2", "bge-small-en-v1.5": "BAAI/bge-small-en-v1.5"}


class LazyEmbedder:
    """Builds the real embedder only when a query is not in the cache (agent-mode searches, API
    queries), so evaluation over the cached question set never loads a model."""

    def __init__(self, model_name: str, factory=None):
        self.name = model_name
        self._factory = factory or (lambda: SentenceTransformerEmbedder(HF_MODELS.get(model_name, model_name)))
        self._inner: Embedder | None = None

    def embed(self, texts: Sequence[str], kind: str) -> np.ndarray:
        if self._inner is None:
            self._inner = self._factory()
        return self._inner.embed(texts, kind)


def cache_path(model_name: str, what: str) -> Path:
    return EMBED_DIR / f"{model_name}.{what}.npz"


def save_vectors(path: Path, ids: Sequence[str], vectors: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, ids=np.array(list(ids)), vectors=normalize_rows(vectors).astype(np.float16))


def load_vectors(path: Path) -> tuple[list[str], np.ndarray]:
    with np.load(path) as z:
        return [str(x) for x in z["ids"]], normalize_rows(z["vectors"].astype(np.float32))


class DenseRetriever:
    def __init__(self, passages: list[Passage], passage_vectors: np.ndarray, query_vectors: dict[str, np.ndarray] | None = None,
                 embedder: Embedder | None = None, name: str = "dense"):
        if len(passages) != len(passage_vectors):
            raise ValueError("one vector per passage expected")
        self.passages = passages
        self.matrix = normalize_rows(passage_vectors)
        self.query_vectors = query_vectors or {}
        self.embedder = embedder
        self.name = name

    @classmethod
    def from_cache(cls, passages: list[Passage], model_name: str, embedder: Embedder | None = None) -> "DenseRetriever":
        ids, vecs = load_vectors(cache_path(model_name, "passages"))
        if ids != [p.id for p in passages]:
            raise ValueError(f"{cache_path(model_name, 'passages')} was built for a different passage split; re-embed")
        queries = {}
        qpath = cache_path(model_name, "questions")
        if qpath.exists():
            qids, qvecs = load_vectors(qpath)
            queries = dict(zip(qids, qvecs))
        return cls(passages, vecs, queries, embedder or LazyEmbedder(model_name), name=f"dense:{model_name}")

    def query_vector(self, query: str) -> np.ndarray:
        if query in self.query_vectors:
            return self.query_vectors[query]
        if self.embedder is None:
            raise KeyError("query not in the embedding cache and no embedder configured")
        return self.embedder.embed([query], "query")[0]

    def search(self, query: str, k: int = 10) -> list[tuple[Passage, float]]:
        scores = self.matrix @ self.query_vector(query)
        top = np.argsort(-scores, kind="stable")[:k]
        return [(self.passages[i], float(scores[i])) for i in top]

    def rank_articles(self, query: str, depth: int = 10) -> list[str]:
        seen: list[str] = []
        for p, _ in self.search(query, depth * 4):
            if p.article not in seen:
                seen.append(p.article)
            if len(seen) == depth:
                break
        return seen
