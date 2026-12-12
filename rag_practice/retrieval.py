import math
import re
from dataclasses import dataclass

import bm25s
from qdrant_client import QdrantClient

from rag_practice.config import CANDIDATE_LIMIT, DEFAULT_TOP_K, RagError
from rag_practice.documents import Chunk
from rag_practice.index import IndexSnapshot, validate_vector
from rag_practice.providers import provider_call


RRF_CONSTANT = 60
Candidate = tuple[Chunk, float]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    rrf_score: float
    bm25_score: float | None = None
    cosine_score: float | None = None


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def ranked_candidates(candidates: list[Candidate]) -> list[Candidate]:
    positive = [(chunk, score) for chunk, score in candidates if math.isfinite(score) and score > 0]
    return sorted(positive, key=lambda pair: (-pair[1], pair[0].id))[:CANDIDATE_LIMIT]


def fuse(bm25: list[Candidate], dense: list[Candidate], top_k: int = DEFAULT_TOP_K) -> list[Hit]:
    if not 1 <= top_k <= CANDIDATE_LIMIT:
        raise RagError(f"top_k должен быть от 1 до {CANDIDATE_LIMIT}.")
    chunks = {}
    results = {}
    for branch, candidates in (("bm25_score", bm25), ("cosine_score", dense)):
        for rank, (chunk, score) in enumerate(ranked_candidates(candidates), 1):
            scores = results.setdefault(chunk.id, {})
            if branch in scores:
                continue
            chunks[chunk.id] = chunk
            scores[branch] = score
            scores["rrf_score"] = scores.get("rrf_score", 0.0) + 1 / (RRF_CONSTANT + rank)
    hits = [Hit(chunks[chunk_id], **scores) for chunk_id, scores in results.items()]
    return sorted(hits, key=lambda hit: (-hit.rrf_score, hit.chunk.id))[:top_k]


class HybridRetriever:
    def __init__(self, client: QdrantClient, embedder, snapshot: IndexSnapshot, page_size: int = 128):
        self.client = client
        self.embedder = embedder
        self.snapshot = snapshot
        self.chunks = []

        with provider_call("Не удалось прочитать чанки Qdrant для BM25"):
            offset = None
            while True:
                points, offset = client.scroll(
                    snapshot.collection, offset=offset, limit=page_size, with_payload=True
                )
                self.chunks.extend(Chunk(id=str(point.id), **point.payload) for point in points)
                if offset is None:
                    break
        if not self.chunks:
            raise RagError("Активная коллекция Qdrant пуста. Повторите rag-practice index.")

        self.bm25 = bm25s.BM25(method="lucene")
        self.bm25.index([words(chunk.search_text) for chunk in self.chunks], show_progress=False)

    def lexical(self, question: str) -> list[Candidate]:
        terms = words(question)
        if not terms:
            return []
        with provider_call("Ошибка поиска BM25"):
            scores = self.bm25.get_scores(terms)
            return ranked_candidates([
                (chunk, float(score)) for chunk, score in zip(self.chunks, scores, strict=True)
            ])

    def dense(self, question: str) -> list[Candidate]:
        with provider_call("Не удалось получить эмбеддинг вопроса от Ollama"):
            vector = self.embedder.embed_query(question)
            validate_vector(vector, self.snapshot.dimensions)
        with provider_call("Ошибка векторного поиска Qdrant"):
            points = self.client.query_points(
                self.snapshot.collection, query=vector, limit=CANDIDATE_LIMIT, with_payload=True
            ).points
            return [(Chunk(id=str(point.id), **point.payload), float(point.score)) for point in points]

    def retrieve(self, question: str, top_k: int = DEFAULT_TOP_K) -> list[Hit]:
        return fuse(self.lexical(question), self.dense(question), top_k)
