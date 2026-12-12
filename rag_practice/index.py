import math
from dataclasses import dataclass
from itertools import batched, chain
from pathlib import Path
from uuid import uuid4

from qdrant_client import QdrantClient, models

from rag_practice.config import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL, INDEX_ALIAS, RagError
from rag_practice.documents import Chunk, fingerprint, make_chunks, read_records
from rag_practice.providers import provider_call


@dataclass(frozen=True)
class IndexSnapshot:
    collection: str
    revision: str
    dimensions: int


def active_collection(client: QdrantClient, alias: str) -> str | None:
    with provider_call("Не удалось прочитать псевдонимы Qdrant"):
        entries = client.get_aliases().aliases
    return next((entry.collection_name for entry in entries if entry.alias_name == alias), None)


def read_snapshot(client: QdrantClient, alias: str = INDEX_ALIAS) -> IndexSnapshot:
    collection = active_collection(client, alias)
    if collection is None:
        raise RagError("Активный индекс отсутствует. Сначала выполните rag-practice index.")
    with provider_call("Не удалось прочитать настройки коллекции Qdrant"):
        config = client.get_collection(collection).config
    vectors = config.params.vectors
    metadata = config.metadata or {}
    if (
        not isinstance(vectors, models.VectorParams)
        or vectors.distance != models.Distance.COSINE
        or metadata.get("embedding_model") != EMBEDDING_MODEL
        or not isinstance(metadata.get("revision"), str)
    ):
        raise RagError("Настройки коллекции несовместимы. Повторите rag-practice index.")
    return IndexSnapshot(collection, metadata["revision"], vectors.size)


def validate_vector(vector: list[float], size: int) -> None:
    if size < 1 or len(vector) != size or not all(math.isfinite(value) for value in vector):
        raise RagError("Ollama вернул эмбеддинг неверной размерности или с нечисловыми значениями.")


def encode_batch(embedder, chunks: tuple[Chunk, ...]) -> list[list[float]]:
    with provider_call("Не удалось получить эмбеддинги документов от Ollama"):
        vectors = embedder.embed_documents([chunk.search_text for chunk in chunks])
    if len(vectors) != len(chunks):
        raise RagError("Ollama вернул неверное количество эмбеддингов.")
    return vectors


def publish_corpus(
    client: QdrantClient, embedder, articles_path: Path, alias: str = INDEX_ALIAS
) -> tuple[IndexSnapshot, int]:
    articles = read_records(articles_path, "title", "text")
    chunks = make_chunks(articles)
    metadata = {
        "embedding_model": EMBEDDING_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
    }
    revision = fingerprint({"articles": articles, "settings": metadata, "splitter_version": 1})
    metadata["revision"] = revision
    collection = f"{alias}_{revision[:12]}_{uuid4().hex[:12]}"

    batches = batched(chunks, 32)
    first_batch = next(batches)
    first_vectors = encode_batch(embedder, first_batch)
    dimensions = len(first_vectors[0])
    validate_vector(first_vectors[0], dimensions)

    with provider_call("Не удалось создать коллекцию Qdrant"):
        if not client.create_collection(
            collection, vectors_config=models.VectorParams(size=dimensions, distance=models.Distance.COSINE),
            metadata=metadata,
        ):
            raise RagError("Qdrant не подтвердил создание коллекции.")

    for batch, vectors in chain(
        [(first_batch, first_vectors)], ((batch, encode_batch(embedder, batch)) for batch in batches)
    ):
        points = []
        for chunk, vector in zip(batch, vectors, strict=True):
            validate_vector(vector, dimensions)
            points.append(models.PointStruct(id=chunk.id, vector=vector, payload=chunk.to_payload()))
        with provider_call("Не удалось записать чанки в Qdrant"):
            result = client.upsert(collection, points=points, wait=True)
            if result.status != models.UpdateStatus.COMPLETED:
                raise RagError("Qdrant не подтвердил запись чанков.")

    with provider_call("Не удалось проверить полноту коллекции Qdrant"):
        if client.count(collection, exact=True).count != len(chunks):
            raise RagError("Количество записанных чанков отличается от ожидаемого.")

    actions = []
    if active_collection(client, alias) is not None:
        actions.append(models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=alias)))
    actions.append(
        models.CreateAliasOperation(create_alias=models.CreateAlias(
            alias_name=alias, collection_name=collection
        ))
    )
    with provider_call("Не удалось опубликовать коллекцию Qdrant"):
        if not client.update_collection_aliases(actions):
            raise RagError("Qdrant не подтвердил переключение псевдонима.")
    return IndexSnapshot(collection, revision, dimensions), len(chunks)
