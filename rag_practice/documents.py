import hashlib
import json
import re
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from rag_practice.config import CHUNK_OVERLAP, CHUNK_SIZE, RagError


@dataclass(frozen=True)
class Chunk:
    id: str
    article_id: str
    title: str
    chunk_index: int
    text: str

    @property
    def search_text(self) -> str:
        return f"{self.title}\n{self.text}"

    def to_payload(self) -> dict:
        return {
            "article_id": self.article_id,
            "title": self.title,
            "chunk_index": self.chunk_index,
            "text": self.text,
        }


def read_records(path: Path, *fields: str) -> dict[str, dict[str, str]]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise RagError(f"Не удалось прочитать JSON {path}: {error}.") from error
    if not isinstance(raw, list) or not raw:
        raise RagError(f"{path}: ожидается непустой массив записей.")

    records = {}
    for number, row in enumerate(raw, 1):
        if not isinstance(row, dict):
            raise RagError(f"{path}: запись {number} должна быть объектом.")
        for field in ("id", *fields):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise RagError(f"{path}: поле {field} в записи {number} должно быть непустой строкой.")
        record_id = row["id"].strip()
        if record_id in records:
            raise RagError(f"{path}: повторяющийся ID {record_id!r}.")
        records[record_id] = {field: row[field].strip() for field in fields}
    return records


def fingerprint(value: object) -> str:
    data = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> Iterator[str]:
    if not 0 <= overlap < size:
        raise ValueError("Размер чанка должен превышать перекрытие.")
    boundaries = [match.end() for match in re.finditer(r"\n\s*\n|(?<=[.!?…])\s+", text)]
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            boundary = bisect_right(boundaries, end)
            if boundary and boundaries[boundary - 1] > start + max(overlap, size // 2):
                end = boundaries[boundary - 1]
        piece = text[start:end].strip()
        if piece:
            yield piece
        if end == len(text):
            break
        start = end - overlap


def make_chunks(articles: dict[str, dict[str, str]]) -> list[Chunk]:
    return [
        Chunk(str(uuid5(NAMESPACE_URL, f"rag-practice:{article_id}:{position}")),
              article_id, row["title"], position, piece)
        for article_id, row in articles.items()
        for position, piece in enumerate(split_text(row["text"]))
    ]
