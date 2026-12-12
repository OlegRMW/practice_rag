import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
ROUTERAI_URL = "https://routerai.ru/api/v1"
EMBEDDING_MODEL = "qwen3-embedding:0.6b"
GENERATION_MODEL = "openai/gpt-4o-mini"
JUDGE_MODELS = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")
INDEX_ALIAS = "rag_practice"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
CANDIDATE_LIMIT = 12
DEFAULT_TOP_K = 4
CONTEXT_LIMIT = 4_000
MLFLOW_EXPERIMENT = "hybrid_rag_cli"


class RagError(Exception):
    """An error that can be shown to CLI users without provider payloads."""


@dataclass(frozen=True)
class Settings:
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_api_key: str | None = field(default=None, repr=False)
    ollama_host: str = "http://127.0.0.1:11434"
    routerai_api_key: str | None = field(default=None, repr=False)
    top_k: int = DEFAULT_TOP_K
    tracking_uri: str | None = field(default=None, repr=False)


def load_settings(command: str, top_k: int | None = None) -> Settings:
    load_dotenv(PROJECT_DIR / ".env")
    top_k = DEFAULT_TOP_K if top_k is None else top_k
    if not 1 <= top_k <= CANDIDATE_LIMIT:
        raise RagError(f"--top-k должен быть от 1 до {CANDIDATE_LIMIT}.")
    key = os.getenv("ROUTERAI_API_KEY", "").strip()
    if command != "index" and not key:
        raise RagError("Задайте ROUTERAI_API_KEY для этой команды.")
    return Settings(
        qdrant_url=os.getenv("QDRANT_URL") or "http://127.0.0.1:6333",
        qdrant_api_key=os.getenv("QDRANT_API_KEY") or None,
        ollama_host=os.getenv("OLLAMA_HOST") or "http://127.0.0.1:11434",
        routerai_api_key=key or None,
        top_k=top_k,
        tracking_uri=os.getenv("MLFLOW_TRACKING_URI") or None,
    )
