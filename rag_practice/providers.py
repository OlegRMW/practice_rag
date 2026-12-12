from contextlib import contextmanager

from langchain_ollama import OllamaEmbeddings
from langchain_openai import ChatOpenAI
from qdrant_client import QdrantClient

from rag_practice.config import EMBEDDING_MODEL, ROUTERAI_URL, RagError, Settings


@contextmanager
def provider_call(operation: str):
    try:
        yield
    except RagError:
        raise
    except Exception as error:
        status = getattr(error, "status_code", None)
        details = f"HTTP {status}" if isinstance(status, int) else type(error).__name__
        raise RagError(f"{operation}: {details}.") from error


def make_qdrant(settings: Settings) -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=15)


def make_embedder(settings: Settings) -> OllamaEmbeddings:
    return OllamaEmbeddings(
        model=EMBEDDING_MODEL, base_url=settings.ollama_host, client_kwargs={"timeout": 90}
    )


def make_chat(settings: Settings, model: str) -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        api_key=settings.routerai_api_key,
        base_url=ROUTERAI_URL,
        temperature=0,
        timeout=90,
        max_retries=2,
    )
