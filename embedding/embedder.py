"""The embedding model that turns chunk text and questions into vectors."""

from functools import lru_cache

from langchain_openai import OpenAIEmbeddings

from config.settings import settings


@lru_cache(maxsize=1)
def get_embeddings() -> OpenAIEmbeddings:
    """Return the shared OpenAI embedding client.

    The same model must embed both the chunks (at ingestion) and the
    questions (at query time), or the vectors would not be comparable. Cached
    so every caller gets the one instance.

    Returns:
        A LangChain OpenAIEmbeddings configured from settings.
    """
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key or None,
        timeout=settings.request_timeout_seconds,
        max_retries=settings.max_retries,
    )
