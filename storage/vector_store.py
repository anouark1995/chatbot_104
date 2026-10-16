"""Chroma: the one place chunks, their embeddings and their metadata are stored."""

from collections import Counter
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document

from config.settings import settings
from embedding.embedder import get_embeddings


@lru_cache(maxsize=1)
def get_vector_store() -> Chroma:
    """Open (or create) the persistent Chroma collection.

    The collection is created with cosine distance, so a search returns
    `distance = 1 - cosine_similarity`.

    Returns:
        The shared LangChain Chroma vector store.
    """
    settings.chroma_path.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=get_embeddings(),
        persist_directory=str(settings.chroma_path),
        collection_metadata={"hnsw:space": settings.chroma_distance},
    )


def replace_document_chunks(source_file: str, chunks: list[Document]) -> None:
    """Store a document's chunks, replacing any previous version of that file.

    Re-uploading a file with the same name therefore updates it instead of
    leaving stale duplicates that would compete in retrieval.

    Args:
        source_file: The file name the chunks belong to.
        chunks: The new chunks; each Document's `id` becomes its Chroma id.
    """
    delete_document_chunks(source_file)
    get_vector_store().add_documents(chunks, ids=[chunk.id for chunk in chunks])


def delete_document_chunks(source_file: str) -> int:
    """Delete every chunk that came from one file.

    Args:
        source_file: The file name stored in the chunks' metadata.

    Returns:
        How many chunks were deleted.
    """
    store = get_vector_store()
    ids = store.get(where={"source_file": source_file}, include=[])["ids"]
    if ids:
        store.delete(ids=ids)
    return len(ids)


def get_all_chunks() -> list[Document]:
    """Load every stored chunk (text + metadata, no vectors).

    BM25 needs the whole corpus to compute term statistics, so it reads it
    from here: Chroma stays the single source of truth for both retrievers.

    Returns:
        All chunks as Documents, in storage order.
    """
    return _to_documents(get_vector_store().get(include=["documents", "metadatas"]))


def get_document_chunks(source_file: str) -> list[Document]:
    """Load the chunks of one file, in reading order.

    Args:
        source_file: The file name.

    Returns:
        That file's chunks sorted by chunk id (ids are numbered in order).
    """
    result = get_vector_store().get(where={"source_file": source_file}, include=["documents", "metadatas"])
    return sorted(_to_documents(result), key=lambda chunk: chunk.id or "")


def list_documents() -> list[dict[str, str | int]]:
    """Summarise what is in the store, one entry per uploaded file.

    Returns:
        Dicts with source_file, document_title, file_type and chunk_count,
        sorted by file name.
    """
    metadatas = get_vector_store().get(include=["metadatas"])["metadatas"]
    counts = Counter(meta["source_file"] for meta in metadatas)
    first_seen = {meta["source_file"]: meta for meta in reversed(metadatas)}
    return [
        {
            "source_file": name,
            "document_title": first_seen[name]["document_title"],
            "file_type": first_seen[name]["file_type"],
            "chunk_count": counts[name],
        }
        for name in sorted(counts)
    ]


def _to_documents(result: dict) -> list[Document]:
    """Turn a raw Chroma `get` result into LangChain Documents.

    Args:
        result: Chroma's column-oriented dict with ids, documents, metadatas.

    Returns:
        One Document per row.
    """
    return [
        Document(page_content=text, metadata=meta, id=chunk_id)
        for chunk_id, text, meta in zip(result["ids"], result["documents"], result["metadatas"])
    ]
