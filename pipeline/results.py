"""The data the pipelines return to the API, the UI, the demos and the evaluation."""

from langchain_core.documents import Document
from pydantic import BaseModel


class IngestReport(BaseModel):
    """What happened when one file was ingested: how it was chunked."""

    source_file: str
    document_title: str
    file_type: str
    chunk_count: int
    chunks_by_level: dict[str, int]
    chunks_with_code: int
    chunks_with_tables: int


class DocumentSummary(BaseModel):
    """One stored document, as listed in the UI."""

    source_file: str
    document_title: str
    file_type: str
    chunk_count: int


class ChunkView(BaseModel):
    """One stored chunk with its structural metadata, for inspecting chunking."""

    chunk_id: str
    section_path: str
    chunk_level: str
    part: str
    char_count: int
    has_code: bool
    has_table: bool
    text: str

    @classmethod
    def from_document(cls, chunk: Document) -> "ChunkView":
        """Build the view from a stored chunk.

        Args:
            chunk: A chunk Document read from Chroma.

        Returns:
            The chunk's metadata and text in a flat, typed shape.
        """
        return cls(text=chunk.page_content, **{name: chunk.metadata[name] for name in cls.model_fields if name != "text"})


class SourceChunk(BaseModel):
    """A chunk that was sent to the model, with how each retriever ranked it."""

    number: int
    chunk_id: str
    document_title: str
    source_file: str
    section_path: str
    chunk_level: str
    part: str
    rrf_score: float
    bm25_rank: int | None
    vector_rank: int | None
    bm25_score: float | None
    cosine_similarity: float | None
    cited: bool
    text: str

    @classmethod
    def from_document(cls, number: int, chunk: Document, cited: bool) -> "SourceChunk":
        """Build the view from a fused chunk.

        Args:
            number: The chunk's [n] number in the prompt (1-based).
            chunk: A chunk returned by the hybrid retriever.
            cited: Whether the answer cites [number].

        Returns:
            The chunk with its ranks and scores. A rank is None when that
            retriever did not return the chunk at all.
        """
        meta = chunk.metadata
        return cls(
            number=number,
            chunk_id=meta["chunk_id"],
            document_title=meta["document_title"],
            source_file=meta["source_file"],
            section_path=meta["section_path"],
            chunk_level=meta["chunk_level"],
            part=meta["part"],
            rrf_score=meta["rrf_score"],
            bm25_rank=meta.get("bm25_rank"),
            vector_rank=meta.get("vector_rank"),
            bm25_score=meta.get("bm25_score"),
            cosine_similarity=meta.get("cosine_similarity"),
            cited=cited,
            text=chunk.page_content,
        )


class RagAnswer(BaseModel):
    """The full result of answering one question."""

    question: str
    answer: str
    found_in_documents: bool
    sources: list[SourceChunk]
    trace_id: str | None
    trace_url: str | None
    latency_ms: int
