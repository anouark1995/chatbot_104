"""Ingestion: file -> markdown -> structured chunks -> embeddings in Chroma."""

from collections import Counter
from pathlib import Path

from chunking.structured_chunker import chunk_document
from config.settings import settings
from ingestion.converter import CONVERTERS, convert_file
from observability.tracing import get_langfuse
from pipeline.results import IngestReport
from storage.vector_store import replace_document_chunks


def ingest_file(path: Path) -> IngestReport:
    """Convert, chunk, embed and store one file, traced as one Langfuse span.

    The span's output is the chunking report, so you can check in Langfuse
    how a document was cut without opening the database.

    Args:
        path: The file to ingest. Its name identifies the document: ingesting
            a file with the same name again replaces the old chunks.

    Returns:
        How the document was chunked.

    Raises:
        ValueError: If the type is unsupported or no text could be extracted
            (e.g. a scanned PDF, which is images rather than text).
    """
    with get_langfuse().start_as_current_observation(
        name=settings.ingest_trace_name, as_type="span", input={"file": path.name}
    ) as span:
        title, markdown = convert_file(path)
        chunks = chunk_document(markdown, title, path.name, path.suffix.lstrip(".").lower())
        if not chunks:
            raise ValueError(f"No text could be extracted from '{path.name}'. Is it a scanned (image-only) file?")

        replace_document_chunks(path.name, chunks)
        report = IngestReport(
            source_file=path.name,
            document_title=title,
            file_type=path.suffix.lstrip(".").lower(),
            chunk_count=len(chunks),
            chunks_by_level=dict(Counter(chunk.metadata["chunk_level"] for chunk in chunks)),
            chunks_with_code=sum(chunk.metadata["has_code"] for chunk in chunks),
            chunks_with_tables=sum(chunk.metadata["has_table"] for chunk in chunks),
        )
        span.update(output=report.model_dump(), metadata={"markdown_chars": len(markdown)})
    return report


def ingest_upload(filename: str, data: bytes) -> IngestReport:
    """Validate an uploaded file, save it to UPLOAD_DIR and ingest it.

    Args:
        filename: The name the browser sent. Any directory part is dropped,
            so "../../etc/passwd" can't escape the upload folder.
        data: The file's bytes.

    Returns:
        How the document was chunked.

    Raises:
        ValueError: If the file is empty, too large, of an unsupported type, or
            has no extractable text. A rejected file is not kept on disk.
    """
    path = settings.upload_dir / Path(filename).name
    if path.suffix.lower() not in CONVERTERS:
        raise ValueError(f"Unsupported file type '{path.suffix}'. Supported: {', '.join(sorted(CONVERTERS))}")
    if not data:
        raise ValueError(f"'{path.name}' is empty.")
    if len(data) > settings.max_upload_bytes:
        raise ValueError(f"'{path.name}' is larger than the {settings.max_upload_bytes:,}-byte limit.")

    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    try:
        return ingest_file(path)
    except Exception:
        path.unlink(missing_ok=True)
        raise


def ingest_directory(directory: Path) -> list[IngestReport]:
    """Ingest every supported file in a folder (used for the sample documents).

    Args:
        directory: The folder to scan (not recursive).

    Returns:
        One report per ingested file, in file-name order.
    """
    files = sorted(p for p in directory.iterdir() if p.suffix.lower() in CONVERTERS)
    reports = [ingest_file(path) for path in files]
    get_langfuse().flush()
    return reports
