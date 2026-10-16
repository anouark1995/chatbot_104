"""The HTTP layer: serves the UI and exposes upload / list / delete / ask."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse

from api.schemas import AskRequest, DeleteOutcome, UiConfig, UploadOutcome
from config.settings import settings
from ingestion.converter import CONVERTERS
from observability.tracing import get_langfuse
from pipeline.document_removal import remove_document
from pipeline.ingest_pipeline import ingest_upload
from pipeline.rag_pipeline import answer_question
from pipeline.results import ChunkView, DocumentSummary, RagAnswer
from storage.vector_store import get_document_chunks, list_documents


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Flush queued Langfuse spans when the server stops.

    Args:
        _: The FastAPI app (unused).

    Yields:
        Control to FastAPI while the server runs.
    """
    yield
    get_langfuse().flush()


app = FastAPI(
    title="Chatbot 104: ask your technical documents",
    description="Structured (heading-based) chunking, BM25 + cosine retrieval fused with RRF, gpt-5-nano, Langfuse tracing.",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """Serve the single-page UI.

    Returns:
        ui/index.html.
    """
    return FileResponse(settings.ui_index_file)


@app.get("/api/config")
def ui_config() -> UiConfig:
    """Tell the UI which files it may accept and which models are in use.

    Returns:
        The UI-relevant settings.
    """
    return UiConfig(
        supported_extensions=sorted(CONVERTERS),
        chat_model=settings.chat_model,
        embedding_model=settings.embedding_model,
        top_k=settings.top_k,
        h2_max_chars=settings.h2_max_chars,
    )


@app.get("/api/documents")
def documents() -> list[DocumentSummary]:
    """List the indexed documents.

    Returns:
        One summary per document, with its chunk count.
    """
    return [DocumentSummary(**summary) for summary in list_documents()]


@app.post("/api/documents")
def upload_documents(files: list[UploadFile] = File(...)) -> list[UploadOutcome]:
    """Ingest one or more uploaded files.

    Each file succeeds or fails on its own: one unreadable PDF doesn't stop
    the others, and its error is reported next to its name.

    Args:
        files: The files from the drop zone / file picker.

    Returns:
        One outcome per file: its chunking report, or the error message.
    """
    outcomes = []
    for upload in files:
        name = upload.filename or "unnamed"
        try:
            outcomes.append(UploadOutcome(file=name, report=ingest_upload(name, upload.file.read())))
        except ValueError as error:
            outcomes.append(UploadOutcome(file=name, error=str(error)))
    return outcomes


@app.get("/api/documents/{source_file}/chunks")
def document_chunks(source_file: str) -> list[ChunkView]:
    """Show how one document was chunked.

    Args:
        source_file: The document's file name.

    Returns:
        Its chunks in reading order, with their structural metadata.
    """
    return [ChunkView.from_document(chunk) for chunk in get_document_chunks(source_file)]


@app.delete("/api/documents/{source_file}")
def delete_document(source_file: str) -> DeleteOutcome:
    """Remove a document and its chunks.

    Args:
        source_file: The document's file name.

    Returns:
        How many chunks were deleted.
    """
    return DeleteOutcome(source_file=source_file, deleted_chunks=remove_document(source_file))


@app.post("/api/ask")
def ask(request: AskRequest) -> RagAnswer:
    """Answer a question from the indexed documents.

    Args:
        request: The question and the browser's session id.

    Returns:
        The answer, its sources with their retrieval ranks, and the trace link.
    """
    return answer_question(request.question, session_id=request.session_id)


def serve() -> None:
    """Start the web server on HOST:PORT (blocks until stopped)."""
    uvicorn.run(app, host=settings.host, port=settings.port)
