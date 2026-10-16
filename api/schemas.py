"""Request and response bodies that exist only at the HTTP layer."""

from pydantic import BaseModel, Field

from config.settings import settings
from pipeline.results import IngestReport


class AskRequest(BaseModel):
    """A question from the UI."""

    question: str = Field(max_length=settings.max_question_chars)
    session_id: str | None = None


class UploadOutcome(BaseModel):
    """The result for one file of a (possibly multi-file) upload."""

    file: str
    report: IngestReport | None = None
    error: str | None = None


class DeleteOutcome(BaseModel):
    """The result of deleting one document."""

    source_file: str
    deleted_chunks: int


class UiConfig(BaseModel):
    """Settings the UI displays or needs (accepted file types, models, k)."""

    supported_extensions: list[str]
    chat_model: str
    embedding_model: str
    top_k: int
    h2_max_chars: int
