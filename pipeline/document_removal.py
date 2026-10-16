"""Removing a document: its chunks from Chroma and its uploaded file from disk."""

from pathlib import Path

from config.settings import settings
from storage.vector_store import delete_document_chunks


def remove_document(source_file: str) -> int:
    """Delete a document from the index and from the upload folder.

    Args:
        source_file: The document's file name, as listed in the UI.

    Returns:
        How many chunks were deleted (0 if the document wasn't indexed).
    """
    name = Path(source_file).name
    deleted = delete_document_chunks(name)
    (settings.upload_dir / name).unlink(missing_ok=True)
    return deleted
