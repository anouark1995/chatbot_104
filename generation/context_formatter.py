"""Lay out the retrieved chunks as numbered sources for the prompt."""

from langchain_core.documents import Document


def format_context(chunks: list[Document]) -> str:
    """Number the chunks [1]..[n] so the model can cite them.

    The numbers match the order of `chunks`, which is also the order the UI
    shows them in, so "[2]" in an answer points at the second source card.

    Args:
        chunks: The fused top-k chunks, best first.

    Returns:
        One block per chunk: a "[n] title (file)" header followed by the chunk
        text, which itself starts with the section path.
    """
    return "\n\n---\n\n".join(
        f"[{number}] {chunk.metadata['document_title']} ({chunk.metadata['source_file']})\n{chunk.page_content}"
        for number, chunk in enumerate(chunks, start=1)
    )
