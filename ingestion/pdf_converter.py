"""PDF -> markdown, keeping headings, code blocks and tables."""

from pathlib import Path

import pymupdf
import pymupdf4llm

from ingestion.converted_document import ConvertedDocument


def convert_pdf(path: Path) -> ConvertedDocument:
    """Convert a text-based PDF to markdown with pymupdf4llm.

    pymupdf4llm infers heading levels from font sizes (bigger font -> fewer
    `#`), turns monospaced blocks into ``` fences and detected tables into
    pipe tables. That is exactly the structure the chunker needs.

    Running page headers and footers ("Page 3", the running title) are dropped
    so they don't end up glued into the middle of chunks.

    Args:
        path: Location of the .pdf file.

    Returns:
        The markdown body and the PDF's metadata title, if it has one.
    """
    with pymupdf.open(path) as pdf:
        markdown = pymupdf4llm.to_markdown(pdf, header=False, footer=False)
        title = (pdf.metadata or {}).get("title") or None
    return ConvertedDocument(markdown=markdown, title_hint=title)
