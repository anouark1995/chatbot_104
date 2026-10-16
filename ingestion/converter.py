"""Pick the right converter for a file and settle on the document's title."""

from collections.abc import Callable
from pathlib import Path

from chunking.section_splitter import split_into_sections
from ingestion.converted_document import ConvertedDocument
from ingestion.html_converter import convert_html
from ingestion.pdf_converter import convert_pdf
from ingestion.text_converter import convert_text

CONVERTERS: dict[str, Callable[[Path], ConvertedDocument]] = {
    ".pdf": convert_pdf,
    ".html": convert_html,
    ".htm": convert_html,
    ".txt": convert_text,
    ".md": convert_text,
    ".markdown": convert_text,
}


def convert_file(path: Path) -> tuple[str, str]:
    """Convert any supported file to markdown and choose its title.

    Title, in order of preference: the document's first H1 heading, the
    title from the file's metadata, then the file name ("RFC7519-JSON-Web-Token"
    -> "RFC7519 JSON Web Token").

    Args:
        path: The file to convert. Its extension picks the converter.

    Returns:
        (title, markdown).

    Raises:
        ValueError: If the extension has no converter.
    """
    converter = CONVERTERS.get(path.suffix.lower())
    if converter is None:
        raise ValueError(f"Unsupported file type '{path.suffix}'. Supported: {', '.join(sorted(CONVERTERS))}")

    converted = converter(path)
    first_h1 = next((s.heading for s in split_into_sections(converted.markdown, (1,)) if s.level == 1), None)
    title = first_h1 or converted.title_hint or path.stem.replace("-", " ").replace("_", " ")
    # Collapse non-breaking spaces and newlines that HTML/PDF titles often carry.
    return " ".join(title.split()), converted.markdown
