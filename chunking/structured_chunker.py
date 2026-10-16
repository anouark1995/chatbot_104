"""Structured chunking: one chunk per heading section, with rich metadata.

The rule (from the project brief):
  1. cut the document at its H1 and H2 headings;
  2. an H2 section longer than H2_MAX_CHARS (400) is cut again at its H3 headings;
     the text between the H2 heading and its first H3 becomes an "h2-intro" chunk;
  3. safety net: anything still longer than CHUNK_SIZE (a giant H3, or a .txt
     with no headings) is cut by size on paragraph boundaries, and the parts
     are numbered "1/3", "2/3", ... so they can be traced back to their section.

Each chunk carries its place in the document (title, H1/H2/H3, breadcrumb path)
both in its metadata (for filtering and for showing sources) and in its text
(so BM25 and the embedding both "see" which section it came from).
"""

import hashlib
import re
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

from chunking.section_splitter import Section, split_into_sections
from config.settings import settings

SIZE_SPLITTER = RecursiveCharacterTextSplitter.from_language(
    Language.MARKDOWN, chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
)
TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$", re.MULTILINE)
CODE_FENCE = re.compile(r"^\s*(```|~~~)", re.MULTILINE)


@dataclass(frozen=True)
class StructuredPiece:
    """A heading-delimited piece of a document, before size splitting.

    Attributes:
        headings: Heading text by level for this piece, e.g. {1: "Guide", 2: "Install", 3: "Linux"}.
        chunk_level: Which rule produced it: "preamble", "h1", "h2", "h2-intro" or "h3".
        text: The markdown of the piece, heading line included.
    """

    headings: dict[int, str]
    chunk_level: str
    text: str


def chunk_document(markdown: str, title: str, source_file: str, file_type: str) -> list[Document]:
    """Turn a markdown document into structured chunks ready for Chroma.

    Args:
        markdown: The document converted to markdown.
        title: The document title (stored on every chunk).
        source_file: The file name, used to group, list and delete chunks.
        file_type: The original extension without the dot, e.g. "pdf".

    Returns:
        LangChain Documents in reading order. `page_content` is the breadcrumb
        line plus the chunk text; `metadata` holds the structure fields
        listed in `_build_chunk`, and `id` is a stable chunk id.
    """
    document_key = hashlib.sha1(source_file.encode()).hexdigest()[:12]
    chunks: list[Document] = []
    for piece in _structured_pieces(markdown):
        parts = SIZE_SPLITTER.split_text(piece.text) if len(piece.text) > settings.chunk_size else [piece.text]
        for part_number, part_text in enumerate(parts, start=1):
            chunks.append(
                _build_chunk(
                    piece=piece,
                    text=part_text,
                    part=f"{part_number}/{len(parts)}",
                    chunk_id=f"{document_key}-{len(chunks):04d}",
                    title=title,
                    source_file=source_file,
                    file_type=file_type,
                )
            )
    return chunks


def _structured_pieces(markdown: str) -> list[StructuredPiece]:
    """Apply the H1/H2 cut, then the H3 re-cut for long H2 sections.

    Args:
        markdown: The whole document.

    Returns:
        The heading-delimited pieces in order. A heading with no text under it
        produces no piece: it would match questions by title and then
        contribute nothing to the answer.
    """
    pieces: list[StructuredPiece] = []
    trail: dict[int, str] = {}

    for section in split_into_sections(markdown, settings.split_heading_levels):
        if section.level:
            trail = {level: heading for level, heading in trail.items() if level < section.level}
            trail[section.level] = section.heading

        too_long = section.level == settings.subsplit_parent_level and len(section.text) > settings.h2_max_chars
        subsections = split_into_sections(section.text, settings.subsplit_heading_levels) if too_long else []
        if not any(sub.level for sub in subsections):
            # Short enough, or long but with no H3 to cut at: keep it whole
            # (the size safety net in chunk_document handles the long case).
            if section.body.strip():
                pieces.append(StructuredPiece(dict(trail), f"h{section.level}" if section.level else "preamble", section.text))
            continue

        for sub in subsections:
            if sub.level and sub.body.strip():
                pieces.append(StructuredPiece({**trail, sub.level: sub.heading}, f"h{sub.level}", sub.text))
            elif not sub.level and Section(section.level, section.heading, sub.text).body.strip():
                # The text between the H2 heading and its first H3. Viewed as a
                # headed section, its body excludes the H2 line, so an H2 directly
                # followed by an H3 doesn't produce a heading-only chunk.
                pieces.append(StructuredPiece(dict(trail), f"h{section.level}-intro", sub.text))

    return pieces


def _build_chunk(
    *, piece: StructuredPiece, text: str, part: str, chunk_id: str, title: str, source_file: str, file_type: str
) -> Document:
    """Wrap one chunk's text in a Document with its structural metadata.

    Chroma metadata values must be str/int/float/bool (no None, no lists), so
    missing headings are stored as "".

    Args:
        piece: The structured piece the text came from.
        text: The chunk text (the whole piece, or one size-split part of it).
        part: "n/m": which size-split part of the section this is ("1/1" if whole).
        chunk_id: Stable id, unique across the collection.
        title: Document title.
        source_file: File name.
        file_type: Original extension.

    Returns:
        The chunk as a LangChain Document.
    """
    section_path = settings.breadcrumb_separator.join(piece.headings[level] for level in sorted(piece.headings)) or title
    metadata = {
        "chunk_id": chunk_id,
        "document_title": title,
        "source_file": source_file,
        "file_type": file_type,
        "section_path": section_path,
        "section": piece.headings[max(piece.headings)] if piece.headings else title,
        "h1": piece.headings.get(1, ""),
        "h2": piece.headings.get(2, ""),
        "h3": piece.headings.get(3, ""),
        "chunk_level": piece.chunk_level,
        "part": part,
        "char_count": len(text),
        "has_code": bool(CODE_FENCE.search(text)),
        "has_table": bool(TABLE_ROW.search(text)),
    }
    # The first line tells BM25 and the embedding where the chunk lives. When
    # the H1 *is* the title, the path already starts with it: don't repeat it.
    location = section_path if piece.headings.get(1) == title or section_path == title else (
        f"{title}{settings.breadcrumb_separator}{section_path}"
    )
    page_content = f"{location}\n\n{text}"
    return Document(page_content=page_content, metadata=metadata, id=chunk_id)
