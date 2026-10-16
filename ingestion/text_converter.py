"""Plain text / markdown -> markdown, promoting numbered headings in .txt files."""

import re
from pathlib import Path

from config.settings import settings
from ingestion.converted_document import ConvertedDocument

MARKDOWN_HEADING = re.compile(r"^#{1,6}\s+\S", re.MULTILINE)
NUMBERED_HEADING = re.compile(settings.numbered_heading_pattern, re.MULTILINE)


def convert_text(path: Path) -> ConvertedDocument:
    """Read a .txt/.md file and make sure its headings are markdown headings.

    A file that already has `#` headings (any .md, or a .txt written in
    markdown) is returned unchanged.

    Otherwise the file is scanned for numbered headings written at the start
    of a line, the convention of RFCs, specs and manuals:

        4.  JWT Claims                    ->  ## 4.  JWT Claims
        4.1.  Registered Claim Names      ->  ### 4.1.  Registered Claim Names
        4.1.1.  "iss" (Issuer) Claim      ->  #### 4.1.1.  "iss" (Issuer) Claim

    Indented lines (a table of contents, code samples) are left alone, so
    the TOC doesn't turn into fifty empty sections. A .txt with neither kind
    of heading still works: the chunker then cuts it by size.

    Args:
        path: Location of the .txt/.md file.

    Returns:
        The markdown body. Plain text has no metadata title, so the hint is None.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    if MARKDOWN_HEADING.search(text):
        return ConvertedDocument(markdown=text, title_hint=None)
    return ConvertedDocument(markdown=NUMBERED_HEADING.sub(_promote_heading, text), title_hint=None)


def _promote_heading(match: re.Match[str]) -> str:
    """Prefix a numbered heading line with `#`s matching its depth.

    Args:
        match: A NUMBERED_HEADING match; group 1 is the number, e.g. "4.1.2".

    Returns:
        The same line with the right number of `#` in front.
    """
    depth = match.group(1).count(".") + 1
    return "#" * (depth + settings.numbered_heading_level_offset) + " " + match.group(0)
