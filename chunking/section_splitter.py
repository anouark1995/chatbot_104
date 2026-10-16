"""Cut markdown into sections at chosen heading levels, ignoring code blocks.

Why not LangChain's MarkdownHeaderTextSplitter? It strips leading whitespace
from every line inside code blocks, which destroys Python/YAML indentation,
and these documents are full of code. This splitter keeps every line as is.
"""

import re
from dataclasses import dataclass

HEADING_LINE = re.compile(r"^ {0,3}(#{1,6})\s+(.+?)(?:\s+#+)?\s*$")
CODE_FENCE = re.compile(r"^\s*(```|~~~)")
MARKDOWN_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
BOLD = re.compile(r"(\*\*|__)(.+?)\1")


@dataclass(frozen=True)
class Section:
    """One slice of a markdown document.

    Attributes:
        level: Heading level that opened the section (1 for `#`, 2 for `##`, ...),
            or 0 for the preamble: text that comes before the first split heading.
        heading: The cleaned heading text ("" for the preamble).
        text: The full section, heading line included, exactly as in the source.
    """

    level: int
    heading: str
    text: str

    @property
    def body(self) -> str:
        """The section text without its heading line.

        Returns:
            Everything after the first line for a headed section, or the whole
            text for the preamble.
        """
        if self.level == 0:
            return self.text
        _, _, rest = self.text.partition("\n")
        return rest


def split_into_sections(markdown: str, levels: tuple[int, ...]) -> list[Section]:
    """Split markdown at every heading whose level is in `levels`.

    Headings of other levels stay inside the section as ordinary text: split
    at (1, 2) and an H3 is just part of its H2 section. Lines inside ``` or
    ~~~ code fences are never treated as headings, so a `# comment` in a
    Dockerfile or a shell script doesn't start a new section.

    Args:
        markdown: The document (or a section of it) to split.
        levels: Heading levels that start a new section, e.g. (1, 2) or (3,).

    Returns:
        Sections in document order. Text before the first matching heading
        becomes a level-0 preamble section (omitted if it is blank).
    """
    sections: list[Section] = []
    level, heading, lines = 0, "", []
    fence: str | None = None

    for line in markdown.split("\n"):
        fence_match = CODE_FENCE.match(line)
        if fence_match and fence is None:
            fence = fence_match.group(1)
        elif fence_match and fence_match.group(1) == fence:
            fence = None
        elif fence is None and (heading_match := HEADING_LINE.match(line)):
            if len(heading_match.group(1)) in levels:
                sections.append(Section(level, heading, "\n".join(lines).strip("\n")))
                level, heading, lines = len(heading_match.group(1)), _clean_heading(heading_match.group(2)), []
        lines.append(line)

    sections.append(Section(level, heading, "\n".join(lines).strip("\n")))
    return [s for s in sections if s.level or s.text.strip()]


def _clean_heading(raw: str) -> str:
    """Turn a raw markdown heading into plain text for metadata.

    "**3.1. Members of a Problem Details Object**" -> "3.1. Members of a Problem Details Object"
    "8.1. Numeric Types [#](#DATATYPE-NUMERIC)"   -> "8.1. Numeric Types"

    Args:
        raw: The heading text after the leading `#`s.

    Returns:
        The heading with links, bold markers, lone "#" permalinks and extra
        spaces removed. Single `*`/`_` are kept: they are usually part of a
        name (`requires_python`), not italics.
    """
    text = BOLD.sub(r"\2", MARKDOWN_LINK.sub(r"\1", raw))
    return " ".join(word for word in text.split() if word != "#")
