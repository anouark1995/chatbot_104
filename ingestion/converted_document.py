"""The common shape every file converter returns: markdown plus a title hint."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ConvertedDocument:
    """A source file normalised to markdown, ready for structured chunking.

    Attributes:
        markdown: The document body as markdown. Headings are `#`-prefixed lines,
            code sits in ``` fences and tables are pipe tables, whatever the
            original format was.
        title_hint: A title found in the file's own metadata (HTML <title>,
            PDF metadata), or None. Used only if the markdown has no H1.
    """

    markdown: str
    title_hint: str | None
