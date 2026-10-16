"""HTML -> markdown, keeping only the article body."""

from pathlib import Path

from bs4 import BeautifulSoup
from markdownify import markdownify

from config.settings import settings
from ingestion.converted_document import ConvertedDocument


def convert_html(path: Path) -> ConvertedDocument:
    """Convert an HTML page to markdown, without the site chrome around it.

    Steps:
      1. pick the article body: the first of HTML_CONTENT_SELECTORS that exists
         (<main>, <article>, ... falling back to <body>);
      2. delete navigation, scripts, footers (HTML_NOISE_SELECTORS) and the "#"
         permalink anchors many doc sites put next to every heading;
      3. markdownify with ATX headings (`## Title`), so <h2> becomes `##`,
         <pre> becomes a ``` fence and <table> becomes a pipe table.

    Args:
        path: Location of the .html/.htm file.

    Returns:
        The markdown body and the page's <title>.
    """
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else None

    body = next(node for selector in settings.html_content_selectors if (node := soup.select_one(selector)))
    for noise in body.select(", ".join(settings.html_noise_selectors)):
        noise.decompose()
    for anchor in body.find_all("a"):
        if anchor.get_text(strip=True) == "#":
            anchor.decompose()

    markdown = markdownify(str(body), heading_style="ATX")
    return ConvertedDocument(markdown=markdown, title_hint=title)
