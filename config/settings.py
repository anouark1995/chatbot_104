"""Every constant and tunable knob in the project, defined exactly once.

Rule 4 of requirements.md: nothing is hard-coded anywhere else. Every module
does `from config.settings import settings` and reads what it needs.

Each value can be overridden from .env by its upper-case name, e.g.
TOP_K=8 or H2_MAX_CHARS=600. Restart the server after changing one.
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed, validated project configuration loaded from defaults + .env."""

    model_config = SettingsConfigDict(env_file=ROOT_DIR / ".env", extra="ignore")

    # --- secrets (read from .env, never hard-coded) -------------------------
    openai_api_key: str = ""
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_base_url: str = "https://cloud.langfuse.com"

    # --- paths ----------------------------------------------------------------
    chroma_path: Path = ROOT_DIR / "data" / "chroma"
    upload_dir: Path = ROOT_DIR / "data" / "uploads"
    sample_docs_dir: Path = ROOT_DIR / "sample_docs"
    ui_index_file: Path = ROOT_DIR / "ui" / "index.html"

    # --- models ---------------------------------------------------------------
    chat_model: str = "gpt-5-nano"
    # gpt-5-nano is a reasoning model: it only accepts the default temperature,
    # so the knob we turn is how long it thinks before answering.
    reasoning_effort: str = "low"
    embedding_model: str = "text-embedding-3-small"
    request_timeout_seconds: float = 60.0
    max_retries: int = 2

    # --- vector store ---------------------------------------------------------
    collection_name: str = "chatbot_104_chunks"
    # Chroma's default distance is L2. Cosine makes the score independent of
    # vector length, and the requirement is "rank by cosine similarity".
    chroma_distance: str = "cosine"

    # --- structured chunking --------------------------------------------------
    # A document is first cut at H1/H2 headings. An H2 section longer than
    # H2_MAX_CHARS is cut again at its H3 headings.
    split_heading_levels: tuple[int, ...] = (1, 2)
    subsplit_heading_levels: tuple[int, ...] = (3,)
    subsplit_parent_level: int = 2
    h2_max_chars: int = 400
    # Safety net: a section still longer than this after the heading splits
    # (e.g. a huge H3, or a .txt with no headings at all) is cut by size.
    chunk_size: int = 1500
    chunk_overlap: int = 150
    # Joins headings into a chunk's section path: "Guide > Install > Linux".
    breadcrumb_separator: str = " > "

    # --- retrieval ------------------------------------------------------------
    # Each retriever (BM25 and cosine) returns this many candidates; RRF fuses
    # the two ranked lists and keeps the best TOP_K for the prompt.
    candidates_per_retriever: int = 20
    top_k: int = 5
    # RRF constant from Cormack et al. (2009): score = sum(1 / (RRF_K + rank)).
    # 60 is the value from the paper and the de-facto default everywhere.
    rrf_k: int = 60
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    # BM25 sees words, not characters: lower-cased runs of letters/digits/_.
    bm25_token_pattern: str = r"\w+"

    # --- ingestion ------------------------------------------------------------
    max_upload_bytes: int = 20_000_000
    # HTML pages carry navigation, headers and footers. The first selector that
    # matches is treated as the article body; elements matching the noise
    # selectors are removed from it (.navheader/.navfooter: DocBook prev/next bars).
    html_content_selectors: tuple[str, ...] = ("main", "article", "[role=main]", "#docContent", "#content", "body")
    html_noise_selectors: tuple[str, ...] = (
        "script", "style", "nav", "header", "footer", "aside", "form", "noscript", ".navheader", ".navfooter",
    )
    # Plain-text files with numbered headings ("4.1.  Registered Claim Names")
    # get those lines promoted to markdown headings so they can be chunked by
    # structure too. Depth = number of numeric parts, plus this offset (so
    # "4." becomes ##, "4.1." becomes ###).
    numbered_heading_pattern: str = r"^((?:Appendix [A-Z]|\d+)(?:\.\d+)*)\.\s+[A-Z\"'(].*$"
    numbered_heading_level_offset: int = 1

    # --- answers --------------------------------------------------------------
    max_question_chars: int = 2000
    refusal_message: str = "I couldn't find the answer to that in the uploaded documents."
    no_documents_message: str = "No documents have been uploaded yet. Upload a document first, then ask about it."
    empty_question_message: str = "Please type a question."

    # --- observability + evaluation -----------------------------------------
    trace_name: str = "chatbot-104-question"
    ingest_trace_name: str = "chatbot-104-ingest"
    dataset_name: str = "chatbot-104-edge-cases"
    experiment_name: str = "chatbot-104-hybrid-rag"
    experiment_concurrency: int = 3

    # --- web server -----------------------------------------------------------
    host: str = "127.0.0.1"
    port: int = 8104


settings = Settings()
