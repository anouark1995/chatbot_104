"""BM25 keyword ranking, as a LangChain retriever."""

import re

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from rank_bm25 import BM25Okapi

from config.settings import settings

TOKEN = re.compile(settings.bm25_token_pattern)


class BM25ChunkRetriever(BaseRetriever):
    """Rank chunks by BM25: shared words, weighted by how rare they are.

    BM25 is what finds exact identifiers an embedding can blur: `nbf`,
    `smallserial`, `UV_COMPILE_BYTECODE`, `application/problem+json`.

    Why not langchain_community's BM25Retriever? Its default tokenizer is
    `str.split`, so "bigint?" never matches "bigint", and the package is
    being sunset. This is the same idea with a proper tokenizer.

    The index is built per question from the chunks it is given. For a few
    hundred chunks that takes milliseconds and means BM25 can never be out of
    sync with Chroma after an upload or delete.

    Attributes:
        chunks: The corpus to rank (every stored chunk).
        k: How many top-scoring chunks to return.
    """

    chunks: list[Document]
    k: int = settings.candidates_per_retriever

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        """Score every chunk against the query and return the best k.

        Args:
            query: The user's question.
            run_manager: LangChain callback manager (used by tracing).

        Returns:
            Up to k chunks with a positive BM25 score, best first, each with
            `bm25_score` added to its metadata. Chunks sharing no word with
            the question are left out, so they get no RRF credit from BM25.
        """
        index = BM25Okapi([_tokenize(chunk.page_content) for chunk in self.chunks], k1=settings.bm25_k1, b=settings.bm25_b)
        scores = index.get_scores(_tokenize(query))
        ranked = sorted(zip(self.chunks, scores), key=lambda pair: pair[1], reverse=True)
        return [
            Document(page_content=chunk.page_content, metadata={**chunk.metadata, "bm25_score": float(score)}, id=chunk.id)
            for chunk, score in ranked[: self.k]
            if score > 0
        ]


def _tokenize(text: str) -> list[str]:
    """Lower-case a text and split it into word tokens.

    Args:
        text: Any text.

    Returns:
        The tokens, e.g. "What's BIGINT's range?" -> ["what", "s", "bigint", "s", "range"].
    """
    return TOKEN.findall(text.lower())
