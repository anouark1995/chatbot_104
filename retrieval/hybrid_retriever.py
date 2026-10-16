"""Hybrid retrieval: BM25 and cosine run side by side, RRF merges them."""

from langchain_core.documents import Document
from langchain_core.runnables import Runnable, RunnableLambda, RunnableParallel

from config.settings import settings
from retrieval.bm25_retriever import BM25ChunkRetriever
from retrieval.rrf import reciprocal_rank_fusion
from retrieval.vector_retriever import CosineChunkRetriever
from storage.vector_store import get_vector_store


def build_hybrid_retriever(chunks: list[Document]) -> Runnable[str, list[Document]]:
    """Build the question -> top-k chunks retrieval runnable.

        question --+--> BM25 (keywords)  --+
                   |                       +--> RRF --> top TOP_K chunks
                   +--> cosine (meaning) --+

    RunnableParallel runs both retrievers at the same time (in a thread pool)
    and hands RRF a dict {"bm25": [...], "vector": [...]}. Each step is a
    named LangChain run, so each shows up as its own span in Langfuse.

    Args:
        chunks: The full corpus, for BM25's term statistics.

    Returns:
        A runnable taking the question string and returning the fused chunks.
    """
    both = RunnableParallel(
        bm25=BM25ChunkRetriever(chunks=chunks).with_config(run_name="bm25_retriever"),
        vector=CosineChunkRetriever(vector_store=get_vector_store()).with_config(run_name="cosine_retriever"),
    )
    fusion = RunnableLambda(reciprocal_rank_fusion, name=f"rrf_fusion_top_{settings.top_k}")
    return (both | fusion).with_config(run_name="hybrid_retrieval")
