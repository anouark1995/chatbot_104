"""Reciprocal Rank Fusion: merge several ranked lists into one."""

from collections import defaultdict

from langchain_core.documents import Document

from config.settings import settings


def reciprocal_rank_fusion(ranked_lists: dict[str, list[Document]]) -> list[Document]:
    """Fuse ranked lists of chunks with RRF and keep the best TOP_K.

    Each list gives every chunk it contains a score of 1 / (RRF_K + rank),
    rank starting at 1; a chunk's fused score is the sum over all lists.
    Only ranks matter, not raw scores, which is why RRF can combine BM25
    scores (unbounded) with cosine similarities (-1..1) without any scaling.
    A chunk ranked well by both retrievers beats one ranked first by only one.

    Example with RRF_K=60: rank 1 in BM25 and rank 3 in cosine
    -> 1/61 + 1/63 = 0.0323; rank 1 in BM25 only -> 1/61 = 0.0164.

    Args:
        ranked_lists: Retriever name -> its chunks, best first,
            e.g. {"bm25": [...], "vector": [...]}.

    Returns:
        Up to TOP_K chunks, best fused score first. Each one's metadata keeps
        everything the retrievers added (bm25_score, cosine_similarity) plus
        `<name>_rank` for every list it appeared in and its `rrf_score`.
    """
    fused: dict[str, Document] = {}
    scores: dict[str, float] = defaultdict(float)

    for retriever_name, documents in ranked_lists.items():
        for rank, document in enumerate(documents, start=1):
            chunk_id = document.metadata["chunk_id"]
            scores[chunk_id] += 1 / (settings.rrf_k + rank)
            merged = fused.setdefault(chunk_id, Document(page_content=document.page_content, metadata={}, id=chunk_id))
            merged.metadata.update(document.metadata)
            merged.metadata[f"{retriever_name}_rank"] = rank

    best = sorted(scores, key=scores.__getitem__, reverse=True)[: settings.top_k]
    for chunk_id in best:
        fused[chunk_id].metadata["rrf_score"] = scores[chunk_id]
    return [fused[chunk_id] for chunk_id in best]
