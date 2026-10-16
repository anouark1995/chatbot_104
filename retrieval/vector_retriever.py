"""Cosine-similarity ranking over the Chroma embeddings, as a LangChain retriever."""

from langchain_chroma import Chroma
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from config.settings import settings


class CosineChunkRetriever(BaseRetriever):
    """Rank chunks by the cosine similarity of their embedding to the question's.

    Cosine finds chunks that mean the same thing in different words
    ("how big can an integer get" -> the bigint range table), which BM25
    can't.

    Attributes:
        vector_store: The Chroma store (created with cosine distance).
        k: How many nearest chunks to return.
    """

    vector_store: Chroma
    k: int = settings.candidates_per_retriever

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        """Embed the query and return the k most similar chunks.

        Args:
            query: The user's question.
            run_manager: LangChain callback manager (used by tracing).

        Returns:
            Up to k chunks, most similar first, each with `cosine_similarity`
            (1 - Chroma's cosine distance) added to its metadata.
        """
        hits = self.vector_store.similarity_search_with_score(query, k=self.k)
        return [
            Document(page_content=chunk.page_content, metadata={**chunk.metadata, "cosine_similarity": 1 - distance}, id=chunk.id)
            for chunk, distance in hits
        ]
