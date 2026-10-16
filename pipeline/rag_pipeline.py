"""Answering: question -> hybrid retrieval -> RRF top-k -> gpt-5-nano, all traced."""

import time
from operator import itemgetter

from langchain_core.documents import Document
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough
from langfuse import propagate_attributes

from config.settings import settings
from generation.context_formatter import format_context
from generation.llm import build_answer_model
from generation.prompt import build_answer_prompt
from observability.tracing import get_langfuse, new_trace_handler
from pipeline.results import RagAnswer, SourceChunk
from retrieval.hybrid_retriever import build_hybrid_retriever
from storage.vector_store import get_all_chunks


def answer_question(question: str, session_id: str | None = None) -> RagAnswer:
    """Answer a question from the uploaded documents only.

    Two cases are answered without calling any model: an empty question and
    an empty document store. Everything else runs the traced chain built by
    `_build_chain`.

    Args:
        question: The user's question (trimmed and capped at MAX_QUESTION_CHARS).
        session_id: Groups the traces of one UI session in Langfuse.

    Returns:
        The answer, whether it came from the documents, the sources that were
        sent to the model (with their BM25/cosine/RRF ranks) and the trace link.
    """
    started = time.perf_counter()
    question = question.strip()[: settings.max_question_chars]
    if not question:
        return _direct_reply(question, settings.empty_question_message, started)

    chunks = get_all_chunks()
    if not chunks:
        return _direct_reply(question, settings.no_documents_message, started)

    handler = new_trace_handler()
    with propagate_attributes(trace_name=settings.trace_name, session_id=session_id, tags=["hybrid-rrf", settings.chat_model]):
        result = _build_chain(chunks).invoke(
            {"question": question}, config={"callbacks": [handler], "run_name": settings.trace_name}
        )

    reply = result["answer"]
    cited = set(reply.cited_sources) if reply.found_in_documents else set()
    trace_id = handler.last_trace_id
    return RagAnswer(
        question=question,
        answer=reply.answer if reply.found_in_documents else settings.refusal_message,
        found_in_documents=reply.found_in_documents,
        sources=[SourceChunk.from_document(n, chunk, n in cited) for n, chunk in enumerate(result["sources"], start=1)],
        trace_id=trace_id,
        trace_url=get_langfuse().get_trace_url(trace_id=trace_id) if trace_id else None,
        latency_ms=round((time.perf_counter() - started) * 1000),
    )


def _build_chain(chunks: list[Document]) -> Runnable:
    """Assemble the RAG chain as one LangChain runnable.

        {"question"}
          -> + sources : hybrid retrieval (BM25 || cosine -> RRF top-k)
          -> + context : sources formatted as [1]..[k]
          -> + answer  : prompt -> gpt-5-nano -> GroundedAnswer

    Each `assign` keeps the earlier keys, so the final dict holds the
    question, the sources and the answer together.

    Args:
        chunks: The whole corpus, for BM25.

    Returns:
        The chain; invoke it with {"question": ...}.
    """
    return (
        RunnablePassthrough.assign(sources=itemgetter("question") | build_hybrid_retriever(chunks))
        | RunnablePassthrough.assign(context=itemgetter("sources") | RunnableLambda(format_context, name="format_context"))
        | RunnablePassthrough.assign(answer=build_answer_prompt() | build_answer_model())
    )


def _direct_reply(question: str, message: str, started: float) -> RagAnswer:
    """Build an answer that needed no retrieval or model call.

    Args:
        question: The (cleaned) question.
        message: The fixed reply, e.g. "No documents have been uploaded yet."
        started: perf_counter() at the start of the request.

    Returns:
        A RagAnswer with no sources and no trace.
    """
    return RagAnswer(
        question=question,
        answer=message,
        found_in_documents=False,
        sources=[],
        trace_id=None,
        trace_url=None,
        latency_ms=round((time.perf_counter() - started) * 1000),
    )
