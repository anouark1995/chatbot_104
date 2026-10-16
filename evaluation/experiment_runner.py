"""Run the Langfuse dataset through the real pipeline and score every answer."""

from datetime import datetime, timezone

from langfuse.experiment import ExperimentResult

from config.settings import settings
from evaluation.evaluators import mentions_evaluator, refusal_evaluator, retrieval_evaluator, section_evaluator
from observability.tracing import get_langfuse
from pipeline.rag_pipeline import answer_question

BOOLEAN_SCORES = ("refusal_correct", "retrieval_hit", "section_hit", "mentions_key_facts")


def run_edge_case_experiment() -> str:
    """Answer every dataset question, score it, and report the results.

    Each question runs through `answer_question`, exactly as from the UI, so
    every case also produces a full trace, linked to the dataset run. In
    Langfuse: Datasets -> chatbot-104-edge-cases -> Runs lets you compare runs,
    e.g. before and after changing TOP_K or H2_MAX_CHARS.

    Returns:
        A plain-text summary: pass rate per score, then every failure.
    """
    client = get_langfuse()
    dataset = client.get_dataset(settings.dataset_name)
    run_name = f"top{settings.top_k}-h2max{settings.h2_max_chars}-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    result = dataset.run_experiment(
        name=settings.experiment_name,
        run_name=run_name,
        description=f"BM25 + cosine -> RRF(k={settings.rrf_k}) top {settings.top_k} -> {settings.chat_model}",
        task=_answer_dataset_item,
        evaluators=[refusal_evaluator, retrieval_evaluator, section_evaluator, mentions_evaluator],
        max_concurrency=settings.experiment_concurrency,
    )
    client.flush()
    return _summarise(run_name, result, expected_items=len(dataset.items))


def _answer_dataset_item(*, item: object, **kwargs: object) -> dict:
    """The experiment task: answer one dataset question with the real pipeline.

    Args:
        item: The Langfuse dataset item; its input holds the question.
        **kwargs: Other fields Langfuse passes; unused.

    Returns:
        What the evaluators need: the answer, the refusal flag, and which
        files and sections reached the prompt.
    """
    result = answer_question(item.input["question"], session_id=settings.experiment_name)
    return {
        "answer": result.answer,
        "found_in_documents": result.found_in_documents,
        "source_files": sorted({source.source_file for source in result.sources}),
        "section_paths": [source.section_path for source in result.sources],
        "latency_ms": result.latency_ms,
    }


def _summarise(run_name: str, result: ExperimentResult, expected_items: int) -> str:
    """Turn an experiment result into a readable report.

    Args:
        run_name: The dataset run's name.
        result: What run_experiment returned.
        expected_items: How many items the dataset has (to spot crashed cases).

    Returns:
        The report text.
    """
    lines = [f"=== {run_name} ===", f"cases run: {len(result.item_results)}/{expected_items}"]
    for score in BOOLEAN_SCORES:
        values = [e.value for r in result.item_results for e in r.evaluations if e.name == score]
        if values:
            lines.append(f"  {score:20} {sum(values)}/{len(values)}  ({100 * sum(values) / len(values):.0f}%)")

    latencies = sorted(r.output["latency_ms"] for r in result.item_results if r.output)
    if latencies:
        lines.append(f"  median latency       {latencies[len(latencies) // 2] / 1000:.1f}s")

    failures = [
        f"  x [{r.item.metadata['category']}] {r.item.input['question']!r}\n      {e.name}: {e.comment}"
        for r in result.item_results
        for e in r.evaluations
        if not e.value
    ]
    lines += ["", "failures:" if failures else "no failures", *failures]
    if result.dataset_run_url:
        lines += ["", f"Langfuse: {result.dataset_run_url}"]
    return "\n".join(lines)
