"""Scoring functions: each grades one aspect of one answer.

Langfuse calls every evaluator with keyword arguments (input, output,
expected_output, metadata, ...). Returning None means "not applicable to this
case" and records no score.
"""

from langfuse import Evaluation


def refusal_evaluator(*, output: dict, expected_output: dict, **kwargs: object) -> Evaluation:
    """Did the bot answer when it should, and refuse when it should?

    Args:
        output: The task's output (has `found_in_documents`).
        expected_output: The case's expectations (has `should_answer`).
        **kwargs: Other fields Langfuse passes; unused.

    Returns:
        A boolean `refusal_correct` score with an explanation.
    """
    should, did = expected_output["should_answer"], output["found_in_documents"]
    comment = {
        (True, True): "answered from the documents",
        (False, False): "correctly refused",
        (True, False): "REFUSED a question the documents answer",
        (False, True): "ANSWERED a question the documents don't cover",
    }[(should, did)]
    return Evaluation(name="refusal_correct", value=should == did, data_type="BOOLEAN", comment=comment)


def retrieval_evaluator(*, output: dict, expected_output: dict, **kwargs: object) -> Evaluation | None:
    """Did chunks from every expected file make it into the top-k?

    Args:
        output: The task's output (has `source_files`).
        expected_output: The case's expectations (has `expected_files`).
        **kwargs: Other fields Langfuse passes; unused.

    Returns:
        A boolean `retrieval_hit` score, or None for cases with no expected file.
    """
    expected = set(expected_output["expected_files"])
    if not expected:
        return None
    retrieved = set(output["source_files"])
    return Evaluation(
        name="retrieval_hit",
        value=expected <= retrieved,
        data_type="BOOLEAN",
        comment=f"top-k files: {sorted(retrieved) or 'none'}; expected: {sorted(expected)}",
    )


def section_evaluator(*, output: dict, expected_output: dict, **kwargs: object) -> Evaluation | None:
    """Did a chunk from the expected section make it into the top-k?

    This is the structured-chunking check: if the right heading's chunk is
    retrieved, the section boundaries kept the answer together.

    Args:
        output: The task's output (has `section_paths`).
        expected_output: The case's expectations (has `expected_section`).
        **kwargs: Other fields Langfuse passes; unused.

    Returns:
        A boolean `section_hit` score, or None when no section is expected.
    """
    expected = expected_output["expected_section"]
    if not expected:
        return None
    hit = any(expected.lower() in path.lower() for path in output["section_paths"])
    return Evaluation(
        name="section_hit",
        value=hit,
        data_type="BOOLEAN",
        comment=f"expected a section containing '{expected}'; got: {output['section_paths']}",
    )


def mentions_evaluator(*, output: dict, expected_output: dict, **kwargs: object) -> Evaluation | None:
    """Does the answer contain every required fact?

    Args:
        output: The task's output (has `answer`).
        expected_output: The case's expectations (has `must_mention`;
            "a|b" accepts either spelling).
        **kwargs: Other fields Langfuse passes; unused.

    Returns:
        A boolean `mentions_key_facts` score, or None when nothing is required.
    """
    required = expected_output["must_mention"]
    if not required:
        return None
    answer = output["answer"].lower().replace(",", "")
    missing = [fact for fact in required if not any(alt.lower() in answer for alt in fact.split("|"))]
    return Evaluation(
        name="mentions_key_facts",
        value=not missing,
        data_type="BOOLEAN",
        comment="all present" if not missing else f"missing: {', '.join(missing)}",
    )
