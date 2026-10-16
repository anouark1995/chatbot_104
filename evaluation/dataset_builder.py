"""Upload the edge cases to a Langfuse dataset."""

import hashlib

from config.settings import settings
from evaluation.edge_cases import EDGE_CASES
from observability.tracing import get_langfuse


def upload_edge_case_dataset() -> int:
    """Create (or update) the Langfuse dataset from EDGE_CASES.

    Each item gets a stable id derived from its question, so running this
    again updates the existing items instead of creating duplicates.

    Returns:
        The number of items uploaded.
    """
    client = get_langfuse()
    client.create_dataset(
        name=settings.dataset_name,
        description="Questions about the four sample_docs files: table, code, PDF and numbered-heading "
        "lookups, typos, another language, false premises, and questions the bot must refuse.",
    )
    for case in EDGE_CASES:
        client.create_dataset_item(
            dataset_name=settings.dataset_name,
            id=hashlib.sha256(f"{settings.dataset_name}:{case['question']}".encode()).hexdigest()[:32],
            input={"question": case["question"]},
            expected_output={
                key: case[key] for key in ("should_answer", "expected_files", "expected_section", "must_mention")
            },
            metadata={"category": case["category"]},
        )
    client.flush()
    return len(EDGE_CASES)
