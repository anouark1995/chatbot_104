"""Upload the edge-case questions to Langfuse as a dataset (run once, or after editing them).

    python -m demo.build_dataset
"""

from evaluation.dataset_builder import upload_edge_case_dataset

print(f"Uploaded {upload_edge_case_dataset()} items to Langfuse.")
