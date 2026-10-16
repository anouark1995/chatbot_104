"""Ingest every file in sample_docs/ into Chroma and print how each was chunked.

    python -m demo.ingest_samples
"""

from config.settings import settings
from pipeline.ingest_pipeline import ingest_directory

for report in ingest_directory(settings.sample_docs_dir):
    print(report.model_dump_json(indent=2))
