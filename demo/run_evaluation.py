"""Run every dataset question through the pipeline, score the answers, print a report.

    python -m demo.run_evaluation
"""

from evaluation.experiment_runner import run_edge_case_experiment

print(run_edge_case_experiment())
