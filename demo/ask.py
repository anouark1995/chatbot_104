"""Ask one question from the terminal and print the answer with its sources.

    python -m demo.ask "What is the range of a bigint?"
"""

import sys

from pipeline.rag_pipeline import answer_question

print(answer_question(" ".join(sys.argv[1:])).model_dump_json(indent=2))
