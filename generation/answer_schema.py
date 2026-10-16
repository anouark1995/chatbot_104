"""The structured shape the model must answer in."""

from pydantic import BaseModel, Field


class GroundedAnswer(BaseModel):
    """An answer plus the model's own account of where it came from.

    Asking for a structured reply (instead of free text) lets the code tell
    an answer from a refusal without string matching, and lets the UI
    highlight exactly which sources were used.
    """

    answer: str = Field(description="The answer in markdown, with [n] citations after the sentences they support.")
    found_in_documents: bool = Field(
        description="True only if the sources contain the information needed to answer, fully or partly."
    )
    cited_sources: list[int] = Field(description="The [n] numbers of the sources the answer actually uses.")
