"""The chat model that writes the answer."""

from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI

from config.settings import settings
from generation.answer_schema import GroundedAnswer


def build_answer_model() -> Runnable:
    """Build gpt-5-nano, constrained to reply as a GroundedAnswer.

    `with_structured_output` uses OpenAI's JSON-schema mode, so the reply is
    always valid JSON for GroundedAnswer and arrives as a parsed object.

    Returns:
        A runnable taking prompt messages and returning a GroundedAnswer.
    """
    model = ChatOpenAI(
        model=settings.chat_model,
        reasoning_effort=settings.reasoning_effort,
        api_key=settings.openai_api_key or None,
        timeout=settings.request_timeout_seconds,
        max_retries=settings.max_retries,
    )
    return model.with_structured_output(GroundedAnswer).with_config(run_name="answer_generation")
