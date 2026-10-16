"""Langfuse setup: the client, and a LangChain callback that traces every step."""

import os
from functools import lru_cache

import certifi
from langfuse import Langfuse, get_client
from langfuse.langchain import CallbackHandler

from config.settings import settings


@lru_cache(maxsize=1)
def get_langfuse() -> Langfuse:
    """Configure and return the Langfuse client (once per process).

    Two environment fixes happen before the client is created:
      * SSL_CERT_FILE -> certifi's bundle. Langfuse exports spans through
        OpenTelemetry, which verifies TLS against the system OpenSSL store.
        The python.org macOS installer leaves that store empty, so without
        this every export fails silently: answers work, traces never arrive.
      * LANGFUSE_* variables from settings, so keys live only in .env.

    Returns:
        The Langfuse client singleton.
    """
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    os.environ.setdefault("LANGFUSE_PUBLIC_KEY", settings.langfuse_public_key)
    os.environ.setdefault("LANGFUSE_SECRET_KEY", settings.langfuse_secret_key)
    os.environ.setdefault("LANGFUSE_BASE_URL", settings.langfuse_base_url)
    os.environ.setdefault("LANGFUSE_HOST", settings.langfuse_base_url)
    return get_client()


def new_trace_handler() -> CallbackHandler:
    """Create a LangChain callback handler that records a run in Langfuse.

    Passed in a chain's `config={"callbacks": [...]}`, it turns every nested
    runnable (both retrievers, RRF, the prompt, the LLM call with tokens and
    cost) into a span of one trace. Use one handler per question so
    `last_trace_id` identifies that question's trace.

    Returns:
        A fresh CallbackHandler bound to the configured client.
    """
    get_langfuse()
    return CallbackHandler()
