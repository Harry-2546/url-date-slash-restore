"""Restore URLs that an LLM rewrote while copying them (/2026/12/09/ -> /2026-12-09/).

Core (no dependencies):
    SourceIndex, repair, repair_value      -- matcher
    index_messages, repair_completion,
    StreamRepairer                          -- OpenAI Chat Completions wire format
    TextStreamRepairer                      -- any stream of plain text deltas
    index_responses_request, repair_response,
    ResponsesStreamRepairer                 -- OpenAI Responses wire format
    index_anthropic_request, repair_message,
    AnthropicStreamRepairer                 -- Anthropic Messages wire format
Proxy (pip install "url-date-slash-restore[proxy]"):
    url-date-slash-restore-proxy --upstream http://127.0.0.1:8000
Frameworks (optional extras):
    url_date_slash_restore.pydantic_ai_capability.URLDateSlashRestore
    url_date_slash_restore.langchain_middleware.URLDateSlashRestoreMiddleware
"""
from .matcher import SourceIndex, extract, repair, repair_value
from .anthropic_compat import AnthropicStreamRepairer, index_anthropic_request, repair_message
from .openai_compat import StreamRepairer, TextStreamRepairer, index_messages, repair_completion
from .responses_compat import ResponsesStreamRepairer, index_responses_request, repair_response

__all__ = ["SourceIndex", "extract", "repair", "repair_value",
           "StreamRepairer", "TextStreamRepairer", "index_messages", "repair_completion",
           "ResponsesStreamRepairer", "index_responses_request", "repair_response",
           "AnthropicStreamRepairer", "index_anthropic_request", "repair_message"]
__version__ = "0.5.1"
