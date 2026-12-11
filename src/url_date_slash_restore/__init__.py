"""Restore URLs that an LLM rewrote while copying them (/2026/12/09/ -> /2026-12-09/).

Core (no dependencies):
    SourceIndex, repair, repair_value      -- matcher
    index_messages, repair_completion,
    StreamRepairer                          -- OpenAI Chat Completions wire format
    index_anthropic_request, repair_message,
    AnthropicStreamRepairer                 -- Anthropic Messages wire format
Proxy (pip install "url-date-slash-restore[proxy]"):
    url-date-slash-restore-proxy --upstream http://127.0.0.1:8000
"""
from .matcher import SourceIndex, extract, repair, repair_value
from .anthropic_compat import AnthropicStreamRepairer, index_anthropic_request, repair_message
from .openai_compat import StreamRepairer, index_messages, repair_completion

__all__ = ["SourceIndex", "extract", "repair", "repair_value",
           "StreamRepairer", "index_messages", "repair_completion",
           "AnthropicStreamRepairer", "index_anthropic_request", "repair_message"]
__version__ = "0.2.0"
