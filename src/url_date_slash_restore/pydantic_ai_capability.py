"""Pydantic AI capability: repair date-slash URL rewrites in model responses.

    from pydantic_ai import Agent
    from url_date_slash_restore.pydantic_ai_capability import URLDateSlashRestore

    agent = Agent("openai:qwen", capabilities=[URLDateSlashRestore()])

After each model response, URLs in text parts and tool-call arguments are
checked against the URLs in the request's messages and repaired under the
package's usual rule (one unique source match, same host, a swapped separator
inside a date). Tool-call arguments are fixed before the tools run, and the
repaired response is what goes into the message history.

Sources: system prompts, instructions and successful tool results (including
native tool results) are trusted; user prompts are an untrusted source; the
model's own text, tool calls and thinking, and retried or failed tool results
(which echo the model's own arguments), are never sources.

Streaming: Pydantic AI calls ``after_model_request`` once a streamed response
has ended. With ``run_stream_events()`` or ``run(..., event_stream_handler=...)``
the deltas are unchanged but ``result.output``, the history and tool-call
arguments are repaired. With ``run_stream()`` only tool-call arguments and
the tool-call turns in the history are repaired; the final streamed text,
``get_output()`` and the last history entry are not.

Needs ``pydantic-ai`` (``pip install "url-date-slash-restore[pydantic-ai]"``).
Also usable from agent specs as ``URLDateSlashRestore`` through the
``pydantic_ai.capabilities`` entry point. ``URL_DATE_SLASH_RESTORE_LOG`` and
``URL_DATE_SLASH_RESTORE_DISABLE`` work as in the proxy.
"""
from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass
from typing import Any, Iterable, List

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import (BaseToolReturnPart, ModelRequest, ModelResponse, SystemPromptPart, TextPart,
                                  ToolCallPart, UserPromptPart)

from . import _common
from .matcher import SourceIndex

logger = logging.getLogger("url_date_slash_restore.pydantic_ai")

__all__ = ["URLDateSlashRestore", "index_model_messages", "repair_model_response"]


def _succeeded(part: Any) -> bool:
    # Retried or failed tool calls echo the model's own (possibly broken) arguments.
    return getattr(part, "outcome", "success") == "success"


def index_model_messages(messages: Iterable[Any], instructions: Iterable[str] = ()) -> SourceIndex:
    """Index the URLs in a list of Pydantic AI ``ModelMessage`` objects."""
    index = SourceIndex()
    for text in instructions:
        _common.add(index, text, trusted=True)
    for msg in messages or ():
        if isinstance(msg, ModelRequest):
            if msg.instructions:
                _common.add(index, msg.instructions, trusted=True)
            for part in msg.parts:
                if isinstance(part, SystemPromptPart):
                    _common.add(index, part.content, trusted=True)
                elif isinstance(part, BaseToolReturnPart):
                    if _succeeded(part):
                        _common.add(index, part.content, trusted=True)
                elif isinstance(part, UserPromptPart):
                    _common.add(index, part.content, trusted=False)
        elif isinstance(msg, ModelResponse):
            # Results of provider-side tools (web search, fetch) sit in the response.
            for part in msg.parts:
                if isinstance(part, BaseToolReturnPart) and _succeeded(part):
                    _common.add(index, part.content, trusted=True)
    return index


def repair_model_response(response: ModelResponse, index: SourceIndex) -> "tuple[ModelResponse, List[dict]]":
    """Return (response, events); the response is a copy only when something changed."""
    events: List[dict] = []
    parts = []
    changed = False
    for part in response.parts:
        new = part
        if isinstance(part, TextPart):
            content = _common.fix_value(part.content, index, "content", events)
            if content is not part.content:
                new = dataclasses.replace(part, content=content)
        elif isinstance(part, ToolCallPart) and part.args is not None:
            args = _common.fix_value(part.args, index, "tool_args", events)
            if args is not part.args:
                new = dataclasses.replace(part, args=args)
        changed = changed or new is not part
        parts.append(new)
    if not changed:
        return response, events
    return dataclasses.replace(response, parts=parts), events


@dataclass
class URLDateSlashRestore(AbstractCapability[Any]):
    """Repairs URLs the model rewrote while copying them (``/2026/12/09/`` -> ``/2026-12-09/``)."""

    async def after_model_request(self, ctx: Any, *, request_context: Any, response: ModelResponse) -> ModelResponse:
        if _common.disabled():
            return response
        try:
            params = request_context.model_request_parameters
            instructions = [p.content for p in (getattr(params, "instruction_parts", None) or ())
                            if isinstance(getattr(p, "content", None), str)]
            index = index_model_messages(request_context.messages, instructions)
            if not index.exact:
                return response
            fixed, events = repair_model_response(response, index)
        except Exception:  # noqa: BLE001 - a repair bug must never break the run
            logger.warning("url-date-slash-restore: repair failed, response left unchanged", exc_info=True)
            return response
        _common.log(logger, "pydantic-ai", events)
        return fixed
