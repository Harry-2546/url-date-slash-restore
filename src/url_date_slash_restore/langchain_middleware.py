"""LangChain v1 agent middleware: repair date-slash URL rewrites in model responses.

    from langchain.agents import create_agent
    from url_date_slash_restore.langchain_middleware import URLDateSlashRestoreMiddleware

    agent = create_agent(model, tools=tools, middleware=[URLDateSlashRestoreMiddleware()])

Around every model call, URLs in the returned ``AIMessage`` (text content and
``tool_calls[].args``) are checked against the URLs in the request's messages
and repaired under the package's usual rule (one unique source match, same
host, a swapped separator inside a date). Tool-call arguments are fixed before
the tools run, and the repaired message is what goes into the agent state.

Sources: the system message and successful ``ToolMessage`` results are
trusted; human messages are an untrusted source; AI messages and tool errors
(which echo the model's own arguments) are never sources. In block-list
content only text blocks and tool-call blocks are changed; thinking,
reasoning and citation blocks are left as they are.

Tokens streamed with ``stream_mode="messages"`` reach the consumer before the
middleware sees the finished message, so only the final message, the state
and the tool-call arguments are repaired.

Needs ``langchain>=1`` (``pip install "url-date-slash-restore[langchain]"``).
``URL_DATE_SLASH_RESTORE_LOG`` and ``URL_DATE_SLASH_RESTORE_DISABLE`` work as
in the proxy.
"""
from __future__ import annotations

import dataclasses
import logging
from typing import Any, Iterable, List, Optional

from langchain.agents import middleware as _mw
from langchain.agents.middleware import AgentMiddleware, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from . import _common
from .matcher import SourceIndex

logger = logging.getLogger("url_date_slash_restore.langchain")

# Added in a later 1.x release; older ones return only ModelResponse or AIMessage.
ExtendedModelResponse = getattr(_mw, "ExtendedModelResponse", None)

# Content blocks whose fields are the model's tool-call arguments.
_TOOL_BLOCKS = {"tool_use": "input", "server_tool_use": "input", "mcp_tool_use": "input", "tool_call": "args"}

__all__ = ["URLDateSlashRestoreMiddleware", "index_langchain_messages", "repair_ai_message"]


def index_langchain_messages(messages: Iterable[Any], system: Optional[Any] = None) -> SourceIndex:
    """Index the URLs in a list of LangChain messages (plus an optional system message)."""
    index = SourceIndex()
    if system is not None:
        _common.add(index, getattr(system, "content", system), trusted=True)
    for msg in messages or ():
        if isinstance(msg, SystemMessage):
            _common.add(index, msg.content, trusted=True)
        elif isinstance(msg, ToolMessage):
            # An error result echoes the model's own (possibly broken) arguments.
            if getattr(msg, "status", "success") == "success":
                _common.add(index, msg.content, trusted=True)
        elif isinstance(msg, HumanMessage):
            _common.add(index, msg.content, trusted=False)
    return index


def _repair_content(content: Any, index: SourceIndex, events: List[dict]) -> Any:
    """Repair plain text, text blocks and tool-call blocks; leave every other block (thinking,
    reasoning, citations, server tool results) exactly as it is."""
    if not isinstance(content, list):
        return _common.fix_value(content, index, "content", events)
    out = []
    changed = False
    for block in content:
        new = block
        if isinstance(block, str):
            new = _common.fix_value(block, index, "content", events)
        elif isinstance(block, dict):
            kind = block.get("type")
            if kind == "text" and isinstance(block.get("text"), str):
                text = _common.fix_value(block["text"], index, "content", events)
                if text is not block["text"]:
                    new = {**block, "text": text}
            elif kind in _TOOL_BLOCKS and _TOOL_BLOCKS[kind] in block:
                field = _TOOL_BLOCKS[kind]
                args = _common.fix_value(block[field], index, "tool_args", events)
                if args is not block[field]:
                    new = {**block, field: args}
        changed = changed or new is not block
        out.append(new)
    return out if changed else content


def repair_ai_message(msg: AIMessage, index: SourceIndex) -> "tuple[AIMessage, List[dict]]":
    """Return (message, events); the message is a copy only when something changed."""
    events: List[dict] = []
    update: dict = {}
    content = _repair_content(msg.content, index, events)
    if content is not msg.content:
        update["content"] = content
    calls = []
    calls_changed = False
    for call in msg.tool_calls or ():
        args = call.get("args")
        fixed = _common.fix_value(args, index, "tool_args", events)
        if fixed is not args:
            call = {**call, "args": fixed}
            calls_changed = True
        calls.append(call)
    if calls_changed:
        update["tool_calls"] = calls
        raw = (msg.additional_kwargs or {}).get("tool_calls")
        if raw is not None:
            # Older providers keep the raw OpenAI tool calls here too; keep them in step.
            fixed_raw = _common.fix_value(raw, index, "tool_args", [])
            if fixed_raw is not raw:
                update["additional_kwargs"] = {**msg.additional_kwargs, "tool_calls": fixed_raw}
    if not update:
        return msg, events
    return msg.model_copy(update=update), events


class URLDateSlashRestoreMiddleware(AgentMiddleware):
    """Repairs URLs the model rewrote while copying them (``/2026/12/09/`` -> ``/2026-12-09/``)."""

    def _index(self, request: Any) -> Optional[SourceIndex]:
        if _common.disabled():
            return None
        try:
            index = index_langchain_messages(request.messages, request.system_message)
        except Exception:  # noqa: BLE001
            logger.warning("url-date-slash-restore: indexing failed", exc_info=True)
            return None
        return index if index.exact else None

    def _repair(self, result: Any, index: Optional[SourceIndex]) -> Any:
        if index is None:
            return result
        try:
            events: List[dict] = []
            fixed = self._repair_result(result, index, events)
        except Exception:  # noqa: BLE001 - a repair bug must never break the agent
            logger.warning("url-date-slash-restore: repair failed, response left unchanged", exc_info=True)
            return result
        _common.log(logger, "langchain", events)
        return fixed

    def _repair_result(self, result: Any, index: SourceIndex, events: List[dict]) -> Any:
        if isinstance(result, AIMessage):
            fixed, ev = repair_ai_message(result, index)
            events.extend(ev)
            return fixed
        if ExtendedModelResponse is not None and isinstance(result, ExtendedModelResponse):
            inner = self._repair_result(result.model_response, index, events)
            if inner is result.model_response:
                return result
            return dataclasses.replace(result, model_response=inner)
        if isinstance(result, ModelResponse):
            messages = []
            changed = False
            for m in result.result:
                new = m
                if isinstance(m, AIMessage):
                    new, ev = repair_ai_message(m, index)
                    events.extend(ev)
                changed = changed or new is not m
                messages.append(new)
            if not changed:
                return result
            return dataclasses.replace(result, result=messages)
        return result

    def wrap_model_call(self, request: Any, handler: Any) -> Any:
        index = self._index(request)
        return self._repair(handler(request), index)

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        index = self._index(request)
        return self._repair(await handler(request), index)
