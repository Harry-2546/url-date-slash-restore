"""OpenAI-API-compatible LLM whose replies and tool-call arguments get date-slash URLs restored.

Everything about the request is the SDK's OpenAI-compatible model. After the
response comes back, URLs the model rewrote while copying them (for example
``/2026/12/09/`` written as ``/2026-12-09/``) are put back, using only URLs
already present in the prompt: system prompts and tool results are trusted
sources, user messages an untrusted one, the model's own earlier turns never.
The rule is the url-date-slash-restore package's: one unique source match
with "/" and "-" treated as equal, same host, and at least one swapped
separator inside a date. Anything else is left alone.
"""
import contextlib
import logging
from collections.abc import Generator
from typing import Optional, Union

from dify_plugin.entities.model.llm import LLMResult, LLMResultChunk
from dify_plugin.entities.model.message import (
    AssistantPromptMessage,
    PromptMessage,
    PromptMessageContentType,
    PromptMessageTool,
    TextPromptMessageContent,
)
from dify_plugin.interfaces.model.openai_compatible.llm import OAICompatLargeLanguageModel
from url_date_slash_restore import SourceIndex, TextStreamRepairer, repair

logger = logging.getLogger(__name__)


_MAX_TEXT_CHARS = 2_000_000
# role -> trusted. Assistant turns are never sources.
_SOURCE_ROLES = {"system": True, "developer": True, "tool": True, "user": False}


def _text(content) -> str:
    if isinstance(content, str):
        return content[:_MAX_TEXT_CHARS]
    if not isinstance(content, list):
        return ""
    parts = []
    for c in content:
        if getattr(c, "type", None) == PromptMessageContentType.TEXT:
            data = getattr(c, "data", None)
            if isinstance(data, str):
                parts.append(data)
        else:
            # Images, audio, documents: only a real URL, never the inline base64 data.
            url = getattr(c, "url", None)
            if isinstance(url, str) and url:
                parts.append(url)
    return "\n".join(parts)[:_MAX_TEXT_CHARS]


def build_index(prompt_messages: list[PromptMessage]) -> SourceIndex:
    index = SourceIndex()
    for m in prompt_messages:
        role = getattr(m.role, "value", m.role)
        if role not in _SOURCE_ROLES:
            continue
        text = _text(m.content)
        if "http" in text:
            index.add_text(text, trusted=_SOURCE_ROLES[role])
    return index


def _fix(text, index: SourceIndex, where: str, events: list) -> str:
    if not isinstance(text, str) or "http" not in text:
        return text
    fixed, ev = repair(text, index)
    events.extend({"where": where, **e} for e in ev)
    return fixed


def repair_message(message: AssistantPromptMessage, index: SourceIndex, events: list) -> None:
    """Repair a finished assistant message in place (string content and tool-call arguments)."""
    if isinstance(message.content, str):
        message.content = _fix(message.content, index, "content", events)
    for call in message.tool_calls or []:
        call.function.arguments = _fix(call.function.arguments, index, "tool_args", events)


def _log(events: list) -> None:
    for e in events:
        if e.get("kind") == "repaired":
            logger.info("url-date-slash-restore: %s %s -> %s", e.get("where"), e.get("from"), e.get("to"))


class URLDateSlashRestoreLargeLanguageModel(OAICompatLargeLanguageModel):
    def _invoke(
        self,
        model: str,
        credentials: dict,
        prompt_messages: list[PromptMessage],
        model_parameters: dict,
        tools: Optional[list[PromptMessageTool]] = None,
        stop: Optional[list[str]] = None,
        stream: bool = True,
        user: Optional[str] = None,
    ) -> Union[LLMResult, Generator]:
        result = super()._invoke(model, credentials, prompt_messages, model_parameters, tools, stop, stream, user)
        try:
            index = build_index(prompt_messages)
        except Exception:  # noqa: BLE001 - never break the call over the repair
            logger.warning("url-date-slash-restore: indexing failed", exc_info=True)
            return result
        if not index.exact:
            return result
        if stream:
            return self._repair_stream(result, index)
        events: list = []
        try:
            repair_message(result.message, index, events)
        except Exception:  # noqa: BLE001
            logger.warning("url-date-slash-restore: repair failed", exc_info=True)
        _log(events)
        return result

    def _repair_stream(self, chunks: Generator, index: SourceIndex) -> Generator:
        text = TextStreamRepairer(index)
        events: list = []
        last = None
        broken = False
        with contextlib.closing(chunks):
            for chunk in chunks:  # errors from the model call itself propagate unchanged
                last = chunk
                if not broken:
                    message = chunk.delta.message
                    fed = False
                    try:
                        # The SDK's final chunk carries usage, and tool calls when there are any.
                        final = (chunk.delta.finish_reason is not None or chunk.delta.usage is not None
                                 or bool(message.tool_calls))
                        if isinstance(message.content, str) and message.content:
                            message.content = text.feed(message.content)
                        fed = True
                        if final:
                            _add_text(message, text.flush())
                            for call in message.tool_calls or []:
                                call.function.arguments = _fix(call.function.arguments, index, "tool_args", events)
                    except Exception:  # noqa: BLE001 - never break the call over the repair
                        logger.warning("url-date-slash-restore: stream repair failed, passing the rest through",
                                       exc_info=True)
                        broken = True
                        # A failed feed/flush leaves the held text in place. It came before this
                        # chunk's text if feed failed, after the (already fed) text if flush failed.
                        _add_text(message, text.flush(repair=False), prepend=not fed)
                yield chunk
        try:
            rest = text.flush(repair=not broken)
        except Exception:  # noqa: BLE001
            logger.warning("url-date-slash-restore: stream repair failed", exc_info=True)
            rest = text.flush(repair=False)
        if rest and last is not None:  # the stream ended without a final chunk
            yield LLMResultChunk(model=last.model, delta=type(last.delta)(index=last.delta.index + 1,
                                                                           message=AssistantPromptMessage(content=rest)))
        _log(text.events + events)


def _add_text(message: AssistantPromptMessage, rest: str, prepend: bool = False) -> None:
    if not rest:
        return
    if isinstance(message.content, str):
        message.content = rest + message.content if prepend else message.content + rest
    elif message.content is None:
        message.content = rest
    elif isinstance(message.content, list):
        part = TextPromptMessageContent(data=rest)
        if prepend:
            message.content.insert(0, part)
        else:
            message.content.append(part)
