"""LiteLLM proxy callback: repair date-slash URL rewrites in Chat Completions responses.

In the LiteLLM proxy config::

    litellm_settings:
      callbacks: url_date_slash_restore.litellm_callback.handler

Covers ``/chat/completions`` (plain and streamed): ``message.content``,
``tool_calls[].function.arguments`` and the legacy ``function_call``, with
the same sources and rules as the rest of the package (the request's
non-assistant messages). Other LiteLLM routes (``/v1/responses``,
``/v1/messages``) are left alone; put url-date-slash-restore-proxy between
LiteLLM and the model server for those.

Needs ``litellm`` installed (it is not a dependency of this package).
Decisions are logged on the ``url_date_slash_restore.litellm`` logger; set
``URL_DATE_SLASH_RESTORE_LOG`` to a file path to also append them as JSON
lines. ``URL_DATE_SLASH_RESTORE_DISABLE=1`` turns the callback off.
"""
from __future__ import annotations

import datetime
import json
import logging
import os
from typing import Any, AsyncGenerator, Dict, List

from litellm.integrations.custom_logger import CustomLogger
from litellm.types.utils import (ChatCompletionDeltaToolCall, Delta, Function, FunctionCall, ModelResponseStream,
                                 StreamingChoices)

from .openai_compat import StreamRepairer, _fix, index_messages

logger = logging.getLogger("url_date_slash_restore.litellm")


def _disabled() -> bool:
    return os.environ.get("URL_DATE_SLASH_RESTORE_DISABLE", "").lower() in {"1", "true", "yes", "on"}


def _log(events: List[dict], **extra: Any) -> None:
    if not events:
        return
    for e in events:
        logger.info("%s %s -> %s", e.get("kind"), e.get("from", e.get("url")), e.get("to", ""))
    path = os.environ.get("URL_DATE_SLASH_RESTORE_LOG")
    if not path:
        return
    try:
        ts = datetime.datetime.now().isoformat(timespec="seconds")
        with open(path, "a", encoding="utf-8") as f:
            for e in events:
                f.write(json.dumps({"ts": ts, "api": "litellm", **extra, **e}, ensure_ascii=False) + "\n")
    except OSError:
        logger.warning("could not write %s", path, exc_info=True)


def _index(data: Any):
    msgs = data.get("messages") if isinstance(data, dict) else None
    if _disabled() or not isinstance(msgs, list):
        return None
    idx = index_messages(msgs)
    return idx if idx.exact else None


def _view(chunk: Any) -> Dict[str, Any]:
    """The parts of a streamed chunk the repairer reads, as a plain dict."""
    choices = []
    for ch in getattr(chunk, "choices", None) or ():
        d = getattr(ch, "delta", None)
        delta: Dict[str, Any] = {}
        if d is not None:
            if isinstance(getattr(d, "content", None), str):
                delta["content"] = d.content
            calls = []
            for tc in getattr(d, "tool_calls", None) or ():
                fn = getattr(tc, "function", None)
                calls.append({"index": getattr(tc, "index", 0) or 0,
                              "function": {"arguments": getattr(fn, "arguments", None)}})
            if calls:
                delta["tool_calls"] = calls
            fc = getattr(d, "function_call", None)
            if fc is not None and isinstance(getattr(fc, "arguments", None), str):
                delta["function_call"] = {"arguments": fc.arguments}
        choices.append({"index": getattr(ch, "index", 0) or 0, "delta": delta,
                        "finish_reason": getattr(ch, "finish_reason", None)})
    return {"choices": choices}


def _apply(chunk: Any, view: Dict[str, Any]) -> None:
    """Write the repaired view back onto the chunk object."""
    for ch, v in zip(getattr(chunk, "choices", None) or (), view["choices"]):
        delta = v.get("delta") or {}
        d = getattr(ch, "delta", None)
        if d is None:
            if not delta:
                continue
            d = ch.delta = Delta()
        if "content" in delta:
            d.content = delta["content"]
        if delta.get("tool_calls"):
            objs = {getattr(tc, "index", 0) or 0: tc for tc in (d.tool_calls or ())}
            for tcv in delta["tool_calls"]:
                args = tcv["function"]["arguments"]
                tc = objs.get(tcv["index"])
                if tc is not None:
                    tc.function.arguments = args
                else:  # held arguments released on the finishing chunk
                    d.tool_calls = list(d.tool_calls or ()) + [
                        ChatCompletionDeltaToolCall(index=tcv["index"], function=Function(arguments=args))]
        if "function_call" in delta:
            args = delta["function_call"]["arguments"]
            if getattr(d, "function_call", None) is not None:
                d.function_call.arguments = args
            else:  # held arguments released on the finishing chunk
                d.function_call = FunctionCall(arguments=args)


class URLDateSlashRestore(CustomLogger):
    """Repairs responses in place; register an instance as a LiteLLM proxy callback."""

    async def async_post_call_success_hook(self, data: dict, user_api_key_dict: Any, response: Any) -> Any:
        idx = _index(data)
        if idx is None or not hasattr(response, "choices"):
            return response
        events: List[dict] = []
        for ch in response.choices or ():
            msg = getattr(ch, "message", None)
            if msg is None:
                continue
            before = len(events)
            if isinstance(getattr(msg, "content", None), str):
                msg.content = _fix(msg.content, idx, "content", events)
            # As in openai_compat.repair_completion: the token list no longer spells the content.
            if getattr(ch, "logprobs", None) and any(
                    e["kind"] == "repaired" and e["where"] == "content" for e in events[before:]):
                ch.logprobs = None
            for tc in getattr(msg, "tool_calls", None) or ():
                fn = getattr(tc, "function", None)
                if fn is not None and isinstance(getattr(fn, "arguments", None), str):
                    fn.arguments = _fix(fn.arguments, idx, "tool_args", events)
            fc = getattr(msg, "function_call", None)
            if fc is not None and isinstance(getattr(fc, "arguments", None), str):
                fc.arguments = _fix(fc.arguments, idx, "tool_args", events)
        _log(events, model=data.get("model"), stream=False)
        return response

    async def async_post_call_streaming_iterator_hook(
        self, user_api_key_dict: Any, response: Any, request_data: dict
    ) -> AsyncGenerator[Any, None]:
        idx = _index(request_data)
        if idx is None:
            async for item in response:
                yield item
            return
        rep = StreamRepairer(idx)
        last = None
        try:
            async for item in response:
                if isinstance(item, ModelResponseStream):
                    view = _view(item)
                    rep.chunk(view)
                    _apply(item, view)
                    last = item
                yield item
            tail = rep.finish()
            if tail is not None:
                choices = []
                for c in tail["choices"]:
                    dv = c["delta"]
                    calls = [ChatCompletionDeltaToolCall(index=t["index"], function=Function(
                        arguments=t["function"]["arguments"])) for t in dv.get("tool_calls") or ()]
                    fc = dv.get("function_call")
                    choices.append(StreamingChoices(index=c["index"], delta=Delta(
                        content=dv.get("content"), tool_calls=calls or None,
                        function_call=FunctionCall(arguments=fc["arguments"]) if fc else None)))
                yield ModelResponseStream(id=getattr(last, "id", None), model=getattr(last, "model", None),
                                          choices=choices)
        finally:
            _log(rep.events, model=request_data.get("model"), stream=True)


handler = URLDateSlashRestore()
