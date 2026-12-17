"""
title: URL Date Slash Restore
author: Harry-2546
author_url: https://github.com/Harry-2546/url-date-slash-restore
version: 0.3.0
license: MIT
requirements: url-date-slash-restore>=0.3.0
description: Puts back URLs the model broke while copying them (/2025/11/19/ written as /2025-11-19/), using the URLs actually in the conversation.
"""
# Open WebUI filter. The repair itself lives in the url-date-slash-restore
# package (installed from the requirements line above); this file only wires
# it to Open WebUI's hooks.
#
# - request: runs before every model call with the messages actually sent
#   (system prompt, retrieved documents, web search results, tool results).
#   Their URLs become the sources for the reply being generated.
# - outlet: runs when the reply is finished. The assistant message's
#   content and output text are repaired against those sources, which is
#   what Open WebUI saves and shows.
#
# Text streams to the screen unrepaired and is replaced when the reply
# finishes. Tool-call arguments that Open WebUI executes during the reply
# are not changed; use url-date-slash-restore-proxy in front of the model
# server for those.
from collections import OrderedDict
from typing import Any, Optional

from url_date_slash_restore import SourceIndex, index_messages, repair
from url_date_slash_restore.openai_compat import _text

_MAX_REPLIES = 512


class Filter:
    def __init__(self) -> None:
        self._sources: "OrderedDict[str, SourceIndex]" = OrderedDict()

    def _index_for(self, message_id: Optional[str]) -> SourceIndex:
        if not message_id:
            return SourceIndex()
        idx = self._sources.get(message_id)
        if idx is None:
            idx = self._sources[message_id] = SourceIndex()
            while len(self._sources) > _MAX_REPLIES:
                self._sources.popitem(last=False)
        return idx

    async def request(self, body: dict, __metadata__: Optional[dict] = None) -> dict:
        messages = body.get("messages") if isinstance(body, dict) else None
        if isinstance(messages, list):
            index_messages(messages, self._index_for((__metadata__ or {}).get("message_id")))
        return body

    async def outlet(self, body: dict, __metadata__: Optional[dict] = None) -> dict:
        if not isinstance(body, dict):
            return body
        reply_id = body.get("id") or (__metadata__ or {}).get("message_id")
        idx = self._sources.pop(reply_id, None) or SourceIndex()
        messages = [m for m in body.get("messages") or () if isinstance(m, dict)]
        for m in messages:  # also what the saved chat shows: prompts, user text, tool output, citations
            role, text = m.get("role"), _text(m.get("content"))
            if role in ("system", "developer", "tool") and "http" in text:
                idx.add_text(text, trusted=True)
            elif role == "user" and "http" in text:
                idx.add_text(text, trusted=False)
            if m.get("sources") and "http" in _text(m["sources"]):
                idx.add_text(_text(m["sources"]), trusted=True)
            for item in m.get("output") or ():
                if (isinstance(item, dict) and str(item.get("type", "")).endswith("_output")
                        and "http" in _text(item.get("output"))):
                    idx.add_text(_text(item.get("output")), trusted=True)
        if not idx.exact:
            return body
        for m in messages:
            if m.get("role") != "assistant" or (reply_id and m.get("id") != reply_id):
                continue
            if isinstance(m.get("content"), str):
                m["content"], _ = repair(m["content"], idx)
            for item in m.get("output") or ():
                if not isinstance(item, dict) or item.get("type") != "message":
                    continue
                for part in item.get("content") or ():
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        part["text"], _ = repair(part["text"], idx)
        return body
