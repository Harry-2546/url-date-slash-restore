"""Helpers shared by the in-process framework adapters (Pydantic AI, LangChain)."""
from __future__ import annotations

import datetime
import json
import logging
import os
from typing import Any, List

from .matcher import SourceIndex, repair_value

_MAX_TEXT_CHARS = 2_000_000


def disabled() -> bool:
    return os.environ.get("URL_DATE_SLASH_RESTORE_DISABLE", "").strip().lower() in {"1", "true", "yes", "on"}


def as_text(value: Any) -> str:
    """Text to index for one message part, capped like the wire-format indexers."""
    if isinstance(value, str):
        t = value
    elif value is None:
        t = ""
    else:
        try:
            t = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            t = str(value)
    return t[:_MAX_TEXT_CHARS]


def add(index: SourceIndex, value: Any, trusted: bool) -> None:
    t = as_text(value)
    if "http" in t:
        index.add_text(t, trusted=trusted)


def fix_value(value: Any, index: SourceIndex, where: str, events: List[dict]) -> Any:
    """Repair URL strings anywhere in a JSON-like value (a JSON string is repaired as raw
    text, like the wire-format adapters do). Returns the same object when nothing changed."""
    fixed, ev = repair_value(value, index)
    events.extend({"where": where, **e} for e in ev)
    return fixed


def log(logger: logging.Logger, api: str, events: List[dict]) -> None:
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
                f.write(json.dumps({"ts": ts, "api": api, **e}, ensure_ascii=False) + "\n")
    except OSError:
        logger.warning("could not write %s", path, exc_info=True)
