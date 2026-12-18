import pytest

pytest.importorskip("langchain.agents.middleware")

from langchain.agents import create_agent  # noqa: E402
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.tools import tool  # noqa: E402

from url_date_slash_restore.langchain_middleware import URLDateSlashRestoreMiddleware  # noqa: E402

GOOD = "https://example.org/news/2025/11/19/48217"
BAD = "https://example.org/news/2025-11-19/48217"


class _Fake(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def _run(middleware, final=f"The article is at {BAD} ."):
    saved = []

    @tool
    def read_notes() -> str:
        """Read the user's notes."""
        return f"Nvidia earnings article: {GOOD}"

    @tool
    def save(text: str) -> str:
        """Save a reminder."""
        saved.append(text)
        return "saved"

    model = _Fake(messages=iter([
        AIMessage(content="", tool_calls=[{"name": "read_notes", "args": {}, "id": "c1"}]),
        AIMessage(content="", tool_calls=[{"name": "save", "args": {"text": f"Read: {BAD}"}, "id": "c2"}]),
        AIMessage(content=final),
    ]))
    agent = create_agent(model, tools=[read_notes, save], middleware=middleware)
    out = agent.invoke({"messages": [{"role": "user", "content": "Read my notes and save a reminder."}]})
    return saved, out["messages"][-1]


def test_repairs_tool_args_and_text():
    saved, last = _run([URLDateSlashRestoreMiddleware()])
    assert saved == [f"Read: {GOOD}"]
    assert last.content == f"The article is at {GOOD} ."


def test_repairs_content_blocks():
    saved, last = _run([URLDateSlashRestoreMiddleware()], final=[{"type": "text", "text": f"at {BAD}"}])
    assert last.content == [{"type": "text", "text": f"at {GOOD}"}]


def test_control_without_middleware():
    saved, last = _run([])
    assert saved == [f"Read: {BAD}"]
    assert BAD in last.content


def test_async():
    import asyncio

    saved = []

    @tool
    def read_notes() -> str:
        """Read the user's notes."""
        return f"Nvidia earnings article: {GOOD}"

    @tool
    def save(text: str) -> str:
        """Save a reminder."""
        saved.append(text)
        return "saved"

    model = _Fake(messages=iter([
        AIMessage(content="", tool_calls=[{"name": "read_notes", "args": {}, "id": "c1"}]),
        AIMessage(content="", tool_calls=[{"name": "save", "args": {"text": f"Read: {BAD}"}, "id": "c2"}]),
        AIMessage(content="done"),
    ]))
    agent = create_agent(model, tools=[read_notes, save], middleware=[URLDateSlashRestoreMiddleware()])
    asyncio.run(agent.ainvoke({"messages": [{"role": "user", "content": "go"}]}))
    assert saved == [f"Read: {GOOD}"]


def test_disabled(monkeypatch):
    monkeypatch.setenv("URL_DATE_SLASH_RESTORE_DISABLE", "1")
    saved, _ = _run([URLDateSlashRestoreMiddleware()])
    assert saved == [f"Read: {BAD}"]


def test_blocks_other_than_text_and_tool_calls_untouched():
    from langchain_core.messages import SystemMessage
    from url_date_slash_restore.langchain_middleware import index_langchain_messages, repair_ai_message
    idx = index_langchain_messages([SystemMessage(content=f"note {GOOD}")])
    thinking = {"type": "thinking", "thinking": f"user wants {BAD}", "signature": "sig"}
    cite = {"type": "text", "text": f"at {BAD}", "annotations": [{"type": "url_citation", "url": BAD}]}
    tool = {"type": "tool_use", "id": "t1", "name": "save", "input": {"text": BAD}}
    msg = AIMessage(content=[thinking, cite, tool])
    fixed, events = repair_ai_message(msg, idx)
    assert fixed.content[0] == thinking
    assert fixed.content[1]["text"] == f"at {GOOD}"
    assert fixed.content[1]["annotations"] == [{"type": "url_citation", "url": BAD}]
    assert fixed.content[2]["input"] == {"text": GOOD}
    assert {e["where"] for e in events} == {"content", "tool_args"}


def test_tool_error_is_not_a_source():
    from langchain_core.messages import ToolMessage
    from url_date_slash_restore.langchain_middleware import index_langchain_messages, repair_ai_message
    msgs = [ToolMessage(content=f"note {GOOD}", tool_call_id="a"),
            ToolMessage(content=f"Error invoking tool with kwargs {{'url': '{BAD}'}}", tool_call_id="b",
                        status="error")]
    fixed, _ = repair_ai_message(AIMessage(content=f"see {BAD}"), index_langchain_messages(msgs))
    assert fixed.content == f"see {GOOD}"


def test_additional_kwargs_tool_calls_kept_in_step():
    import json
    from langchain_core.messages import SystemMessage
    from url_date_slash_restore.langchain_middleware import index_langchain_messages, repair_ai_message
    idx = index_langchain_messages([SystemMessage(content=f"note {GOOD}")])
    raw = [{"id": "c1", "type": "function", "function": {"name": "save", "arguments": json.dumps({"text": BAD})}}]
    msg = AIMessage(content="", tool_calls=[{"name": "save", "args": {"text": BAD}, "id": "c1"}],
                    additional_kwargs={"tool_calls": raw})
    fixed, _ = repair_ai_message(msg, idx)
    assert fixed.tool_calls[0]["args"] == {"text": GOOD}
    assert GOOD in fixed.additional_kwargs["tool_calls"][0]["function"]["arguments"]
