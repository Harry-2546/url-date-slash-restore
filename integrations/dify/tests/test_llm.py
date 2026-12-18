"""Run from integrations/dify with the plugin's requirements installed: python -m pytest tests"""
from dify_plugin.entities.model.llm import LLMResultChunk, LLMResultChunkDelta
from dify_plugin.entities.model.message import (AssistantPromptMessage, SystemPromptMessage, TextPromptMessageContent,
                                                ToolPromptMessage,
                                                UserPromptMessage)

from models.llm.llm import URLDateSlashRestoreLargeLanguageModel, build_index

GOOD = "https://example.org/news/2025/11/19/48217"
BAD = "https://example.org/news/2025-11-19/48217"


def _chunks(pieces, tool_args=None):
    for i, p in enumerate(pieces):
        yield LLMResultChunk(model="m", delta=LLMResultChunkDelta(index=i, message=AssistantPromptMessage(content=p)))
    calls = []
    if tool_args is not None:
        calls = [AssistantPromptMessage.ToolCall(id="c1", type="function",
                 function=AssistantPromptMessage.ToolCall.ToolCallFunction(name="save", arguments=tool_args))]
    yield LLMResultChunk(model="m", delta=LLMResultChunkDelta(index=len(pieces), finish_reason="stop",
                         message=AssistantPromptMessage(content="", tool_calls=calls)))


def _run(pieces, tool_args=None, prompt=None):
    model = URLDateSlashRestoreLargeLanguageModel(model_schemas=[])
    index = build_index(prompt or [SystemPromptMessage(content=f"note {GOOD}")])
    text, args = "", ""
    for ch in model._repair_stream(_chunks(pieces, tool_args), index):
        text += ch.delta.message.content or ""
        args += "".join(c.function.arguments for c in ch.delta.message.tool_calls or [])
    return text, args


def test_stream_url_split_across_chunks():
    text, _ = _run(["See https://exa", "mple.org/news/2025-", "11-19/48217", " now"])
    assert text == f"See {GOOD} now"


def test_stream_url_at_end_and_tool_args():
    text, args = _run(["at ", BAD], tool_args='{"text": "Read: %s"}' % BAD)
    assert text == f"at {GOOD}"
    assert args == '{"text": "Read: %s"}' % GOOD


def test_sources():
    idx = build_index([UserPromptMessage(content=f"typed {BAD}"), ToolPromptMessage(content=f"r {GOOD}", tool_call_id="t"),
                       AssistantPromptMessage(content=f"earlier {BAD}")])
    text, _ = _run([f"go {BAD}"], prompt=[ToolPromptMessage(content=f"r {GOOD}", tool_call_id="t")])
    assert text == f"go {GOOD}"
    assert idx.exact


def test_no_source_unchanged():
    text, _ = _run([f"go {BAD}"], prompt=[UserPromptMessage(content="hello")])
    assert text == f"go {BAD}"


def test_final_chunk_with_usage_but_no_finish_reason():
    from dify_plugin.entities.model.llm import LLMUsage
    model = URLDateSlashRestoreLargeLanguageModel(model_schemas=[])
    index = build_index([SystemPromptMessage(content=f"note {GOOD}")])

    def gen():
        yield LLMResultChunk(model="m", delta=LLMResultChunkDelta(index=0, message=AssistantPromptMessage(content=f"at {BAD}")))
        yield LLMResultChunk(model="m", delta=LLMResultChunkDelta(index=1, message=AssistantPromptMessage(content=""),
                                                                    usage=LLMUsage.empty_usage()))
    out = list(model._repair_stream(gen(), index))
    assert len(out) == 2
    assert "".join(c.delta.message.content for c in out) == f"at {GOOD}"
    assert out[-1].delta.usage is not None


def test_repair_error_passes_rest_through(monkeypatch):
    import url_date_slash_restore.openai_compat as oc
    model = URLDateSlashRestoreLargeLanguageModel(model_schemas=[])
    index = build_index([SystemPromptMessage(content=f"note {GOOD}")])
    real = oc._fix
    calls = {"n": 0}

    def boom(*a, **k):
        calls["n"] += 1
        raise RuntimeError("x")
    monkeypatch.setattr(oc, "_fix", boom)
    text = "".join(c.delta.message.content or "" for c in model._repair_stream(_chunks(["a ", f"{BAD} b", " c"]), index))
    monkeypatch.setattr(oc, "_fix", real)
    assert text == f"a {BAD} b c"
    assert calls["n"] >= 1


def test_held_text_appended_to_list_content():
    from models.llm.llm import _add_text
    msg = AssistantPromptMessage(content=[TextPromptMessageContent(data="x")])
    _add_text(msg, "tail")
    _add_text(msg, "head", prepend=True)
    assert [c.data for c in msg.content] == ["head", "x", "tail"]


def test_inline_base64_not_indexed_and_developer_trusted():
    from dify_plugin.entities.model.message import ImagePromptMessageContent
    img = ImagePromptMessageContent(format="png", base64_data="aHR0cHM6Ly9leGFtcGxl" * 1000, mime_type="image/png")
    idx = build_index([UserPromptMessage(content=[TextPromptMessageContent(data="see http://a.example/x"), img])])
    assert idx.exact  # the text URL is indexed
    try:
        from dify_plugin.entities.model.message import DeveloperPromptMessage
    except ImportError:
        return
    text, _ = _run([f"go {BAD}"], prompt=[DeveloperPromptMessage(content=f"note {GOOD}")])
    assert text == f"go {GOOD}"


def _stream_with_failing_fix(monkeypatch, pieces, final=True):
    """_fix raises whenever it sees "http": exercises the fallback mid-URL and at flush."""
    import url_date_slash_restore.openai_compat as oc
    real = oc._fix

    def flaky(text, *a, **k):
        if "http" in text:
            raise RuntimeError("x")
        return real(text, *a, **k)
    monkeypatch.setattr(oc, "_fix", flaky)
    model = URLDateSlashRestoreLargeLanguageModel(model_schemas=[])
    index = build_index([SystemPromptMessage(content=f"note {GOOD}")])

    def gen():
        for i, p in enumerate(pieces):
            yield LLMResultChunk(model="m", delta=LLMResultChunkDelta(index=i, message=AssistantPromptMessage(content=p)))
        if final:
            yield LLMResultChunk(model="m", delta=LLMResultChunkDelta(index=len(pieces), finish_reason="stop",
                                 message=AssistantPromptMessage(content="")))
    out = "".join(c.delta.message.content or "" for c in model._repair_stream(gen(), index))
    monkeypatch.setattr(oc, "_fix", real)
    return out


def test_fallback_mid_url_keeps_text_in_order(monkeypatch):
    pieces = ["see https://example.org/news/2025-", "11-19/48217 then https://oth", "er.example/x end"]
    assert _stream_with_failing_fix(monkeypatch, pieces) == "".join(pieces)


def test_fallback_at_final_flush_keeps_text(monkeypatch):
    pieces = ["a ", "https://example.org/news/2025-11-19/48217"]
    assert _stream_with_failing_fix(monkeypatch, pieces) == "".join(pieces)


def test_fallback_without_final_chunk_keeps_text(monkeypatch):
    pieces = ["a ", "https://example.org/news/2025-11-19/48217"]
    assert _stream_with_failing_fix(monkeypatch, pieces, final=False) == "".join(pieces)
