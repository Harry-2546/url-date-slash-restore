import json

import pytest

pytest.importorskip("pydantic_ai")

from pydantic_ai import Agent  # noqa: E402
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart  # noqa: E402
from pydantic_ai.models.function import AgentInfo, FunctionModel  # noqa: E402

from url_date_slash_restore.pydantic_ai_capability import URLDateSlashRestore  # noqa: E402

GOOD = "https://example.org/news/2025/11/19/48217"
BAD = "https://example.org/news/2025-11-19/48217"


def _model(final_text, args_as_str=False):
    def respond(messages, info: AgentInfo):
        returns = [p for m in messages for p in getattr(m, "parts", []) if isinstance(p, ToolReturnPart)]
        names = [p.tool_name for p in returns]
        if "read_notes" not in names:
            return ModelResponse(parts=[ToolCallPart("read_notes", {})])
        if "save" not in names:
            args = {"text": f"Read: {BAD}"}
            return ModelResponse(parts=[ToolCallPart("save", json.dumps(args) if args_as_str else args)])
        return ModelResponse(parts=[TextPart(final_text)])
    return FunctionModel(respond)


def _agent(model, capabilities):
    saved = []
    agent = Agent(model, capabilities=capabilities)

    @agent.tool_plain
    def read_notes() -> str:
        return f"Nvidia earnings article: {GOOD}"

    @agent.tool_plain
    def save(text: str) -> str:
        saved.append(text)
        return "saved"

    return agent, saved


@pytest.mark.parametrize("args_as_str", [False, True])
def test_repairs_tool_args_and_text(args_as_str):
    agent, saved = _agent(_model(f"The article is at {BAD} .", args_as_str), [URLDateSlashRestore()])
    result = agent.run_sync("Read my notes and save a reminder.")
    assert saved == [f"Read: {GOOD}"]
    assert result.output == f"The article is at {GOOD} ."


def test_control_without_capability():
    agent, saved = _agent(_model(f"The article is at {BAD} ."), [])
    result = agent.run_sync("Read my notes and save a reminder.")
    assert saved == [f"Read: {BAD}"]
    assert BAD in result.output


def test_user_text_is_not_trusted_for_slash_to_hyphen():
    # The user typed the hyphen form; the model writing the slash form must not be "repaired" back.
    def respond(messages, info):
        return ModelResponse(parts=[TextPart(f"See {GOOD}")])
    agent = Agent(FunctionModel(respond), capabilities=[URLDateSlashRestore()])
    assert agent.run_sync(f"what is {BAD}?").output == f"See {GOOD}"


def test_disabled(monkeypatch):
    monkeypatch.setenv("URL_DATE_SLASH_RESTORE_DISABLE", "1")
    agent, saved = _agent(_model("done"), [URLDateSlashRestore()])
    agent.run_sync("Read my notes and save a reminder.")
    assert saved == [f"Read: {BAD}"]


def test_spec_by_type():
    agent = Agent.from_spec({"model": "test", "capabilities": ["URLDateSlashRestore"]},
                            custom_capability_types=[URLDateSlashRestore])
    assert "URLDateSlashRestore" in repr(agent._root_capability)


def test_spec_by_entry_point():
    from importlib.metadata import entry_points
    names = [ep.name for ep in entry_points(group="pydantic_ai.capabilities")]
    if "URLDateSlashRestore" not in names:
        pytest.skip("package not installed with its entry points")
    from pydantic_ai.agent.spec import CapabilityNamespace
    agent = Agent.from_spec({"model": "test", "capabilities": ["URLDateSlashRestore"]},
                            capability_namespace=CapabilityNamespace(entry_points="pydantic_ai.capabilities"))
    assert "URLDateSlashRestore" in repr(agent._root_capability)


def test_retried_tool_return_is_not_a_source():
    from pydantic_ai.messages import ModelRequest, SystemPromptPart
    from url_date_slash_restore.pydantic_ai_capability import index_model_messages, repair_model_response
    msgs = [ModelRequest(parts=[SystemPromptPart(f"note {GOOD}"),
                                ToolReturnPart("save", f"bad url {BAD}", outcome="retried")])]
    fixed, _ = repair_model_response(ModelResponse(parts=[TextPart(f"see {BAD}")]), index_model_messages(msgs))
    assert fixed.parts[0].content == f"see {GOOD}"


def test_stream_events_output_repaired():
    import asyncio

    async def stream(messages, info):
        yield f"The article is at {BAD} ."

    def respond(messages, info):
        return ModelResponse(parts=[TextPart(f"The article is at {BAD} .")])

    agent = Agent(FunctionModel(respond, stream_function=stream), capabilities=[URLDateSlashRestore()],
                  system_prompt=f"note {GOOD}")

    async def main():
        out = None
        async with agent.run_stream_events("go") as events:
            async for ev in events:
                if type(ev).__name__ == "AgentRunResultEvent":
                    out = ev.result.output
        return out

    assert asyncio.run(main()) == f"The article is at {GOOD} ."
