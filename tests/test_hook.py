import io
import json

from url_date_slash_restore import hook

GOOD = "https://example.org/news/2025/11/19/48217"
BAD = "https://example.org/news/2025-11-19/48217"


def _transcript(tmp_path, records):
    p = tmp_path / "session.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return str(p)


# Shapes copied from a Qwen Code 0.30.6 session file.
def _qwen_records(user_text="Read notes.md and save a reminder."):
    return [
        {"type": "user", "provenance": "real_user", "message": {"role": "user", "parts": [{"text": user_text}]}},
        {"type": "system", "subtype": "permission_context_snapshot",
         "message": {"role": "user", "parts": [{"text": "<system-reminder>mode</system-reminder>"}]}},
        {"type": "assistant", "message": {"role": "model", "parts": [
            {"functionCall": {"id": "c1", "name": "run_shell_command", "args": {"command": "cat notes.md"}}}]}},
        {"type": "tool_result", "message": {"role": "user", "parts": [{"functionResponse": {
            "id": "c1", "name": "run_shell_command", "response": {"output": f"# Notes\n- {GOOD}\n"}}}]},
         "toolCallResult": {"callId": "c1"}},
    ]


def _event(path, tool_input):
    return {"hook_event_name": "PreToolUse", "transcript_path": path, "tool_name": "run_shell_command",
            "tool_input": tool_input}


def test_repairs_tool_input_from_tool_result(tmp_path):
    path = _transcript(tmp_path, _qwen_records())
    out = hook.handle(_event(path, {"command": f"echo '{BAD}' > reminder.txt", "is_background": False}))
    assert out == {"hookSpecificOutput": {"hookEventName": "PreToolUse", "updatedInput": {
        "command": f"echo '{GOOD}' > reminder.txt", "is_background": False}}}


def test_unchanged_input_gives_empty_output(tmp_path):
    path = _transcript(tmp_path, _qwen_records())
    assert hook.handle(_event(path, {"command": f"curl {GOOD}"})) == {}
    assert hook.handle(_event(path, {"command": "ls"})) == {}


def test_model_records_are_not_sources(tmp_path):
    records = _qwen_records()[:1] + [{"type": "assistant", "message": {"role": "model", "parts": [{"text": GOOD}]}}]
    path = _transcript(tmp_path, records)
    assert hook.handle(_event(path, {"command": f"curl {BAD}"})) == {}


def test_user_text_only_restores_slashes(tmp_path):
    path = _transcript(tmp_path, _qwen_records(user_text=f"save {GOOD}")[:1])
    out = hook.handle(_event(path, {"command": f"curl {BAD}"}))
    assert out["hookSpecificOutput"]["updatedInput"] == {"command": f"curl {GOOD}"}
    path = _transcript(tmp_path, _qwen_records(user_text=f"save {BAD}")[:1])
    assert hook.handle(_event(path, {"command": f"curl {GOOD}"})) == {}


def test_other_events_and_disable(tmp_path, monkeypatch):
    path = _transcript(tmp_path, _qwen_records())
    assert hook.handle({**_event(path, {"command": BAD}), "hook_event_name": "PostToolUse"}) == {}
    monkeypatch.setenv("URL_DATE_SLASH_RESTORE_DISABLE", "1")
    assert hook.handle(_event(path, {"command": BAD})) == {}


def test_main_never_fails(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("not json"))
    hook.main()
    assert capsys.readouterr().out == "{}"
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(_event("/no/such/file", {"command": BAD}))))
    hook.main()
    assert capsys.readouterr().out == "{}"


class _BytesStdin:
    def __init__(self, data):
        self.buffer = io.BytesIO(data)


def test_main_reads_utf8_bytes_whatever_the_locale(tmp_path, monkeypatch, capsys):
    path = _transcript(tmp_path, _qwen_records())
    event = _event(path, {"command": f"echo '链接 café {BAD}'"})
    monkeypatch.setattr("sys.stdin", _BytesStdin(json.dumps(event, ensure_ascii=False).encode("utf-8")))
    hook.main()
    out = json.loads(capsys.readouterr().out)
    assert out["hookSpecificOutput"]["updatedInput"] == {"command": f"echo '链接 café {GOOD}'"}


def test_trust_classification_edge_cases(tmp_path):
    # A user record with a plain-string message is still untrusted text.
    path = _transcript(tmp_path, [{"type": "user", "message": f"note {BAD}"}])
    assert hook.handle(_event(path, {"command": f"curl {GOOD}"})) == {}
    # Unknown record kinds (summaries, checkpoints) are not sources.
    path = _transcript(tmp_path, [{"type": "summary", "message": {"role": "user", "parts": [{"text": GOOD}]}}])
    assert hook.handle(_event(path, {"command": f"curl {BAD}"})) == {}
    path = _transcript(tmp_path, [{"type": "summary", "message": {"text": GOOD}}])
    assert hook.handle(_event(path, {"command": f"curl {BAD}"})) == {}
    path = _transcript(tmp_path, [{"type": "summary", "message": {"role": "system", "text": GOOD}},
                                  {"type": ["odd"], "message": {"role": {"x": 1}}}])
    assert hook.handle(_event(path, {"command": f"curl {BAD}"})) == {}
    # A record with no type but role "user" counts as typed text (untrusted, may restore slashes).
    path = _transcript(tmp_path, [{"message": {"role": "user", "parts": [{"text": GOOD}]}}])
    assert hook.handle(_event(path, {"command": f"curl {BAD}"}))["hookSpecificOutput"]["updatedInput"] == {
        "command": f"curl {GOOD}"}
    # "parts": null falls back to "content".
    path = _transcript(tmp_path, [{"type": "user", "message": {"role": "user", "parts": None, "content": [
        {"type": "tool_result", "content": GOOD}]}}])
    assert hook.handle(_event(path, {"command": f"curl {BAD}"}))["hookSpecificOutput"]["updatedInput"] == {
        "command": f"curl {GOOD}"}


def test_non_string_transcript_path_is_ignored():
    assert hook.handle(_event(1, {"command": BAD})) == {}
