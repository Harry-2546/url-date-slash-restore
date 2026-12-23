# url-date-slash-restore

[![PyPI](https://img.shields.io/pypi/v/url-date-slash-restore)](https://pypi.org/project/url-date-slash-restore/)
[![Python](https://img.shields.io/pypi/pyversions/url-date-slash-restore)](https://pypi.org/project/url-date-slash-restore/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

Your agent searched, found the right article, and then fetched a URL that
404s? Some LLMs quietly rewrite URLs while copying them. The common case is a
date-shaped path, where `/2026/12/09/` comes out as `/2026-12-09/` and the link
404s. It happens inside the model, so prompting doesn't fix it and
temperature 0 doesn't either. It shows up in final replies and, worse, in
tool-call arguments: the agent fetches the wrong URL.

Seen with:

- **qwen3.8-flash-next** on vLLM (measured, 40 runs per case: 20 direct, 20 via
  the restore proxy, the proxy runs counted from its logged repairs): the hyphen
  form in 2 of 40 "repeat this URL" runs and in 4 of 40 agent turns that had to
  pass a search-result URL into a fetch tool.
- **Qwen4-35B-A3B** on Strata (GGUF UD-IQ4_XS) and SGLang (NVFP4), at temperatures
  1.0, 0.5 and 0, as
  [reported on r/LocalLLM](https://www.reddit.com/r/LocalLLM/comments/1yh2o74/qwen435ba3b_silently_turns_20261209_into_20261209/).

Other models may do the same.

This package puts the URL back. It knows which URLs the conversation actually
contains, and when the model writes one that differs only by date separators,
it restores the original spelling.

```
search result:  https://www.cnbc.com/2025/11/19/nvidia-nvda-earnings-report-q3-2026.html
model wrote:    https://www.cnbc.com/2025-11-19/nvidia-nvda-earnings-report-q3-2026.html   (404)
after restore:  https://www.cnbc.com/2025/11/19/nvidia-nvda-earnings-report-q3-2026.html
```

## Quick start

```
pip install "url-date-slash-restore[proxy]"
url-date-slash-restore-proxy --upstream http://127.0.0.1:8000
```

Then change your agent's base URL from the model server to the proxy:
`http://127.0.0.1:8040/v1` for OpenAI-style clients (Chat Completions or
Responses, e.g. Codex CLI), `http://127.0.0.1:8040` for Anthropic-style
clients. Nothing else changes.

- **Library**, no dependencies: works on plain text, JSON tool arguments,
  and OpenAI Chat Completions, OpenAI Responses and Anthropic Messages
  responses (plain and streamed).
- **Proxy**: a reverse proxy you put in front of vLLM, SGLang, llama.cpp,
  Ollama or any `/v1` server, for agents that speak any of those APIs. Any
  agent works with it unchanged; you only change its base URL.
- **Open WebUI filter** and **LiteLLM callback**: the same repair inside
  those tools (see below).
- **vLLM middleware**: the same repair inside vLLM's own server, no extra
  process (see below).
- **Pydantic AI capability** and **LangChain middleware**: the same repair
  inside an agent built with those frameworks (see below).
- **Dify plugin**: an OpenAI-API-compatible model provider with the repair
  built in, see [integrations/dify](integrations/dify).
- **pi, OpenCode and Kilo**: a TypeScript port that runs inside those agents
  (npm package `url-date-slash-restore`),
  see [integrations/js](integrations/js).
- **Qwen Code hook**: repairs tool-call arguments before Qwen Code runs a tool,
  installable as a Qwen Code extension (see below).
- **Hermes Agent plugin**: [hermes-url-date-slash-restore](https://github.com/Harry-2546/hermes-url-date-slash-restore)
  (same rules, wired to Hermes hooks).

## Proxy

```
pip install "url-date-slash-restore[proxy]"
url-date-slash-restore-proxy --upstream http://127.0.0.1:8000 --port 8040 --log repairs.jsonl
```

Point the agent at `http://127.0.0.1:8040/v1` (OpenAI clients) or
`http://127.0.0.1:8040` (Anthropic clients, e.g. `ANTHROPIC_BASE_URL`).
`POST /v1/chat/completions`, `POST /v1/responses` and `POST /v1/messages`
are repaired. Everything else (`/v1/models`, `/v1/messages/count_tokens`,
`/v1/responses/{id}`, embeddings, errors) passes through untouched.

For Codex CLI, add a provider in `~/.codex/config.toml` and select it:

```toml
model = "your-model-name"
model_provider = "local"

[model_providers.local]
name = "local via url-date-slash-restore"
base_url = "http://127.0.0.1:8040/v1"
wire_api = "responses"
```

- Sources are the URLs in the request (its messages, or `instructions` and
  `input` on the Responses API). Chat requests carry the
  whole conversation, so the proxy stores nothing between requests.
- Chat Completions: the proxy repairs `message.content`,
  `tool_calls[].function.arguments` and the legacy `function_call.arguments`.
  Arguments are repaired as raw JSON text, so their formatting is preserved
  byte for byte. Reasoning fields are not touched.
- Responses: the proxy repairs `output_text` parts, the `arguments` of
  `function_call` and `mcp_call` items, the `input` of `custom_tool_call`
  items (freeform tools such as Codex's `apply_patch`), the `code` of
  `code_interpreter_call` items and the command of `local_shell_call` items. Trusted sources are `instructions`,
  `system`/`developer` items and tool output items (`*_output`, `mcp_call`
  output); `user` items and a plain-string `input` are untrusted. Reasoning
  items and `url_citation` annotations are not touched.
- Messages: the proxy repairs `text` blocks and the `input` of `tool_use`,
  `server_tool_use` and `mcp_tool_use` blocks. Trusted sources are `system`,
  `tool_result` blocks, and server tool results in assistant turns (block
  types ending in `_tool_result`, such as `web_search_tool_result`); other
  user content is untrusted. Thinking blocks are not touched (they are
  signed).
- Streaming stays streaming. Text passes straight through, and only a URL
  still being written is held back, until the first character that ends it.
  Tool-call argument deltas are handled the same way. On the Messages API,
  text still held when a block ends goes out as one extra
  `content_block_delta` just before that block's `content_block_stop` (or
  before `message_delta`, `message_stop` or `error`, if the block was never
  stopped). On the Responses API it goes out as one extra `*.delta` event
  just before the matching `*.done` event, the `*.done` events, finished
  items and the final `response` are repaired to match, and
  `sequence_number`s are shifted so they stay consecutive.
- Disable it without removing it with `URL_DATE_SLASH_RESTORE_DISABLE=1`.

### Lemonade

Lemonade Server listens on port 13305 and serves its API under `/api/v1`.

```
url-date-slash-restore-proxy --upstream http://127.0.0.1:13305 --port 8040
```

Point the app at `http://127.0.0.1:8040/api/v1` instead of Lemonade's
address. `--upstream http://127.0.0.1:13305/api/v1` works too.

### Ollama

Only Ollama's OpenAI-compatible API (`/v1/...`) is repaired. Requests to its
native API (`/api/chat`, `/api/generate`), which the official `ollama`
Python and JavaScript libraries use, pass through unchanged.

```
url-date-slash-restore-proxy --upstream http://127.0.0.1:11434 --port 8040
```

Point an OpenAI client at `http://127.0.0.1:8040/v1`.

## Open WebUI

[`integrations/open-webui/url_date_slash_restore_filter.py`](integrations/open-webui/url_date_slash_restore_filter.py)
is an Open WebUI filter function, also in the
[community library](https://openwebui.com/posts/b97f057f-9662-4f08-b8b3-200d15502e3b)
(click **Get function** to import it). Or, in Open WebUI, open **Settings >
Functions**, click **+**, choose **Import from URL** and paste the file's raw
URL (or create a new function and paste the file), save it, switch it on,
and make it global (or attach it to your models). Its `requirements:` line
installs this package.

The filter takes the sources from what each model call actually sent
(system prompt, web search and document context, tool results) and repairs
the finished reply, which is what Open WebUI saves and shows; the original
text stays in the message's `originalContent`. The reply still streams to
the screen as the model wrote it and is replaced when it finishes. Tool
calls that Open WebUI runs during the reply are not changed; for those, put
the proxy in front of the model server.

## LiteLLM

If your agents already go through a LiteLLM proxy, register the callback
instead of running a second proxy:

```yaml
litellm_settings:
  callbacks: url_date_slash_restore.litellm_callback.handler
```

`pip install url-date-slash-restore` into the same environment as LiteLLM.
It repairs `/chat/completions` responses (plain and streamed) with the same
rules as the proxy. Other LiteLLM routes are left alone; for those, put
`url-date-slash-restore-proxy` (`pip install "url-date-slash-restore[proxy]"`)
between LiteLLM and the model server. Set
`URL_DATE_SLASH_RESTORE_LOG=/path/repairs.jsonl` to log decisions.

## Pydantic AI

```
pip install "url-date-slash-restore[pydantic-ai]"
```

```python
from pydantic_ai import Agent
from url_date_slash_restore.pydantic_ai_capability import URLDateSlashRestore

agent = Agent("openai:qwen3", capabilities=[URLDateSlashRestore()])
```

After each model response, URLs in text and tool-call arguments are repaired
against the URLs in the request: system prompts, instructions and successful
tool results are trusted, user prompts untrusted, the model's own parts and
retried or failed tool results never used. Tool-call arguments are fixed
before the tools run, and the repaired response is what goes into the message
history. In agent specs the capability is `URLDateSlashRestore` (registered
under the `pydantic_ai.capabilities` entry point).

Streaming: with `run_stream_events()` or an `event_stream_handler`, the
deltas are unchanged but `result.output`, the history and tool-call
arguments are repaired. With `run_stream()`, only tool-call arguments (and
those turns in the history) are repaired; the final streamed text and
`get_output()` are not.

## LangChain

```
pip install "url-date-slash-restore[langchain]"
```

```python
from langchain.agents import create_agent
from url_date_slash_restore.langchain_middleware import URLDateSlashRestoreMiddleware

agent = create_agent(model, tools=tools, middleware=[URLDateSlashRestoreMiddleware()])
```

A `wrap_model_call` middleware (sync and async) that repairs the returned
`AIMessage`: text content and `tool_calls[].args` (in block-list content,
only text and tool-call blocks; thinking, reasoning and citation blocks are
left alone). Sources are the system message and successful tool messages
(trusted) and human messages (untrusted); tool errors are not sources. As with
Pydantic AI, tokens streamed with `stream_mode="messages"` are not changed;
the message saved in the agent state and the tool-call arguments are.

## vLLM

vLLM's OpenAI-compatible server accepts ASGI middleware, so the repair can
run inside it:

```
pip install url-date-slash-restore     # into vLLM's environment
vllm serve Qwen/Qwen4-35B-A3B --middleware url_date_slash_restore.asgi.URLDateSlashRestoreMiddleware
```

It repairs the same routes as the proxy (`/v1/chat/completions`,
`/v1/responses`, `/v1/messages`), plain and streamed, and produces the same
bytes as the proxy for the same model output. It has no dependencies, so any
other ASGI app (Starlette, FastAPI) can use it too:

```python
from url_date_slash_restore.asgi import URLDateSlashRestoreMiddleware
app.add_middleware(URLDateSlashRestoreMiddleware)
```

vLLM's Rust frontend does not support `--middleware`; use the proxy there.

## Qwen Code

A PreToolUse hook repairs tool-call arguments before Qwen Code runs a tool.
Install the package, then the extension that registers the hook:

```
pip install url-date-slash-restore
qwen extensions install Harry-2546/url-date-slash-restore:url-date-slash-restore
```

The extension only adds the hook; it runs the `url-date-slash-restore-hook`
command from the pip package, so that command must be on `PATH`. If it is
missing, the hook fails and Qwen Code runs the tool unchanged.

Or skip the extension and add the hook to `~/.qwen/settings.json` yourself:

```json
{
  "hooks": {
    "PreToolUse": [
      { "matcher": ".*", "hooks": [{ "type": "command", "command": "url-date-slash-restore-hook" }] }
    ]
  }
}
```

The hook reads the session transcript for sources: tool results are trusted,
your messages are untrusted, the model's turns are never sources. It returns
the repaired input as `updatedInput`, which Qwen Code validates and
permission-checks like the original, so the hook never approves a call.
Hooks cannot change Qwen Code's reply text; for that, point Qwen Code at the
proxy (`OPENAI_BASE_URL=http://127.0.0.1:8040/v1`).

## Library

```python
from url_date_slash_restore import SourceIndex, repair, repair_value

idx = SourceIndex()
idx.add_text(tool_result_text)                 # trusted source
idx.add_text(user_message, trusted=False)      # untrusted source (see rules)
fixed_text, events = repair(model_text, idx)
fixed_args, events = repair_value(tool_args_dict, idx)
```

For OpenAI-format objects: `index_messages(request["messages"])`,
`repair_completion(response, idx)`, and `StreamRepairer(idx)` with `.chunk()`
called on each parsed SSE object and `.finish()` before `[DONE]`.

For Responses-format objects: `index_responses_request(request)`,
`repair_response(response, idx)`, and `ResponsesStreamRepairer(idx)`, used
like the Anthropic one below.

For Anthropic-format objects: `index_anthropic_request(request)`,
`repair_message(response, idx)`, and `AnthropicStreamRepairer(idx)`, whose
`.event()` takes each parsed SSE object and returns the list of objects to
send (an object's SSE event name is its `type`), plus `.finish()` at the end.

For any other stream of text deltas: `TextStreamRepairer(idx)`, whose
`.feed(delta)` returns the text that can go out now and `.flush()` the rest.

## When a URL is changed

A URL is replaced only when **all** of these hold:

1. it is not itself a trusted source URL,
2. it matches **exactly one** source URL once `/` and `-` are treated as the
   same character (two or more matches: left alone, logged `ambiguous`),
3. the host is the same, and
4. at least one swapped separator sits inside a date (`2026/12/09`,
   `2026-12`, `09/12/2026`). Without a date, `github.com/foo/bar-baz` and
   `github.com/foo-bar/baz` can be two real repos, so the URL is left alone
   (logged `not_date`).

Sources have a provenance. Tool results and system/developer prompts are
**trusted**. User text is an **untrusted** source, because a pasted link may
itself be the broken one. A trusted spelling always wins. A user-only
spelling is restored only in the direction models break links (a `-` back to
the user's `/`), never the reverse (logged `wrong_direction`). Assistant
messages are never sources.

A URL that the matcher has to cut inside itself, at a `)`, `]` or `}` that
closes a bracket of its own (`.../Foo_(bar)`, `?filter[id]=1`) or at a raw
ideograph in the path, is repaired only when its source was cut at the same
place and went on with the same text. Otherwise the repair would join the source's start to the model's
own ending, a URL no source contains, so it is left alone (logged
`truncated`). Text glued onto a link (`...48217中文说明`) is still repaired
when the source held the whole URL. That needs the source's text, so index
with `add_text`. A URL given to `add_urls` alone has no context, and a
reply cut at an ideograph is not repaired against it.

The package only ever copies real source text back. It never edits a URL
toward a spelling it merely thinks is more likely.

## Limits

- Only URLs that appear somewhere in the conversation can be restored. The
  proxy sees only the messages the client sends, so a URL that the client
  has already dropped from its history (truncation, compaction) is gone.
- The proxy holds at most 8 KiB of one in-progress URL. A longer URL-like
  run is released unrepaired (logged `hold_overflow`).
- When a choice's content is repaired, its non-streamed `logprobs` are set
  to `null`, because the tokens no longer spell the content. Streamed
  `logprobs` pass through as they are, and they no longer line up chunk by
  chunk with the content.
- SSE framing is kept (Chat Completions streams are relayed line by line,
  Responses and Anthropic streams event by event). Each `data:` line is treated as one JSON object;
  multi-line data fields are not reassembled.
- On the Responses API, a request that continues an earlier one with
  `previous_response_id` does not carry the earlier turns, so their URLs
  are not sources. Clients that resend the full `input` (Codex does) are not
  affected.
- With a model that also rewrites non-date separators, only date-shaped
  slips are restored, on purpose.
- A URL is cut at fullwidth or CJK punctuation (`（`, `，`, `。`) as text
  glued onto it, even when the punctuation is raw inside an IRI path.
  Such URLs are rare (browsers and tools send them percent-encoded), and
  one cut there is compared only up to the cut.
- Some cut URLs are left unrepaired that could have been repaired: a URL
  ending in its own `)` with Chinese text glued right after it, a Markdown
  link whose text is the URL itself, and a URL seen with more than 16
  different endings after the cut. A stray unmatched `)` inside a source
  URL (`.../a)b`) is not recognized as part of it. A date that comes after
  the first `]` or `)` of a URL (`.../items[0]/2025/11/19`, an IPv6 host
  `https://[2001:db8::1]/...`) is not repaired, because the URL is matched
  only up to that bracket.
- In a stream, Chinese text glued right onto a cut URL is held back until
  the next space or punctuation, so the repair sees the whole ending.

## Tests

```
pip install -e ".[test]"
pytest
```

The Pydantic AI and LangChain tests are skipped unless those packages are
installed. The TypeScript port has its own tests: `cd integrations/js && node --test test/`.

## License

MIT
