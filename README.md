# url-date-slash-restore

Some LLMs quietly rewrite URLs while copying them. The common case is a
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

- **Library**, no dependencies: works on plain text, JSON tool arguments, and
  OpenAI Chat Completions responses (plain and streamed).
- **Proxy**: an OpenAI-compatible reverse proxy you put in front of vLLM,
  SGLang, llama.cpp or any `/v1` server. Any agent works with it unchanged;
  you only change its `base_url`.
- **Hermes Agent plugin**: [hermes-url-date-slash-restore](https://github.com/Harry-2546/hermes-url-date-slash-restore)
  (same rules, wired to Hermes hooks).

## Proxy

```
pip install "url-date-slash-restore[proxy]"
url-date-slash-restore-proxy --upstream http://127.0.0.1:8000 --port 8040 --log repairs.jsonl
```

Point the agent at `http://127.0.0.1:8040/v1`. `POST /v1/chat/completions`
is repaired. Everything else (`/v1/models`, embeddings, errors) passes
through untouched.

- Sources are the URLs in the request's messages. Chat requests carry the
  whole conversation, so the proxy stores nothing between requests.
- The proxy repairs `message.content`, `tool_calls[].function.arguments` and
  the legacy `function_call.arguments`. Arguments are repaired as raw JSON
  text, so their formatting is preserved byte for byte. Reasoning fields are
  not touched.
- Streaming stays streaming. Text passes straight through, and only a URL
  still being written is held back, until the first character that ends it.
  Tool-call argument deltas are handled the same way.
- Disable it without removing it with `URL_DATE_SLASH_RESTORE_DISABLE=1`.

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
- SSE is relayed line by line, keeping the event framing. Each `data:` line
  is treated as one JSON object (the OpenAI format); multi-line data fields
  are not reassembled.
- For now the proxy speaks Chat Completions only. `/v1/responses` and
  Anthropic `/v1/messages` pass through unrepaired.
- With a model that also rewrites non-date separators, only date-shaped
  slips are restored, on purpose.

## Tests

```
pip install -e ".[test]"
pytest
```

## License

MIT
