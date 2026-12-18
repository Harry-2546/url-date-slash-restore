# OpenAI-compatible + URL date-slash restore

A model provider for any OpenAI-API-compatible server (vLLM, SGLang, llama.cpp,
Ollama, LM Studio, LiteLLM...) that also fixes one specific copying mistake:
some models, Qwen in particular, rewrite the date inside a URL they copy, so
`https://example.org/news/2025/11/19/48217` comes back as
`https://example.org/news/2025-11-19/48217` and the link breaks. This provider
puts the original URL back in the reply and in tool-call arguments.

Source and issues: https://github.com/Harry-2546/url-date-slash-restore

## Setup

1. Install the plugin, then open **Settings > Model Provider** and add a model
   under **OpenAI-compatible + URL date-slash restore**.
2. Fill in the fields as for Dify's OpenAI-API-compatible provider:
   - **Model Name** and, if the server uses another name, **model name for API endpoint**
   - **API Base URL**, for example `http://host:8000/v1`
   - **API Key**, if your server needs one
   - **Completion mode**, **Model context size**, **Upper bound for max tokens**
   - **Function Call Type** (`Tool Call` for most servers) and **Stream function calling**
3. Use the model in chat apps, agents and workflows as usual.

## What it changes

After each response (plain or streamed), a URL in the reply or in tool-call
arguments is replaced only when:

- exactly one URL in the prompt matches it with `/` and `-` treated as equal,
- it has the same host, and
- at least one of the differences is a swapped separator inside a date.

The original URLs come only from the prompt: system prompts and tool results
are trusted, user messages are used only to undo the `/` to `-` change, and
the model's own earlier replies are never used. Everything else is passed
through unchanged. Streamed text is held back only while a URL is still being
written, so it arrives whole and already repaired.

The repair logic is the [url-date-slash-restore](https://pypi.org/project/url-date-slash-restore/)
Python package (MIT), which also provides a proxy, a LiteLLM callback, an Open
WebUI filter and other integrations.

## Requirements

An OpenAI-API-compatible chat completions endpoint reachable from the Dify
plugin daemon. No other account or API is needed.

## Privacy

See [PRIVACY.md](PRIVACY.md). The plugin sends your prompts only to the
endpoint you configure, and stores nothing.
