# url-date-slash-restore for pi, OpenCode and Kilo

Qwen models sometimes copy a URL with its date path rewritten:
`https://example.org/news/2025/11/19/48217` comes back as
`https://example.org/news/2025-11-19/48217`, so the agent fetches or cites a
page that doesn't exist. This package puts the original URL back inside the
agent, before a tool runs and before the reply is saved. It is a TypeScript
port of the [Python package](https://github.com/Harry-2546/url-date-slash-restore)
with the same matching rules, checked against it on 600 generated cases.

A URL the model writes is replaced only when it matches exactly one URL the
model was given (system prompt, tool results, user messages) once `/` and `-`
are treated as the same character, has the same host, and at least one of the
swapped separators sits inside a date. Zero or several matches leave it alone.
A URL the user typed can only be repaired from `-` back to `/`, so a broken
link the user pasted never overwrites a good one. The model's own earlier
replies are never used as sources.

| Agent | Tool-call arguments | Reply text |
|---|---|---|
| pi | yes | yes |
| OpenCode 1.x | yes | yes |
| Kilo CLI | yes | yes |
| OpenCode 2.x | yes | no (OpenCode 2 has no hook for finished text) |

For reply text in OpenCode 2, or for any other agent, run the
[proxy](https://github.com/Harry-2546/url-date-slash-restore#quick-start)
between the agent and the model server instead.

## pi

```bash
pi install npm:url-date-slash-restore
```

or try it for one run with `pi -e npm:url-date-slash-restore`. Installing from
GitHub also works: `pi install git:github.com/Harry-2546/url-date-slash-restore`
(the repository root's `package.json` points pi at `integrations/js/src/pi.ts`).

## OpenCode and Kilo

```bash
opencode plugin url-date-slash-restore   # OpenCode 1
kilo plugin url-date-slash-restore       # Kilo CLI
```

Or add the package to `plugin` (OpenCode 1, Kilo) or `plugins` (OpenCode 2) in
your config, for example `opencode.json`:

```json
{
  "plugin": ["url-date-slash-restore"]
}
```

## Notes

The package ships TypeScript source. pi, OpenCode and Kilo load it as is;
plain Node does not strip types inside `node_modules`, so importing it from
your own Node code needs a TypeScript-aware loader.

## Settings

- `URL_DATE_SLASH_RESTORE_LOG=/path/repairs.jsonl` appends one JSON line per decision.
- `URL_DATE_SLASH_RESTORE_DISABLE=1` turns it off.

## Tests

From `integrations/js` in the repository, with Node 22.18 or newer (the tests
are not in the npm package):

```bash
node --test test/
```

`test/parity.json` holds cases run through the Python matcher
(`test/gen_parity.py`); the TypeScript matcher must produce the same output and
the same decisions.
