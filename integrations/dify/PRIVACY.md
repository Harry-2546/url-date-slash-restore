# Privacy policy

This plugin does not collect, store or share any user data.

- Prompts, tool definitions and model parameters are sent only to the
  OpenAI-API-compatible endpoint that you configure for each model, exactly as
  Dify's own OpenAI-API-compatible provider does.
- The API key you enter is stored by Dify with the other model credentials and
  is sent only to that endpoint.
- The URL repair runs inside the plugin process, in memory, on the prompt and
  the response of the current call. Nothing is written to disk and nothing is
  kept between calls.
- When a URL is repaired, the plugin writes one log line with the old and new
  URL to the plugin daemon's log, as any Dify plugin log line.
- The plugin makes no other network requests and contains no analytics or
  telemetry.

Questions: https://github.com/Harry-2546/url-date-slash-restore/issues
