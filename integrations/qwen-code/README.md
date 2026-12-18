# Qwen Code extension

Registers the `url-date-slash-restore-hook` PreToolUse hook in Qwen Code.
The hook itself comes from the Python package:

```
pip install url-date-slash-restore
qwen extensions install Harry-2546/url-date-slash-restore:url-date-slash-restore
```

`.claude-plugin/marketplace.json` at the repository root lists this directory,
which is how `qwen extensions install <repo>:<plugin>` finds it. See the
[Qwen Code section](../../README.md#qwen-code) of the main README for what the
hook does.
