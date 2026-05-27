# Configuration

For basic configuration instructions, see [this documentation](https://developers.openai.com/codex/config-basic).

For advanced configuration instructions, see [this documentation](https://developers.openai.com/codex/config-advanced).

For a full configuration reference, see [this documentation](https://developers.openai.com/codex/config-reference).

## Chat Completions compatibility

Providers that expose an OpenAI-compatible Chat Completions endpoint but do not
implement the Responses API can opt into the built-in Responses-to-Chat
translation layer:

```toml
model_provider = "chat-compatible"

[model_providers.chat-compatible]
name = "Chat Compatible"
base_url = "https://example.com/v1"
env_key = "CHAT_COMPATIBLE_API_KEY"
wire_api = "responses"
responses_api_shim = "chat_completions"
```

Codex still builds and consumes Responses-shaped turns internally; only the
outbound provider request is translated to `/chat/completions`.

The shim supports assistant text/refusals, function tools, namespace tools,
freeform custom tools, client `tool_search`, tool outputs, images in user
messages, structured JSON output, verbosity, reasoning effort, storage control,
prompt cache keys, metadata, token usage, and prior local shell call history.
Hosted Responses-only tools such as `web_search`, `file_search`,
`code_interpreter`, `computer_use`, `mcp`, and `image_generation` fail fast
with a clear configuration error instead of being silently dropped.

## Lifecycle hooks

Admins can set top-level `allow_managed_hooks_only = true` in
`requirements.toml` to ignore user, project, and session hook configs while
still allowing managed hooks from requirements and managed config layers. This
setting is only supported in `requirements.toml`; putting it in `config.toml`
does not enable managed-hooks-only mode.
