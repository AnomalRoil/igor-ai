# igor-ai

A thin daemon that lets [Atuin AI](https://github.com/atuinsh/atuin) talk to a
local [Ollama](https://ollama.com) instance (the default), the
[exe.dev LLM gateway](https://exe.dev/docs/shelley/llm-gateway), or directly to the
Anthropic or OpenAI APIs — without an Atuin Hub account.

## Why

Atuin AI's CLI speaks a custom "hub" protocol (an SSE stream on
`POST /api/cli/chat`); it does not speak the Anthropic or OpenAI API. igor-ai
terminates that protocol, translates one assistant turn to whichever upstream
you configure, and streams the result back in Atuin's frame format.

Atuin runs the tool/agent loop **client-side**: after a turn that contains tool
calls, the CLI executes those tools locally and re-issues the request with the
results appended. So igor-ai is stateless per request — it never executes tools,
it just translates a single LLM turn.

```
Atuin AI CLI ──/api/cli/chat (hub SSE)──▶ igor-ai ──┬─▶ Ollama (default, local models, no key)
                                                     ├─▶ exe.dev gateway (no key)
                                                     ├─▶ Anthropic Messages API
                                                     └─▶ OpenAI Chat Completions API
```

## Install / run

```sh
go build -o igor-ai ./cmd/igor-ai
./igor-ai
```

By default it listens on `127.0.0.1:8788` and talks to a local Ollama instance
(`http://localhost:11434`) using the model
`hf.co/google/gemma-4-12B-it-qat-q4_0-gguf:Q4_0` — no API key, nothing leaves
your machine. Make sure Ollama is running and the model is pulled:

```sh
ollama pull hf.co/google/gemma-4-12B-it-qat-q4_0-gguf:Q4_0
```

To use the exe.dev gateway instead (Anthropic dialect, no API key required inside
an exe.dev VM, where the gateway authenticates the VM), set `IGOR_BACKEND=gateway`.

## Run in the background

igor-ai is a long-lived daemon, so you'll usually want it running in the
background and surviving logout/reboot. Pick whichever fits your machine.

### systemd (Linux)

Drop a user service at `~/.config/systemd/user/igor-ai.service`:

```ini
[Unit]
Description=igor-ai — Atuin AI ↔ local/upstream LLM bridge
After=network-online.target

[Service]
ExecStart=%h/.local/bin/igor-ai
Restart=on-failure
# Configure via env here, or rely on ~/.config/atuin/config.toml
# Environment=IGOR_BACKEND=gateway
# Environment=IGOR_MODEL=claude-opus-4-8

[Install]
WantedBy=default.target
```

Then install the binary somewhere stable, enable, and start it:

```sh
go build -o ~/.local/bin/igor-ai ./cmd/igor-ai
systemctl --user daemon-reload
systemctl --user enable --now igor-ai
# survive logout (start at boot, no active session needed):
loginctl enable-linger "$USER"

systemctl --user status igor-ai      # check it's running
journalctl --user -u igor-ai -f      # follow logs
```

### launchd (macOS)

Create `~/Library/LaunchAgents/dev.exe.igor-ai.plist`:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>            <string>dev.exe.igor-ai</string>
  <key>ProgramArguments</key> <array><string>/usr/local/bin/igor-ai</string></array>
  <key>RunAtLoad</key>        <true/>
  <key>KeepAlive</key>        <true/>
  <key>StandardOutPath</key>  <string>/tmp/igor-ai.log</string>
  <key>StandardErrorPath</key><string>/tmp/igor-ai.log</string>
</dict>
</plist>
```

```sh
go build -o /usr/local/bin/igor-ai ./cmd/igor-ai
launchctl load ~/Library/LaunchAgents/dev.exe.igor-ai.plist
```

### nohup (quick and dirty)

No supervisor, won't restart on crash or reboot — fine for a quick try:

```sh
nohup ./igor-ai > igor-ai.log 2>&1 &
```

## Point Atuin at it

In `~/.config/atuin/config.toml`:

```toml
[ai]
endpoint = "http://127.0.0.1:8788"
api_token = "local"   # any non-empty value; this bypasses Atuin Hub login
```

Setting `api_token` makes the Atuin CLI send it as a bearer token and skip the
Hub OAuth flow entirely. igor-ai ignores the value unless you set
`IGOR_INCOMING_TOKEN` (see below).

## Configuration

igor-ai can be configured two ways, merged in increasing order of precedence:

1. **Backend preset defaults**
2. **Atuin's own `config.toml`** — an `[ai.igor]` table (see below)
3. **Environment variables** (`IGOR_*`) — always win, useful for one-off runs

### One config file (recommended)

Atuin ignores config keys it doesn't recognise, so you can keep everything in
`~/.config/atuin/config.toml` and avoid a second config source:

```toml
[ai]
endpoint = "http://127.0.0.1:8788"
api_token = "local"

[ai.igor]
backend = "ollama"             # ollama | gateway | gateway-openai | anthropic | openai
model   = "hf.co/google/gemma-4-12B-it-qat-q4_0-gguf:Q4_0"
# api_key       = "sk-..."     # for the anthropic / openai backends
# listen        = "127.0.0.1:8788"
# base_url      = "..."        # override the upstream base URL
# max_tokens    = 4096
# incoming_token = "..."       # require this bearer token from Atuin
# debug         = true         # log upstream requests and answers
```

igor-ai reads `[ai].endpoint` to **derive its own listen address**, so the two
can't drift — set the endpoint once and igor-ai binds the matching host:port
(override with `[ai.igor].listen` or `IGOR_LISTEN` if you want them to differ).

igor-ai finds the file the same way Atuin does: `$ATUIN_CONFIG_DIR/config.toml`,
then `$XDG_CONFIG_HOME/atuin/config.toml`, then `~/.config/atuin/config.toml`
(or set `IGOR_ATUIN_CONFIG` to point at it explicitly). A missing file is fine.

### Environment variables

Every `[ai.igor]` key has an env-var equivalent that overrides it:

| Variable | `[ai.igor]` key | Default | Meaning |
| --- | --- | --- | --- |
| `IGOR_BACKEND` | `backend` | `ollama` | `ollama`, `gateway`, `gateway-openai`, `anthropic`, or `openai` |
| `IGOR_MODEL` | `model` | per-backend | Model id (e.g. `claude-opus-4-8`, `gpt-4o`) |
| `IGOR_LISTEN` | `listen` | from endpoint, else `127.0.0.1:8788` | Bind address |
| `IGOR_API_KEY` | `api_key` | — | Key for the `anthropic` / `openai` backends |
| `IGOR_BASE_URL` | `base_url` | per-backend | Override the upstream base URL |
| `IGOR_MAX_TOKENS` | `max_tokens` | `4096` | Max response tokens |
| `IGOR_INCOMING_TOKEN` | `incoming_token` | — | If set, require this bearer token from Atuin |
| `IGOR_DEBUG` | `debug` | `false` | Verbose logging: full upstream request body and assembled answer per turn |

For the direct backends the key may also come from `ANTHROPIC_API_KEY` /
`OPENAI_API_KEY`.

### Backends

- **`ollama`** (default) — local models via [Ollama](https://ollama.com)'s
  OpenAI-compatible endpoint, default model
  `hf.co/google/gemma-4-12B-it-qat-q4_0-gguf:Q4_0`. **No API key**, so nothing
  leaves your machine and there are no provider secrets to leak. Honors
  `OLLAMA_HOST` (defaults to `http://localhost:11434`).
- **`gateway`** — exe.dev gateway, Anthropic dialect, no key needed.
- **`gateway-openai`** — exe.dev gateway, OpenAI dialect, no key needed.
- **`anthropic`** — `api.anthropic.com`; set `IGOR_API_KEY` (or `ANTHROPIC_API_KEY`).
- **`openai`** — `api.openai.com`; set `IGOR_API_KEY` (or `OPENAI_API_KEY`).

### Choosing a model

```sh
# default: local Ollama with the bundled default model (no flags needed)
./igor-ai

# a different local Ollama model
IGOR_MODEL=qwen2.5-coder ./igor-ai

# exe.dev gateway with a specific Claude model
IGOR_BACKEND=gateway IGOR_MODEL=claude-opus-4-8 ./igor-ai

# your own OpenAI key
IGOR_BACKEND=openai IGOR_API_KEY=sk-... IGOR_MODEL=gpt-4o ./igor-ai
```

> For the `ollama` backend, pick a model that supports tool calling (e.g. the
> default Gemma, `qwen2.5-coder`, `mistral-nemo`) so Atuin's file/shell tools
> work. `ollama pull <model>` first.

Atuin can also override the model per session via `ATUIN_AI__MODEL`, which it
sends as `config.model`; that takes precedence over `IGOR_MODEL`.

See the [gateway model list](https://exe.dev/llm-gateway-models) for valid ids.

### Debugging

igor-ai logs to stderr via `slog`. Set `IGOR_DEBUG=true` (or `debug = true` in
`[ai.igor]`) to raise the level to `DEBUG`, which logs, for every turn, the full
upstream request body sent to the provider and the assembled assistant answer
(text plus any tool calls) — so you can see exactly what goes out and comes back.

```sh
IGOR_DEBUG=true ./igor-ai
```

> Debug logs include prompts, message history and tool inputs in full. Keep it
> off in shared environments.

## Health check

```sh
curl -s http://127.0.0.1:8788/healthz
# {"status":"ok","wire":"anthropic","model":"claude-sonnet-4-6"}
```

## Tests

```sh
go test ./...
```

The suite covers SSE parsing, tool-schema contracts, Anthropic↔OpenAI message
translation, and end-to-end `/api/cli/chat` flows against mock upstreams (both
dialects). The Atuin repo carries matching contract tests
(`crates/atuin-ai/src/tui/state.rs`, module `igor_contract_tests`) that pin the
request wire format igor-ai depends on.
