# igor

igor is a self-hosted server for the [Atuin AI](https://github.com/atuinsh/atuin-ai) terminal agent. It speaks the Atuin AI protocol on `POST /api/cli/chat` and translates each turn to a local [Ollama](https://ollama.com) instance (the default), the [exe.dev LLM gateway](https://exe.dev/docs/shelley/llm-gateway), or the Anthropic or OpenAI APIs.

Compared with the official `atuin-ai` server, igor:

- Ships as a single Go binary with no runtime dependencies.
- Talks to the Anthropic Messages API natively, and to the exe.dev gateway in both its Anthropic and OpenAI dialects.
- Recovers tool calls that Ollama models write as plain-text JSON instead of structured calls.
- Repairs conversation history before sending it upstream: orphaned tool results and empty assistant text no longer make the provider reject the turn.

The Atuin AI client runs the tool loop itself. After a turn with tool calls, it runs the tools locally and sends the results in the next request. igor is stateless per request: it never runs tools, it translates one model turn.

```
atuin-ai ──/api/cli/chat (SSE)──▶ igor ──┬─▶ Ollama (default, local models, no key)
                                          ├─▶ exe.dev gateway (no key)
                                          ├─▶ Anthropic Messages API
                                          └─▶ OpenAI Chat Completions API
```

## Install igor

Install with Go:

```sh
go install github.com/AnomalRoil/igor-ai/cmd/igor@latest
```

Or download a prebuilt binary for Linux or macOS (amd64, arm64) from the [releases page](https://github.com/AnomalRoil/igor-ai/releases). Each release carries a `checksums.txt` with SHA-256 sums.

Check the installed version:

```sh
igor -version
```

`igor -help` lists the flags and environment variables.

## Run igor

By default igor listens on `127.0.0.1:8788` and uses a local Ollama instance at `http://localhost:11434` with the model `hf.co/google/gemma-4-12B-it-qat-q4_0-gguf:Q4_0`. No API key is needed and nothing leaves your machine. Start Ollama, pull the model, then start igor:

```sh
ollama pull hf.co/google/gemma-4-12B-it-qat-q4_0-gguf:Q4_0
igor
```

igor logs one line at startup with the listen address, upstream wire, model, the config file it read, and whether incoming authentication is on. It stops cleanly on SIGINT or SIGTERM.

To use the exe.dev gateway instead, set `IGOR_BACKEND=gateway`. Inside an exe.dev VM the gateway authenticates the VM, so no API key is needed.

## Set up the Atuin AI client

The Atuin AI client moved out of Atuin in v18.25.0 into its own `atuin-ai` binary. To set it up:

1. Install the client:

   ```sh
   cargo install --locked --git https://github.com/atuinsh/atuin-ai atuin-ai
   ```

2. Add the shell hook after your existing `atuin init` line:

   ```sh
   # ~/.zshrc
   eval "$(atuin-ai init zsh)"

   # ~/.bashrc
   eval "$(atuin-ai init bash)"

   # ~/.config/fish/config.fish
   atuin-ai init fish | source
   ```

3. Point the client at igor in `~/.atuin/ai.toml`:

   ```toml
   endpoint = "http://127.0.0.1:8788"
   # api_token = "..."   # only needed when igor sets incoming_token
   ```

No Atuin Hub account is involved. igor derives its own listen address from `endpoint`, so set the address once, in that file.

## Configure igor

igor merges its settings in increasing order of precedence:

1. Backend preset defaults.
2. The `[igor]` table in `ai.toml`.
3. Environment variables.

### The `[igor]` table

igor keeps its settings in the same `ai.toml` as the client; the client ignores the `[igor]` table. TOML assigns every key after a `[table]` header to that table, so keep the client's top-level keys (`endpoint`, `api_token`, `model`) above the `[igor]` header:

```toml
endpoint = "http://127.0.0.1:8788"
# api_token = "..."

[igor]
backend = "ollama"              # ollama | gateway | gateway-openai | anthropic | openai
model   = "hf.co/google/gemma-4-12B-it-qat-q4_0-gguf:Q4_0"
# api_key           = "sk-..."  # anthropic and openai backends
# base_url          = "..."     # override the upstream base URL
# listen            = "127.0.0.1:8788"
# max_tokens        = 16384
# incoming_token    = "..."     # require this bearer token from the client
# anthropic_version = "2023-06-01"
# idle_timeout      = "5m"      # give up on an upstream silent for this long
# debug             = true      # log upstream requests and answers
```

If `ai.toml` holds an `api_key`, make it readable only by you (`chmod 600`).

igor reads `$IGOR_ATUIN_CONFIG` when that variable is set. Otherwise it finds `ai.toml` the way the client does:

1. `$ATUIN_CONFIG_DIR/ai.toml`, when `ATUIN_CONFIG_DIR` is set
2. `$ATUIN_HOME/ai.toml`, when `ATUIN_HOME` is an absolute path
3. `~/.atuin/ai.toml`, when it exists
4. `$XDG_CONFIG_HOME/atuin/ai.toml` when `XDG_CONFIG_HOME` is an absolute path, otherwise `~/.config/atuin/ai.toml`

A missing file is fine: igor runs on defaults and environment variables.

### Listen address

igor binds the host and port of `endpoint`, with port 80 when `endpoint` has none. Without an `endpoint`, igor binds `127.0.0.1:8788`. To bind something else, set `listen` or `IGOR_LISTEN`. igor serves plain HTTP, so an `endpoint` with any scheme other than `http://` is an error unless `listen` is set.

### Model selection

The top-level `model` in `ai.toml`, the `ATUIN_AI__MODEL` variable, and the client's `/model` picker set the model per request. A per-request model overrides `[igor].model` and is passed upstream as is, except `default`, which selects igor's configured model. `GET /api/cli/models` lists that model as the only choice, under the alias `default`, so a saved pick follows later changes to `[igor].model`, `IGOR_MODEL` or `IGOR_BACKEND`.

When `IGOR_BACKEND` selects a different backend than the file's `backend`, igor ignores the file's `model`, `base_url` and `api_key`, since they belong to the other backend. If the file sets no `backend`, igor keeps its `model`. It also keeps its `api_key`, unless the file sets a `base_url`: igor then ignores both, so neither key nor URL reaches another provider.

### Environment variables

| Variable | `[igor]` key | Default | Meaning |
| --- | --- | --- | --- |
| `IGOR_BACKEND` | `backend` | `ollama` | `ollama`, `gateway`, `gateway-openai`, `anthropic`, or `openai` |
| `IGOR_MODEL` | `model` | per backend | Default model id, e.g. `claude-opus-4-8`, `gpt-4o` |
| `IGOR_LISTEN` | `listen` | from `endpoint`, else `127.0.0.1:8788` | Bind address |
| `IGOR_API_KEY` | `api_key` | none | Key for the `anthropic` and `openai` backends |
| `IGOR_BASE_URL` | `base_url` | per backend | Upstream base URL |
| `IGOR_MAX_TOKENS` | `max_tokens` | `16384` | Maximum response tokens; a truncated answer ends with a note to raise it |
| `IGOR_INCOMING_TOKEN` | `incoming_token` | none | Bearer token the client must send |
| `IGOR_ANTHROPIC_VERSION` | `anthropic_version` | `2023-06-01` | `anthropic-version` header on the Anthropic wire |
| `IGOR_IDLE_TIMEOUT` | `idle_timeout` | `5m` | Go duration, greater than zero; how long an upstream stream may stay silent |
| `IGOR_DEBUG` | `debug` | `false` | Log the full upstream request and assembled answer of each turn |
| `IGOR_ATUIN_CONFIG` | none | see lookup order | Path of the config file to read |
| `OLLAMA_HOST` | none | `http://localhost:11434` | Ollama address, as the `ollama` CLI reads it |
| `ANTHROPIC_API_KEY` | none | none | Fallback key for the `anthropic` backend |
| `OPENAI_API_KEY` | none | none | Fallback key for the `openai` backend |

`OLLAMA_HOST` accepts a full URL, `host:port`, or a bare host such as `gpu-box`. A bare host gets Ollama's default port 11434, but a URL without a port gets its scheme's port, 80 or 443: write `http://gpu-box:11434`.

### Backends

- **`ollama`** (default): local models through Ollama's OpenAI-compatible endpoint. No API key, so there are no provider secrets to leak.
- **`gateway`**: exe.dev gateway, Anthropic dialect, no key.
- **`gateway-openai`**: exe.dev gateway, OpenAI dialect, no key.
- **`anthropic`**: `api.anthropic.com`; set `IGOR_API_KEY` or `ANTHROPIC_API_KEY`.
- **`openai`**: `api.openai.com`; set `IGOR_API_KEY` or `OPENAI_API_KEY`.

For the `ollama` backend, pick a model that supports tool calling, such as the default Gemma, `qwen2.5-coder` or `mistral-nemo`, so the client's file and shell tools work. Run `ollama pull MODEL` first.

These commands start igor with different upstreams:

```sh
# a different local Ollama model
IGOR_MODEL=qwen2.5-coder igor

# exe.dev gateway with a specific Claude model
IGOR_BACKEND=gateway IGOR_MODEL=claude-opus-4-8 igor

# your own OpenAI key
IGOR_BACKEND=openai IGOR_API_KEY=sk-... IGOR_MODEL=gpt-4o igor
```

See the [gateway model list](https://exe.dev/llm-gateway-models) for valid gateway model ids.

### Atuin v18.24 and earlier

Atuin up to v18.24 has the AI client built in and reads `[ai]` from its `config.toml`. When igor finds no `ai.toml`, it reads `config.toml` instead, from the first of these locations whose variable is set: `$ATUIN_CONFIG_DIR/config.toml`, `$XDG_CONFIG_HOME/atuin/config.toml`, or `~/.config/atuin/config.toml`. igor takes the listen address from `[ai].endpoint` and its settings from `[ai.igor]`, with the same keys as `[igor]`:

```toml
[ai]
endpoint = "http://127.0.0.1:8788"
api_token = "local"   # any non-empty value skips the Atuin Hub login

[ai.igor]
backend = "ollama"
```

igor never merges the two files: the first one found wins.

## Security

igor accepts connections from the local machine only, unless you set `incoming_token`. If the listen address is not loopback (`127.0.0.0/8`, `::1`, `localhost`) and neither `incoming_token` nor `IGOR_INCOMING_TOKEN` is set, igor refuses to start. An empty host, as in `:8788`, counts as non-loopback.

igor refuses browser requests, so a web page cannot drive it:

- A request with an `Origin` header gets 403.
- On a loopback listener, a `Host` other than a loopback address or `localhost` gets 403, which blocks DNS rebinding.
- A chat request without `Content-Type: application/json` gets 415.
- A chat request body over 16 MiB gets 413.

To require a token, set the same value in both tables of `ai.toml`:

```toml
endpoint = "http://127.0.0.1:8788"
api_token = "SHARED_TOKEN"

[igor]
incoming_token = "SHARED_TOKEN"
```

Replace `SHARED_TOKEN` with a random value, for example the output of `openssl rand -hex 32`. igor never adopts `api_token` as its own token; set both keys. The client then sends `Authorization: Bearer SHARED_TOKEN`, and igor rejects `/api/cli/chat` and `/api/cli/models` requests without it with 401.

## Check the server

`/healthz` reports the upstream wire, the default model and igor's version:

```sh
curl -s http://127.0.0.1:8788/healthz
# {"model":"hf.co/google/gemma-4-12B-it-qat-q4_0-gguf:Q4_0","status":"ok","version":"v0.1.0","wire":"openai"}
```

`GET /api/cli/models` returns the model list the client's `/model` picker shows: the configured model under the alias `default`, described by its backend. Any other method gets 405.

```sh
curl -s http://127.0.0.1:8788/api/cli/models
# {"default":"default","models":[{"alias":"default","name":"hf.co/google/gemma-4-12B-it-qat-q4_0-gguf:Q4_0","description":"ollama via igor"}]}
```

## Debug igor

igor logs to stderr. To log, for every turn, the full upstream request body and the assembled answer (text and tool calls), set `IGOR_DEBUG=true` or `debug = true` in `[igor]`:

```sh
IGOR_DEBUG=true igor
```

Debug logs include prompts, message history and tool inputs in full. Keep debug off in shared environments.

## Run in the background

igor is a long-lived daemon. Pick the supervisor that fits your machine.

### systemd (Linux)

Create a user service at `~/.config/systemd/user/igor.service`:

```ini
[Unit]
Description=igor, a server for Atuin AI
After=network-online.target

[Service]
ExecStart=%h/.local/bin/igor
Restart=on-failure
# Settings come from ~/.atuin/ai.toml; environment variables override them.
# Environment=IGOR_BACKEND=gateway
# Environment=IGOR_MODEL=claude-opus-4-8

[Install]
WantedBy=default.target
```

Install the binary, then enable and start the service:

```sh
GOBIN=~/.local/bin go install github.com/AnomalRoil/igor-ai/cmd/igor@latest
systemctl --user daemon-reload
systemctl --user enable --now igor
# keep it running after logout, and start it at boot
loginctl enable-linger "$USER"

systemctl --user status igor
journalctl --user -u igor -f
```

### launchd (macOS)

Create `~/Library/LaunchAgents/dev.exe.igor.plist`:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>            <string>dev.exe.igor</string>
  <key>ProgramArguments</key> <array><string>/usr/local/bin/igor</string></array>
  <key>RunAtLoad</key>        <true/>
  <key>KeepAlive</key>        <true/>
  <key>StandardOutPath</key>  <string>/tmp/igor.log</string>
  <key>StandardErrorPath</key><string>/tmp/igor.log</string>
</dict>
</plist>
```

Install the binary and load the agent:

```sh
GOBIN=/usr/local/bin go install github.com/AnomalRoil/igor-ai/cmd/igor@latest
launchctl load ~/Library/LaunchAgents/dev.exe.igor.plist
```

### nohup

Without a supervisor, igor does not restart after a crash or reboot. This is fine for a quick try:

```sh
nohup igor > igor.log 2>&1 &
```

## Run the tests

```sh
go test ./...
```

The suite covers SSE parsing, tool-schema contracts, Anthropic and OpenAI message translation, history repair, and end-to-end `/api/cli/chat` flows against mock upstreams on both wires.
