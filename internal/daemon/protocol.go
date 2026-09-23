package daemon

import (
	"encoding/json"
	"fmt"
	"log/slog"
	"net/http"
	"strings"
)

// This file defines the wire protocol that Atuin AI's CLI speaks to its "hub".
//
// Atuin AI POSTs to `/api/cli/chat` with `Accept: text/event-stream` and a JSON
// body (see chatRequest). It expects a Server-Sent Events stream back where each
// event has a named `event:` type and a JSON `data:` payload. A single response
// represents ONE assistant turn: zero or more `text`/`tool_call` frames followed
// by a terminal `done` (or `error`).
//
// Atuin runs the agentic loop client-side: after a `done` that contained tool
// calls, the CLI executes those tools locally and issues a brand-new request
// with the tool results appended to `messages`. That makes igor stateless
// per request — we never execute tools ourselves, we just translate one LLM
// turn.

// chatRequest is the body Atuin AI sends to `/api/cli/chat`.
//
// The shapes here mirror crates/atuin-ai/src/stream.rs (request assembly) and
// crates/atuin-ai/src/tui/state.rs `events_to_messages` (the `messages` array).
type chatRequest struct {
	// Messages is an Anthropic-style messages array. Each element is one of:
	//   {"role":"user","content":"..."}                       (plain string)
	//   {"role":"assistant","content":"..."}                  (plain string)
	//   {"role":"assistant","content":[{type:text|tool_use}]} (content blocks)
	//   {"role":"user","content":[{type:tool_result,...}]}    (tool result)
	Messages []json.RawMessage `json:"messages"`
	// Context carries machine identity: os, shell, pwd, distro, last_command.
	Context clientContext `json:"context"`
	// Config carries capabilities (which client tools exist), an optional model
	// override, and skill summaries.
	Config chatConfig `json:"config"`
	// InvocationID is an opaque id for this invocation (echoed for tracing).
	InvocationID string `json:"invocation_id"`
	// SessionID, when present, ties this turn to a prior conversation. igor
	// is stateless so it simply echoes it back in the `done` frame.
	SessionID string `json:"session_id"`
}

// clientContext mirrors ClientContext::to_json in crates/atuin-ai/src/context.rs.
type clientContext struct {
	OS          string `json:"os"`
	Shell       string `json:"shell"`
	PWD         string `json:"pwd"`
	Distro      string `json:"distro"`
	LastCommand string `json:"last_command"`
}

type chatConfig struct {
	Capabilities   []string       `json:"capabilities"`
	Model          string         `json:"model"`
	UserContexts   []userContext  `json:"user_contexts"`
	Skills         []skillSummary `json:"skills"`
	SkillsOverflow string         `json:"skills_overflow"`
}

// userContext is one user-authored context file (TERMINAL.md), already
// interpolated by the client. It mirrors crate::user_context::UserContext.
type userContext struct {
	Path string `json:"path"`
	Data string `json:"data"`
}

// skillSummary mirrors crate::skills::SkillSummary as serialized into config.
type skillSummary struct {
	Name        string `json:"name"`
	Description string `json:"description"`
}

// frameWriter emits Atuin-format SSE frames to an HTTP response.
type frameWriter struct {
	w       http.ResponseWriter
	flusher http.Flusher

	// debug, when set, makes the writer accumulate the assistant's answer so it
	// can be logged as a single DEBUG line when the turn completes.
	debug     bool
	answer    strings.Builder  // accumulated text deltas
	toolCalls []loggedToolCall // accumulated tool calls

	calls int // tool_call frames emitted this turn
}

// loggedToolCall is one tool call captured for the answer debug log.
type loggedToolCall struct {
	ID    string `json:"id"`
	Name  string `json:"name"`
	Input string `json:"input"`
}

// newFrameWriter starts the SSE response. sessionID is also sent as the
// x-atuin-ai-session-id header so the client learns it before the first frame.
func newFrameWriter(w http.ResponseWriter, sessionID string) (*frameWriter, error) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		return nil, fmt.Errorf("response writer does not support streaming")
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("x-atuin-ai-session-id", sessionID)
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("X-Accel-Buffering", "no")
	w.WriteHeader(http.StatusOK)
	flusher.Flush()
	return &frameWriter{w: w, flusher: flusher}, nil
}

// emit writes a single SSE frame: `event: <name>` + `data: <json>` + blank line.
func (f *frameWriter) emit(event string, payload any) error {
	data, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	if _, err := fmt.Fprintf(f.w, "event: %s\ndata: %s\n\n", event, data); err != nil {
		return err
	}
	f.flusher.Flush()
	return nil
}

// The frame helpers below match the event names parsed in
// crates/atuin-ai/src/stream.rs.

func (f *frameWriter) text(content string) error {
	if f.debug {
		f.answer.WriteString(content)
	}
	return f.emit("text", map[string]string{"content": content})
}

// toolCall emits one tool_call frame. Only the first call of a turn is sent:
// Atuin executes a turn's calls concurrently against shared resources (the
// history sqlite DB) and hangs on parallel calls. Upstreams are asked for one
// call per turn, but Ollama ignores that, so it is enforced here; the model
// sees the one result and re-issues the rest on its next turn.
func (f *frameWriter) toolCall(id, name string, input json.RawMessage) error {
	f.calls++
	if f.calls > 1 {
		slog.Warn("dropping extra tool call in turn", "id", id, "name", name)
		return nil
	}
	input = toolInput(input)
	if f.debug {
		f.toolCalls = append(f.toolCalls, loggedToolCall{ID: id, Name: name, Input: string(input)})
	}
	return f.emit("tool_call", struct {
		ID    string          `json:"id"`
		Name  string          `json:"name"`
		Input json.RawMessage `json:"input"`
	}{ID: id, Name: name, Input: input})
}

func (f *frameWriter) done(sessionID string) error {
	if f.debug {
		// One log line for the whole answer, mirroring the single "upstream
		// request" line, so a turn reads as request -> answer.
		slog.Debug("upstream answer",
			"session", sessionID,
			"text", f.answer.String(),
			"tool_calls", f.toolCalls)
	}
	return f.emit("done", map[string]string{"session_id": sessionID})
}

func (f *frameWriter) errorFrame(message string) error {
	return f.emit("error", map[string]string{"message": message})
}
