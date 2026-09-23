package daemon

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// atuinRequestBody is a realistic body matching what crates/atuin-ai/src/stream.rs
// sends: a multi-turn conversation including a prior tool_use / tool_result pair,
// plus capabilities, context, and config.model.
const atuinRequestBody = `{
  "messages": [
    {"role":"user","content":"what's in this dir?"},
    {"role":"assistant","content":[
      {"type":"text","text":"Let me look."},
      {"type":"tool_use","id":"toolu_prev","name":"execute_shell_command","input":{"command":"ls"}}
    ]},
    {"role":"user","content":[
      {"type":"tool_result","tool_use_id":"toolu_prev","content":"a.txt\nb.txt","is_error":false}
    ]}
  ],
  "context": {"os":"linux","shell":"bash","pwd":"/home/u/proj","distro":"Ubuntu"},
  "config": {
    "capabilities": ["client_invocations","client_v1_read_file","client_v1_execute_shell_command","client_v1_atuin_history"],
    "model": "claude-opus-4-8"
  },
  "invocation_id": "inv-123",
  "session_id": "sess-abc"
}`

// mockUpstream captures the request the provider made and returns canned SSE.
type mockUpstream struct {
	server   *httptest.Server
	gotBody  map[string]any
	gotPath  string
	gotAuth  string
	gotXKey  string
	respBody string
}

func newMockUpstream(t *testing.T, respBody string) *mockUpstream {
	t.Helper()
	m := &mockUpstream{respBody: respBody}
	m.server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		m.gotPath = r.URL.Path
		m.gotAuth = r.Header.Get("Authorization")
		m.gotXKey = r.Header.Get("x-api-key")
		b, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(b, &m.gotBody)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, respBody)
	}))
	t.Cleanup(m.server.Close)
	return m
}

func postChat(t *testing.T, srv *Server, body string) []recordedFrame {
	t.Helper()
	req := httptest.NewRequest(http.MethodPost, "/api/cli/chat", strings.NewReader(body))
	req.Header.Set("Accept", "text/event-stream")
	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s", rec.Code, rec.Body.String())
	}
	return parseFrames(t, rec.Body.Bytes())
}

func TestEndToEnd_AnthropicBackend(t *testing.T) {
	up := newMockUpstream(t, anthropicTextAndTool)
	cfg := &Config{
		Wire:             wireAnthropic,
		BaseURL:          up.server.URL,
		Model:            "default-model",
		MaxTokens:        1024,
		AnthropicVersion: anthropicVersion,
	}
	srv := NewServer(cfg)

	frames := postChat(t, srv, atuinRequestBody)

	// --- assert outbound frames to Atuin ---
	if got := joinText(frames); got != "Let me check." {
		t.Errorf("text = %q", got)
	}
	tc := framesByEvent(frames, "tool_call")
	if len(tc) != 1 || tc[0].Data["name"] != "execute_shell_command" {
		t.Fatalf("tool_call wrong: %+v", tc)
	}
	done := framesByEvent(frames, "done")
	if len(done) != 1 || done[0].Data["session_id"] != "sess-abc" {
		t.Fatalf("done frame wrong: %+v", done)
	}
	// done must be last.
	if frames[len(frames)-1].Event != "done" {
		t.Errorf("done is not the terminal frame: %+v", frames)
	}

	// --- assert request sent upstream ---
	if up.gotPath != "/v1/messages" {
		t.Errorf("upstream path = %q", up.gotPath)
	}
	if up.gotBody["model"] != "claude-opus-4-8" {
		t.Errorf("per-request model override not applied: %v", up.gotBody["model"])
	}
	if up.gotBody["stream"] != true {
		t.Errorf("stream not set")
	}
	sys, _ := up.gotBody["system"].(string)
	if !strings.Contains(sys, "/home/u/proj") || !strings.Contains(sys, "Ubuntu") {
		t.Errorf("system prompt missing context: %q", sys)
	}
	// messages forwarded unchanged (3 of them).
	msgs, _ := up.gotBody["messages"].([]any)
	if len(msgs) != 3 {
		t.Fatalf("forwarded %d messages, want 3", len(msgs))
	}
	// tools derived from capabilities.
	tools, _ := up.gotBody["tools"].([]any)
	names := map[string]bool{}
	for _, raw := range tools {
		if tm, ok := raw.(map[string]any); ok {
			names[tm["name"].(string)] = true
		}
	}
	for _, want := range []string{"read_file", "execute_shell_command", "atuin_history"} {
		if !names[want] {
			t.Errorf("upstream tools missing %q (got %v)", want, names)
		}
	}
	// Parallel tool calls must be disabled so the Atuin client never has to run
	// two tools (e.g. two atuin_history lookups) at once, which hangs it.
	tc2, ok := up.gotBody["tool_choice"].(map[string]any)
	if !ok {
		t.Fatalf("tool_choice not an object: %v", up.gotBody["tool_choice"])
	}
	if tc2["disable_parallel_tool_use"] != true {
		t.Errorf("disable_parallel_tool_use not set: %v", tc2)
	}
}

func TestEndToEnd_OpenAIBackend(t *testing.T) {
	up := newMockUpstream(t, openAITextAndTool)
	cfg := &Config{
		Wire:      wireOpenAI,
		BaseURL:   up.server.URL,
		APIKey:    "sk-test",
		Model:     "gpt-4o",
		MaxTokens: 1024,
	}
	srv := NewServer(cfg)

	frames := postChat(t, srv, atuinRequestBody)

	if got := joinText(frames); got != "Let me check." {
		t.Errorf("text = %q", got)
	}
	if tc := framesByEvent(frames, "tool_call"); len(tc) != 1 || tc[0].Data["name"] != "execute_shell_command" {
		t.Fatalf("tool_call wrong: %+v", tc)
	}
	if done := framesByEvent(frames, "done"); len(done) != 1 || done[0].Data["session_id"] != "sess-abc" {
		t.Fatalf("done frame wrong: %+v", done)
	}

	// upstream request shape
	if up.gotPath != "/v1/chat/completions" {
		t.Errorf("upstream path = %q", up.gotPath)
	}
	if up.gotAuth != "Bearer sk-test" {
		t.Errorf("auth header = %q", up.gotAuth)
	}
	// translated messages: system + user + assistant(toolcall) + tool = 4
	msgs, _ := up.gotBody["messages"].([]any)
	if len(msgs) != 4 {
		t.Fatalf("translated %d messages, want 4: %v", len(msgs), msgs)
	}
	first, _ := msgs[0].(map[string]any)
	if first["role"] != "system" {
		t.Errorf("first message not system: %v", first)
	}
	// Parallel tool calls disabled — mirrors the Anthropic path.
	if up.gotBody["parallel_tool_calls"] != false {
		t.Errorf("parallel_tool_calls should be false, got %v", up.gotBody["parallel_tool_calls"])
	}
}

func TestEndToEnd_OllamaBackend(t *testing.T) {
	// Ollama speaks the OpenAI wire but uses max_tokens and no Authorization.
	up := newMockUpstream(t, openAITextAndTool)
	cfg := &Config{
		Wire:       wireOpenAI,
		BaseURL:    up.server.URL,
		Model:      "llama3.1",
		MaxTokens:  1024,
		tokenParam: "max_tokens",
	}
	srv := NewServer(cfg)

	frames := postChat(t, srv, atuinRequestBody)

	if got := joinText(frames); got != "Let me check." {
		t.Errorf("text = %q", got)
	}
	if tc := framesByEvent(frames, "tool_call"); len(tc) != 1 || tc[0].Data["name"] != "execute_shell_command" {
		t.Fatalf("tool_call wrong: %+v", tc)
	}
	if done := framesByEvent(frames, "done"); len(done) != 1 {
		t.Fatalf("done frame wrong: %+v", done)
	}

	// No provider secret is ever sent to a local model.
	if up.gotAuth != "" {
		t.Errorf("ollama request carried an Authorization header: %q", up.gotAuth)
	}
	// Cap is sent as max_tokens, not max_completion_tokens.
	if _, ok := up.gotBody["max_tokens"]; !ok {
		t.Errorf("missing max_tokens (got keys %v)", keysOf(up.gotBody))
	}
	if _, ok := up.gotBody["max_completion_tokens"]; ok {
		t.Errorf("ollama should not send max_completion_tokens")
	}
	if up.gotPath != "/v1/chat/completions" {
		t.Errorf("upstream path = %q", up.gotPath)
	}
}

func keysOf(m map[string]any) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	return out
}

func TestHandleChat_RejectsGet(t *testing.T) {
	srv := NewServer(&Config{Wire: wireAnthropic, BaseURL: "http://x"})
	req := httptest.NewRequest(http.MethodGet, "/api/cli/chat", nil)
	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("status = %d", rec.Code)
	}
}

func TestHandleChat_IncomingTokenEnforced(t *testing.T) {
	up := newMockUpstream(t, "event: message_stop\ndata: {}\n\n")
	cfg := &Config{Wire: wireAnthropic, BaseURL: up.server.URL, Model: "m", MaxTokens: 16, IncomingToken: "secret", AnthropicVersion: anthropicVersion}
	srv := NewServer(cfg)

	// missing token -> 401
	req := httptest.NewRequest(http.MethodPost, "/api/cli/chat", strings.NewReader(atuinRequestBody))
	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("missing token status = %d", rec.Code)
	}

	// correct token -> 200
	req = httptest.NewRequest(http.MethodPost, "/api/cli/chat", strings.NewReader(atuinRequestBody))
	req.Header.Set("Authorization", "Bearer secret")
	rec = httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("authorized status = %d", rec.Code)
	}
}

func TestHandleChat_UpstreamErrorBecomesErrorFrame(t *testing.T) {
	// Upstream returns 500; provider should surface an error frame, not a panic.
	bad := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = io.WriteString(w, `{"error":{"message":"boom"}}`)
	}))
	t.Cleanup(bad.Close)
	cfg := &Config{Wire: wireAnthropic, BaseURL: bad.URL, Model: "m", MaxTokens: 16, AnthropicVersion: anthropicVersion}
	srv := NewServer(cfg)

	frames := postChat(t, srv, atuinRequestBody)
	errs := framesByEvent(frames, "error")
	if len(errs) != 1 {
		t.Fatalf("want 1 error frame, got %+v", frames)
	}
	if msg, _ := errs[0].Data["message"].(string); !strings.Contains(msg, "500") {
		t.Errorf("error frame missing status: %q", msg)
	}
}

func TestHandleChat_UpstreamIdleTimeout(t *testing.T) {
	release := make(chan struct{})
	stalled := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		w.(http.Flusher).Flush()
		select {
		case <-release:
		case <-r.Context().Done():
		}
	}))
	t.Cleanup(stalled.Close)
	t.Cleanup(func() { close(release) })
	cfg := &Config{Wire: wireAnthropic, BaseURL: stalled.URL, Model: "m", MaxTokens: 16, idleTimeout: 50 * time.Millisecond}

	frames := postChat(t, NewServer(cfg), atuinRequestBody)
	errs := framesByEvent(frames, "error")
	if len(errs) != 1 || len(framesByEvent(frames, "done")) != 0 {
		t.Fatalf("want a single error frame, got %+v", frames)
	}
	if msg, _ := errs[0].Data["message"].(string); !strings.Contains(msg, "idle timeout") {
		t.Errorf("error = %q, want the idle timeout reason", msg)
	}
}

// Reasoning models reject parallel_tool_calls outright, so it must be omitted
// for them and sent as false for everyone else.
func TestEndToEnd_OpenAIParallelToolCallsGated(t *testing.T) {
	for model, want := range map[string]bool{"gpt-4o": true, "gpt-5": true, "o3-mini": false, "o1": false, "o4-mini": false} {
		up := newMockUpstream(t, openAITextAndTool)
		srv := NewServer(&Config{Wire: wireOpenAI, BaseURL: up.server.URL, Model: model, MaxTokens: 1024, APIKey: "k"})
		body := strings.Replace(atuinRequestBody, `"model": "claude-opus-4-8"`, `"model": ""`, 1)
		postChat(t, srv, body)
		v, sent := up.gotBody["parallel_tool_calls"]
		if sent != want || (sent && v != false) {
			t.Errorf("%s: parallel_tool_calls sent=%v value=%v, want sent=%v", model, sent, v, want)
		}
	}
}
