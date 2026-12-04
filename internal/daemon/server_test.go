package daemon

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"runtime/debug"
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
	req.Header.Set("Content-Type", "application/json")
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
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("missing token status = %d", rec.Code)
	}

	// correct token -> 200
	req = httptest.NewRequest(http.MethodPost, "/api/cli/chat", strings.NewReader(atuinRequestBody))
	req.Header.Set("Content-Type", "application/json")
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

func TestGuard(t *testing.T) {
	tests := []struct {
		name   string
		listen string
		host   string
		origin string
		want   int
	}{
		{name: "localhost with port", listen: "127.0.0.1:8788", host: "localhost:8788", want: http.StatusOK},
		{name: "localhost uppercase", listen: "127.0.0.1:8788", host: "LOCALHOST", want: http.StatusOK},
		{name: "ipv4 loopback", listen: "127.0.0.1:8788", host: "127.0.0.1", want: http.StatusOK},
		{name: "other ipv4 loopback", listen: "localhost:8788", host: "127.1.2.3:9", want: http.StatusOK},
		{name: "ipv6 loopback with port", listen: "[::1]:8788", host: "[::1]:8788", want: http.StatusOK},
		{name: "bare ipv6 loopback", listen: "127.0.0.1:8788", host: "[::1]", want: http.StatusOK},
		{name: "rebound name", listen: "127.0.0.1:8788", host: "evil.example:8788", want: http.StatusForbidden},
		{name: "loopback-prefixed name", listen: "127.0.0.1:8788", host: "127.0.0.1.evil.example", want: http.StatusForbidden},
		{name: "localhost-prefixed name", listen: "127.0.0.1:8788", host: "localhost.evil.example", want: http.StatusForbidden},
		{name: "empty host", listen: "127.0.0.1:8788", host: "", want: http.StatusForbidden},
		{name: "any host on all interfaces", listen: ":8788", host: "box.lan:8788", want: http.StatusOK},
		{name: "any host on a public address", listen: "10.0.0.2:8788", host: "box.lan", want: http.StatusOK},
		{name: "origin on loopback", listen: "127.0.0.1:8788", host: "localhost", origin: "http://localhost", want: http.StatusForbidden},
		{name: "empty origin", listen: ":8788", host: "box.lan", origin: "", want: http.StatusForbidden},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := NewServer(&Config{Listen: tc.listen, Wire: wireOpenAI, Model: "m"})
			for _, path := range []string{"/healthz", "/api/cli/models", "/api/cli/chat"} {
				req := httptest.NewRequest(http.MethodGet, path, nil)
				req.Host = tc.host
				if tc.origin != "" || tc.name == "empty origin" {
					req.Header["Origin"] = []string{tc.origin}
				}
				rec := httptest.NewRecorder()
				srv.Handler().ServeHTTP(rec, req)
				got := rec.Code
				if path == "/api/cli/chat" && got == http.StatusMethodNotAllowed {
					got = http.StatusOK // Past the guard.
				}
				if got != tc.want {
					t.Errorf("GET %s Host=%q Origin=%q = %d, want %d", path, tc.host, tc.origin, got, tc.want)
				}
			}
		})
	}
}

func TestAuthorized(t *testing.T) {
	tests := []struct {
		name   string
		header string
		want   bool
	}{
		{name: "bearer", header: "Bearer secret", want: true},
		{name: "lowercase scheme", header: "bearer secret", want: true},
		{name: "uppercase scheme", header: "BEARER secret", want: true},
		{name: "missing", header: "", want: false},
		{name: "bare token", header: "secret", want: false},
		{name: "other scheme", header: "Basic secret", want: false},
		{name: "wrong token", header: "Bearer secreT", want: false},
		{name: "token prefix", header: "Bearer secre", want: false},
		{name: "scheme only", header: "Bearer", want: false},
	}
	srv := NewServer(&Config{IncomingToken: "secret"})
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodGet, "/", nil)
			if tc.header != "" {
				req.Header.Set("Authorization", tc.header)
			}
			if got := srv.authorized(req); got != tc.want {
				t.Errorf("authorized(%q) = %v, want %v", tc.header, got, tc.want)
			}
		})
	}
}

func TestHandleChat_RequestChecks(t *testing.T) {
	// A valid JSON prefix, so the decoder reads up to the limit.
	tooLarge := `{"session_id":"` + strings.Repeat("a", maxRequestBody) + `"}`
	tests := []struct {
		name        string
		contentType string
		body        string
		want        int
	}{
		{name: "json", contentType: "application/json", body: atuinRequestBody, want: http.StatusOK},
		{name: "json with charset", contentType: "application/json; charset=utf-8", body: atuinRequestBody, want: http.StatusOK},
		{name: "missing content type", contentType: "", body: atuinRequestBody, want: http.StatusUnsupportedMediaType},
		{name: "form", contentType: "application/x-www-form-urlencoded", body: atuinRequestBody, want: http.StatusUnsupportedMediaType},
		{name: "text", contentType: "text/plain", body: atuinRequestBody, want: http.StatusUnsupportedMediaType},
		{name: "too large", contentType: "application/json", body: tooLarge, want: http.StatusRequestEntityTooLarge},
		{name: "malformed", contentType: "application/json", body: "{", want: http.StatusBadRequest},
	}
	up := newMockUpstream(t, "event: message_stop\ndata: {}\n\n")
	srv := NewServer(&Config{Wire: wireAnthropic, BaseURL: up.server.URL, Model: "m", MaxTokens: 16, AnthropicVersion: anthropicVersion})
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodPost, "/api/cli/chat", strings.NewReader(tc.body))
			if tc.contentType != "" {
				req.Header.Set("Content-Type", tc.contentType)
			}
			rec := httptest.NewRecorder()
			srv.Handler().ServeHTTP(rec, req)
			if rec.Code != tc.want {
				t.Errorf("POST Content-Type=%q = %d, want %d", tc.contentType, rec.Code, tc.want)
			}
		})
	}
}

// clientModelList mirrors ModelList and ModelInfo in the atuin-ai client's
// models.rs, where every field is required.
type clientModelList struct {
	Default *string `json:"default"`
	Models  *[]struct {
		Alias       *string `json:"alias"`
		Name        *string `json:"name"`
		Description *string `json:"description"`
	} `json:"models"`
}

func TestHandleModels(t *testing.T) {
	srv := NewServer(&Config{Wire: wireOpenAI, Model: "llama3.1", backend: "ollama", IncomingToken: "secret"})

	req := httptest.NewRequest(http.MethodGet, "/api/cli/models", nil)
	req.Header.Set("Authorization", "Bearer secret")
	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /api/cli/models = %d, want %d", rec.Code, http.StatusOK)
	}
	var got clientModelList
	if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil {
		t.Fatalf("decoding %s: %v", rec.Body, err)
	}
	if got.Default == nil || *got.Default != defaultModelAlias {
		t.Errorf("default = %v, want %q", got.Default, defaultModelAlias)
	}
	if got.Models == nil || len(*got.Models) != 1 {
		t.Fatalf("models = %s, want one model", rec.Body)
	}
	m := (*got.Models)[0]
	if m.Alias == nil || *m.Alias != defaultModelAlias || m.Name == nil || *m.Name != "llama3.1" || m.Description == nil || *m.Description != "ollama via igor" {
		t.Errorf("model = %s, want alias %q, name llama3.1, description %q", rec.Body, defaultModelAlias, "ollama via igor")
	}
}

func TestHandleModels_Rejects(t *testing.T) {
	tests := []struct {
		name   string
		method string
		auth   string
		want   int
	}{
		{name: "post", method: http.MethodPost, auth: "Bearer secret", want: http.StatusMethodNotAllowed},
		{name: "no token", method: http.MethodGet, want: http.StatusUnauthorized},
		{name: "wrong token", method: http.MethodGet, auth: "Bearer nope", want: http.StatusUnauthorized},
	}
	srv := NewServer(&Config{Wire: wireOpenAI, Model: "m", IncomingToken: "secret"})
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			req := httptest.NewRequest(tc.method, "/api/cli/models", nil)
			if tc.auth != "" {
				req.Header.Set("Authorization", tc.auth)
			}
			rec := httptest.NewRecorder()
			srv.Handler().ServeHTTP(rec, req)
			if rec.Code != tc.want {
				t.Errorf("%s /api/cli/models = %d, want %d", tc.method, rec.Code, tc.want)
			}
		})
	}
}

func TestHandleChat_UpstreamRedirectRefused(t *testing.T) {
	up := newMockUpstream(t, anthropicTextAndTool)
	redirect := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, up.server.URL+r.URL.Path, http.StatusTemporaryRedirect)
	}))
	t.Cleanup(redirect.Close)
	cfg := &Config{Wire: wireAnthropic, BaseURL: redirect.URL, Model: "m", MaxTokens: 16, AnthropicVersion: anthropicVersion}

	frames := postChat(t, NewServer(cfg), atuinRequestBody)
	errs := framesByEvent(frames, "error")
	if len(errs) != 1 {
		t.Fatalf("frames = %+v, want one error frame", frames)
	}
	if msg, _ := errs[0].Data["message"].(string); !strings.Contains(msg, "307") {
		t.Errorf("error = %q, want the 307 status", msg)
	}
	if up.gotPath != "" {
		t.Errorf("redirect followed to %q", up.gotPath)
	}
}

func TestServe_ShutsDownOnCancel(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	srv := NewServer(&Config{Listen: ln.Addr().String(), Wire: wireOpenAI, Model: "m"})
	ctx, cancel := context.WithCancel(context.Background())
	errc := make(chan error, 1)
	go func() { errc <- srv.serve(ctx, ln) }()

	resp, err := http.Get("http://" + ln.Addr().String() + "/healthz")
	if err != nil {
		t.Fatalf("GET /healthz: %v", err)
	}
	var health map[string]any
	err = json.NewDecoder(resp.Body).Decode(&health)
	_ = resp.Body.Close()
	if err != nil {
		t.Fatalf("decoding /healthz: %v", err)
	}
	if health["version"] == nil || health["status"] != "ok" {
		t.Errorf("/healthz = %v, want status ok and a version", health)
	}

	cancel()
	select {
	case err := <-errc:
		if err != nil {
			t.Errorf("serve after cancel = %v, want nil", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("serve did not return after cancel")
	}
}

func TestServe_StartupLogNamesConfigFile(t *testing.T) {
	tests := []struct {
		name       string
		configFile string
		want       string
	}{
		{name: "ai.toml", configFile: "/home/u/.config/atuin/ai.toml", want: "config=/home/u/.config/atuin/ai.toml"},
		{name: "no file", configFile: "", want: "config=none"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var buf bytes.Buffer
			prev := slog.Default()
			slog.SetDefault(slog.New(slog.NewTextHandler(&buf, nil)))
			defer slog.SetDefault(prev)

			ln, err := net.Listen("tcp", "127.0.0.1:0")
			if err != nil {
				t.Fatal(err)
			}
			srv := NewServer(&Config{Listen: ln.Addr().String(), Wire: wireOpenAI, Model: "m", ConfigFile: tc.configFile})
			ctx, cancel := context.WithCancel(context.Background())
			cancel()
			if err := srv.serve(ctx, ln); err != nil {
				t.Fatalf("serve() = %v, want nil", err)
			}
			if got := buf.String(); !strings.Contains(got, tc.want) {
				t.Errorf("startup log = %q, want it to contain %q", got, tc.want)
			}
		})
	}
}

func TestVersionOf(t *testing.T) {
	rev := "0123456789abcdef0123"
	tests := []struct {
		name string
		info debug.BuildInfo
		want string
	}{
		{name: "empty", want: "(devel)"},
		{name: "tagged", info: debug.BuildInfo{Main: debug.Module{Version: "v1.2.3"}}, want: "v1.2.3"},
		{
			name: "revision",
			info: debug.BuildInfo{Main: debug.Module{Version: "(devel)"}, Settings: []debug.BuildSetting{{Key: "vcs.revision", Value: rev}}},
			want: "(devel) (rev 0123456789ab)",
		},
		{
			name: "dirty",
			info: debug.BuildInfo{Main: debug.Module{Version: "v1.2.3"}, Settings: []debug.BuildSetting{
				{Key: "vcs.revision", Value: rev}, {Key: "vcs.modified", Value: "true"},
			}},
			want: "v1.2.3 (rev 0123456789ab-dirty)",
		},
		{
			name: "short revision",
			info: debug.BuildInfo{Main: debug.Module{Version: "v1.2.3"}, Settings: []debug.BuildSetting{{Key: "vcs.revision", Value: "abc"}}},
			want: "v1.2.3 (rev abc)",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := versionOf(&tc.info); got != tc.want {
				t.Errorf("versionOf(%+v) = %q, want %q", tc.info, got, tc.want)
			}
		})
	}
}

// blockingProvider streams nothing until its context ends, or, with
// ignoreCancel, until release closes.
type blockingProvider struct {
	started      chan struct{}
	release      chan struct{}
	ignoreCancel bool
}

func (p *blockingProvider) Stream(ctx context.Context, _ *Config, _ *upstreamRequest, _ *frameWriter) error {
	close(p.started)
	if p.ignoreCancel {
		<-p.release
		return nil
	}
	<-ctx.Done()
	return ctx.Err()
}

// startStream serves srv on a loopback listener, opens a chat stream and
// waits until the provider is streaming. It returns serve's result channel,
// the open response and the function that stops serve.
func startStream(t *testing.T, srv *Server, p *blockingProvider) (<-chan error, *http.Response, context.CancelFunc) {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	srv.provider = p
	errc := make(chan error, 1)
	go func() { errc <- srv.serve(ctx, ln) }()
	resp, err := http.Post("http://"+ln.Addr().String()+"/api/cli/chat", "application/json", strings.NewReader(atuinRequestBody))
	if err != nil {
		t.Fatalf("POST /api/cli/chat: %v", err)
	}
	t.Cleanup(func() { _ = resp.Body.Close() })
	<-p.started
	return errc, resp, cancel
}

func TestServe_ShutdownEndsStreams(t *testing.T) {
	srv := NewServer(&Config{Listen: "127.0.0.1:0", Wire: wireOpenAI, Model: "m"})
	p := &blockingProvider{started: make(chan struct{})}
	errc, resp, cancel := startStream(t, srv, p)

	cancel()
	select {
	case err := <-errc:
		if err != nil {
			t.Errorf("serve with an open stream = %v, want nil", err)
		}
	case <-time.After(srv.shutdownTimeout / 2):
		t.Fatal("serve did not end the open stream promptly")
	}
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("reading stream: %v", err)
	}
	errs := framesByEvent(parseFrames(t, body), "error")
	if len(errs) != 1 {
		t.Fatalf("stream after shutdown = %s, want one error frame", body)
	}
	if msg, _ := errs[0].Data["message"].(string); msg != errShuttingDown.Error() {
		t.Errorf("error frame = %q, want %q", msg, errShuttingDown)
	}
}

func TestServe_ShutdownTimeoutClosesStreams(t *testing.T) {
	srv := NewServer(&Config{Listen: "127.0.0.1:0", Wire: wireOpenAI, Model: "m"})
	srv.shutdownTimeout = 50 * time.Millisecond
	p := &blockingProvider{started: make(chan struct{}), release: make(chan struct{}), ignoreCancel: true}
	t.Cleanup(func() { close(p.release) })
	errc, resp, cancel := startStream(t, srv, p)

	cancel()
	select {
	case err := <-errc:
		if err == nil {
			t.Error("serve with a stuck stream = nil, want a shutdown error")
		}
	case <-time.After(5 * time.Second):
		t.Fatal("serve did not return after the shutdown timeout")
	}
	if _, err := io.ReadAll(resp.Body); err == nil {
		t.Error("reading a stuck stream after forced close = nil error, want the connection cut")
	}
}

func TestRun_ListenError(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ln.Close() })
	srv := NewServer(&Config{Listen: ln.Addr().String(), Wire: wireOpenAI, Model: "m"})
	if err := srv.Run(context.Background()); err == nil {
		t.Errorf("Run(%s) on a used port = nil, want an error", ln.Addr())
	}
}

// The checks run in a fixed order: method, then token, then content type.
func TestHandleChat_CheckOrder(t *testing.T) {
	tests := []struct {
		name        string
		method      string
		auth        string
		contentType string
		want        int
	}{
		{name: "get without token or json", method: http.MethodGet, want: http.StatusMethodNotAllowed},
		{name: "put", method: http.MethodPut, auth: "Bearer secret", contentType: "application/json", want: http.StatusMethodNotAllowed},
		{name: "post without token or json", method: http.MethodPost, contentType: "text/plain", want: http.StatusUnauthorized},
		{name: "post with token, not json", method: http.MethodPost, auth: "Bearer secret", contentType: "text/plain", want: http.StatusUnsupportedMediaType},
	}
	srv := NewServer(&Config{Wire: wireOpenAI, Model: "m", IncomingToken: "secret"})
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			req := httptest.NewRequest(tc.method, "/api/cli/chat", strings.NewReader("{}"))
			if tc.auth != "" {
				req.Header.Set("Authorization", tc.auth)
			}
			if tc.contentType != "" {
				req.Header.Set("Content-Type", tc.contentType)
			}
			rec := httptest.NewRecorder()
			srv.Handler().ServeHTTP(rec, req)
			if rec.Code != tc.want {
				t.Errorf("%s /api/cli/chat auth=%q Content-Type=%q = %d, want %d", tc.method, tc.auth, tc.contentType, rec.Code, tc.want)
			}
		})
	}
}

// The description names the backend buildConfig chose, not the wire it speaks.
func TestHandleModels_BackendFromConfig(t *testing.T) {
	tests := []struct {
		name string
		env  mapEnv
		want string
	}{
		{name: "default", env: mapEnv{}, want: "ollama via igor"},
		{name: "ollama uppercase", env: mapEnv{"IGOR_BACKEND": "Ollama"}, want: "ollama via igor"},
		{name: "gateway", env: mapEnv{"IGOR_BACKEND": "gateway"}, want: "gateway via igor"},
		{name: "gateway-openai", env: mapEnv{"IGOR_BACKEND": "gateway-openai"}, want: "gateway-openai via igor"},
		{name: "anthropic", env: mapEnv{"IGOR_BACKEND": "anthropic", "IGOR_API_KEY": "k"}, want: "anthropic via igor"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg, err := buildConfig(fileSettings{}, tc.env)
			if err != nil {
				t.Fatalf("buildConfig(%v): %v", tc.env, err)
			}
			req := httptest.NewRequest(http.MethodGet, "http://localhost/api/cli/models", nil)
			rec := httptest.NewRecorder()
			NewServer(cfg).Handler().ServeHTTP(rec, req)
			var got modelList
			if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil {
				t.Fatalf("decoding %s: %v", rec.Body, err)
			}
			if len(got.Models) != 1 || got.Models[0].Description != tc.want {
				t.Errorf("GET /api/cli/models with %v = %s, want description %q", tc.env, rec.Body, tc.want)
			}
		})
	}
}
