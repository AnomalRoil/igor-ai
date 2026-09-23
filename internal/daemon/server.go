package daemon

import (
	"encoding/json"
	"log/slog"
	"net/http"
	"strings"
)

// Server is the igor HTTP daemon.
type Server struct {
	cfg      *Config
	provider provider
}

// NewServer builds a Server from config.
func NewServer(cfg *Config) *Server {
	return &Server{cfg: cfg, provider: newProvider(cfg)}
}

// Handler returns the HTTP handler (useful for tests via httptest).
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/api/cli/chat", s.handleChat)
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"status": "ok",
			"wire":   string(s.cfg.Wire),
			"model":  s.cfg.Model,
		})
	})
	return mux
}

// Run starts the daemon and blocks.
func (s *Server) Run() error {
	slog.Info("igor listening",
		"addr", s.cfg.Listen, "wire", s.cfg.Wire, "base", s.cfg.BaseURL,
		"model", s.cfg.Model, "debug", s.cfg.Debug)
	return http.ListenAndServe(s.cfg.Listen, s.Handler())
}

func (s *Server) handleChat(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}

	if s.cfg.IncomingToken != "" && !s.authorized(r) {
		http.Error(w, "unauthorized", http.StatusUnauthorized)
		return
	}

	var req chatRequest
	dec := json.NewDecoder(r.Body)
	if err := dec.Decode(&req); err != nil {
		http.Error(w, "invalid request body: "+err.Error(), http.StatusBadRequest)
		return
	}

	tools := toolsForCapabilities(req.Config.Capabilities, req.Config.Skills)
	system := buildSystemPrompt(req.Context, tools, req.Config.Skills, req.Config.SkillsOverflow)

	slog.Debug("incoming chat request",
		"invocation", req.InvocationID,
		"session", req.SessionID,
		"model", s.cfg.resolveModel(req.Config.Model),
		"messages", len(req.Messages),
		"capabilities", req.Config.Capabilities,
		"tools", len(tools))

	upstream := &upstreamRequest{
		Model:     s.cfg.resolveModel(req.Config.Model),
		MaxTokens: s.cfg.MaxTokens,
		System:    system,
		Tools:     tools,
		Messages:  repairToolPairing(req.Messages),
	}

	sessionID := sessionIDFor(req)

	// From here on we stream, so failures are reported as `error` frames.
	fw, err := newFrameWriter(w, sessionID)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	fw.debug = s.cfg.Debug

	if err := s.provider.Stream(r.Context(), s.cfg, upstream, fw); err != nil {
		if r.Context().Err() != nil {
			slog.Info("client disconnected", "invocation", req.InvocationID)
			return
		}
		slog.Error("stream error", "invocation", req.InvocationID, "err", err)
		_ = fw.errorFrame(err.Error())
		return
	}

	_ = fw.done(sessionID)
}

func (s *Server) authorized(r *http.Request) bool {
	h := r.Header.Get("Authorization")
	token := strings.TrimSpace(strings.TrimPrefix(h, "Bearer "))
	return token == s.cfg.IncomingToken
}

// sessionIDFor returns a stable session id to echo in the done frame. Atuin
// persists it and replays it on the next turn; igor is stateless so any
// stable value works. We prefer the client-supplied id, then the invocation id.
func sessionIDFor(req chatRequest) string {
	if req.SessionID != "" {
		return req.SessionID
	}
	if req.InvocationID != "" {
		return req.InvocationID
	}
	return "igor"
}
