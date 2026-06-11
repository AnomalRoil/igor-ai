package daemon

import (
	"encoding/json"
	"log"
	"net/http"
	"strings"
)

// Server is the igor-ai HTTP daemon.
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
	log.Printf("igor-ai listening on %s — backend wire=%s base=%s model=%s",
		s.cfg.Listen, s.cfg.Wire, s.cfg.BaseURL, s.cfg.Model)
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

	upstream := &upstreamRequest{
		Model:     s.cfg.resolveModel(req.Config.Model),
		MaxTokens: s.cfg.MaxTokens,
		System:    system,
		Tools:     tools,
		Messages:  req.Messages,
	}

	// From here on we stream, so failures are reported as `error` frames.
	fw, err := newFrameWriter(w)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}

	sessionID := sessionIDFor(req)

	if err := s.provider.Stream(r.Context(), s.cfg, upstream, fw); err != nil {
		log.Printf("stream error (invocation=%s): %v", req.InvocationID, err)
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
// persists it and replays it on the next turn; igor-ai is stateless so any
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
