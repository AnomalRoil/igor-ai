package daemon

import (
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"mime"
	"net"
	"net/http"
	"runtime/debug"
	"strings"
	"time"
)

const (
	maxRequestBody    = 16 << 20
	readHeaderTimeout = 10 * time.Second
	serverIdleTimeout = 120 * time.Second
	shutdownTimeout   = 10 * time.Second
)

// errShuttingDown cancels in-flight requests when Run's context ends.
var errShuttingDown = errors.New("igor is shutting down")

// Server is the igor HTTP daemon.
type Server struct {
	cfg      *Config
	provider provider
	// loopback is set when igor listens on a loopback address; requests must
	// then name a loopback Host, which defeats DNS rebinding.
	loopback bool
	// shutdownTimeout bounds the graceful shutdown; tests shorten it.
	shutdownTimeout time.Duration
}

// NewServer builds a Server from config.
func NewServer(cfg *Config) *Server {
	return &Server{cfg: cfg, provider: newProvider(cfg), loopback: isLoopbackAddr(cfg.Listen), shutdownTimeout: shutdownTimeout}
}

// Handler returns the HTTP handler (useful for tests via httptest).
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/api/cli/chat", s.guard(s.handleChat))
	mux.HandleFunc("/api/cli/models", s.guard(s.handleModels))
	mux.HandleFunc("/healthz", s.guard(s.handleHealth))
	return mux
}

// Run listens on cfg.Listen and serves until ctx is done, then shuts down
// gracefully: open answer streams end with an error frame. It returns nil
// after a clean shutdown.
func (s *Server) Run(ctx context.Context) error {
	ln, err := net.Listen("tcp", s.cfg.Listen)
	if err != nil {
		return err
	}
	return s.serve(ctx, ln)
}

func (s *Server) serve(ctx context.Context, ln net.Listener) error {
	// Shutdown does not cancel request contexts, so streams would otherwise
	// run until the grace period ends.
	base, cancelRequests := context.WithCancelCause(context.Background())
	defer cancelRequests(nil)
	srv := &http.Server{
		Handler:           s.Handler(),
		ReadHeaderTimeout: readHeaderTimeout,
		IdleTimeout:       serverIdleTimeout,
		// No WriteTimeout: answers stream for as long as the upstream talks.
		BaseContext: func(net.Listener) context.Context { return base },
	}
	srv.RegisterOnShutdown(func() { cancelRequests(errShuttingDown) })
	slog.Info("igor listening",
		"addr", ln.Addr().String(), "wire", s.cfg.Wire, "model", s.cfg.Model,
		"auth", s.cfg.IncomingToken != "")

	errc := make(chan error, 1)
	go func() { errc <- srv.Serve(ln) }()
	select {
	case err := <-errc:
		return err
	case <-ctx.Done():
	}

	sctx, cancel := context.WithTimeout(context.Background(), s.shutdownTimeout)
	defer cancel()
	if err := srv.Shutdown(sctx); err != nil {
		_ = srv.Close() // Cuts the streams still open after the grace period.
		return fmt.Errorf("shutdown: %w", err)
	}
	if err := <-errc; !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	return nil
}

// guard refuses browser requests: any Origin header, and, on a loopback
// listener, a Host that is not loopback. Atuin clients send neither.
func (s *Server) guard(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if _, ok := r.Header["Origin"]; ok {
			http.Error(w, "cross-origin requests are not allowed", http.StatusForbidden)
			return
		}
		if s.loopback && !isLoopbackHost(r.Host) {
			http.Error(w, "host not allowed", http.StatusForbidden)
			return
		}
		next(w, r)
	}
}

func (s *Server) handleHealth(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"status":  "ok",
		"wire":    string(s.cfg.Wire),
		"model":   s.cfg.Model,
		"version": Version(),
	})
}

// modelList mirrors ModelList in the atuin-ai client's models.rs. Every field
// is required there, so none is omitempty.
type modelList struct {
	Default string      `json:"default"`
	Models  []modelInfo `json:"models"`
}

type modelInfo struct {
	Alias       string `json:"alias"`
	Name        string `json:"name"`
	Description string `json:"description"`
}

func (s *Server) handleModels(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	if !s.authorized(r) {
		http.Error(w, "unauthorized", http.StatusUnauthorized)
		return
	}
	backend := s.cfg.backend
	if backend == "" {
		backend = string(s.cfg.Wire)
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(modelList{
		Default: s.cfg.Model,
		Models:  []modelInfo{{Alias: s.cfg.Model, Name: s.cfg.Model, Description: backend + " via igor"}},
	})
}

func (s *Server) handleChat(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	if !s.authorized(r) {
		http.Error(w, "unauthorized", http.StatusUnauthorized)
		return
	}
	// A browser can only send a cross-site POST without a CORS preflight
	// using a "simple" content type, so requiring JSON blocks that path.
	if mt, _, err := mime.ParseMediaType(r.Header.Get("Content-Type")); err != nil || mt != "application/json" {
		http.Error(w, "content type must be application/json", http.StatusUnsupportedMediaType)
		return
	}

	var req chatRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxRequestBody)).Decode(&req); err != nil {
		if _, ok := errors.AsType[*http.MaxBytesError](err); ok {
			http.Error(w, "request body too large", http.StatusRequestEntityTooLarge)
			return
		}
		http.Error(w, "invalid request body: "+err.Error(), http.StatusBadRequest)
		return
	}

	tools := toolsForCapabilities(req.Config.Capabilities, req.Config.Skills)
	system := buildSystemPrompt(req.Context, tools, req.Config)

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
			cause := context.Cause(r.Context())
			if !errors.Is(cause, errShuttingDown) {
				slog.Info("client disconnected", "invocation", req.InvocationID)
				return
			}
			err = cause
		}
		slog.Error("stream error", "invocation", req.InvocationID, "err", err)
		_ = fw.errorFrame(err.Error())
		return
	}

	_ = fw.done(sessionID)
}

// authorized reports whether r carries the incoming bearer token, or true when
// none is configured.
func (s *Server) authorized(r *http.Request) bool {
	if s.cfg.IncomingToken == "" {
		return true
	}
	scheme, token, ok := strings.Cut(r.Header.Get("Authorization"), " ")
	if !ok || !strings.EqualFold(scheme, "Bearer") {
		return false
	}
	return subtle.ConstantTimeCompare([]byte(strings.TrimSpace(token)), []byte(s.cfg.IncomingToken)) == 1
}

// isLoopbackAddr reports whether a listen address binds only loopback. An
// empty host (":8788") binds every interface.
func isLoopbackAddr(addr string) bool {
	host, _, err := net.SplitHostPort(addr)
	return err == nil && isLoopbackName(host)
}

// isLoopbackHost reports whether a Host header, with or without a port, names
// a loopback IP literal or localhost.
func isLoopbackHost(host string) bool {
	if h, _, err := net.SplitHostPort(host); err == nil {
		host = h
	} else {
		host = strings.TrimSuffix(strings.TrimPrefix(host, "["), "]")
	}
	return isLoopbackName(host)
}

func isLoopbackName(host string) bool {
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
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

// Version returns the module version and VCS revision igor was built from,
// e.g. "v0.2.0 (rev 1a2b3c4d5e6f)".
func Version() string {
	info, ok := debug.ReadBuildInfo()
	if !ok {
		return "unknown"
	}
	return versionOf(info)
}

func versionOf(info *debug.BuildInfo) string {
	v := info.Main.Version
	if v == "" {
		v = "(devel)"
	}
	var rev string
	var dirty bool
	for _, s := range info.Settings {
		switch s.Key {
		case "vcs.revision":
			rev = s.Value
		case "vcs.modified":
			dirty = s.Value == "true"
		}
	}
	if rev == "" {
		return v
	}
	rev = rev[:min(len(rev), 12)]
	if dirty {
		rev += "-dirty"
	}
	return v + " (rev " + rev + ")"
}
