package daemon

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"time"
)

// upstreamRequest is the provider-neutral description of one assistant turn.
type upstreamRequest struct {
	Model     string
	MaxTokens int
	System    string
	Tools     []tool
	// Messages is the Anthropic-style messages array exactly as Atuin sent it.
	// The Anthropic provider passes it through; the OpenAI provider translates.
	Messages []json.RawMessage
}

// provider streams one assistant turn from an upstream LLM, emitting Atuin SSE
// frames as content arrives. It MUST NOT emit the terminal `done` or `error`
// frame: the handler emits `done` after Stream returns nil, and `error` with
// the returned error otherwise.
type provider interface {
	Stream(ctx context.Context, c *Config, req *upstreamRequest, fw *frameWriter) error
}

func newProvider(c *Config) provider {
	switch c.Wire {
	case wireOpenAI:
		return &openAIProvider{}
	default:
		return &anthropicProvider{}
	}
}

// httpClient refuses redirects so a misconfigured base URL surfaces as an
// upstream error instead of silently sending the request elsewhere.
var httpClient = &http.Client{
	CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
}

// defaultIdleTimeout bounds how long the upstream may send nothing, headers
// included. Atuin has no timeout of its own, so a stalled upstream would spin
// the client forever. It is generous because a local model may first need to
// load and process a long prompt.
const defaultIdleTimeout = 5 * time.Minute

var errUpstreamIdle = errors.New("upstream stopped sending data (idle timeout)")

// errTruncated reports an answer cut off by the output token limit.
var errTruncated = errors.New("the answer hit the output token limit; raise max_tokens (IGOR_MAX_TOKENS)")

// errUnterminated reports an upstream stream that ended without its final event.
var errUnterminated = errors.New("upstream stream ended before the answer was complete")

// postStream POSTs body to url and returns the streaming response body. The
// request is cancelled once the upstream stays silent for c's idle timeout.
// The caller must close the returned body.
func postStream(ctx context.Context, c *Config, url string, body []byte, header http.Header) (io.ReadCloser, error) {
	idle := c.idleTimeout
	if idle == 0 {
		idle = defaultIdleTimeout
	}
	ctx, cancel := context.WithCancelCause(ctx)
	timer := time.AfterFunc(idle, func() { cancel(errUpstreamIdle) })
	stop := func() {
		timer.Stop()
		cancel(nil)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		stop()
		return nil, err
	}
	req.Header = header
	resp, err := httpClient.Do(req)
	if err != nil {
		stop()
		return nil, fmt.Errorf("upstream request failed: %w", withCause(ctx, err))
	}
	b := &idleBody{body: resp.Body, ctx: ctx, idle: idle, timer: timer, stop: stop}
	if resp.StatusCode != http.StatusOK {
		msg, _ := io.ReadAll(io.LimitReader(b, 8192))
		_ = b.Close()
		return nil, fmt.Errorf("upstream returned %d: %s", resp.StatusCode, msg)
	}
	return b, nil
}

// idleBody re-arms the idle timer on every read.
type idleBody struct {
	body  io.ReadCloser
	ctx   context.Context
	idle  time.Duration
	timer *time.Timer
	stop  func()
}

func (b *idleBody) Read(p []byte) (int, error) {
	n, err := b.body.Read(p)
	if n > 0 {
		b.timer.Reset(b.idle)
	}
	if err != nil && err != io.EOF {
		err = withCause(b.ctx, err)
	}
	return n, err
}

func (b *idleBody) Close() error {
	b.stop()
	return b.body.Close()
}

// withCause replaces err with the idle-timeout cause when that is why ctx
// ended, so the user sees the reason rather than "context canceled".
func withCause(ctx context.Context, err error) error {
	if cause := context.Cause(ctx); errors.Is(cause, errUpstreamIdle) {
		return cause
	}
	return err
}
