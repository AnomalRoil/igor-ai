package daemon

import (
	"context"
	"encoding/json"
	"net/http"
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
// frames as content arrives. It MUST NOT emit the terminal `done` frame — the
// handler does that after Stream returns nil. On a non-nil error the handler
// emits an `error` frame.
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

var httpClient = &http.Client{}
