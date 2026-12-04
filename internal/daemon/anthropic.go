package daemon

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
)

// anthropicProvider talks the Anthropic Messages API. Atuin's `messages` array
// is already Anthropic-shaped, so it is forwarded unchanged.
type anthropicProvider struct{}

type anthropicTool struct {
	Name        string          `json:"name"`
	Description string          `json:"description"`
	InputSchema json.RawMessage `json:"input_schema"`
}

func (anthropicProvider) Stream(ctx context.Context, c *Config, req *upstreamRequest, fw *frameWriter) error {
	tools := make([]anthropicTool, 0, len(req.Tools))
	for _, t := range req.Tools {
		tools = append(tools, anthropicTool{
			Name:        t.Name,
			Description: t.Description,
			InputSchema: t.schemaJSON(),
		})
	}

	body := map[string]any{
		"model":      req.Model,
		"max_tokens": req.MaxTokens,
		"messages":   req.Messages,
		"stream":     true,
	}
	if req.System != "" {
		body["system"] = req.System
	}
	if len(tools) > 0 {
		body["tools"] = tools
		// Force one tool call per turn. Atuin runs the agent loop client-side and
		// executes a turn's tool calls against a single shared resource (notably
		// the Atuin history sqlite DB); parallel calls — e.g. two atuin_history
		// lookups in one turn — make the client hang. Serializing them lets the
		// loop complete one call, replay the result, and continue.
		body["tool_choice"] = map[string]any{
			"type":                      "auto",
			"disable_parallel_tool_use": true,
		}
	}

	raw, err := json.Marshal(body)
	if err != nil {
		return err
	}

	if c.Debug {
		slog.Debug("upstream request", "wire", "anthropic", "model", req.Model,
			"url", c.BaseURL+"/v1/messages", "body", string(raw))
	}

	header := http.Header{}
	header.Set("content-type", "application/json")
	header.Set("anthropic-version", c.AnthropicVersion)
	if c.APIKey != "" {
		header.Set("x-api-key", c.APIKey)
	}
	stream, err := postStream(ctx, c, c.BaseURL+"/v1/messages", raw, header)
	if err != nil {
		return err
	}
	defer func() { _ = stream.Close() }()

	return parseAnthropicStream(stream, fw)
}

var (
	errRefused       = errors.New("the model declined to answer")
	errContextWindow = errors.New("the conversation filled the model's context window during a tool call; start a new conversation")
)

// These notices end a text answer cut off by the output token limit or the
// context window, so the user can tell it from a complete one.
const (
	truncatedNotice     = "\n\n[answer truncated: raise max_tokens (IGOR_MAX_TOKENS)]"
	contextWindowNotice = "\n\n[answer truncated: the conversation filled the model's context window; start a new conversation]"
)

// toolAccum accumulates a streaming tool_use content block.
type toolAccum struct {
	id    string
	name  string
	input bytes.Buffer
}

// parseAnthropicStream translates an Anthropic SSE stream into Atuin frames.
// Tool calls are held until the stop reason is known, so that a call cut off
// by max_tokens is reported as an error rather than sent with broken input.
func parseAnthropicStream(r io.Reader, fw *frameWriter) error {
	open := map[int]*toolAccum{} // in-flight tool_use blocks by index
	var complete []*toolAccum
	var stopReason string
	stopped := false

	err := scanSSE(r, func(ev sseEvent) error {
		switch ev.Event {
		case "content_block_start":
			var p struct {
				Index        int `json:"index"`
				ContentBlock struct {
					Type string `json:"type"`
					ID   string `json:"id"`
					Name string `json:"name"`
				} `json:"content_block"`
			}
			if err := json.Unmarshal([]byte(ev.Data), &p); err != nil {
				return nil // tolerate unknown payloads
			}
			if p.ContentBlock.Type == "tool_use" {
				open[p.Index] = &toolAccum{id: p.ContentBlock.ID, name: p.ContentBlock.Name}
			}
		case "content_block_delta":
			var p struct {
				Index int `json:"index"`
				Delta struct {
					Type        string `json:"type"`
					Text        string `json:"text"`
					PartialJSON string `json:"partial_json"`
				} `json:"delta"`
			}
			if err := json.Unmarshal([]byte(ev.Data), &p); err != nil {
				return nil
			}
			switch p.Delta.Type {
			case "text_delta":
				if p.Delta.Text != "" {
					return fw.text(p.Delta.Text)
				}
			case "input_json_delta":
				if t := open[p.Index]; t != nil {
					t.input.WriteString(p.Delta.PartialJSON)
				}
			}
		case "content_block_stop":
			var p struct {
				Index int `json:"index"`
			}
			if err := json.Unmarshal([]byte(ev.Data), &p); err != nil {
				return nil
			}
			if t := open[p.Index]; t != nil {
				complete = append(complete, t)
				delete(open, p.Index)
			}
		case "message_delta":
			var p struct {
				Delta struct {
					StopReason string `json:"stop_reason"`
				} `json:"delta"`
			}
			if json.Unmarshal([]byte(ev.Data), &p) == nil && p.Delta.StopReason != "" {
				stopReason = p.Delta.StopReason
			}
		case "message_stop":
			stopped = true
		case "error":
			var p struct {
				Error struct {
					Message string `json:"message"`
				} `json:"error"`
			}
			_ = json.Unmarshal([]byte(ev.Data), &p)
			if p.Error.Message == "" {
				return errors.New("upstream stream error")
			}
			return fmt.Errorf("upstream stream error: %s", p.Error.Message)
		}
		return nil
	})
	pending := len(complete) > 0 || len(open) > 0
	switch {
	case err != nil:
		return err
	case stopReason == "refusal":
		return errRefused
	case stopReason == "model_context_window_exceeded" && pending:
		return errContextWindow
	case stopReason == "max_tokens" && pending:
		return errTruncated
	case !stopped:
		return errUnterminated
	case stopReason == "max_tokens":
		return fw.text(truncatedNotice)
	case stopReason == "model_context_window_exceeded":
		return fw.text(contextWindowNotice)
	}
	for _, t := range complete {
		if err := fw.toolCall(t.id, t.name, t.input.Bytes()); err != nil {
			return err
		}
	}
	return nil
}
