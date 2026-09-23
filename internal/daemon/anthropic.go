package daemon

import (
	"bytes"
	"context"
	"encoding/json"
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

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.BaseURL+"/v1/messages", bytes.NewReader(raw))
	if err != nil {
		return err
	}
	httpReq.Header.Set("content-type", "application/json")
	httpReq.Header.Set("anthropic-version", c.AnthropicVersion)
	if c.APIKey != "" {
		httpReq.Header.Set("x-api-key", c.APIKey)
	}

	resp, err := httpClient.Do(httpReq)
	if err != nil {
		return fmt.Errorf("upstream request failed: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 8192))
		return fmt.Errorf("upstream returned %d: %s", resp.StatusCode, string(b))
	}

	return parseAnthropicStream(resp.Body, fw)
}

// toolAccum accumulates a streaming tool_use content block.
type toolAccum struct {
	id    string
	name  string
	input bytes.Buffer
}

// parseAnthropicStream translates an Anthropic SSE stream into Atuin frames.
// Exposed (unexported but package-visible) so tests can drive it directly.
func parseAnthropicStream(r io.Reader, fw *frameWriter) error {
	// index -> in-flight tool_use block
	tools := map[int]*toolAccum{}

	return scanSSE(r, func(ev sseEvent) error {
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
				tools[p.Index] = &toolAccum{id: p.ContentBlock.ID, name: p.ContentBlock.Name}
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
					if err := fw.text(p.Delta.Text); err != nil {
						return err
					}
				}
			case "input_json_delta":
				if t := tools[p.Index]; t != nil {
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
			if t := tools[p.Index]; t != nil {
				if err := emitToolCall(fw, t); err != nil {
					return err
				}
				delete(tools, p.Index)
			}
		case "error":
			var p struct {
				Error struct {
					Message string `json:"message"`
				} `json:"error"`
			}
			_ = json.Unmarshal([]byte(ev.Data), &p)
			msg := p.Error.Message
			if msg == "" {
				msg = "upstream stream error"
			}
			return fw.errorFrame(msg)
		}
		return nil
	})
}

// emitToolCall emits a tool_call frame for an accumulated tool block.
func emitToolCall(fw *frameWriter, t *toolAccum) error {
	return fw.toolCall(t.id, t.name, t.input.Bytes())
}
