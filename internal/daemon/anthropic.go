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
		"messages":   repairAnthropicToolPairing(req.Messages),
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

// repairAnthropicToolPairing enforces the Anthropic contract that an assistant
// message containing `tool_use` blocks is immediately followed by a user message
// carrying a `tool_result` for every one of those ids. Atuin replays the whole
// conversation each turn, and a history where a tool call was never completed —
// e.g. the user interrupted it (Ctrl-C) and typed something new — leaves a
// dangling tool_use. The Anthropic API rejects that with a 400 ("`tool_use` ids
// were found without `tool_result` blocks immediately after"), so we splice in a
// synthetic "not completed" result for any unanswered id. This mirrors
// repairToolPairing on the OpenAI path.
func repairAnthropicToolPairing(msgs []json.RawMessage) []json.RawMessage {
	out := make([]json.RawMessage, 0, len(msgs))
	for i := 0; i < len(msgs); i++ {
		out = append(out, msgs[i])

		ids := anthropicToolUseIDs(msgs[i])
		if len(ids) == 0 {
			continue
		}

		var nextRole string
		var answered map[string]bool
		if i+1 < len(msgs) {
			nextRole, answered = anthropicToolResultIDs(msgs[i+1])
		}

		var missing []string
		for _, id := range ids {
			if !answered[id] {
				missing = append(missing, id)
			}
		}
		if len(missing) == 0 {
			continue
		}

		if nextRole == "user" {
			// The next message is a user turn (a partial tool_result set, or a
			// fresh prompt). Prepend the missing results to it and skip the
			// original so it isn't emitted twice.
			out = append(out, prependToolResults(msgs[i+1], missing))
			i++
		} else {
			// No user message follows (next is assistant, or end of history):
			// insert a fresh user message carrying the synthetic results.
			out = append(out, syntheticToolResultMessage(missing))
		}
	}
	return out
}

// anthropicToolUseIDs returns the tool_use ids in an assistant message, or nil
// for any other message (plain-string content, user turns, unparseable blocks).
func anthropicToolUseIDs(rm json.RawMessage) []string {
	var head struct {
		Role    string          `json:"role"`
		Content json.RawMessage `json:"content"`
	}
	if json.Unmarshal(rm, &head) != nil || head.Role != "assistant" {
		return nil
	}
	var blocks []anthropicBlock
	if json.Unmarshal(head.Content, &blocks) != nil {
		return nil
	}
	var ids []string
	for _, b := range blocks {
		if b.Type == "tool_use" && b.ID != "" {
			ids = append(ids, b.ID)
		}
	}
	return ids
}

// anthropicToolResultIDs reports a message's role and the set of tool_use ids it
// answers via tool_result blocks. A non-block (plain string) message yields a
// nil set, which the caller treats as "answers nothing".
func anthropicToolResultIDs(rm json.RawMessage) (string, map[string]bool) {
	var head struct {
		Role    string          `json:"role"`
		Content json.RawMessage `json:"content"`
	}
	if json.Unmarshal(rm, &head) != nil {
		return "", nil
	}
	var blocks []anthropicBlock
	if json.Unmarshal(head.Content, &blocks) != nil {
		return head.Role, nil
	}
	ids := map[string]bool{}
	for _, b := range blocks {
		if b.Type == "tool_result" && b.ToolUseID != "" {
			ids[b.ToolUseID] = true
		}
	}
	return head.Role, ids
}

// syntheticToolResult builds a tool_result block standing in for a call that was
// never completed.
func syntheticToolResult(id string) map[string]any {
	return map[string]any{
		"type":        "tool_result",
		"tool_use_id": id,
		"content":     "[no result: tool call was not completed]",
	}
}

// syntheticToolResultMessage builds a fresh user message answering ids, used when
// no user turn follows the dangling tool_use.
func syntheticToolResultMessage(ids []string) json.RawMessage {
	blocks := make([]any, 0, len(ids))
	for _, id := range ids {
		blocks = append(blocks, syntheticToolResult(id))
	}
	raw, _ := json.Marshal(map[string]any{"role": "user", "content": blocks})
	return raw
}

// prependToolResults returns the user message rm with synthetic tool_result
// blocks for ids inserted before its existing content. Anthropic requires
// tool_result blocks at the start of the message, so order matters. Existing
// string content is wrapped as a text block to preserve it.
func prependToolResults(rm json.RawMessage, ids []string) json.RawMessage {
	var head struct {
		Role    string          `json:"role"`
		Content json.RawMessage `json:"content"`
	}
	if json.Unmarshal(rm, &head) != nil {
		return rm
	}

	var existing []json.RawMessage
	if json.Unmarshal(head.Content, &existing) != nil {
		// Content is a plain string (or absent): preserve it as a text block.
		var s string
		if json.Unmarshal(head.Content, &s) == nil && s != "" {
			tb, _ := json.Marshal(map[string]any{"type": "text", "text": s})
			existing = []json.RawMessage{tb}
		}
	}

	combined := make([]json.RawMessage, 0, len(ids)+len(existing))
	for _, id := range ids {
		b, _ := json.Marshal(syntheticToolResult(id))
		combined = append(combined, b)
	}
	combined = append(combined, existing...)

	raw, err := json.Marshal(map[string]any{"role": head.Role, "content": combined})
	if err != nil {
		return rm
	}
	return raw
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

// emitToolCall finalizes an accumulated tool block and emits a tool_call frame.
func emitToolCall(fw *frameWriter, t *toolAccum) error {
	input := json.RawMessage(t.input.Bytes())
	// Validate/normalize: an empty or invalid buffer becomes {}.
	if len(bytesTrimSpace(input)) == 0 || !json.Valid(input) {
		input = json.RawMessage("{}")
	}
	return fw.toolCall(t.id, t.name, input)
}

func bytesTrimSpace(b []byte) []byte {
	return bytes.TrimSpace(b)
}
