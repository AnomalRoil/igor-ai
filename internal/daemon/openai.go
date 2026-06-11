package daemon

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"sort"
	"strings"
)

// openAIProvider talks the OpenAI Chat Completions API. Atuin's Anthropic-shaped
// messages and tools are translated to OpenAI's format on the way out, and the
// OpenAI stream is translated back into Atuin frames.
type openAIProvider struct{}

type openAIFunctionDef struct {
	Name        string          `json:"name"`
	Description string          `json:"description"`
	Parameters  json.RawMessage `json:"parameters"`
}

type openAITool struct {
	Type     string            `json:"type"`
	Function openAIFunctionDef `json:"function"`
}

func (openAIProvider) Stream(ctx context.Context, c *Config, req *upstreamRequest, fw *frameWriter) error {
	messages, err := anthropicToOpenAIMessages(req.System, req.Messages)
	if err != nil {
		return err
	}

	tools := make([]openAITool, 0, len(req.Tools))
	for _, t := range req.Tools {
		tools = append(tools, openAITool{
			Type: "function",
			Function: openAIFunctionDef{
				Name:        t.Name,
				Description: t.Description,
				Parameters:  t.schemaJSON(),
			},
		})
	}

	tokenParam := c.tokenParam
	if tokenParam == "" {
		tokenParam = "max_completion_tokens"
	}
	body := map[string]any{
		"model":    req.Model,
		"messages": messages,
		"stream":   true,
		tokenParam: req.MaxTokens,
	}
	if len(tools) > 0 {
		body["tools"] = tools
		body["tool_choice"] = "auto"
	}

	raw, err := json.Marshal(body)
	if err != nil {
		return err
	}

	if c.Debug {
		slog.Debug("upstream request", "wire", "openai", "model", req.Model,
			"url", c.BaseURL+"/v1/chat/completions", "body", string(raw))
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.BaseURL+"/v1/chat/completions", bytes.NewReader(raw))
	if err != nil {
		return err
	}
	httpReq.Header.Set("content-type", "application/json")
	if c.APIKey != "" {
		httpReq.Header.Set("authorization", "Bearer "+c.APIKey)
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

	return parseOpenAIStream(resp.Body, fw)
}

// --- message translation -------------------------------------------------

type openAIMessage struct {
	Role       string           `json:"role"`
	Content    any              `json:"content,omitempty"`
	ToolCalls  []openAIToolCall `json:"tool_calls,omitempty"`
	ToolCallID string           `json:"tool_call_id,omitempty"`
}

type openAIToolCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

// anthropicBlock is one element of a content-block array.
type anthropicBlock struct {
	Type string `json:"type"`
	// text
	Text string `json:"text"`
	// tool_use
	ID    string          `json:"id"`
	Name  string          `json:"name"`
	Input json.RawMessage `json:"input"`
	// tool_result
	ToolUseID string          `json:"tool_use_id"`
	Content   json.RawMessage `json:"content"`
	IsError   bool            `json:"is_error"`
}

// anthropicToOpenAIMessages converts Atuin's Anthropic-shaped messages into the
// OpenAI chat format, prepending the system prompt as a system message.
func anthropicToOpenAIMessages(system string, msgs []json.RawMessage) ([]openAIMessage, error) {
	out := make([]openAIMessage, 0, len(msgs)+1)
	if system != "" {
		out = append(out, openAIMessage{Role: "system", Content: system})
	}

	for _, rm := range msgs {
		var head struct {
			Role    string          `json:"role"`
			Content json.RawMessage `json:"content"`
		}
		if err := json.Unmarshal(rm, &head); err != nil {
			return nil, fmt.Errorf("bad message: %w", err)
		}

		// Plain string content.
		var asString string
		if json.Unmarshal(head.Content, &asString) == nil {
			out = append(out, openAIMessage{Role: head.Role, Content: asString})
			continue
		}

		// Block array content.
		var blocks []anthropicBlock
		if err := json.Unmarshal(head.Content, &blocks); err != nil {
			// Unknown content shape — pass it through as-is to avoid data loss.
			out = append(out, openAIMessage{Role: head.Role, Content: string(head.Content)})
			continue
		}

		switch head.Role {
		case "assistant":
			var textParts []string
			var toolCalls []openAIToolCall
			for _, b := range blocks {
				switch b.Type {
				case "text":
					if b.Text != "" {
						textParts = append(textParts, b.Text)
					}
				case "tool_use":
					args := string(b.Input)
					if strings.TrimSpace(args) == "" {
						args = "{}"
					}
					tc := openAIToolCall{ID: b.ID, Type: "function"}
					tc.Function.Name = b.Name
					tc.Function.Arguments = args
					toolCalls = append(toolCalls, tc)
				}
			}
			m := openAIMessage{Role: "assistant"}
			if len(textParts) > 0 {
				m.Content = strings.Join(textParts, "")
			}
			m.ToolCalls = toolCalls
			out = append(out, m)
		case "user":
			// A user turn carrying tool_result blocks becomes one OpenAI "tool"
			// message per result. Any plain text blocks become a user message.
			var textParts []string
			for _, b := range blocks {
				switch b.Type {
				case "tool_result":
					out = append(out, openAIMessage{
						Role:       "tool",
						ToolCallID: b.ToolUseID,
						Content:    toolResultContent(b),
					})
				case "text":
					if b.Text != "" {
						textParts = append(textParts, b.Text)
					}
				}
			}
			if len(textParts) > 0 {
				out = append(out, openAIMessage{Role: "user", Content: strings.Join(textParts, "")})
			}
		default:
			out = append(out, openAIMessage{Role: head.Role, Content: string(head.Content)})
		}
	}

	return repairToolPairing(out), nil
}

// repairToolPairing enforces the OpenAI contract that every assistant
// `tool_calls` entry is answered by a `tool` message with the matching id. Atuin
// can replay a history where a tool call was never completed — e.g. the user
// abandoned it and started a new invocation — which leaves a dangling assistant
// tool_call. Ollama accepts the malformed sequence but the model degrades
// (notably it starts emitting tool calls as plain text), so we inject a synthetic
// "interrupted" tool result for any tool_call id left unanswered before the next
// non-tool message.
func repairToolPairing(msgs []openAIMessage) []openAIMessage {
	out := make([]openAIMessage, 0, len(msgs))
	var pending []string // tool_call ids still awaiting a `tool` response

	flush := func() {
		for _, id := range pending {
			out = append(out, openAIMessage{
				Role:       "tool",
				ToolCallID: id,
				Content:    "[no result: tool call was not completed]",
			})
		}
		pending = nil
	}

	for _, m := range msgs {
		if m.Role == "tool" {
			pending = removeString(pending, m.ToolCallID)
			out = append(out, m)
			continue
		}
		// Any non-tool message must come after all outstanding tool calls are
		// answered; stub the ones that weren't.
		flush()
		out = append(out, m)
		for _, tc := range m.ToolCalls {
			pending = append(pending, tc.ID)
		}
	}
	flush() // trailing assistant tool_call with no following message
	return out
}

func removeString(s []string, v string) []string {
	for i, x := range s {
		if x == v {
			return append(s[:i], s[i+1:]...)
		}
	}
	return s
}

// toolResultContent extracts a tool_result's content as a plain string. The
// content field may be a JSON string or, defensively, an array/object.
func toolResultContent(b anthropicBlock) string {
	if len(b.Content) == 0 {
		if b.IsError {
			return "[error]"
		}
		return ""
	}
	var s string
	if json.Unmarshal(b.Content, &s) == nil {
		return s
	}
	return string(b.Content)
}

// --- stream translation --------------------------------------------------

// parseOpenAIStream translates an OpenAI chat-completions SSE stream into Atuin
// frames. Text deltas stream immediately; tool calls are accumulated by index
// and flushed when the stream ends.
func parseOpenAIStream(r io.Reader, fw *frameWriter) error {
	type acc struct {
		id   string
		name string
		args bytes.Buffer
	}
	calls := map[int]*acc{}

	flush := func() error {
		idxs := make([]int, 0, len(calls))
		for i := range calls {
			idxs = append(idxs, i)
		}
		sort.Ints(idxs)
		for _, i := range idxs {
			c := calls[i]
			input := json.RawMessage(bytes.TrimSpace(c.args.Bytes()))
			if len(input) == 0 || !json.Valid(input) {
				input = json.RawMessage("{}")
			}
			if err := fw.toolCall(c.id, c.name, input); err != nil {
				return err
			}
		}
		calls = map[int]*acc{}
		return nil
	}

	err := scanSSE(r, func(ev sseEvent) error {
		data := strings.TrimSpace(ev.Data)
		if data == "" {
			return nil
		}
		if data == "[DONE]" {
			return flush()
		}
		var chunk struct {
			Choices []struct {
				Delta struct {
					Content   string `json:"content"`
					ToolCalls []struct {
						Index    int    `json:"index"`
						ID       string `json:"id"`
						Function struct {
							Name      string `json:"name"`
							Arguments string `json:"arguments"`
						} `json:"function"`
					} `json:"tool_calls"`
				} `json:"delta"`
				FinishReason *string `json:"finish_reason"`
			} `json:"choices"`
			Error *struct {
				Message string `json:"message"`
			} `json:"error"`
		}
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			return nil
		}
		if chunk.Error != nil {
			return fw.errorFrame(chunk.Error.Message)
		}
		for _, ch := range chunk.Choices {
			if ch.Delta.Content != "" {
				if err := fw.text(ch.Delta.Content); err != nil {
					return err
				}
			}
			for _, tc := range ch.Delta.ToolCalls {
				c := calls[tc.Index]
				if c == nil {
					c = &acc{}
					calls[tc.Index] = c
				}
				if tc.ID != "" {
					c.id = tc.ID
				}
				if tc.Function.Name != "" {
					c.name = tc.Function.Name
				}
				c.args.WriteString(tc.Function.Arguments)
			}
		}
		return nil
	})
	if err != nil {
		return err
	}
	// Flush any tool calls not already flushed by an explicit [DONE].
	return flush()
}
