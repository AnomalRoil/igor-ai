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
		// Force one tool call per turn — see the matching note on the Anthropic
		// path. Atuin executes a turn's tool calls client-side against a single
		// shared resource (the history sqlite DB), and parallel calls hang it.
		// Real OpenAI honors this; Ollama ignores unknown fields, so it's safe.
		body["parallel_tool_calls"] = false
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

	toolNames := make(map[string]bool, len(req.Tools))
	for _, t := range req.Tools {
		toolNames[t.Name] = true
	}

	return parseOpenAIStream(resp.Body, fw, toolNames)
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
// frames. Structured tool calls are accumulated by index and flushed when the
// stream ends. Text deltas normally stream immediately, but a response that
// *starts* like JSON is buffered: some Ollama models (e.g. qwen2.5-coder) emit
// a tool call as plain text content with an empty tool_calls field, and we must
// recover it as a real tool call rather than forwarding it as the answer.
func parseOpenAIStream(r io.Reader, fw *frameWriter, toolNames map[string]bool) error {
	type acc struct {
		id   string
		name string
		args bytes.Buffer
	}
	calls := map[int]*acc{}

	var buf strings.Builder // text held back because it may be a text-encoded tool call
	var pending strings.Builder
	decided, buffering := false, false

	// onText routes a content delta: until the first non-whitespace byte we
	// can't tell text from a JSON tool call, so we hold deltas; once decided we
	// either stream (normal prose) or keep buffering (leading '{', '[' or fence).
	onText := func(s string) error {
		if s == "" {
			return nil
		}
		if !decided {
			pending.WriteString(s)
			lead := strings.TrimLeft(pending.String(), " \t\r\n")
			if lead == "" {
				return nil // only whitespace so far; wait for more
			}
			decided = true
			buffering = strings.HasPrefix(lead, "{") ||
				strings.HasPrefix(lead, "[") ||
				strings.HasPrefix(lead, "```")
			full := pending.String()
			pending.Reset()
			if buffering {
				buf.WriteString(full)
				return nil
			}
			return fw.text(full)
		}
		if buffering {
			buf.WriteString(s)
			return nil
		}
		return fw.text(s)
	}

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
		hasStructured := len(calls) > 0
		calls = map[int]*acc{}

		buffered := buf.String()
		buf.Reset()
		if strings.TrimSpace(buffered) == "" {
			return nil
		}
		// Only reinterpret buffered text as a tool call when the model gave us
		// no structured one; otherwise it is genuine commentary alongside a real
		// call. parseTextToolCalls validates names against the offered tools, so
		// an ordinary JSON answer is never mistaken for a call.
		if !hasStructured {
			if parsed, ok := parseTextToolCalls(buffered, toolNames); ok {
				for i, p := range parsed {
					if err := fw.toolCall(textCallID(i), p.name, p.args); err != nil {
						return err
					}
				}
				return nil
			}
		}
		// Not a tool call — emit the buffered content as the answer.
		return fw.text(buffered)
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
			if err := onText(ch.Delta.Content); err != nil {
				return err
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
	// Flush anything not already flushed by an explicit [DONE].
	return flush()
}

// textToolCall is a tool call recovered from a model's plain-text content.
type textToolCall struct {
	name string
	args json.RawMessage
}

func textCallID(i int) string {
	return fmt.Sprintf("call_text_%d", i)
}

// parseTextToolCalls detects a tool call that a model emitted as plain text
// instead of via the OpenAI tool_calls field — the failure mode Ollama exhibits
// with models like qwen2.5-coder. It accepts a bare object, a fenced block, an
// array, or a {"tool_calls":[...]} wrapper, and only succeeds when every decoded
// call names a tool that was actually offered, so a genuine JSON answer is never
// mistaken for a tool call.
func parseTextToolCalls(text string, known map[string]bool) ([]textToolCall, bool) {
	s := stripCodeFence(strings.TrimSpace(text))
	if s == "" {
		return nil, false
	}

	var candidates []json.RawMessage
	switch s[0] {
	case '[':
		if json.Unmarshal([]byte(s), &candidates) != nil {
			return nil, false
		}
	case '{':
		var wrapper struct {
			ToolCalls []json.RawMessage `json:"tool_calls"`
		}
		if json.Unmarshal([]byte(s), &wrapper) == nil && len(wrapper.ToolCalls) > 0 {
			candidates = wrapper.ToolCalls
		} else {
			candidates = []json.RawMessage{json.RawMessage(s)}
		}
	default:
		return nil, false
	}

	out := make([]textToolCall, 0, len(candidates))
	for _, c := range candidates {
		tc, ok := decodeTextCall(c)
		if !ok || !known[tc.name] {
			return nil, false
		}
		out = append(out, tc)
	}
	if len(out) == 0 {
		return nil, false
	}
	return out, true
}

// decodeTextCall pulls a name and arguments out of one candidate object,
// tolerating the "arguments"/"parameters" and nested "function" shapes various
// models produce.
func decodeTextCall(raw json.RawMessage) (textToolCall, bool) {
	var obj struct {
		Name       string          `json:"name"`
		Arguments  json.RawMessage `json:"arguments"`
		Parameters json.RawMessage `json:"parameters"`
		Function   *struct {
			Name      string          `json:"name"`
			Arguments json.RawMessage `json:"arguments"`
		} `json:"function"`
	}
	if json.Unmarshal(raw, &obj) != nil {
		return textToolCall{}, false
	}
	name, args := obj.Name, obj.Arguments
	if obj.Function != nil {
		if obj.Function.Name != "" {
			name = obj.Function.Name
		}
		if len(obj.Function.Arguments) > 0 {
			args = obj.Function.Arguments
		}
	}
	if len(args) == 0 {
		args = obj.Parameters
	}
	if name == "" {
		return textToolCall{}, false
	}
	return textToolCall{name: name, args: normalizeArgs(args)}, true
}

// normalizeArgs returns a valid JSON object for the call input. Arguments may
// arrive as a JSON object, or as a JSON string that itself holds JSON (some
// models double-encode); anything else degrades to "{}".
func normalizeArgs(raw json.RawMessage) json.RawMessage {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return json.RawMessage("{}")
	}
	if trimmed[0] == '"' {
		var s string
		if json.Unmarshal(trimmed, &s) == nil {
			inner := strings.TrimSpace(s)
			if inner != "" && json.Valid([]byte(inner)) {
				return json.RawMessage(inner)
			}
			return json.RawMessage("{}")
		}
	}
	if !json.Valid(trimmed) {
		return json.RawMessage("{}")
	}
	return trimmed
}

// stripCodeFence removes a leading ```lang fence and its closing ``` if present.
func stripCodeFence(s string) string {
	if !strings.HasPrefix(s, "```") {
		return s
	}
	s = strings.TrimPrefix(s, "```")
	if i := strings.IndexByte(s, '\n'); i >= 0 {
		s = s[i+1:] // drop the optional language tag on the fence line
	}
	s = strings.TrimRight(s, " \t\r\n")
	s = strings.TrimSuffix(s, "```")
	return strings.TrimSpace(s)
}
