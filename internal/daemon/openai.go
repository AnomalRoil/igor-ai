package daemon

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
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
		// path. Ollama ignores the field; frameWriter enforces the limit for it.
		if supportsParallelToolCalls(req.Model) {
			body["parallel_tool_calls"] = false
		}
	}

	raw, err := json.Marshal(body)
	if err != nil {
		return err
	}

	if c.Debug {
		slog.Debug("upstream request", "wire", "openai", "model", req.Model,
			"url", c.BaseURL+"/v1/chat/completions", "body", string(raw))
	}

	header := http.Header{}
	header.Set("content-type", "application/json")
	if c.APIKey != "" {
		header.Set("authorization", "Bearer "+c.APIKey)
	}
	stream, err := postStream(ctx, c, c.BaseURL+"/v1/chat/completions", raw, header)
	if err != nil {
		return err
	}
	defer func() { _ = stream.Close() }()

	toolNames := make(map[string]bool, len(req.Tools))
	for _, t := range req.Tools {
		toolNames[t.Name] = true
	}

	return parseOpenAIStream(stream, fw, toolNames)
}

// supportsParallelToolCalls reports whether the OpenAI API accepts the
// parallel_tool_calls parameter for model. The o-series reasoning models never
// call tools in parallel and reject the parameter outright, even when false.
func supportsParallelToolCalls(model string) bool {
	for _, family := range []string{"o1", "o3", "o4"} {
		if strings.HasPrefix(model, family) {
			return false
		}
	}
	return true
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

// anthropicToOpenAIMessages converts Atuin's Anthropic-shaped messages into the
// OpenAI chat format, prepending the system prompt as a system message.
func anthropicToOpenAIMessages(system string, msgs []json.RawMessage) ([]openAIMessage, error) {
	out := make([]openAIMessage, 0, len(msgs)+1)
	if system != "" {
		out = append(out, openAIMessage{Role: "system", Content: system})
	}

	for _, rm := range msgs {
		var head message
		if err := json.Unmarshal(rm, &head); err != nil {
			return nil, fmt.Errorf("bad message: %w", err)
		}

		content := head.Content
		if isNull(content) {
			content = json.RawMessage(`""`)
		}

		var asString string
		if json.Unmarshal(content, &asString) == nil {
			if head.Role == "assistant" && isBlank(asString) {
				continue
			}
			out = append(out, openAIMessage{Role: head.Role, Content: asString})
			continue
		}

		var blocks []anthropicBlock
		if err := json.Unmarshal(content, &blocks); err != nil {
			// Unknown content shape — pass it through as-is to avoid data loss.
			out = append(out, openAIMessage{Role: head.Role, Content: string(content)})
			continue
		}

		switch head.Role {
		case "assistant":
			var textParts []string
			var toolCalls []openAIToolCall
			for _, b := range blocks {
				switch b.Type {
				case "text":
					if !isBlank(b.Text) {
						textParts = append(textParts, b.Text)
					}
				case "tool_use":
					tc := openAIToolCall{ID: b.ID, Type: "function"}
					tc.Function.Name = b.Name
					tc.Function.Arguments = string(toolInput(b.Input))
					toolCalls = append(toolCalls, tc)
				}
			}
			if len(textParts) == 0 && len(toolCalls) == 0 {
				continue
			}
			m := openAIMessage{Role: "assistant", ToolCalls: toolCalls}
			if len(textParts) > 0 {
				m.Content = strings.Join(textParts, "")
			}
			out = append(out, m)
		case "user":
			// A user turn carrying tool_result blocks becomes one OpenAI "tool"
			// message per result. Any plain text blocks become a user message.
			// The text blocks come from separate prompts merged by history
			// repair, so they are kept apart.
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
					if !isBlank(b.Text) {
						textParts = append(textParts, b.Text)
					}
				}
			}
			if len(textParts) > 0 {
				out = append(out, openAIMessage{Role: "user", Content: strings.Join(textParts, "\n\n")})
			}
		default:
			out = append(out, openAIMessage{Role: head.Role, Content: string(content)})
		}
	}

	return out, nil
}

// --- stream translation --------------------------------------------------

var errContentFilter = errors.New("the upstream content filter stopped the answer")

// parseOpenAIStream translates an OpenAI chat-completions SSE stream into Atuin
// frames. Structured tool calls are accumulated and emitted when the stream
// ends. Text normally streams as it arrives, but an answer that starts like
// JSON is held back: some Ollama models (e.g. qwen2.5-coder) emit a tool call
// as plain content with an empty tool_calls field, and it must be recovered as
// a real tool call rather than shown as the answer.
func parseOpenAIStream(r io.Reader, fw *frameWriter, toolNames map[string]bool) error {
	type acc struct {
		id   string
		name string
		args bytes.Buffer
	}
	var calls []*acc
	byIndex := map[int]*acc{}
	router := textRouter{fw: fw}
	var finishReason string
	sawDone := false

	err := scanSSE(r, func(ev sseEvent) error {
		data := strings.TrimSpace(ev.Data)
		if data == "" {
			return nil
		}
		if data == "[DONE]" {
			sawDone = true
			return nil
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
			return fmt.Errorf("upstream stream error: %s", chunk.Error.Message)
		}
		for _, ch := range chunk.Choices {
			if ch.FinishReason != nil && *ch.FinishReason != "" {
				finishReason = *ch.FinishReason
			}
			if err := router.write(ch.Delta.Content); err != nil {
				return err
			}
			for _, tc := range ch.Delta.ToolCalls {
				c := byIndex[tc.Index]
				// Some servers send every call at index 0; a new id there
				// starts a new call.
				if c == nil || tc.ID != "" && c.id != "" && tc.ID != c.id {
					c = &acc{}
					byIndex[tc.Index] = c
					calls = append(calls, c)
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
	held, ferr := router.finish()
	if err != nil {
		// Release held text so the partial answer reaches the client ahead of
		// the error frame, as streamed text already has.
		if ferr == nil && held != "" {
			_ = fw.text(held)
		}
		return err
	}
	if ferr != nil {
		return ferr
	}
	switch {
	case finishReason == "content_filter":
		return errContentFilter
	case finishReason == "length" && (len(calls) > 0 || !isBlank(held)):
		if !isBlank(held) {
			// Truncated JSON is no call; show what the model wrote.
			if err := fw.text(held); err != nil {
				return err
			}
		}
		return errTruncated
	case !sawDone && finishReason == "":
		return errUnterminated
	}
	if finishReason == "length" {
		return fw.text(truncatedNotice)
	}

	if strings.TrimSpace(held) != "" {
		parsed, ok := parseTextToolCalls(held, toolNames)
		switch {
		case ok && len(calls) == 0:
			prefix := callIDPrefix()
			for i, p := range parsed {
				if err := fw.toolCall(fmt.Sprintf("%s_%d", prefix, i), p.name, p.args); err != nil {
					return err
				}
			}
			return nil
		case ok:
			// The model echoed its structured call as content; drop the echo.
		default:
			if err := fw.text(held); err != nil {
				return err
			}
		}
	}
	prefix := callIDPrefix()
	for i, c := range calls {
		// Atuin keys calls by id, and history repair skips empty ids.
		if c.id == "" {
			c.id = fmt.Sprintf("%s_%d", prefix, i)
		}
		if err := fw.toolCall(c.id, c.name, c.args.Bytes()); err != nil {
			return err
		}
	}
	return nil
}

// textRouter routes content deltas: they stream straight through unless the
// answer starts like JSON, in which case the whole answer is held so that a
// text-encoded tool call can be recovered at the end of the stream.
type textRouter struct {
	fw      *frameWriter
	pending strings.Builder // prefix seen before the stream/hold decision
	held    strings.Builder // answer held back because it looks like JSON
	decided bool
	hold    bool
}

func (r *textRouter) write(s string) error {
	if s == "" {
		return nil
	}
	if r.decided {
		if r.hold {
			r.held.WriteString(s)
			return nil
		}
		return r.fw.text(s)
	}
	r.pending.WriteString(s)
	hold, decided := classifyLead(r.pending.String(), false)
	if !decided {
		return nil
	}
	return r.decide(hold)
}

func (r *textRouter) decide(hold bool) error {
	r.decided, r.hold = true, hold
	s := r.pending.String()
	r.pending.Reset()
	if hold {
		r.held.WriteString(s)
		return nil
	}
	if s == "" {
		return nil
	}
	return r.fw.text(s)
}

// finish ends the stream: an undecided prefix is streamed as text, and the
// held answer, if any, is returned for the caller to interpret.
func (r *textRouter) finish() (string, error) {
	if !r.decided {
		hold, _ := classifyLead(r.pending.String(), true)
		if err := r.decide(hold); err != nil {
			return "", err
		}
	}
	s := r.held.String()
	r.held.Reset()
	return s, nil
}

// classifyLead inspects the start of an answer and reports whether it should
// be held (it may be a text-encoded tool call: bare JSON, or JSON inside a
// ```/```json fence) and whether enough has been seen to decide. Tokenizers
// split "```" and its language tag across deltas, so the decision waits for
// the first byte after the fence opener; final forces a decision at stream end.
func classifyLead(s string, final bool) (hold, decided bool) {
	lead := strings.TrimLeft(s, " \t\r\n")
	switch {
	case lead == "", strings.HasPrefix("```", lead):
		return false, final
	case !strings.HasPrefix(lead, "```"):
		return lead[0] == '{' || lead[0] == '[', true
	}
	tag, body, complete := fenceOpener(lead[3:])
	if !complete {
		return false, final
	}
	if tag != "" && tag != "json" {
		return false, true
	}
	body = strings.TrimLeft(body, " \t\r\n")
	if body == "" {
		return false, final
	}
	return body[0] == '{' || body[0] == '[', true
}

// fenceOpener splits what follows a ``` into its language tag and the body.
// complete is false while the tag may still be streaming (no byte after it).
func fenceOpener(s string) (tag, body string, complete bool) {
	i := 0
	for i < len(s) && isTagByte(s[i]) {
		i++
	}
	return s[:i], s[i:], i < len(s)
}

func isTagByte(c byte) bool {
	return c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' ||
		c == '_' || c == '-' || c == '+' || c == '#'
}

// textToolCall is a tool call recovered from a model's plain-text content.
type textToolCall struct {
	name string
	args json.RawMessage
}

// callIDPrefix returns a fresh prefix for ids igor assigns to calls. Atuin
// replays ids in history, so they must not repeat across turns.
func callIDPrefix() string {
	var b [4]byte
	_, _ = rand.Read(b[:]) // crypto/rand.Read never returns an error on supported platforms
	return "call_igor_" + hex.EncodeToString(b[:])
}

// parseTextToolCalls detects a tool call that a model emitted as plain text
// instead of via the OpenAI tool_calls field — the failure mode Ollama exhibits
// with models like qwen2.5-coder. It accepts a bare object, a fenced block, an
// array, or a {"tool_calls":[...]} wrapper. It succeeds only when every
// decoded object is shaped exactly like a call (see decodeTextCall) and names
// a tool that was offered, so a JSON answer, or a JSON description of the
// tools, is not mistaken for a call.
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

// callKeys are the only keys a text-encoded call object may carry. Any other
// key (description, note, ...) marks the object as prose about a tool, not a
// call.
var callKeys = map[string]bool{
	"name": true, "arguments": true, "parameters": true, "function": true,
	"id": true, "type": true, "index": true,
}

// decodeTextCall pulls a name and arguments out of one candidate object,
// tolerating the "arguments"/"parameters" and nested "function" shapes various
// models produce. The arguments must be present as a JSON object.
func decodeTextCall(raw json.RawMessage) (textToolCall, bool) {
	obj, ok := callObject(raw)
	if !ok {
		return textToolCall{}, false
	}
	if fn, present := obj["function"]; present {
		inner, ok := callObject(fn)
		if !ok {
			return textToolCall{}, false
		}
		for k, v := range inner {
			obj[k] = v
		}
	}
	var name string
	if json.Unmarshal(obj["name"], &name) != nil || name == "" {
		return textToolCall{}, false
	}
	for _, key := range []string{"arguments", "parameters"} {
		if args, ok := jsonObject(obj[key]); ok {
			return textToolCall{name: name, args: args}, true
		}
	}
	return textToolCall{}, false
}

// callObject decodes raw as an object whose keys are all call keys.
func callObject(raw json.RawMessage) (map[string]json.RawMessage, bool) {
	var obj map[string]json.RawMessage
	if json.Unmarshal(raw, &obj) != nil {
		return nil, false
	}
	for k := range obj {
		if !callKeys[k] {
			return nil, false
		}
	}
	return obj, true
}

// jsonObject returns raw as a JSON object if it is one, unwrapping a JSON
// string that itself holds an object (some models double-encode arguments).
func jsonObject(raw json.RawMessage) (json.RawMessage, bool) {
	b := bytes.TrimSpace(raw)
	if len(b) > 0 && b[0] == '"' {
		var s string
		if json.Unmarshal(b, &s) != nil {
			return nil, false
		}
		b = []byte(strings.TrimSpace(s))
	}
	if len(b) == 0 || b[0] != '{' || !json.Valid(b) {
		return nil, false
	}
	return b, true
}

// toolInput normalizes a tool call's input to a JSON object; anything else
// (empty, invalid, or a non-object value) degrades to {}.
func toolInput(raw json.RawMessage) json.RawMessage {
	if obj, ok := jsonObject(raw); ok {
		return obj
	}
	return json.RawMessage("{}")
}

// stripCodeFence removes a ```lang opener and its closing ``` if present.
func stripCodeFence(s string) string {
	if !strings.HasPrefix(s, "```") {
		return s
	}
	_, s, _ = fenceOpener(s[3:])
	s = strings.TrimRight(s, " \t\r\n")
	s = strings.TrimSuffix(s, "```")
	return strings.TrimSpace(s)
}
