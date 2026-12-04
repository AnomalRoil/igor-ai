package daemon

import (
	"bytes"
	"encoding/json"
	"strings"
)

// message is the role/content head of one Atuin (Anthropic-shaped) message.
// Content is either a JSON string or an array of content blocks.
type message struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

// anthropicBlock is one element of a content-block array, read-only: it is
// never re-marshalled, since that would drop unknown fields and add empty ones.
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

const (
	interruptedToolResult = "[no result: tool call was not completed]"
	// suggestedToolResult answers suggest_command, which Atuin never answers:
	// the suggestion ends the turn and the user decides whether to run it.
	suggestedToolResult = "[command suggested to the user]"
)

// toolUse identifies one tool_use block awaiting its result.
type toolUse struct {
	id   string
	name string
}

// repairToolPairing makes a replayed history satisfy the pairing contract both
// upstream wires enforce: every tool_use in an assistant message is answered by
// a tool_result in the user message(s) that immediately follow it, and no
// tool_result answers anything else.
//
// Atuin replays the whole conversation each turn, emitting one user message
// per tool result and committing trailing assistant text as its own message,
// which can land between a tool_use and its result. Consecutive assistant
// messages are merged so the results directly follow the call on both wires.
// An interrupted tool call (Ctrl-C, then a new prompt) leaves a dangling
// tool_use, which Anthropic rejects with a 400 and which makes Ollama models
// degrade into emitting tool calls as plain text; it gets a synthetic "not
// completed" result, except suggest_command, which never gets one by design
// and is answered as suggested. A tool_result whose tool_use is gone is kept
// as plain text so its content is not lost. Empty and whitespace-only text,
// which Anthropic rejects, is dropped, and so is a message left empty.
// Messages that need no change pass through byte-for-byte.
func repairToolPairing(msgs []json.RawMessage) []json.RawMessage {
	msgs = dropBlankMessages(msgs)
	out := make([]json.RawMessage, 0, len(msgs)+1)
	var open []toolUse // calls the following user run must answer

	for i := 0; i < len(msgs); {
		role := roleOf(msgs[i])
		j := i + 1
		for j < len(msgs) && roleOf(msgs[j]) == role {
			j++
		}
		run := msgs[i:j]
		i = j

		switch role {
		case "assistant":
			if len(open) > 0 {
				out = append(out, syntheticToolResultMessage(open))
			}
			merged, calls := mergeAssistantRun(run)
			out = append(out, merged)
			open = calls
		case "user":
			out = append(out, repairUserRun(run, open)...)
			open = nil
		default:
			out = append(out, run...)
		}
	}
	if len(open) > 0 {
		out = append(out, syntheticToolResultMessage(open))
	}
	if n := len(out); n > 0 && roleOf(out[n-1]) == "assistant" {
		// A trailing assistant message is a prefill; Anthropic rejects one that
		// ends in whitespace or holds an empty text block.
		if trimmed := trimTrailingText(out[n-1]); trimmed != nil {
			out[n-1] = trimmed
		} else {
			out = out[:n-1]
		}
	}
	return out
}

// dropBlankMessages applies dropBlankText to every user and assistant message.
func dropBlankMessages(msgs []json.RawMessage) []json.RawMessage {
	out := make([]json.RawMessage, 0, len(msgs))
	for _, rm := range msgs {
		role := roleOf(rm)
		if role != "assistant" && role != "user" {
			out = append(out, rm)
			continue
		}
		if cleaned := dropBlankText(rm); cleaned != nil {
			out = append(out, cleaned)
		}
	}
	return out
}

func roleOf(rm json.RawMessage) string {
	var head message
	if json.Unmarshal(rm, &head) != nil {
		return ""
	}
	return head.Role
}

func textBlock(text string) json.RawMessage {
	return rawJSON(map[string]any{"type": "text", "text": text})
}

// mergeAssistantRun joins consecutive assistant messages into one and returns
// its tool_use calls. A single message is returned as-is.
func mergeAssistantRun(run []json.RawMessage) (json.RawMessage, []toolUse) {
	var blocks []json.RawMessage
	for _, rm := range run {
		var head message
		if json.Unmarshal(rm, &head) == nil {
			b, _ := blockArray(head.Content)
			blocks = append(blocks, b...)
		}
	}
	var calls []toolUse
	for _, raw := range blocks {
		var b anthropicBlock
		if json.Unmarshal(raw, &b) == nil && b.Type == "tool_use" && b.ID != "" {
			calls = append(calls, toolUse{id: b.ID, name: b.Name})
		}
	}
	if len(run) == 1 {
		return run[0], calls
	}
	return rawJSON(map[string]any{"role": "assistant", "content": blocks}), calls
}

// repairUserRun makes a run of consecutive user messages answer exactly the
// calls in open. A run that needs no repair is returned as-is. Otherwise it is
// rebuilt as one message, as both wires require the results to come first:
// the results in call order (synthetic ones for missing calls), then results
// answering nothing else as text, then the remaining content. Messages of an
// unknown shape cannot be merged and follow the rebuilt message unchanged.
func repairUserRun(run []json.RawMessage, open []toolUse) []json.RawMessage {
	expected := make(map[string]bool, len(open))
	for _, c := range open {
		expected[c.id] = true
	}
	kept := map[string]json.RawMessage{}
	var orphans, other, opaque []json.RawMessage
	repair := false
	for _, rm := range run {
		var head message
		var blocks []json.RawMessage
		ok := false
		if json.Unmarshal(rm, &head) == nil {
			blocks, ok = blockArray(head.Content)
		}
		if !ok {
			opaque = append(opaque, rm)
			continue
		}
		for _, raw := range blocks {
			var b anthropicBlock
			if json.Unmarshal(raw, &b) != nil || b.Type != "tool_result" {
				if b.Type != "text" || !isBlank(b.Text) {
					other = append(other, raw)
				}
				continue
			}
			if expected[b.ToolUseID] && kept[b.ToolUseID] == nil {
				kept[b.ToolUseID] = raw
				repair = repair || len(other) > 0 || len(opaque) > 0
				continue
			}
			orphans = append(orphans, textBlock("[tool result]\n"+toolResultContent(b)))
			repair = true
		}
	}
	if !repair && len(kept) == len(open) {
		return run
	}
	blocks := make([]json.RawMessage, 0, len(open)+len(orphans)+len(other))
	for _, c := range open {
		if r, ok := kept[c.id]; ok {
			blocks = append(blocks, r)
		} else {
			blocks = append(blocks, syntheticToolResult(c))
		}
	}
	blocks = append(blocks, orphans...)
	blocks = append(blocks, other...)
	if len(blocks) == 0 {
		return opaque
	}
	return append([]json.RawMessage{rawJSON(map[string]any{"role": "user", "content": blocks})}, opaque...)
}

// blockArray returns content as blocks, wrapping non-blank string content as a
// text block. ok is false for a shape other than null, a string or an array.
func blockArray(content json.RawMessage) (blocks []json.RawMessage, ok bool) {
	if isNull(content) {
		return nil, true
	}
	if json.Unmarshal(content, &blocks) == nil {
		return blocks, true
	}
	var s string
	if json.Unmarshal(content, &s) != nil {
		return nil, false
	}
	if isBlank(s) {
		return nil, true
	}
	return []json.RawMessage{textBlock(s)}, true
}

// dropBlankText removes empty and whitespace-only text from a message, which
// Anthropic rejects with a 400. It returns rm unchanged when nothing is
// blank, and nil when no content is left. Content of an unknown shape is kept.
func dropBlankText(rm json.RawMessage) json.RawMessage {
	var head message
	if json.Unmarshal(rm, &head) != nil {
		return rm
	}
	if isNull(head.Content) {
		return nil
	}
	var s string
	if json.Unmarshal(head.Content, &s) == nil {
		if isBlank(s) {
			return nil
		}
		return rm
	}
	var blocks []json.RawMessage
	if json.Unmarshal(head.Content, &blocks) != nil {
		return rm
	}
	kept := blocks[:0:0]
	for _, raw := range blocks {
		var b anthropicBlock
		if json.Unmarshal(raw, &b) == nil && b.Type == "text" && isBlank(b.Text) {
			continue
		}
		kept = append(kept, raw)
	}
	switch {
	case len(kept) == 0:
		return nil
	case len(kept) == len(blocks):
		return rm
	}
	return rawJSON(map[string]any{"role": head.Role, "content": kept})
}

func isBlank(s string) bool { return strings.TrimSpace(s) == "" }

// isNull reports whether a JSON value is absent or null.
func isNull(v json.RawMessage) bool {
	v = bytes.TrimSpace(v)
	return len(v) == 0 || string(v) == "null"
}

// trimTrailingText strips trailing whitespace from the last text of a message,
// dropping the text block (and returning nil for the message) if nothing is
// left. It returns rm unchanged when there is nothing to trim.
func trimTrailingText(rm json.RawMessage) json.RawMessage {
	var head message
	if json.Unmarshal(rm, &head) != nil {
		return rm
	}
	var s string
	if json.Unmarshal(head.Content, &s) == nil {
		t := strings.TrimRight(s, " \t\r\n")
		switch {
		case t == "":
			return nil
		case t != s:
			return rawJSON(map[string]any{"role": head.Role, "content": t})
		}
		return rm
	}
	var blocks []json.RawMessage
	if json.Unmarshal(head.Content, &blocks) != nil || len(blocks) == 0 {
		return rm
	}
	last := len(blocks) - 1
	var b anthropicBlock
	if json.Unmarshal(blocks[last], &b) != nil || b.Type != "text" {
		return rm
	}
	t := strings.TrimRight(b.Text, " \t\r\n")
	switch {
	case t == b.Text:
		return rm
	case t != "":
		blocks[last] = textBlock(t)
	case last == 0:
		return nil
	default:
		blocks = blocks[:last]
	}
	return rawJSON(map[string]any{"role": head.Role, "content": blocks})
}

// syntheticToolResult builds a tool_result block for a call Atuin did not
// answer.
func syntheticToolResult(c toolUse) json.RawMessage {
	content := interruptedToolResult
	if c.name == suggestCommandTool.Name {
		content = suggestedToolResult
	}
	return rawJSON(map[string]any{
		"type":        "tool_result",
		"tool_use_id": c.id,
		"content":     content,
	})
}

// syntheticToolResultMessage builds a user message answering calls, used when
// no user turn follows the dangling tool_use.
func syntheticToolResultMessage(calls []toolUse) json.RawMessage {
	blocks := make([]json.RawMessage, 0, len(calls))
	for _, c := range calls {
		blocks = append(blocks, syntheticToolResult(c))
	}
	return rawJSON(map[string]any{"role": "user", "content": blocks})
}

// toolResultContent extracts a tool_result's content as a plain string,
// marking errors since the is_error flag does not survive as text. The content
// field may be a JSON string or, defensively, an array/object.
func toolResultContent(b anthropicBlock) string {
	var s string
	if json.Unmarshal(b.Content, &s) != nil && !isNull(b.Content) {
		s = string(b.Content)
	}
	switch {
	case !b.IsError:
		return s
	case s == "":
		return "[error]"
	}
	return "[error] " + s
}

// rawJSON marshals a value built from fixed-shape literals, where Marshal
// cannot fail; a failure is a programming error.
func rawJSON(v any) json.RawMessage {
	b, err := json.Marshal(v)
	if err != nil {
		panic(err)
	}
	return b
}
