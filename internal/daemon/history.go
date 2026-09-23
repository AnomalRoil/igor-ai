package daemon

import (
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

const interruptedToolResult = "[no result: tool call was not completed]"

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
// completed" result. A tool_result whose tool_use is gone is kept as plain text
// so its content is not lost. Messages that need no change pass through
// byte-for-byte.
func repairToolPairing(msgs []json.RawMessage) []json.RawMessage {
	out := make([]json.RawMessage, 0, len(msgs)+1)
	var open []string // tool_use ids the following user run must answer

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
			merged, ids := mergeAssistantRun(run)
			out = append(out, merged)
			open = ids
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

func roleOf(rm json.RawMessage) string {
	var head message
	if json.Unmarshal(rm, &head) != nil {
		return ""
	}
	return head.Role
}

// contentBlocks returns a message's content as blocks, wrapping plain string
// content as a text block. Empty content yields no blocks.
func contentBlocks(head message) []json.RawMessage {
	var blocks []json.RawMessage
	if json.Unmarshal(head.Content, &blocks) == nil {
		return blocks
	}
	var s string
	if json.Unmarshal(head.Content, &s) == nil && s != "" {
		return []json.RawMessage{textBlock(s)}
	}
	return nil
}

func textBlock(text string) json.RawMessage {
	return rawJSON(map[string]any{"type": "text", "text": text})
}

// mergeAssistantRun joins consecutive assistant messages into one and returns
// its tool_use ids. A single message is returned as-is.
func mergeAssistantRun(run []json.RawMessage) (json.RawMessage, []string) {
	var blocks []json.RawMessage
	for _, rm := range run {
		var head message
		if json.Unmarshal(rm, &head) == nil {
			blocks = append(blocks, contentBlocks(head)...)
		}
	}
	var ids []string
	for _, raw := range blocks {
		var b anthropicBlock
		if json.Unmarshal(raw, &b) == nil && b.Type == "tool_use" && b.ID != "" {
			ids = append(ids, b.ID)
		}
	}
	if len(run) == 1 {
		return run[0], ids
	}
	return rawJSON(map[string]any{"role": "assistant", "content": blocks}), ids
}

// repairUserRun makes a run of consecutive user messages answer exactly the
// ids in open: results for other ids become text blocks, and results for
// missing ids are prepended to the first message (Anthropic requires
// tool_result blocks before other content). An empty run yields one synthetic
// message when anything is missing.
func repairUserRun(run []json.RawMessage, open []string) []json.RawMessage {
	expected := make(map[string]bool, len(open))
	for _, id := range open {
		expected[id] = true
	}
	answered := map[string]bool{}
	out := make([]json.RawMessage, 0, len(run))
	for _, rm := range run {
		out = append(out, detachOrphanResults(rm, expected, answered))
	}

	var missing []string
	for _, id := range open {
		if !answered[id] {
			missing = append(missing, id)
		}
	}
	if len(missing) == 0 {
		return out
	}
	if len(out) == 0 {
		return []json.RawMessage{syntheticToolResultMessage(missing)}
	}
	out[0] = prependToolResults(out[0], missing)
	return out
}

// detachOrphanResults turns tool_result blocks that answer no expected id, or
// an id already answered, into text blocks, and records the ids it kept in
// answered. It returns rm unchanged when nothing needs fixing.
func detachOrphanResults(rm json.RawMessage, expected, answered map[string]bool) json.RawMessage {
	var head message
	if json.Unmarshal(rm, &head) != nil {
		return rm
	}
	var blocks []json.RawMessage
	if json.Unmarshal(head.Content, &blocks) != nil {
		return rm
	}
	changed := false
	for i, raw := range blocks {
		var b anthropicBlock
		if json.Unmarshal(raw, &b) != nil || b.Type != "tool_result" {
			continue
		}
		if expected[b.ToolUseID] && !answered[b.ToolUseID] {
			answered[b.ToolUseID] = true
			continue
		}
		blocks[i] = textBlock("[tool result]\n" + toolResultContent(b))
		changed = true
	}
	if !changed {
		return rm
	}
	return rawJSON(map[string]any{"role": head.Role, "content": blocks})
}

// prependToolResults inserts synthetic tool_result blocks for ids before the
// message's existing content.
func prependToolResults(rm json.RawMessage, ids []string) json.RawMessage {
	var head message
	if json.Unmarshal(rm, &head) != nil {
		return rm
	}
	blocks := make([]json.RawMessage, 0, len(ids)+1)
	for _, id := range ids {
		blocks = append(blocks, syntheticToolResult(id))
	}
	blocks = append(blocks, contentBlocks(head)...)
	return rawJSON(map[string]any{"role": head.Role, "content": blocks})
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

// syntheticToolResult builds a tool_result block standing in for a call that was
// never completed.
func syntheticToolResult(id string) json.RawMessage {
	return rawJSON(map[string]any{
		"type":        "tool_result",
		"tool_use_id": id,
		"content":     interruptedToolResult,
	})
}

// syntheticToolResultMessage builds a user message answering ids, used when no
// user turn follows the dangling tool_use.
func syntheticToolResultMessage(ids []string) json.RawMessage {
	blocks := make([]json.RawMessage, 0, len(ids))
	for _, id := range ids {
		blocks = append(blocks, syntheticToolResult(id))
	}
	return rawJSON(map[string]any{"role": "user", "content": blocks})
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

// rawJSON marshals a value built from fixed-shape literals, where Marshal
// cannot fail; a failure is a programming error.
func rawJSON(v any) json.RawMessage {
	b, err := json.Marshal(v)
	if err != nil {
		panic(err)
	}
	return b
}
