package daemon

import (
	"encoding/json"
	"testing"
)

func raw(s string) json.RawMessage { return json.RawMessage(s) }

func TestAnthropicToOpenAIMessages(t *testing.T) {
	msgs := []json.RawMessage{
		raw(`{"role":"user","content":"list files"}`),
		raw(`{"role":"assistant","content":[{"type":"text","text":"Sure"},{"type":"tool_use","id":"t1","name":"execute_shell_command","input":{"command":"ls"}}]}`),
		raw(`{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"file1\nfile2","is_error":false}]}`),
		raw(`{"role":"assistant","content":"Here are your files."}`),
	}

	out, err := anthropicToOpenAIMessages("SYS", msgs)
	if err != nil {
		t.Fatal(err)
	}

	// system, user, assistant(+toolcall), tool, assistant
	if len(out) != 5 {
		t.Fatalf("want 5 messages, got %d: %+v", len(out), out)
	}
	if out[0].Role != "system" || out[0].Content != "SYS" {
		t.Errorf("system message wrong: %+v", out[0])
	}
	if out[1].Role != "user" || out[1].Content != "list files" {
		t.Errorf("user message wrong: %+v", out[1])
	}

	asst := out[2]
	if asst.Role != "assistant" || asst.Content != "Sure" {
		t.Errorf("assistant text wrong: %+v", asst)
	}
	if len(asst.ToolCalls) != 1 {
		t.Fatalf("want 1 tool call, got %d", len(asst.ToolCalls))
	}
	tc := asst.ToolCalls[0]
	if tc.ID != "t1" || tc.Type != "function" || tc.Function.Name != "execute_shell_command" {
		t.Errorf("tool call meta wrong: %+v", tc)
	}
	var args map[string]any
	if err := json.Unmarshal([]byte(tc.Function.Arguments), &args); err != nil {
		t.Fatalf("tool args not valid JSON: %q", tc.Function.Arguments)
	}
	if args["command"] != "ls" {
		t.Errorf("tool args wrong: %v", args)
	}

	tool := out[3]
	if tool.Role != "tool" || tool.ToolCallID != "t1" || tool.Content != "file1\nfile2" {
		t.Errorf("tool result message wrong: %+v", tool)
	}

	if out[4].Role != "assistant" || out[4].Content != "Here are your files." {
		t.Errorf("final assistant wrong: %+v", out[4])
	}
}

// TestAnthropicToOpenAIMessages_DanglingToolCall reproduces the real failure:
// Atuin replays a history where an assistant tool_call was never answered (a new
// invocation started first). The OpenAI wire requires each tool_call to be
// answered, so igor-ai must inject a synthetic tool result before the next
// non-tool message — otherwise Ollama models degrade and emit tool calls as text.
func TestAnthropicToOpenAIMessages_DanglingToolCall(t *testing.T) {
	msgs := []json.RawMessage{
		raw(`{"role":"user","content":"how to pull a branch?"}`),
		raw(`{"role":"assistant","content":[{"type":"tool_use","id":"call_x","name":"atuin_history","input":{"query":"git clone ssh"}}]}`),
		raw(`{"role":"user","content":"[Note: new invocation]"}`),
		raw(`{"role":"user","content":"how to pull a branch I created?"}`),
	}

	out, err := anthropicToOpenAIMessages("", msgs)
	if err != nil {
		t.Fatal(err)
	}

	// user, assistant(tool_call), SYNTHETIC tool, user, user
	if len(out) != 5 {
		t.Fatalf("want 5 messages (incl. synthetic tool), got %d: %+v", len(out), out)
	}
	if out[1].Role != "assistant" || len(out[1].ToolCalls) != 1 {
		t.Fatalf("assistant tool_call missing: %+v", out[1])
	}
	tool := out[2]
	if tool.Role != "tool" || tool.ToolCallID != "call_x" {
		t.Fatalf("expected synthetic tool result for call_x, got %+v", tool)
	}
	if out[3].Role != "user" || out[4].Role != "user" {
		t.Errorf("user messages should follow the repaired tool result: %+v", out[3:])
	}
}

// TestRepairToolPairing_WellFormedUnchanged ensures a properly answered tool
// call is left exactly as-is.
func TestRepairToolPairing_WellFormedUnchanged(t *testing.T) {
	in := []openAIMessage{
		{Role: "user", Content: "hi"},
		{Role: "assistant", ToolCalls: []openAIToolCall{{ID: "a"}}},
		{Role: "tool", ToolCallID: "a", Content: "result"},
		{Role: "assistant", Content: "done"},
	}
	out := repairToolPairing(in)
	if len(out) != len(in) {
		t.Fatalf("well-formed history should be unchanged, got %d msgs: %+v", len(out), out)
	}
}

func TestAnthropicToOpenAIMessages_NoSystem(t *testing.T) {
	out, err := anthropicToOpenAIMessages("", []json.RawMessage{raw(`{"role":"user","content":"hi"}`)})
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != 1 || out[0].Role != "user" {
		t.Fatalf("unexpected: %+v", out)
	}
}

// helper: count tool_result blocks answering a given id across a message.
func answersTool(t *testing.T, rm json.RawMessage, id string) bool {
	t.Helper()
	var head struct {
		Role    string          `json:"role"`
		Content json.RawMessage `json:"content"`
	}
	if err := json.Unmarshal(rm, &head); err != nil {
		t.Fatalf("bad message: %v", err)
	}
	var blocks []anthropicBlock
	if json.Unmarshal(head.Content, &blocks) != nil {
		return false
	}
	for _, b := range blocks {
		if b.Type == "tool_result" && b.ToolUseID == id {
			return true
		}
	}
	return false
}

// A dangling assistant tool_use followed by a fresh user prompt (the Ctrl-C
// case) must get a synthetic tool_result spliced into that user message so the
// Anthropic API accepts the history.
func TestRepairAnthropicToolPairing_DanglingBeforeUserPrompt(t *testing.T) {
	msgs := []json.RawMessage{
		raw(`{"role":"user","content":"do a thing"}`),
		raw(`{"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"execute_shell_command","input":{"command":"sleep 100"}}]}`),
		raw(`{"role":"user","content":"actually never mind, do this instead"}`),
	}

	out := repairAnthropicToolPairing(msgs)
	if len(out) != 3 {
		t.Fatalf("want 3 messages, got %d: %s", len(out), out)
	}
	// The next user message must now answer toolu_1, and keep its text.
	if !answersTool(t, out[2], "toolu_1") {
		t.Errorf("dangling tool_use not repaired: %s", out[2])
	}
	var head struct {
		Content []anthropicBlock `json:"content"`
	}
	if err := json.Unmarshal(out[2], &head); err != nil {
		t.Fatal(err)
	}
	if head.Content[0].Type != "tool_result" {
		t.Errorf("tool_result must come first: %s", out[2])
	}
	var keptText bool
	for _, b := range head.Content {
		if b.Type == "text" && b.Text == "actually never mind, do this instead" {
			keptText = true
		}
	}
	if !keptText {
		t.Errorf("user prompt text was dropped: %s", out[2])
	}
}

// A dangling tool_use at the very end of history gets its own synthetic user
// message appended.
func TestRepairAnthropicToolPairing_DanglingAtEnd(t *testing.T) {
	msgs := []json.RawMessage{
		raw(`{"role":"user","content":"hi"}`),
		raw(`{"role":"assistant","content":[{"type":"tool_use","id":"toolu_9","name":"execute_shell_command","input":{}}]}`),
	}
	out := repairAnthropicToolPairing(msgs)
	if len(out) != 3 {
		t.Fatalf("want 3 messages, got %d: %s", len(out), out)
	}
	if !answersTool(t, out[2], "toolu_9") {
		t.Errorf("trailing tool_use not repaired: %s", out[2])
	}
}

// Partial results: an assistant with two tool_use blocks where the next user
// message answers only one must get the missing one filled in.
func TestRepairAnthropicToolPairing_PartialResults(t *testing.T) {
	msgs := []json.RawMessage{
		raw(`{"role":"assistant","content":[{"type":"tool_use","id":"a","name":"x","input":{}},{"type":"tool_use","id":"b","name":"y","input":{}}]}`),
		raw(`{"role":"user","content":[{"type":"tool_result","tool_use_id":"a","content":"done"}]}`),
	}
	out := repairAnthropicToolPairing(msgs)
	if len(out) != 2 {
		t.Fatalf("want 2 messages, got %d: %s", len(out), out)
	}
	if !answersTool(t, out[1], "a") || !answersTool(t, out[1], "b") {
		t.Errorf("partial results not fully repaired: %s", out[1])
	}
}

// A well-formed history must pass through untouched.
func TestRepairAnthropicToolPairing_NoChange(t *testing.T) {
	msgs := []json.RawMessage{
		raw(`{"role":"user","content":"go"}`),
		raw(`{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"x","input":{}}]}`),
		raw(`{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"ok"}]}`),
		raw(`{"role":"assistant","content":"all set"}`),
	}
	out := repairAnthropicToolPairing(msgs)
	if len(out) != len(msgs) {
		t.Fatalf("well-formed history changed length: %d -> %d", len(msgs), len(out))
	}
	for i := range msgs {
		if string(out[i]) != string(msgs[i]) {
			t.Errorf("message %d mutated:\n  in:  %s\n  out: %s", i, msgs[i], out[i])
		}
	}
}
