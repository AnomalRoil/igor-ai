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
