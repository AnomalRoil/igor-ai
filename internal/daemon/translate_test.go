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

// A repaired history translates to a well-formed OpenAI sequence: every
// tool_call is answered by a tool message before the next user message.
func TestAnthropicToOpenAIMessages_RepairedDanglingToolCall(t *testing.T) {
	msgs := repairToolPairing([]json.RawMessage{
		raw(`{"role":"user","content":"how to pull a branch?"}`),
		raw(`{"role":"assistant","content":[{"type":"tool_use","id":"call_x","name":"atuin_history","input":{"query":"git clone ssh"}}]}`),
		raw(`{"role":"user","content":"[Note: new invocation]"}`),
		raw(`{"role":"user","content":"how to pull a branch I created?"}`),
	})

	out, err := anthropicToOpenAIMessages("", msgs)
	if err != nil {
		t.Fatal(err)
	}

	// user, assistant(tool_call), synthetic tool, merged user
	if len(out) != 4 {
		t.Fatalf("want 4 messages (incl. synthetic tool), got %d: %+v", len(out), out)
	}
	if out[1].Role != "assistant" || len(out[1].ToolCalls) != 1 {
		t.Fatalf("assistant tool_call missing: %+v", out[1])
	}
	tool := out[2]
	if tool.Role != "tool" || tool.ToolCallID != "call_x" || tool.Content != interruptedToolResult {
		t.Fatalf("expected synthetic tool result for call_x, got %+v", tool)
	}
	if want := "[Note: new invocation]\n\nhow to pull a branch I created?"; out[3].Role != "user" || out[3].Content != want {
		t.Errorf("user message = %+v, want content %q", out[3], want)
	}
}

func TestAnthropicToOpenAIMessages_ToolInputNormalized(t *testing.T) {
	out, err := anthropicToOpenAIMessages("", []json.RawMessage{
		raw(`{"role":"assistant","content":[{"type":"tool_use","id":"a","name":"x","input":null},{"type":"tool_use","id":"b","name":"y","input":[1]}]}`),
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range out[0].ToolCalls {
		if tc.Function.Arguments != "{}" {
			t.Errorf("tool_call %s arguments = %q, want {}", tc.ID, tc.Function.Arguments)
		}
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
	var head message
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

	out := repairToolPairing(msgs)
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
	out := repairToolPairing(msgs)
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
	out := repairToolPairing(msgs)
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
	out := repairToolPairing(msgs)
	if len(out) != len(msgs) {
		t.Fatalf("well-formed history changed length: %d -> %d", len(msgs), len(out))
	}
	for i := range msgs {
		if string(out[i]) != string(msgs[i]) {
			t.Errorf("message %d mutated:\n  in:  %s\n  out: %s", i, msgs[i], out[i])
		}
	}
}

// A tool_result whose tool_use is gone (Atuin trimmed the history) must not be
// forwarded as a tool_result — both wires reject it — but its content is kept.
func TestRepairToolPairing_OrphanToolResult(t *testing.T) {
	msgs := []json.RawMessage{
		raw(`{"role":"user","content":[{"type":"tool_result","tool_use_id":"gone","content":"old output"}]}`),
		raw(`{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"x","input":{}}]}`),
		raw(`{"role":"user","content":[{"type":"tool_result","tool_use_id":"other","content":"?"},{"type":"tool_result","tool_use_id":"t1","content":"fine"}]}`),
	}
	out := repairToolPairing(msgs)
	if len(out) != 3 {
		t.Fatalf("want 3 messages, got %d: %s", len(out), out)
	}
	for i, id := range map[int]string{0: "gone", 2: "other"} {
		if answersTool(t, out[i], id) {
			t.Errorf("message %d still answers orphan %q: %s", i, id, out[i])
		}
	}
	if !answersTool(t, out[2], "t1") {
		t.Errorf("real result dropped: %s", out[2])
	}
	var head struct {
		Content []anthropicBlock `json:"content"`
	}
	if err := json.Unmarshal(out[0], &head); err != nil {
		t.Fatal(err)
	}
	if len(head.Content) != 1 || head.Content[0].Type != "text" || head.Content[0].Text != "[tool result]\nold output" {
		t.Errorf("orphan content not kept as text: %s", out[0])
	}
	if string(out[1]) != string(msgs[1]) {
		t.Errorf("untouched message mutated: %s", out[1])
	}
}

// Atuin emits one user message per tool result and may commit trailing
// assistant text before the results land. Both shapes must come out with the
// results directly answering the (merged) assistant call, byte-for-byte where
// nothing needs to change.
func TestRepairToolPairing_AtuinSplitResults(t *testing.T) {
	msgs := []json.RawMessage{
		raw(`{"role":"user","content":"go"}`),
		raw(`{"role":"assistant","content":[{"type":"tool_use","id":"a","name":"x","input":{}},{"type":"tool_use","id":"b","name":"y","input":{}}]}`),
		raw(`{"role":"assistant","content":"trailing text"}`),
		raw(`{"role":"user","content":[{"type":"tool_result","tool_use_id":"b","content":"B"}]}`),
		raw(`{"role":"user","content":[{"type":"tool_result","tool_use_id":"a","content":"A"}]}`),
	}
	out := repairToolPairing(msgs)
	if len(out) != 4 {
		t.Fatalf("want 4 messages, got %d: %s", len(out), out)
	}
	var head struct {
		Content []anthropicBlock `json:"content"`
	}
	if err := json.Unmarshal(out[1], &head); err != nil {
		t.Fatal(err)
	}
	if len(head.Content) != 3 || head.Content[2].Type != "text" || head.Content[2].Text != "trailing text" {
		t.Errorf("assistant run not merged: %s", out[1])
	}
	if string(out[2]) != string(msgs[3]) || string(out[3]) != string(msgs[4]) {
		t.Errorf("split results mutated: %s", out[2:])
	}

	oai, err := anthropicToOpenAIMessages("", out)
	if err != nil {
		t.Fatal(err)
	}
	if len(oai) != 4 || oai[1].Content != "trailing text" || len(oai[1].ToolCalls) != 2 || oai[2].Role != "tool" || oai[3].Role != "tool" {
		t.Errorf("OpenAI translation wrong: %+v", oai)
	}
}

// A trailing assistant message (Atuin re-posting after tool results landed
// before the trailing text) is a prefill and must not end in whitespace.
// Atuin never answers suggest_command; the repair must not tell the model its
// suggestion failed.
func TestRepairToolPairing_SuggestCommand(t *testing.T) {
	out := repairToolPairing([]json.RawMessage{
		raw(`{"role":"user","content":"list files"}`),
		raw(`{"role":"assistant","content":[{"type":"tool_use","id":"s1","name":"suggest_command","input":{"command":"ls","danger":"low"}}]}`),
		raw(`{"role":"user","content":"thanks, now sort by size"}`),
	})
	var head message
	if err := json.Unmarshal(out[2], &head); err != nil {
		t.Fatal(err)
	}
	blocks, _ := blockArray(head.Content)
	if len(blocks) != 2 {
		t.Fatalf("want [tool_result text], got %s", out[2])
	}
	var b anthropicBlock
	if err := json.Unmarshal(blocks[0], &b); err != nil || b.ToolUseID != "s1" || toolResultContent(b) != suggestedToolResult {
		t.Errorf("suggest_command result = %s, want %q", blocks[0], suggestedToolResult)
	}
}

func TestRepairToolPairing_TrailingAssistantTrimmed(t *testing.T) {
	for _, tc := range []struct{ in, want string }{
		{`{"role":"assistant","content":"done\n\n"}`, `{"content":"done","role":"assistant"}`},
		{`{"role":"assistant","content":[{"type":"text","text":"done "}]}`, `{"content":[{"text":"done","type":"text"}],"role":"assistant"}`},
		{`{"role":"assistant","content":"done"}`, `{"role":"assistant","content":"done"}`},
		{`{"role":"assistant","content":[{"type":"text","text":"a"},{"type":"text","text":" \n"}]}`, `{"content":[{"type":"text","text":"a"}],"role":"assistant"}`},
		{`{"role":"assistant","content":" \n"}`, ""},
		{`{"role":"assistant","content":[{"type":"text","text":" "}]}`, ""},
	} {
		out := repairToolPairing([]json.RawMessage{raw(`{"role":"user","content":"hi"}`), raw(tc.in)})
		if tc.want == "" {
			if len(out) != 1 {
				t.Errorf("whitespace-only trailing assistant %s kept: %s", tc.in, out[len(out)-1])
			}
			continue
		}
		if got := string(out[1]); got != tc.want {
			t.Errorf("trailing assistant %s -> %s, want %s", tc.in, got, tc.want)
		}
	}
}
