package daemon

import (
	"strings"
	"testing"
)

const anthropicTextAndTool = `event: message_start
data: {"type":"message_start","message":{"id":"m1"}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"index":0,"delta":{"type":"text_delta","text":"Let me "}}

event: content_block_delta
data: {"index":0,"delta":{"type":"text_delta","text":"check."}}

event: content_block_stop
data: {"index":0}

event: content_block_start
data: {"index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"execute_shell_command"}}

event: content_block_delta
data: {"index":1,"delta":{"type":"input_json_delta","partial_json":"{\"command\":"}}

event: content_block_delta
data: {"index":1,"delta":{"type":"input_json_delta","partial_json":"\"ls -la\"}"}}

event: content_block_stop
data: {"index":1}

event: message_delta
data: {"delta":{"stop_reason":"tool_use"}}

event: message_stop
data: {"type":"message_stop"}

`

func TestParseAnthropicStream(t *testing.T) {
	fw, read := newCaptureWriter(t)
	if err := parseAnthropicStream(strings.NewReader(anthropicTextAndTool), fw); err != nil {
		t.Fatal(err)
	}
	frames := read()

	if got := joinText(frames); got != "Let me check." {
		t.Errorf("text = %q, want %q", got, "Let me check.")
	}

	tc := framesByEvent(frames, "tool_call")
	if len(tc) != 1 {
		t.Fatalf("want 1 tool_call, got %d (%+v)", len(tc), frames)
	}
	if tc[0].Data["id"] != "toolu_1" || tc[0].Data["name"] != "execute_shell_command" {
		t.Errorf("tool_call meta wrong: %+v", tc[0].Data)
	}
	input, _ := tc[0].Data["input"].(map[string]any)
	if input["command"] != "ls -la" {
		t.Errorf("tool_call input wrong: %+v", input)
	}
}

func TestParseAnthropicStream_EmptyToolInput(t *testing.T) {
	stream := `event: content_block_start
data: {"index":0,"content_block":{"type":"tool_use","id":"t","name":"atuin_history"}}

event: content_block_stop
data: {"index":0}

event: message_stop
data: {}

`
	fw, read := newCaptureWriter(t)
	if err := parseAnthropicStream(strings.NewReader(stream), fw); err != nil {
		t.Fatal(err)
	}
	tc := framesByEvent(read(), "tool_call")
	if len(tc) != 1 {
		t.Fatalf("want 1 tool_call, got %d", len(tc))
	}
	input, ok := tc[0].Data["input"].(map[string]any)
	if !ok || len(input) != 0 {
		t.Errorf("empty tool input should be {}: %+v", tc[0].Data["input"])
	}
}

func TestParseAnthropicStream_Error(t *testing.T) {
	stream := `event: error
data: {"type":"error","error":{"type":"overloaded_error","message":"too busy"}}

`
	fw, read := newCaptureWriter(t)
	if err := parseAnthropicStream(strings.NewReader(stream), fw); err != nil {
		t.Fatal(err)
	}
	errs := framesByEvent(read(), "error")
	if len(errs) != 1 || errs[0].Data["message"] != "too busy" {
		t.Fatalf("error frame wrong: %+v", errs)
	}
}

const openAITextAndTool = `data: {"choices":[{"delta":{"role":"assistant","content":"Let me "},"finish_reason":null}]}

data: {"choices":[{"delta":{"content":"check."},"finish_reason":null}]}

data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"execute_shell_command","arguments":""}}]},"finish_reason":null}]}

data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"command\":\"ls -la\"}"}}]},"finish_reason":null}]}

data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}

data: [DONE]

`

func TestParseOpenAIStream(t *testing.T) {
	fw, read := newCaptureWriter(t)
	if err := parseOpenAIStream(strings.NewReader(openAITextAndTool), fw, nil); err != nil {
		t.Fatal(err)
	}
	frames := read()

	if got := joinText(frames); got != "Let me check." {
		t.Errorf("text = %q, want %q", got, "Let me check.")
	}
	tc := framesByEvent(frames, "tool_call")
	if len(tc) != 1 {
		t.Fatalf("want 1 tool_call, got %d (%+v)", len(tc), frames)
	}
	if tc[0].Data["id"] != "call_1" || tc[0].Data["name"] != "execute_shell_command" {
		t.Errorf("tool_call meta wrong: %+v", tc[0].Data)
	}
	input, _ := tc[0].Data["input"].(map[string]any)
	if input["command"] != "ls -la" {
		t.Errorf("tool_call input wrong: %+v", input)
	}
}

func TestParseOpenAIStream_MultipleToolCalls(t *testing.T) {
	stream := `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c0","type":"function","function":{"name":"read_file","arguments":"{\"file_path\":\"a\"}"}}]}}]}

data: {"choices":[{"delta":{"tool_calls":[{"index":1,"id":"c1","type":"function","function":{"name":"read_file","arguments":"{\"file_path\":\"b\"}"}}]}}]}

data: [DONE]

`
	fw, read := newCaptureWriter(t)
	if err := parseOpenAIStream(strings.NewReader(stream), fw, nil); err != nil {
		t.Fatal(err)
	}
	tc := framesByEvent(read(), "tool_call")
	if len(tc) != 2 {
		t.Fatalf("want 2 tool_calls, got %d", len(tc))
	}
	if tc[0].Data["id"] != "c0" || tc[1].Data["id"] != "c1" {
		t.Errorf("tool call order/ids wrong: %+v", tc)
	}
}

// TestParseOpenAIStream_TextEncodedToolCall reproduces the Ollama/qwen2.5-coder
// failure: the model streams a tool call as plain-text JSON content with an
// empty tool_calls field. igor-ai must recover it as a real tool_call rather
// than forwarding it as the assistant's answer.
func TestParseOpenAIStream_TextEncodedToolCall(t *testing.T) {
	stream := `data: {"choices":[{"delta":{"role":"assistant","content":"{\"name\": \"execute_shell_command\", \"arguments\": {\"command\": \"docker ps -a\"}}"},"finish_reason":null}]}

data: {"choices":[{"delta":{},"finish_reason":"stop"}]}

data: [DONE]

`
	fw, read := newCaptureWriter(t)
	known := map[string]bool{"execute_shell_command": true}
	if err := parseOpenAIStream(strings.NewReader(stream), fw, known); err != nil {
		t.Fatal(err)
	}
	frames := read()
	if got := joinText(frames); got != "" {
		t.Errorf("text-encoded tool call leaked as text: %q", got)
	}
	tc := framesByEvent(frames, "tool_call")
	if len(tc) != 1 {
		t.Fatalf("want 1 recovered tool_call, got %d (%+v)", len(tc), frames)
	}
	if tc[0].Data["name"] != "execute_shell_command" {
		t.Errorf("recovered tool name wrong: %+v", tc[0].Data)
	}
	input, _ := tc[0].Data["input"].(map[string]any)
	if input["command"] != "docker ps -a" {
		t.Errorf("recovered tool input wrong: %+v", input)
	}
}

// TestParseOpenAIStream_JSONAnswerNotMisread ensures a genuine JSON answer whose
// "name" is not an offered tool is passed through as text, never as a call.
func TestParseOpenAIStream_JSONAnswerNotMisread(t *testing.T) {
	stream := `data: {"choices":[{"delta":{"content":"{\"name\": \"docker\", \"note\": \"a container runtime\"}"},"finish_reason":null}]}

data: [DONE]

`
	fw, read := newCaptureWriter(t)
	known := map[string]bool{"execute_shell_command": true}
	if err := parseOpenAIStream(strings.NewReader(stream), fw, known); err != nil {
		t.Fatal(err)
	}
	frames := read()
	if len(framesByEvent(frames, "tool_call")) != 0 {
		t.Fatalf("JSON answer must not become a tool_call: %+v", frames)
	}
	if joinText(frames) != `{"name": "docker", "note": "a container runtime"}` {
		t.Errorf("JSON answer should pass through verbatim: %q", joinText(frames))
	}
}
