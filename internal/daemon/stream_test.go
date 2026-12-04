package daemon

import (
	"encoding/json"
	"errors"
	"io"
	"strings"
	"testing"
	"testing/iotest"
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
	err := parseAnthropicStream(strings.NewReader(stream), fw)
	if err == nil || !strings.Contains(err.Error(), "too busy") {
		t.Fatalf("parseAnthropicStream error = %v, want one containing %q", err, "too busy")
	}
	if frames := read(); len(frames) != 0 {
		t.Errorf("parser wrote terminal frames itself: %+v", frames)
	}
}

// A tool call cut off by max_tokens must not reach Atuin with broken input:
// the client would answer "Missing command" and the model would retry forever.
func TestParseAnthropicStream_MaxTokensMidToolCall(t *testing.T) {
	stream := `event: content_block_start
data: {"index":0,"content_block":{"type":"tool_use","id":"t","name":"write_file"}}

event: content_block_delta
data: {"index":0,"delta":{"type":"input_json_delta","partial_json":"{\"file_path\":\"a\",\"content\":\"lo"}}

event: content_block_stop
data: {"index":0}

event: message_delta
data: {"delta":{"stop_reason":"max_tokens"}}

event: message_stop
data: {}

`
	fw, read := newCaptureWriter(t)
	if err := parseAnthropicStream(strings.NewReader(stream), fw); !errors.Is(err, errTruncated) {
		t.Fatalf("parseAnthropicStream error = %v, want errTruncated", err)
	}
	if tc := framesByEvent(read(), "tool_call"); len(tc) != 0 {
		t.Errorf("truncated call was sent: %+v", tc)
	}
}

func TestParseAnthropicStream_Unterminated(t *testing.T) {
	stream := `event: content_block_delta
data: {"index":0,"delta":{"type":"text_delta","text":"Hel"}}

`
	fw, _ := newCaptureWriter(t)
	if err := parseAnthropicStream(strings.NewReader(stream), fw); !errors.Is(err, errUnterminated) {
		t.Fatalf("parseAnthropicStream error = %v, want errUnterminated", err)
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

// Ollama ignores parallel_tool_calls=false, so a second call in one turn is
// dropped before it reaches Atuin, which would run both concurrently and hang.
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
	if len(tc) != 1 || tc[0].Data["id"] != "c0" {
		t.Fatalf("want only the first tool_call, got %+v", tc)
	}
}

// TestParseOpenAIStream_TextEncodedToolCall reproduces the Ollama/qwen2.5-coder
// failure: the model streams a tool call as plain-text JSON content with an
// empty tool_calls field. igor must recover it as a real tool_call rather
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

// openAIFrames runs one OpenAI stream through the parser and returns the
// frames it produced.
func openAIFrames(t *testing.T, stream string, known ...string) []recordedFrame {
	t.Helper()
	tools := map[string]bool{}
	for _, k := range known {
		tools[k] = true
	}
	fw, read := newCaptureWriter(t)
	if err := parseOpenAIStream(strings.NewReader(stream), fw, tools); err != nil {
		t.Fatal(err)
	}
	return read()
}

func contentDeltas(parts ...string) string {
	var b strings.Builder
	for _, p := range parts {
		raw, _ := json.Marshal(p)
		b.WriteString(`data: {"choices":[{"delta":{"content":` + string(raw) + `}}]}` + "\n\n")
	}
	b.WriteString("data: [DONE]\n\n")
	return b.String()
}

// The fence opener may arrive split across deltas; the JSON inside must still
// be recovered as a call.
func TestParseOpenAIStream_FenceSplitAcrossDeltas(t *testing.T) {
	frames := openAIFrames(t, contentDeltas("``", "`json\n{\"name\":\"execute_shell_command\",", "\"arguments\":{\"command\":\"ls\"}}\n```"), "execute_shell_command")
	if got := joinText(frames); got != "" {
		t.Errorf("fenced tool call leaked as text: %q", got)
	}
	tc := framesByEvent(frames, "tool_call")
	if len(tc) != 1 || tc[0].Data["name"] != "execute_shell_command" {
		t.Fatalf("want 1 tool_call, got %+v", frames)
	}
}

// A shell-fenced answer is prose: it must stream per delta, not be held.
func TestParseOpenAIStream_ShellFenceStreams(t *testing.T) {
	frames := openAIFrames(t, contentDeltas("```", "sh\n", "sudo systemctl restart nginx\n", "```\nThen check."), "execute_shell_command")
	texts := framesByEvent(frames, "text")
	if len(texts) < 3 {
		t.Errorf("shell answer was held instead of streamed: %+v", texts)
	}
	if got := joinText(frames); got != "```sh\nsudo systemctl restart nginx\n```\nThen check." {
		t.Errorf("text = %q", got)
	}
}

// JSON that merely describes tools (extra keys, no arguments) is an answer,
// not a call, even when it names offered tools.
func TestParseOpenAIStream_ToolDescriptionNotMisread(t *testing.T) {
	for name, body := range map[string]string{
		"list":        `[{"name":"read_file","description":"reads"},{"name":"execute_shell_command","description":"runs"}]`,
		"noArguments": `{"name":"atuin_history"}`,
		"arrayArgs":   `{"name":"execute_shell_command","arguments":[1,2]}`,
	} {
		t.Run(name, func(t *testing.T) {
			frames := openAIFrames(t, contentDeltas(body), "read_file", "execute_shell_command", "atuin_history")
			if len(framesByEvent(frames, "tool_call")) != 0 {
				t.Fatalf("description became a tool_call: %+v", frames)
			}
			if joinText(frames) != body {
				t.Errorf("text = %q, want %q", joinText(frames), body)
			}
		})
	}
}

// Text ordering: text before calls, and a content echo of a structured call is
// dropped rather than shown.
func TestParseOpenAIStream_StructuredCallWithContent(t *testing.T) {
	structured := `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c0","function":{"name":"execute_shell_command","arguments":"{\"command\":\"ls\"}"}}]}}]}` + "\n\n"
	echo := `data: {"choices":[{"delta":{"content":"{\"name\":\"execute_shell_command\",\"arguments\":{\"command\":\"ls\"}}"}}]}` + "\n\n"
	prose := `data: {"choices":[{"delta":{"content":"{\"note\":\"listing\"}"}}]}` + "\n\n"

	frames := openAIFrames(t, echo+structured+"data: [DONE]\n\n", "execute_shell_command")
	if got := joinText(frames); got != "" {
		t.Errorf("echoed call shown as text: %q", got)
	}
	if len(framesByEvent(frames, "tool_call")) != 1 {
		t.Errorf("want 1 tool_call, got %+v", frames)
	}

	frames = openAIFrames(t, prose+structured+"data: [DONE]\n\n", "execute_shell_command")
	if len(frames) != 2 || frames[0].Event != "text" || frames[1].Event != "tool_call" {
		t.Errorf("want [text tool_call], got %+v", frames)
	}
}

// Tool input is always a JSON object on the wire, whatever the model sent.
func TestParseOpenAIStream_NonObjectArguments(t *testing.T) {
	for args, want := range map[string]int{`null`: 0, `[1,2]`: 0, `"{\"k\":1}"`: 1} {
		enc, _ := json.Marshal(args)
		stream := `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c0","function":{"name":"x","arguments":` + string(enc) + `}}]}}]}` + "\n\ndata: [DONE]\n\n"
		tc := framesByEvent(openAIFrames(t, stream), "tool_call")
		if len(tc) != 1 {
			t.Fatalf("%s: want 1 tool_call, got %+v", args, tc)
		}
		in, ok := tc[0].Data["input"].(map[string]any)
		if !ok || len(in) != want {
			t.Errorf("arguments %s: input = %+v, want object with %d keys", args, tc[0].Data["input"], want)
		}
	}
}

// A stream that dies before [DONE] still delivers whatever text was held.
func TestParseOpenAIStream_ErrorReleasesHeldText(t *testing.T) {
	partial := `data: {"choices":[{"delta":{"content":"{\"partial\": tr"}}]}` + "\n\n"
	fw, read := newCaptureWriter(t)
	err := parseOpenAIStream(io.MultiReader(strings.NewReader(partial), iotest.ErrReader(errors.New("boom"))), fw, nil)
	if err == nil {
		t.Fatal("want read error")
	}
	if got := joinText(read()); got != `{"partial": tr` {
		t.Errorf("held text lost on error: %q", got)
	}
}

func TestParseOpenAIStream_Termination(t *testing.T) {
	call := `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c0","function":{"name":"write_file","arguments":"{\"file_path\":\"a\",\"con"}}]}}]}` + "\n\n"
	for _, tc := range []struct {
		name   string
		stream string
		want   error
	}{
		{"lengthMidCall", call + `data: {"choices":[{"delta":{},"finish_reason":"length"}]}` + "\n\ndata: [DONE]\n\n", errTruncated},
		{"noDone", call, errUnterminated},
		{"finishWithoutDone", `data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}` + "\n\n", nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			fw, read := newCaptureWriter(t)
			if err := parseOpenAIStream(strings.NewReader(tc.stream), fw, nil); !errors.Is(err, tc.want) {
				t.Fatalf("parseOpenAIStream error = %v, want %v", err, tc.want)
			}
			if tc.want != nil && len(framesByEvent(read(), "tool_call")) != 0 {
				t.Error("tool_call sent despite error")
			}
		})
	}
}

func TestParseOpenAIStream_ChunkError(t *testing.T) {
	stream := `data: {"error":{"message":"model not found"}}` + "\n\n"
	fw, read := newCaptureWriter(t)
	err := parseOpenAIStream(strings.NewReader(stream), fw, nil)
	if err == nil || !strings.Contains(err.Error(), "model not found") {
		t.Fatalf("parseOpenAIStream error = %v, want upstream message", err)
	}
	if frames := read(); len(frames) != 0 {
		t.Errorf("parser wrote frames: %+v", frames)
	}
}

func TestParseOpenAIStream_MissingCallID(t *testing.T) {
	stream := `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"read_file","arguments":"{\"file_path\":\"a\"}"}}]}}]}` + "\n\ndata: [DONE]\n\n"
	tc := framesByEvent(openAIFrames(t, stream), "tool_call")
	if len(tc) != 1 {
		t.Fatalf("want 1 tool_call, got %+v", tc)
	}
	if id, _ := tc[0].Data["id"].(string); !strings.HasPrefix(id, "call_igor_") {
		t.Errorf("id = %q, want a generated call_igor_ id", id)
	}
}

// Servers that put every call at index 0 must not have their arguments
// concatenated into one invalid call.
func TestParseOpenAIStream_SharedIndex(t *testing.T) {
	stream := `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c0","function":{"name":"read_file","arguments":"{\"file_path\":\"a\"}"}}]}}]}` + "\n\n" +
		`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"read_file","arguments":"{\"file_path\":\"b\"}"}}]}}]}` + "\n\ndata: [DONE]\n\n"
	tc := framesByEvent(openAIFrames(t, stream), "tool_call")
	if len(tc) != 1 || tc[0].Data["id"] != "c0" {
		t.Fatalf("want only c0, got %+v", tc)
	}
	if in, _ := tc[0].Data["input"].(map[string]any); in["file_path"] != "a" {
		t.Errorf("input = %+v, want file_path a", tc[0].Data["input"])
	}
}

func TestParseOpenAIStream_WhitespaceOnly(t *testing.T) {
	frames := openAIFrames(t, contentDeltas("\n"))
	if got := joinText(frames); got != "\n" {
		t.Errorf("text = %q, want newline", got)
	}
}

func TestDecodeTextCall_NullArgumentsFallsBackToParameters(t *testing.T) {
	tc, ok := decodeTextCall(raw(`{"name":"execute_shell_command","arguments":null,"parameters":{"command":"ls"}}`))
	if !ok || string(tc.args) != `{"command":"ls"}` {
		t.Errorf("decodeTextCall = %+v, %v", tc, ok)
	}
}

func TestStripCodeFence(t *testing.T) {
	for in, want := range map[string]string{
		"```json\n{}\n```": "{}",
		"```{}```":         "{}",
		"```\n[]":          "[]",
		"{}":               "{}",
	} {
		if got := stripCodeFence(in); got != want {
			t.Errorf("stripCodeFence(%q) = %q, want %q", in, got, want)
		}
	}
}

// anthropicStream builds an Anthropic stream holding text, an optional
// tool_use, and the given stop reason.
func anthropicStream(text string, withCall bool, stopReason string) string {
	var b strings.Builder
	if text != "" {
		enc, _ := json.Marshal(text)
		b.WriteString(`event: content_block_delta` + "\n" + `data: {"index":0,"delta":{"type":"text_delta","text":` + string(enc) + `}}` + "\n\n")
	}
	if withCall {
		b.WriteString("event: content_block_start\n" + `data: {"index":1,"content_block":{"type":"tool_use","id":"t","name":"read_file"}}` + "\n\n")
		b.WriteString("event: content_block_delta\n" + `data: {"index":1,"delta":{"type":"input_json_delta","partial_json":"{}"}}` + "\n\n")
		b.WriteString("event: content_block_stop\n" + `data: {"index":1}` + "\n\n")
	}
	b.WriteString("event: message_delta\n" + `data: {"delta":{"stop_reason":"` + stopReason + `"}}` + "\n\n")
	b.WriteString("event: message_stop\ndata: {}\n\n")
	return b.String()
}

func TestParseAnthropicStream_StopReasons(t *testing.T) {
	for _, tc := range []struct {
		name      string
		stream    string
		wantText  string
		wantErr   error
		wantCalls int
	}{
		{"endTurn", anthropicStream("hi", false, "end_turn"), "hi", nil, 0},
		{"toolUse", anthropicStream("hi", true, "tool_use"), "hi", nil, 1},
		{"maxTokensText", anthropicStream("hi", false, "max_tokens"), "hi" + truncatedNotice, nil, 0},
		{"contextWindowText", anthropicStream("hi", false, "model_context_window_exceeded"), "hi" + contextWindowNotice, nil, 0},
		{"maxTokensCall", anthropicStream("hi", true, "max_tokens"), "hi", errTruncated, 0},
		{"contextWindowCall", anthropicStream("hi", true, "model_context_window_exceeded"), "hi", errContextWindow, 0},
		{"refusal", anthropicStream("I", false, "refusal"), "I", errRefused, 0},
		{"refusalCall", anthropicStream("", true, "refusal"), "", errRefused, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			fw, read := newCaptureWriter(t)
			if err := parseAnthropicStream(strings.NewReader(tc.stream), fw); !errors.Is(err, tc.wantErr) {
				t.Fatalf("parseAnthropicStream error = %v, want %v", err, tc.wantErr)
			}
			frames := read()
			if got := joinText(frames); got != tc.wantText {
				t.Errorf("parseAnthropicStream text = %q, want %q", got, tc.wantText)
			}
			if got := len(framesByEvent(frames, "tool_call")); got != tc.wantCalls {
				t.Errorf("parseAnthropicStream tool_calls = %d, want %d", got, tc.wantCalls)
			}
		})
	}
}

func TestParseOpenAIStream_FinishReasons(t *testing.T) {
	text := func(s string) string {
		enc, _ := json.Marshal(s)
		return `data: {"choices":[{"delta":{"content":` + string(enc) + `}}]}` + "\n\n"
	}
	call := `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c0","function":{"name":"read_file","arguments":"{}"}}]}}]}` + "\n\n"
	finish := func(reason string) string {
		return `data: {"choices":[{"delta":{},"finish_reason":"` + reason + `"}]}` + "\n\ndata: [DONE]\n\n"
	}
	for _, tc := range []struct {
		name      string
		stream    string
		wantText  string
		wantErr   error
		wantCalls int
	}{
		{"stop", text("hi") + finish("stop"), "hi", nil, 0},
		{"toolCalls", call + finish("tool_calls"), "", nil, 1},
		{"lengthText", text("hi") + finish("length"), "hi" + truncatedNotice, nil, 0},
		{"lengthCall", call + finish("length"), "", errTruncated, 0},
		{"lengthHeldJSON", text(`{"name":"read_file","argu`) + finish("length"), `{"name":"read_file","argu` + truncatedNotice, nil, 0},
		{"lengthHeldJSONWithCall", text(`{"a":`) + call + finish("length"), `{"a":`, errTruncated, 0},
		{"contentFilter", text("hi") + finish("content_filter"), "hi", errContentFilter, 0},
		{"contentFilterCall", call + finish("content_filter"), "", errContentFilter, 0},
		// Held text is not released: the filter stopped it for a reason.
		{"contentFilterHeld", text(`{"a":`) + finish("content_filter"), "", errContentFilter, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			fw, read := newCaptureWriter(t)
			err := parseOpenAIStream(strings.NewReader(tc.stream), fw, map[string]bool{"read_file": true})
			if !errors.Is(err, tc.wantErr) {
				t.Fatalf("parseOpenAIStream error = %v, want %v", err, tc.wantErr)
			}
			frames := read()
			if got := joinText(frames); got != tc.wantText {
				t.Errorf("parseOpenAIStream text = %q, want %q", got, tc.wantText)
			}
			if got := len(framesByEvent(frames, "tool_call")); got != tc.wantCalls {
				t.Errorf("parseOpenAIStream tool_calls = %d, want %d", got, tc.wantCalls)
			}
		})
	}
}
