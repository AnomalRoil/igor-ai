package daemon

import (
	"bytes"
	"encoding/json"
	"net/http/httptest"
	"testing"
)

// recordedFrame is a parsed Atuin SSE frame captured during a test.
type recordedFrame struct {
	Event string
	Data  map[string]any
}

// newCaptureWriter returns a frameWriter writing into a recorder, plus a
// function that parses everything written so far back into frames.
func newCaptureWriter(t *testing.T) (*frameWriter, func() []recordedFrame) {
	t.Helper()
	rec := httptest.NewRecorder()
	fw, err := newFrameWriter(rec, "test-session")
	if err != nil {
		t.Fatalf("newFrameWriter: %v", err)
	}
	read := func() []recordedFrame {
		return parseFrames(t, rec.Body.Bytes())
	}
	return fw, read
}

func parseFrames(t *testing.T, body []byte) []recordedFrame {
	t.Helper()
	var frames []recordedFrame
	err := scanSSE(bytes.NewReader(body), func(ev sseEvent) error {
		f := recordedFrame{Event: ev.Event}
		if ev.Data != "" {
			if err := json.Unmarshal([]byte(ev.Data), &f.Data); err != nil {
				t.Fatalf("frame data not JSON (%q): %v", ev.Data, err)
			}
		}
		frames = append(frames, f)
		return nil
	})
	if err != nil {
		t.Fatalf("scanSSE: %v", err)
	}
	return frames
}

// framesByEvent returns all frames of a given event type.
func framesByEvent(frames []recordedFrame, event string) []recordedFrame {
	var out []recordedFrame
	for _, f := range frames {
		if f.Event == event {
			out = append(out, f)
		}
	}
	return out
}

// joinText concatenates the content of all text frames.
func joinText(frames []recordedFrame) string {
	var s string
	for _, f := range framesByEvent(frames, "text") {
		if c, ok := f.Data["content"].(string); ok {
			s += c
		}
	}
	return s
}
