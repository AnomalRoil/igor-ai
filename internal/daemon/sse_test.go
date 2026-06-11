package daemon

import (
	"strings"
	"testing"
)

func TestScanSSE_BasicEvents(t *testing.T) {
	in := "event: text\ndata: {\"content\":\"hi\"}\n\n" +
		"event: done\ndata: {\"session_id\":\"s1\"}\n\n"
	var got []sseEvent
	err := scanSSE(strings.NewReader(in), func(ev sseEvent) error {
		got = append(got, ev)
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 {
		t.Fatalf("want 2 events, got %d: %+v", len(got), got)
	}
	if got[0].Event != "text" || got[0].Data != `{"content":"hi"}` {
		t.Errorf("event 0 wrong: %+v", got[0])
	}
	if got[1].Event != "done" {
		t.Errorf("event 1 wrong: %+v", got[1])
	}
}

func TestScanSSE_MultilineDataAndComments(t *testing.T) {
	in := ": this is a comment\ndata: line1\ndata: line2\n\n"
	var got []sseEvent
	if err := scanSSE(strings.NewReader(in), func(ev sseEvent) error {
		got = append(got, ev)
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Data != "line1\nline2" {
		t.Fatalf("multiline data not joined: %+v", got)
	}
}

func TestScanSSE_NoTrailingBlankLine(t *testing.T) {
	in := "event: done\ndata: {}"
	var got []sseEvent
	if err := scanSSE(strings.NewReader(in), func(ev sseEvent) error {
		got = append(got, ev)
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Event != "done" {
		t.Fatalf("trailing event not flushed: %+v", got)
	}
}

func TestScanSSE_CRLF(t *testing.T) {
	in := "event: text\r\ndata: {\"content\":\"x\"}\r\n\r\n"
	var got []sseEvent
	if err := scanSSE(strings.NewReader(in), func(ev sseEvent) error {
		got = append(got, ev)
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Data != `{"content":"x"}` {
		t.Fatalf("CRLF not handled: %+v", got)
	}
}
