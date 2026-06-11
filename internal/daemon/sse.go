package daemon

import (
	"bufio"
	"io"
	"strings"
)

// sseEvent is one parsed Server-Sent Event.
type sseEvent struct {
	Event string
	Data  string
}

// scanSSE reads SSE events from r and calls fn for each complete event.
// It handles multi-line `data:` fields (joined with "\n") per the SSE spec and
// terminates an event on a blank line. Lines beginning with ":" are comments.
//
// scanSSE returns when r is exhausted or fn returns a non-nil error.
func scanSSE(r io.Reader, fn func(sseEvent) error) error {
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 0, 64*1024), 16*1024*1024)

	var ev sseEvent
	var dataLines []string
	dispatch := func() error {
		if len(dataLines) == 0 && ev.Event == "" {
			return nil
		}
		ev.Data = strings.Join(dataLines, "\n")
		err := fn(ev)
		ev = sseEvent{}
		dataLines = nil
		return err
	}

	for scanner.Scan() {
		line := scanner.Text()
		// Strip a single trailing CR (in case of CRLF line endings).
		line = strings.TrimSuffix(line, "\r")
		switch {
		case line == "":
			if err := dispatch(); err != nil {
				return err
			}
		case strings.HasPrefix(line, ":"):
			// comment, ignore
		case strings.HasPrefix(line, "event:"):
			ev.Event = strings.TrimSpace(line[len("event:"):])
		case strings.HasPrefix(line, "data:"):
			d := line[len("data:"):]
			d = strings.TrimPrefix(d, " ")
			dataLines = append(dataLines, d)
		default:
			// Other fields (id:, retry:) are ignored.
		}
	}
	if err := scanner.Err(); err != nil {
		return err
	}
	// Flush a trailing event that wasn't followed by a blank line.
	return dispatch()
}
