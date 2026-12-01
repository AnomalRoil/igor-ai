package main

import (
	"strings"
	"testing"
)

func TestRun(t *testing.T) {
	tests := []struct {
		name       string
		args       []string
		wantCode   int
		wantStdout string
		wantStderr string
	}{
		{name: "version", args: []string{"-version"}, wantCode: 0, wantStdout: "igor "},
		{name: "short help", args: []string{"-h"}, wantCode: 0, wantStderr: "IGOR_BACKEND"},
		{name: "long help", args: []string{"-help"}, wantCode: 0, wantStderr: "OLLAMA_HOST"},
		{name: "unknown flag", args: []string{"-bogus"}, wantCode: 2, wantStderr: "-bogus"},
		{name: "positional argument", args: []string{"serve"}, wantCode: 2, wantStderr: `"serve"`},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var stdout, stderr strings.Builder
			if got := run(tc.args, &stdout, &stderr); got != tc.wantCode {
				t.Errorf("run(%q) = %d, want %d (stderr: %s)", tc.args, got, tc.wantCode, stderr.String())
			}
			if !strings.Contains(stdout.String(), tc.wantStdout) {
				t.Errorf("run(%q) stdout = %q, want it to contain %q", tc.args, stdout.String(), tc.wantStdout)
			}
			if !strings.Contains(stderr.String(), tc.wantStderr) {
				t.Errorf("run(%q) stderr = %q, want it to contain %q", tc.args, stderr.String(), tc.wantStderr)
			}
		})
	}
}
