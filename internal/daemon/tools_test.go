package daemon

import "testing"

func toolNames(ts []tool) map[string]tool {
	m := map[string]tool{}
	for _, t := range ts {
		m[t.Name] = t
	}
	return m
}

func TestToolsForCapabilities_DefaultSet(t *testing.T) {
	// The capabilities Atuin advertises by default (see context.rs).
	caps := []string{
		"client_invocations",
		"client_v1_atuin_history",
		"client_v1_read_file",
		"client_v1_edit_file",
		"client_v1_write_file",
		"client_v1_execute_shell_command",
		"client_v1_load_skill",
	}
	got := toolNames(toolsForCapabilities(caps, nil))

	want := []string{
		"read_file", "edit_file", "write_file",
		"execute_shell_command", "atuin_history",
	}
	for _, name := range want {
		if _, ok := got[name]; !ok {
			t.Errorf("missing tool %q", name)
		}
	}
	// load_skill must NOT appear without skills.
	if _, ok := got["load_skill"]; ok {
		t.Errorf("load_skill exposed without skills")
	}
	// client_invocations is not a callable tool.
	if len(got) != len(want) {
		t.Errorf("unexpected tool count %d: %v", len(got), got)
	}
}

func TestToolsForCapabilities_LoadSkillNeedsSkills(t *testing.T) {
	caps := []string{"client_v1_load_skill"}
	if ts := toolsForCapabilities(caps, nil); len(ts) != 0 {
		t.Fatalf("expected no tools, got %v", ts)
	}
	skills := []skillSummary{{Name: "git", Description: "git helper"}}
	ts := toolsForCapabilities(caps, skills)
	if _, ok := toolNames(ts)["load_skill"]; !ok {
		t.Fatalf("load_skill missing when skills present: %v", ts)
	}
}

// TestToolSchemasMatchAtuinFields locks the tool input field names to exactly
// what the Atuin CLI parses in crates/atuin-ai/src/tools/mod.rs. If these drift,
// the client silently rejects tool calls, so this is a contract guard.
func TestToolSchemasMatchAtuinFields(t *testing.T) {
	cases := map[string]struct {
		props    []string
		required []string
	}{
		"read_file":             {props: []string{"file_path", "offset", "limit"}, required: []string{"file_path"}},
		"edit_file":             {props: []string{"file_path", "old_string", "new_string", "replace_all"}, required: []string{"file_path", "old_string", "new_string"}},
		"write_file":            {props: []string{"file_path", "content", "overwrite"}, required: []string{"file_path", "content"}},
		"execute_shell_command": {props: []string{"command", "dir", "shell", "timeout", "description"}, required: []string{"command"}},
		"atuin_history":         {props: []string{"query", "filter_modes", "limit"}, required: nil},
		"atuin_output":          {props: []string{"history_id", "ranges"}, required: []string{"history_id"}},
		"load_skill":            {props: []string{"name"}, required: []string{"name"}},
	}

	all := []tool{readFileTool, editFileTool, writeFileTool, shellTool, atuinHistoryTool, atuinOutputTool, loadSkillTool}
	byName := toolNames(all)

	for name, want := range cases {
		tl, ok := byName[name]
		if !ok {
			t.Errorf("tool %q not defined", name)
			continue
		}
		props, _ := tl.Schema["properties"].(map[string]any)
		for _, p := range want.props {
			if _, ok := props[p]; !ok {
				t.Errorf("tool %q missing property %q", name, p)
			}
		}
		if len(props) != len(want.props) {
			t.Errorf("tool %q has %d properties, want %d", name, len(props), len(want.props))
		}
		if want.required != nil {
			req, _ := tl.Schema["required"].([]string)
			if len(req) != len(want.required) {
				t.Errorf("tool %q required = %v, want %v", name, req, want.required)
			}
		}
	}
}
