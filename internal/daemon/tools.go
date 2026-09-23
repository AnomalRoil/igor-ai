package daemon

import "encoding/json"

// tool is a provider-neutral tool definition. Anthropic and OpenAI providers
// each render it into their own wire format.
type tool struct {
	Name        string
	Description string
	// Schema is a JSON Schema object describing the tool input. The property
	// names MUST match exactly what the Atuin CLI parses in
	// crates/atuin-ai/src/tools/mod.rs (the various TryFrom impls), otherwise
	// the client rejects the tool call.
	Schema map[string]any
}

// capabilityTools maps an Atuin capability string to the tool(s) it unlocks.
//
// Capability names come from crates/atuin-ai/src/context.rs and the tool names
// come from crates/atuin-ai/src/tools/descriptor.rs (canonical_names).
//
// "client_invocations" unlocks suggest_command, which the client handles
// itself: it shows the command for the user to run and ends the turn.
func toolsForCapabilities(caps []string, skills []skillSummary) []tool {
	var out []tool
	seen := map[string]bool{}
	add := func(t tool) {
		if seen[t.Name] {
			return
		}
		seen[t.Name] = true
		out = append(out, t)
	}
	for _, c := range caps {
		switch c {
		case "client_invocations":
			add(suggestCommandTool)
		case "client_v1_read_file":
			add(readFileTool)
		case "client_v1_edit_file":
			add(editFileTool)
		case "client_v1_write_file":
			add(writeFileTool)
		case "client_v1_execute_shell_command":
			add(shellTool)
		case "client_v1_atuin_history":
			add(atuinHistoryTool)
		case "client_v1_atuin_output":
			add(atuinOutputTool)
		case "client_v1_load_skill":
			// Only expose load_skill when there are skills to load, so the model
			// doesn't call it into the void.
			if len(skills) > 0 {
				add(loadSkillTool)
			}
		}
	}
	return out
}

func strSchema(desc string) map[string]any {
	return map[string]any{"type": "string", "description": desc}
}

var readFileTool = tool{
	Name:        "read_file",
	Description: "Read the contents of a file on the user's machine. Returns the file with line numbers. Use offset/limit to page through large files.",
	Schema: map[string]any{
		"type": "object",
		"properties": map[string]any{
			"file_path": strSchema("Absolute or relative path to the file to read."),
			"offset":    map[string]any{"type": "integer", "description": "0-based line number to start reading from."},
			"limit":     map[string]any{"type": "integer", "description": "Maximum number of lines to read (default 100, max 1000)."},
		},
		"required": []string{"file_path"},
	},
}

var editFileTool = tool{
	Name:        "edit_file",
	Description: "Replace an exact string in an existing file. old_string must match the file contents exactly (including whitespace) and be unique unless replace_all is set.",
	Schema: map[string]any{
		"type": "object",
		"properties": map[string]any{
			"file_path":   strSchema("Path to the file to edit."),
			"old_string":  strSchema("The exact text to replace."),
			"new_string":  strSchema("The replacement text."),
			"replace_all": map[string]any{"type": "boolean", "description": "Replace all occurrences instead of requiring a unique match."},
		},
		"required": []string{"file_path", "old_string", "new_string"},
	},
}

var writeFileTool = tool{
	Name:        "write_file",
	Description: "Write content to a file, creating it if needed. Set overwrite to replace an existing file.",
	Schema: map[string]any{
		"type": "object",
		"properties": map[string]any{
			"file_path": strSchema("Path to the file to write."),
			"content":   strSchema("The full file contents to write."),
			"overwrite": map[string]any{"type": "boolean", "description": "Allow overwriting an existing file."},
		},
		"required": []string{"file_path", "content"},
	},
}

var shellTool = tool{
	Name:        "execute_shell_command",
	Description: "Execute a shell command on the user's machine and return its output. Prefer non-interactive, non-destructive commands. The user may be asked to approve the command.",
	Schema: map[string]any{
		"type": "object",
		"properties": map[string]any{
			"command":     strSchema("The shell command to run."),
			"dir":         strSchema("Working directory to run the command in."),
			"shell":       strSchema("Shell to use (e.g. bash, zsh, fish)."),
			"timeout":     map[string]any{"type": "integer", "description": "Timeout in seconds."},
			"description": strSchema("A short human-readable description of what the command does."),
		},
		"required": []string{"command"},
	},
}

var suggestCommandTool = tool{
	Name:        "suggest_command",
	Description: "Suggest one shell command for the user to run. The user sees it and can run or edit it; this ends your turn and returns no result. Prefer it over execute_shell_command when the user asks how to do something.",
	Schema: map[string]any{
		"type": "object",
		"properties": map[string]any{
			"command":          strSchema("The complete command to suggest."),
			"danger":           levelSchema("How risky running the command is."),
			"danger_notes":     strSchema("Why the command is risky, if it is."),
			"confidence":       levelSchema("How confident you are that the command does what the user asked."),
			"confidence_notes": strSchema("What you are unsure about, if anything."),
		},
		"required": []string{"command", "danger"},
	},
}

func levelSchema(desc string) map[string]any {
	return map[string]any{"type": "string", "enum": []string{"low", "medium", "high"}, "description": desc}
}

var atuinHistoryTool = tool{
	Name:        "atuin_history",
	Description: "Search the user's Atuin shell-history database for past commands. Useful to recall how the user previously did something.",
	Schema: map[string]any{
		"type": "object",
		"properties": map[string]any{
			"query": strSchema("Search query to match against past commands."),
			"filter_modes": map[string]any{
				"type":        "array",
				"items":       map[string]any{"type": "string", "enum": []string{"global", "host", "session", "directory", "workspace"}},
				"description": "Optional filter modes; omit to search globally.",
			},
			"limit":       map[string]any{"type": "integer", "description": "Maximum number of results (1-50, default 10)."},
			"only_failed": map[string]any{"type": "boolean", "description": "Only return commands that exited non-zero."},
			"authors": map[string]any{
				"type":        "array",
				"items":       map[string]any{"type": "string"},
				"description": `Optional author filter: "$all-user" (humans), "$all-agent" (AI agents), or literal author names.`,
			},
		},
		"required": []string{"query"},
	},
}

var atuinOutputTool = tool{
	Name:        "atuin_output",
	Description: "Fetch the captured output of a previously recorded command by its history id.",
	Schema: map[string]any{
		"type": "object",
		"properties": map[string]any{
			"history_id": strSchema("The history id of the command whose output to fetch."),
			"ranges": map[string]any{
				"type": "array",
				"items": map[string]any{
					"type":     "array",
					"items":    map[string]any{"type": "integer"},
					"minItems": 2,
					"maxItems": 2,
				},
				"description": "Optional [start, end] line ranges, both ends inclusive; negative indices count from the end (-1 is the last line), e.g. [[0, 19], [-10, -1]].",
			},
		},
		"required": []string{"history_id"},
	},
}

var loadSkillTool = tool{
	Name:        "load_skill",
	Description: "Load a named skill to bring its full instructions into context. Only load a skill when its description matches the user's request.",
	Schema: map[string]any{
		"type": "object",
		"properties": map[string]any{
			"name": strSchema("The exact name of the skill to load."),
		},
		"required": []string{"name"},
	},
}

// schemaJSON renders a tool's schema as compact JSON (used when building
// provider request bodies in tests and providers).
func (t tool) schemaJSON() json.RawMessage {
	b, _ := json.Marshal(t.Schema)
	return b
}
