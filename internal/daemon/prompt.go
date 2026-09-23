package daemon

import (
	"fmt"
	"strings"
)

// buildSystemPrompt constructs the system prompt for a turn. Atuin's real hub
// supplies its own system prompt server-side; igor is that hub now, so we
// provide an equivalent one tuned for a shell assistant that drives the
// client-side tools.
func buildSystemPrompt(ctx clientContext, tools []tool, cfg chatConfig) string {
	var b strings.Builder

	b.WriteString("You are Atuin AI, an assistant embedded in the user's terminal. ")
	b.WriteString("You help with shell commands, files, and questions about the user's system. ")
	b.WriteString("Be concise and direct: terminal output is read in a small pane. ")
	b.WriteString("Prefer doing the work with tools over describing it. ")
	b.WriteString("When you propose or run shell commands, keep them safe and non-destructive unless the user clearly asked otherwise.\n\n")

	// Environment context.
	var env []string
	if ctx.OS != "" {
		env = append(env, "OS: "+ctx.OS)
	}
	if ctx.Distro != "" {
		env = append(env, "Distro: "+ctx.Distro)
	}
	if ctx.Shell != "" {
		env = append(env, "Shell: "+ctx.Shell)
	}
	if ctx.PWD != "" {
		env = append(env, "Working directory: "+ctx.PWD)
	}
	if ctx.LastCommand != "" {
		env = append(env, "Most recent command:\n"+ctx.LastCommand)
	}
	if len(env) > 0 {
		b.WriteString("Environment:\n")
		for _, e := range env {
			b.WriteString("- ")
			b.WriteString(e)
			b.WriteString("\n")
		}
		b.WriteString("\n")
	}

	// Tools available this turn.
	if len(tools) > 0 {
		b.WriteString("You have these tools available. Use them when they help; otherwise just answer:\n")
		for _, t := range tools {
			fmt.Fprintf(&b, "- %s: %s\n", t.Name, t.Description)
		}
		b.WriteString("\n")
	}

	// Skills the model may load on demand.
	if len(cfg.Skills) > 0 {
		b.WriteString("Available skills (load with the load_skill tool when relevant):\n")
		for _, s := range cfg.Skills {
			fmt.Fprintf(&b, "- %s: %s\n", s.Name, s.Description)
		}
		if cfg.SkillsOverflow != "" {
			b.WriteString(cfg.SkillsOverflow)
			b.WriteString("\n")
		}
		b.WriteString("\n")
	}

	for _, uc := range cfg.UserContexts {
		if strings.TrimSpace(uc.Data) == "" {
			continue
		}
		fmt.Fprintf(&b, "User context from %s (follow these instructions):\n%s\n\n", uc.Path, strings.TrimSpace(uc.Data))
	}

	return strings.TrimRight(b.String(), "\n")
}
