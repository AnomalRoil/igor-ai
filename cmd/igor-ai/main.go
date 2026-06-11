// Command igor-ai is a thin daemon that lets Atuin AI talk to the exe.dev LLM
// gateway, or directly to the Anthropic or OpenAI APIs.
//
// Atuin AI speaks a custom "hub" SSE protocol on POST /api/cli/chat. igor-ai
// terminates that protocol, translates a single assistant turn to the
// configured upstream (Anthropic Messages API or OpenAI Chat Completions), and
// streams the result back as Atuin frames. Atuin runs the tool/agent loop
// client-side, so igor-ai stays stateless per request.
//
// Point Atuin at it by setting, in ~/.config/atuin/config.toml:
//
//	[ai]
//	endpoint = "http://127.0.0.1:8788"
//	api_token = "local"   # any non-empty value; bypasses Atuin Hub login
//
// Configure igor-ai either via an [ai.igor] table in Atuin's own config.toml
// (Atuin ignores unknown keys, so one file holds everything) or via environment
// variables, which take precedence. See internal/daemon/config.go and README.md.
//
//	IGOR_BACKEND   gateway | gateway-openai | anthropic | openai | ollama  (default gateway)
//	IGOR_MODEL     model id override
//	IGOR_API_KEY   key for the anthropic/openai backends
//	IGOR_LISTEN    bind address (default: derived from [ai].endpoint, else 127.0.0.1:8788)
package main

import (
	"log"

	"github.com/AnomalRoil/igor-ai/internal/daemon"
)

func main() {
	cfg, err := daemon.LoadConfig()
	if err != nil {
		log.Fatalf("igor-ai: %v", err)
	}
	if err := daemon.NewServer(cfg).Run(); err != nil {
		log.Fatalf("igor-ai: %v", err)
	}
}
