// Command igor is a thin daemon that lets Atuin AI talk to a local Ollama
// instance (the default), the exe.dev LLM gateway, or directly to the Anthropic
// or OpenAI APIs.
//
// Atuin AI speaks a custom "hub" SSE protocol on POST /api/cli/chat. igor
// terminates that protocol, translates a single assistant turn to the
// configured upstream (Anthropic Messages API or OpenAI Chat Completions), and
// streams the result back as Atuin frames. Atuin runs the tool/agent loop
// client-side, so igor stays stateless per request.
//
// See README.md for client setup and configuration, or run igor -h.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"os"
	"os/signal"
	"syscall"

	"github.com/AnomalRoil/igor-ai/internal/daemon"
)

const usage = `Usage: igor [-version]

igor serves the Atuin AI protocol on the endpoint from Atuin's ai.toml and
translates each turn to Ollama, the exe.dev gateway, Anthropic or OpenAI.
Configure it in the [igor] table of ai.toml or with these environment
variables, which take precedence:

  IGOR_BACKEND            ollama | gateway | gateway-openai | anthropic | openai
  IGOR_MODEL              default model id
  IGOR_API_KEY            key for the anthropic and openai backends
  IGOR_BASE_URL           upstream base URL
  IGOR_LISTEN             bind address (default: from the endpoint, else 127.0.0.1:8788)
  IGOR_INCOMING_TOKEN     bearer token clients must send
  IGOR_MAX_TOKENS         output token limit
  IGOR_IDLE_TIMEOUT       upstream idle timeout, as a Go duration
  IGOR_ANTHROPIC_VERSION  anthropic-version header
  IGOR_DEBUG              true to log upstream requests and answers
  IGOR_ATUIN_CONFIG       path of the config file to read
  ANTHROPIC_API_KEY       fallback key for the anthropic backend
  OPENAI_API_KEY          fallback key for the openai backend
  OLLAMA_HOST             Ollama address for the ollama backend

Flags:
`

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

// run parses args and either prints help or the version, or serves until
// SIGINT or SIGTERM. It returns the process exit code.
func run(args []string, stdout, stderr io.Writer) int {
	flags := flag.NewFlagSet("igor", flag.ContinueOnError)
	flags.SetOutput(stderr)
	showVersion := flags.Bool("version", false, "print the version and exit")
	flags.Usage = func() {
		_, _ = io.WriteString(flags.Output(), usage)
		flags.PrintDefaults()
	}
	if err := flags.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if flags.NArg() > 0 {
		_, _ = fmt.Fprintf(stderr, "igor: unexpected argument %q\n", flags.Arg(0))
		flags.Usage()
		return 2
	}
	if *showVersion {
		_, _ = fmt.Fprintln(stdout, "igor", daemon.Version())
		return 0
	}

	cfg, err := daemon.LoadConfig()
	if err != nil {
		// Logging isn't configured yet; emit at the default level and exit.
		slog.Error("igor: failed to load config", "err", err)
		return 1
	}
	daemon.SetupLogging(cfg)
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	// Restore default signal handling once shutdown starts, so a second
	// Ctrl-C kills igor instead of waiting for open streams.
	context.AfterFunc(ctx, stop)
	if err := daemon.NewServer(cfg).Run(ctx); err != nil {
		slog.Error("igor: server stopped", "err", err)
		return 1
	}
	return 0
}
