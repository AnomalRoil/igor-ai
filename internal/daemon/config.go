package daemon

import (
	"fmt"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/BurntSushi/toml"
)

// wire identifies the upstream API dialect.
type wire string

const (
	wireAnthropic wire = "anthropic"
	wireOpenAI    wire = "openai"
)

// Config is the full daemon configuration.
type Config struct {
	// Listen is the address the daemon binds, e.g. "127.0.0.1:8788".
	Listen string

	// Wire is the upstream dialect ("anthropic" or "openai").
	Wire wire
	// BaseURL is the upstream base (no trailing slash, no /v1 suffix), e.g.
	// "http://169.254.169.254/gateway/llm/anthropic" or
	// "https://api.anthropic.com".
	BaseURL string
	// APIKey authenticates to the upstream. Empty for the exe.dev gateway,
	// which authenticates the VM transparently.
	APIKey string
	// Model is the default model id. A per-request `config.model` from Atuin
	// overrides it when set.
	Model string
	// MaxTokens caps the response length.
	MaxTokens int

	// IncomingToken, when set, requires the Atuin client to present it as a
	// bearer token. Empty disables the check (typical for a localhost daemon).
	IncomingToken string

	// Debug enables verbose logging: the full upstream request body and the
	// assembled assistant answer for each turn are logged at DEBUG level.
	Debug bool

	// AnthropicVersion is sent as the `anthropic-version` header.
	AnthropicVersion string

	// tokenParam is the JSON field name used to cap output length on the
	// OpenAI wire. Modern OpenAI wants "max_completion_tokens"; Ollama's
	// OpenAI-compatible endpoint reads "max_tokens". Empty defaults to
	// "max_completion_tokens".
	tokenParam string

	// idleTimeout overrides defaultIdleTimeout when non-zero.
	idleTimeout time.Duration
}

const (
	gatewayBase       = "http://169.254.169.254/gateway/llm"
	defaultListen     = "127.0.0.1:8788"
	defaultMaxTokens  = 16384
	anthropicAPI      = "https://api.anthropic.com"
	openaiAPI         = "https://api.openai.com"
	anthropicVersion  = "2023-06-01"
	defaultGwModel    = "claude-sonnet-4-6"
	defaultOAIModel   = "gpt-4o"
	defaultClaudeMdl  = "claude-sonnet-4-6"
	ollamaBaseDefault = "http://localhost:11434"
	defaultOllamaMdl  = "hf.co/google/gemma-4-12B-it-qat-q4_0-gguf:Q4_0"
)

// atuinConfig is the subset of Atuin's config.toml that igor reads. Atuin
// does not use `deny_unknown_fields`, so the nested `[ai.igor]` table is
// ignored by Atuin itself while letting users keep all configuration in one
// place.
type atuinConfig struct {
	AI struct {
		// Endpoint is Atuin's `[ai].endpoint` — the URL the CLI POSTs to. We
		// use it to derive igor-ai's listen address so the two can't drift.
		Endpoint string `toml:"endpoint"`
		// Igor is the igor-ai-specific `[ai.igor]` table.
		Igor igorSection `toml:"igor"`
	} `toml:"ai"`
}

// igorSection mirrors the env-var configuration, keyed for `[ai.igor]`.
type igorSection struct {
	Backend          string `toml:"backend"`
	Model            string `toml:"model"`
	Listen           string `toml:"listen"`
	APIKey           string `toml:"api_key"`
	BaseURL          string `toml:"base_url"`
	MaxTokens        *int   `toml:"max_tokens"`
	IncomingToken    string `toml:"incoming_token"`
	AnthropicVersion string `toml:"anthropic_version"`
	Debug            *bool  `toml:"debug"`
	IdleTimeout      string `toml:"idle_timeout"`
}

// LoadConfig builds a Config by merging, in increasing order of precedence:
//
//  1. backend preset defaults
//  2. Atuin's config.toml ([ai].endpoint and the [ai.igor] table)
//  3. environment variables (IGOR_*)
//
// Recognised backends: ollama (default), gateway, gateway-openai, anthropic,
// openai.
func LoadConfig() (*Config, error) {
	file, err := loadAtuinConfig()
	if err != nil {
		return nil, err
	}
	return buildConfig(file, osEnv{})
}

// env abstracts environment lookups so tests don't touch the process env.
type env interface{ get(string) string }

type osEnv struct{}

func (osEnv) get(k string) string { return os.Getenv(k) }

func buildConfig(file atuinConfig, e env) (*Config, error) {
	ig := file.AI.Igor

	// (1) backend: env > file > default.
	fileBackend := strings.ToLower(firstNonEmpty(ig.Backend, "ollama"))
	backend := strings.ToLower(firstNonEmpty(e.get("IGOR_BACKEND"), fileBackend))
	if backend != fileBackend {
		// These belong to the file's backend, not the one the env selected.
		ig.Model, ig.BaseURL, ig.APIKey = "", "", ""
	}

	c := &Config{
		MaxTokens:        defaultMaxTokens,
		AnthropicVersion: anthropicVersion,
	}

	switch backend {
	case "gateway":
		c.Wire = wireAnthropic
		c.BaseURL = gatewayBase + "/anthropic"
		c.Model = defaultGwModel
	case "gateway-openai":
		c.Wire = wireOpenAI
		c.BaseURL = gatewayBase + "/openai"
		c.Model = defaultOAIModel
		c.tokenParam = "max_completion_tokens"
	case "anthropic":
		c.Wire = wireAnthropic
		c.BaseURL = anthropicAPI
		c.Model = defaultClaudeMdl
	case "openai":
		c.Wire = wireOpenAI
		c.BaseURL = openaiAPI
		c.Model = defaultOAIModel
		c.tokenParam = "max_completion_tokens"
	case "ollama":
		// Local models via Ollama's OpenAI-compatible endpoint. No API key is
		// used, so there are no provider secrets to leak.
		c.Wire = wireOpenAI
		c.BaseURL = ollamaBase(e)
		c.Model = defaultOllamaMdl
		c.tokenParam = "max_tokens"
	default:
		return nil, fmt.Errorf("unknown backend %q (want gateway, gateway-openai, anthropic, openai, or ollama)", backend)
	}

	// Listen: default < endpoint-derived < file [ai.igor].listen < env.
	c.Listen = defaultListen
	if hp := hostPortFromEndpoint(file.AI.Endpoint); hp != "" {
		c.Listen = hp
	}

	// (2) file [ai.igor] overrides.
	c.Model = firstNonEmpty(ig.Model, c.Model)
	c.BaseURL = firstNonEmpty(ig.BaseURL, c.BaseURL)
	c.APIKey = firstNonEmpty(ig.APIKey, c.APIKey)
	c.Listen = firstNonEmpty(ig.Listen, c.Listen)
	c.IncomingToken = firstNonEmpty(ig.IncomingToken, c.IncomingToken)
	c.AnthropicVersion = firstNonEmpty(ig.AnthropicVersion, c.AnthropicVersion)
	if ig.Debug != nil {
		c.Debug = *ig.Debug
	}
	if ig.MaxTokens != nil {
		if *ig.MaxTokens <= 0 {
			return nil, fmt.Errorf("invalid [ai.igor] max_tokens %d", *ig.MaxTokens)
		}
		c.MaxTokens = *ig.MaxTokens
	}
	if ig.IdleTimeout != "" {
		d, err := parseIdleTimeout(ig.IdleTimeout)
		if err != nil {
			return nil, fmt.Errorf("invalid [ai.igor] idle_timeout: %w", err)
		}
		c.idleTimeout = d
	}

	// (3) environment overrides (highest precedence).
	c.BaseURL = firstNonEmpty(e.get("IGOR_BASE_URL"), c.BaseURL)
	c.Model = firstNonEmpty(e.get("IGOR_MODEL"), c.Model)
	c.Listen = firstNonEmpty(e.get("IGOR_LISTEN"), c.Listen)
	c.IncomingToken = firstNonEmpty(e.get("IGOR_INCOMING_TOKEN"), c.IncomingToken)
	c.AnthropicVersion = firstNonEmpty(e.get("IGOR_ANTHROPIC_VERSION"), c.AnthropicVersion)
	if v := e.get("IGOR_DEBUG"); v != "" {
		b, err := strconv.ParseBool(v)
		if err != nil {
			return nil, fmt.Errorf("invalid IGOR_DEBUG %q (want a boolean)", v)
		}
		c.Debug = b
	}
	if v := e.get("IGOR_MAX_TOKENS"); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n <= 0 {
			return nil, fmt.Errorf("invalid IGOR_MAX_TOKENS %q", v)
		}
		c.MaxTokens = n
	}
	if v := e.get("IGOR_IDLE_TIMEOUT"); v != "" {
		d, err := parseIdleTimeout(v)
		if err != nil {
			return nil, fmt.Errorf("invalid IGOR_IDLE_TIMEOUT: %w", err)
		}
		c.idleTimeout = d
	}

	// API key resolution: env IGOR_API_KEY > file api_key > provider-specific env.
	c.APIKey = firstNonEmpty(e.get("IGOR_API_KEY"), c.APIKey)
	if c.APIKey == "" {
		switch backend {
		case "anthropic":
			c.APIKey = e.get("ANTHROPIC_API_KEY")
		case "openai":
			c.APIKey = e.get("OPENAI_API_KEY")
		}
	}

	c.BaseURL = strings.TrimRight(c.BaseURL, "/")

	if (backend == "anthropic" || backend == "openai") && c.APIKey == "" {
		return nil, fmt.Errorf("backend %q requires an API key (set [ai.igor] api_key or IGOR_API_KEY)", backend)
	}

	return c, nil
}

func parseIdleTimeout(s string) (time.Duration, error) {
	d, err := time.ParseDuration(s)
	if err != nil {
		return 0, err
	}
	if d <= 0 {
		return 0, fmt.Errorf("%q must be positive", s)
	}
	return d, nil
}

// loadAtuinConfig locates and parses Atuin's config.toml. A missing file is not
// an error — igor-ai falls back to defaults and env vars. The lookup mirrors
// Atuin: $IGOR_ATUIN_CONFIG, then $ATUIN_CONFIG_DIR/config.toml, then
// $XDG_CONFIG_HOME/atuin/config.toml, then ~/.config/atuin/config.toml.
func loadAtuinConfig() (atuinConfig, error) {
	var cfg atuinConfig
	path := atuinConfigPath()
	if path == "" {
		return cfg, nil
	}
	data, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return cfg, nil
		}
		return cfg, fmt.Errorf("reading %s: %w", path, err)
	}
	if err := toml.Unmarshal(data, &cfg); err != nil {
		return cfg, fmt.Errorf("parsing %s: %w", path, err)
	}
	return cfg, nil
}

func atuinConfigPath() string {
	if p := os.Getenv("IGOR_ATUIN_CONFIG"); p != "" {
		return p
	}
	if d := os.Getenv("ATUIN_CONFIG_DIR"); d != "" {
		return filepath.Join(d, "config.toml")
	}
	if d := os.Getenv("XDG_CONFIG_HOME"); d != "" {
		return filepath.Join(d, "atuin", "config.toml")
	}
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		return ""
	}
	return filepath.Join(home, ".config", "atuin", "config.toml")
}

// ollamaBase resolves the Ollama base URL from OLLAMA_HOST the way Ollama's
// envconfig.ConnectableHost does, so igor talks to the same instance as the ollama CLI.
func ollamaBase(e env) string {
	s := strings.TrimSpace(e.get("OLLAMA_HOST"))
	if s == "" {
		return ollamaBaseDefault
	}
	defaultPort := "11434"
	scheme, hostport, ok := strings.Cut(s, "://")
	switch {
	case !ok:
		scheme, hostport = "http", s
		if s == "ollama.com" {
			scheme, hostport = "https", "ollama.com:443"
		}
	case scheme == "http":
		defaultPort = "80"
	case scheme == "https":
		defaultPort = "443"
	}
	hostport, path, _ := strings.Cut(hostport, "/")
	host, port, err := net.SplitHostPort(hostport)
	if err != nil {
		host, port = "127.0.0.1", defaultPort
		if ip := net.ParseIP(strings.Trim(hostport, "[]")); ip != nil {
			host = ip.String()
		} else if hostport != "" {
			host = hostport
		}
	}
	// Unspecified bind addresses aren't connectable everywhere (Windows), so
	// map them to loopback like Ollama's envconfig.ConnectableHost.
	if ip := net.ParseIP(host); ip != nil && ip.IsUnspecified() {
		host = "::1"
		if ip.To4() != nil {
			host = "127.0.0.1"
		}
	}
	if _, err := strconv.ParseUint(port, 10, 16); err != nil {
		port = defaultPort
	}
	u := url.URL{Scheme: scheme, Host: net.JoinHostPort(host, port), Path: path}
	return strings.TrimRight(u.String(), "/")
}

// hostPortFromEndpoint extracts a bind address (host:port) from a URL like
// "http://127.0.0.1:8788", using the scheme's default port when the URL has
// none, as the client does. Returns "" if it can't be parsed into a host.
func hostPortFromEndpoint(endpoint string) string {
	endpoint = strings.TrimSpace(endpoint)
	if endpoint == "" {
		return ""
	}
	u, err := url.Parse(endpoint)
	if err != nil || u.Hostname() == "" {
		return ""
	}
	port := u.Port()
	if port == "" {
		port = "80"
		if u.Scheme == "https" {
			port = "443"
		}
	}
	return net.JoinHostPort(u.Hostname(), port)
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if v != "" {
			return v
		}
	}
	return ""
}

// resolveModel picks the model for a request: a non-empty per-request override
// wins, otherwise the configured default.
func (c *Config) resolveModel(requested string) string {
	if strings.TrimSpace(requested) != "" {
		return strings.TrimSpace(requested)
	}
	return c.Model
}
