package daemon

import (
	"errors"
	"fmt"
	"io/fs"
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
	// ConfigFile is the config file igor read, or "" when none was found.
	ConfigFile string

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

	// backend is the configured backend name, e.g. "ollama".
	backend string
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

// clientFile is the client config file igor reads, in either shape: the
// atuin-ai client's ai.toml (top-level endpoint, igor's own [igor] table) or a
// legacy Atuin <= v18.24 config.toml ([ai].endpoint and [ai.igor]). Neither
// client rejects unknown keys, so igor's table can live in the client's file.
type clientFile struct {
	Endpoint string      `toml:"endpoint"`
	Igor     igorSection `toml:"igor"`
	AI       *struct {
		Endpoint string      `toml:"endpoint"`
		Igor     igorSection `toml:"igor"`
	} `toml:"ai"`
}

// fileSettings is what igor takes from the config file, whichever its shape.
type fileSettings struct {
	path     string
	table    string // "[igor]" or "[ai.igor]", for error messages
	endpoint string
	igor     igorSection
}

// igorSection mirrors the env-var configuration.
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
//  2. the client config file: atuin-ai's ai.toml ([igor] table), else
//     Atuin's legacy config.toml ([ai.igor] table)
//  3. environment variables (IGOR_*)
//
// Recognised backends: ollama (default), gateway, gateway-openai, anthropic,
// openai. Config.ConfigFile names the file read, if any. When IGOR_BACKEND
// differs from the file's backend, the file's model, base_url and api_key are
// ignored; a file without backend keeps model and api_key and loses only
// base_url.
func LoadConfig() (*Config, error) {
	home, _ := os.UserHomeDir() // without a home, only env-based paths apply
	file, err := loadClientFile(osEnv{}, home)
	if err != nil {
		return nil, err
	}
	return buildConfig(file, osEnv{})
}

// env abstracts environment lookups so tests don't touch the process env.
type env interface{ get(string) string }

type osEnv struct{}

func (osEnv) get(k string) string { return os.Getenv(k) }

func buildConfig(file fileSettings, e env) (*Config, error) {
	ig := file.igor

	// (1) backend: env > file > default.
	fileBackend := strings.ToLower(firstNonEmpty(ig.Backend, "ollama"))
	backend := strings.ToLower(firstNonEmpty(e.get("IGOR_BACKEND"), fileBackend))
	var dropped string
	switch {
	case backend == fileBackend:
	case ig.Backend != "":
		// These belong to the file's backend, not the one the env selected.
		if ig.APIKey != "" {
			dropped = fmt.Sprintf("; the api_key in %s is for backend %q and was ignored", file.path, fileBackend)
		}
		ig.Model, ig.BaseURL, ig.APIKey = "", "", ""
	case ig.BaseURL != "":
		// A file without backend pairs base_url and api_key with no provider;
		// neither may follow the env to another provider's host.
		if ig.APIKey != "" {
			dropped = fmt.Sprintf("; the api_key in %s goes with its base_url and was ignored", file.path)
		}
		ig.BaseURL, ig.APIKey = "", ""
	}

	c := &Config{
		ConfigFile:       file.path,
		backend:          backend,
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

	// (2) file overrides.
	c.Model = firstNonEmpty(ig.Model, c.Model)
	c.BaseURL = firstNonEmpty(ig.BaseURL, c.BaseURL)
	c.APIKey = firstNonEmpty(ig.APIKey, c.APIKey)
	c.IncomingToken = firstNonEmpty(ig.IncomingToken, c.IncomingToken)
	c.AnthropicVersion = firstNonEmpty(ig.AnthropicVersion, c.AnthropicVersion)
	if ig.Debug != nil {
		c.Debug = *ig.Debug
	}
	if ig.MaxTokens != nil {
		if *ig.MaxTokens <= 0 {
			return nil, fmt.Errorf("invalid %s max_tokens %d in %s", file.table, *ig.MaxTokens, file.path)
		}
		c.MaxTokens = *ig.MaxTokens
	}
	if ig.IdleTimeout != "" {
		d, err := parseIdleTimeout(ig.IdleTimeout)
		if err != nil {
			return nil, fmt.Errorf("invalid %s idle_timeout in %s: %w", file.table, file.path, err)
		}
		c.idleTimeout = d
	}

	// (3) environment overrides (highest precedence).
	c.BaseURL = firstNonEmpty(e.get("IGOR_BASE_URL"), c.BaseURL)
	c.Model = firstNonEmpty(e.get("IGOR_MODEL"), c.Model)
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

	// Listen: explicit env or file value, else derived from the endpoint the
	// client posts to, so the two can't drift.
	c.Listen = firstNonEmpty(e.get("IGOR_LISTEN"), ig.Listen)
	if c.Listen == "" {
		hp, err := hostPortFromEndpoint(file.endpoint)
		if err != nil {
			return nil, fmt.Errorf("endpoint in %s: %w", file.path, err)
		}
		c.Listen = firstNonEmpty(hp, defaultListen)
	}
	loopback, err := isLoopbackListen(c.Listen)
	if err != nil {
		return nil, err
	}
	if !loopback && c.IncomingToken == "" {
		return nil, fmt.Errorf("listen address %q is not loopback: set incoming_token (or IGOR_INCOMING_TOKEN) so other hosts must authenticate", c.Listen)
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
		return nil, fmt.Errorf("backend %q requires an API key (set api_key in %s or IGOR_API_KEY)%s", backend, firstNonEmpty(file.table, "[igor]"), dropped)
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

// isLoopbackListen reports whether listen binds only loopback. An empty host
// (":8788") binds every interface.
func isLoopbackListen(listen string) (bool, error) {
	host, _, err := net.SplitHostPort(listen)
	if err != nil {
		return false, fmt.Errorf("invalid listen address %q: %w", listen, err)
	}
	return isLoopbackName(host), nil
}

// isLoopbackHost reports whether a Host header, with or without a port, names
// a loopback IP literal or localhost.
func isLoopbackHost(host string) bool {
	if h, _, err := net.SplitHostPort(host); err == nil {
		host = h
	} else {
		host = strings.TrimSuffix(strings.TrimPrefix(host, "["), "]")
	}
	return isLoopbackName(host)
}

func isLoopbackName(host string) bool {
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

// loadClientFile reads the first config file found: $IGOR_ATUIN_CONFIG, else
// atuin-ai's ai.toml, else Atuin's legacy config.toml. The files are never
// merged. A missing file is not an error: igor falls back to defaults and env.
func loadClientFile(e env, home string) (fileSettings, error) {
	path := e.get("IGOR_ATUIN_CONFIG")
	if path == "" {
		path = aiTOMLPath(e, home)
	}
	if path == "" {
		path = legacyConfigPath(e, home)
	}
	if path == "" {
		return fileSettings{}, nil
	}
	data, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return fileSettings{}, nil
	}
	if err != nil {
		return fileSettings{}, fmt.Errorf("reading %s: %w", path, err)
	}
	var raw clientFile
	if err := toml.Unmarshal(data, &raw); err != nil {
		return fileSettings{}, fmt.Errorf("parsing %s: %w", path, err)
	}
	// atuin-ai rejects an [ai] table, so its presence marks a legacy file.
	if raw.AI != nil {
		return fileSettings{path: path, table: "[ai.igor]", endpoint: raw.AI.Endpoint, igor: raw.AI.Igor}, nil
	}
	return fileSettings{path: path, table: "[igor]", endpoint: raw.Endpoint, igor: raw.Igor}, nil
}

// aiTOMLPath returns the ai.toml the atuin-ai client reads, or "" when it
// doesn't exist. It mirrors config_path in the client's dirs.rs.
func aiTOMLPath(e env, home string) string {
	if d := e.get("ATUIN_CONFIG_DIR"); d != "" {
		return existing(filepath.Join(d, "ai.toml"))
	}
	if d := e.get("ATUIN_HOME"); filepath.IsAbs(d) {
		return existing(filepath.Join(d, "ai.toml"))
	}
	legacy := e.get("XDG_CONFIG_HOME")
	if !filepath.IsAbs(legacy) {
		legacy = ""
		if home != "" {
			legacy = filepath.Join(home, ".config")
		}
	}
	// dirs.rs has a third branch for ~/.config/atuin/ai.toml when
	// XDG_CONFIG_HOME points elsewhere, but it returns the path under
	// XDG_CONFIG_HOME, which the second branch already found missing.
	var candidates []string
	if home != "" {
		candidates = append(candidates, filepath.Join(home, ".atuin", "ai.toml"))
	}
	if legacy != "" {
		candidates = append(candidates, filepath.Join(legacy, "atuin", "ai.toml"))
	}
	for _, p := range candidates {
		if existing(p) != "" {
			return p
		}
	}
	return ""
}

// legacyConfigPath returns Atuin <= v18.24's config.toml location:
// $ATUIN_CONFIG_DIR, then $XDG_CONFIG_HOME/atuin, then ~/.config/atuin.
func legacyConfigPath(e env, home string) string {
	if d := e.get("ATUIN_CONFIG_DIR"); d != "" {
		return filepath.Join(d, "config.toml")
	}
	if d := e.get("XDG_CONFIG_HOME"); d != "" {
		return filepath.Join(d, "atuin", "config.toml")
	}
	if home == "" {
		return ""
	}
	return filepath.Join(home, ".config", "atuin", "config.toml")
}

func existing(path string) string {
	if _, err := os.Stat(path); err != nil {
		return ""
	}
	return path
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

// hostPortFromEndpoint extracts a bind address (host:port) from the client's
// endpoint, e.g. "http://127.0.0.1:8788", defaulting the port to 80 as the
// client does. An empty endpoint yields "". igor serves plain HTTP, so any
// other scheme is an error.
func hostPortFromEndpoint(endpoint string) (string, error) {
	endpoint = strings.TrimSpace(endpoint)
	if endpoint == "" {
		return "", nil
	}
	u, err := url.Parse(endpoint)
	if err != nil {
		return "", fmt.Errorf("parsing %q: %w", endpoint, err)
	}
	if u.Scheme != "http" {
		return "", fmt.Errorf("%q: igor serves plain HTTP, so use an http:// endpoint or set listen", endpoint)
	}
	if u.Hostname() == "" {
		return "", fmt.Errorf("%q has no host", endpoint)
	}
	return net.JoinHostPort(u.Hostname(), firstNonEmpty(u.Port(), "80")), nil
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if v != "" {
			return v
		}
	}
	return ""
}

// defaultModelAlias is the alias /api/cli/models advertises for the configured
// model, so a client that saves the picked alias follows later config changes.
const defaultModelAlias = "default"

// resolveModel picks the model for a request: a per-request override wins,
// except an empty one or defaultModelAlias, which select the configured model.
func (c *Config) resolveModel(requested string) string {
	requested = strings.TrimSpace(requested)
	if requested == "" || requested == defaultModelAlias {
		return c.Model
	}
	return requested
}
