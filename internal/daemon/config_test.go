package daemon

import "testing"

// mapEnv is a hermetic env implementation for tests.
type mapEnv map[string]string

func (m mapEnv) get(k string) string { return m[k] }

func TestBuildConfig_OllamaDefault(t *testing.T) {
	c, err := buildConfig(fileSettings{}, mapEnv{})
	if err != nil {
		t.Fatal(err)
	}
	if c.Wire != wireOpenAI {
		t.Errorf("wire = %v", c.Wire)
	}
	if c.BaseURL != ollamaBaseDefault {
		t.Errorf("base = %q", c.BaseURL)
	}
	if c.Model != defaultOllamaMdl {
		t.Errorf("model = %q", c.Model)
	}
	if c.APIKey != "" {
		t.Errorf("ollama should need no key, got %q", c.APIKey)
	}
	if c.Listen != defaultListen {
		t.Errorf("listen = %q", c.Listen)
	}
}

func TestBuildConfig_Gateway(t *testing.T) {
	c, err := buildConfig(fileSettings{}, mapEnv{"IGOR_BACKEND": "gateway"})
	if err != nil {
		t.Fatal(err)
	}
	if c.Wire != wireAnthropic {
		t.Errorf("wire = %v", c.Wire)
	}
	if c.BaseURL != "http://169.254.169.254/gateway/llm/anthropic" {
		t.Errorf("base = %q", c.BaseURL)
	}
	if c.APIKey != "" {
		t.Errorf("gateway should need no key, got %q", c.APIKey)
	}
}

func TestBuildConfig_GatewayOpenAI(t *testing.T) {
	c, err := buildConfig(fileSettings{}, mapEnv{"IGOR_BACKEND": "gateway-openai"})
	if err != nil {
		t.Fatal(err)
	}
	if c.Wire != wireOpenAI || c.BaseURL != "http://169.254.169.254/gateway/llm/openai" {
		t.Errorf("unexpected gateway-openai config: %+v", c)
	}
}

func TestBuildConfig_DirectAnthropicRequiresKey(t *testing.T) {
	if _, err := buildConfig(fileSettings{}, mapEnv{"IGOR_BACKEND": "anthropic"}); err == nil {
		t.Fatal("expected error when key missing")
	}
	c, err := buildConfig(fileSettings{}, mapEnv{"IGOR_BACKEND": "anthropic", "IGOR_API_KEY": "sk-123"})
	if err != nil {
		t.Fatal(err)
	}
	if c.Wire != wireAnthropic || c.BaseURL != anthropicAPI || c.APIKey != "sk-123" {
		t.Errorf("unexpected anthropic config: %+v", c)
	}
}

func TestBuildConfig_AnthropicProviderEnvKey(t *testing.T) {
	c, err := buildConfig(fileSettings{}, mapEnv{"IGOR_BACKEND": "anthropic", "ANTHROPIC_API_KEY": "from-anthropic-env"})
	if err != nil {
		t.Fatal(err)
	}
	if c.APIKey != "from-anthropic-env" {
		t.Errorf("ANTHROPIC_API_KEY fallback not used: %q", c.APIKey)
	}
}

func TestBuildConfig_EnvOverrides(t *testing.T) {
	c, err := buildConfig(fileSettings{}, mapEnv{
		"IGOR_BACKEND":        "gateway",
		"IGOR_MODEL":          "claude-opus-4-8",
		"IGOR_LISTEN":         "0.0.0.0:9999",
		"IGOR_MAX_TOKENS":     "256",
		"IGOR_INCOMING_TOKEN": "secret",
	})
	if err != nil {
		t.Fatal(err)
	}
	if c.Model != "claude-opus-4-8" || c.Listen != "0.0.0.0:9999" || c.MaxTokens != 256 {
		t.Errorf("overrides not applied: %+v", c)
	}
}

func TestBuildConfig_Debug(t *testing.T) {
	// Default is off.
	c, err := buildConfig(fileSettings{}, mapEnv{})
	if err != nil {
		t.Fatal(err)
	}
	if c.Debug {
		t.Errorf("debug should default to false")
	}

	// Env enables it.
	c, err = buildConfig(fileSettings{}, mapEnv{"IGOR_DEBUG": "true"})
	if err != nil {
		t.Fatal(err)
	}
	if !c.Debug {
		t.Errorf("IGOR_DEBUG=true should enable debug")
	}

	// File enables it; env overrides back to off.
	tru := true
	file := fileSettings{}
	file.igor.Debug = &tru
	c, err = buildConfig(file, mapEnv{"IGOR_DEBUG": "false"})
	if err != nil {
		t.Fatal(err)
	}
	if c.Debug {
		t.Errorf("IGOR_DEBUG=false should override file debug=true")
	}

	// Invalid env value is an error.
	if _, err := buildConfig(fileSettings{}, mapEnv{"IGOR_DEBUG": "nope"}); err == nil {
		t.Errorf("expected error for invalid IGOR_DEBUG")
	}
}

func TestBuildConfig_Ollama(t *testing.T) {
	// Local backend: OpenAI wire, no key required (no secrets to leak).
	c, err := buildConfig(fileSettings{}, mapEnv{"IGOR_BACKEND": "ollama"})
	if err != nil {
		t.Fatal(err)
	}
	if c.Wire != wireOpenAI {
		t.Errorf("wire = %v, want openai", c.Wire)
	}
	if c.BaseURL != "http://localhost:11434" {
		t.Errorf("base = %q", c.BaseURL)
	}
	if c.APIKey != "" {
		t.Errorf("ollama should use no key, got %q", c.APIKey)
	}
	if c.Model != defaultOllamaMdl {
		t.Errorf("model = %q", c.Model)
	}
	if c.tokenParam != "max_tokens" {
		t.Errorf("tokenParam = %q, want max_tokens", c.tokenParam)
	}
}

func TestOllamaBase(t *testing.T) {
	tests := []struct {
		name, host, want string
	}{
		{"unset", "", ollamaBaseDefault},
		{"host and port", "192.168.1.5:11434", "http://192.168.1.5:11434"},
		{"bare host", "gpu-box", "http://gpu-box:11434"},
		{"unspecified IPv4", "0.0.0.0", "http://127.0.0.1:11434"},
		{"unspecified IPv6", "[::]:8080", "http://[::1]:8080"},
		{"bracketed IPv6", "[::1]", "http://[::1]:11434"},
		{"empty host", ":11434", "http://:11434"},
		{"unspecified with scheme", "http://0.0.0.0:11434", "http://127.0.0.1:11434"},
		{"http URL with trailing slash", "http://gpu-box:11434/", "http://gpu-box:11434"},
		{"http URL without port", "http://gpu-box", "http://gpu-box:80"},
		{"https URL", "https://ollama.lan:443", "https://ollama.lan:443"},
		{"https URL without port", "https://ollama.lan", "https://ollama.lan:443"},
		{"path kept", "gpu-box:8080/proxy", "http://gpu-box:8080/proxy"},
		{"invalid port", "gpu-box:99999", "http://gpu-box:11434"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := ollamaBase(mapEnv{"OLLAMA_HOST": tt.host}); got != tt.want {
				t.Errorf("ollamaBase(OLLAMA_HOST=%q) = %q, want %q", tt.host, got, tt.want)
			}
		})
	}
}

func TestBuildConfig_OllamaModelOverride(t *testing.T) {
	c, err := buildConfig(fileSettings{}, mapEnv{"IGOR_BACKEND": "ollama", "IGOR_MODEL": "qwen2.5-coder"})
	if err != nil {
		t.Fatal(err)
	}
	if c.Model != "qwen2.5-coder" {
		t.Errorf("model override = %q", c.Model)
	}
}

func TestBuildConfig_UnknownBackend(t *testing.T) {
	if _, err := buildConfig(fileSettings{}, mapEnv{"IGOR_BACKEND": "llama"}); err == nil {
		t.Fatal("expected error for unknown backend")
	}
}

func TestResolveModel(t *testing.T) {
	c := &Config{Model: "qwen3"}
	tests := []struct{ requested, want string }{
		{"  override  ", "override"},
		{"", "qwen3"},
		{defaultModelAlias, "qwen3"},
		{" " + defaultModelAlias + " ", "qwen3"},
	}
	for _, tt := range tests {
		if got := c.resolveModel(tt.requested); got != tt.want {
			t.Errorf("resolveModel(%q) = %q, want %q", tt.requested, got, tt.want)
		}
	}
}

func TestHostPortFromEndpoint(t *testing.T) {
	tests := []struct {
		name, endpoint, want string
		wantErr              bool
	}{
		{name: "empty", endpoint: "", want: ""},
		{name: "loopback with port", endpoint: "http://127.0.0.1:8788", want: "127.0.0.1:8788"},
		{name: "default port", endpoint: "http://example.com", want: "example.com:80"},
		{name: "IPv6", endpoint: "http://[::1]:8788", want: "[::1]:8788"},
		{name: "https", endpoint: "https://localhost:9000", wantErr: true},
		{name: "no scheme", endpoint: "not a url", wantErr: true},
		{name: "no host", endpoint: "http:///path", wantErr: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := hostPortFromEndpoint(tt.endpoint)
			if (err != nil) != tt.wantErr {
				t.Fatalf("hostPortFromEndpoint(%q) error = %v, want error %v", tt.endpoint, err, tt.wantErr)
			}
			if got != tt.want {
				t.Errorf("hostPortFromEndpoint(%q) = %q, want %q", tt.endpoint, got, tt.want)
			}
		})
	}
}
