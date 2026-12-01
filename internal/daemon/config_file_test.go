package daemon

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/BurntSushi/toml"
)

const sampleAtuinConfig = `
# A user's normal Atuin config. The [ai.igor] table is ignored by Atuin
# itself (no deny_unknown_fields) but read by igor.
[ai]
enabled = true
endpoint = "http://127.0.0.1:8790"
api_token = "local"

[ai.igor]
backend = "anthropic"
model = "claude-opus-4-8"
api_key = "sk-from-file"
max_tokens = 2048
`

func TestParseAtuinConfig_IgorSection(t *testing.T) {
	var cfg atuinConfig
	if err := decodeTOML(t, sampleAtuinConfig, &cfg); err != nil {
		t.Fatal(err)
	}
	if cfg.AI.Endpoint != "http://127.0.0.1:8790" {
		t.Errorf("endpoint = %q", cfg.AI.Endpoint)
	}
	ig := cfg.AI.Igor
	if ig.Backend != "anthropic" || ig.Model != "claude-opus-4-8" || ig.APIKey != "sk-from-file" {
		t.Errorf("igor section parsed wrong: %+v", ig)
	}
	if ig.MaxTokens == nil || *ig.MaxTokens != 2048 {
		t.Errorf("max_tokens = %v", ig.MaxTokens)
	}
}

func TestBuildConfig_FileProvidesSettings(t *testing.T) {
	var file atuinConfig
	if err := decodeTOML(t, sampleAtuinConfig, &file); err != nil {
		t.Fatal(err)
	}

	// No env: everything comes from the file.
	c, err := buildConfig(file, mapEnv{})
	if err != nil {
		t.Fatal(err)
	}
	if c.Wire != wireAnthropic || c.BaseURL != anthropicAPI {
		t.Errorf("backend from file not applied: %+v", c)
	}
	if c.Model != "claude-opus-4-8" || c.APIKey != "sk-from-file" || c.MaxTokens != 2048 {
		t.Errorf("file values not applied: %+v", c)
	}
	// Listen derived from [ai].endpoint.
	if c.Listen != "127.0.0.1:8790" {
		t.Errorf("listen not derived from endpoint: %q", c.Listen)
	}
}

func TestBuildConfig_EnvOverridesFile(t *testing.T) {
	var file atuinConfig
	if err := decodeTOML(t, sampleAtuinConfig, &file); err != nil {
		t.Fatal(err)
	}
	c, err := buildConfig(file, mapEnv{
		"IGOR_MODEL":   "claude-sonnet-4-6",
		"IGOR_API_KEY": "sk-from-env",
		"IGOR_LISTEN":  "0.0.0.0:1234",
	})
	if err != nil {
		t.Fatal(err)
	}
	if c.Model != "claude-sonnet-4-6" {
		t.Errorf("env model did not override file: %q", c.Model)
	}
	if c.APIKey != "sk-from-env" {
		t.Errorf("env key did not override file: %q", c.APIKey)
	}
	if c.Listen != "0.0.0.0:1234" {
		t.Errorf("env listen did not override derived/file: %q", c.Listen)
	}
}

func TestBuildConfig_IgorListenBeatsEndpoint(t *testing.T) {
	cfg := atuinConfig{}
	cfg.AI.Endpoint = "http://127.0.0.1:8790"
	cfg.AI.Igor.Listen = "127.0.0.1:9001"
	c, err := buildConfig(cfg, mapEnv{})
	if err != nil {
		t.Fatal(err)
	}
	if c.Listen != "127.0.0.1:9001" {
		t.Errorf("explicit igor.listen should beat endpoint-derived: %q", c.Listen)
	}
}

func TestLoadAtuinConfig_MissingFileIsNotError(t *testing.T) {
	t.Setenv("IGOR_ATUIN_CONFIG", filepath.Join(t.TempDir(), "does-not-exist.toml"))
	cfg, err := loadAtuinConfig()
	if err != nil {
		t.Fatalf("missing file should not error: %v", err)
	}
	if cfg.AI.Igor.Backend != "" {
		t.Errorf("expected empty config, got %+v", cfg)
	}
}

func TestLoadConfig_EndToEndFromFile(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "config.toml")
	if err := os.WriteFile(path, []byte(sampleAtuinConfig), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("IGOR_ATUIN_CONFIG", path)
	// Clear IGOR_* so the file is the only source.
	for _, k := range []string{"IGOR_BACKEND", "IGOR_MODEL", "IGOR_API_KEY", "IGOR_LISTEN", "IGOR_BASE_URL", "IGOR_MAX_TOKENS"} {
		t.Setenv(k, "")
	}

	c, err := LoadConfig()
	if err != nil {
		t.Fatal(err)
	}
	if c.Wire != wireAnthropic || c.Model != "claude-opus-4-8" || c.APIKey != "sk-from-file" {
		t.Errorf("LoadConfig did not read the file: %+v", c)
	}
	if c.Listen != "127.0.0.1:8790" {
		t.Errorf("listen = %q", c.Listen)
	}
}

func TestBuildConfig_EnvBackendDropsFileBackendSettings(t *testing.T) {
	tests := []struct {
		name      string
		file      igorSection
		env       mapEnv
		wantBase  string
		wantModel string
		wantKey   string
	}{
		{
			name:      "ollama file, anthropic env",
			file:      igorSection{Backend: "ollama", BaseURL: "http://gpu-box:11434", Model: "qwen3"},
			env:       mapEnv{"IGOR_BACKEND": "anthropic", "ANTHROPIC_API_KEY": "sk-ant"},
			wantBase:  anthropicAPI,
			wantModel: defaultClaudeMdl,
			wantKey:   "sk-ant",
		},
		{
			name:      "openai file key not sent to anthropic",
			file:      igorSection{Backend: "openai", APIKey: "sk-openai"},
			env:       mapEnv{"IGOR_BACKEND": "anthropic", "ANTHROPIC_API_KEY": "sk-ant"},
			wantBase:  anthropicAPI,
			wantModel: defaultClaudeMdl,
			wantKey:   "sk-ant",
		},
		{
			name:      "same backend in other case keeps file settings",
			file:      igorSection{Backend: "Anthropic", Model: "claude-opus-4-8", APIKey: "sk-file"},
			env:       mapEnv{"IGOR_BACKEND": "anthropic"},
			wantBase:  anthropicAPI,
			wantModel: "claude-opus-4-8",
			wantKey:   "sk-file",
		},
		{
			name:      "file without backend is ollama",
			file:      igorSection{BaseURL: "http://gpu-box:11434", Model: "qwen3", APIKey: "sk-file"},
			env:       mapEnv{"IGOR_BACKEND": "anthropic", "ANTHROPIC_API_KEY": "sk-ant"},
			wantBase:  anthropicAPI,
			wantModel: defaultClaudeMdl,
			wantKey:   "sk-ant",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			file := atuinConfig{}
			file.AI.Igor = tt.file
			c, err := buildConfig(file, tt.env)
			if err != nil {
				t.Fatal(err)
			}
			if c.BaseURL != tt.wantBase || c.Model != tt.wantModel || c.APIKey != tt.wantKey {
				t.Errorf("buildConfig() base, model, key = %q, %q, %q, want %q, %q, %q",
					c.BaseURL, c.Model, c.APIKey, tt.wantBase, tt.wantModel, tt.wantKey)
			}
		})
	}
}

func TestBuildConfig_IdleTimeout(t *testing.T) {
	tests := []struct {
		name    string
		file    string
		env     string
		want    time.Duration
		wantErr bool
	}{
		{name: "unset", want: 0},
		{name: "file", file: "90s", want: 90 * time.Second},
		{name: "env beats file", file: "90s", env: "3m", want: 3 * time.Minute},
		{name: "file not a duration", file: "90", wantErr: true},
		{name: "env zero", env: "0s", wantErr: true},
		{name: "env negative", env: "-1s", wantErr: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			file := atuinConfig{}
			file.AI.Igor.IdleTimeout = tt.file
			c, err := buildConfig(file, mapEnv{"IGOR_IDLE_TIMEOUT": tt.env})
			if (err != nil) != tt.wantErr {
				t.Fatalf("buildConfig(idle_timeout %q, IGOR_IDLE_TIMEOUT %q) error = %v, want error %v", tt.file, tt.env, err, tt.wantErr)
			}
			if err == nil && c.idleTimeout != tt.want {
				t.Errorf("buildConfig(idle_timeout %q, IGOR_IDLE_TIMEOUT %q).idleTimeout = %v, want %v", tt.file, tt.env, c.idleTimeout, tt.want)
			}
		})
	}
}

func decodeTOML(t *testing.T, s string, v any) error {
	t.Helper()
	return toml.Unmarshal([]byte(s), v)
}
