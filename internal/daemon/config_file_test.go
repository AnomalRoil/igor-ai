package daemon

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/BurntSushi/toml"
)

const sampleAtuinConfig = `
# A user's normal Atuin config. The [ai.igor] table is ignored by Atuin
# itself (no deny_unknown_fields) but read by igor-ai.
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

func decodeTOML(t *testing.T, s string, v any) error {
	t.Helper()
	return toml.Unmarshal([]byte(s), v)
}
