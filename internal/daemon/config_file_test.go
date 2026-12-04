package daemon

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

const sampleAITOML = `
endpoint = "http://127.0.0.1:8790"
api_token = "local"

[igor]
backend = "anthropic"
model = "claude-opus-4-8"
api_key = "sk-from-file"
max_tokens = 2048
idle_timeout = "45s"
`

const sampleLegacyConfig = `
[ai]
enabled = true
endpoint = "http://127.0.0.1:8790"
api_token = "local"

[ai.igor]
backend = "anthropic"
model = "claude-opus-4-8"
api_key = "sk-from-file"
max_tokens = 2048
idle_timeout = "45s"
`

func writeFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestLoadClientFile_Shapes(t *testing.T) {
	tests := []struct {
		name, content, table string
	}{
		{"ai.toml", sampleAITOML, "[igor]"},
		{"legacy config.toml", sampleLegacyConfig, "[ai.igor]"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "igor.toml")
			writeFile(t, path, tt.content)

			got, err := loadClientFile(mapEnv{"IGOR_ATUIN_CONFIG": path}, "")
			if err != nil {
				t.Fatal(err)
			}
			if got.path != path || got.table != tt.table || got.endpoint != "http://127.0.0.1:8790" {
				t.Errorf("loadClientFile() = %+v, want path %q, table %s, endpoint http://127.0.0.1:8790", got, path, tt.table)
			}
			ig := got.igor
			if ig.Backend != "anthropic" || ig.Model != "claude-opus-4-8" || ig.APIKey != "sk-from-file" || ig.IdleTimeout != "45s" {
				t.Errorf("loadClientFile().igor = %+v", ig)
			}
			if ig.MaxTokens == nil || *ig.MaxTokens != 2048 {
				t.Errorf("loadClientFile().igor.MaxTokens = %v, want 2048", ig.MaxTokens)
			}
		})
	}
}

func TestLoadClientFile_Lookup(t *testing.T) {
	// Paths and env values are relative to a per-case temp root.
	tests := []struct {
		name  string
		env   map[string]string
		files []string
		want  string
	}{
		{name: "nothing", want: ""},
		{name: "default ai.toml", files: []string{"home/.atuin/ai.toml"}, want: "home/.atuin/ai.toml"},
		{
			name:  "ATUIN_CONFIG_DIR",
			env:   map[string]string{"ATUIN_CONFIG_DIR": "cfg"},
			files: []string{"cfg/ai.toml", "home/.atuin/ai.toml"},
			want:  "cfg/ai.toml",
		},
		{
			name:  "ATUIN_CONFIG_DIR without ai.toml falls back to its config.toml",
			env:   map[string]string{"ATUIN_CONFIG_DIR": "cfg"},
			files: []string{"cfg/config.toml", "home/.atuin/ai.toml"},
			want:  "cfg/config.toml",
		},
		{
			name:  "ATUIN_CONFIG_DIR beats ATUIN_HOME",
			env:   map[string]string{"ATUIN_CONFIG_DIR": "cfg", "ATUIN_HOME": "ah"},
			files: []string{"cfg/ai.toml", "ah/ai.toml"},
			want:  "cfg/ai.toml",
		},
		{
			name:  "ATUIN_HOME",
			env:   map[string]string{"ATUIN_HOME": "ah"},
			files: []string{"ah/ai.toml", "home/.atuin/ai.toml"},
			want:  "ah/ai.toml",
		},
		{
			name:  "ATUIN_HOME without ai.toml falls back to legacy config.toml",
			env:   map[string]string{"ATUIN_HOME": "ah"},
			files: []string{"home/.atuin/ai.toml", "home/.config/atuin/config.toml"},
			want:  "home/.config/atuin/config.toml",
		},
		{
			name:  "relative ATUIN_HOME is ignored",
			env:   map[string]string{"ATUIN_HOME": "relative/dir"},
			files: []string{"home/.atuin/ai.toml"},
			want:  "home/.atuin/ai.toml",
		},
		{
			name:  "XDG_CONFIG_HOME ai.toml",
			env:   map[string]string{"XDG_CONFIG_HOME": "xdg"},
			files: []string{"xdg/atuin/ai.toml"},
			want:  "xdg/atuin/ai.toml",
		},
		{
			name:  "~/.atuin beats XDG_CONFIG_HOME",
			env:   map[string]string{"XDG_CONFIG_HOME": "xdg"},
			files: []string{"xdg/atuin/ai.toml", "home/.atuin/ai.toml"},
			want:  "home/.atuin/ai.toml",
		},
		{name: "~/.config/atuin ai.toml", files: []string{"home/.config/atuin/ai.toml"}, want: "home/.config/atuin/ai.toml"},
		{
			name:  "~/.config/atuin ai.toml ignored when XDG_CONFIG_HOME is elsewhere",
			env:   map[string]string{"XDG_CONFIG_HOME": "xdg"},
			files: []string{"home/.config/atuin/ai.toml", "xdg/atuin/config.toml"},
			want:  "xdg/atuin/config.toml",
		},
		{
			name:  "ai.toml beats legacy config.toml",
			files: []string{"home/.atuin/ai.toml", "home/.config/atuin/config.toml"},
			want:  "home/.atuin/ai.toml",
		},
		{name: "legacy config.toml", files: []string{"home/.config/atuin/config.toml"}, want: "home/.config/atuin/config.toml"},
		{
			name:  "IGOR_ATUIN_CONFIG overrides",
			env:   map[string]string{"IGOR_ATUIN_CONFIG": "custom.toml"},
			files: []string{"custom.toml", "home/.atuin/ai.toml"},
			want:  "custom.toml",
		},
		{
			name: "missing IGOR_ATUIN_CONFIG is not an error",
			env:  map[string]string{"IGOR_ATUIN_CONFIG": "missing.toml"},
			want: "",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			root := t.TempDir()
			e := mapEnv{}
			for k, v := range tt.env {
				if k != "ATUIN_HOME" || !strings.HasPrefix(v, "relative") {
					v = filepath.Join(root, v)
				}
				e[k] = v
			}
			for _, f := range tt.files {
				writeFile(t, filepath.Join(root, f), "")
			}
			want := ""
			if tt.want != "" {
				want = filepath.Join(root, tt.want)
			}

			got, err := loadClientFile(e, filepath.Join(root, "home"))
			if err != nil {
				t.Fatal(err)
			}
			if got.path != want {
				t.Errorf("loadClientFile() path = %q, want %q", got.path, want)
			}
		})
	}
}

func TestLoadClientFile_NeverMerges(t *testing.T) {
	home := t.TempDir()
	writeFile(t, filepath.Join(home, ".atuin", "ai.toml"), `endpoint = "http://127.0.0.1:9000"`)
	writeFile(t, filepath.Join(home, ".config", "atuin", "config.toml"), sampleLegacyConfig)

	got, err := loadClientFile(mapEnv{}, home)
	if err != nil {
		t.Fatal(err)
	}
	if got.igor != (igorSection{}) {
		t.Errorf("loadClientFile().igor = %+v, want empty: config.toml must not be merged", got.igor)
	}
}

func TestBuildConfig_FileProvidesSettings(t *testing.T) {
	file := fileSettings{path: "ai.toml", table: "[igor]", endpoint: "http://127.0.0.1:8790"}
	two := 2048
	file.igor = igorSection{Backend: "anthropic", Model: "claude-opus-4-8", APIKey: "sk-from-file", MaxTokens: &two, IdleTimeout: "45s"}

	c, err := buildConfig(file, mapEnv{})
	if err != nil {
		t.Fatal(err)
	}
	if c.Wire != wireAnthropic || c.BaseURL != anthropicAPI {
		t.Errorf("backend from file not applied: %+v", c)
	}
	if c.Model != "claude-opus-4-8" || c.APIKey != "sk-from-file" || c.MaxTokens != 2048 || c.idleTimeout != 45*time.Second {
		t.Errorf("file values not applied: %+v", c)
	}
	if c.Listen != "127.0.0.1:8790" {
		t.Errorf("Listen = %q, want derived from endpoint 127.0.0.1:8790", c.Listen)
	}
	if c.ConfigFile != "ai.toml" {
		t.Errorf("ConfigFile = %q, want ai.toml", c.ConfigFile)
	}
}

func TestBuildConfig_EnvOverridesFile(t *testing.T) {
	file := fileSettings{endpoint: "http://127.0.0.1:8790"}
	file.igor = igorSection{Backend: "anthropic", Model: "claude-opus-4-8", APIKey: "sk-from-file", IdleTimeout: "45s"}
	c, err := buildConfig(file, mapEnv{
		"IGOR_MODEL":          "claude-sonnet-4-6",
		"IGOR_API_KEY":        "sk-from-env",
		"IGOR_LISTEN":         "0.0.0.0:1234",
		"IGOR_INCOMING_TOKEN": "secret",
		"IGOR_IDLE_TIMEOUT":   "2m",
	})
	if err != nil {
		t.Fatal(err)
	}
	if c.Model != "claude-sonnet-4-6" || c.APIKey != "sk-from-env" || c.Listen != "0.0.0.0:1234" || c.idleTimeout != 2*time.Minute {
		t.Errorf("env did not override file: %+v", c)
	}
}

func TestBuildConfig_IgorListenBeatsEndpoint(t *testing.T) {
	file := fileSettings{endpoint: "http://127.0.0.1:8790"}
	file.igor.Listen = "127.0.0.1:9001"
	c, err := buildConfig(file, mapEnv{})
	if err != nil {
		t.Fatal(err)
	}
	if c.Listen != "127.0.0.1:9001" {
		t.Errorf("Listen = %q, want explicit 127.0.0.1:9001", c.Listen)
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
			name:      "file without backend keeps model and key",
			file:      igorSection{Model: "claude-opus-4-8", APIKey: "sk-file"},
			env:       mapEnv{"IGOR_BACKEND": "anthropic"},
			wantBase:  anthropicAPI,
			wantModel: "claude-opus-4-8",
			wantKey:   "sk-file",
		},
		{
			name:      "file without backend keeps model for gateway",
			file:      igorSection{Model: "claude-opus-4-8"},
			env:       mapEnv{"IGOR_BACKEND": "gateway"},
			wantBase:  gatewayBase + "/anthropic",
			wantModel: "claude-opus-4-8",
		},
		{
			name:      "file without backend drops base_url for another backend",
			file:      igorSection{BaseURL: "http://gpu-box:11434"},
			env:       mapEnv{"IGOR_BACKEND": "anthropic", "ANTHROPIC_API_KEY": "sk-ant"},
			wantBase:  anthropicAPI,
			wantModel: defaultClaudeMdl,
			wantKey:   "sk-ant",
		},
		{
			name:      "file without backend drops base_url and its key for another backend",
			file:      igorSection{BaseURL: "https://compat-host", Model: "m", APIKey: "sk-file"},
			env:       mapEnv{"IGOR_BACKEND": "openai", "OPENAI_API_KEY": "sk-oai"},
			wantBase:  openaiAPI,
			wantModel: "m",
			wantKey:   "sk-oai",
		},
		{
			name:      "file without backend keeps everything for ollama",
			file:      igorSection{BaseURL: "http://gpu-box:11434", Model: "qwen3", APIKey: "sk-file"},
			env:       mapEnv{"IGOR_BACKEND": "ollama"},
			wantBase:  "http://gpu-box:11434",
			wantModel: "qwen3",
			wantKey:   "sk-file",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c, err := buildConfig(fileSettings{igor: tt.file}, tt.env)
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

func TestBuildConfig_IgnoredFileKeyError(t *testing.T) {
	file := fileSettings{path: "/cfg/ai.toml", table: "[igor]", igor: igorSection{Backend: "openai", APIKey: "sk-openai"}}
	_, err := buildConfig(file, mapEnv{"IGOR_BACKEND": "anthropic"})
	want := `the api_key in /cfg/ai.toml is for backend "openai" and was ignored`
	if err == nil || !strings.Contains(err.Error(), want) {
		t.Errorf("buildConfig() error = %v, want containing %q", err, want)
	}
}

func TestBuildConfig_IgnoredFileKeyWithBaseURLError(t *testing.T) {
	file := fileSettings{path: "/cfg/ai.toml", table: "[igor]", igor: igorSection{BaseURL: "https://compat-host", APIKey: "sk-file"}}
	_, err := buildConfig(file, mapEnv{"IGOR_BACKEND": "anthropic"})
	want := "the api_key in /cfg/ai.toml goes with its base_url and was ignored"
	if err == nil || !strings.Contains(err.Error(), want) {
		t.Errorf("buildConfig() error = %v, want containing %q", err, want)
	}
}

func TestBuildConfig_Endpoint(t *testing.T) {
	tests := []struct {
		name       string
		endpoint   string
		env        mapEnv
		wantListen string
		wantErr    string
	}{
		{name: "http", endpoint: "http://localhost:8790", wantListen: "localhost:8790"},
		{name: "https", endpoint: "https://localhost:8790", wantErr: "plain HTTP"},
		{name: "https with listen", endpoint: "https://localhost:8790", env: mapEnv{"IGOR_LISTEN": "127.0.0.1:8790"}, wantListen: "127.0.0.1:8790"},
		{name: "remote host needs token", endpoint: "http://example.com", wantErr: "incoming_token"},
		{name: "remote host with token", endpoint: "http://example.com", env: mapEnv{"IGOR_INCOMING_TOKEN": "t"}, wantListen: "example.com:80"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			e := tt.env
			if e == nil {
				e = mapEnv{}
			}
			c, err := buildConfig(fileSettings{endpoint: tt.endpoint}, e)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("buildConfig(endpoint %q) error = %v, want containing %q", tt.endpoint, err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if c.Listen != tt.wantListen {
				t.Errorf("buildConfig(endpoint %q).Listen = %q, want %q", tt.endpoint, c.Listen, tt.wantListen)
			}
		})
	}
}

func TestBuildConfig_NonLoopbackListenNeedsToken(t *testing.T) {
	tests := []struct {
		listen  string
		wantErr bool
	}{
		{"127.0.0.1:8788", false},
		{"127.1.2.3:8788", false},
		{"[::1]:8788", false},
		{"localhost:8788", false},
		{"LocalHost:8788", false},
		{"0.0.0.0:8788", true},
		{"[::]:8788", true},
		{":8788", true},
		{"192.168.1.5:8788", true},
		{"example.com:8788", true},
	}
	for _, tt := range tests {
		t.Run(tt.listen, func(t *testing.T) {
			_, err := buildConfig(fileSettings{}, mapEnv{"IGOR_LISTEN": tt.listen})
			if (err != nil) != tt.wantErr {
				t.Errorf("buildConfig(IGOR_LISTEN=%q) error = %v, want error %v", tt.listen, err, tt.wantErr)
			}
			if tt.wantErr {
				if _, err := buildConfig(fileSettings{}, mapEnv{"IGOR_LISTEN": tt.listen, "IGOR_INCOMING_TOKEN": "t"}); err != nil {
					t.Errorf("buildConfig(IGOR_LISTEN=%q with token) error = %v, want nil", tt.listen, err)
				}
			}
		})
	}
}

func TestIsLoopbackListen(t *testing.T) {
	tests := []struct {
		listen  string
		want    bool
		wantErr bool
	}{
		{listen: "127.0.0.1:8788", want: true},
		{listen: "[::1]:8788", want: true},
		{listen: "localhost:8788", want: true},
		{listen: ":8788", want: false},
		{listen: "no-port", wantErr: true},
		{listen: "", wantErr: true},
	}
	for _, tt := range tests {
		t.Run(tt.listen, func(t *testing.T) {
			got, err := isLoopbackListen(tt.listen)
			if (err != nil) != tt.wantErr {
				t.Fatalf("isLoopbackListen(%q) error = %v, want error %v", tt.listen, err, tt.wantErr)
			}
			if got != tt.want {
				t.Errorf("isLoopbackListen(%q) = %v, want %v", tt.listen, got, tt.want)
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
			file := fileSettings{igor: igorSection{IdleTimeout: tt.file}}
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

func TestLoadConfig_EndToEndFromFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "ai.toml")
	writeFile(t, path, sampleAITOML)
	t.Setenv("IGOR_ATUIN_CONFIG", path)
	for _, k := range []string{"IGOR_BACKEND", "IGOR_MODEL", "IGOR_API_KEY", "IGOR_LISTEN", "IGOR_BASE_URL", "IGOR_MAX_TOKENS", "IGOR_IDLE_TIMEOUT"} {
		t.Setenv(k, "")
	}

	c, err := LoadConfig()
	if err != nil {
		t.Fatal(err)
	}
	if c.Wire != wireAnthropic || c.Model != "claude-opus-4-8" || c.APIKey != "sk-from-file" {
		t.Errorf("LoadConfig did not read the file: %+v", c)
	}
	if c.Listen != "127.0.0.1:8790" || c.ConfigFile != path {
		t.Errorf("LoadConfig() Listen, ConfigFile = %q, %q, want 127.0.0.1:8790, %q", c.Listen, c.ConfigFile, path)
	}
}
