package daemon

import (
	"log/slog"
	"os"
)

// SetupLogging installs a process-wide slog logger writing to stderr. When
// cfg.Debug is set the level is DEBUG, which turns on per-turn logging of the
// full upstream request body and the assembled assistant answer; otherwise the
// level is INFO. It returns the logger for convenience.
func SetupLogging(cfg *Config) *slog.Logger {
	level := slog.LevelInfo
	if cfg.Debug {
		level = slog.LevelDebug
	}
	logger := slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: level}))
	slog.SetDefault(logger)
	return logger
}
