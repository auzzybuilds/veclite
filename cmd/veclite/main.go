// Command veclite runs the veclite HTTP vector search server.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"syscall"
	"time"

	"github.com/verkstaddev/veclite/internal/api"
	"github.com/verkstaddev/veclite/internal/store"
)

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "veclite:", err)
		os.Exit(1)
	}
}

func run(args []string) error {
	addr := flag.String("addr", envOr("VECLITE_ADDR", "127.0.0.1:8080"), "HTTP listen address")
	dataDir := flag.String("data", envOr("VECLITE_DATA", "./data"), "directory for the snapshot file")
	apiKey := flag.String("api-key", os.Getenv("VECLITE_API_KEY"), "optional API key required on /collections routes")
	version := flag.Bool("version", false, "print version and exit")
	flag.Parse()
	if *version {
		fmt.Println("veclite 1.0.0")
		return nil
	}
	snapshotPath := ""
	if *dataDir != "" {
		snapshotPath = filepath.Join(*dataDir, "veclite.snapshot")
	}
	st, err := store.Open(snapshotPath)
	if err != nil {
		return fmt.Errorf("open store: %w", err)
	}
	logger := log.New(os.Stdout, "", log.LstdFlags|log.LUTC)
	server := &http.Server{
		Addr:              *addr,
		Handler:           api.New(st, *apiKey, logger).Handler(),
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       30 * time.Second,
		WriteTimeout:      60 * time.Second,
		IdleTimeout:       120 * time.Second,
	}
	errCh := make(chan error, 1)
	go func() {
		logger.Printf("veclite listening on http://%s (snapshot: %s)", *addr, snapshotPath)
		errCh <- server.ListenAndServe()
	}()
	stop := make(chan os.Signal, 1)
	signal.Notify(stop, os.Interrupt, syscall.SIGTERM)
	select {
	case err := <-errCh:
		if errors.Is(err, http.ErrServerClosed) {
			return nil
		}
		return err
	case <-stop:
		logger.Println("shutting down")
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		_ = server.Shutdown(ctx)
		if err := st.Save(); err != nil {
			return fmt.Errorf("save snapshot: %w", err)
		}
		return nil
	}
}

func envOr(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}
