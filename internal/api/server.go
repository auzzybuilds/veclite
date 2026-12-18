// Package api exposes a small JSON HTTP interface over a store.
package api

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"strings"
	"time"

	"github.com/auzzybuilds/veclite/internal/hnsw"
	"github.com/auzzybuilds/veclite/internal/store"
)

const maxBodyBytes = 8 << 20 // 8 MiB

// Server wires HTTP handlers to a store.
type Server struct {
	store  *store.Store
	apiKey string
	logger *log.Logger
	mux    *http.ServeMux
}

// New builds a server. apiKey may be empty to disable authentication.
func New(st *store.Store, apiKey string, logger *log.Logger) *Server {
	s := &Server{store: st, apiKey: apiKey, logger: logger}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /healthz", s.handleHealth)
	mux.HandleFunc("GET /collections", s.auth(s.handleListCollections))
	mux.HandleFunc("POST /collections", s.auth(s.handleCreateCollection))
	mux.HandleFunc("GET /collections/{name}", s.auth(s.handleGetCollection))
	mux.HandleFunc("DELETE /collections/{name}", s.auth(s.handleDeleteCollection))
	mux.HandleFunc("POST /collections/{name}/vectors", s.auth(s.handleUpsert))
	mux.HandleFunc("DELETE /collections/{name}/vectors/{id}", s.auth(s.handleDeleteVector))
	mux.HandleFunc("POST /collections/{name}/search", s.auth(s.handleSearch))
	mux.HandleFunc("GET /collections/{name}/stats", s.auth(s.handleGetCollection))
	s.mux = mux
	return s
}

// Handler returns the root handler with access logging and security headers.
func (s *Server) Handler() http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.Header().Set("Referrer-Policy", "no-referrer")
		rec := &statusRecorder{ResponseWriter: w, status: 200}
		s.mux.ServeHTTP(rec, r)
		if s.logger != nil {
			s.logger.Printf("%s %s %d %s", r.Method, r.URL.Path, rec.status, time.Since(start).Round(time.Microsecond))
		}
	})
}

type statusRecorder struct {
	http.ResponseWriter
	status int
}

func (r *statusRecorder) WriteHeader(code int) {
	r.status = code
	r.ResponseWriter.WriteHeader(code)
}

func (s *Server) auth(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if s.apiKey == "" {
			next(w, r)
			return
		}
		got := r.Header.Get("X-API-Key")
		if got == "" {
			if h := r.Header.Get("Authorization"); strings.HasPrefix(h, "Bearer ") {
				got = strings.TrimPrefix(h, "Bearer ")
			}
		}
		if got == "" || !subtleCompare(got, s.apiKey) {
			writeError(w, http.StatusUnauthorized, "unauthorized", "missing or invalid API key")
			return
		}
		next(w, r)
	}
}

func subtleCompare(a, b string) bool {
	if len(a) != len(b) {
		return false
	}
	var v byte
	for i := 0; i < len(a); i++ {
		v |= a[i] ^ b[i]
	}
	return v == 0
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

type errorBody struct {
	Error errorDetail `json:"error"`
}

type errorDetail struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

func writeError(w http.ResponseWriter, status int, code, msg string) {
	writeJSON(w, status, errorBody{Error: errorDetail{Code: code, Message: msg}})
}

func decodeJSON(w http.ResponseWriter, r *http.Request, dst any) error {
	if ct := r.Header.Get("Content-Type"); ct != "" && !strings.HasPrefix(ct, "application/json") {
		return fmt.Errorf("Content-Type must be application/json")
	}
	r.Body = http.MaxBytesReader(w, r.Body, maxBodyBytes)
	dec := json.NewDecoder(r.Body)
	if err := dec.Decode(dst); err != nil {
		var maxErr *http.MaxBytesError
		if errors.As(err, &maxErr) {
			return fmt.Errorf("request body too large (max %d bytes)", maxBodyBytes)
		}
		if errors.Is(err, io.EOF) {
			return errors.New("request body must be valid JSON")
		}
		return fmt.Errorf("invalid JSON: %v", err)
	}
	if dec.More() {
		return errors.New("request body must contain a single JSON object")
	}
	return nil
}

func classify(err error) (int, string) {
	switch {
	case errors.Is(err, store.ErrNotFound):
		return http.StatusNotFound, "not_found"
	case errors.Is(err, store.ErrExists):
		return http.StatusConflict, "already_exists"
	case errors.Is(err, store.ErrInvalid):
		return http.StatusBadRequest, "invalid_request"
	default:
		return http.StatusInternalServerError, "internal_error"
	}
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{"status": "ok"})
}

func (s *Server) handleListCollections(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{"collections": s.store.ListCollections()})
}

type createCollectionRequest struct {
	Name           string `json:"name"`
	Dimension      int    `json:"dimension"`
	Metric         string `json:"metric"`
	M              int    `json:"m"`
	EfConstruction int    `json:"ef_construction"`
	EfSearch       int    `json:"ef_search"`
	Seed           int64  `json:"seed"`
}

func (s *Server) handleCreateCollection(w http.ResponseWriter, r *http.Request) {
	var req createCollectionRequest
	if err := decodeJSON(w, r, &req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid_json", err.Error())
		return
	}
	err := s.store.CreateCollection(req.Name, req.Dimension, req.Metric, store.CollectionOptions{
		M: req.M, EfConstruction: req.EfConstruction, EfSearch: req.EfSearch, Seed: req.Seed,
	})
	if err != nil {
		status, code := classify(err)
		writeError(w, status, code, err.Error())
		return
	}
	info, err := s.store.GetCollection(req.Name)
	if err != nil {
		writeError(w, http.StatusInternalServerError, "internal_error", err.Error())
		return
	}
	writeJSON(w, http.StatusCreated, info)
}

func (s *Server) handleGetCollection(w http.ResponseWriter, r *http.Request) {
	info, err := s.store.GetCollection(r.PathValue("name"))
	if err != nil {
		status, code := classify(err)
		writeError(w, status, code, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, info)
}

func (s *Server) handleDeleteCollection(w http.ResponseWriter, r *http.Request) {
	if err := s.store.DeleteCollection(r.PathValue("name")); err != nil {
		status, code := classify(err)
		writeError(w, status, code, err.Error())
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

type upsertRequest struct {
	Vectors []store.VectorInput `json:"vectors"`
}

func (s *Server) handleUpsert(w http.ResponseWriter, r *http.Request) {
	var req upsertRequest
	if err := decodeJSON(w, r, &req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid_json", err.Error())
		return
	}
	n, err := s.store.Upsert(r.PathValue("name"), req.Vectors)
	if err != nil {
		status, code := classify(err)
		writeError(w, status, code, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"upserted": n})
}

func (s *Server) handleDeleteVector(w http.ResponseWriter, r *http.Request) {
	if err := s.store.DeleteVector(r.PathValue("name"), r.PathValue("id")); err != nil {
		status, code := classify(err)
		writeError(w, status, code, err.Error())
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

type searchRequest struct {
	Vector []float64      `json:"vector"`
	K      int            `json:"k"`
	Ef     int            `json:"ef_search"`
	Filter map[string]any `json:"filter"`
}

func (s *Server) handleSearch(w http.ResponseWriter, r *http.Request) {
	var req searchRequest
	if err := decodeJSON(w, r, &req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid_json", err.Error())
		return
	}
	start := time.Now()
	res, err := s.store.Search(r.PathValue("name"), store.SearchRequest{
		Vector: req.Vector, K: req.K, Ef: req.Ef, Filter: req.Filter,
	})
	if err != nil {
		status, code := classify(err)
		writeError(w, status, code, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"results":     res,
		"count":       len(res),
		"duration_ms": float64(time.Since(start).Microseconds()) / 1000,
	})
}

// Ensure hnsw.Result is referenced so the API package documents its response.
var _ hnsw.Result
