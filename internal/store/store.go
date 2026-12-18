// Package store manages named vector collections and persists them as a
// single snapshot file.
package store

import (
	"encoding/gob"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/auzzybuilds/veclite/internal/hnsw"
)

const snapshotMagic = "VECLITE-SNAPSHOT-V1\n"

// ErrNotFound is returned when a collection or vector does not exist.
var ErrNotFound = errors.New("not found")

// ErrExists is returned when a collection name is already in use.
var ErrExists = errors.New("already exists")

// ErrInvalid wraps validation failures.
var ErrInvalid = errors.New("invalid input")

// CollectionOptions tunes the HNSW index for a collection.
type CollectionOptions struct {
	M              int
	EfConstruction int
	EfSearch       int
	Seed           int64
}

// Collection is a named vector index.
type Collection struct {
	Name      string
	Dimension int
	Metric    hnsw.Metric
	CreatedAt time.Time
	Index     *hnsw.Index
}

// CollectionInfo is the public summary of a collection.
type CollectionInfo struct {
	Name      string      `json:"name"`
	Dimension int         `json:"dimension"`
	Metric    hnsw.Metric `json:"metric"`
	Count     int         `json:"count"`
	Nodes     int         `json:"nodes"`
	Deleted   int         `json:"deleted"`
	MaxLayer  int         `json:"max_layer"`
	M         int         `json:"m"`
	CreatedAt time.Time   `json:"created_at"`
}

// VectorInput is one vector to insert or update.
type VectorInput struct {
	ID       string         `json:"id"`
	Vector   []float64      `json:"vector"`
	Metadata map[string]any `json:"metadata,omitempty"`
}

// SearchRequest describes a query.
type SearchRequest struct {
	Vector []float64
	K      int
	Ef     int
	Filter map[string]any
}

// Store holds all collections and owns persistence.
type Store struct {
	mu          sync.RWMutex
	path        string
	collections map[string]*Collection
}

// Open creates a store backed by path. An empty path keeps the store in
// memory only. If path exists, it is loaded.
func Open(path string) (*Store, error) {
	s := &Store{path: path, collections: make(map[string]*Collection)}
	if path == "" {
		return s, nil
	}
	if _, err := os.Stat(path); err == nil {
		if err := s.load(); err != nil {
			return nil, err
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	return s, nil
}

// Path returns the snapshot path ("" for memory-only stores).
func (s *Store) Path() string { return s.path }

func validateName(name string) error {
	if name == "" {
		return fmt.Errorf("%w: collection name must not be empty", ErrInvalid)
	}
	if len(name) > 64 {
		return fmt.Errorf("%w: collection name is too long (max 64)", ErrInvalid)
	}
	for _, r := range name {
		if !(r >= 'a' && r <= 'z') && !(r >= 'A' && r <= 'Z') && !(r >= '0' && r <= '9') && r != '-' && r != '_' {
			return fmt.Errorf("%w: collection name may only contain letters, digits, '-' and '_'", ErrInvalid)
		}
	}
	return nil
}

// CreateCollection adds a new empty collection.
func (s *Store) CreateCollection(name string, dimension int, metric string, opts CollectionOptions) error {
	if err := validateName(name); err != nil {
		return err
	}
	if dimension <= 0 || dimension > 8192 {
		return fmt.Errorf("%w: dimension must be between 1 and 8192", ErrInvalid)
	}
	m, err := hnsw.ParseMetric(metric)
	if err != nil {
		return fmt.Errorf("%w: %v", ErrInvalid, err)
	}
	cfg, err := hnsw.Config{
		M:              opts.M,
		EfConstruction: opts.EfConstruction,
		EfSearch:       opts.EfSearch,
		Seed:           opts.Seed,
		Metric:         m,
	}.Normalize()
	if err != nil {
		return fmt.Errorf("%w: %v", ErrInvalid, err)
	}
	ix, err := hnsw.New(dimension, cfg)
	if err != nil {
		return fmt.Errorf("%w: %v", ErrInvalid, err)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.collections[name]; ok {
		return fmt.Errorf("%w: collection %q", ErrExists, name)
	}
	s.collections[name] = &Collection{
		Name:      name,
		Dimension: dimension,
		Metric:    m,
		CreatedAt: time.Now().UTC(),
		Index:     ix,
	}
	return s.saveLocked()
}

// ListCollections returns collections sorted by name.
func (s *Store) ListCollections() []CollectionInfo {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]CollectionInfo, 0, len(s.collections))
	for _, c := range s.collections {
		st := c.Index.Stats()
		out = append(out, CollectionInfo{
			Name: c.Name, Dimension: c.Dimension, Metric: c.Metric,
			Count: st.Count, Nodes: st.Nodes, Deleted: st.Deleted,
			MaxLayer: st.MaxLayer, M: st.M, CreatedAt: c.CreatedAt,
		})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}

// GetCollection returns info for one collection.
func (s *Store) GetCollection(name string) (CollectionInfo, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	c, ok := s.collections[name]
	if !ok {
		return CollectionInfo{}, fmt.Errorf("%w: collection %q", ErrNotFound, name)
	}
	st := c.Index.Stats()
	return CollectionInfo{
		Name: c.Name, Dimension: c.Dimension, Metric: c.Metric,
		Count: st.Count, Nodes: st.Nodes, Deleted: st.Deleted,
		MaxLayer: st.MaxLayer, M: st.M, CreatedAt: c.CreatedAt,
	}, nil
}

// DeleteCollection removes a collection and persists the change.
func (s *Store) DeleteCollection(name string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.collections[name]; !ok {
		return fmt.Errorf("%w: collection %q", ErrNotFound, name)
	}
	delete(s.collections, name)
	return s.saveLocked()
}

// Upsert inserts or replaces vectors in a collection. All vectors are
// validated before any are applied.
func (s *Store) Upsert(name string, vectors []VectorInput) (int, error) {
	if len(vectors) == 0 {
		return 0, fmt.Errorf("%w: vectors must not be empty", ErrInvalid)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	c, ok := s.collections[name]
	if !ok {
		return 0, fmt.Errorf("%w: collection %q", ErrNotFound, name)
	}
	seen := make(map[string]struct{}, len(vectors))
	for i, v := range vectors {
		if v.ID == "" {
			return 0, fmt.Errorf("%w: vectors[%d].id must not be empty", ErrInvalid, i)
		}
		if _, dup := seen[v.ID]; dup {
			return 0, fmt.Errorf("%w: duplicate id %q in batch", ErrInvalid, v.ID)
		}
		seen[v.ID] = struct{}{}
		if len(v.Vector) != c.Dimension {
			return 0, fmt.Errorf("%w: vectors[%d] has dimension %d, collection expects %d", ErrInvalid, i, len(v.Vector), c.Dimension)
		}
	}
	for _, v := range vectors {
		if err := c.Index.Upsert(v.ID, v.Vector, v.Metadata); err != nil {
			return 0, fmt.Errorf("%w: %v", ErrInvalid, err)
		}
	}
	if err := s.saveLocked(); err != nil {
		return 0, err
	}
	return len(vectors), nil
}

// DeleteVector removes one vector.
func (s *Store) DeleteVector(name, id string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	c, ok := s.collections[name]
	if !ok {
		return fmt.Errorf("%w: collection %q", ErrNotFound, name)
	}
	if err := c.Index.Delete(id); err != nil {
		return fmt.Errorf("%w: %v", ErrNotFound, err)
	}
	return s.saveLocked()
}

// Search runs an approximate nearest-neighbour query.
func (s *Store) Search(name string, req SearchRequest) ([]hnsw.Result, error) {
	if req.K <= 0 {
		return nil, fmt.Errorf("%w: k must be > 0", ErrInvalid)
	}
	if req.K > 1000 {
		return nil, fmt.Errorf("%w: k must be <= 1000", ErrInvalid)
	}
	filter, err := CompileFilter(req.Filter)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrInvalid, err)
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	c, ok := s.collections[name]
	if !ok {
		return nil, fmt.Errorf("%w: collection %q", ErrNotFound, name)
	}
	res, err := c.Index.Search(req.Vector, req.K, req.Ef, filter)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrInvalid, err)
	}
	if res == nil {
		res = []hnsw.Result{}
	}
	return res, nil
}

// Save writes the snapshot atomically.
func (s *Store) Save() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.saveLocked()
}

type diskCollection struct {
	Name      string
	Dimension int
	Metric    hnsw.Metric
	CreatedAt time.Time
	Index     hnsw.SnapshotData
}

type diskSnapshot struct {
	Collections []diskCollection
}

func (s *Store) saveLocked() error {
	if s.path == "" {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(s.path), 0o755); err != nil {
		return err
	}
	names := make([]string, 0, len(s.collections))
	for name := range s.collections {
		names = append(names, name)
	}
	sort.Strings(names)
	snap := diskSnapshot{Collections: make([]diskCollection, 0, len(names))}
	for _, name := range names {
		c := s.collections[name]
		snap.Collections = append(snap.Collections, diskCollection{
			Name: c.Name, Dimension: c.Dimension, Metric: c.Metric, CreatedAt: c.CreatedAt,
			Index: c.Index.Snapshot(),
		})
	}
	tmp, err := os.CreateTemp(filepath.Dir(s.path), ".veclite-snapshot-*")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	defer os.Remove(tmpName)
	if _, err := tmp.WriteString(snapshotMagic); err != nil {
		tmp.Close()
		return err
	}
	enc := gob.NewEncoder(tmp)
	if err := enc.Encode(snap); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Sync(); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpName, s.path); err != nil {
		return err
	}
	if dir, err := os.Open(filepath.Dir(s.path)); err == nil {
		_ = dir.Sync()
		_ = dir.Close()
	}
	return nil
}

func (s *Store) load() error {
	f, err := os.Open(s.path)
	if err != nil {
		return err
	}
	defer f.Close()
	buf := make([]byte, len(snapshotMagic))
	if _, err := f.Read(buf); err != nil {
		return fmt.Errorf("read snapshot header: %w", err)
	}
	if string(buf) != snapshotMagic {
		return errors.New("not a veclite snapshot (bad header)")
	}
	var snap diskSnapshot
	if err := gob.NewDecoder(f).Decode(&snap); err != nil {
		return fmt.Errorf("decode snapshot: %w", err)
	}
	collections := make(map[string]*Collection, len(snap.Collections))
	for _, dc := range snap.Collections {
		if err := validateName(dc.Name); err != nil {
			return err
		}
		ix, err := hnsw.Restore(dc.Index)
		if err != nil {
			return fmt.Errorf("restore collection %q: %w", dc.Name, err)
		}
		collections[dc.Name] = &Collection{
			Name: dc.Name, Dimension: dc.Dimension, Metric: dc.Metric,
			CreatedAt: dc.CreatedAt, Index: ix,
		}
	}
	s.collections = collections
	return nil
}

// NormalizeID trims whitespace and rejects control characters.
func NormalizeID(id string) (string, error) {
	id = strings.TrimSpace(id)
	if id == "" || len(id) > 256 {
		return "", errors.New("id must be 1-256 characters")
	}
	for _, r := range id {
		if r < 0x20 {
			return "", errors.New("id must not contain control characters")
		}
	}
	return id, nil
}
