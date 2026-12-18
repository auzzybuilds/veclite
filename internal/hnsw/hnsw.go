// Package hnsw implements an in-memory Hierarchical Navigable Small World
// (HNSW) graph index for approximate nearest-neighbour vector search.
package hnsw

import (
	"container/heap"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"sort"
	"sync"
)

// Metric selects the distance function used by an index.
type Metric string

const (
	Cosine    Metric = "cosine"
	Euclidean Metric = "l2"
	Dot       Metric = "dot"
)

// ParseMetric validates a metric name.
func ParseMetric(s string) (Metric, error) {
	switch Metric(s) {
	case Cosine, Euclidean, Dot:
		return Metric(s), nil
	case "euclidean":
		return Euclidean, nil
	case "":
		return Cosine, nil
	default:
		return "", fmt.Errorf("unknown metric %q (want cosine, l2 or dot)", s)
	}
}

// Config holds the index parameters.
type Config struct {
	M              int
	EfConstruction int
	EfSearch       int
	Seed           int64
	Metric         Metric
}

// DefaultConfig returns sensible defaults.
func DefaultConfig() Config {
	return Config{M: 16, EfConstruction: 200, EfSearch: 64, Seed: 42, Metric: Cosine}
}

// Normalize fills zero values with defaults and validates ranges.
func (c Config) Normalize() (Config, error) {
	d := DefaultConfig()
	if c.M == 0 {
		c.M = d.M
	}
	if c.EfConstruction == 0 {
		c.EfConstruction = d.EfConstruction
	}
	if c.EfSearch == 0 {
		c.EfSearch = d.EfSearch
	}
	if c.Seed == 0 {
		c.Seed = d.Seed
	}
	if c.M < 2 {
		return c, errors.New("M must be >= 2")
	}
	if c.EfConstruction < 1 {
		return c, errors.New("efConstruction must be >= 1")
	}
	if c.EfSearch < 1 {
		return c, errors.New("efSearch must be >= 1")
	}
	if c.Metric == "" {
		c.Metric = Cosine
	}
	m, err := ParseMetric(string(c.Metric))
	if err != nil {
		return c, err
	}
	c.Metric = m
	return c, nil
}

// Node is one element in the graph. Deleted nodes stay in the graph as routing
// nodes but are skipped in results.
type Node struct {
	ID        string
	Vector    []float64
	Metadata  map[string]any
	Layer     int
	Neighbors [][]int
	Deleted   bool
}

// Result is one search hit. Score is higher-is-better: cosine similarity, dot
// product, or negative L2 distance.
type Result struct {
	ID       string         `json:"id"`
	Score    float64        `json:"score"`
	Distance float64        `json:"distance"`
	Metadata map[string]any `json:"metadata,omitempty"`
}

// Index is a concurrency-safe HNSW index.
type Index struct {
	mu       sync.RWMutex
	cfg      Config
	dim      int
	nodes    []*Node
	byID     map[string]int
	entry    int
	maxLayer int
	levelMul float64
	rng      *rand.Rand
}

// New creates an empty index. dimension must be > 0.
func New(dimension int, cfg Config) (*Index, error) {
	if dimension <= 0 {
		return nil, errors.New("dimension must be > 0")
	}
	cfg, err := cfg.Normalize()
	if err != nil {
		return nil, err
	}
	return &Index{
		cfg:      cfg,
		dim:      dimension,
		entry:    -1,
		maxLayer: -1,
		levelMul: 1 / math.Log(float64(cfg.M)),
		rng:      rand.New(rand.NewSource(cfg.Seed)),
		byID:     make(map[string]int),
	}, nil
}

// Config returns the effective configuration.
func (ix *Index) Config() Config { return ix.cfg }

// Dimension returns the vector dimension.
func (ix *Index) Dimension() int { return ix.dim }

// Len returns the number of live (non-deleted) vectors.
func (ix *Index) Len() int {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	n := 0
	for _, node := range ix.nodes {
		if !node.Deleted {
			n++
		}
	}
	return n
}

// Stats describes index internals.
type Stats struct {
	Count    int    `json:"count"`
	Nodes    int    `json:"nodes"`
	Deleted  int    `json:"deleted"`
	MaxLayer int    `json:"max_layer"`
	Entry    string `json:"entry,omitempty"`
	M        int    `json:"m"`
}

// Stats returns index statistics.
func (ix *Index) Stats() Stats {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	st := Stats{Nodes: len(ix.nodes), MaxLayer: ix.maxLayer, M: ix.cfg.M}
	for _, n := range ix.nodes {
		if n.Deleted {
			st.Deleted++
		} else {
			st.Count++
		}
	}
	if ix.entry >= 0 && ix.entry < len(ix.nodes) {
		st.Entry = ix.nodes[ix.entry].ID
	}
	return st
}

// Upsert inserts or replaces a vector. Replacing a vector tombstones the old
// node and inserts a fresh one, which keeps the graph consistent.
func (ix *Index) Upsert(id string, vector []float64, metadata map[string]any) error {
	if id == "" {
		return errors.New("id must not be empty")
	}
	if len(vector) != ix.dim {
		return fmt.Errorf("vector dimension %d does not match index dimension %d", len(vector), ix.dim)
	}
	for i, v := range vector {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return fmt.Errorf("vector contains non-finite value at index %d", i)
		}
	}
	vec := make([]float64, len(vector))
	copy(vec, vector)
	meta := cloneMetadata(metadata)

	ix.mu.Lock()
	defer ix.mu.Unlock()
	if old, ok := ix.byID[id]; ok {
		ix.nodes[old].Deleted = true
	}
	ix.insertLocked(id, vec, meta)
	return nil
}

func cloneMetadata(in map[string]any) map[string]any {
	if in == nil {
		return nil
	}
	b, err := json.Marshal(in)
	if err != nil {
		out := make(map[string]any, len(in))
		for k, v := range in {
			out[k] = v
		}
		return out
	}
	var out map[string]any
	if err := json.Unmarshal(b, &out); err != nil {
		return nil
	}
	return out
}

func (ix *Index) randomLayer() int {
	u := ix.rng.Float64()
	if u < 1e-12 {
		u = 1e-12
	}
	return int(-math.Log(u) * ix.levelMul)
}

func (ix *Index) insertLocked(id string, vec []float64, meta map[string]any) {
	layer := ix.randomLayer()
	node := &Node{ID: id, Vector: vec, Metadata: meta, Layer: layer}
	node.Neighbors = make([][]int, layer+1)
	idx := len(ix.nodes)
	ix.nodes = append(ix.nodes, node)
	ix.byID[id] = idx

	if ix.entry == -1 {
		ix.entry = idx
		ix.maxLayer = layer
		return
	}

	ep := ix.entry
	epDist := ix.distanceTo(node.Vector, ix.nodes[ep].Vector)
	// Greedy descent through layers above the new node's top layer.
	for lc := ix.maxLayer; lc > layer; lc-- {
		ep, epDist = ix.greedyClosest(node.Vector, ep, epDist, lc)
	}
	top := layer
	if top > ix.maxLayer {
		top = ix.maxLayer
	}
	maxM := ix.maxNeighbors()
	for lc := top; lc >= 0; lc-- {
		candidates := ix.searchLayer(node.Vector, []int{ep}, ix.cfg.EfConstruction, lc)
		selected := ix.selectNeighbors(node.Vector, candidates, ix.cfg.M)
		node.Neighbors[lc] = append(node.Neighbors[lc], selected...)
		for _, nIdx := range selected {
			neighbor := ix.nodes[nIdx]
			neighbor.Neighbors[lc] = append(neighbor.Neighbors[lc], idx)
			if len(neighbor.Neighbors[lc]) > maxM {
				ix.pruneNeighbors(nIdx, lc, maxM)
			}
			if nIdx == ix.entry {
				ep = nIdx
			}
		}
		if len(candidates) > 0 {
			ep = candidates[0].index
			epDist = candidates[0].dist
		}
	}
	if layer > ix.maxLayer {
		ix.entry = idx
		ix.maxLayer = layer
	}
}

func (ix *Index) maxNeighbors() int {
	if m := ix.cfg.M * 2; m > 0 {
		return m
	}
	return 2
}

func (ix *Index) greedyClosest(q []float64, ep int, epDist float64, layer int) (int, float64) {
	changed := true
	for changed {
		changed = false
		node := ix.nodes[ep]
		if layer >= len(node.Neighbors) {
			return ep, epDist
		}
		for _, n := range node.Neighbors[layer] {
			if n < 0 || n >= len(ix.nodes) {
				continue
			}
			d := ix.distanceTo(q, ix.nodes[n].Vector)
			if d < epDist {
				ep, epDist = n, d
				changed = true
			}
		}
	}
	return ep, epDist
}

type candidate struct {
	index int
	dist  float64
}

type minHeap []candidate

func (h minHeap) Len() int           { return len(h) }
func (h minHeap) Less(i, j int) bool { return h[i].dist < h[j].dist }
func (h minHeap) Swap(i, j int)      { h[i], h[j] = h[j], h[i] }
func (h *minHeap) Push(x any)        { *h = append(*h, x.(candidate)) }
func (h *minHeap) Pop() any          { old := *h; x := old[len(old)-1]; *h = old[:len(old)-1]; return x }

type maxHeap []candidate

func (h maxHeap) Len() int           { return len(h) }
func (h maxHeap) Less(i, j int) bool { return h[i].dist > h[j].dist }
func (h maxHeap) Swap(i, j int)      { h[i], h[j] = h[j], h[i] }
func (h *maxHeap) Push(x any)        { *h = append(*h, x.(candidate)) }
func (h *maxHeap) Pop() any          { old := *h; x := old[len(old)-1]; *h = old[:len(old)-1]; return x }

// searchLayer returns up to ef closest nodes to q at the given layer, sorted
// ascending by distance. Caller must hold ix.mu.
func (ix *Index) searchLayer(q []float64, entryPoints []int, ef int, layer int) []candidate {
	visited := make(map[int]struct{}, ef*4)
	cands := &minHeap{}
	results := &maxHeap{}
	heap.Init(cands)
	heap.Init(results)
	for _, ep := range entryPoints {
		if ep < 0 || ep >= len(ix.nodes) {
			continue
		}
		if _, ok := visited[ep]; ok {
			continue
		}
		visited[ep] = struct{}{}
		d := ix.distanceTo(q, ix.nodes[ep].Vector)
		heap.Push(cands, candidate{index: ep, dist: d})
		heap.Push(results, candidate{index: ep, dist: d})
	}
	for cands.Len() > 0 {
		c := heap.Pop(cands).(candidate)
		worst := results.Len() > 0 && c.dist > (*results)[0].dist
		if results.Len() >= ef && worst {
			break
		}
		node := ix.nodes[c.index]
		if layer >= len(node.Neighbors) {
			continue
		}
		for _, n := range node.Neighbors[layer] {
			if n < 0 || n >= len(ix.nodes) {
				continue
			}
			if _, ok := visited[n]; ok {
				continue
			}
			visited[n] = struct{}{}
			d := ix.distanceTo(q, ix.nodes[n].Vector)
			if results.Len() < ef {
				heap.Push(cands, candidate{index: n, dist: d})
				heap.Push(results, candidate{index: n, dist: d})
			} else if d < (*results)[0].dist {
				heap.Pop(results)
				heap.Push(cands, candidate{index: n, dist: d})
				heap.Push(results, candidate{index: n, dist: d})
			}
		}
	}
	out := make([]candidate, results.Len())
	for i := len(out) - 1; i >= 0; i-- {
		out[i] = heap.Pop(results).(candidate)
	}
	return out
}

// selectNeighbors applies the diversity heuristic from the HNSW paper, then
// fills remaining slots with the closest skipped candidates to keep the graph
// connected.
func (ix *Index) selectNeighbors(q []float64, candidates []candidate, m int) []int {
	if len(candidates) <= m {
		out := make([]int, len(candidates))
		for i, c := range candidates {
			out[i] = c.index
		}
		return out
	}
	selected := make([]int, 0, m)
	discarded := make([]candidate, 0, len(candidates))
	for _, c := range candidates {
		if len(selected) >= m {
			break
		}
		good := true
		for _, s := range selected {
			if ix.distanceBetween(c.index, s) < c.dist {
				good = false
				break
			}
		}
		if good {
			selected = append(selected, c.index)
		} else {
			discarded = append(discarded, c)
		}
	}
	for _, c := range discarded {
		if len(selected) >= m {
			break
		}
		selected = append(selected, c.index)
	}
	return selected
}

func (ix *Index) pruneNeighbors(nodeIdx, layer, maxM int) {
	node := ix.nodes[nodeIdx]
	if layer >= len(node.Neighbors) {
		return
	}
	seen := make(map[int]struct{}, len(node.Neighbors[layer]))
	unique := node.Neighbors[layer][:0]
	for _, n := range node.Neighbors[layer] {
		if n == nodeIdx || n < 0 || n >= len(ix.nodes) {
			continue
		}
		if _, ok := seen[n]; ok {
			continue
		}
		seen[n] = struct{}{}
		unique = append(unique, n)
	}
	cands := make([]candidate, 0, len(unique))
	for _, n := range unique {
		cands = append(cands, candidate{index: n, dist: ix.distanceTo(node.Vector, ix.nodes[n].Vector)})
	}
	sort.Slice(cands, func(i, j int) bool {
		if cands[i].dist == cands[j].dist {
			return cands[i].index < cands[j].index
		}
		return cands[i].dist < cands[j].dist
	})
	node.Neighbors[layer] = ix.selectNeighbors(node.Vector, cands, maxM)
}

func (ix *Index) distanceBetween(a, b int) float64 {
	return ix.distanceTo(ix.nodes[a].Vector, ix.nodes[b].Vector)
}

func (ix *Index) distanceTo(a, b []float64) float64 { return Distance(ix.cfg.Metric, a, b) }

// Distance returns a lower-is-better distance for the given metric.
func Distance(metric Metric, a, b []float64) float64 {
	switch metric {
	case Euclidean:
		var sum float64
		for i := range a {
			d := a[i] - b[i]
			sum += d * d
		}
		return math.Sqrt(sum)
	case Dot:
		var dot float64
		for i := range a {
			dot += a[i] * b[i]
		}
		return -dot
	default: // cosine distance
		var dot, na, nb float64
		for i := range a {
			dot += a[i] * b[i]
			na += a[i] * a[i]
			nb += b[i] * b[i]
		}
		if na == 0 || nb == 0 {
			return 1
		}
		sim := dot / (math.Sqrt(na) * math.Sqrt(nb))
		if sim > 1 {
			sim = 1
		} else if sim < -1 {
			sim = -1
		}
		return 1 - sim
	}
}

func scoreFromDistance(metric Metric, dist float64) float64 {
	switch metric {
	case Euclidean:
		return -dist
	case Dot:
		return -dist
	default:
		return 1 - dist
	}
}

// Delete marks a vector as deleted. It returns an error when the id is unknown
// or already deleted.
func (ix *Index) Delete(id string) error {
	ix.mu.Lock()
	defer ix.mu.Unlock()
	idx, ok := ix.byID[id]
	if !ok || ix.nodes[idx].Deleted {
		return fmt.Errorf("vector %q not found", id)
	}
	ix.nodes[idx].Deleted = true
	return nil
}

// Filter decides whether a node with the given metadata is a search candidate.
// A nil filter matches everything.
type Filter func(id string, metadata map[string]any) bool

// Search returns the k closest live nodes to query. efSearch <= 0 uses the
// index default.
func (ix *Index) Search(query []float64, k int, efSearch int, filter Filter) ([]Result, error) {
	if len(query) != ix.dim {
		return nil, fmt.Errorf("query dimension %d does not match index dimension %d", len(query), ix.dim)
	}
	for i, v := range query {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, fmt.Errorf("query contains non-finite value at index %d", i)
		}
	}
	if k <= 0 {
		return nil, errors.New("k must be > 0")
	}
	if efSearch <= 0 {
		efSearch = ix.cfg.EfSearch
	}
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	if ix.entry == -1 || len(ix.nodes) == 0 {
		return []Result{}, nil
	}
	ef := efSearch
	if ef < k {
		ef = k
	}
	ep := ix.entry
	epDist := ix.distanceTo(query, ix.nodes[ep].Vector)
	for lc := ix.maxLayer; lc > 0; lc-- {
		ep, epDist = ix.greedyClosest(query, ep, epDist, lc)
	}
	cands := ix.searchLayer(query, []int{ep}, ef, 0)
	out := make([]Result, 0, k)
	for _, c := range cands {
		node := ix.nodes[c.index]
		if node.Deleted {
			continue
		}
		if filter != nil && !filter(node.ID, node.Metadata) {
			continue
		}
		out = append(out, Result{
			ID:       node.ID,
			Score:    scoreFromDistance(ix.cfg.Metric, c.dist),
			Distance: c.dist,
			Metadata: cloneMetadata(node.Metadata),
		})
		if len(out) >= k {
			break
		}
	}
	return out, nil
}

// SnapshotData is a serialisable copy of the whole index.
type SnapshotData struct {
	Dimension int
	Config    Config
	Nodes     []Node
	EntryID   string
	MaxLayer  int
}

// Snapshot returns a deep copy of the index for persistence.
func (ix *Index) Snapshot() SnapshotData {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	snap := SnapshotData{Dimension: ix.dim, Config: ix.cfg, MaxLayer: ix.maxLayer}
	if ix.entry >= 0 && ix.entry < len(ix.nodes) {
		snap.EntryID = ix.nodes[ix.entry].ID
	}
	snap.Nodes = make([]Node, len(ix.nodes))
	for i, n := range ix.nodes {
		cp := *n
		cp.Vector = append([]float64(nil), n.Vector...)
		cp.Metadata = cloneMetadata(n.Metadata)
		cp.Neighbors = make([][]int, len(n.Neighbors))
		for l := range n.Neighbors {
			cp.Neighbors[l] = append([]int(nil), n.Neighbors[l]...)
		}
		snap.Nodes[i] = cp
	}
	return snap
}

// Restore rebuilds an index from a snapshot.
func Restore(snap SnapshotData) (*Index, error) {
	ix, err := New(snap.Dimension, snap.Config)
	if err != nil {
		return nil, err
	}
	if len(snap.Nodes) == 0 {
		return ix, nil
	}
	ix.nodes = make([]*Node, len(snap.Nodes))
	ix.byID = make(map[string]int, len(snap.Nodes))
	for i := range snap.Nodes {
		orig := snap.Nodes[i]
		cp := orig
		cp.Vector = append([]float64(nil), orig.Vector...)
		cp.Metadata = cloneMetadata(orig.Metadata)
		cp.Neighbors = make([][]int, len(orig.Neighbors))
		for l := range orig.Neighbors {
			cp.Neighbors[l] = append([]int(nil), orig.Neighbors[l]...)
		}
		ix.nodes[i] = &cp
		if !cp.Deleted {
			ix.byID[cp.ID] = i
		}
	}
	ix.maxLayer = snap.MaxLayer
	// Rebuild the deleted-id map too so re-upserting a deleted id tombstones
	// the right node.
	for i, n := range ix.nodes {
		if _, exists := ix.byID[n.ID]; !exists {
			// Keep the newest node per id; earlier snapshot order wins only if
			// no live node exists.
			ix.byID[n.ID] = i
		}
	}
	ix.entry = -1
	if snap.EntryID != "" {
		if idx, ok := ix.byID[snap.EntryID]; ok {
			ix.entry = idx
		}
	}
	if ix.entry == -1 {
		for i := len(ix.nodes) - 1; i >= 0; i-- {
			if !ix.nodes[i].Deleted {
				ix.entry = i
				break
			}
		}
	}
	if ix.entry != -1 && ix.entry >= len(ix.nodes) {
		ix.entry = -1
	}
	return ix, nil
}
