package hnsw

import (
	"errors"
	"fmt"
	"sort"
)

func errDim(got, want int) error {
	return fmt.Errorf("query dimension %d does not match index dimension %d", got, want)
}

func errK() error { return errors.New("k must be > 0") }

// BruteForceSearch computes the exact k nearest neighbours by scanning every
// live vector. It is used for recall measurements and as a correctness oracle.
func (ix *Index) BruteForceSearch(query []float64, k int, filter Filter) ([]Result, error) {
	if len(query) != ix.dim {
		return nil, errDim(len(query), ix.dim)
	}
	if k <= 0 {
		return nil, errK()
	}
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	all := make([]Result, 0, len(ix.nodes))
	for _, n := range ix.nodes {
		if n.Deleted {
			continue
		}
		if filter != nil && !filter(n.ID, n.Metadata) {
			continue
		}
		d := ix.distanceTo(query, n.Vector)
		all = append(all, Result{ID: n.ID, Score: scoreFromDistance(ix.cfg.Metric, d), Distance: d, Metadata: cloneMetadata(n.Metadata)})
	}
	sort.Slice(all, func(i, j int) bool {
		if all[i].Distance == all[j].Distance {
			return all[i].ID < all[j].ID
		}
		return all[i].Distance < all[j].Distance
	})
	if len(all) > k {
		all = all[:k]
	}
	return all, nil
}

// RecallAtK compares HNSW results with exact search and returns the fraction
// of true neighbours that were found, averaged over queries.
func RecallAtK(approx [][]string, exact [][]string) float64 {
	if len(exact) == 0 || len(approx) != len(exact) {
		return 0
	}
	var sum float64
	for i := range exact {
		if len(exact[i]) == 0 {
			continue
		}
		want := make(map[string]struct{}, len(exact[i]))
		for _, id := range exact[i] {
			want[id] = struct{}{}
		}
		hits := 0
		for _, id := range approx[i] {
			if _, ok := want[id]; ok {
				hits++
			}
		}
		sum += float64(hits) / float64(len(exact[i]))
	}
	return sum / float64(len(exact))
}
