package hnsw

import (
	"fmt"
	"math"
	"math/rand"
	"sync"
	"testing"
)

func randomClustered(rng *rand.Rand, n, dim, clusters int) (ids []string, vecs [][]float64) {
	centers := make([][]float64, clusters)
	for c := range centers {
		centers[c] = make([]float64, dim)
		for d := 0; d < dim; d++ {
			centers[c][d] = rng.NormFloat64()
		}
	}
	ids = make([]string, n)
	vecs = make([][]float64, n)
	for i := 0; i < n; i++ {
		center := centers[i%clusters]
		v := make([]float64, dim)
		for d := 0; d < dim; d++ {
			v[d] = center[d] + 0.35*rng.NormFloat64()
		}
		ids[i] = fmt.Sprintf("v-%05d", i)
		vecs[i] = v
	}
	return ids, vecs
}

func TestNewValidation(t *testing.T) {
	if _, err := New(0, DefaultConfig()); err == nil {
		t.Fatal("expected error for zero dimension")
	}
	if _, err := New(3, Config{M: 1}); err == nil {
		t.Fatal("expected error for M < 2")
	}
	if _, err := New(3, Config{Metric: "jaccard"}); err == nil {
		t.Fatal("expected error for unknown metric")
	}
	ix, err := New(3, Config{})
	if err != nil {
		t.Fatal(err)
	}
	if ix.Config().M != 16 || ix.Config().EfConstruction != 200 || ix.Config().Metric != Cosine {
		t.Fatalf("defaults not applied: %+v", ix.Config())
	}
}

func TestUpsertAndSearchExactSmall(t *testing.T) {
	ix, _ := New(2, Config{M: 4, EfConstruction: 50, EfSearch: 32})
	vectors := map[string][]float64{
		"a": {1, 0}, "b": {0, 1}, "c": {-1, 0}, "d": {0, -1}, "e": {0.9, 0.1},
	}
	for id, v := range vectors {
		if err := ix.Upsert(id, v, map[string]any{"id": id}); err != nil {
			t.Fatal(err)
		}
	}
	res, err := ix.Search([]float64{1, 0}, 1, 32, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(res) != 1 || res[0].ID != "a" {
		t.Fatalf("want a, got %+v", res)
	}
	if res[0].Metadata["id"] != "a" {
		t.Fatalf("metadata not preserved: %+v", res[0].Metadata)
	}
	if math.Abs(res[0].Score-1) > 1e-9 {
		t.Fatalf("expected cosine score 1, got %v", res[0].Score)
	}
	// Opposite vector has score -1.
	res, _ = ix.Search([]float64{1, 0}, 5, 32, nil)
	if len(res) != 5 {
		t.Fatalf("want 5 results, got %d", len(res))
	}
	last := res[len(res)-1]
	if last.ID != "c" || math.Abs(last.Score-(-1)) > 1e-9 {
		t.Fatalf("expected c with score -1 last, got %+v", last)
	}
}

func TestRecallAgainstBruteForce(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	ids, vecs := randomClustered(rng, 2000, 32, 40)
	ix, err := New(32, Config{M: 16, EfConstruction: 100, EfSearch: 64, Seed: 42, Metric: Cosine})
	if err != nil {
		t.Fatal(err)
	}
	for i, id := range ids {
		if err := ix.Upsert(id, vecs[i], nil); err != nil {
			t.Fatal(err)
		}
	}
	if ix.Len() != 2000 {
		t.Fatalf("want 2000 vectors, got %d", ix.Len())
	}
	queries := 60
	var approxIDs, exactIDs [][]string
	for q := 0; q < queries; q++ {
		query := make([]float64, 32)
		for d := range query {
			query[d] = rng.NormFloat64()
		}
		approx, err := ix.Search(query, 10, 64, nil)
		if err != nil {
			t.Fatal(err)
		}
		exact, err := ix.BruteForceSearch(query, 10, nil)
		if err != nil {
			t.Fatal(err)
		}
		aIDs := make([]string, len(approx))
		for i, r := range approx {
			aIDs[i] = r.ID
		}
		eIDs := make([]string, len(exact))
		for i, r := range exact {
			eIDs[i] = r.ID
		}
		approxIDs = append(approxIDs, aIDs)
		exactIDs = append(exactIDs, eIDs)
	}
	recall := RecallAtK(approxIDs, exactIDs)
	t.Logf("recall@10 = %.4f on 2000x32 (efSearch=64)", recall)
	if recall < 0.90 {
		t.Fatalf("recall@10 %.4f below 0.90 threshold", recall)
	}
}

func TestUpsertReplacesVector(t *testing.T) {
	ix, _ := New(2, Config{M: 4, EfConstruction: 40, EfSearch: 32})
	_ = ix.Upsert("x", []float64{1, 0}, map[string]any{"v": 1})
	_ = ix.Upsert("y", []float64{0, 1}, nil)
	if err := ix.Upsert("x", []float64{0, 1}, map[string]any{"v": 2}); err != nil {
		t.Fatal(err)
	}
	if ix.Len() != 2 {
		t.Fatalf("want 2 live vectors after replace, got %d", ix.Len())
	}
	res, err := ix.Search([]float64{0, 1}, 2, 32, nil)
	if err != nil {
		t.Fatal(err)
	}
	foundX := false
	for _, r := range res {
		if r.ID == "x" {
			foundX = true
			if r.Metadata["v"].(float64) != 2 {
				t.Fatalf("metadata not updated: %+v", r.Metadata)
			}
			if math.Abs(r.Score-1) > 1e-9 {
				t.Fatalf("x should now match (0,1), score=%v", r.Score)
			}
		}
	}
	if !foundX {
		t.Fatalf("updated vector x missing from results: %+v", res)
	}
	if err := ix.Upsert("x", []float64{1, 0}, map[string]any{"v": 3}); err != nil {
		t.Fatal(err)
	}
	if ix.Stats().Deleted != 2 {
		t.Fatalf("expected 2 tombstones for x, got %+v", ix.Stats())
	}
}

func TestDelete(t *testing.T) {
	ix, _ := New(2, Config{M: 4, EfConstruction: 40, EfSearch: 32})
	for i := 0; i < 10; i++ {
		_ = ix.Upsert(fmt.Sprintf("id-%d", i), []float64{float64(i), 1}, nil)
	}
	if err := ix.Delete("id-5"); err != nil {
		t.Fatal(err)
	}
	if err := ix.Delete("id-5"); err == nil {
		t.Fatal("expected error deleting already deleted vector")
	}
	if err := ix.Delete("missing"); err == nil {
		t.Fatal("expected error deleting unknown vector")
	}
	if ix.Len() != 9 {
		t.Fatalf("want 9 live, got %d", ix.Len())
	}
	res, _ := ix.Search([]float64{5, 1}, 10, 64, nil)
	for _, r := range res {
		if r.ID == "id-5" {
			t.Fatalf("deleted vector returned: %+v", res)
		}
	}
}

func TestSearchWithFilter(t *testing.T) {
	ix, _ := New(2, Config{M: 4, EfConstruction: 40, EfSearch: 32})
	for i := 0; i < 30; i++ {
		meta := map[string]any{"group": "even"}
		if i%2 == 1 {
			meta["group"] = "odd"
		}
		meta["n"] = i
		_ = ix.Upsert(fmt.Sprintf("id-%d", i), []float64{float64(i), 1}, meta)
	}
	res, err := ix.Search([]float64{10, 1}, 5, 64, func(_ string, md map[string]any) bool {
		g, _ := md["group"].(string)
		return g == "odd"
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(res) == 0 {
		t.Fatal("no filtered results")
	}
	for _, r := range res {
		if r.Metadata["group"] != "odd" {
			t.Fatalf("filter leaked non-matching result: %+v", r)
		}
	}
}

func TestErrorsAndEdgeCases(t *testing.T) {
	ix, _ := New(3, Config{M: 4})
	// Empty index.
	res, err := ix.Search([]float64{1, 0, 0}, 5, 16, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(res) != 0 {
		t.Fatalf("want empty results, got %d", len(res))
	}
	if err := ix.Upsert("a", []float64{1, 2}, nil); err == nil {
		t.Fatal("expected dimension error on upsert")
	}
	if err := ix.Upsert("", []float64{1, 2, 3}, nil); err == nil {
		t.Fatal("expected error on empty id")
	}
	if err := ix.Upsert("a", []float64{math.NaN(), 0, 0}, nil); err == nil {
		t.Fatal("expected error on NaN vector")
	}
	if _, err := ix.Search([]float64{1, 2}, 1, 16, nil); err == nil {
		t.Fatal("expected dimension error on search")
	}
	if _, err := ix.Search([]float64{1, 0, 0}, 0, 16, nil); err == nil {
		t.Fatal("expected k error")
	}
	// Zero vector with cosine must not produce NaN.
	if err := ix.Upsert("zero", []float64{0, 0, 0}, nil); err != nil {
		t.Fatal(err)
	}
	if err := ix.Upsert("one", []float64{1, 0, 0}, nil); err != nil {
		t.Fatal(err)
	}
	res, err = ix.Search([]float64{0, 0, 0}, 2, 16, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range res {
		if math.IsNaN(r.Score) || math.IsInf(r.Score, 0) {
			t.Fatalf("non-finite score: %+v", r)
		}
	}
	// k larger than index size.
	res, _ = ix.Search([]float64{1, 0, 0}, 99, 16, nil)
	if len(res) != 2 {
		t.Fatalf("want 2 results, got %d", len(res))
	}
}

func TestAllMetrics(t *testing.T) {
	a := []float64{1, 0}
	b := []float64{2, 0}
	c := []float64{0, 1}
	if d := Distance(Euclidean, a, b); math.Abs(d-1) > 1e-9 {
		t.Fatalf("l2 distance = %v, want 1", d)
	}
	if d := Distance(Dot, a, b); math.Abs(d-(-2)) > 1e-9 {
		t.Fatalf("dot distance = %v, want -2", d)
	}
	if d := Distance(Cosine, a, b); math.Abs(d) > 1e-9 {
		t.Fatalf("cosine distance = %v, want 0", d)
	}
	if d := Distance(Cosine, a, c); math.Abs(d-1) > 1e-9 {
		t.Fatalf("cosine orthogonal = %v, want 1", d)
	}
	for _, metric := range []Metric{Cosine, Euclidean, Dot} {
		ix, err := New(2, Config{M: 4, EfConstruction: 40, EfSearch: 32, Metric: metric})
		if err != nil {
			t.Fatal(err)
		}
		_ = ix.Upsert("a", []float64{1, 0}, nil)
		_ = ix.Upsert("b", []float64{2, 0}, nil)
		_ = ix.Upsert("c", []float64{0, 1}, nil)
		res, err := ix.Search([]float64{1.5, 0}, 1, 32, nil)
		if err != nil || len(res) != 1 || res[0].ID == "c" {
			t.Fatalf("metric %s: unexpected result %+v err=%v", metric, res, err)
		}
	}
}

func TestSnapshotRestorePreservesSearch(t *testing.T) {
	rng := rand.New(rand.NewSource(11))
	ids, vecs := randomClustered(rng, 300, 8, 10)
	ix, _ := New(8, Config{M: 8, EfConstruction: 60, EfSearch: 48, Metric: Euclidean})
	for i, id := range ids {
		_ = ix.Upsert(id, vecs[i], map[string]any{"i": i})
	}
	_ = ix.Delete(ids[3])
	snap := ix.Snapshot()
	restored, err := Restore(snap)
	if err != nil {
		t.Fatal(err)
	}
	if restored.Len() != ix.Len() {
		t.Fatalf("restored len %d, want %d", restored.Len(), ix.Len())
	}
	query := make([]float64, 8)
	for d := range query {
		query[d] = rng.NormFloat64()
	}
	before, err := ix.Search(query, 5, 48, nil)
	if err != nil {
		t.Fatal(err)
	}
	after, err := restored.Search(query, 5, 48, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(before) != len(after) {
		t.Fatalf("result len changed: %d -> %d", len(before), len(after))
	}
	for i := range before {
		if before[i].ID != after[i].ID {
			t.Fatalf("result %d changed: %s -> %s", i, before[i].ID, after[i].ID)
		}
		if after[i].Metadata["i"] == nil {
			t.Fatalf("metadata lost for %s", after[i].ID)
		}
	}
	// Upserting a previously deleted id after restore must stay consistent.
	if err := restored.Upsert(ids[3], vecs[0], nil); err != nil {
		t.Fatal(err)
	}
	if restored.Len() != ix.Len()+1 {
		t.Fatalf("upsert after restore: len=%d want=%d", restored.Len(), ix.Len()+1)
	}
}

func TestConcurrentSearchAndUpsert(t *testing.T) {
	ix, _ := New(8, Config{M: 8, EfConstruction: 40, EfSearch: 32})
	rng := rand.New(rand.NewSource(99))
	for i := 0; i < 100; i++ {
		v := make([]float64, 8)
		for d := range v {
			v[d] = rng.NormFloat64()
		}
		_ = ix.Upsert(fmt.Sprintf("seed-%d", i), v, nil)
	}
	var wg sync.WaitGroup
	for w := 0; w < 6; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			local := rand.New(rand.NewSource(int64(w + 1)))
			for i := 0; i < 40; i++ {
				v := make([]float64, 8)
				for d := range v {
					v[d] = local.NormFloat64()
				}
				_ = ix.Upsert(fmt.Sprintf("w%d-%d", w, i), v, nil)
				if _, err := ix.Search(v, 5, 32, nil); err != nil {
					t.Errorf("search: %v", err)
				}
			}
		}(w)
	}
	wg.Wait()
	if ix.Len() != 340 {
		t.Fatalf("want 340 vectors, got %d", ix.Len())
	}
}
