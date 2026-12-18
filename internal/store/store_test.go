package store

import (
	"errors"
	"math"
	"math/rand"
	"path/filepath"
	"testing"
)

func ptr(v []float64) []float64 { return v }

func testVectors(t *testing.T, s *Store, name string, n, dim int) {
	t.Helper()
	vecs := make([]VectorInput, n)
	rng := rand.New(rand.NewSource(17))
	for i := 0; i < n; i++ {
		v := make([]float64, dim)
		for d := range v {
			v[d] = rng.NormFloat64()
		}
		meta := map[string]any{"group": "a", "n": i}
		if i%2 == 1 {
			meta["group"] = "b"
		}
		vecs[i] = VectorInput{ID: "id-" + string(rune('a'+i%26)) + "-" + itoa(i), Vector: v, Metadata: meta}
	}
	if _, err := s.Upsert(name, vecs); err != nil {
		t.Fatal(err)
	}
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var b [20]byte
	i := len(b)
	for n > 0 {
		i--
		b[i] = byte('0' + n%10)
		n /= 10
	}
	return string(b[i:])
}

func TestCreateAndListCollections(t *testing.T) {
	s, err := Open("")
	if err != nil {
		t.Fatal(err)
	}
	if err := s.CreateCollection("wiki", 4, "cosine", CollectionOptions{}); err != nil {
		t.Fatal(err)
	}
	if err := s.CreateCollection("wiki", 4, "cosine", CollectionOptions{}); !errors.Is(err, ErrExists) {
		t.Fatalf("want ErrExists, got %v", err)
	}
	if err := s.CreateCollection("bad name!", 4, "cosine", CollectionOptions{}); !errors.Is(err, ErrInvalid) {
		t.Fatalf("want ErrInvalid, got %v", err)
	}
	if err := s.CreateCollection("bad", 0, "cosine", CollectionOptions{}); !errors.Is(err, ErrInvalid) {
		t.Fatalf("want ErrInvalid for dimension 0, got %v", err)
	}
	if err := s.CreateCollection("bad", 4, "manhattan", CollectionOptions{}); !errors.Is(err, ErrInvalid) {
		t.Fatalf("want ErrInvalid for metric, got %v", err)
	}
	if err := s.CreateCollection("docs", 3, "l2", CollectionOptions{M: 8}); err != nil {
		t.Fatal(err)
	}
	list := s.ListCollections()
	if len(list) != 2 || list[0].Name != "docs" || list[1].Name != "wiki" {
		t.Fatalf("unexpected list: %+v", list)
	}
	info, err := s.GetCollection("wiki")
	if err != nil || info.Dimension != 4 || info.Metric != "cosine" || info.Count != 0 {
		t.Fatalf("unexpected info: %+v err=%v", info, err)
	}
	if err := s.DeleteCollection("wiki"); err != nil {
		t.Fatal(err)
	}
	if _, err := s.GetCollection("wiki"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("want ErrNotFound, got %v", err)
	}
	if err := s.DeleteCollection("missing"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("want ErrNotFound, got %v", err)
	}
}

func TestUpsertValidationAndSearch(t *testing.T) {
	s, _ := Open("")
	_ = s.CreateCollection("vec", 3, "cosine", CollectionOptions{})
	_, err := s.Upsert("vec", nil)
	if !errors.Is(err, ErrInvalid) {
		t.Fatalf("empty batch: %v", err)
	}
	_, err = s.Upsert("vec", []VectorInput{{ID: "", Vector: []float64{1, 0, 0}}})
	if !errors.Is(err, ErrInvalid) {
		t.Fatalf("empty id: %v", err)
	}
	_, err = s.Upsert("vec", []VectorInput{{ID: "a", Vector: []float64{1, 0}}})
	if !errors.Is(err, ErrInvalid) {
		t.Fatalf("wrong dim: %v", err)
	}
	_, err = s.Upsert("vec", []VectorInput{
		{ID: "a", Vector: []float64{1, 0, 0}},
		{ID: "a", Vector: []float64{0, 1, 0}},
	})
	if !errors.Is(err, ErrInvalid) {
		t.Fatalf("duplicate batch id: %v", err)
	}
	// Nothing should have been applied after a failed batch.
	info, _ := s.GetCollection("vec")
	if info.Count != 0 {
		t.Fatalf("failed batch partially applied: %+v", info)
	}
	n, err := s.Upsert("vec", []VectorInput{
		{ID: "a", Vector: []float64{1, 0, 0}, Metadata: map[string]any{"kind": "x", "year": 2021}},
		{ID: "b", Vector: []float64{0, 1, 0}, Metadata: map[string]any{"kind": "y", "year": 2024}},
		{ID: "c", Vector: []float64{0, 0, 1}, Metadata: map[string]any{"kind": "x", "year": 2019}},
	})
	if err != nil || n != 3 {
		t.Fatalf("upsert n=%d err=%v", n, err)
	}
	res, err := s.Search("vec", SearchRequest{Vector: []float64{1, 0, 0}, K: 2})
	if err != nil {
		t.Fatal(err)
	}
	if len(res) != 2 || res[0].ID != "a" {
		t.Fatalf("unexpected results: %+v", res)
	}
	if math.Abs(res[0].Score-1) > 1e-9 {
		t.Fatalf("score = %v", res[0].Score)
	}
	// Filter: kind = x.
	res, err = s.Search("vec", SearchRequest{Vector: []float64{0, 1, 0}, K: 2, Filter: map[string]any{"kind": "x"}})
	if err != nil {
		t.Fatal(err)
	}
	if len(res) != 2 {
		t.Fatalf("want 2 filtered results, got %d", len(res))
	}
	for _, r := range res {
		if r.Metadata["kind"] != "x" {
			t.Fatalf("filter failed: %+v", r)
		}
	}
	// Combined operator filter: kind=x AND year>=2020 -> a only.
	res, err = s.Search("vec", SearchRequest{Vector: []float64{0, 0, 1}, K: 5, Filter: map[string]any{
		"kind": "x", "year": map[string]any{"$gte": 2020},
	}})
	if err != nil {
		t.Fatal(err)
	}
	if len(res) != 1 || res[0].ID != "a" {
		t.Fatalf("unexpected operator results: %+v", res)
	}
	// $in filter.
	res, _ = s.Search("vec", SearchRequest{Vector: []float64{1, 0, 0}, K: 5, Filter: map[string]any{"kind": map[string]any{"$in": []any{"y"}}}})
	if len(res) != 1 || res[0].ID != "b" {
		t.Fatalf("unexpected $in results: %+v", res)
	}
	// $or filter.
	res, err = s.Search("vec", SearchRequest{Vector: []float64{1, 0, 0}, K: 5, Filter: map[string]any{
		"$or": []any{map[string]any{"kind": "y"}, map[string]any{"year": map[string]any{"$lt": 2020}}},
	}})
	if err != nil || len(res) != 2 {
		t.Fatalf("unexpected $or results: %+v err=%v", res, err)
	}
	// Delete.
	if err := s.DeleteVector("vec", "a"); err != nil {
		t.Fatal(err)
	}
	if err := s.DeleteVector("vec", "a"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("want NotFound, got %v", err)
	}
	res, _ = s.Search("vec", SearchRequest{Vector: []float64{1, 0, 0}, K: 3})
	for _, r := range res {
		if r.ID == "a" {
			t.Fatal("deleted vector returned")
		}
	}
	// Errors.
	if _, err := s.Search("nope", SearchRequest{Vector: []float64{1, 0, 0}, K: 1}); !errors.Is(err, ErrNotFound) {
		t.Fatalf("want NotFound, got %v", err)
	}
	if _, err := s.Search("vec", SearchRequest{Vector: []float64{1, 0, 0}, K: 0}); !errors.Is(err, ErrInvalid) {
		t.Fatalf("want Invalid k, got %v", err)
	}
	if _, err := s.Search("vec", SearchRequest{Vector: []float64{1, 0, 0}, K: 1, Filter: map[string]any{"kind": map[string]any{"$bogus": 1}}}); !errors.Is(err, ErrInvalid) {
		t.Fatalf("want Invalid filter, got %v", err)
	}
}

func TestFilterOperators(t *testing.T) {
	md := map[string]any{"kind": "x", "year": 2022, "score": 4.5, "tags": []any{"go", "db"}, "active": true}
	cases := []struct {
		filter map[string]any
		want   bool
	}{
		{map[string]any{}, true},
		{map[string]any{"kind": "x"}, true},
		{map[string]any{"kind": "y"}, false},
		{map[string]any{"missing": "x"}, false},
		{map[string]any{"missing": map[string]any{"$exists": false}}, true},
		{map[string]any{"kind": map[string]any{"$ne": "y"}}, true},
		{map[string]any{"kind": map[string]any{"$ne": "x"}}, false},
		{map[string]any{"kind": map[string]any{"$in": []any{"x", "z"}}}, true},
		{map[string]any{"kind": map[string]any{"$nin": []any{"x"}}}, false},
		{map[string]any{"year": map[string]any{"$gt": 2020, "$lte": 2022}}, true},
		{map[string]any{"year": map[string]any{"$lt": 2022}}, false},
		{map[string]any{"score": map[string]any{"$gte": 4.5}}, true},
		{map[string]any{"active": true}, true},
		{map[string]any{"$and": []any{map[string]any{"kind": "x"}, map[string]any{"year": 2022}}}, true},
		{map[string]any{"$or": []any{map[string]any{"kind": "z"}, map[string]any{"year": 2022}}}, true},
		{map[string]any{"$or": []any{map[string]any{"kind": "z"}, map[string]any{"year": 1999}}}, false},
	}
	for i, c := range cases {
		f, err := CompileFilter(c.filter)
		if err != nil {
			t.Fatalf("case %d: compile: %v", i, err)
		}
		got := true
		if f != nil {
			got = f("id", md)
		}
		if got != c.want {
			t.Errorf("case %d filter %v: got %v want %v", i, c.filter, got, c.want)
		}
	}
	if _, err := CompileFilter(map[string]any{"$or": []any{}}); err == nil {
		t.Error("expected error for empty $or")
	}
	if _, err := CompileFilter(map[string]any{"year": map[string]any{"$gt": "soon"}}); err == nil {
		t.Error("expected error for non-numeric bound")
	}
	if _, err := CompileFilter(map[string]any{"$bogus": 1}); err == nil {
		t.Error("expected error for unknown top-level operator")
	}
	if _, err := CompileFilter(map[string]any{"kind": map[string]any{"$in": "x"}}); err == nil {
		t.Error("expected error for non-array $in")
	}
}

func TestPersistenceRoundTrip(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "nested", "veclite.snapshot")
	s, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	_ = s.CreateCollection("docs", 8, "l2", CollectionOptions{M: 8, EfConstruction: 60})
	_ = s.CreateCollection("empty", 3, "dot", CollectionOptions{})
	testVectors(t, s, "docs", 120, 8)
	if _, err := s.Upsert("docs", []VectorInput{{ID: "extra", Vector: []float64{1, 2, 3, 4, 5, 6, 7, 8}, Metadata: map[string]any{"note": "persist me"}}}); err != nil {
		t.Fatal(err)
	}
	// Reopen from disk.
	s2, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	list := s2.ListCollections()
	if len(list) != 2 || list[0].Name != "docs" || list[0].Count != 121 || list[1].Name != "empty" {
		t.Fatalf("unexpected restored collections: %+v", list)
	}
	res, err := s2.Search("docs", SearchRequest{Vector: []float64{1, 2, 3, 4, 5, 6, 7, 8}, K: 1})
	if err != nil {
		t.Fatal(err)
	}
	if len(res) != 1 || res[0].ID != "extra" || res[0].Metadata["note"] != "persist me" {
		t.Fatalf("unexpected restored search: %+v", res)
	}
	// Restored index can still mutate and persist.
	if err := s2.DeleteVector("docs", "extra"); err != nil {
		t.Fatal(err)
	}
	s3, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	info, _ := s3.GetCollection("docs")
	if info.Count != 120 {
		t.Fatalf("want 120 after delete+reload, got %d", info.Count)
	}
}

func TestLoadRejectsBadSnapshot(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "bad.snapshot")
	if err := writeFile(path, "not a snapshot"); err != nil {
		t.Fatal(err)
	}
	if _, err := Open(path); err == nil {
		t.Fatal("expected error for corrupt snapshot")
	}
}

func writeFile(path, content string) error {
	// Kept tiny to avoid importing os in multiple tests.
	s, err := Open("")
	if err != nil {
		return err
	}
	s.path = path
	// Direct write through a standard library helper.
	return osWriteFile(path, []byte(content))
}

func TestNormalizeID(t *testing.T) {
	if id, err := NormalizeID("  hello "); err != nil || id != "hello" {
		t.Fatalf("got %q err=%v", id, err)
	}
	if _, err := NormalizeID("   "); err == nil {
		t.Fatal("expected error for blank id")
	}
	if _, err := NormalizeID("a\nb"); err == nil {
		t.Fatal("expected error for control character")
	}
}
