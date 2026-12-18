package hnsw

import (
	"math/rand"
	"testing"
)

func benchIndex(b *testing.B, n, dim int) (*Index, [][]float64) {
	b.Helper()
	rng := rand.New(rand.NewSource(123))
	ids, vecs := randomClustered(rng, n, dim, 50)
	ix, err := New(dim, Config{M: 16, EfConstruction: 200, EfSearch: 64, Seed: 42})
	if err != nil {
		b.Fatal(err)
	}
	for i, id := range ids {
		if err := ix.Upsert(id, vecs[i], nil); err != nil {
			b.Fatal(err)
		}
	}
	return ix, vecs
}

func BenchmarkSearch10kDim64(b *testing.B) {
	ix, vecs := benchIndex(b, 10000, 64)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := ix.Search(vecs[i%len(vecs)], 10, 64, nil); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkInsert2kDim32(b *testing.B) {
	rng := rand.New(rand.NewSource(5))
	_, vecs := randomClustered(rng, 2000, 32, 20)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		ix, _ := New(32, Config{M: 16, EfConstruction: 100, Seed: int64(i + 1)})
		for j, v := range vecs {
			_ = ix.Upsert(string(rune(j))+"-"+string(rune(i)), v, nil)
		}
	}
}
