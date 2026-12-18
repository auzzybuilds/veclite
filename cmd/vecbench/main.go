// Command vecbench builds a deterministic HNSW index and measures build time,
// memory, query latency, throughput and recall against exact search.
package main

import (
	"bytes"
	"encoding/gob"
	"encoding/json"
	"flag"
	"fmt"
	"math/rand"
	"os"
	"runtime"
	"sort"
	"time"

	"github.com/auzzybuilds/veclite/internal/hnsw"
)

type report struct {
	N                int               `json:"n"`
	Dim              int               `json:"dim"`
	Metric           string            `json:"metric"`
	M                int               `json:"m"`
	EfConstruction   int               `json:"ef_construction"`
	Queries          int               `json:"queries"`
	K                int               `json:"k"`
	Clusters         int               `json:"clusters"`
	Seed             int64             `json:"seed"`
	BuildMillis      float64           `json:"build_ms"`
	HeapDeltaBytes   uint64            `json:"heap_delta_bytes"`
	SnapshotBytes    int               `json:"snapshot_bytes"`
	Results          []efResult        `json:"results"`
	BruteForceMillis float64           `json:"bruteforce_ms"`
	Environment      map[string]string `json:"environment"`
}

type efResult struct {
	EfSearch       int     `json:"ef_search"`
	RecallAtK      float64 `json:"recall_at_k"`
	QPS            float64 `json:"qps"`
	P50Millis      float64 `json:"p50_ms"`
	P95Millis      float64 `json:"p95_ms"`
	AvgResultCount float64 `json:"avg_result_count"`
}

func main() {
	n := flag.Int("n", 10000, "number of vectors")
	dim := flag.Int("dim", 64, "vector dimension")
	metricName := flag.String("metric", "cosine", "distance metric: cosine, l2, dot")
	m := flag.Int("m", 16, "HNSW M")
	efConstruction := flag.Int("ef-construction", 200, "HNSW efConstruction")
	queries := flag.Int("queries", 200, "number of benchmark queries")
	k := flag.Int("k", 10, "neighbours to request")
	clusters := flag.Int("clusters", 100, "number of synthetic clusters")
	seed := flag.Int64("seed", 42, "random seed")
	asJSON := flag.Bool("json", false, "print JSON instead of markdown")
	flag.Parse()

	metric, err := hnsw.ParseMetric(*metricName)
	if err != nil {
		fmt.Fprintln(os.Stderr, "vecbench:", err)
		os.Exit(2)
	}
	if *n < 10 || *dim < 1 || *k < 1 || *queries < 1 {
		fmt.Fprintln(os.Stderr, "vecbench: n, dim, k and queries must be positive")
		os.Exit(2)
	}

	rng := rand.New(rand.NewSource(*seed))
	centers := make([][]float64, *clusters)
	for c := range centers {
		centers[c] = make([]float64, *dim)
		for d := 0; d < *dim; d++ {
			centers[c][d] = rng.NormFloat64()
		}
	}
	ids := make([]string, *n)
	vecs := make([][]float64, *n)
	for i := 0; i < *n; i++ {
		center := centers[i%*clusters]
		v := make([]float64, *dim)
		for d := 0; d < *dim; d++ {
			v[d] = center[d] + 0.35*rng.NormFloat64()
		}
		ids[i] = fmt.Sprintf("vec-%06d", i)
		vecs[i] = v
	}
	// Queries are independent Gaussian vectors, the same distribution as the
	// cluster centres, so they land between clusters and exercise recall.
	queryVecs := make([][]float64, *queries)
	for q := range queryVecs {
		qv := make([]float64, *dim)
		for d := 0; d < *dim; d++ {
			qv[d] = rng.NormFloat64()
		}
		queryVecs[q] = qv
	}

	runtime.GC()
	var before runtime.MemStats
	runtime.ReadMemStats(&before)

	ix, err := hnsw.New(*dim, hnsw.Config{M: *m, EfConstruction: *efConstruction, Seed: *seed, Metric: metric})
	if err != nil {
		fmt.Fprintln(os.Stderr, "vecbench:", err)
		os.Exit(1)
	}
	buildStart := time.Now()
	for i := range ids {
		if err := ix.Upsert(ids[i], vecs[i], map[string]any{"cluster": i % *clusters}); err != nil {
			fmt.Fprintln(os.Stderr, "vecbench:", err)
			os.Exit(1)
		}
	}
	buildDur := time.Since(buildStart)

	var after runtime.MemStats
	runtime.ReadMemStats(&after)
	heapDelta := uint64(0)
	if after.HeapAlloc > before.HeapAlloc {
		heapDelta = after.HeapAlloc - before.HeapAlloc
	}

	var snapBuf bytes.Buffer
	if err := gob.NewEncoder(&snapBuf).Encode(ix.Snapshot()); err != nil {
		fmt.Fprintln(os.Stderr, "vecbench: snapshot:", err)
		os.Exit(1)
	}

	// Exact results for recall.
	exactStart := time.Now()
	exactIDs := make([][]string, *queries)
	for q, qv := range queryVecs {
		res, err := ix.BruteForceSearch(qv, *k, nil)
		if err != nil {
			fmt.Fprintln(os.Stderr, "vecbench:", err)
			os.Exit(1)
		}
		row := make([]string, len(res))
		for i, r := range res {
			row[i] = r.ID
		}
		exactIDs[q] = row
	}
	exactDur := time.Since(exactStart)

	efValues := []int{32, 64, 128}
	var results []efResult
	for _, ef := range efValues {
		approxIDs := make([][]string, *queries)
		durations := make([]time.Duration, *queries)
		totalFound := 0
		totalStart := time.Now()
		for q, qv := range queryVecs {
			start := time.Now()
			res, err := ix.Search(qv, *k, ef, nil)
			durations[q] = time.Since(start)
			if err != nil {
				fmt.Fprintln(os.Stderr, "vecbench:", err)
				os.Exit(1)
			}
			row := make([]string, len(res))
			for i, r := range res {
				row[i] = r.ID
			}
			approxIDs[q] = row
			totalFound += len(res)
		}
		total := time.Since(totalStart)
		sort.Slice(durations, func(i, j int) bool { return durations[i] < durations[j] })
		qps := float64(*queries) / total.Seconds()
		results = append(results, efResult{
			EfSearch:       ef,
			RecallAtK:      hnsw.RecallAtK(approxIDs, exactIDs),
			QPS:            qps,
			P50Millis:      float64(durations[percentileIndex(len(durations), 0.50)].Microseconds()) / 1000,
			P95Millis:      float64(durations[percentileIndex(len(durations), 0.95)].Microseconds()) / 1000,
			AvgResultCount: float64(totalFound) / float64(*queries),
		})
	}

	rep := report{
		N: *n, Dim: *dim, Metric: string(metric), M: *m, EfConstruction: *efConstruction,
		Queries: *queries, K: *k, Clusters: *clusters, Seed: *seed,
		BuildMillis:      float64(buildDur.Microseconds()) / 1000,
		HeapDeltaBytes:   heapDelta,
		SnapshotBytes:    snapBuf.Len(),
		Results:          results,
		BruteForceMillis: float64(exactDur.Microseconds()) / 1000,
		Environment: map[string]string{
			"go":   runtime.Version(),
			"os":   runtime.GOOS + "/" + runtime.GOARCH,
			"cpus": fmt.Sprintf("%d", runtime.GOMAXPROCS(0)),
			"cpu":  cpuModel(),
		},
	}
	if *asJSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(rep)
		return
	}
	fmt.Printf("veclite vecbench: n=%d dim=%d metric=%s M=%d efConstruction=%d clusters=%d queries=%d k=%d seed=%d\n\n",
		rep.N, rep.Dim, rep.Metric, rep.M, rep.EfConstruction, rep.Clusters, rep.Queries, rep.K, rep.Seed)
	fmt.Printf("- Build: %.2f ms for %d vectors (%.0f vectors/s)\n", rep.BuildMillis, rep.N, float64(rep.N)/(rep.BuildMillis/1000))
	fmt.Printf("- Heap growth after build: %.2f MiB\n", float64(rep.HeapDeltaBytes)/(1024*1024))
	fmt.Printf("- Serialised snapshot: %.2f MiB\n", float64(rep.SnapshotBytes)/(1024*1024))
	fmt.Printf("- Exact brute force for %d queries: %.1f ms\n\n", rep.Queries, rep.BruteForceMillis)
	fmt.Printf("| efSearch | recall@%d | queries/s | p50 (ms) | p95 (ms) | avg results |\n", rep.K)
	fmt.Println("| ---: | ---: | ---: | ---: | ---: | ---: |")
	for _, r := range rep.Results {
		fmt.Printf("| %d | %.4f | %.1f | %.3f | %.3f | %.1f |\n", r.EfSearch, r.RecallAtK, r.QPS, r.P50Millis, r.P95Millis, r.AvgResultCount)
	}
	fmt.Printf("\nEnvironment: %s, %s, %d logical CPUs, %s\n", rep.Environment["os"], rep.Environment["go"], runtime.GOMAXPROCS(0), rep.Environment["cpu"])
}

func percentileIndex(n int, p float64) int {
	if n <= 1 {
		return 0
	}
	idx := int(float64(n-1) * p)
	if idx < 0 {
		return 0
	}
	if idx >= n {
		return n - 1
	}
	return idx
}

func cpuModel() string {
	b, err := os.ReadFile("/proc/cpuinfo")
	if err != nil {
		return "unknown"
	}
	for _, line := range bytes.Split(b, []byte("\n")) {
		if bytes.HasPrefix(line, []byte("model name")) {
			parts := bytes.SplitN(line, []byte(":"), 2)
			if len(parts) == 2 {
				return string(bytes.TrimSpace(parts[1]))
			}
		}
	}
	return "unknown"
}
