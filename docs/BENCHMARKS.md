# Benchmarks

All numbers are measured with the code in this repository. Nothing is estimated.

## Environment

- Date: 2026-12-18 (UTC)
- Machine: Linux x86_64 cloud VM, 2 logical CPUs, AMD Ryzen 7 3800X 8-Core Processor
- Go: go1.23.6 linux/amd64
- Datasets: deterministic synthetic clustered vectors (seed 42). Cluster centres and vectors are drawn from `N(0,1)`; each vector is its cluster centre plus `0.35 * N(0,1)` per dimension. Queries are independent `N(0,1)` vectors.
- Index parameters: `M=16`, `efConstruction=200`, cosine distance, `k=10`, 200 queries.
- Methodology: `cmd/vecbench` measures wall-clock build time, `runtime.MemStats` heap growth around the build after `runtime.GC()`, gob snapshot size, sequential query latency (p50/p95 over 200 queries), throughput (`queries / total search time`), and recall@10 against exact brute-force results computed in the same process. All traffic is in-process; no HTTP overhead is included.

## 10,000 vectors x 64 dimensions (100 clusters)

Command:

```bash
go run ./cmd/vecbench -n 10000 -dim 64 -queries 200 -k 10 -seed 42
```

Raw output (2026-12-18T22:02:10Z):

```text
veclite vecbench: n=10000 dim=64 metric=cosine M=16 efConstruction=200 clusters=100 queries=200 k=10 seed=42

- Build: 8634.41 ms for 10000 vectors (1158 vectors/s)
- Heap growth after build: 19.30 MiB
- Serialised snapshot: 6.67 MiB
- Exact brute force for 200 queries: 5456.7 ms

| efSearch | recall@10 | queries/s | p50 (ms) | p95 (ms) | avg results |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 0.8300 | 3681.1 | 0.252 | 0.413 | 10.0 |
| 64 | 0.9225 | 2729.5 | 0.354 | 0.528 | 10.0 |
| 128 | 0.9840 | 1681.3 | 0.588 | 0.828 | 10.0 |

Environment: linux/amd64, go1.23.6, 2 logical CPUs, AMD Ryzen 7 3800X 8-Core Processor
```

Exact search averaged about 27.3 ms per query (5,456.7 ms / 200), so `efSearch=64` is roughly 77x faster than brute force at 92.25% recall.

## 2,000 vectors x 32 dimensions (100 clusters)

Command:

```bash
go run ./cmd/vecbench -n 2000 -dim 32 -queries 200 -k 10 -seed 42
```

Raw output (2026-12-18T22:02:10Z):

```text
veclite vecbench: n=2000 dim=32 metric=cosine M=16 efConstruction=200 clusters=100 queries=200 k=10 seed=42

- Build: 869.64 ms for 2000 vectors (2300 vectors/s)
- Heap growth after build: 3.74 MiB
- Serialised snapshot: 0.78 MiB
- Exact brute force for 200 queries: 1177.2 ms

| efSearch | recall@10 | queries/s | p50 (ms) | p95 (ms) | avg results |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 0.9825 | 3243.7 | 0.121 | 1.500 | 10.0 |
| 64 | 0.9990 | 3098.2 | 0.179 | 0.509 | 10.0 |
| 128 | 1.0000 | 2512.3 | 0.280 | 0.555 | 10.0 |

Environment: linux/amd64, go1.23.6, 2 logical CPUs, AMD Ryzen 7 3800X 8-Core Processor
```

## Go microbenchmarks

Command:

```bash
go test -run '^$' -bench . -benchmem -benchtime=2s ./internal/hnsw/
```

Raw output (2026-12-18, same machine):

```text
goos: linux
goarch: amd64
pkg: github.com/verkstaddev/veclite/internal/hnsw
cpu: AMD Ryzen 7 3800X 8-Core Processor
BenchmarkSearch10kDim64-2   	   10000	    218705 ns/op	   20242 B/op	     424 allocs/op
BenchmarkInsert2kDim32-2    	       6	 421417756 ns/op	92763244 B/op	 1225664 allocs/op
PASS
ok  	github.com/verkstaddev/veclite/internal/hnsw	31.467s
```

`BenchmarkInsert2kDim32` builds a fresh 2,000-vector index once per iteration, so its ns/op is the whole build, not a single insert. `BenchmarkSearch10kDim64` measures one `Search(k=10, efSearch=64)` including result allocation.

## Notes and limits

- Numbers come from a shared 2-vCPU cloud VM and will vary on other hardware.
- The benchmark measures in-process search. HTTP API throughput was not separately benchmarked.
- Build time is dominated by `efConstruction=200`; lowering it speeds up inserts and usually lowers recall.
- The Docker image was not built or benchmarked in this environment because Docker is not installed.
