# veclite

[![CI](https://github.com/auzzybuilds/veclite/actions/workflows/ci.yml/badge.svg)](https://github.com/auzzybuilds/veclite/actions/workflows/ci.yml)
![Go](https://img.shields.io/badge/Go-1.23-00ADD8?logo=go&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

**An embeddable vector search engine in Go: in-memory HNSW index, metadata filters, atomic snapshots, HTTP API and a recall benchmark harness.**

`veclite` is a small, dependency-free vector database you can run as a library, a single static binary or a Docker container. It implements Hierarchical Navigable Small World (HNSW) graphs from scratch, supports cosine, L2 and dot-product distances, filters results on metadata, and persists collections to one snapshot file that is written atomically.

## Architecture

```mermaid
flowchart LR
    CLI[veclite CLI] --> HTTP[HTTP JSON API]
    SDK[Go library] --> STORE[store.Store]
    HTTP --> STORE
    STORE --> C1[Collection wiki]
    STORE --> C2[Collection docs]
    C1 --> HNSW[HNSW index\nlayers + neighbour lists]
    C2 --> HNSW
    STORE --> SNAP[(veclite.snapshot\natomic temp + rename)]
    BENCH[vecbench] --> HNSW
```

- **HNSW (`internal/hnsw`)** — layered proximity graph with configurable `M`, `efConstruction` and `efSearch`, a diversity neighbour-selection heuristic, tombstone deletes, vector upserts and a brute-force oracle for recall.
- **Store (`internal/store`)** — named collections, metadata filter compiler and versioned gob snapshots. Every mutation fsyncs a temp file and renames it over the old snapshot.
- **API (`internal/api`)** — JSON endpoints with strict decoding, 8 MiB body limit, JSON errors, optional API key and access logs.
- **CLI (`cmd/veclite`)** — serves the API with graceful shutdown; `cmd/vecbench` generates a deterministic clustered dataset and reports build time, memory, latency, throughput and recall.

## Quick start

Requires Go 1.23 or newer. There are no third-party dependencies.

```bash
go run ./cmd/veclite serve --addr 127.0.0.1:8080 --data ./data
```

Create a collection and insert three vectors:

```bash
curl -s localhost:8080/collections \
  -H 'Content-Type: application/json' \
  -d '{"name":"docs","dimension":3,"metric":"cosine"}'

curl -s localhost:8080/collections/docs/vectors \
  -H 'Content-Type: application/json' \
  -d '{
    "vectors": [
      {"id":"go-guide","vector":[0.9,0.1,0.0],"metadata":{"lang":"go","year":2024}},
      {"id":"rust-guide","vector":[0.0,1.0,0.0],"metadata":{"lang":"rust","year":2021}},
      {"id":"old-go-post","vector":[0.8,0.2,0.0],"metadata":{"lang":"go","year":2019}}
    ]
  }'
```

Search with a metadata filter (`lang` is `go` and `year >= 2020`):

```bash
curl -s localhost:8080/collections/docs/search \
  -H 'Content-Type: application/json' \
  -d '{
    "vector":[1,0,0],
    "k":2,
    "filter":{"lang":"go","year":{"$gte":2020}}
  }'
```

```json
{
  "count": 1,
  "results": [
    {"id":"go-guide","score":0.9938837346736189,"distance":0.006116265326381113,"metadata":{"lang":"go","year":2024}}
  ]
}
```

Other endpoints: `GET /healthz`, `GET /collections`, `GET /collections/{name}`, `DELETE /collections/{name}`, `DELETE /collections/docs/vectors/{id}`, `GET /collections/docs/stats`. See [docs/API.md](docs/API.md) for request and response details.

### Docker

```bash
docker compose up --build
curl -s localhost:8080/healthz
```

The compose file mounts a named volume at `/data` and persists `veclite.snapshot` there.

### Set an API key

```bash
VECLITE_API_KEY=change-me go run ./cmd/veclite
# then send X-API-Key: change-me or Authorization: Bearer change-me
```

`/healthz` never requires a key. Without `VECLITE_API_KEY` the server accepts unauthenticated requests, which is intended for local use only.

## Filter syntax

Filters are JSON objects that are compiled and checked against each candidate's metadata:

| Filter | Matches |
| --- | --- |
| `{"lang": "go"}` | `lang` equals `go` |
| `{"year": {"$gte": 2020, "$lt": 2025}}` | numeric range (`$gt`, `$gte`, `$lt`, `$lte`) |
| `{"lang": {"$ne": "rust"}}` | inequality |
| `{"lang": {"$in": ["go", "rust"]}}` | membership (`$nin` excludes) |
| `{"archived": {"$exists": false}}` | field presence |
| `{"$or": [{"lang": "go"}, {"year": 2024}]}` | boolean composition (`$and`, `$or`) |

Missing fields never match a field condition. Unknown operators, non-numeric range bounds and non-array `$in` values return a `400` before any search runs.

## Measured results

All numbers below come from `cmd/vecbench` on this machine, recorded on 2026-12-18. No numbers are estimated. Environment: Linux x86_64, Go 1.23.6, 2 logical CPUs of an AMD Ryzen 7 3800X, seed 42, `M=16`, `efConstruction=200`, 200 independent Gaussian queries, `k=10`, cosine distance. Raw output is in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

**10,000 vectors x 64 dimensions (100 clusters):** build 8.63 s (1,158 vectors/s), heap growth 19.30 MiB, snapshot 6.67 MiB.

| efSearch | recall@10 | queries/s | p50 | p95 |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 0.8300 | 3,681.1 | 0.252 ms | 0.413 ms |
| 64 | 0.9225 | 2,729.5 | 0.354 ms | 0.528 ms |
| 128 | 0.9840 | 1,681.3 | 0.588 ms | 0.828 ms |

Exact brute-force search for the same 200 queries took 5.46 s in total (about 27 ms per query), compared with 0.354 ms at `efSearch=64` for 92.25% recall.

**2,000 vectors x 32 dimensions:** build 0.87 s, snapshot 0.78 MiB.

| efSearch | recall@10 | queries/s | p50 | p95 |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 0.9825 | 3,243.7 | 0.121 ms | 1.500 ms |
| 64 | 0.9990 | 3,098.2 | 0.169 ms | 0.509 ms |
| 128 | 1.0000 | 2,512.3 | 0.280 ms | 0.555 ms |

Go microbenchmarks (`go test -run '^$' -bench . -benchmem -benchtime=2s ./internal/hnsw/`):

| Benchmark | Result | Allocation |
| --- | ---: | ---: |
| `BenchmarkSearch10kDim64` | 218,705 ns/op | 20,242 B/op, 424 allocs/op |
| `BenchmarkInsert2kDim32` (whole 2,000-vector build) | 421.4 ms/op | 92.8 MB/op |

Reproduce:

```bash
go run ./cmd/vecbench -n 10000 -dim 64 -queries 200 -k 10 -seed 42
go test -run '^$' -bench . -benchmem -benchtime=2s ./internal/hnsw/
```

## Tests

```bash
go test -race -count=1 ./...
```

21 test functions cover the index, store, HTTP API and filters:

- **HNSW:** recall vs brute force (0.9917 recall@10 in the test on 2,000 x 32 vectors at `efSearch=64`; the test fails below 0.90), exact top-1 results, all three metrics, upsert/replace semantics, tombstone deletes, filters, zero/NaN vectors, dimension errors, snapshot restore equality, concurrent readers and writers under the race detector.
- **Store:** collection CRUD and validation, all-or-nothing batch upserts, filter operators, atomic persistence and reload, corrupt snapshot rejection.
- **API:** collection and vector CRUD, filtered search, stats, JSON errors, content-type checks, body limit, API key auth (header and bearer), security headers.

A 3-node integration test for the HTTP cluster is not part of this repo; the API tests use `httptest`.

## Design tradeoffs and what I learned

- **Recall is a dial, not a constant.** Every extra HNSW neighbour list costs build time and memory. `efSearch` buys recall at query time; the 10k table shows 83% → 92% → 98% recall for 3,681 → 2,730 → 1,681 queries/s.
- **Deletes are tombstones.** Marking a node deleted keeps routing paths intact and avoids a graph rebuild. The cost is that the graph and snapshot keep the old vector until compaction, which is not implemented yet.
- **Upserts reinsert.** Replacing a vector marks the old node deleted and inserts a new one, so updates never leave stale edges to different vector values. `Stats.Deleted` and `Stats.Nodes` make this visible instead of hiding it.
- **Filters are applied after graph traversal.** Filtered search explores the normal candidate set and skips non-matching nodes; selective filters can return fewer than `k` results. Pre-filtering or filtered traversal would fix that but complicates routing.
- **One snapshot file is easy to operate.** Temp file + fsync + rename means a crash leaves either the old snapshot or the new one. It is a full rewrite on each mutation, which is fine for thousands of vectors and not for millions.
- **Determinism matters for tests.** A seeded RNG for layer assignment and synthetic datasets keeps recall tests and benchmark comparisons stable.

## Limitations

- The index lives in memory and serves one process. There is no replication, sharding or clustering.
- Persistence rewrites the whole snapshot on each mutation. There is no write-ahead log, background compaction or incremental persistence.
- Vectors are stored as `float64`; there is no quantization, product quantization or disk-only index.
- Filtered search does not pre-filter the graph, and HNSW is approximate: recall depends on data, `M`, `efConstruction` and `efSearch`.
- No range search, no sparse vectors, no batch search endpoint and no dynamic collection schema migration.
- Docker is not installed in the environment where this was built, so the Dockerfile and compose stack were not executed here. CI runs unit, race and API tests only.

## Documentation

- [docs/DESIGN.md](docs/DESIGN.md) — HNSW algorithm, concurrency, filters, persistence and tradeoffs
- [docs/API.md](docs/API.md) — endpoint reference with curl examples
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — methodology and raw recorded output

## License

MIT © 2026 Auzzy. See [LICENSE](LICENSE).
