# Design

`veclite` is split into four packages with one-directional dependencies:

```text
cmd/veclite ─┐
cmd/vecbench ─┼─▶ internal/store ─▶ internal/hnsw
              └─▶ internal/api ───▶ internal/store ─▶ internal/hnsw
```

The HNSW index knows nothing about collections or HTTP. The store owns collections, filters and snapshots. The API is a thin JSON layer.

## HNSW index

### Structure

Each vector is a `Node` with an id, vector, metadata, maximum layer and one neighbour slice per layer. Nodes are appended to a slice; ids map to node indices. Layers are assigned at insert time with `floor(-ln(U) * 1/ln(M))`, so the expected number of nodes at layer `l` decays exponentially and the top layers act as an express lane for the greedy search.

The entry point is the node with the highest layer. `M` controls the neighbour budget. Layer 0 keeps up to `2M` neighbours; higher layers keep up to `M`.

### Insert

1. Assign a random layer.
2. Greedily descend from the entry point through all layers above the new node's layer.
3. At each layer from the new node's top layer to 0, run `searchLayer` with `efConstruction` to get candidates.
4. Select neighbours with the diversity heuristic: a candidate is kept only if it is closer to the new node than to every already-selected neighbour. Remaining slots are filled with the closest skipped candidates so the graph stays connected.
5. Add bidirectional edges and prune any neighbour whose list exceeds its budget with the same heuristic.

### Search

`Search(query, k, efSearch, filter)`:

1. Greedily descend through layers above 0.
2. Run a best-first search on layer 0 with `ef = max(efSearch, k)`. Two heaps are used: a min-heap of candidates to expand and a max-heap of the best `ef` results so far.
3. Walk the sorted candidates, skip tombstoned nodes and nodes that fail the filter, and return up to `k` results.

Distances are lower-is-better internally:
- cosine: `1 - cos_sim`, with zero vectors treated as distance 1
- L2: Euclidean distance
- dot: negative dot product

Results expose `score` as higher-is-better (cosine similarity, negative L2 distance, or dot product) and `distance` as the raw lower-is-better value.

### Deletes and updates

`Delete` marks a node as deleted. Deleted nodes still route traffic and keep edges valid. `Upsert` on an existing id marks the old node deleted and inserts a fresh node, so updated vectors never have stale links. `Len` and `Stats` separate live vectors from tombstones.

The index is protected by a `sync.RWMutex`. Searches take the read lock; inserts, upserts and deletes take the write lock. A search therefore sees a consistent graph snapshot.

### Complexity and edge cases

- Search is approximately `O(log N)` with graph constants driven by `M` and `efSearch`.
- Empty index, `k > count`, duplicate vectors, zero vectors and dimension mismatches are handled explicitly and tested.
- Non-finite vector values are rejected at upsert and search time.
- Recall is approximate. Tests compare against brute-force exact search and fail if recall@10 drops below 0.90 on the deterministic test set.

## Store and persistence

A `Store` owns a map of collections. Each collection fixes its dimension and metric at creation; vectors of another dimension are rejected before any are applied, so batch upserts are all-or-nothing.

### Filters

Filters compile once per search into a closure tree. Supported operators: equality, `$eq`, `$ne`, `$in`, `$nin`, `$gt`, `$gte`, `$lt`, `$lte`, `$exists`, `$and`, `$or`. Numbers are compared numerically across int, float and JSON-decoded values. Missing fields never match a condition (except `$exists: false`). Unknown operators and mismatched argument types return a validation error before search.

Filtering happens during result collection, after candidate traversal. That keeps the graph untouched and the code simple, but very selective filters can return fewer than `k` results because only `ef` candidates are inspected.

### Snapshots

The snapshot file starts with the ASCII header `VECLITE-SNAPSHOT-V1\n` followed by a gob-encoded list of collections. Each collection stores its name, dimension, metric, creation time and full `hnsw.SnapshotData` (nodes, vectors, metadata, neighbour lists, tombstone flags, entry id, max layer and config). The RNG state is not saved; restored indexes reuse the configured seed.

Saving writes to a temporary file in the same directory, calls `Sync`, closes it and renames it over the snapshot. The parent directory is synced too. A failed write leaves the previous snapshot intact. Loading rejects a file with the wrong header.

Every mutation calls `saveLocked` while holding the store lock, so the on-disk file always matches the applied state. This is a full rewrite per mutation: simple and crash-safe, but linear in total data size.

## HTTP API

The API uses Go 1.22+ `http.ServeMux` method patterns. It sets `X-Content-Type-Options: nosniff` and `Referrer-Policy: no-referrer`, limits request bodies to 8 MiB, requires `application/json` when a content type is sent, rejects trailing JSON tokens, and returns errors as `{"error":{"code":"...","message":"..."}}`.

Authentication is optional. When `VECLITE_API_KEY` is set, every `/collections` route requires the key in `X-API-Key` or `Authorization: Bearer`. The comparison is constant-time with respect to key contents. `/healthz` stays public for container health checks.

## Tradeoffs

| Decision | Benefit | Cost |
| --- | --- | --- |
| Pure Go, no dependencies | One static binary, builds anywhere | No SIMD distance kernels or battle-tested ANN library |
| In-memory HNSW | Simple, fast reads | RAM must hold the graph; no persistence-sized index |
| Tombstone deletes | No graph rebuild on delete/update | Dead vectors remain until a future compaction |
| Post-traversal filtering | Simple and predictable | Selective filters may return fewer than `k` results |
| Full snapshot per mutation | Crash-safe with minimal code | Write amplification grows with collection size |
| Float64 vectors | Precision and simple JSON | Twice the memory of float32 |
| Single store lock during writes | Easy consistency reasoning | Writes are serialized |

## What I would build next

1. Write-ahead log with periodic snapshot compaction and tombstone garbage collection.
2. `float32` storage with optional scalar quantization and a SIMD-friendly distance loop.
3. Filtered graph traversal or a pre-filter path for selective metadata.
4. Batch search endpoint and HTTP-level benchmarks.
5. Replication using a Raft log of collection mutations (see my `raftkv` project for the consensus layer).
