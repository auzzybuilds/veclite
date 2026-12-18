# API reference

Base URL for local runs: `http://127.0.0.1:8080`.

All request and response bodies are JSON. Send `Content-Type: application/json` on requests with a body. The body limit is 8 MiB.

Error shape:

```json
{"error": {"code": "invalid_request", "message": "..."}}
```

| Status | Code | Meaning |
| ---: | --- | --- |
| 400 | `invalid_request` / `invalid_json` | Validation failure, bad filter, dimension mismatch, malformed JSON |
| 401 | `unauthorized` | Missing or wrong API key when auth is enabled |
| 404 | `not_found` | Collection or vector does not exist |
| 409 | `already_exists` | Collection name is taken |
| 500 | `internal_error` | Unexpected server error |

If `VECLITE_API_KEY` is set, send the key in `X-API-Key: <key>` or `Authorization: Bearer <key>` on every route except `/healthz`.

## Endpoints

### `GET /healthz`

```bash
curl -s localhost:8080/healthz
# {"status":"ok"}
```

### `GET /collections`

```bash
curl -s localhost:8080/collections
```

```json
{"collections":[{"name":"docs","dimension":3,"metric":"cosine","count":3,"nodes":3,"deleted":0,"max_layer":1,"m":16,"created_at":"2026-12-18T22:00:00Z"}]}
```

### `POST /collections`

Create a collection. `name` uses letters, digits, `-` and `_` (max 64). `dimension` is 1-8192. `metric` is `cosine` (default), `l2` or `dot`. Optional tuning: `m` (default 16), `ef_construction` (default 200), `ef_search` (default 64), `seed` (default 42).

```bash
curl -s -X POST localhost:8080/collections \
  -H 'Content-Type: application/json' \
  -d '{"name":"docs","dimension":3,"metric":"cosine","m":16,"ef_construction":200,"ef_search":64}'
```

Returns `201` with the collection summary.

### `GET /collections/{name}`

Returns the collection summary. Same shape as items in `GET /collections`.

### `DELETE /collections/{name}`

Deletes the collection and its vectors. Returns `204` with no body, or `404` when missing.

### `POST /collections/{name}/vectors`

Upsert a batch of vectors. Each item needs `id`, `vector` (exactly the collection dimension) and optional `metadata` (object). Duplicate ids inside one batch are rejected. All items are validated before any are applied.

```bash
curl -s -X POST localhost:8080/collections/docs/vectors \
  -H 'Content-Type: application/json' \
  -d '{
    "vectors": [
      {"id":"go-guide","vector":[0.9,0.1,0.0],"metadata":{"lang":"go","year":2024}},
      {"id":"rust-guide","vector":[0.0,1.0,0.0],"metadata":{"lang":"rust","year":2021}}
    ]
  }'
# {"upserted":2}
```

Upserting an existing id replaces its vector and metadata.

### `DELETE /collections/{name}/vectors/{id}`

Deletes one vector. Returns `204`, or `404` when the collection or vector is missing.

### `POST /collections/{name}/search`

Body fields:

| Field | Type | Description |
| --- | --- | --- |
| `vector` | number[] | Query vector, same dimension as the collection |
| `k` | int | Number of results to return (1-1000, required) |
| `ef_search` | int | Search breadth; defaults to the collection setting (optional) |
| `filter` | object | Metadata filter (optional) |

```bash
curl -s -X POST localhost:8080/collections/docs/search \
  -H 'Content-Type: application/json' \
  -d '{"vector":[1,0,0],"k":2,"ef_search":64}'
```

```json
{
  "count": 2,
  "duration_ms": 0.08,
  "results": [
    {"id":"go-guide","score":0.9938837346736189,"distance":0.006116265326381113,"metadata":{"lang":"go","year":2024}},
    {"id":"rust-guide","score":0,"distance":1,"metadata":{"lang":"rust","year":2021}}
  ]
}
```

`score` is higher-is-better. `distance` is the internal lower-is-better distance. A filter that matches fewer than `k` candidates returns a smaller result list; it never pads with non-matching vectors.

### `GET /collections/{name}/stats`

Returns the collection summary: `count` (live vectors), `nodes` (including tombstones), `deleted`, `max_layer`, `m`, dimension, metric and creation time.

## Filter reference

| Example | Meaning |
| --- | --- |
| `{"lang":"go"}` | equality |
| `{"year":{"$gte":2020,"$lt":2025}}` | numeric range |
| `{"lang":{"$ne":"rust"}}` | not equal (field must exist) |
| `{"lang":{"$in":["go","rust"]}}` | one of |
| `{"lang":{"$nin":["draft"]}}` | none of |
| `{"archived":{"$exists":false}}` | field is absent |
| `{"$and":[{...},{...}]}` | all filters match |
| `{"$or":[{...},{...}]}` | any filter matches |
