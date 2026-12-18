package api

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"github.com/auzzybuilds/veclite/internal/store"
)

func newTestServer(t *testing.T, withKey bool) (*httptest.Server, string) {
	t.Helper()
	st, err := store.Open(filepath.Join(t.TempDir(), "snapshot"))
	if err != nil {
		t.Fatal(err)
	}
	key := ""
	if withKey {
		key = "test-api-key"
	}
	srv := New(st, key, log.New(io.Discard, "", 0))
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)
	return ts, key
}

func doJSON(t *testing.T, method, url, key string, body any) (int, map[string]any) {
	t.Helper()
	var buf io.Reader
	if body != nil {
		b, err := json.Marshal(body)
		if err != nil {
			t.Fatal(err)
		}
		buf = bytes.NewReader(b)
	}
	req, err := http.NewRequest(method, url, buf)
	if err != nil {
		t.Fatal(err)
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if key != "" {
		req.Header.Set("X-API-Key", key)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	var out map[string]any
	if len(raw) > 0 {
		if err := json.Unmarshal(raw, &out); err != nil {
			t.Fatalf("%s %s: invalid JSON %q: %v", method, url, raw, err)
		}
	}
	return resp.StatusCode, out
}

func TestHealthAndCollectionCRUD(t *testing.T) {
	ts, _ := newTestServer(t, false)
	code, body := doJSON(t, "GET", ts.URL+"/healthz", "", nil)
	if code != 200 || body["status"] != "ok" {
		t.Fatalf("health: %d %v", code, body)
	}
	code, body = doJSON(t, "POST", ts.URL+"/collections", "", map[string]any{"name": "wiki", "dimension": 4, "metric": "cosine", "m": 8})
	if code != 201 || body["name"] != "wiki" || body["dimension"].(float64) != 4 {
		t.Fatalf("create: %d %v", code, body)
	}
	code, _ = doJSON(t, "POST", ts.URL+"/collections", "", map[string]any{"name": "wiki", "dimension": 4})
	if code != 409 {
		t.Fatalf("duplicate create: want 409 got %d", code)
	}
	code, body = doJSON(t, "GET", ts.URL+"/collections", "", nil)
	if code != 200 || len(body["collections"].([]any)) != 1 {
		t.Fatalf("list: %d %v", code, body)
	}
	code, body = doJSON(t, "GET", ts.URL+"/collections/wiki", "", nil)
	if code != 200 || body["count"].(float64) != 0 {
		t.Fatalf("get: %d %v", code, body)
	}
	code, body = doJSON(t, "GET", ts.URL+"/collections/nope", "", nil)
	if code != 404 || body["error"].(map[string]any)["code"] != "not_found" {
		t.Fatalf("missing collection: %d %v", code, body)
	}
	code, _ = doJSON(t, "DELETE", ts.URL+"/collections/wiki", "", nil)
	if code != 204 {
		t.Fatalf("delete: %d", code)
	}
	code, _ = doJSON(t, "DELETE", ts.URL+"/collections/wiki", "", nil)
	if code != 404 {
		t.Fatalf("delete missing: %d", code)
	}
}

func TestUpsertSearchFilterDelete(t *testing.T) {
	ts, _ := newTestServer(t, false)
	doJSON(t, "POST", ts.URL+"/collections", "", map[string]any{"name": "docs", "dimension": 3, "metric": "cosine"})
	vecs := map[string]any{"vectors": []map[string]any{
		{"id": "a", "vector": []float64{1, 0, 0}, "metadata": map[string]any{"lang": "go", "year": 2024}},
		{"id": "b", "vector": []float64{0, 1, 0}, "metadata": map[string]any{"lang": "rust", "year": 2021}},
		{"id": "c", "vector": []float64{0.9, 0.1, 0}, "metadata": map[string]any{"lang": "go", "year": 2020}},
	}}
	code, body := doJSON(t, "POST", ts.URL+"/collections/docs/vectors", "", vecs)
	if code != 200 || body["upserted"].(float64) != 3 {
		t.Fatalf("upsert: %d %v", code, body)
	}
	code, body = doJSON(t, "POST", ts.URL+"/collections/docs/search", "", map[string]any{"vector": []float64{1, 0, 0}, "k": 2})
	if code != 200 || body["count"].(float64) != 2 {
		t.Fatalf("search: %d %v", code, body)
	}
	results := body["results"].([]any)
	first := results[0].(map[string]any)
	if first["id"] != "a" {
		t.Fatalf("first result = %v", first)
	}
	// Filter.
	code, body = doJSON(t, "POST", ts.URL+"/collections/docs/search", "", map[string]any{
		"vector": []float64{0, 1, 0}, "k": 5,
		"filter": map[string]any{"lang": "go", "year": map[string]any{"$gte": 2021}},
	})
	if code != 200 || body["count"].(float64) != 1 {
		t.Fatalf("filtered search: %d %v", code, body)
	}
	// Stats endpoint.
	code, body = doJSON(t, "GET", ts.URL+"/collections/docs/stats", "", nil)
	if code != 200 || body["count"].(float64) != 3 {
		t.Fatalf("stats: %d %v", code, body)
	}
	// Delete vector.
	code, _ = doJSON(t, "DELETE", ts.URL+"/collections/docs/vectors/a", "", nil)
	if code != 204 {
		t.Fatalf("delete vector: %d", code)
	}
	code, body = doJSON(t, "POST", ts.URL+"/collections/docs/search", "", map[string]any{"vector": []float64{1, 0, 0}, "k": 5})
	if code != 200 || body["count"].(float64) != 2 {
		t.Fatalf("after delete: %d %v", code, body)
	}
	// Bad requests.
	code, _ = doJSON(t, "POST", ts.URL+"/collections/docs/search", "", map[string]any{"vector": []float64{1, 0}, "k": 1})
	if code != 400 {
		t.Fatalf("dimension mismatch: want 400 got %d", code)
	}
	code, _ = doJSON(t, "POST", ts.URL+"/collections/docs/search", "", map[string]any{"vector": []float64{1, 0, 0}, "k": 1, "filter": map[string]any{"lang": map[string]any{"$bad": 1}}})
	if code != 400 {
		t.Fatalf("bad filter: want 400 got %d", code)
	}
	code, _ = doJSON(t, "POST", ts.URL+"/collections/docs/vectors", "", map[string]any{"vectors": []map[string]any{{"id": "x", "vector": []float64{1, 0}}}})
	if code != 400 {
		t.Fatalf("bad upsert: want 400 got %d", code)
	}
	code, _ = doJSON(t, "DELETE", ts.URL+"/collections/docs/vectors/missing", "", nil)
	if code != 404 {
		t.Fatalf("missing vector delete: want 404 got %d", code)
	}
}

func TestMalformedJSONAndBodyLimit(t *testing.T) {
	ts, _ := newTestServer(t, false)
	resp, err := http.Post(ts.URL+"/collections", "application/json", strings.NewReader("{bad"))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != 400 {
		t.Fatalf("malformed JSON: want 400 got %d", resp.StatusCode)
	}
	resp, err = http.Post(ts.URL+"/collections", "text/plain", strings.NewReader("{}"))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != 400 {
		t.Fatalf("wrong content type: want 400 got %d", resp.StatusCode)
	}
	// Oversized body.
	big := fmt.Sprintf(`{"name":"x","dimension":2,"padding":%q}`, strings.Repeat("a", maxBodyBytes+10))
	req, _ := http.NewRequest("POST", ts.URL+"/collections", strings.NewReader(big))
	req.Header.Set("Content-Type", "application/json")
	resp, err = http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != 400 && resp.StatusCode != 413 {
		t.Fatalf("oversized body: got %d", resp.StatusCode)
	}
}

func TestAPIKeyAuth(t *testing.T) {
	ts, key := newTestServer(t, true)
	code, _ := doJSON(t, "GET", ts.URL+"/collections", "", nil)
	if code != 401 {
		t.Fatalf("missing key: want 401 got %d", code)
	}
	code, _ = doJSON(t, "GET", ts.URL+"/collections", "wrong", nil)
	if code != 401 {
		t.Fatalf("wrong key: want 401 got %d", code)
	}
	code, _ = doJSON(t, "GET", ts.URL+"/healthz", "", nil)
	if code != 200 {
		t.Fatalf("health should not require key: got %d", code)
	}
	code, _ = doJSON(t, "GET", ts.URL+"/collections", key, nil)
	if code != 200 {
		t.Fatalf("valid key: want 200 got %d", code)
	}
	// Bearer header also works.
	req, _ := http.NewRequest("GET", ts.URL+"/collections", nil)
	req.Header.Set("Authorization", "Bearer "+key)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("bearer key: want 200 got %d", resp.StatusCode)
	}
}

func TestSecurityHeaders(t *testing.T) {
	ts, _ := newTestServer(t, false)
	resp, err := http.Get(ts.URL + "/healthz")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.Header.Get("X-Content-Type-Options") != "nosniff" {
		t.Fatalf("missing nosniff header: %v", resp.Header)
	}
	if resp.Header.Get("Referrer-Policy") != "no-referrer" {
		t.Fatalf("missing referrer policy: %v", resp.Header)
	}
}
