package store

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"reflect"
	"strings"

	"github.com/auzzybuilds/veclite/internal/hnsw"
)

// CompileFilter turns a JSON-style filter into a predicate. Supported syntax:
//
//	{"source": "wiki"}                          equality
//	{"year": {"$gte": 2020, "$lt": 2025}}       numeric comparisons
//	{"tag": {"$in": ["go", "rust"]}}            membership
//	{"tag": {"$nin": ["draft"]}}                exclusion
//	{"source": {"$ne": "spam"}}                 inequality
//
// A top-level "$and" / "$or" array of filters is also supported. Fields that
// are missing from a vector's metadata never match. An empty filter matches
// every vector.
func CompileFilter(raw map[string]any) (hnsw.Filter, error) {
	if len(raw) == 0 {
		return nil, nil
	}
	pred, err := compileGroup(raw)
	if err != nil {
		return nil, err
	}
	return func(_ string, md map[string]any) bool {
		return pred(md)
	}, nil
}

type predicate func(md map[string]any) bool

func compileGroup(raw map[string]any) (predicate, error) {
	preds := make([]predicate, 0, len(raw))
	for k, v := range raw {
		switch k {
		case "$and", "$or":
			list, ok := v.([]any)
			if !ok || len(list) == 0 {
				return nil, fmt.Errorf("%s must be a non-empty array of filters", k)
			}
			subs := make([]predicate, 0, len(list))
			for i, item := range list {
				m, ok := item.(map[string]any)
				if !ok {
					return nil, fmt.Errorf("%s[%d] must be an object", k, i)
				}
				sub, err := compileGroup(m)
				if err != nil {
					return nil, err
				}
				subs = append(subs, sub)
			}
			op := k
			preds = append(preds, func(md map[string]any) bool {
				for _, sub := range subs {
					if sub(md) && op == "$or" {
						return true
					}
					if !sub(md) && op == "$and" {
						return false
					}
				}
				return op == "$and"
			})
		default:
			if strings.HasPrefix(k, "$") {
				return nil, fmt.Errorf("unknown top-level operator %q", k)
			}
			p, err := compileField(k, v)
			if err != nil {
				return nil, err
			}
			preds = append(preds, p)
		}
	}
	return func(md map[string]any) bool {
		for _, p := range preds {
			if !p(md) {
				return false
			}
		}
		return true
	}, nil
}

func compileField(field string, cond any) (predicate, error) {
	ops, isMap := cond.(map[string]any)
	if !isMap {
		return func(md map[string]any) bool {
			val, ok := md[field]
			return ok && valueEqual(val, cond)
		}, nil
	}
	if len(ops) == 0 {
		return func(md map[string]any) bool {
			val, ok := md[field]
			if !ok {
				return false
			}
			return valueEqual(val, ops)
		}, nil
	}
	// Distinguish an operator map from a plain object equality value.
	hasOp := false
	for k := range ops {
		if strings.HasPrefix(k, "$") {
			hasOp = true
			break
		}
	}
	if !hasOp {
		return func(md map[string]any) bool {
			val, ok := md[field]
			return ok && valueEqual(val, ops)
		}, nil
	}
	preds := make([]predicate, 0, len(ops))
	for op, arg := range ops {
		switch op {
		case "$eq":
			want := arg
			preds = append(preds, func(md map[string]any) bool {
				val, ok := md[field]
				return ok && valueEqual(val, want)
			})
		case "$ne":
			want := arg
			preds = append(preds, func(md map[string]any) bool {
				val, ok := md[field]
				return ok && !valueEqual(val, want)
			})
		case "$in", "$nin":
			list, err := toSlice(arg)
			if err != nil {
				return nil, fmt.Errorf("%s.%s: %w", field, op, err)
			}
			negate := op == "$nin"
			preds = append(preds, func(md map[string]any) bool {
				val, ok := md[field]
				if !ok {
					return false
				}
				found := false
				for _, item := range list {
					if valueEqual(val, item) {
						found = true
						break
					}
				}
				if negate {
					return !found
				}
				return found
			})
		case "$gt", "$gte", "$lt", "$lte":
			bound, ok := toFloat(arg)
			if !ok {
				return nil, fmt.Errorf("%s.%s must be a number", field, op)
			}
			preds = append(preds, func(md map[string]any) bool {
				val, ok := md[field]
				if !ok {
					return false
				}
				num, ok := toFloat(val)
				if !ok {
					return false
				}
				switch op {
				case "$gt":
					return num > bound
				case "$gte":
					return num >= bound
				case "$lt":
					return num < bound
				default:
					return num <= bound
				}
			})
		case "$exists":
			want, ok := arg.(bool)
			if !ok {
				return nil, fmt.Errorf("%s.$exists must be a boolean", field)
			}
			preds = append(preds, func(md map[string]any) bool {
				_, present := md[field]
				return present == want
			})
		default:
			return nil, fmt.Errorf("%s: unknown operator %q", field, op)
		}
	}
	return func(md map[string]any) bool {
		for _, p := range preds {
			if !p(md) {
				return false
			}
		}
		return true
	}, nil
}

func toSlice(v any) ([]any, error) {
	switch t := v.(type) {
	case []any:
		return t, nil
	case []string:
		out := make([]any, len(t))
		for i, s := range t {
			out[i] = s
		}
		return out, nil
	default:
		return nil, errors.New("value must be an array")
	}
}

func toFloat(v any) (float64, bool) {
	switch n := v.(type) {
	case float64:
		return n, true
	case float32:
		return float64(n), true
	case int:
		return float64(n), true
	case int64:
		return float64(n), true
	case json.Number:
		f, err := n.Float64()
		return f, err == nil
	default:
		return 0, false
	}
}

func valueEqual(a, b any) bool {
	if af, ok := toFloat(a); ok {
		if bf, ok2 := toFloat(b); ok2 {
			if math.IsNaN(af) || math.IsNaN(bf) {
				return false
			}
			return af == bf
		}
	}
	// Normalise JSON-decoded structures before comparing.
	aj, errA := json.Marshal(a)
	bj, errB := json.Marshal(b)
	if errA == nil && errB == nil {
		var av, bv any
		if json.Unmarshal(aj, &av) == nil && json.Unmarshal(bj, &bv) == nil {
			return reflect.DeepEqual(av, bv)
		}
	}
	return reflect.DeepEqual(a, b)
}
