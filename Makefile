.PHONY: build test race bench vet fmt run snapshot clean

build:
	go build -o bin/veclite ./cmd/veclite
	go build -o bin/vecbench ./cmd/vecbench

test:
	go test -count=1 ./...

race:
	go test -race -count=1 ./...

vet:
	go vet ./...

fmt:
	gofmt -l .

bench:
	go run ./cmd/vecbench -n 10000 -dim 64 -queries 200 -k 10 -seed 42

run:
	go run ./cmd/veclite serve --addr 127.0.0.1:8080 --data ./data

snapshot:
	go run ./cmd/veclite

clean:
	rm -rf bin data
