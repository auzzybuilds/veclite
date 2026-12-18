FROM golang:1.23-alpine AS build
WORKDIR /src
COPY go.mod ./
COPY . .
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /out/veclite ./cmd/veclite \
 && CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /out/vecbench ./cmd/vecbench

FROM alpine:3.20
RUN adduser -D -u 10001 veclite \
 && mkdir -p /data \
 && chown veclite:veclite /data
COPY --from=build /out/veclite /out/vecbench /usr/local/bin/
USER veclite
WORKDIR /app
VOLUME ["/data"]
EXPOSE 8080
ENV VECLITE_ADDR=0.0.0.0:8080 VECLITE_DATA=/data
ENTRYPOINT ["/usr/local/bin/veclite"]
