# vendored grafana-plugin-sdk 0.5.0

A local copy of the crates.io package `grafana-plugin-sdk = "0.5.0"` with local fixes for frame deserialization, plugin shutdown and loopback query latency.

## Why vendored

Grafana serializes the frame JSON (`FrameJSON`) `schema.name` / `schema.refId` with
`omitempty`: when the frame name is empty (upstream frames from prometheus, testdata,
etc. always have an empty frame name), the `name` key is omitted entirely. The `Schema`
struct in SDK 0.5.0 declares both fields as required, so deserialization fails when
proxying queries through `/api/ds/query`:

```
query A failed: datasource query: failed to decode /api/ds/query response:
error decoding response body
```

(The Go backend is unaffected: the Go SDK's `json:"name,omitempty"` silently sets the
value to empty when deserializing missing fields.)

## Frame deserialization

The `Schema` struct in `src/data/frame/de.rs`:

```rust
#[serde(default)]
name: String,
#[serde(default)]
ref_id: String,
```

## Plugin shutdown

Grafana calls the HashiCorp go-plugin RPC `/plugin.GRPCController/Shutdown`
before waiting for the plugin process to exit. The controller in
`src/backend/controller.rs` acknowledges the empty request and signals tonic
to drain the server. The optional debug TCP shutdown handler remains available.

## Loopback query latency

The custom listener in `src/backend/mod.rs` sets `TCP_NODELAY` on each accepted
socket. Small gRPC responses could otherwise wait for a delayed ACK between
HTTP/2 frames. When upgrading the SDK, check the local Grafana query latency
distribution and the [K-means storage comparison](../../../docs/kmeans-storage-performance.md).

## When to remove

Once an upstream release supports these fixes, delete this directory and
the `[patch.crates-io]` section in `rsod/Cargo.toml`, and restore
`grafana-plugin-sdk = "<new version>"`.
