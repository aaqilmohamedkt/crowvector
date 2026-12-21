<div align="center">

# 🐦‍⬛ CrowVector

### A little Damon energy, a lot of graph theory — after dark. 🖤

**An HNSW vector search engine built from scratch in Rust.**
**Zero dependencies. Local-first. No cloud, no API key, no tracking.**

[![Rust](https://img.shields.io/badge/Rust-000000?style=for-the-badge&logo=rust&logoColor=white)](#)
[![Zero dependencies](https://img.shields.io/badge/dependencies-0-000000?style=for-the-badge)](#)
[![License: MIT](https://img.shields.io/badge/license-MIT-000000?style=for-the-badge)](LICENSE)

</div>

---

## Why

Vector search is the engine under semantic search, RAG, recommendations and
every AI assistant. CrowVector implements the hard part — the **HNSW
(Hierarchical Navigable Small World) graph** from Malkov & Yashunin (2016) —
from first principles, in pure Rust `std`, so you can read every line of how
approximate nearest-neighbor search actually works.

## Measured, not claimed

50,000 clustered vectors × 128 dimensions, release build:

```text
🐦‍⬛ CrowVector bench — 50000 vectors × 128 dims, 4 layers
  build:        16.65s  (3004 inserts/sec)
  HNSW query:   342.0 µs avg
  brute query:  15353.9 µs avg
  speedup:      44.9×
  recall@10:    0.995
  graph:        50000 nodes, 967766 edges, 19.4 avg degree
```

Reproduce it yourself: `cargo run --release -- bench 50000 128`
(recall is measured against exact brute-force search, in-process).

## Quick start

```bash
cargo run --release -- demo
cargo run --release -- bench 50000 128
cargo run --release -- index examples/docs.txt docs.cv
cargo run --release -- search docs.cv "nearest neighbor search" 3
```

```text
0.567  HNSW approximate nearest neighbor vector search graph
0.180  Semantic search embeddings retrieval augmented generation
0.115  Local first privacy no cloud no tracking
```

## Use it as a library

```rust
use crowvector::{embed_text, Index, Params};

let mut idx = Index::new(256, Params::default());
idx.insert("HNSW vector search is fast", embed_text("HNSW vector search is fast", 256));
idx.insert("Kerala monsoon rain", embed_text("Kerala monsoon rain", 256));

for hit in idx.search(&embed_text("fast nearest neighbor search", 256), 5) {
    println!("{:.3}  {}", hit.score, hit.label);
}
idx.save("index.cv")?;               // binary format + FNV-1a checksum
let idx = Index::load("index.cv")?;  // corrupt files are rejected
```

The index accepts vectors from **any** embedding model — bring OpenAI,
Cohere, sentence-transformers or your own. The built-in `embed_text` is a
deterministic signed feature-hashing embedder (unigrams + bigrams, log-TF)
for zero-setup local text search; it is lexical, not neural, and the README
will not pretend otherwise.

## How it works

```text
layer 3   ● ─────────────── ●            sparse express lanes
layer 2   ● ───── ● ─────── ● ─── ●
layer 1   ● ── ● ── ● ── ● ── ● ── ●
layer 0   ● ● ● ● ● ● ● ● ● ● ● ● ●     every vector lives here
          greedy descent → beam search (ef) → top-k by cosine
```

- **Multi-layer proximity graph** — each node's level is drawn from an
  exponential distribution (`ml = 1/ln(M)`), so upper layers stay sparse.
- **Beam search per layer** with a bounded candidate pool (`ef`), then
  greedy descent — logarithmic-ish query time instead of scanning everything.
- **Neighbor-selection heuristic** from the paper: an edge is kept only if
  the candidate is closer to the node than to any already-selected neighbor,
  keeping edges diverse instead of clustered in one direction.
- **Cosine similarity** via L2-normalized vectors (dot product = cosine).
- **Binary persistence** (`CVEC1` format) with an FNV-1a checksum —
  corrupt or truncated files fail loudly, never silently.
- **Deterministic** — seeded xorshift RNG, reproducible graphs and benches.

## Tuning

| Parameter | Default | Effect |
|---|---|---|
| `m` | 16 | Max neighbors per node (×2 on layer 0). Higher = recall ↑, memory/build ↑ |
| `ef_construction` | 100 | Build-time candidate pool. Higher = better graph, slower build |
| `ef_search` | 64 | Query-time candidate pool. Higher = recall ↑, latency ↑ |

## Honest limitations

- Single-threaded; no SIMD intrinsics (the compiler auto-vectorizes the dot product).
- No deletion/tombstones or metadata filtering yet — see roadmap.
- Built-in text embedding is lexical hashing, not a neural model.
- Insert throughput (~3k/sec at 128 dims) favors graph quality over build speed.

## Roadmap

- [ ] Metadata filtering during search
- [ ] Tombstone deletion + graph repair
- [ ] Parallel build / query with scoped threads
- [ ] Product quantization for memory compression
- [ ] HTTP server mode

## Tests

```bash
cargo test --release   # 6 tests: recall@10, persistence, corruption, text search
```

---

<div align="center">

Built by **Aaqil Mohamed** · MIT licensed · 🐦‍⬛

*Well, hello there. Thanks for stopping by — try not to get bitten by a bug. 🖤*

</div>
