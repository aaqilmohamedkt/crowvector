# Contributing to CrowVector 🐦‍⬛

Good first issues: metadata filtering, tombstone deletion, parallel query,
benchmarks on real embedding datasets.

Rules: zero dependencies stays zero, `cargo test --release` must pass,
and any algorithm change needs a recall@10 number before/after
(`cargo run --release -- bench 50000 128`).
