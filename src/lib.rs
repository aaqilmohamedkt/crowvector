//! CrowVector — an HNSW approximate-nearest-neighbor vector search engine,
//! implemented from scratch in pure Rust with zero dependencies.
//!
//! The graph algorithm follows Malkov & Yashunin, "Efficient and robust
//! approximate nearest neighbor search using Hierarchical Navigable Small
//! World graphs" (2016): a multi-layer proximity graph where upper layers
//! are sparse express lanes and layer 0 contains every vector.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};
use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;

/// Deterministic xorshift64* RNG — reproducible levels and benchmarks.
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self { Self(seed.max(1)) }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn next_f32(&mut self) -> f32 { (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32 }
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 { lo + self.next_f32() * (hi - lo) }
    /// Box–Muller normal sample.
    pub fn normal(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-9);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

#[derive(Clone, Debug)]
pub struct Node {
    pub label: String,
    pub vector: Vec<f32>, // L2-normalized, so cosine similarity == dot product
    pub neighbors: Vec<Vec<usize>>, // per layer
}

#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub m: usize,               // max neighbors per node above layer 0
    pub ef_construction: usize, // candidate pool size while building
    pub ef_search: usize,       // candidate pool size while querying
}
impl Default for Params {
    fn default() -> Self { Self { m: 16, ef_construction: 100, ef_search: 64 } }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Hit { pub id: usize, pub label: String, pub score: f32 }

fn normalize(v: &mut [f32]) {
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 { for x in v.iter_mut() { *x /= norm; } }
}
fn dot(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum() }

/// Candidate ordered by distance (1 - cosine). BinaryHeap is a max-heap,
/// so Ord is defined on distance directly; we wrap/reverse where needed.
#[derive(PartialEq)]
struct Cand { dist: f32, id: usize }
impl Eq for Cand {}
impl PartialOrd for Cand { fn partial_cmp(&self, o: &Self) -> Option<Ordering> { Some(self.cmp(o)) } }
impl Ord for Cand {
    fn cmp(&self, o: &Self) -> Ordering {
        self.dist.partial_cmp(&o.dist).unwrap_or(Ordering::Equal).then(self.id.cmp(&o.id))
    }
}

pub struct Index {
    pub params: Params,
    pub dim: usize,
    nodes: Vec<Node>,
    entry: Option<usize>,
    max_level: usize,
    rng: Rng,
}

impl Index {
    pub fn new(dim: usize, params: Params) -> Self {
        Self { params, dim, nodes: Vec::new(), entry: None, max_level: 0, rng: Rng::new(0xC0FF_EE12_3456_789A) }
    }
    pub fn len(&self) -> usize { self.nodes.len() }
    pub fn is_empty(&self) -> bool { self.nodes.is_empty() }
    pub fn max_level(&self) -> usize { self.max_level }
    pub fn label(&self, id: usize) -> Option<&str> { self.nodes.get(id).map(|n| n.label.as_str()) }

    fn random_level(&mut self) -> usize {
        let ml = 1.0 / (self.params.m as f32).ln();
        let r = self.rng.next_f32().max(1e-9);
        (-r.ln() * ml).floor() as usize
    }
    fn dist(&self, q: &[f32], id: usize) -> f32 { 1.0 - dot(q, &self.nodes[id].vector) }

    /// Greedy descent within one layer (ef = 1).
    fn greedy(&self, q: &[f32], mut ep: usize, layer: usize) -> usize {
        let mut best = self.dist(q, ep);
        loop {
            let mut improved = false;
            for &nb in &self.nodes[ep].neighbors[layer] {
                let d = self.dist(q, nb);
                if d < best { best = d; ep = nb; improved = true; }
            }
            if !improved { return ep; }
        }
    }

    /// Beam search within one layer; returns up to `ef` nearest candidates.
    fn search_layer(&self, q: &[f32], eps: &[usize], ef: usize, layer: usize) -> Vec<Cand> {
        let mut visited: HashSet<usize> = HashSet::new();
        // frontier: min-heap via Reverse; results: max-heap capped at ef
        let mut frontier: BinaryHeap<std::cmp::Reverse<Cand>> = BinaryHeap::new();
        let mut results: BinaryHeap<Cand> = BinaryHeap::new();
        for &ep in eps {
            if visited.insert(ep) {
                let c = Cand { dist: self.dist(q, ep), id: ep };
                frontier.push(std::cmp::Reverse(Cand { dist: c.dist, id: c.id }));
                results.push(c);
            }
        }
        while let Some(std::cmp::Reverse(cur)) = frontier.pop() {
            let worst = results.peek().map(|c| c.dist).unwrap_or(f32::MAX);
            if cur.dist > worst && results.len() >= ef { break; }
            for &nb in &self.nodes[cur.id].neighbors[layer] {
                if !visited.insert(nb) { continue; }
                let d = self.dist(q, nb);
                let worst = results.peek().map(|c| c.dist).unwrap_or(f32::MAX);
                if results.len() < ef || d < worst {
                    frontier.push(std::cmp::Reverse(Cand { dist: d, id: nb }));
                    results.push(Cand { dist: d, id: nb });
                    if results.len() > ef { results.pop(); }
                }
            }
        }
        let mut out: Vec<Cand> = results.into_iter().collect();
        out.sort();
        out
    }

    /// HNSW neighbor-selection heuristic: keep a candidate only if it is
    /// closer to the query than to any already-selected neighbor. This
    /// keeps edges diverse instead of clustering in one direction.
    fn select_neighbors(&self, q: &[f32], mut cands: Vec<Cand>, m: usize) -> Vec<usize> {
        cands.sort();
        let mut selected: Vec<usize> = Vec::new();
        for c in cands {
            if selected.len() >= m { break; }
            let diverse = selected.iter().all(|&s| {
                let d_to_selected = 1.0 - dot(&self.nodes[c.id].vector, &self.nodes[s].vector);
                c.dist < d_to_selected
            });
            let _ = q;
            if diverse { selected.push(c.id); }
        }
        selected
    }

    pub fn insert(&mut self, label: impl Into<String>, mut vector: Vec<f32>) -> usize {
        assert_eq!(vector.len(), self.dim, "vector dimension mismatch");
        normalize(&mut vector);
        let level = self.random_level();
        let id = self.nodes.len();
        self.nodes.push(Node { label: label.into(), vector, neighbors: vec![Vec::new(); level + 1] });
        let Some(mut ep) = self.entry else {
            self.entry = Some(id);
            self.max_level = level;
            return id;
        };
        let q = self.nodes[id].vector.clone();
        // Descend express layers above the new node's level.
        for layer in (level + 1..=self.max_level).rev() {
            ep = self.greedy(&q, ep, layer);
        }
        let m_max0 = self.params.m * 2;
        for layer in (0..=level.min(self.max_level)).rev() {
            let cands = self.search_layer(&q, &[ep], self.params.ef_construction, layer);
            if let Some(first) = cands.first() { ep = first.id; }
            let limit = if layer == 0 { m_max0 } else { self.params.m };
            let chosen = self.select_neighbors(&q, cands, limit);
            self.nodes[id].neighbors[layer] = chosen.clone();
            for nb in chosen {
                if !self.nodes[nb].neighbors[layer].contains(&id) {
                    self.nodes[nb].neighbors[layer].push(id);
                }
                if self.nodes[nb].neighbors[layer].len() > limit {
                    let nb_vec = self.nodes[nb].vector.clone();
                    let pool: Vec<Cand> = self.nodes[nb].neighbors[layer].iter()
                        .map(|&x| Cand { dist: 1.0 - dot(&nb_vec, &self.nodes[x].vector), id: x })
                        .collect();
                    self.nodes[nb].neighbors[layer] = self.select_neighbors(&nb_vec, pool, limit);
                }
            }
        }
        if level > self.max_level {
            self.max_level = level;
            self.entry = Some(id);
        }
        id
    }

    pub fn search(&self, query: &[f32], k: usize) -> Vec<Hit> {
        self.search_ef(query, k, self.params.ef_search)
    }
    pub fn search_ef(&self, query: &[f32], k: usize, ef: usize) -> Vec<Hit> {
        assert_eq!(query.len(), self.dim, "query dimension mismatch");
        let Some(mut ep) = self.entry else { return Vec::new() };
        let mut q = query.to_vec();
        normalize(&mut q);
        for layer in (1..=self.max_level).rev() { ep = self.greedy(&q, ep, layer); }
        let cands = self.search_layer(&q, &[ep], ef.max(k), 0);
        cands.into_iter().take(k).map(|c| Hit {
            id: c.id, label: self.nodes[c.id].label.clone(), score: 1.0 - c.dist,
        }).collect()
    }

    /// Exact search — the ground truth HNSW recall is measured against.
    pub fn brute_force(&self, query: &[f32], k: usize) -> Vec<Hit> {
        let mut q = query.to_vec();
        normalize(&mut q);
        let mut hits: Vec<Hit> = self.nodes.iter().enumerate()
            .map(|(id, n)| Hit { id, label: n.label.clone(), score: dot(&q, &n.vector) })
            .collect();
        hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal));
        hits.truncate(k);
        hits
    }

    pub fn stats(&self) -> (usize, usize, f64) {
        let edges: usize = self.nodes.iter().flat_map(|n| &n.neighbors).map(|l| l.len()).sum();
        let avg = if self.nodes.is_empty() { 0.0 } else { edges as f64 / self.nodes.len() as f64 };
        (self.nodes.len(), edges, avg)
    }

    // ---- Binary persistence: magic, params, nodes, FNV-1a checksum ----
    pub fn save<P: AsRef<Path>>(&self, path: P) -> io::Result<()> {
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"CVEC1\0");
        let put_u32 = |buf: &mut Vec<u8>, v: u32| buf.extend_from_slice(&v.to_le_bytes());
        put_u32(&mut buf, self.dim as u32);
        put_u32(&mut buf, self.params.m as u32);
        put_u32(&mut buf, self.params.ef_construction as u32);
        put_u32(&mut buf, self.params.ef_search as u32);
        put_u32(&mut buf, self.entry.map(|e| e as u32 + 1).unwrap_or(0));
        put_u32(&mut buf, self.max_level as u32);
        put_u32(&mut buf, self.nodes.len() as u32);
        for n in &self.nodes {
            put_u32(&mut buf, n.label.len() as u32);
            buf.extend_from_slice(n.label.as_bytes());
            for x in &n.vector { buf.extend_from_slice(&x.to_le_bytes()); }
            put_u32(&mut buf, n.neighbors.len() as u32);
            for layer in &n.neighbors {
                put_u32(&mut buf, layer.len() as u32);
                for &nb in layer { put_u32(&mut buf, nb as u32); }
            }
        }
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in &buf { hash ^= b as u64; hash = hash.wrapping_mul(0x0000_0100_0000_01b3); }
        buf.extend_from_slice(&hash.to_le_bytes());
        let mut f = fs::File::create(path)?;
        f.write_all(&buf)
    }

    pub fn load<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let mut buf = Vec::new();
        fs::File::open(path)?.read_to_end(&mut buf)?;
        let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
        if buf.len() < 14 || &buf[..6] != b"CVEC1\0" { return Err(bad("not a CrowVector file")); }
        let (body, tail) = buf.split_at(buf.len() - 8);
        let stored = u64::from_le_bytes(tail.try_into().unwrap());
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in body { hash ^= b as u64; hash = hash.wrapping_mul(0x0000_0100_0000_01b3); }
        if hash != stored { return Err(bad("checksum mismatch — file is corrupt")); }
        let mut pos = 6usize;
        let u32_at = |pos: &mut usize| -> io::Result<u32> {
            if *pos + 4 > body.len() { return Err(bad("truncated file")); }
            let v = u32::from_le_bytes(body[*pos..*pos + 4].try_into().unwrap());
            *pos += 4;
            Ok(v)
        };
        let dim = u32_at(&mut pos)? as usize;
        let params = Params {
            m: u32_at(&mut pos)? as usize,
            ef_construction: u32_at(&mut pos)? as usize,
            ef_search: u32_at(&mut pos)? as usize,
        };
        let entry_raw = u32_at(&mut pos)?;
        let max_level = u32_at(&mut pos)? as usize;
        let count = u32_at(&mut pos)? as usize;
        let mut nodes = Vec::with_capacity(count);
        for _ in 0..count {
            let llen = u32_at(&mut pos)? as usize;
            if pos + llen > body.len() { return Err(bad("truncated label")); }
            let label = String::from_utf8_lossy(&body[pos..pos + llen]).into_owned();
            pos += llen;
            let mut vector = Vec::with_capacity(dim);
            for _ in 0..dim {
                if pos + 4 > body.len() { return Err(bad("truncated vector")); }
                vector.push(f32::from_le_bytes(body[pos..pos + 4].try_into().unwrap()));
                pos += 4;
            }
            let layers = u32_at(&mut pos)? as usize;
            let mut neighbors = Vec::with_capacity(layers);
            for _ in 0..layers {
                let n = u32_at(&mut pos)? as usize;
                let mut layer = Vec::with_capacity(n);
                for _ in 0..n { layer.push(u32_at(&mut pos)? as usize); }
                neighbors.push(layer);
            }
            nodes.push(Node { label, vector, neighbors });
        }
        Ok(Self {
            params, dim, nodes,
            entry: if entry_raw == 0 { None } else { Some(entry_raw as usize - 1) },
            max_level, rng: Rng::new(0xC0FF_EE12_3456_789A),
        })
    }
}

/// Local text embedding: signed feature hashing of word unigrams + bigrams
/// with log term frequency. No model download, no network, deterministic.
/// Lexical-semantic (shared vocabulary), not a neural embedding — the index
/// itself accepts vectors from any real embedding model.
pub fn embed_text(text: &str, dim: usize) -> Vec<f32> {
    let tokens: Vec<String> = text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.len() > 1)
        .map(|t| t.to_string())
        .collect();
    let mut counts: std::collections::HashMap<String, f32> = std::collections::HashMap::new();
    for t in &tokens { *counts.entry(t.clone()).or_default() += 1.0; }
    for w in tokens.windows(2) { *counts.entry(format!("{} {}", w[0], w[1])).or_default() += 0.7; }
    let mut v = vec![0f32; dim];
    for (term, c) in counts {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in term.as_bytes() { h ^= b as u64; h = h.wrapping_mul(0x0000_0100_0000_01b3); }
        let idx = (h % dim as u64) as usize;
        let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
        v[idx] += sign * (1.0 + c.ln());
    }
    normalize(&mut v);
    v
}

/// Recall@k of HNSW vs exact brute force over the given queries.
pub fn recall_at_k(index: &Index, queries: &[Vec<f32>], k: usize) -> f64 {
    if queries.is_empty() { return 0.0; }
    let mut total = 0.0;
    for q in queries {
        let exact: HashSet<usize> = index.brute_force(q, k).iter().map(|h| h.id).collect();
        let approx: HashSet<usize> = index.search(q, k).iter().map(|h| h.id).collect();
        total += exact.intersection(&approx).count() as f64 / k as f64;
    }
    total / queries.len() as f64
}
