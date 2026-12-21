use crowvector::{embed_text, recall_at_k, Index, Params, Rng};
use std::time::Instant;

const DIM: usize = 256;

fn demo() {
    let docs = [
        "Rust is a systems programming language focused on safety and speed",
        "HNSW graphs make approximate nearest neighbor search very fast",
        "Vector databases power semantic search and retrieval augmented generation",
        "The crow flew over the dark forest at midnight",
        "Damon Salvatore smirked and poured another bourbon",
        "Kerala monsoon rain floods the green paddy fields",
        "Embeddings turn text into numbers that capture meaning",
        "A black leather jacket, a crow, and a town full of secrets",
    ];
    let mut idx = Index::new(DIM, Params::default());
    for d in docs { idx.insert(d, embed_text(d, DIM)); }
    for q in ["fast vector search", "dark crow bourbon", "rain in Kerala"] {
        println!("\n🐦‍⬛ query: {q}");
        for h in idx.search(&embed_text(q, DIM), 3) {
            println!("  {:.3}  {}", h.score, h.label);
        }
    }
}

fn bench(n: usize, dim: usize) {
    // Clustered synthetic vectors — like real embeddings, not uniform noise.
    let mut rng = Rng::new(42);
    let clusters = 64;
    let centers: Vec<Vec<f32>> = (0..clusters)
        .map(|_| (0..dim).map(|_| rng.normal()).collect()).collect();
    let gen = |rng: &mut Rng| -> Vec<f32> {
        let c = &centers[(rng.next_u64() as usize) % clusters];
        c.iter().map(|x| x + rng.normal() * 0.35).collect()
    };
    let mut idx = Index::new(dim, Params::default());
    let t = Instant::now();
    for i in 0..n { let v = gen(&mut rng); idx.insert(format!("doc-{i}"), v); }
    let build = t.elapsed();
    let queries: Vec<Vec<f32>> = (0..200).map(|_| gen(&mut rng)).collect();
    let t = Instant::now();
    for q in &queries { std::hint::black_box(idx.search(q, 10)); }
    let query_time = t.elapsed();
    let t = Instant::now();
    for q in &queries { std::hint::black_box(idx.brute_force(q, 10)); }
    let brute_time = t.elapsed();
    let (nodes, edges, avg) = idx.stats();
    println!("🐦‍⬛ CrowVector bench — {n} vectors × {dim} dims, {} layers", idx.max_level() + 1);
    println!("  build:        {:.2?}  ({:.0} inserts/sec)", build, n as f64 / build.as_secs_f64());
    println!("  HNSW query:   {:.1} µs avg", query_time.as_secs_f64() * 1e6 / queries.len() as f64);
    println!("  brute query:  {:.1} µs avg", brute_time.as_secs_f64() * 1e6 / queries.len() as f64);
    println!("  speedup:      {:.1}×", brute_time.as_secs_f64() / query_time.as_secs_f64());
    println!("  recall@10:    {:.3}", recall_at_k(&idx, &queries, 10));
    println!("  graph:        {nodes} nodes, {edges} edges, {avg:.1} avg degree");
}

fn usage() {
    println!("CrowVector 🐦‍⬛ — HNSW vector search from scratch, zero dependencies\n");
    println!("USAGE:");
    println!("  crowvector demo");
    println!("  crowvector bench [vectors] [dims]        e.g. bench 50000 128");
    println!("  crowvector index <docs.txt> <db.cv>      one document per line");
    println!("  crowvector search <db.cv> \"<query>\" [k]");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("demo") => demo(),
        Some("bench") => bench(
            args.get(2).and_then(|s| s.parse().ok()).unwrap_or(10_000),
            args.get(3).and_then(|s| s.parse().ok()).unwrap_or(128),
        ),
        Some("index") => {
            let (Some(input), Some(db)) = (args.get(2), args.get(3)) else { usage(); return };
            let text = std::fs::read_to_string(input).expect("read docs file");
            let mut idx = Index::new(DIM, Params::default());
            for line in text.lines().filter(|l| !l.trim().is_empty()) {
                idx.insert(line.trim(), embed_text(line, DIM));
            }
            idx.save(db).expect("save index");
            println!("Indexed {} documents → {db}", idx.len());
        }
        Some("search") => {
            let (Some(db), Some(q)) = (args.get(2), args.get(3)) else { usage(); return };
            let k: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(5);
            let idx = Index::load(db).expect("load index");
            for h in idx.search(&embed_text(q, DIM), k) {
                println!("{:.3}  {}", h.score, h.label);
            }
        }
        _ => usage(),
    }
}
