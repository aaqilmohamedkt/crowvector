use crowvector::{embed_text, recall_at_k, Index, Params, Rng};

fn clustered(n: usize, dim: usize, seed: u64) -> (Index, Vec<Vec<f32>>) {
    let mut rng = Rng::new(seed);
    let centers: Vec<Vec<f32>> = (0..32).map(|_| (0..dim).map(|_| rng.normal()).collect()).collect();
    let gen = |rng: &mut Rng| {
        let c = &centers[(rng.next_u64() as usize) % centers.len()];
        c.iter().map(|x| x + rng.normal() * 0.35).collect::<Vec<f32>>()
    };
    let mut idx = Index::new(dim, Params::default());
    for i in 0..n { let v = gen(&mut rng); idx.insert(format!("doc-{i}"), v); }
    let queries = (0..100).map(|_| gen(&mut rng)).collect();
    (idx, queries)
}

#[test]
fn recall_at_10_is_high() {
    let (idx, queries) = clustered(3_000, 64, 7);
    let recall = recall_at_k(&idx, &queries, 10);
    assert!(recall > 0.85, "recall@10 = {recall}");
}

#[test]
fn exact_match_ranks_first() {
    let mut idx = Index::new(4, Params::default());
    idx.insert("a", vec![1.0, 0.0, 0.0, 0.0]);
    idx.insert("b", vec![0.0, 1.0, 0.0, 0.0]);
    idx.insert("c", vec![0.9, 0.1, 0.0, 0.0]);
    let hits = idx.search(&[1.0, 0.0, 0.0, 0.0], 2);
    assert_eq!(hits[0].label, "a");
    assert!(hits[0].score > 0.99);
}

#[test]
fn persistence_roundtrip() {
    let (idx, queries) = clustered(500, 32, 99);
    let path = std::env::temp_dir().join("crowvector-test.cv");
    idx.save(&path).unwrap();
    let loaded = Index::load(&path).unwrap();
    assert_eq!(loaded.len(), idx.len());
    assert_eq!(loaded.search(&queries[0], 5), idx.search(&queries[0], 5));
    std::fs::remove_file(path).ok();
}

#[test]
fn corrupt_file_is_rejected() {
    let path = std::env::temp_dir().join("crowvector-corrupt.cv");
    std::fs::write(&path, b"CVEC1\0garbagegarbage").unwrap();
    assert!(Index::load(&path).is_err());
    std::fs::remove_file(path).ok();
}

#[test]
fn text_search_finds_relevant_doc() {
    let docs = [
        "HNSW vector search is fast approximate nearest neighbor search",
        "Kerala monsoon rain over green fields",
        "The crow and the bourbon at midnight",
    ];
    let mut idx = Index::new(256, Params::default());
    for d in docs { idx.insert(d, embed_text(d, 256)); }
    let hits = idx.search(&embed_text("fast nearest neighbor vector search", 256), 1);
    assert_eq!(hits[0].label, docs[0]);
}

#[test]
fn empty_index_returns_no_hits() {
    let idx = Index::new(8, Params::default());
    assert!(idx.search(&[0.0; 8], 5).is_empty());
}
