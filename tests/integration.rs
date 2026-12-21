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
    let nonzero = [1.0; 8];
    for query in [[0.0; 8], nonzero] {
        assert!(idx.search(&query, 5).is_empty());
        assert!(idx.brute_force(&query, 5).is_empty());
    }
}

#[test]
fn oversized_k_returns_only_indexed_vectors() {
    let mut idx = Index::new(3, Params::default());
    let query = [1.0, 0.0, 0.0];
    idx.insert("a", query.to_vec());
    idx.insert("b", vec![0.0, 1.0, 0.0]);
    idx.insert("c", vec![0.0, 0.0, 1.0]);

    for hits in [idx.search(&query, 100), idx.brute_force(&query, 100)] {
        assert_eq!(hits.len(), idx.len());
        assert_eq!(hits[0].label, "a");
        let mut labels: Vec<_> = hits.iter().map(|hit| hit.label.as_str()).collect();
        labels.sort_unstable();
        assert_eq!(labels, ["a", "b", "c"]);
    }
}

#[test]
fn zero_vector_insert_and_query_have_finite_scores() {
    let mut idx = Index::new(3, Params::default());
    idx.insert("zero", vec![0.0; 3]);
    let query = [1.0, 0.0, 0.0];
    idx.insert("nonzero", query.to_vec());

    for hits in [idx.search(&query, 2), idx.brute_force(&query, 2)] {
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].label, "nonzero");
        assert!((hits[0].score - 1.0).abs() < f32::EPSILON);
        assert_eq!(hits[1].label, "zero");
        assert_eq!(hits[1].score, 0.0);
    }

    let zero = [0.0; 3];
    for hits in [idx.search(&zero, 2), idx.brute_force(&zero, 2)] {
        assert_eq!(hits.len(), 2);
        assert!(hits.iter().all(|hit| hit.score.is_finite() && hit.score == 0.0));
    }
}
