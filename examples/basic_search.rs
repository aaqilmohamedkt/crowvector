use crowvector::{embed_text, Index, Params};

fn main() {
    // Use the same dimensions for every document and the query.
    const DIM: usize = 256;
    let mut index = Index::new(DIM, Params::default());
    for text in [
        "A guide to mountain hiking trails",
        "How to bake sourdough bread",
        "Choosing hiking boots for wet trails",
        "Reading a mountain weather forecast",
    ] {
        index.insert(text, embed_text(text, DIM));
    }

    // Search returns the closest matches first, with their similarity scores.
    let query = "mountain hiking trails";
    println!("Query: {query}");
    for hit in index.search(&embed_text(query, DIM), 3) {
        println!("{:.3}  {}", hit.score, hit.label);
    }
}
