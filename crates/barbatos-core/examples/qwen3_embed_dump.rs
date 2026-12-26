//! Dump native Qwen3-Embedding vectors for a fixed text set as JSON.
//!
//! Usage: qwen3_embed_dump <model_dir> <out.json>
//! Texts match ~/embedder/oracle_ref.py exactly for parity comparison.

use std::io::Write;
use std::path::Path;

use barbatos_core::qwen3_embed::Qwen3Encoder;
use barbatos_loader::qwen3_embed::Qwen3EmbedTokenizer;

const TEXTS: &[&str] = &[
    "rust borrow checker lifetime errors",
    "fixing a borrow checker error in the Rust server",
    "baking bread with yeast and flour",
    "debugging a kernel panic in the GPU scheduler",
    "The deployment failed because the Play Console rejected the bundle: version code 68 was already used, so the upload needs a higher version code before it can be submitted for review.",
    "Quarterly taxes are due on the fifteenth; the partnership files Form 1065 and each member receives a Schedule K-1.",
    "How do I reset the gateway and pair the mobile app again?",
    "The gateway was restarted, sessions restored, and the dashboard came back healthy on port 9120.",
];

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = Path::new(&args[1]);
    let out_path = &args[2];
    let enc = Qwen3Encoder::load(dir)?;
    let tk = Qwen3EmbedTokenizer::from_dir(dir)?;
    let mut out = String::from("{");
    for (i, text) in TEXTS.iter().enumerate() {
        let t0 = std::time::Instant::now();
        let v = enc.encode_tokens(&tk.encode_for_embedding(text))?;
        eprintln!(
            "encoded {} tokens in {:?}: {}",
            tk.encode_for_embedding(text).len(),
            t0.elapsed(),
            &text[..40.min(text.len())]
        );
        if i > 0 {
            out.push(',');
        }
        out.push_str(&serde_json::to_string(text)?);
        out.push(':');
        out.push_str(&serde_json::to_string(&v)?);
    }
    out.push('}');
    let mut f = std::fs::File::create(out_path)?;
    f.write_all(out.as_bytes())?;
    eprintln!("wrote {out_path}");
    Ok(())
}
