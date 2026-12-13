//! Integration test (env-gated): open the portable-stick IQ3 pack through the
//! production BasaltContainer loader path and assert stick-recipe invariants.
//! Run: BARBATOS_TEST_STICK_PACK=<path.basalt> cargo test -p barbatos-loader --test stick_pack_open
use barbatos_loader::{BasaltContainer, ModelArch, ModelPack, Qwen4Tokenizer};

#[test]
fn stick_iq3_pack_opens_in_loader() {
    let Ok(path) = std::env::var("BARBATOS_TEST_STICK_PACK") else {
        return;
    };
    if !std::path::Path::new(&path).exists() {
        return;
    }
    let pack = BasaltContainer::open(&path).expect("open stick BASALTMF v2 pack");
    assert_eq!(pack.arch(), ModelArch::Qwen4Moe);

    let g = pack.qwen4_geometry().expect("qwen4_geometry");
    assert_eq!(g.n_layers, 40);
    assert_eq!(g.n_embd, 2048);
    assert_eq!(g.hc_count, 4);
    assert_eq!(g.hc_lowrank, 256);
    assert_eq!(g.n_expert, 256);
    assert_eq!(g.n_expert_used, 8);
    assert_eq!(g.n_ff_exp, 512);
    // No Gen-4 overlay on the stick rung: single pass, no blending.
    assert_eq!(g.loop_passes, 1);
    assert_eq!(g.loop_alpha, 0.0);

    // Stick recipe: every expert layer NVFP4 (no Q8_0 coda).
    for l in 0..40 {
        let e = pack.expert_layer(l).unwrap_or_else(|| panic!("expert_layer {l}"));
        assert_eq!(e.gu_type, 40, "layer {l} gu_type");
        assert_eq!(e.d_type, 40, "layer {l} d_type");
        assert_eq!(e.blob_bytes, 1_769_488, "layer {l} blob_bytes");
    }

    // Every section's stored SHA-256 verifies through the loader itself.
    let names: Vec<String> = pack.sections().keys().cloned().collect();
    assert!(names.len() >= 12, "expected >=12 sections, got {}", names.len());
    for name in &names {
        assert!(
            pack.verify_section_sha256(name).unwrap(),
            "SHA-256 mismatch on {name}"
        );
    }
    // No MTP sections in the stick pack.
    assert!(!names.iter().any(|n| n.starts_with("mtp")), "unexpected mtp section: {names:?}");

    // PLE Q4_0 host row reads (the offloaded path the stick relies on).
    let row_ids: [u64; 8] = [0, 1, 42, 1000, 123_456, 5_000_000, 75_000_000, 160_003_583];
    let mut ple_vec = vec![0.0f32; row_ids.len() * 128];
    pack.read_ple_rows_q4_0(&row_ids, &mut ple_vec).unwrap();
    assert!(ple_vec.iter().all(|v| v.is_finite()));
    assert!(ple_vec.iter().any(|&v| v.abs() > 1e-5));

    // Q8_0-stored token_embd: CPU gather path must produce sane rows.
    let mut emb = vec![0.0f32; 3 * 2048];
    pack.read_token_embd_rows_f32(&[0, 1000, 248_319], &mut emb).unwrap();
    assert!(emb.iter().all(|v| v.is_finite() && v.abs() < 10.0));
    assert!(emb.iter().any(|&v| v.abs() > 1e-4));

    // Tokenizer loads from pack sections.
    let assets = pack.tokenizer_assets().unwrap();
    let tok = Qwen4Tokenizer::from_assets(&assets).unwrap();
    assert_eq!(tok.vocab_size(), 248_320);
}
