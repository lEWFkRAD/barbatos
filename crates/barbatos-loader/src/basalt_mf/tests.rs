use super::*;
use std::io::Write;
use std::sync::atomic::AtomicU64;

fn unique_tmp_basalt(tag: &str) -> PathBuf {
    static CTR: AtomicU64 = AtomicU64::new(0);
    let id = CTR.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "barbatos_loader_{}_{}_{}.basalt",
        std::process::id(),
        tag,
        id
    ))
}

fn write_synthetic_basalt(
    path: &Path,
    sections: &[(&str, Vec<u8>)],
    tamper_section: Option<&str>,
) {
    let mut file_bytes = Vec::new();
    // Reserve header + TOC rounded up to 2 MiB alignment
    let mut cursor = SECTION_ALIGN as usize;
    let mut entries = Vec::new();
    for (name, data) in sections {
        let off = cursor as u64;
        let mut sha: [u8; 32] = Sha256::digest(data).into();
        if tamper_section == Some(*name) {
            sha[0] ^= 0xff;
        }
        entries.push((*name, off, data.len() as u64, sha));
        let padded =
            (data.len() + (SECTION_ALIGN as usize) - 1) & !((SECTION_ALIGN as usize) - 1);
        cursor += padded.max(SECTION_ALIGN as usize);
    }
    file_bytes.resize(cursor, 0u8);
    file_bytes[0..8].copy_from_slice(BASALTMF_MAGIC);
    file_bytes[8..12].copy_from_slice(&BASALTMF_VERSION.to_le_bytes());
    file_bytes[12..16].copy_from_slice(&(sections.len() as u32).to_le_bytes());
    let total_len = file_bytes.len() as u64;
    file_bytes[16..24].copy_from_slice(&total_len.to_le_bytes());
    for (i, (name, off, len, sha)) in entries.iter().enumerate() {
        let base = HEADER_SIZE + i * SECTION_ENTRY_SIZE;
        let nb = name.as_bytes();
        file_bytes[base..base + nb.len()].copy_from_slice(nb);
        file_bytes[base + 64..base + 72].copy_from_slice(&off.to_le_bytes());
        file_bytes[base + 72..base + 80].copy_from_slice(&len.to_le_bytes());
        file_bytes[base + 80..base + 112].copy_from_slice(sha);
        let data = &sections[i].1;
        file_bytes[*off as usize..(*off as usize) + data.len()].copy_from_slice(data);
    }
    let mut f = File::create(path).unwrap();
    f.write_all(&file_bytes).unwrap();
}

#[test]
fn open_verifies_meta_sha256_and_ple_bounds() {
    let meta_good_ple = serde_json::json!({
        "arch": "qwen4_moe",
        "name": "test-qwen4",
        "gguf_kv": {
            "qwen4_moe.block_count": 1,
            "qwen4_moe.embedding_length": 64,
            "qwen4_moe.attention.head_count": 4,
            "qwen4_moe.attention.head_count_kv": 2,
            "qwen4_moe.attention.key_length": 16,
            "qwen4_moe.attention.full_pattern": [true],
            "qwen4_moe.expert_count": 2,
            "qwen4_moe.ple.total_rows": 100,
            "qwen4_moe.ple.row_bytes": 72,
            "qwen4_moe.ple.embed_dim": 2048
        }
    });
    let layout = b"0 40 40 0 64\n".to_vec();
    let experts = vec![0u8; 128];

    // 1. Tampered `meta` SHA-256 must fail automatically inside open().
    let p_tamper = unique_tmp_basalt("tamper_meta");
    write_synthetic_basalt(
        &p_tamper,
        &[
            ("meta", serde_json::to_vec(&meta_good_ple).unwrap()),
            ("experts.layout", layout.clone()),
            ("experts", experts.clone()),
            ("ple", vec![0u8; 100 * 72]),
        ],
        Some("meta"),
    );
    let err = BasaltContainer::open(&p_tamper)
        .err()
        .expect("tampered meta must fail");
    assert!(
        err.to_string().contains("SHA-256"),
        "unexpected error: {err}"
    );
    let _ = std::fs::remove_file(&p_tamper);

    // 2. Out-of-bounds PLE total_rows * row_bytes > ple section bytes must fail at open().
    let p_ple_oob = unique_tmp_basalt("ple_oob");
    write_synthetic_basalt(
        &p_ple_oob,
        &[
            ("meta", serde_json::to_vec(&meta_good_ple).unwrap()),
            ("experts.layout", layout.clone()),
            ("experts", experts.clone()),
            ("ple", vec![0u8; 10 * 72]), // only 10 rows, meta claims 100!
        ],
        None,
    );
    let err = BasaltContainer::open(&p_ple_oob)
        .err()
        .expect("OOB PLE must fail");
    assert!(
        err.to_string().contains("PLE table size"),
        "unexpected error: {err}"
    );
    let _ = std::fs::remove_file(&p_ple_oob);

    // 3. PLE row_bytes > 72 must fail at open() (preventing stack buffer OOB).
    let mut meta_bad_rb = meta_good_ple.clone();
    meta_bad_rb["gguf_kv"]["qwen4_moe.ple.row_bytes"] = serde_json::json!(128);
    let p_ple_rb = unique_tmp_basalt("ple_rb");
    write_synthetic_basalt(
        &p_ple_rb,
        &[
            ("meta", serde_json::to_vec(&meta_bad_rb).unwrap()),
            ("experts.layout", layout),
            ("experts", experts),
            ("ple", vec![0u8; 100 * 128]),
        ],
        None,
    );
    let err = BasaltContainer::open(&p_ple_rb)
        .err()
        .expect("row_bytes > 72 must fail");
    assert!(
        err.to_string().contains("row_bytes"),
        "unexpected error: {err}"
    );
    let _ = std::fs::remove_file(&p_ple_rb);
}

#[test]
fn loop_build_visits_handles_zero_passes_and_clamps_bounds() {
    let swa = vec![false; 4];
    let (visits, full, swa_cnt) = LoopModelGeometry::build_visits(4, 10, 20, 0, &swa);
    assert_eq!(visits.len(), 4);
    assert_eq!(full, 4);
    assert_eq!(swa_cnt, 0);
}

#[test]
fn open_live_inkling2_pack_and_verify_geometry() {
    let Ok(live_pack) = std::env::var("BARBATOS_TEST_PACK") else {
        return;
    };
    if !Path::new(&live_pack).exists() {
        return;
    }
    let pack = BasaltContainer::open(&live_pack).expect("open live BASALTMF v2 pack");
    let g = pack.geometry();
    assert_eq!(g.n_layers, 24);
    assert_eq!(g.n_embd, 2304);
    assert_eq!(g.n_head, 24);
    assert_eq!(g.n_head_kv, 8);
    assert_eq!(g.head_dim, 128);
    assert_eq!(g.loop_start, 6);
    assert_eq!(g.loop_end, 18);
    assert_eq!(g.loop_passes, 3);
    assert_eq!(g.visits.len(), 48);
    assert_eq!(g.num_full_visits, 8);
    assert_eq!(g.num_swa_visits, 40);
    assert_eq!(g.full_kv_bytes_per_token_fp8(), 16 * 1024);

    // Verify loop anchor mapping: L11 p0/p1 -> L11 p2, L17 p0/p1 -> L17 p2
    let full_visits: Vec<_> = g.visits.iter().filter(|v| !v.is_swa).collect();
    assert_eq!(full_visits.len(), 8);
    assert_eq!(full_visits[0].layer, 5);
    assert_eq!(full_visits[0].anchor_full_visit_idx, None);
    assert_eq!(full_visits[1].layer, 11); // pass 0
    assert_eq!(full_visits[1].anchor_full_visit_idx, Some(5)); // pass 2 of L11
    assert_eq!(full_visits[2].layer, 17); // pass 0
    assert_eq!(full_visits[2].anchor_full_visit_idx, Some(6)); // pass 2 of L17
    assert_eq!(full_visits[7].layer, 23);

    // Verify NVFP4 L0-19 & Q8_0 L20-23 expert layout
    assert_eq!(pack.expert_layer(0).unwrap().gu_type, 40);
    assert_eq!(pack.expert_layer(0).unwrap().blob_bytes, 4_478_992);
    assert_eq!(pack.expert_layer(20).unwrap().gu_type, 8);
    assert_eq!(pack.expert_layer(20).unwrap().blob_bytes, 8_460_288);

    // Verify SHA-256 on metadata & tokenizer sections (fast)
    for sec in [
        "meta",
        "experts.layout",
        "tokenizer/chat_template.jinja",
        "tokenizer/tokenizer.json",
    ] {
        assert!(
            pack.verify_section_sha256(sec).unwrap(),
            "SHA-256 mismatch on {sec}"
        );
    }

    // Verify reading one expert blob & one dense tensor works
    let mut exp0 = vec![0u8; 4_478_992];
    pack.read_expert_blob_into(0, 0, &mut exp0).unwrap();
    let mut norm0 = vec![0u8; 2304 * 4];
    pack.read_tensor_into("blk.0.attn_norm.weight", &mut norm0)
        .unwrap();
    assert!(pack.dflash2_geometry().is_some());
}

#[test]
fn open_qwen4_looped_pack_and_verify_ple_and_sha256() {
    let Ok(qwen_pack) = std::env::var("BARBATOS_TEST_QWEN4_PACK") else {
        return;
    };
    if !Path::new(&qwen_pack).exists() {
        return;
    }
    let pack = BasaltContainer::open(&qwen_pack).expect("open Qwen4 BASALTMF v2 pack");
    assert_eq!(pack.arch(), ModelArch::Qwen4Moe);
    let qg = pack.qwen4_geometry().expect("qwen4_geometry");
    assert_eq!(qg.n_layers, 40);
    assert_eq!(qg.n_embd, 2048);
    assert_eq!(qg.hc_count, 4);
    assert_eq!(qg.hc_lowrank, 256);
    assert_eq!(qg.n_expert, 256);
    assert_eq!(qg.n_expert_used, 8);
    assert_eq!(qg.n_ff_exp, 512);
    assert_eq!(qg.loop_start, 16);
    assert_eq!(qg.loop_end, 24);
    assert_eq!(qg.loop_passes, 2);
    assert!((qg.loop_alpha - 0.35).abs() < 1e-6);
    assert_eq!(qg.visits.len(), 48);
    assert_eq!(qg.num_linear_visits, 36);
    assert_eq!(qg.num_full_visits, 12);

    // Verify NVFP4 L0..35 & Q8_0 L36..39
    assert_eq!(pack.expert_layer(0).unwrap().gu_type, 40);
    assert_eq!(pack.expert_layer(0).unwrap().blob_bytes, 1_769_488);
    assert_eq!(pack.expert_layer(36).unwrap().gu_type, 8);
    assert_eq!(pack.expert_layer(36).unwrap().blob_bytes, 3_342_336);

    // Verify SHA-256 on metadata, experts.layout, and tokenizer sections
    for sec in [
        "meta",
        "experts.layout",
        "tokenizer/tiktoken.model",
        "tokenizer/tokenizer_config.json",
    ] {
        assert!(
            pack.verify_section_sha256(sec).unwrap(),
            "SHA-256 mismatch on {sec}"
        );
    }

    // Verify offloaded PLE Q4_0 row read (16 rows = 2048 floats, 0 VRAM!)
    let mut ple_vec = vec![0.0f32; 16 * 128];
    let row_ids: [u64; 16] = [
        0,
        1,
        42,
        1000,
        123456,
        999999,
        5_000_000,
        10_000_000,
        25_000_000,
        50_000_000,
        75_000_000,
        100_000_000,
        120_000_000,
        140_000_000,
        155_000_000,
        160_003_583,
    ];
    pack.read_ple_rows_q4_0(&row_ids, &mut ple_vec).unwrap();
    assert!(ple_vec.iter().all(|v| v.is_finite()));
    assert!(ple_vec.iter().any(|&v| v.abs() > 1e-5));

    // Verify tokenizer loads cleanly from pack sections
    let assets = pack.tokenizer_assets().unwrap();
    let tok = crate::Qwen4Tokenizer::from_assets(&assets).unwrap();
    assert_eq!(tok.vocab_size(), 248_320);
}

/// (name, stored shape) pairs for a synthetic Qwen3-VL tower with `n_blocks` blocks.
fn vision_tensor_shapes(n_blocks: usize) -> Vec<(String, Vec<u64>)> {
    let mut v: Vec<(String, Vec<u64>)> = Vec::new();
    v.push((
        "model.visual.patch_embed.proj.weight".to_string(),
        vec![16, 16, 2, 3, 1152],
    ));
    v.push(("model.visual.patch_embed.proj.bias".to_string(), vec![1152]));
    v.push((
        "model.visual.pos_embed.weight".to_string(),
        vec![1152, 2304],
    ));
    for i in 0..n_blocks {
        let p = format!("model.visual.blocks.{i}");
        v.push((format!("{p}.attn.qkv.weight"), vec![1152, 3456]));
        v.push((format!("{p}.attn.qkv.bias"), vec![3456]));
        v.push((format!("{p}.attn.proj.weight"), vec![1152, 1152]));
        v.push((format!("{p}.attn.proj.bias"), vec![1152]));
        v.push((format!("{p}.mlp.linear_fc1.weight"), vec![1152, 4304]));
        v.push((format!("{p}.mlp.linear_fc1.bias"), vec![4304]));
        v.push((format!("{p}.mlp.linear_fc2.weight"), vec![4304, 1152]));
        v.push((format!("{p}.mlp.linear_fc2.bias"), vec![1152]));
        v.push((format!("{p}.norm1.weight"), vec![1152]));
        v.push((format!("{p}.norm1.bias"), vec![1152]));
        v.push((format!("{p}.norm2.weight"), vec![1152]));
        v.push((format!("{p}.norm2.bias"), vec![1152]));
    }
    v.push(("model.visual.merger.norm.weight".to_string(), vec![1152]));
    v.push(("model.visual.merger.norm.bias".to_string(), vec![1152]));
    v.push((
        "model.visual.merger.linear_fc1.weight".to_string(),
        vec![4608, 4608],
    ));
    v.push((
        "model.visual.merger.linear_fc1.bias".to_string(),
        vec![4608],
    ));
    v.push((
        "model.visual.merger.linear_fc2.weight".to_string(),
        vec![4608, 2048],
    ));
    v.push((
        "model.visual.merger.linear_fc2.bias".to_string(),
        vec![2048],
    ));
    v
}

fn synthetic_qwen4_meta(with_vision: bool, drop_tensor: Option<&str>) -> serde_json::Value {
    let mut meta = serde_json::json!({
        "arch": "qwen4_moe",
        "name": "test-qwen4-vision",
        "gguf_kv": {
            "qwen4_moe.block_count": 1,
            "qwen4_moe.embedding_length": 2048,
            "qwen4_moe.attention.head_count": 4,
            "qwen4_moe.attention.head_count_kv": 2,
            "qwen4_moe.attention.key_length": 16,
            "qwen4_moe.attention.full_pattern": [true],
            "qwen4_moe.expert_count": 2,
            "qwen4_moe.ple.total_rows": 100,
            "qwen4_moe.ple.row_bytes": 72,
            "qwen4_moe.ple.embed_dim": 2048
        }
    });
    if with_vision {
        let mut tmap = serde_json::Map::new();
        let mut off = 0u64;
        for (name, shape) in vision_tensor_shapes(2) {
            if Some(name.as_str()) == drop_tensor {
                continue;
            }
            tmap.insert(
                name,
                serde_json::json!({
                    "section": "vision/mmproj",
                    "offset": off,
                    "bytes": 16,
                    "type_id": 30,
                    "type": "BF16",
                    "shape": shape,
                }),
            );
            off += 16;
        }
        meta["tensors"] = serde_json::Value::Object(tmap);
    }
    meta
}

fn write_synthetic_vision_pack(path: &Path, meta: &serde_json::Value, with_vision: bool) {
    let mut sections: Vec<(&str, Vec<u8>)> = vec![
        ("meta", serde_json::to_vec(meta).unwrap()),
        ("experts.layout", b"0 40 40 0 64\n".to_vec()),
        ("experts", vec![0u8; 128]),
        ("ple", vec![0u8; 100 * 72]),
    ];
    if with_vision {
        sections.push(("vision/mmproj", vec![0u8; 4096]));
    }
    write_synthetic_basalt(path, &sections, None);
}

#[test]
fn open_synthetic_qwen4_pack_with_vision_tower() {
    let meta = synthetic_qwen4_meta(true, None);
    let path = unique_tmp_basalt("vision_ok");
    write_synthetic_vision_pack(&path, &meta, true);
    let pack = BasaltContainer::open(&path).expect("open synthetic vision pack");
    // Text path is unaffected by the tower's presence.
    assert_eq!(pack.arch(), ModelArch::Qwen4Moe);
    assert!(pack.qwen4_geometry().is_some());

    let vs = pack.vision_tower().expect("vision tower spec");
    assert_eq!(vs.section, "vision/mmproj");
    assert_eq!(vs.section_bytes, 4096);
    assert_eq!(vs.tensor_count, 33);
    assert_eq!(vs.n_blocks, 2);
    assert_eq!(vs.hidden_size, 1152);
    assert_eq!(vs.mlp_size, 4304);
    assert_eq!(vs.patch_size, 16);
    assert_eq!(vs.temporal_patch, 2);
    assert_eq!(vs.in_channels, 3);
    assert_eq!(vs.pos_embed_len, 2304);
    assert_eq!(vs.spatial_merge, 2);
    assert_eq!(vs.merger_inner, 4608);
    assert_eq!(vs.out_dim, 2048);
    assert_eq!(vs.dtype_name, "BF16");

    // The ModelPack trait surface agrees with the inherent accessors.
    let via_trait: &dyn ModelPack = &pack;
    assert_eq!(via_trait.vision_tower().unwrap().n_blocks, 2);

    // Tensor table: dedicated map, correct section + absolute file offsets.
    assert_eq!(pack.vision_tensors().len(), 33);
    let sec_off = pack.sections().get("vision/mmproj").unwrap().offset;
    let qkv = pack
        .vision_tensor("model.visual.blocks.1.attn.qkv.weight")
        .expect("block 1 qkv tensor");
    assert_eq!(qkv.section, "vision/mmproj");
    assert_eq!(qkv.shape, vec![1152, 3456]);
    assert!(qkv.file_offset >= sec_off && qkv.file_offset < sec_off + 4096);

    // The generic tensor read path resolves vision tensors too.
    let mut buf = vec![0u8; 16];
    pack.read_tensor_into("model.visual.merger.linear_fc2.bias", &mut buf)
        .unwrap();

    // The section is mmap'd read-only where the platform supports it.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        let mm = pack.vision_mmap().expect("vision section mmap");
        assert_eq!(mm.len(), 4096);
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn open_synthetic_qwen4_pack_without_vision_is_text_only() {
    let meta = synthetic_qwen4_meta(false, None);
    let path = unique_tmp_basalt("vision_absent");
    write_synthetic_vision_pack(&path, &meta, false);
    let pack = BasaltContainer::open(&path).expect("open synthetic text-only pack");
    assert_eq!(pack.arch(), ModelArch::Qwen4Moe);
    assert!(pack.qwen4_geometry().is_some());
    assert!(pack.vision_tower().is_none());
    assert!(pack.vision_tensors().is_empty());
    assert!(pack.vision_mmap().is_none());
    let _ = std::fs::remove_file(&path);
}

#[test]
fn open_synthetic_pack_with_partial_vision_tower_fails() {
    let meta = synthetic_qwen4_meta(true, Some("model.visual.blocks.1.mlp.linear_fc2.bias"));
    let path = unique_tmp_basalt("vision_partial");
    write_synthetic_vision_pack(&path, &meta, true);
    let err = BasaltContainer::open(&path)
        .err()
        .expect("partial vision tower must fail");
    assert!(
        err.to_string().contains("vision"),
        "unexpected error: {err}"
    );
    let _ = std::fs::remove_file(&path);
}

#[test]
fn open_live_qwen4_pack_vision_tower_matches_inventory() {
    let Ok(live_pack) = std::env::var("BARBATOS_TEST_VISION_PACK") else {
        return;
    };
    if !Path::new(&live_pack).exists() {
        return;
    }
    let pack = BasaltContainer::open(&live_pack).expect("open live Qwen4 pack");
    let vs = pack.vision_tower().expect("vision tower on live pack");
    assert_eq!(vs.tensor_count, 333);
    assert_eq!(vs.n_blocks, 27);
    assert_eq!(vs.hidden_size, 1152);
    assert_eq!(vs.mlp_size, 4304);
    assert_eq!(vs.patch_size, 16);
    assert_eq!(vs.temporal_patch, 2);
    assert_eq!(vs.in_channels, 3);
    assert_eq!(vs.pos_embed_len, 2304);
    assert_eq!(vs.spatial_merge, 2);
    assert_eq!(vs.merger_inner, 4608);
    assert_eq!(vs.out_dim, 2048);
    assert_eq!(vs.dtype_name, "BF16");
    assert_eq!(vs.section_bytes, 893_575_168);
    let fc2 = pack
        .vision_tensor("model.visual.merger.linear_fc2.weight")
        .expect("merger fc2");
    assert_eq!(fc2.shape, vec![4608, 2048]);
    assert_eq!(fc2.bytes, 18_874_368);
    assert!(pack.verify_section_sha256("vision/mmproj").unwrap());
}

#[test]
fn open_live_pack_without_vision_tensors_has_no_tower() {
    let Ok(live_pack) = std::env::var("BARBATOS_TEST_NOVISION_PACK") else {
        return;
    };
    if !Path::new(&live_pack).exists() {
        return;
    }
    // The archived Inkling RSI-v3 pack carries a `vision/mmproj` section
    // but enumerates zero vision tensors: it must open with its text path
    // unchanged and report no tower.
    let pack = BasaltContainer::open(&live_pack)
        .expect("open live pack without enumerated vision tensors");
    assert!(pack.vision_tower().is_none());
    assert!(pack.vision_tensors().is_empty());
}

#[test]
fn ple_nvme_reader_roundtrip_bf16() {
    let path = unique_tmp_basalt("ple_nvme");
    let total_rows = 37u64;
    let dim = 32usize;
    let mut bytes = Vec::new();
    for r in 0..total_rows {
        for j in 0..dim {
            let v = (r as u16).wrapping_mul(131).wrapping_add(j as u16);
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(&path, &bytes).unwrap();
    let reader = PleNvmeReader::open(&path, total_rows, dim).unwrap();
    assert_eq!(reader.row_bytes(), dim * 2);
    let ids = [0u64, 36, 17, 5, 17, 36, 0, 2];
    let mut out = vec![0.0f32; ids.len() * dim];
    reader.read_rows_f32(&ids, &mut out).unwrap();
    for (i, &rid) in ids.iter().enumerate() {
        for j in 0..dim {
            let v = (rid as u16).wrapping_mul(131).wrapping_add(j as u16);
            let expect = f32::from_bits((v as u32) << 16);
            assert_eq!(out[i * dim + j].to_bits(), expect.to_bits());
        }
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn ple_nvme_cache_no_po2_truncation_and_inline_hit_fastpath() {
    let dim = 128usize;
    let total_rows = 200u64;

    // 1. Q8_0 (136 B/row) and Q4_0 (72 B/row) cache capacity must not lose ~44-47% to Po2 truncation.
    for (tag, row_bytes) in [("q8", 136usize), ("q4", 72usize)] {
        let path = unique_tmp_basalt(&format!("ple_nvme_{tag}"));
        let mut bytes = vec![0u8; total_rows as usize * row_bytes];
        for r in 0..total_rows as usize {
            // Valid f16 scale = 1.0 (0x3C00) in each block so decoded values are finite & distinct.
            let blk_bytes = if row_bytes == 136 { 34 } else { 18 };
            for b in 0..4usize {
                let off = r * row_bytes + b * blk_bytes;
                bytes[off] = 0x00;
                bytes[off + 1] = 0x3C;
                for j in 2..blk_bytes {
                    bytes[off + j] = ((r * 13 + b * 7 + j) & 0x7f) as u8;
                }
            }
        }
        std::fs::write(&path, &bytes).unwrap();
        let cache_mib = 4u64;
        let reader =
            PleNvmeReader::open_with_cache_mib(&path, total_rows, dim, cache_mib).unwrap();
        let entry_bytes = row_bytes + std::mem::size_of::<u64>();
        let budget = (cache_mib as usize) * 1024 * 1024;
        let actual_bytes = reader.cache_capacity_rows() * entry_bytes;
        assert!(
            actual_bytes * 100 >= budget * 98,
            "{tag} cache utilized only {actual_bytes}/{budget} B (Po2 truncation regression)"
        );

        // Cold batch of 80 rows (exercises >= 64 misses fan-out).
        let ids_cold: Vec<u64> = (0..80).collect();
        let mut out_cold = vec![0.0f32; ids_cold.len() * dim];
        reader.read_rows_f32(&ids_cold, &mut out_cold).unwrap();
        let reads_after_cold = reader.rows_read();
        assert_eq!(reads_after_cold, 80);

        // Warm batch of 64 rows (all hits -> inline cache fast-path, zero disk reads).
        let ids_warm: Vec<u64> = (0..64).collect();
        let mut out_warm = vec![0.0f32; ids_warm.len() * dim];
        let hits_before = reader.cache_hits();
        reader.read_rows_f32(&ids_warm, &mut out_warm).unwrap();
        assert_eq!(
            reader.rows_read(),
            reads_after_cold,
            "warm cache must perform 0 disk reads"
        );
        assert_eq!(reader.cache_hits(), hits_before + 64);
        assert_eq!(&out_warm[..], &out_cold[..64 * dim]);

        // Mixed hits + misses (128 rows: even indices warm 0..64, odd indices cold 80..144).
        let mut ids_mix = Vec::with_capacity(128);
        for i in 0..64u64 {
            ids_mix.push(i);
            ids_mix.push(80 + i);
        }
        let mut out_mix = vec![0.0f32; ids_mix.len() * dim];
        reader.read_rows_f32(&ids_mix, &mut out_mix).unwrap();
        assert_eq!(reader.rows_read(), reads_after_cold + 64);
        // Verify every row in mixed output matches single-row reference read with cache disabled.
        let uncached = PleNvmeReader::open_with_cache_mib(&path, total_rows, dim, 0).unwrap();
        let mut out_ref = vec![0.0f32; ids_mix.len() * dim];
        uncached.read_rows_f32(&ids_mix, &mut out_ref).unwrap();
        assert_eq!(out_mix, out_ref);

        let _ = std::fs::remove_file(&path);
    }

    // Verify thread-cap scaling for >= 64 misses is not throttled to 4 when host has > 4 cores.
    let nproc = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    assert_eq!(PleNvmeReader::miss_thread_count(1), 1);
    assert_eq!(PleNvmeReader::miss_thread_count(7), 1);
    assert_eq!(PleNvmeReader::miss_thread_count(64), nproc.min(16));
}

#[test]
fn ple_nvme_reader_real_file_matches_plain_read() {
    let Ok(path) = std::env::var("BARBATOS_PLE_NVME_TEST_FILE") else {
        return;
    };
    let path = PathBuf::from(path);
    let meta = std::fs::metadata(&path).unwrap();
    let dim = 128usize;
    let row_bytes = 256usize;
    let total_rows = meta.len() / row_bytes as u64;
    let reader = PleNvmeReader::open(&path, total_rows, dim).unwrap();
    let f = File::open(&path).unwrap();
    let ids = [
        0u64,
        1,
        15999,
        total_rows / 2,
        total_rows - 2,
        total_rows - 1,
        777_777,
        42,
    ];
    let mut out = vec![0.0f32; ids.len() * dim];
    reader.read_rows_f32(&ids, &mut out).unwrap();
    use std::os::unix::fs::FileExt;
    let mut buf = vec![0u8; row_bytes];
    for (i, &rid) in ids.iter().enumerate() {
        f.read_exact_at(&mut buf, rid * row_bytes as u64).unwrap();
        for j in 0..dim {
            let bits = u16::from_le_bytes([buf[j * 2], buf[j * 2 + 1]]);
            let expect = f32::from_bits((bits as u32) << 16);
            assert_eq!(out[i * dim + j].to_bits(), expect.to_bits());
        }
    }
}
