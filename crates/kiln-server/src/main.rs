mod multimodal;
mod server;
mod worker_supervisor;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};
use kiln_core::{
    sample_token, EngineConfig, Inkling2Executor, Inkling2Weights, KilnEngine, LoopScheduleMode,
    PagedKvArenaGpu, SlotMicroGpu,
};
use kiln_cuda_sys::{CudaStream, KilnKvEncoding, KILN_PAGE_TOKENS};
use kiln_loader::{BasaltContainer, ChatMessage, ChatTemplateOptions, InklingTokenizer, ModelPack};

use crate::worker_supervisor::{
    TirWorkerSupervisor, WorkerSupervisorConfig, DEFAULT_TIR_WORKER_SCRIPT,
};

#[derive(Parser)]
#[command(name = "kiln", about = "Clean-slate Looped MoE + TIR + RSI Inference Engine")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Inspect a BASALTMF v2 (.basalt) pack and verify CUDA device readiness
    Inspect {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value_t = false)]
        verify_all_sha: bool,
    },
    /// Run greedy or sampled generation directly on GPU (Phase 2 verification)
    Generate {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 32)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value = "none")]
        reasoning_effort: String,
        #[arg(long, default_value_t = false)]
        residual_compact: bool,
    },
    /// Start the Modesty-compatible HTTP/SSE + TIR + Live RSI inference server
    Serve {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value = "127.0.0.1:8012")]
        bind: String,
        #[arg(long, default_value_t = 65536)]
        max_ctx: usize,
        #[arg(long)]
        tir_worker_socket: Option<PathBuf>,
        #[arg(long)]
        tir_kernel_token_file: Option<PathBuf>,
        #[arg(long)]
        nvme_slab_path: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        load_dflash2: bool,
        #[arg(long, default_value_t = true)]
        auto_residual_compact: bool,
        /// Auto-spawn and supervise tir_worker.py if no worker is already running at the socket
        #[arg(long, default_value_t = false)]
        auto_spawn_tir_worker: bool,
        /// Optional custom path to tir_worker.py (used with --auto-spawn-tir-worker)
        #[arg(long)]
        tir_worker_script: Option<PathBuf>,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Inspect {
            model,
            verify_all_sha,
        } => {
            let gpu = kiln_cuda_sys::init_device(0)?;
            println!(
                "GPU [{}]: {} (SM {}.{}, VRAM {:.2} / {:.2} GiB free)",
                gpu.device_id,
                gpu.name,
                gpu.compute_major,
                gpu.compute_minor,
                gpu.free_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                gpu.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            );

            let pack = BasaltContainer::open(&model)?;
            let g = pack.geometry();
            println!(
                "Pack: {} ({:.2} GiB, {} sections, {} dense tensors, rsi_tag={:?})",
                g.model_name,
                pack.file_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                pack.sections().len(),
                pack.tensor_count(),
                pack.rsi_patch_tag(),
            );
            println!(
                "Looped Geometry: {} physical layers ({} prelude + {}..{} x {} passes + {} coda = {} visits)",
                g.n_layers,
                g.loop_start,
                g.loop_start,
                g.loop_end,
                g.loop_passes,
                g.n_layers - g.loop_end,
                g.visits.len(),
            );
            println!(
                "Split-State KV (FP8): {} SWA visits + {} full visits ({:.1} KiB/tok full, {:.1} MiB/slot fixed micro-state)",
                g.num_swa_visits,
                g.num_full_visits,
                g.full_kv_bytes_per_token_fp8() as f64 / 1024.0,
                g.micro_state_bytes_per_slot_fp8(8) as f64 / (1024.0 * 1024.0),
            );
            if let Some(df) = pack.dflash2_geometry() {
                println!(
                    "DFlash2 Drafter: {} blocks x block_size {}, {} heads/{} KV, mask_id={}",
                    df.block_count, df.block_size, df.head_count, df.head_count_kv, df.mask_token_id
                );
            }

            let assets = pack.tokenizer_assets()?;
            let tok = InklingTokenizer::from_assets(&assets)?;
            println!(
                "Tokenizer: {} vocab tokens, eos={}, pad={}",
                tok.vocab_size(),
                tok.eos_token_id,
                tok.pad_token_id
            );

            if verify_all_sha {
                for name in pack.sections().keys() {
                    let ok = pack.verify_section_sha256(name)?;
                    println!("  SHA-256 [{name}]: {}", if ok { "OK" } else { "MISMATCH" });
                    if !ok {
                        anyhow::bail!("SHA-256 mismatch on section {name}");
                    }
                }
            }
            Ok(())
        }
        Cmd::Generate {
            model,
            prompt,
            max_tokens,
            temperature,
            reasoning_effort,
            residual_compact,
        } => {
            let gpu = kiln_cuda_sys::init_device(0)?;
            let stream = CudaStream::new()?;
            let pack = BasaltContainer::open(&model)?;
            let tok = InklingTokenizer::from_assets(&pack.tokenizer_assets()?)?;
            let weights = Inkling2Weights::load_from_pack(&pack, &stream)?;
            println!(
                "Loaded {} onto {} ({:.2} GiB VRAM in {} ms)",
                weights.geo.model_name,
                gpu.name,
                weights.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                weights.load_elapsed_ms
            );

            let rendered = tok.render_chat(
                &[ChatMessage {
                    role: "user".to_string(),
                    content: Some(prompt),
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                }],
                &[],
                &ChatTemplateOptions {
                    reasoning_effort,
                    add_generation_prompt: true,
                    preserve_thinking: false,
                },
            )?;
            let prompt_ids = tok.encode(&rendered, true);
            println!("Prompt ({} tok): {}", prompt_ids.len(), rendered.replace('\n', "\\n"));

            let g = weights.geo.clone();
            let max_ctx = (prompt_ids.len() + max_tokens + 64).max(512);
            let max_pages = (max_ctx + KILN_PAGE_TOKENS - 1) / KILN_PAGE_TOKENS + 2;
            let mut micro = SlotMicroGpu::alloc(g.num_swa_visits, g.visits.len(), g.sliding_window, g.n_embd, &stream)?;
            let mut arena = PagedKvArenaGpu::alloc(max_pages, max_pages, &stream)?;
            let mut exec = Inkling2Executor::new(weights, stream, max_ctx)?;

            let page_ids: Vec<u32> = (0..max_pages as u32).collect();
            let res2_ids: Vec<u32> = (0..max_pages as u32).collect();
            let mut page_encs = vec![KilnKvEncoding::Fp8Exact as u8; max_pages];

            let t_prefill = std::time::Instant::now();
            let mut logits = exec
                .forward_chunk(
                    &prompt_ids,
                    0,
                    &mut micro,
                    &mut arena,
                    &page_ids,
                    &res2_ids,
                    &page_encs,
                    None,
                    LoopScheduleMode::Exact,
                    true,
                )?
                .unwrap();
            let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

            if residual_compact {
                let full_pages = prompt_ids.len() / KILN_PAGE_TOKENS;
                for pg in 0..full_pages {
                    exec.compact_page_to_residual(&mut arena, page_ids[pg], res2_ids[pg])?;
                    page_encs[pg] = KilnKvEncoding::LoopResidualInt2 as u8;
                }
                println!("Compacted {full_pages} full prompt page(s) to Cross-Loop ResidualQuant INT2");
            }

            let mut pos = prompt_ids.len();
            let mut generated = Vec::with_capacity(max_tokens);
            let mut next_id = sample_token(&logits, temperature);
            let t_dec = std::time::Instant::now();
            let mut t_steady = None;
            let mut capture_ms = 0.0f64;
            for step in 0..max_tokens {
                generated.push(next_id);
                if next_id == tok.eos_token_id {
                    break;
                }
                if step + 1 < max_tokens {
                    if step == 1 && t_steady.is_none() {
                        capture_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
                        t_steady = Some(std::time::Instant::now());
                    }
                    if temperature <= 0.0 {
                        next_id = exec.decode_step_greedy_graph(
                            next_id,
                            pos,
                            &mut micro,
                            &mut arena,
                            &page_ids,
                            &res2_ids,
                            &page_encs,
                            None,
                            LoopScheduleMode::Exact,
                        )?;
                    } else {
                        logits = exec
                            .forward_chunk(
                                &[next_id],
                                pos,
                                &mut micro,
                                &mut arena,
                                &page_ids,
                                &res2_ids,
                                &page_encs,
                                None,
                                LoopScheduleMode::Exact,
                                true,
                            )?
                            .unwrap();
                        next_id = sample_token(&logits, temperature);
                    }
                    pos += 1;
                }
            }
            let dec_s = t_dec.elapsed().as_secs_f64();
            let steady_toks = generated.len().saturating_sub(2);
            let steady_tps = t_steady
                .map(|ts| steady_toks as f64 / ts.elapsed().as_secs_f64().max(1e-6))
                .unwrap_or(generated.len() as f64 / dec_s.max(1e-6));
            let text = tok.decode(&generated, false);
            println!(
                "Generated {} tok (prefill {:.1} ms, capture {:.1} ms, steady {:.1} tok/s [{:.2} ms/tok], overall {:.1} tok/s, cuda_graphs: {} cap / {} replay): {}",
                generated.len(),
                prefill_ms,
                capture_ms,
                steady_tps,
                1000.0 / steady_tps.max(1e-6),
                generated.len() as f64 / dec_s.max(1e-6),
                exec.graph_captures,
                exec.graph_replays,
                text
            );
            println!("Token IDs: {:?}", generated);
            Ok(())
        }
        Cmd::Serve {
            model,
            bind,
            max_ctx,
            tir_worker_socket,
            tir_kernel_token_file,
            nvme_slab_path,
            load_dflash2,
            auto_residual_compact,
            auto_spawn_tir_worker,
            tir_worker_script,
        } => {
            let mut worker_supervisor = if auto_spawn_tir_worker {
                let script_path = tir_worker_script
                    .unwrap_or_else(|| PathBuf::from(DEFAULT_TIR_WORKER_SCRIPT));
                let sup = TirWorkerSupervisor::ensure_or_spawn(WorkerSupervisorConfig {
                    socket_path: tir_worker_socket.clone(),
                    script_path,
                    ..WorkerSupervisorConfig::default()
                })?;
                Some(sup)
            } else {
                None
            };

            let resolved_worker_socket = worker_supervisor
                .as_ref()
                .map(|sup| sup.socket_path().to_path_buf())
                .or(tir_worker_socket);

            let mut cfg = EngineConfig::default_for_model(model);
            cfg.max_context_tokens = max_ctx;
            cfg.tir_worker_socket = resolved_worker_socket;
            cfg.tir_kernel_token_file = tir_kernel_token_file;
            cfg.nvme_slab_path = nvme_slab_path;
            cfg.load_dflash2 = load_dflash2;
            cfg.auto_residual_compact = auto_residual_compact;
            let engine = KilnEngine::load(cfg)?;
            let serve_res = server::serve(engine, &bind).await;
            if let Some(mut sup) = worker_supervisor.take() {
                sup.shutdown();
            }
            serve_res?;
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_serve_flags_backwards_compatible_with_verify_e2e_live() {
        let cli = Cli::try_parse_from([
            "kiln",
            "serve",
            "--model",
            "/tmp/test.basalt",
            "--bind",
            "127.0.0.1:8012",
            "--max-ctx",
            "32768",
            "--tir-kernel-token-file",
            "/tmp/.kiln_kernel_token",
            "--nvme-slab-path",
            "/tmp/kv_slab.bin",
            "--load-dflash2",
            "--auto-residual-compact",
        ])
        .expect("verify_e2e_live.py CLI invocation must parse cleanly");

        match cli.cmd {
            Cmd::Serve {
                model,
                bind,
                max_ctx,
                tir_worker_socket,
                tir_kernel_token_file,
                nvme_slab_path,
                load_dflash2,
                auto_residual_compact,
                auto_spawn_tir_worker,
                tir_worker_script,
            } => {
                assert_eq!(model, PathBuf::from("/tmp/test.basalt"));
                assert_eq!(bind, "127.0.0.1:8012");
                assert_eq!(max_ctx, 32768);
                assert_eq!(tir_worker_socket, None);
                assert_eq!(
                    tir_kernel_token_file,
                    Some(PathBuf::from("/tmp/.kiln_kernel_token"))
                );
                assert_eq!(nvme_slab_path, Some(PathBuf::from("/tmp/kv_slab.bin")));
                assert!(load_dflash2);
                assert!(auto_residual_compact);
                assert!(!auto_spawn_tir_worker);
                assert_eq!(tir_worker_script, None);
            }
            _ => panic!("expected Cmd::Serve"),
        }
    }

    #[test]
    fn cli_serve_accepts_auto_spawn_tir_worker_and_script() {
        let cli = Cli::try_parse_from([
            "kiln",
            "serve",
            "--model",
            "/tmp/test.basalt",
            "--tir-worker-socket",
            "/tmp/tir.sock",
            "--auto-spawn-tir-worker",
            "--tir-worker-script",
            "/opt/custom/tir_worker.py",
        ])
        .expect("auto-spawn flags must parse cleanly");

        match cli.cmd {
            Cmd::Serve {
                tir_worker_socket,
                auto_spawn_tir_worker,
                tir_worker_script,
                ..
            } => {
                assert_eq!(tir_worker_socket, Some(PathBuf::from("/tmp/tir.sock")));
                assert!(auto_spawn_tir_worker);
                assert_eq!(
                    tir_worker_script,
                    Some(PathBuf::from("/opt/custom/tir_worker.py"))
                );
            }
            _ => panic!("expected Cmd::Serve"),
        }
    }
}
