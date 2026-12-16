mod dsv41_server;
mod multimodal;
mod profile;
mod server;
mod worker_supervisor;

use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{anyhow, Result};
use barbatos_core::{
    KvQuant, Qwen4Executor, Qwen4PeerRuntime, Qwen4SlotStateGpu, Qwen4Weights, SpecMethod,
};
use barbatos_cuda_sys::CudaStream;
use barbatos_loader::{
    BasaltContainer, ChatMessage, ChatTemplateOptions, ModelArch, ModelPack, Qwen4Tokenizer,
};
use clap::{Parser, Subcommand, ValueEnum};
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Record};
use tracing::{Event, Id, Level, Metadata, Subscriber};

use crate::worker_supervisor::{
    default_tir_worker_script, TirWorkerSupervisor, WorkerSupervisorConfig,
};

struct StderrSubscriber {
    default_level: Option<Level>,
    targets: Vec<(String, Option<Level>)>,
    next_id: AtomicU64,
}

impl StderrSubscriber {
    fn from_env() -> Self {
        let spec = std::env::var("RUST_LOG").unwrap_or_else(|_| "info".to_string());
        Self::from_filter(&spec)
    }

    fn from_filter(spec: &str) -> Self {
        let mut default_level = Some(Level::INFO);
        let mut targets = Vec::new();
        for raw_part in spec.split(',') {
            let part = raw_part.trim();
            if part.is_empty() {
                continue;
            }
            if let Some((target, lvl_str)) = part.split_once('=') {
                if let Some(parsed) = parse_level_directive(lvl_str.trim()) {
                    let t = target.trim();
                    if !t.is_empty() {
                        targets.push((t.to_string(), parsed));
                    }
                }
            } else if let Some(parsed) = parse_level_directive(part) {
                default_level = parsed;
            }
        }
        targets.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        Self {
            default_level,
            targets,
            next_id: AtomicU64::new(1),
        }
    }

    fn max_level_for(&self, target: &str) -> Option<Level> {
        for (prefix, lvl) in &self.targets {
            if target == prefix
                || target
                    .strip_prefix(prefix.as_str())
                    .map(|rest| rest.starts_with("::"))
                    .unwrap_or(false)
            {
                return *lvl;
            }
        }
        self.default_level
    }
}

fn parse_level_directive(raw: &str) -> Option<Option<Level>> {
    match raw.to_ascii_lowercase().as_str() {
        "off" => Some(None),
        "error" => Some(Some(Level::ERROR)),
        "warn" | "warning" => Some(Some(Level::WARN)),
        "info" => Some(Some(Level::INFO)),
        "debug" => Some(Some(Level::DEBUG)),
        "trace" => Some(Some(Level::TRACE)),
        _ => None,
    }
}

fn level_rank(level: &Level) -> u8 {
    match *level {
        Level::ERROR => 1,
        Level::WARN => 2,
        Level::INFO => 3,
        Level::DEBUG => 4,
        Level::TRACE => 5,
    }
}

struct LineVisitor {
    message: Option<String>,
    fields: Vec<(String, String)>,
}

impl Visit for LineVisitor {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        let rendered = format!("{value:?}");
        if field.name() == "message" {
            self.message = Some(rendered);
        } else {
            self.fields.push((field.name().to_string(), rendered));
        }
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "message" {
            self.message = Some(value.to_string());
        } else {
            self.fields
                .push((field.name().to_string(), value.to_string()));
        }
    }
}

impl Subscriber for StderrSubscriber {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        match self.max_level_for(metadata.target()) {
            Some(max) => level_rank(metadata.level()) <= level_rank(&max),
            None => false,
        }
    }

    fn new_span(&self, _span: &Attributes<'_>) -> Id {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        Id::from_u64(if id == 0 { 1 } else { id })
    }

    fn record(&self, _span: &Id, _values: &Record<'_>) {}

    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

    fn event(&self, event: &Event<'_>) {
        let meta = event.metadata();
        if !self.enabled(meta) {
            return;
        }
        let mut visitor = LineVisitor {
            message: None,
            fields: Vec::new(),
        };
        event.record(&mut visitor);

        let mut body = visitor.message.unwrap_or_default();
        for (k, v) in visitor.fields {
            if !body.is_empty() {
                body.push(' ');
            }
            body.push_str(&k);
            body.push('=');
            body.push_str(&v);
        }
        let mut stderr = std::io::stderr().lock();
        let _ = writeln!(stderr, "[{}] {}: {}", meta.level(), meta.target(), body);
    }

    fn enter(&self, _span: &Id) {}

    fn exit(&self, _span: &Id) {}
}

#[derive(Parser)]
#[command(
    name = "barbatos",
    about = "Clean-slate Looped MoE + TIR + RSI Inference Engine"
)]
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
        /// Speculative decoding method: `dflash2` | `none`.
        /// Bare `--spec` (no value) means `dflash2`, preserving the legacy
        /// boolean-flag behavior. Without `--spec`, the method is derived
        /// from the legacy flags (`--qwen4-dflash2` dir present).
        #[arg(long, value_enum, num_args = 0..=1, default_missing_value = "dflash2")]
        spec: Option<SpecMethodArg>,
        /// Optional loop pass override for Qwen4-35B-A3B (1, 2, or 3; defaults to pack's Gen-4 passes=2)
        #[arg(long)]
        loop_passes: Option<usize>,
        /// Optional loop exit-blend alpha override for Qwen4-35B-A3B (defaults to 0.35)
        #[arg(long)]
        loop_alpha: Option<f32>,
        /// Optional Qwen4 DFlash2 speculative drafter directory (`RadixArk/Qwen4-35B-A3B-Dflash2`)
        #[arg(long)]
        qwen4_dflash2: Option<PathBuf>,
        /// Optional hardware profile JSON path (standalone or registry; supports `path.json#profile_id`)
        #[arg(long)]
        profile: Option<String>,
        /// Optional profile_id selector when `--profile` points to a profile registry
        #[arg(long)]
        profile_id: Option<String>,
    },
    /// Start the Modesty-compatible HTTP/SSE + TIR + Live RSI standalone Qwen4 inference server
    Serve {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value = "127.0.0.1:8012")]
        bind: String,
        #[arg(long, default_value_t = 262144)]
        max_ctx: usize,
        #[arg(long)]
        tir_worker_socket: Option<PathBuf>,
        #[arg(long)]
        tir_kernel_token_file: Option<PathBuf>,
        /// Deprecated no-op (retired KV slab tier).
        #[arg(long, hide = true)]
        nvme_slab_path: Option<PathBuf>,
        /// Deprecated no-op (retired Inkling DFlash2 drafter).
        #[arg(long, default_value_t = false, hide = true)]
        load_dflash2: bool,
        /// Speculative decoding method: `dflash2` | `none`.
        /// Without `--spec`, the method is derived from `--qwen4-dflash2` /
        /// `BARBATOS_QWEN4_DFLASH2`, so existing launches are unchanged.
        #[arg(long, value_enum)]
        spec: Option<SpecMethodArg>,
        /// Deprecated no-op (retired Inkling KV compaction).
        #[arg(long, default_value_t = true, hide = true)]
        auto_residual_compact: bool,
        /// Auto-spawn and supervise tir_worker.py if no worker is already running at the socket
        #[arg(long, default_value_t = false)]
        auto_spawn_tir_worker: bool,
        /// Optional custom path to tir_worker.py (used with --auto-spawn-tir-worker)
        #[arg(long)]
        tir_worker_script: Option<PathBuf>,
        /// Deprecated no-op (Dual-Motor retired).
        #[arg(long, hide = true)]
        peer_model: Option<PathBuf>,
        /// Optional JSONL path for version-pinned paired journals (retained for CLI compat)
        #[arg(long)]
        dual_journal: Option<PathBuf>,
        /// Deprecated no-op (Plato's Key retired).
        #[arg(long, hide = true)]
        platos_key: Option<PathBuf>,
        /// Optional Qwen4 DFlash2 speculative drafter directory (`RadixArk/Qwen4-35B-A3B-Dflash2`)
        #[arg(long)]
        qwen4_dflash2: Option<PathBuf>,
        /// Optional hardware profile JSON path (standalone or registry; supports `path.json#profile_id`)
        #[arg(long)]
        profile: Option<String>,
        /// Optional profile_id selector when `--profile` points to a profile registry
        #[arg(long)]
        profile_id: Option<String>,
    },
}

/// CLI spelling of the speculative decoding selector (`--spec`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum SpecMethodArg {
    Dflash2,
    None,
}

impl SpecMethodArg {
    fn to_core(self) -> SpecMethod {
        match self {
            SpecMethodArg::Dflash2 => SpecMethod::Dflash2,
            SpecMethodArg::None => SpecMethod::None,
        }
    }
}

/// Resolve the effective speculative method: explicit CLI `--spec` wins,
/// then the profile's `spec_method`, then derivation from the legacy
/// flags (`derived_dflash2`).
fn resolve_spec_method(
    cli_spec: Option<SpecMethodArg>,
    active_profile: Option<&profile::HardwareProfile>,
    derived_dflash2: bool,
) -> Result<SpecMethod> {
    if let Some(s) = cli_spec {
        return Ok(s.to_core());
    }
    if let Some(p) = active_profile {
        if let Some(ref name) = p.runtime_config.spec_method {
            return SpecMethod::from_name(name).ok_or_else(|| {
                anyhow!(
                    "invalid spec_method '{name}' in hardware profile \
                     (expected one of: dflash2, none)"
                )
            });
        }
    }
    Ok(if derived_dflash2 {
        SpecMethod::Dflash2
    } else {
        SpecMethod::None
    })
}

/// Resolve the KV storage format from the hardware profile's
/// `runtime_config.kv_quant` (default FP8). NVFP4 composes with any spec
/// method: the verify forward routes KV through the NVFP4 kernels.
fn resolve_kv_quant(
    active_profile: Option<&profile::HardwareProfile>,
    _spec_qwen4: SpecMethod,
) -> Result<KvQuant> {
    let mut quant = KvQuant::Fp8;
    if let Some(p) = active_profile {
        if let Some(ref name) = p.runtime_config.kv_quant {
            quant = KvQuant::from_name(name).ok_or_else(|| {
                anyhow!(
                    "invalid kv_quant '{name}' in hardware profile \
                     (expected one of: fp8, none, nvfp4)"
                )
            })?;
        }
    }
    Ok(quant)
}

/// Hard startup validation for an explicit/derived speculative selection on Qwen4.
fn validate_spec_qwen4(method: SpecMethod, dflash2_dir_supplied: bool) -> Result<()> {
    match method {
        SpecMethod::Dflash2 => {
            if !dflash2_dir_supplied {
                anyhow::bail!(
                    "--spec dflash2 requires a DFlash2 drafter \
                     (--qwen4-dflash2 <dir> or BARBATOS_QWEN4_DFLASH2)"
                );
            }
            Ok(())
        }
        SpecMethod::None => Ok(()),
    }
}

fn cli_arg_was_passed(flag: &str) -> bool {
    let prefix = format!("{flag}=");
    std::env::args()
        .skip(1)
        .any(|a| a == flag || a.starts_with(&prefix))
}

fn load_and_activate_profile(
    profile_path: Option<&str>,
    profile_id: Option<&str>,
) -> Option<profile::HardwareProfile> {
    let spec = profile_path?;
    let loaded = match profile::HardwareProfile::load(spec, profile_id) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: failed to load hardware profile '{}': {e:#}", spec);
            std::process::exit(2);
        }
    };
    if let Err(e) = loaded.validate() {
        eprintln!(
            "error: invalid hardware profile '{}' (id={}): {e:#}",
            spec, loaded.profile_id
        );
        std::process::exit(2);
    }
    loaded.apply_env_defaults();
    println!("{}", loaded.startup_log_line());
    Some(loaded)
}

#[tokio::main]
async fn main() -> Result<()> {
    let _ = tracing::subscriber::set_global_default(StderrSubscriber::from_env());
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Inspect {
            model,
            verify_all_sha,
        } => {
            let gpu = barbatos_cuda_sys::init_device(0)?;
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
            let assets = pack.tokenizer_assets()?;
            if pack.arch() == ModelArch::DeepSeek41 {
                dsv41_server::print_dsv41_inspect(&pack)?;
                let dtok = barbatos_loader::DeepSeek41Tokenizer::from_assets(&assets)?;
                println!(
                    "Tokenizer (DeepSeek-V4.1 BPE): {} vocab tokens, bos={}, eos={}",
                    dtok.vocab_size(),
                    dtok.bos_token_id,
                    dtok.eos_token_id
                );
            } else if pack.arch() == ModelArch::Qwen4Moe {
                let qg = pack
                    .qwen4_geometry()
                    .ok_or_else(|| anyhow!("Qwen4 pack missing qwen4_geometry metadata"))?;
                println!(
                    "Qwen4-35B-A3B: {}L (30 GDN + 10 QSA), H={}, HC={}, experts={} top-{}, loop=[{}, {})x{} alpha={}",
                    qg.n_layers, qg.n_embd, qg.hc_count, qg.n_expert, qg.n_expert_used,
                    qg.loop_start, qg.loop_end, qg.loop_passes, qg.loop_alpha
                );
                if let Some(ref ple) = qg.ple {
                    println!(
                        "Offloaded PLE: {} rows x {} ({} B/row, 0 GiB VRAM)",
                        ple.total_rows, ple.dim, ple.row_bytes
                    );
                }
                let qtok = Qwen4Tokenizer::from_assets(&assets)?;
                println!(
                    "Tokenizer (tiktoken): {} vocab tokens, eos={}, im_start={}",
                    qtok.vocab_size(),
                    qtok.eos_token_id,
                    qtok.im_start_id
                );
            } else {
                anyhow::bail!(
                    "unsupported pack arch {:?}: supported packs are Qwen4-35B-A3B and DeepSeek-V4.1",
                    pack.arch()
                );
            }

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
            spec,
            loop_passes,
            loop_alpha,
            qwen4_dflash2,
            profile,
            profile_id,
        } => {
            let _ = temperature;
            let active_profile =
                load_and_activate_profile(profile.as_deref(), profile_id.as_deref());
            // Speculative method resolution (see `resolve_spec_method`):
            // Qwen4 derives DFlash2 from a supplied drafter dir/env.
            let qwen4_drafter_supplied = qwen4_dflash2.is_some()
                || std::env::var("BARBATOS_QWEN4_DFLASH2")
                    .map(|v| !v.trim().is_empty())
                    .unwrap_or(false);
            let spec_qwen4 =
                resolve_spec_method(spec, active_profile.as_ref(), qwen4_drafter_supplied)?;
            let kv_qwen4 = resolve_kv_quant(active_profile.as_ref(), spec_qwen4)?;
            let _ = residual_compact;
            let gpu = barbatos_cuda_sys::init_device(0)?;
            let stream = CudaStream::new()?;
            let pack = BasaltContainer::open(&model)?;
            if pack.arch() == ModelArch::Qwen4Moe {
                validate_spec_qwen4(spec_qwen4, qwen4_drafter_supplied)?;
                let pack = std::sync::Arc::new(pack);
                let tok = Qwen4Tokenizer::from_assets(&pack.tokenizer_assets()?)?;
                if qwen4_dflash2.is_some() && std::env::var_os("BARBATOS_QWEN4_DFLASH2_RESERVE").is_none() {
                    std::env::set_var("BARBATOS_QWEN4_DFLASH2_RESERVE", "1");
                }
                let t_load = std::time::Instant::now();
                let weights = std::sync::Arc::new(Qwen4Weights::load(pack, &stream)?);
                println!(
                    "Loaded {} onto {} ({:.2} GiB VRAM in {:.0} ms; PLE 10.73 GiB offloaded)",
                    weights.geometry.model_name,
                    gpu.name,
                    weights.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    t_load.elapsed().as_secs_f64() * 1000.0,
                );
                let rendered = tok.render_chat_prompt(
                    &[ChatMessage {
                        role: "user".to_string(),
                        content: Some(prompt),
                        reasoning_content: None,
                        tool_calls: None,
                        tool_call_id: None,
                        name: None,
                        images: Vec::new(),
                    }],
                    &ChatTemplateOptions {
                        reasoning_effort,
                        add_generation_prompt: true,
                        preserve_thinking: false,
                    },
                );
                let prompt_ids = tok.encode(&rendered, true);
                println!(
                    "Prompt ({} tok): {}",
                    prompt_ids.len(),
                    rendered.replace('\n', "\\n")
                );
                println!("Prompt IDs: {:?}", prompt_ids);
                let max_ctx = (prompt_ids.len() + max_tokens + 64).max(512);
                let alloc_passes = loop_passes
                    .unwrap_or(weights.geometry.loop_passes)
                    .clamp(1, 3);
                let mut slot = Qwen4SlotStateGpu::alloc_for_passes_kv(
                    &weights,
                    max_ctx,
                    alloc_passes,
                    &stream,
                    kv_qwen4,
                )?;
                let mut exec = Qwen4Executor::new_with_max_passes(weights, alloc_passes)?;
                if spec_qwen4 == SpecMethod::Dflash2 {
                    if let Some(ref df_dir) = qwen4_dflash2 {
                        let vram = exec.attach_dflash2(df_dir)?;
                        let df = exec
                            .dflash2
                            .as_ref()
                            .ok_or_else(|| anyhow!("DFlash2 drafter missing after attach_dflash2"))?;
                        println!(
                            "Attached Qwen4 DFlash2 drafter {} ({:.2} MiB VRAM, tap_mode={:?}, tap_first_pass={}, layers={:?})",
                            df_dir.display(),
                            vram as f64 / (1024.0 * 1024.0),
                            df.tap_mode,
                            df.tap_first_pass,
                            df.weights.target_layers,
                        );
                    }
                }
                exec.set_spec_method(spec_qwen4)?;
                println!("Speculative method: {}", spec_qwen4.as_str());
                exec.set_kv_quant(kv_qwen4)?;
                println!("KV quant: {}", kv_qwen4.as_str());
                if let Some(p) = loop_passes {
                    exec.loop_cfg.passes = p.clamp(1, 3);
                }
                if let Some(a) = loop_alpha {
                    exec.loop_cfg.alpha = a;
                }
                println!(
                    "Loop schedule: [{}, {}) x {} passes, alpha={:.2} (exit blend)",
                    exec.loop_cfg.loop_start,
                    exec.loop_cfg.loop_end,
                    exec.loop_cfg.passes,
                    exec.loop_cfg.alpha
                );

                let t_pre = std::time::Instant::now();
                let first_top = exec.forward_tokens_topk(&mut slot, &prompt_ids, 16, false)?;
                let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
                println!(
                    "Prefill: {:.1} ms | top-1 id={} (p={:.4}, H={:.3}, margin={:.3})",
                    prefill_ms,
                    first_top.token_ids[0],
                    first_top.probs[0],
                    first_top.entropy,
                    first_top.margin
                );

                let mut generated = Vec::with_capacity(max_tokens);
                let mut next = first_top.token_ids[0];
                let t_dec = std::time::Instant::now();
                let use_qwen4_spec = exec.has_active_drafter();
                'q4_gen: while generated.len() < max_tokens {
                    if next == tok.eos_token_id || next == tok.im_end_id {
                        break;
                    }
                    generated.push(next);
                    if generated.len() >= max_tokens {
                        break;
                    }
                    if use_qwen4_spec {
                        let rem = max_tokens - generated.len();
                        let max_d = (rem.saturating_sub(1))
                            .min(exec.active_max_drafts())
                            .min(barbatos_core::QDF2_MAX_DRAFTS);
                        let res = exec.speculative_step(&mut slot, next, max_d.max(1))?;
                        let m = res.tokens.len();
                        for &t in &res.tokens[..m.saturating_sub(1)] {
                            if t == tok.eos_token_id || t == tok.im_end_id {
                                break 'q4_gen;
                            }
                            generated.push(t);
                            if generated.len() >= max_tokens {
                                break 'q4_gen;
                            }
                        }
                        next = res.tokens[m - 1];
                    } else {
                        let top = exec.forward_tokens_topk(&mut slot, &[next], 8, false)?;
                        next = top.token_ids[0];
                    }
                }
                let dec_s = t_dec.elapsed().as_secs_f64().max(1e-6);
                let text = tok.decode(&generated);
                if let Some(ref df) = exec.dflash2 {
                    let al = if df.total_steps > 0 {
                        df.total_accepted_tokens as f64 / df.total_steps as f64
                    } else {
                        0.0
                    };
                    println!(
                        "DFlash2 Spec Stats: steps={}, accepted_toks={}, AL={:.3} tok/step, draft_graphs={} cap / {} replay",
                        df.total_steps, df.total_accepted_tokens, al, df.graph_captures, df.graph_replays
                    );
                }
                println!(
                    "\nGenerated {} tokens in {:.2}s ({:.1} tok/s):\n{}\n",
                    generated.len(),
                    dec_s,
                    generated.len() as f64 / dec_s,
                    text
                );
                println!("Token IDs: {:?}", generated);
                return Ok(());
            }
            anyhow::bail!(
                "unsupported pack arch {:?}: only Qwen4-35B-A3B packs are supported",
                pack.arch()
            )
        }
        Cmd::Serve {
            model,
            bind,
            max_ctx,
            tir_worker_socket,
            tir_kernel_token_file,
            nvme_slab_path,
            load_dflash2,
            spec,
            auto_residual_compact,
            auto_spawn_tir_worker,
            tir_worker_script,
            peer_model,
            dual_journal,
            platos_key,
            qwen4_dflash2,
            profile,
            profile_id,
        } => {
            let active_profile =
                load_and_activate_profile(profile.as_deref(), profile_id.as_deref());
            let max_ctx = if cli_arg_was_passed("--max-ctx") {
                max_ctx
            } else if let Some(ref p) = active_profile {
                p.runtime_config.max_ctx
            } else {
                max_ctx
            };
            let _ = (&nvme_slab_path, load_dflash2, auto_residual_compact, &peer_model, &platos_key);
            let deprecated_flags: Vec<&str> = [
                "--nvme-slab-path",
                "--load-dflash2",
                "--auto-residual-compact",
                "--peer-model",
                "--platos-key",
            ]
            .into_iter()
            .filter(|flag| cli_arg_was_passed(flag))
            .collect();
            if !deprecated_flags.is_empty() {
                tracing::warn!(
                    flags = ?deprecated_flags,
                    "ignoring deprecated no-op CLI flags (retired Inkling / Dual-Motor features)"
                );
            }
            // Speculative method resolution (see `resolve_spec_method`).
            // Qwen4 derives from the drafter dir/env.
            let qwen4_drafter_supplied = qwen4_dflash2.is_some()
                || std::env::var("BARBATOS_QWEN4_DFLASH2")
                    .map(|v| !v.trim().is_empty())
                    .unwrap_or(false);
            let spec_qwen4 =
                resolve_spec_method(spec, active_profile.as_ref(), qwen4_drafter_supplied)?;
            let kv_qwen4 = resolve_kv_quant(active_profile.as_ref(), spec_qwen4)?;
            let mut worker_supervisor = if auto_spawn_tir_worker {
                let script_path = tir_worker_script.unwrap_or_else(default_tir_worker_script);
                let sup = TirWorkerSupervisor::ensure_or_spawn_async(WorkerSupervisorConfig {
                    socket_path: tir_worker_socket.clone(),
                    script_path,
                    ..WorkerSupervisorConfig::default()
                })
                .await?;
                Some(sup)
            } else {
                None
            };

            let resolved_worker_socket = worker_supervisor
                .as_ref()
                .map(|sup| sup.socket_path().to_path_buf())
                .or(tir_worker_socket);

            let primary_pack = BasaltContainer::open(&model)?;
            let primary_arch = primary_pack.arch();
            if primary_arch == ModelArch::DeepSeek41 {
                let model_name = primary_pack
                    .deepseek41_geometry()
                    .map(|g| g.model_name.clone());
                drop(primary_pack);
                let cfg = dsv41_server::Dsv41ServeConfig::from_env_and_cli(
                    max_ctx,
                    model_name.as_deref(),
                );
                let serve_res = dsv41_server::serve_dsv41_standalone(&model, cfg, &bind).await;
                if let Some(mut sup) = worker_supervisor.take() {
                    sup.shutdown_async().await;
                }
                serve_res?;
                return Ok(());
            }
            if primary_arch == ModelArch::Qwen4Moe {
                validate_spec_qwen4(spec_qwen4, qwen4_drafter_supplied)?;
                drop(primary_pack);
                let gpu_info = barbatos_cuda_sys::init_device(0)?;
                let security_gate = if let Some(ref tf) = tir_kernel_token_file {
                    std::sync::Arc::new(barbatos_tir::TirSecurityGate::from_token_file(tf)?)
                } else {
                    std::sync::Arc::new(barbatos_tir::TirSecurityGate::disabled())
                };
                let qwen4_max_passes = std::env::var("BARBATOS_QWEN4_DEFAULT_PASSES")
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .map(|p| p.clamp(1, 3))
                    .unwrap_or(1);
                println!(
                    "Barbatos Standalone Qwen4: loading {} (max_ctx={}, max_passes={})...",
                    model.display(),
                    max_ctx,
                    qwen4_max_passes
                );
                let qwen4 = Qwen4PeerRuntime::load_standalone_with_kv(
                    &model,
                    max_ctx,
                    qwen4_max_passes,
                    dual_journal,
                    kv_qwen4,
                )?;
                println!("KV quant: {} (standalone Qwen4)", kv_qwen4.as_str());
                if let Some(ref sock) = resolved_worker_socket {
                    let wc = std::sync::Arc::new(barbatos_tir::TirWorkerClient::new(
                        barbatos_tir::TirWorkerConfig::new(sock.clone()),
                    ));
                    qwen4.attach_tir_worker(wc);
                    println!("Qwen4 Tier-1 TIR worker attached at {}", sock.display());
                }
                if spec_qwen4 == SpecMethod::Dflash2 {
                    if let Some(df_dir) = qwen4_dflash2 {
                        let vram = qwen4.attach_dflash2_dir(&df_dir)?;
                        println!(
                            "Qwen4 DFlash2 Block-8 Speculative Drafter loaded from {} ({:.2} MiB VRAM)",
                            df_dir.display(),
                            vram as f64 / (1024.0 * 1024.0)
                        );
                    }
                }
                qwen4.set_spec_method(spec_qwen4)?;
                println!(
                    "Speculative method: {} (standalone Qwen4)",
                    spec_qwen4.as_str()
                );
                let state = std::sync::Arc::new(server::StandaloneQwen4State {
                    qwen4,
                    gpu_info,
                    security_gate,
                });
                let (used_mib, total_mib) = state.gpu_vram_mib();
                println!(
                    "Barbatos Standalone Qwen4 ready: {} ({} chat lanes x {} ctx, passes={}, VRAM {:.1}/{:.1} MiB)",
                    state.qwen4.model_name,
                    state.qwen4.num_chat_lanes(),
                    state.qwen4.max_ctx(),
                    state.qwen4.default_loop_passes(),
                    used_mib,
                    total_mib,
                );
                let serve_res = server::serve_qwen4_standalone(state, &bind).await;
                if let Some(mut sup) = worker_supervisor.take() {
                    sup.shutdown_async().await;
                }
                serve_res?;
                return Ok(());
            }

            anyhow::bail!(
                "unsupported pack arch {:?}: supported packs are Qwen4-35B-A3B and DeepSeek-V4.1",
                primary_arch
            )
        }

    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_serve_flags_backwards_compatible_with_verify_e2e_live() {
        let cli = Cli::try_parse_from([
            "barbatos",
            "serve",
            "--model",
            "/tmp/test.basalt",
            "--bind",
            "127.0.0.1:8012",
            "--max-ctx",
            "32768",
            "--tir-kernel-token-file",
            "/tmp/.barbatos_kernel_token",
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
                spec,
                auto_residual_compact,
                auto_spawn_tir_worker,
                tir_worker_script,
                peer_model,
                dual_journal,
                platos_key,
                qwen4_dflash2,
                profile,
                profile_id,
            } => {
                assert_eq!(spec, None);
                assert_eq!(profile, None);
                assert_eq!(profile_id, None);
                assert_eq!(peer_model, None);
                assert_eq!(dual_journal, None);
                assert_eq!(platos_key, None);
                assert_eq!(qwen4_dflash2, None);
                assert_eq!(model, PathBuf::from("/tmp/test.basalt"));
                assert_eq!(bind, "127.0.0.1:8012");
                assert_eq!(max_ctx, 32768);
                assert_eq!(tir_worker_socket, None);
                assert_eq!(
                    tir_kernel_token_file,
                    Some(PathBuf::from("/tmp/.barbatos_kernel_token"))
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
            "barbatos",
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

    #[test]
    fn spec_resolution_derived_and_profile_precedence() {
        // No --spec, no profile: derived from the legacy signal only.
        assert_eq!(
            resolve_spec_method(None, None, true).unwrap(),
            SpecMethod::Dflash2
        );
        assert_eq!(
            resolve_spec_method(None, None, false).unwrap(),
            SpecMethod::None
        );
        // Explicit --spec always wins over derivation.
        assert_eq!(
            resolve_spec_method(Some(SpecMethodArg::None), None, true).unwrap(),
            SpecMethod::None
        );
        assert_eq!(
            resolve_spec_method(Some(SpecMethodArg::Dflash2), None, false).unwrap(),
            SpecMethod::Dflash2
        );
        // Profile `spec_method` overrides derived flag, while CLI overrides profile.
        let profile_json = r#"{
            "schema_version": "1.0",
            "profile_id": "test-df2",
            "provenance": { "status": "prior", "source": "unit-test", "recorded_at": "2026-12-08T00:00:00Z" },
            "hardware_fingerprint": { "vendor": "nvidia", "backend": "cuda", "arch_tag": "sm_120", "gpu_model": "RTX PRO 6000", "gpu_count": 1, "mem_class": "discrete", "vram_gib": 96.0, "bandwidth_gbps": 1792.0 },
            "model_target": { "mode": "standalone", "primary_model": "qwen4-35b-a3b", "primary_quant": "nvfp4" },
            "runtime_config": { "max_ctx": 32768, "slots": 1, "dflash2_enabled": true, "spec_method": "none", "cuda_graphs": true, "prefill_chunk_rows": 512 },
            "safety_envelope": { "estimated_vram_gib": 30.0, "min_free_vram_gib": 4.0, "max_temp_c": 80, "turbofit_ceiling_tier": "T0" },
            "scorecard": {}
        }"#;
        let prof: profile::HardwareProfile = serde_json::from_str(profile_json).unwrap();
        assert_eq!(
            resolve_spec_method(None, Some(&prof), true).unwrap(),
            SpecMethod::None
        );
        assert_eq!(
            resolve_spec_method(Some(SpecMethodArg::Dflash2), Some(&prof), false).unwrap(),
            SpecMethod::Dflash2
        );
        // Invalid profile spec_method fails cleanly.
        let mut bad_prof = prof;
        bad_prof.runtime_config.spec_method = Some("invalid_spec".to_string());
        assert!(resolve_spec_method(None, Some(&bad_prof), false).is_err());
    }

    #[test]
    fn validate_spec_qwen4_requires_drafter_for_dflash2() {
        assert!(validate_spec_qwen4(SpecMethod::Dflash2, false).is_err());
        assert!(validate_spec_qwen4(SpecMethod::Dflash2, true).is_ok());
        assert!(validate_spec_qwen4(SpecMethod::None, true).is_ok());
        assert!(validate_spec_qwen4(SpecMethod::None, false).is_ok());
    }

    #[test]
    fn cli_spec_parses_on_serve_and_generate() {
        let cli = Cli::try_parse_from([
            "barbatos",
            "serve",
            "--model",
            "/tmp/test.basalt",
            "--spec",
            "dflash2",
        ])
        .expect("--spec dflash2 must parse on serve");
        match cli.cmd {
            Cmd::Serve { spec, .. } => assert_eq!(spec, Some(SpecMethodArg::Dflash2)),
            _ => panic!("expected Cmd::Serve"),
        }

        // Bare `--spec` on generate keeps the legacy boolean meaning
        // (DFlash2 on); `--spec none` disables; absent means derived.
        let cli = Cli::try_parse_from([
            "barbatos",
            "generate",
            "--model",
            "/tmp/test.basalt",
            "--prompt",
            "hi",
            "--spec",
        ])
        .expect("bare --spec must parse on generate");
        match cli.cmd {
            Cmd::Generate { spec, .. } => {
                assert_eq!(spec, Some(SpecMethodArg::Dflash2))
            }
            _ => panic!("expected Cmd::Generate"),
        }
        let cli = Cli::try_parse_from([
            "barbatos",
            "generate",
            "--model",
            "/tmp/test.basalt",
            "--prompt",
            "hi",
            "--spec",
            "none",
        ])
        .expect("--spec none must parse on generate");
        match cli.cmd {
            Cmd::Generate { spec, .. } => assert_eq!(spec, Some(SpecMethodArg::None)),
            _ => panic!("expected Cmd::Generate"),
        }
        let cli = Cli::try_parse_from([
            "barbatos", "generate", "--model", "/tmp/test.basalt", "--prompt", "hi",
        ])
        .expect("generate without --spec must parse");
        match cli.cmd {
            Cmd::Generate { spec, .. } => assert_eq!(spec, None),
            _ => panic!("expected Cmd::Generate"),
        }
    }
}
