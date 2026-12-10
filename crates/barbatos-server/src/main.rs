mod multimodal;
mod profile;
mod server;
mod worker_supervisor;

use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{anyhow, Result};
use barbatos_core::{
    sample_token, BarbatosEngine, Dflash2Runtime, Dflash2Weights, EngineConfig, Inkling2Executor,
    Inkling2Weights, LoopScheduleMode, PagedKvArenaGpu, Qwen4Executor, Qwen4PeerRuntime,
    Qwen4SlotStateGpu, Qwen4Weights, SlotMicroGpu, SpecMethod, DF2_MAX_DRAFTS,
};
use barbatos_cuda_sys::{BarbatosKvEncoding, CudaStream, BARBATOS_PAGE_TOKENS};
use barbatos_loader::{
    BasaltContainer, ChatMessage, ChatTemplateOptions, InklingTokenizer, ModelArch, ModelPack,
    MtpGeometry, Qwen4Tokenizer,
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
        /// Speculative decoding method: `dflash2` | `mtp` | `none`.
        /// Bare `--spec` (no value) means `dflash2`, preserving the legacy
        /// boolean-flag behavior. Without `--spec`, the method is derived
        /// from the legacy flags (Qwen4: `--qwen4-dflash2` dir present;
        /// Inkling: profile `dflash2_enabled`).
        #[arg(long, value_enum, num_args = 0..=1, default_missing_value = "dflash2")]
        spec: Option<SpecMethodArg>,
        /// Optional loop pass override for Qwen4-35B-A3B (1, 2, or 3; defaults to pack's Gen-4 passes=2)
        #[arg(long)]
        loop_passes: Option<usize>,
        /// Optional loop exit-blend alpha override for Qwen4-35B-A3B (defaults to 0.35)
        #[arg(long)]
        loop_alpha: Option<f32>,
        /// Optional Open-Channel v4 pure-recurrence loop adapter directory (`Looped-Qwen4-35B-A3B`)
        #[arg(long)]
        qwen4_loop_adapter: Option<PathBuf>,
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
    /// Start the Modesty-compatible HTTP/SSE + TIR + Live RSI + Dual-Motor inference server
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
        #[arg(long)]
        nvme_slab_path: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        load_dflash2: bool,
        /// Speculative decoding method: `dflash2` | `mtp` | `none`
        /// (mutually exclusive). Without `--spec`, the method is derived
        /// from the legacy flags exactly as before (`--qwen4-dflash2` /
        /// `BARBATOS_QWEN4_DFLASH2` for Qwen4, `--load-dflash2` for
        /// Inkling), so existing launches are unchanged.
        #[arg(long, value_enum)]
        spec: Option<SpecMethodArg>,
        #[arg(long, default_value_t = true)]
        auto_residual_compact: bool,
        /// Auto-spawn and supervise tir_worker.py if no worker is already running at the socket
        #[arg(long, default_value_t = false)]
        auto_spawn_tir_worker: bool,
        /// Optional custom path to tir_worker.py (used with --auto-spawn-tir-worker)
        #[arg(long)]
        tir_worker_script: Option<PathBuf>,
        /// Optional co-resident Motor B (Qwen4-35B-A3B .basalt pack) for Barbatos Twin-Reactor
        #[arg(long)]
        peer_model: Option<PathBuf>,
        /// Optional JSONL path for version-pinned Level 1/2 paired journals (Level 3 Plato's Key data)
        #[arg(long)]
        dual_journal: Option<PathBuf>,
        /// Optional version-pinned `.pkey` Level-3 Plato's Key latent bridge (`2304 <-> 2048`)
        #[arg(long)]
        platos_key: Option<PathBuf>,
        /// Optional Open-Channel v4 pure-recurrence loop adapter directory (`Looped-Qwen4-35B-A3B`) for Motor B
        #[arg(long)]
        qwen4_loop_adapter: Option<PathBuf>,
        /// Optional Qwen4 DFlash2 speculative drafter directory (`RadixArk/Qwen4-35B-A3B-Dflash2`) for Motor B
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
///
/// DFlash2 and MTP are mutually exclusive by design — exactly one
/// speculative method may be active. When `--spec` is not passed (and the
/// hardware profile does not set `spec_method`), the method is *derived*
/// from the legacy flags exactly as before: DFlash2 when a drafter is
/// supplied (`--qwen4-dflash2` / `BARBATOS_QWEN4_DFLASH2` / `--load-dflash2`
/// / profile `dflash2_enabled`), otherwise none.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum SpecMethodArg {
    Dflash2,
    Mtp,
    None,
}

impl SpecMethodArg {
    fn to_core(self) -> SpecMethod {
        match self {
            SpecMethodArg::Dflash2 => SpecMethod::Dflash2,
            SpecMethodArg::Mtp => SpecMethod::Mtp,
            SpecMethodArg::None => SpecMethod::None,
        }
    }
}

/// Resolve the effective speculative method: explicit CLI `--spec` wins,
/// then the profile's `spec_method`, then derivation from the legacy
/// flags (`derived_dflash2` — computed by the caller per architecture,
/// because the legacy signals differ: Qwen4 derives from the drafter
/// dir/env, Inkling from `--load-dflash2` / profile `dflash2_enabled`).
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
                     (expected one of: dflash2, mtp, none)"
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

/// Pure geometry validation for `validate_spec_qwen4` (unit-testable without a pack file).
fn validate_spec_qwen4_geometry(
    method: SpecMethod,
    mtp_geom: Option<MtpGeometry>,
    model_label: &str,
    dflash2_dir_supplied: bool,
) -> Result<()> {
    match method {
        SpecMethod::Mtp => {
            if dflash2_dir_supplied {
                anyhow::bail!(
                    "--spec mtp conflicts with a supplied DFlash2 drafter: \
                     speculative methods are mutually exclusive (drop --qwen4-dflash2 / \
                     BARBATOS_QWEN4_DFLASH2, or pick --spec dflash2)"
                );
            }
            let Some(mtp) = mtp_geom else {
                anyhow::bail!(
                    "--spec mtp: pack has no MTP head: {model_label} carries no mtp.* \
                     tensors in its manifest"
                );
            };
            if !mtp.is_complete() {
                let mut missing = Vec::new();
                if !mtp.has_fusion {
                    missing.push("fusion block (mtp.fc_*/mtp.pre_fc_norm_*)");
                }
                if !mtp.has_output_hc {
                    missing.push("output HC block (mtp.output_hc_*)");
                }
                if mtp.experts_layers < mtp.n_layers {
                    missing.push("mtp/experts section for every MTP layer");
                }
                anyhow::bail!(
                    "--spec mtp: {model_label} carries an incomplete MTP head \
                     ({} layer(s) detected; missing: {}); refusing to start instead \
                     of silently falling back",
                    mtp.n_layers,
                    missing.join(", ")
                );
            }
            Ok(())
        }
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

/// Hard startup validation for an explicit/derived speculative selection on a
/// Qwen4 pack. Never falls back silently: no head -> "pack has no MTP head";
/// partial head -> "incomplete MTP head" naming the missing pieces; complete
/// head -> Ok (the runtime attach happens after the main weights load, via
/// `Qwen4Executor::attach_mtp`).
fn validate_spec_qwen4(
    method: SpecMethod,
    pack: &BasaltContainer,
    model_label: &str,
    dflash2_dir_supplied: bool,
) -> Result<()> {
    validate_spec_qwen4_geometry(method, pack.mtp_geometry(), model_label, dflash2_dir_supplied)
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
            if let Some(df) = pack.dflash2_geometry() {
                println!(
                    "DFlash2 Drafter: {} blocks x block_size {}, {} heads/{} KV, mask_id={}",
                    df.block_count,
                    df.block_size,
                    df.head_count,
                    df.head_count_kv,
                    df.mask_token_id
                );
            }

            let assets = pack.tokenizer_assets()?;
            if pack.arch() == ModelArch::Qwen4Moe {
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
                let tok = InklingTokenizer::from_assets(&assets)?;
                println!(
                    "Tokenizer: {} vocab tokens, eos={}, pad={}",
                    tok.vocab_size(),
                    tok.eos_token_id,
                    tok.pad_token_id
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
            qwen4_loop_adapter,
            qwen4_dflash2,
            profile,
            profile_id,
        } => {
            let active_profile =
                load_and_activate_profile(profile.as_deref(), profile_id.as_deref());
            // Speculative method resolution (see `resolve_spec_method`):
            // Qwen4 derives DFlash2 from a supplied drafter dir/env;
            // Inkling derives it from the profile's `dflash2_enabled`
            // (the legacy `--spec` bool's exact fallback chain).
            let qwen4_drafter_supplied = qwen4_dflash2.is_some()
                || std::env::var("BARBATOS_QWEN4_DFLASH2")
                    .map(|v| !v.trim().is_empty())
                    .unwrap_or(false);
            let spec_qwen4 =
                resolve_spec_method(spec, active_profile.as_ref(), qwen4_drafter_supplied)?;
            let spec_inkling = resolve_spec_method(
                spec,
                active_profile.as_ref(),
                active_profile
                    .as_ref()
                    .map(|p| p.runtime_config.dflash2_enabled)
                    .unwrap_or(false),
            )?;
            let residual_compact = if cli_arg_was_passed("--residual-compact") {
                residual_compact
            } else if let Some(ref p) = active_profile {
                p.runtime_config
                    .auto_residual_compact
                    .unwrap_or(residual_compact)
            } else {
                residual_compact
            };
            let gpu = barbatos_cuda_sys::init_device(0)?;
            let stream = CudaStream::new()?;
            let pack = BasaltContainer::open(&model)?;
            if pack.arch() == ModelArch::Qwen4Moe {
                // Fail fast on an MTP/conflict selection BEFORE any GPU
                // weights load (manifest-only check on the opened pack).
                validate_spec_qwen4(
                    spec_qwen4,
                    &pack,
                    &model.display().to_string(),
                    qwen4_drafter_supplied,
                )?;
                let pack = std::sync::Arc::new(pack);
                let tok = Qwen4Tokenizer::from_assets(&pack.tokenizer_assets()?)?;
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
                let mut slot = Qwen4SlotStateGpu::alloc_for_passes(
                    &weights,
                    max_ctx,
                    alloc_passes,
                    &stream,
                )?;
                let mut exec = Qwen4Executor::new_with_max_passes(weights, alloc_passes)?;
                if let Some(ref adp_dir) = qwen4_loop_adapter {
                    let adp = std::sync::Arc::new(barbatos_core::Qwen4LoopAdapterV4::load(
                        adp_dir,
                        &exec.stream,
                    )?);
                    println!(
                        "Attached v4 loop adapter {} (core=[{}, {}), T={}, delta_rms_match={}, cd_omega={:.2}, {:.2} MiB VRAM)",
                        adp_dir.display(),
                        adp.core_start,
                        adp.core_end,
                        adp.num_passes,
                        adp.delta_rms_match,
                        adp.loop_cd_omega,
                        adp.total_vram_bytes as f64 / (1024.0 * 1024.0),
                    );
                    exec.set_loop_v4_adapter(adp)?;
                }
                if spec_qwen4 == SpecMethod::Mtp {
                    let vram = exec.attach_mtp()?;
                    println!(
                        "Attached Qwen4 MTP (NextN) head from pack ({:.2} MiB VRAM)",
                        vram as f64 / (1024.0 * 1024.0)
                    );
                }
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
                // Pin the resolved selection on the executor (also overrides
                // a BARBATOS_QWEN4_DFLASH2 env auto-attach when `--spec none`
                // was explicitly selected). For MTP, `attach_mtp` above
                // already pinned it; this re-asserts the same value.
                exec.set_spec_method(spec_qwen4)?;
                println!("Speculative method: {}", spec_qwen4.as_str());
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
                if let Some(ref mtp) = exec.mtp {
                    let al = if mtp.total_steps > 0 {
                        mtp.total_accepted_tokens as f64 / mtp.total_steps as f64
                    } else {
                        0.0
                    };
                    println!(
                        "MTP Spec Stats: steps={}, accepted_toks={}, AL={:.3} tok/step",
                        mtp.total_steps, mtp.total_accepted_tokens, al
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
            let tok = InklingTokenizer::from_assets(&pack.tokenizer_assets()?)?;
            let weights = Inkling2Weights::load_from_pack(&pack, &stream)?;
            println!(
                "Loaded {} onto {} ({:.2} GiB VRAM in {} ms)",
                weights.geo.model_name,
                gpu.name,
                weights.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                weights.load_elapsed_ms
            );

            if spec_inkling == SpecMethod::Mtp {
                anyhow::bail!(
                    "--spec mtp is unsupported for the Inkling architecture: \
                     pack/arch has no MTP head"
                );
            }
            let mut dflash2 = if spec_inkling == SpecMethod::Dflash2 {
                match Dflash2Weights::load_if_present(&pack, &weights, &stream)? {
                    Some(w) => {
                        println!(
                            "Loaded DFlash2 drafter ({} layers x block {}, head_cols={}, {:.2} GiB VRAM in {} ms)",
                            w.geo.block_count,
                            w.geo.block_size,
                            w.head_cols,
                            w.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                            w.load_elapsed_ms
                        );
                        Some(Dflash2Runtime::new(w, &stream)?)
                    }
                    None => {
                        println!("Warning: --spec requested but pack has no DFlash2 weights; running standard decode");
                        None
                    }
                }
            } else {
                None
            };

            let rendered = tok.render_chat(
                &[ChatMessage {
                    role: "user".to_string(),
                    content: Some(prompt),
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                    images: Vec::new(),
                }],
                &[],
                &ChatTemplateOptions {
                    reasoning_effort,
                    add_generation_prompt: true,
                    preserve_thinking: false,
                },
            )?;
            let prompt_ids = tok.encode(&rendered, true);
            println!(
                "Prompt ({} tok): {}",
                prompt_ids.len(),
                rendered.replace('\n', "\\n")
            );

            let g = weights.geo.clone();
            let max_ctx = (prompt_ids.len() + max_tokens + 64).max(512);
            let max_pages = (max_ctx + BARBATOS_PAGE_TOKENS - 1) / BARBATOS_PAGE_TOKENS + 2;
            let mut micro = SlotMicroGpu::alloc(
                g.num_swa_visits,
                g.visits.len(),
                g.sliding_window,
                g.n_embd,
                &stream,
            )?;
            let mut arena = PagedKvArenaGpu::alloc(max_pages, max_pages, &stream)?;
            let mut exec = Inkling2Executor::new(weights, stream, max_ctx)?;

            let page_ids: Vec<u32> = (0..max_pages as u32).collect();
            let res2_ids: Vec<u32> = (0..max_pages as u32).collect();
            let mut page_encs = vec![BarbatosKvEncoding::Fp8Exact as u8; max_pages];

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
                    dflash2.as_mut().map(|df| (df, 0usize)),
                )?
                .ok_or_else(|| anyhow!("prefill forward_chunk returned no logits"))?;
            let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

            if residual_compact {
                let full_pages = prompt_ids.len() / BARBATOS_PAGE_TOKENS;
                for pg in 0..full_pages {
                    exec.compact_page_to_residual(&mut arena, page_ids[pg], res2_ids[pg])?;
                    page_encs[pg] = BarbatosKvEncoding::LoopResidualInt2 as u8;
                }
                println!(
                    "Compacted {full_pages} full prompt page(s) to Cross-Loop ResidualQuant INT2"
                );
            }

            let mut pos = prompt_ids.len();
            let mut generated = Vec::with_capacity(max_tokens);
            let mut next_id = sample_token(&logits, temperature);
            let t_dec = std::time::Instant::now();
            let mut t_steady = None;
            let mut steady_start_toks = 0usize;
            let mut capture_ms = 0.0f64;

            if temperature <= 0.0 && dflash2.is_some() {
                let mut df2_blocks = 0usize;
                let mut df2_proposed = 0usize;
                let mut df2_accepted = 0usize;
                let mut total_draft_ms = 0.0f64;
                let mut total_verify_ms = 0.0f64;
                let mut total_commit_ms = 0.0f64;

                while generated.len() < max_tokens {
                    generated.push(next_id);
                    if next_id == tok.eos_token_id || generated.len() >= max_tokens {
                        break;
                    }
                    let rem = max_tokens - generated.len();
                    let n_draft = rem.min(DF2_MAX_DRAFTS);

                    // Start steady-state timer after first speculative block (which captures both CUDA Graphs!)
                    if df2_blocks == 1 && t_steady.is_none() {
                        capture_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
                        t_steady = Some(std::time::Instant::now());
                        steady_start_toks = generated.len();
                    }

                    if n_draft >= 1 {
                        let td0 = std::time::Instant::now();
                        let draft = dflash2
                            .as_mut()
                            .ok_or_else(|| anyhow!("DFlash2 runtime missing during draft_block"))?
                            .draft_block(0, next_id, pos, n_draft, &exec.weights, &exec.stream)?;
                        let td_ms = td0.elapsed().as_secs_f64() * 1000.0;

                        let mut window = Vec::with_capacity(1 + draft.len());
                        window.push(next_id);
                        window.extend_from_slice(&draft);

                        let tv0 = std::time::Instant::now();
                        let verified = exec.verify_window_greedy(
                            &window,
                            pos,
                            &mut micro,
                            &mut arena,
                            &page_ids,
                            &res2_ids,
                            &page_encs,
                            None,
                            LoopScheduleMode::Exact,
                            dflash2.as_ref(),
                        )?;
                        let tv_ms = tv0.elapsed().as_secs_f64() * 1000.0;

                        let mut accepted = 0usize;
                        let mut hit_eos = false;
                        for (i, &d_tok) in draft.iter().enumerate() {
                            if verified[i] == d_tok {
                                generated.push(d_tok);
                                accepted += 1;
                                if d_tok == tok.eos_token_id || generated.len() >= max_tokens {
                                    hit_eos = true;
                                    break;
                                }
                            } else {
                                break;
                            }
                        }
                        let tc0 = std::time::Instant::now();
                        dflash2
                            .as_mut()
                            .ok_or_else(|| anyhow!("DFlash2 runtime missing during commit_taps"))?
                            .commit_taps(0, exec.pos_dev(), 0, 1 + accepted, pos, &exec.stream)?;
                        let tc_ms = tc0.elapsed().as_secs_f64() * 1000.0;

                        if df2_blocks >= 1 {
                            total_draft_ms += td_ms;
                            total_verify_ms += tv_ms;
                            total_commit_ms += tc_ms;
                        }
                        df2_blocks += 1;
                        df2_proposed += draft.len();
                        df2_accepted += accepted;

                        pos += 1 + accepted;
                        if hit_eos {
                            break;
                        }
                        next_id = verified[accepted];
                    } else {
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
                            dflash2.as_mut().map(|df| (df, 0usize)),
                        )?;
                        pos += 1;
                    }
                }
                let dec_s = t_dec.elapsed().as_secs_f64();
                let steady_toks = generated.len().saturating_sub(steady_start_toks);
                let steady_tps = t_steady
                    .map(|ts| steady_toks as f64 / ts.elapsed().as_secs_f64().max(1e-6))
                    .unwrap_or(generated.len() as f64 / dec_s.max(1e-6));
                let steady_blocks = df2_blocks.saturating_sub(1).max(1) as f64;
                let mean_accept = df2_accepted as f64 / df2_blocks.max(1) as f64;
                let tok_per_step = (df2_accepted + df2_blocks) as f64 / df2_blocks.max(1) as f64;
                let text = tok.decode(&generated, false);
                println!(
                    "Generated {} tok (prefill {:.1} ms, capture {:.1} ms, steady {:.1} tok/s [{:.2} ms/tok], overall {:.1} tok/s | DFlash2: {} blocks, accept={}/{} [mean +{:.2} draft -> {:.2} tok/step], avg draft={:.2}ms verify={:.2}ms commit={:.2}ms): {}",
                    generated.len(),
                    prefill_ms,
                    capture_ms,
                    steady_tps,
                    1000.0 / steady_tps.max(1e-6),
                    generated.len() as f64 / dec_s.max(1e-6),
                    df2_blocks,
                    df2_accepted,
                    df2_proposed,
                    mean_accept,
                    tok_per_step,
                    total_draft_ms / steady_blocks,
                    total_verify_ms / steady_blocks,
                    total_commit_ms / steady_blocks,
                    text
                );
                println!("Token IDs: {:?}", generated);
                return Ok(());
            }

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
                            None,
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
                                None,
                            )?
                            .ok_or_else(|| anyhow!("decode forward_chunk returned no logits"))?;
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
            spec,
            auto_residual_compact,
            auto_spawn_tir_worker,
            tir_worker_script,
            peer_model,
            dual_journal,
            platos_key,
            qwen4_loop_adapter,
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
            let load_dflash2 = if cli_arg_was_passed("--load-dflash2") {
                load_dflash2
            } else if let Some(ref p) = active_profile {
                p.runtime_config.dflash2_enabled
            } else {
                load_dflash2
            };
            let auto_residual_compact = if cli_arg_was_passed("--auto-residual-compact") {
                auto_residual_compact
            } else if let Some(ref p) = active_profile {
                p.runtime_config
                    .auto_residual_compact
                    .unwrap_or(auto_residual_compact)
            } else {
                auto_residual_compact
            };
            // Speculative method resolution (see `resolve_spec_method`).
            // Qwen4 derives from the drafter dir/env; Inkling derives from
            // the resolved `--load-dflash2` (CLI or profile). With no
            // `--spec` anywhere, both equal legacy behavior.
            let qwen4_drafter_supplied = qwen4_dflash2.is_some()
                || std::env::var("BARBATOS_QWEN4_DFLASH2")
                    .map(|v| !v.trim().is_empty())
                    .unwrap_or(false);
            let spec_qwen4 =
                resolve_spec_method(spec, active_profile.as_ref(), qwen4_drafter_supplied)?;
            let spec_inkling =
                resolve_spec_method(spec, active_profile.as_ref(), load_dflash2)?;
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
            if primary_arch == ModelArch::Qwen4Moe {
                // Fail fast on an MTP/conflict selection BEFORE any GPU
                // weights load (manifest-only check on the opened pack).
                validate_spec_qwen4(
                    spec_qwen4,
                    &primary_pack,
                    &model.display().to_string(),
                    qwen4_drafter_supplied,
                )?;
                drop(primary_pack);
                let gpu_info = barbatos_cuda_sys::init_device(0)?;
                let security_gate = if let Some(ref tf) = tir_kernel_token_file {
                    std::sync::Arc::new(barbatos_tir::TirSecurityGate::from_token_file(tf)?)
                } else {
                    std::sync::Arc::new(barbatos_tir::TirSecurityGate::disabled())
                };
                let has_loop_adapter = qwen4_loop_adapter.is_some()
                    || std::env::var("BARBATOS_QWEN4_LOOP_ADAPTER")
                        .map(|v| !v.trim().is_empty())
                        .unwrap_or(false);
                let qwen4_max_passes = if has_loop_adapter {
                    3
                } else {
                    std::env::var("BARBATOS_QWEN4_DEFAULT_PASSES")
                        .ok()
                        .and_then(|v| v.trim().parse::<usize>().ok())
                        .map(|p| p.clamp(1, 3))
                        .unwrap_or(1)
                };
                println!(
                    "Barbatos Standalone Qwen4: loading {} (max_ctx={}, max_passes={})...",
                    model.display(),
                    max_ctx,
                    qwen4_max_passes
                );
                let qwen4 = Qwen4PeerRuntime::load_standalone_with_max_passes(
                    &model,
                    max_ctx,
                    qwen4_max_passes,
                    dual_journal,
                )?;
                if let Some(ref sock) = resolved_worker_socket {
                    let wc = std::sync::Arc::new(barbatos_tir::TirWorkerClient::new(
                        barbatos_tir::TirWorkerConfig::new(sock.clone()),
                    ));
                    qwen4.attach_tir_worker(wc);
                    println!("Qwen4 Tier-1 TIR worker attached at {}", sock.display());
                }
                if let Some(adp_dir) = qwen4_loop_adapter {
                    let vram = qwen4.attach_loop_v4_file(&adp_dir)?;
                    println!(
                        "Open-Channel v4 Qwen4 Loop Adapter loaded from {} ({:.2} MiB VRAM)",
                        adp_dir.display(),
                        vram as f64 / (1024.0 * 1024.0)
                    );
                }
                if spec_qwen4 == SpecMethod::Mtp {
                    let vram = qwen4.attach_mtp()?;
                    println!(
                        "Qwen4 MTP (NextN) head loaded from pack ({:.2} MiB VRAM)",
                        vram as f64 / (1024.0 * 1024.0)
                    );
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
                // Pin the resolved selection (overrides an env auto-attach
                // when `--spec none` was explicitly selected).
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

            let mut cfg = EngineConfig::default_for_model(model);
            cfg.max_context_tokens = max_ctx;
            // Reserve full max_ctx + 262K extra warm-tab FP8 KV tokens in VRAM (~590K total hot tokens!).
            let extra_kv_pages: usize = std::env::var("BARBATOS_EXTRA_KV_PAGES")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(16384);
            let min_gpu_pages =
                (max_ctx + BARBATOS_PAGE_TOKENS - 1) / BARBATOS_PAGE_TOKENS + extra_kv_pages;
            cfg.gpu_kv_pages = cfg.gpu_kv_pages.max(min_gpu_pages);
            cfg.tir_worker_socket = resolved_worker_socket;
            cfg.tir_kernel_token_file = tir_kernel_token_file;
            cfg.nvme_slab_path = nvme_slab_path;
            if spec_inkling == SpecMethod::Mtp {
                anyhow::bail!(
                    "--spec mtp is unsupported for the Inkling architecture: \
                     pack/arch has no MTP head"
                );
            }
            // With no explicit `--spec`, `spec_inkling` was derived from
            // the resolved `load_dflash2`, so this matches legacy behavior;
            // an explicit `--spec none`/`dflash2` overrides the legacy flag.
            cfg.load_dflash2 = spec_inkling == SpecMethod::Dflash2;
            cfg.auto_residual_compact = auto_residual_compact;
            if peer_model.is_some() {
                // With Qwen4 unlooped (reclaiming ~12 GiB VRAM), keep 12 micro slots at Inkling's
                // FULL native sliding-window attention length (no 2048 truncation!).
                cfg.micro_state_slots = 12;
                cfg.dual_motor_swa_cap = std::env::var("BARBATOS_DUAL_SWA_CAP")
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .filter(|&c| c > 0);
            }
            let engine = BarbatosEngine::load(cfg)?;
            if let Some(peer_path) = peer_model {
                let has_loop_adapter = qwen4_loop_adapter.is_some()
                    || std::env::var("BARBATOS_QWEN4_LOOP_ADAPTER")
                        .map(|v| !v.trim().is_empty())
                        .unwrap_or(false);
                let qwen4_max_passes = if has_loop_adapter {
                    3
                } else {
                    std::env::var("BARBATOS_QWEN4_DEFAULT_PASSES")
                        .ok()
                        .and_then(|v| v.trim().parse::<usize>().ok())
                        .map(|p| p.clamp(1, 3))
                        .unwrap_or(1)
                };
                // Fail fast on an MTP/conflict selection for Motor B
                // BEFORE the peer weights load (manifest-only check).
                let peer_pack = BasaltContainer::open(&peer_path)?;
                validate_spec_qwen4(
                    spec_qwen4,
                    &peer_pack,
                    &peer_path.display().to_string(),
                    qwen4_drafter_supplied,
                )?;
                drop(peer_pack);
                println!(
                    "Barbatos Twin-Reactor: loading co-resident Motor B from {} (max_ctx={}, max_passes={})...",
                    peer_path.display(),
                    max_ctx,
                    qwen4_max_passes
                );
                let peer = Qwen4PeerRuntime::load_with_max_passes(
                    &peer_path,
                    max_ctx,
                    qwen4_max_passes,
                    engine.model_sha256.clone(),
                    dual_journal,
                )?;
                if let Some(ref wc) = engine.worker_client {
                    peer.attach_tir_worker(std::sync::Arc::clone(wc));
                }
                if let Some(adp_dir) = qwen4_loop_adapter {
                    let vram = peer.attach_loop_v4_file(&adp_dir)?;
                    println!(
                        "Open-Channel v4 Qwen4 Loop Adapter loaded from {} ({:.2} MiB VRAM)",
                        adp_dir.display(),
                        vram as f64 / (1024.0 * 1024.0)
                    );
                }
                if spec_qwen4 == SpecMethod::Mtp {
                    let vram = peer.attach_mtp()?;
                    println!(
                        "Qwen4 MTP (NextN) head loaded from pack ({:.2} MiB VRAM)",
                        vram as f64 / (1024.0 * 1024.0)
                    );
                }
                if spec_qwen4 == SpecMethod::Dflash2 {
                    if let Some(df_dir) = qwen4_dflash2 {
                        let vram = peer.attach_dflash2_dir(&df_dir)?;
                        println!(
                            "Qwen4 DFlash2 Block-8 Speculative Drafter loaded from {} ({:.2} MiB VRAM)",
                            df_dir.display(),
                            vram as f64 / (1024.0 * 1024.0)
                        );
                    }
                }
                peer.set_spec_method(spec_qwen4)?;
                println!(
                    "Speculative method: {} (Motor B Qwen4)",
                    spec_qwen4.as_str()
                );
                if let Some(pkey_path) = platos_key {
                    let vram = peer.attach_platos_key_file(&pkey_path)?;
                    println!(
                        "Level 3 Plato's Key loaded from {} ({:.2} MiB BF16 VRAM, SHA-pinned)",
                        pkey_path.display(),
                        vram as f64 / (1024.0 * 1024.0)
                    );
                }
                println!(
                    "Barbatos Twin-Reactor ready: Motor A = {} + Motor B = {}",
                    engine.model_name, peer.model_name
                );
                engine.attach_qwen4_peer(peer);
            }
            let serve_res = server::serve(engine, &bind).await;
            if let Some(mut sup) = worker_supervisor.take() {
                sup.shutdown_async().await;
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
                qwen4_loop_adapter,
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
                assert_eq!(qwen4_loop_adapter, None);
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
        // Explicit --spec always wins over derivation (mutual exclusion
        // is enforced by validation, not by silent derivation).
        assert_eq!(
            resolve_spec_method(Some(SpecMethodArg::None), None, true).unwrap(),
            SpecMethod::None
        );
        assert_eq!(
            resolve_spec_method(Some(SpecMethodArg::Mtp), None, true).unwrap(),
            SpecMethod::Mtp
        );
        assert_eq!(
            resolve_spec_method(Some(SpecMethodArg::Dflash2), None, false).unwrap(),
            SpecMethod::Dflash2
        );
        // Profile `spec_method` overrides derived flag, while CLI overrides profile.
        let profile_json = r#"{
            "schema_version": "1.0",
            "profile_id": "test-mtp",
            "provenance": { "status": "prior", "source": "unit-test", "recorded_at": "2026-12-08T00:00:00Z" },
            "hardware_fingerprint": { "vendor": "nvidia", "backend": "cuda", "arch_tag": "sm_120", "gpu_model": "RTX PRO 6000", "gpu_count": 1, "mem_class": "discrete", "vram_gib": 96.0, "bandwidth_gbps": 1792.0 },
            "model_target": { "mode": "standalone", "primary_model": "qwen4-35b-a3b", "primary_quant": "nvfp4" },
            "runtime_config": { "max_ctx": 32768, "slots": 1, "dflash2_enabled": true, "spec_method": "mtp", "cuda_graphs": true, "prefill_chunk_rows": 512 },
            "safety_envelope": { "estimated_vram_gib": 30.0, "min_free_vram_gib": 4.0, "max_temp_c": 80, "turbofit_ceiling_tier": "T0" },
            "scorecard": {}
        }"#;
        let prof: profile::HardwareProfile = serde_json::from_str(profile_json).unwrap();
        assert_eq!(
            resolve_spec_method(None, Some(&prof), true).unwrap(),
            SpecMethod::Mtp
        );
        assert_eq!(
            resolve_spec_method(Some(SpecMethodArg::None), Some(&prof), true).unwrap(),
            SpecMethod::None
        );
        // Invalid profile spec_method fails cleanly.
        let mut bad_prof = prof;
        bad_prof.runtime_config.spec_method = Some("invalid_spec".to_string());
        assert!(resolve_spec_method(None, Some(&bad_prof), false).is_err());
    }

    #[test]
    fn validate_spec_qwen4_geometry_covers_absent_partial_complete_and_conflict() {
        let complete = MtpGeometry {
            n_layers: 1,
            has_fusion: true,
            has_output_hc: true,
            experts_layers: 1,
        };
        let partial = MtpGeometry {
            n_layers: 1,
            has_fusion: false,
            has_output_hc: true,
            experts_layers: 0,
        };
        // MTP complete without DFlash2 drafter -> Ok
        assert!(validate_spec_qwen4_geometry(SpecMethod::Mtp, Some(complete), "p.basalt", false).is_ok());
        // MTP conflicts with supplied DFlash2 drafter -> Err
        let err = validate_spec_qwen4_geometry(SpecMethod::Mtp, Some(complete), "p.basalt", true)
            .unwrap_err()
            .to_string();
        assert!(err.contains("conflicts"), "unexpected error: {err}");
        // MTP absent -> Err naming no MTP head
        let err = validate_spec_qwen4_geometry(SpecMethod::Mtp, None, "p.basalt", false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("pack has no MTP head"), "unexpected error: {err}");
        // MTP partial -> Err naming missing fusion and experts
        let err = validate_spec_qwen4_geometry(SpecMethod::Mtp, Some(partial), "p.basalt", false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("incomplete MTP head"), "unexpected error: {err}");
        assert!(err.contains("fusion block"), "unexpected error: {err}");
        assert!(err.contains("mtp/experts"), "unexpected error: {err}");
        // DFlash2 requires drafter
        assert!(validate_spec_qwen4_geometry(SpecMethod::Dflash2, None, "p.basalt", false).is_err());
        assert!(validate_spec_qwen4_geometry(SpecMethod::Dflash2, None, "p.basalt", true).is_ok());
        // None always allowed
        assert!(validate_spec_qwen4_geometry(SpecMethod::None, None, "p.basalt", true).is_ok());
    }

    #[test]
    fn cli_spec_parses_on_serve_and_generate() {
        let cli = Cli::try_parse_from([
            "barbatos",
            "serve",
            "--model",
            "/tmp/test.basalt",
            "--spec",
            "mtp",
        ])
        .expect("--spec mtp must parse on serve");
        match cli.cmd {
            Cmd::Serve { spec, .. } => assert_eq!(spec, Some(SpecMethodArg::Mtp)),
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
