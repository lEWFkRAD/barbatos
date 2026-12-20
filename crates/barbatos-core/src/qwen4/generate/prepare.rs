//! Turn slot preparation: tool schema injection, TIR FSM setup, vision encoding, and slot selection.

use std::sync::Arc;

use anyhow::{bail, Result};
use barbatos_loader::{ChatMessage, ChatTemplateOptions};

use super::super::runtime::Qwen4PeerRuntime;
use super::super::tir_runner::{
    qwen4_fork_think_enabled, qwen4_tier0_tool_schemas, qwen4_tier1_kernel_tool_schemas,
    qwen4_tool_batch_prompt_suffix, Qwen4TirOptions,
};
use super::super::vision_preprocess::Qwen4ImagePreprocessor;
use super::super::vision_splice::{validate_vision_splice, Qwen4VisionEmbeddings};
use super::super::Qwen4SlotStateGpu;
use super::helpers::{is_redundant_tir_tool_schema, qwen4_dedup_tir_schemas_enabled};
use super::require_room;

pub(super) struct PreparedTurn<'a> {
    pub(super) parent_slot_idx: usize,
    pub(super) slot: parking_lot::MutexGuard<'a, Qwen4SlotStateGpu>,
    pub(super) prompt_ids: Vec<u32>,
    /// Post-merger vision embeddings for this turn's images, spliced
    /// into the prefill at the `image_pad` positions (Phase 6). `None`
    /// for text-only turns, whose prefill path is unchanged.
    pub(super) vision: Option<Qwen4VisionEmbeddings>,
    pub(super) thinking_disabled: bool,
    pub(super) parse_tool_calls: bool,
    pub(super) any_tir_enabled: bool,
    pub(super) has_outer_tools: bool,
    pub(super) client_tool_names: std::collections::HashSet<String>,
    pub(super) max_tir_hops: usize,
    pub(super) tier0: Arc<barbatos_tir::tier0::Tier0Engine>,
    pub(super) tir_fsm: barbatos_tir::TirSessionFsm,
    pub(super) worker_client: Option<Arc<barbatos_tir::TirWorkerClient>>,
    pub(super) overlay_handle: Arc<barbatos_rsi::DynamicOverlayHandle>,
    pub(super) use_overlay: bool,
    pub(super) reasoning_budget_tokens: Option<usize>,
    pub(super) stop_sequences: Vec<String>,
    pub(super) is_background: bool,
    pub(super) logprobs: bool,
    pub(super) top_logprobs: usize,
    pub(super) response_format: Option<super::super::ResponseFormatSpec>,
}

impl Qwen4PeerRuntime {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_turn_slot<C: Fn() -> bool>(
        &self,
        messages: &[ChatMessage],
        tools: &[serde_json::Value],
        reasoning_effort: &str,
        passes_override: Option<usize>,
        tir_opts: Qwen4TirOptions,
        forced_slot: Option<usize>,
        is_background: bool,
        is_cancelled: &C,
    ) -> Result<std::result::Result<PreparedTurn<'_>, usize>> {
        let overlay_handle = self
            .rsi_overlays
            .resolve_overlay(tir_opts.overlay_tag.as_deref())?;
        let use_overlay = overlay_handle.uid() != 0;
        let env_tir_enabled = super::super::runtime_config::tir_enabled_from_env();
        let calc_enabled = env_tir_enabled && tir_opts.calc_enabled;
        let max_tir_hops: usize = super::super::runtime_config::max_tir_hops_from_env();

        let client_tool_names: std::collections::HashSet<String> = tools
            .iter()
            .filter_map(|t| {
                t.get("function")
                    .unwrap_or(t)
                    .get("name")
                    .and_then(|v| v.as_str())
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            })
            .collect();

        let kernel_enabled = tir_opts.tier1_authorized && tir_opts.mode.kernel_enabled();
        let intercept_enabled = tir_opts.tier1_authorized && tir_opts.mode.intercept_enabled();
        let any_tir_enabled = calc_enabled || kernel_enabled || intercept_enabled;
        let worker_client = self.worker_client.lock().clone();

        // Build prompt messages with Qwen4's native `<tools>...</tools>` specification injected.
        // Restrict detection strictly to `role == "system"` so user text mentioning `<tool_call>`
        // cannot disable system tool injection.
        let caller_has_tools_in_prompt = messages.iter().any(|m| {
            m.role == "system"
                && m.content
                    .as_deref()
                    .map(|c| c.contains("<tools>") || c.contains("<tool_call>"))
                    .unwrap_or(false)
        });
        let mut eff_msgs = messages.to_vec();
        let tools_block_opt: Option<String> = if !caller_has_tools_in_prompt {
            let mut tool_lines: Vec<String> = Vec::new();
            for t in tools {
                if let Ok(line) = serde_json::to_string(t) {
                    tool_lines.push(line);
                }
            }
            let dedup_tir_schemas = qwen4_dedup_tir_schemas_enabled();
            // Inject Tier-0 specs when Tier-0 is active and either no outer tools were passed
            // OR kernel TIR mode is active (so `both`/`kernel`/`kernel_merge` expose native TIR tools alongside outer tools).
            if calc_enabled && (tools.is_empty() || kernel_enabled) {
                for (name, schema) in qwen4_tier0_tool_schemas() {
                    if is_redundant_tir_tool_schema(
                        name,
                        intercept_enabled,
                        &client_tool_names,
                        dedup_tir_schemas,
                    ) {
                        continue;
                    }
                    if !client_tool_names.contains(*name) {
                        tool_lines.push((*schema).to_string());
                    }
                }
            }
            // Inject Tier-1 kernel syscall specs when caller is Tier-1 authorized with kernel TIR enabled!
            let fork_think_enabled = qwen4_fork_think_enabled();
            if kernel_enabled {
                for (name, is_mutating, schema) in qwen4_tier1_kernel_tool_schemas() {
                    if *name == "fork_think" && !fork_think_enabled {
                        continue;
                    }
                    if tir_opts.readonly_only && *is_mutating {
                        continue;
                    }
                    if is_redundant_tir_tool_schema(
                        name,
                        intercept_enabled,
                        &client_tool_names,
                        dedup_tir_schemas,
                    ) {
                        continue;
                    }
                    if !client_tool_names.contains(*name) {
                        tool_lines.push((*schema).to_string());
                    }
                }
            }
            if !tool_lines.is_empty() {
                let mut blk = String::from(
                    "\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
                );
                for line in tool_lines {
                    blk.push_str(&line);
                    blk.push('\n');
                }
                let max_batch = barbatos_tir::default_max_batch_size();
                blk.push_str(&qwen4_tool_batch_prompt_suffix(max_batch));
                Some(blk)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(tools_block) = tools_block_opt {
            if let Some(sys) = eff_msgs.iter_mut().find(|m| m.role == "system") {
                let c = sys.content.get_or_insert_with(String::new);
                if !c.contains("<tools>") {
                    if !c.is_empty() && !c.ends_with('\n') {
                        c.push('\n');
                    }
                    c.push_str(&tools_block);
                }
            } else {
                eff_msgs.insert(
                    0,
                    ChatMessage {
                        role: "system".to_string(),
                        content: Some(format!("You are Barbatos Qwen4-35B-A3B.\n{tools_block}")),
                        reasoning_content: None,
                        tool_calls: None,
                        tool_call_id: None,
                        name: None,
                        images: Vec::new(),
                    },
                );
            }
        }
        let parse_tool_calls = !tools.is_empty() || caller_has_tools_in_prompt || any_tir_enabled;

        // Build Tier-0 prompt context + full TirSessionFsm (Tier-0 + Tier-1 kernel + read-only outer tool interception!)
        let prompt_ctx: String = messages
            .iter()
            .filter_map(|m| {
                m.content.as_ref().map(|c| {
                    if m.images.is_empty() {
                        c.clone()
                    } else {
                        // Tier-0 context matching is text-level: vision
                        // sentinels are meaningless there, so present
                        // the legacy placeholder text instead.
                        let mut s = c.clone();
                        for (idx, img) in m.images.iter().enumerate() {
                            s = s.replace(
                                &barbatos_loader::vision_image_sentinel(idx),
                                &img.placeholder,
                            );
                        }
                        s
                    }
                })
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        let tier0 = Arc::new(barbatos_tir::tier0::Tier0Engine::new(prompt_ctx));
        let tir_fsm = barbatos_tir::TirSessionFsm::new(barbatos_tir::TirSessionConfig {
            mode: tir_opts.mode,
            tier1_authorized: tir_opts.tier1_authorized,
            cwd: tir_opts.cwd.clone(),
            client_tool_names: client_tool_names.clone(),
            calc_enabled,
            kv_rollback_enabled: false,
            kv_fold_enabled: false,
            fork_enabled: qwen4_fork_think_enabled(),
            call_depth: tir_opts.call_depth,
            max_tir_calls: max_tir_hops,
            readonly_only: tir_opts.readonly_only,
            ..barbatos_tir::TirSessionConfig::default()
        });

        let thinking_disabled = barbatos_loader::is_qwen4_thinking_disabled(reasoning_effort);
        let opts = ChatTemplateOptions {
            reasoning_effort: reasoning_effort.to_string(),
            add_generation_prompt: true,
            preserve_thinking: false,
        };
        // Phase 6 (optimized): check content-hash LRU cache first and preprocess
        // any cache-miss images ONCE on CPU BEFORE acquiring `self.exec.lock()`.
        // Cache hits skip both CPU JPEG/PNG decode and GPU ViT forward completely.
        enum VisionWorkItem {
            Cached(Arc<Vec<f32>>),
            Encode {
                cache_key: ([u8; 32], i64),
                token_count: usize,
                pimg: super::super::vision_preprocess::PreprocessedImage,
            },
        }
        let mut vision_work: Vec<VisionWorkItem> = Vec::new();
        let mut needs_gpu_vision = false;
        if eff_msgs.iter().any(|m| !m.images.is_empty()) {
            if use_overlay {
                bail!("vision turns do not support RSI overlays in Phase 6");
            }
            let vcfg = self.vision_cfg.ok_or_else(|| {
                anyhow::anyhow!("request carries images but the loaded pack has no vision tower")
            })?;
            let mut pre = Qwen4ImagePreprocessor::from_vision_config(&vcfg);
            if let Ok(raw_max) = std::env::var("BARBATOS_VISION_MAX_PIXELS") {
                if let Ok(v) = raw_max.trim().parse::<i64>() {
                    if v > 0 {
                        pre.max_pixels = v;
                    }
                }
            }
            use sha2::{Digest, Sha256};
            const LOW_DETAIL_MAX_PIXELS: i64 = 512 * 512;
            for msg in eff_msgs.iter_mut() {
                for img in msg.images.iter_mut() {
                    let mut img_pre = pre;
                    if img.detail.as_deref() == Some("low") {
                        img_pre.max_pixels = img_pre
                            .max_pixels
                            .min(LOW_DETAIL_MAX_PIXELS)
                            .max(img_pre.min_pixels);
                    }
                    let digest: [u8; 32] = Sha256::digest(&img.data).into();
                    let cache_key = (digest, img_pre.max_pixels);
                    let hit = self.vision_cache.lock().get(cache_key);
                    if let Some((tok_cnt, cached_emb)) = hit {
                        img.token_count = tok_cnt;
                        vision_work.push(VisionWorkItem::Cached(cached_emb));
                    } else {
                        let pimg = if let Some(ref decoded) = img.decoded_rgb {
                            img_pre.preprocess_rgb8(&decoded.2, decoded.0, decoded.1)?
                        } else {
                            img_pre.preprocess_image_bytes(&img.data)?
                        };
                        let tok_cnt = pimg.num_image_tokens(vcfg.spatial_merge);
                        img.token_count = tok_cnt;
                        needs_gpu_vision = true;
                        vision_work.push(VisionWorkItem::Encode {
                            cache_key,
                            token_count: tok_cnt,
                            pimg,
                        });
                    }
                }
            }
        }
        // Use injection-safe token renderer (encodes user/tool text with `allow_special = false`).
        let mut prompt_ids = self.tokenizer.render_chat_tokens(&eff_msgs, &opts)?;
        // Qwen4 is natively trained to open `<think>\n` at assistant turns; append an empty closed
        // `<think>\n\n</think>\n\n` block when thinking is disabled so it emits content directly!
        if thinking_disabled {
            prompt_ids.extend(self.tokenizer.encode("<think>\n\n</think>\n\n", true));
        }
        let prompt_len = prompt_ids.len();
        require_room(prompt_len, 1, self.max_ctx)?;
        // Phase 6: run the vision tower ONLY for cache-miss images (never doing
        // CPU image decoding while holding `self.exec.lock()`) and validate the
        // splice contract against the rendered stream before prefill.
        let vision_embeddings = if vision_work.is_empty() {
            None
        } else {
            let n_embd = self.n_embd;
            let mut rows: Vec<f32> = Vec::new();
            if needs_gpu_vision {
                let exec = self.exec.lock();
                let tower = exec
                    .weights
                    .vision
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("vision tower missing at forward time"))?;
                for item in vision_work {
                    match item {
                        VisionWorkItem::Cached(emb) => rows.extend_from_slice(&emb),
                        VisionWorkItem::Encode {
                            cache_key,
                            token_count,
                            pimg,
                        } => {
                            let emb = tower.forward_host(
                                &pimg.patches,
                                pimg.grid_w,
                                pimg.grid_h,
                                &exec.stream,
                            )?;
                            rows.extend_from_slice(&emb);
                            self.vision_cache
                                .lock()
                                .insert(cache_key, token_count, Arc::new(emb));
                        }
                    }
                }
            } else {
                for item in vision_work {
                    if let VisionWorkItem::Cached(emb) = item {
                        rows.extend_from_slice(&emb);
                    }
                }
            }
            let emb = Qwen4VisionEmbeddings::new(rows, n_embd)?;
            validate_vision_splice(&prompt_ids, self.image_token_id, n_embd, Some(&emb))?;
            Some(emb)
        };

        if is_cancelled() {
            return Ok(Err(prompt_len));
        }

        let target_passes = passes_override
            .map(|p| p.clamp(1, self.max_passes))
            .unwrap_or_else(|| self.default_loop_passes());
        let pick_prefix_ids: &[u32] = if use_overlay {
            &[]
        } else if vision_embeddings.is_some() {
            let lim = self.vision_text_prefix_limit(&prompt_ids);
            &prompt_ids[..lim]
        } else {
            &prompt_ids
        };
        let (parent_slot_idx, mut slot) = self.pick_and_lock_slot(
            pick_prefix_ids,
            target_passes,
            forced_slot,
            is_background,
            tir_opts.session_id.as_deref(),
        );
        slot.is_background = is_background;
        slot.session_id = tir_opts.session_id.clone();
        slot.last_used_unix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        Ok(Ok(PreparedTurn {
            parent_slot_idx,
            slot,
            prompt_ids,
            vision: vision_embeddings,
            thinking_disabled,
            parse_tool_calls,
            any_tir_enabled,
            has_outer_tools: !tools.is_empty(),
            client_tool_names,
            max_tir_hops,
            tier0,
            tir_fsm,
            worker_client,
            overlay_handle,
            use_overlay,
            reasoning_budget_tokens: tir_opts
                .reasoning_budget_tokens
                .or_else(|| matches!(reasoning_effort, "max" | "-1").then_some(usize::MAX)),
            stop_sequences: tir_opts.stop_sequences,
            is_background,
            logprobs: tir_opts.logprobs,
            top_logprobs: tir_opts.top_logprobs.min(64),
            response_format: tir_opts.response_format,
        }))
    }

    /// Exclusive end index of the text-only prefix strictly before the first
    /// `<|vision_start|>` or `<|image_pad|>` token. Safe upper bound for
    /// restoring/saving KV prefix snapshots on vision turns without ever
    /// caching or leaking image-dependent KV states.
    pub(super) fn vision_text_prefix_limit(&self, prompt_ids: &[u32]) -> usize {
        let vs_id = self.tokenizer.special_token_id("<|vision_start|>");
        let img_id = self.image_token_id;
        prompt_ids
            .iter()
            .position(|&id| vs_id == Some(id) || img_id == Some(id))
            .unwrap_or(0)
    }
}
