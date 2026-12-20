//! Hardware profile loader, canonical SHA-256 validator, and env-default applicator.
//!
//! Matches `profiles/hardware-profile.schema.v1.json` and supports loading either
//! a standalone profile JSON document or a profile registry (`{"profiles": [...]}`)
//! via `--profile path.json --profile-id <id>` or `--profile path.json#<id>`.

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub schema_version: String,
    pub profile_id: String,
    pub provenance: Provenance,
    pub hardware_fingerprint: HardwareFingerprint,
    pub model_target: ModelTarget,
    pub runtime_config: RuntimeConfig,
    pub safety_envelope: SafetyEnvelope,
    pub scorecard: Scorecard,
    /// Raw JSON subtrees for `{hardware_fingerprint, model_target, runtime_config}` captured at
    /// load time so canonical SHA-256 preserves exact JSON number representation (e.g. `96` vs
    /// `96.0`) and any additional schema-compatible keys.
    #[serde(skip)]
    raw_canonical_core: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Provenance {
    pub status: String,
    pub source: String,
    #[serde(default)]
    pub engine_commit: Option<String>,
    pub recorded_at: String,
    #[serde(default)]
    pub profile_sha256: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareFingerprint {
    pub vendor: String,
    pub backend: String,
    pub arch_tag: String,
    pub gpu_model: String,
    pub gpu_count: u32,
    pub mem_class: String,
    pub vram_gib: f64,
    pub bandwidth_gbps: f64,
    #[serde(default)]
    pub interconnect: Option<String>,
    #[serde(default)]
    pub host_ram_gib: Option<f64>,
    #[serde(default)]
    pub driver_min: Option<String>,
    #[serde(default)]
    pub cuda_min: Option<String>,
    #[serde(default)]
    pub native_dtypes: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelTarget {
    pub mode: String,
    pub primary_model: String,
    pub primary_quant: String,
    #[serde(default)]
    pub primary_pack_sha256: Option<String>,
    #[serde(default)]
    pub peer_model: Option<String>,
    #[serde(default)]
    pub peer_quant: Option<String>,
    #[serde(default)]
    pub dflash2_drafter: Option<String>,
    #[serde(default)]
    pub loop_adapter: Option<String>,
    #[serde(default)]
    pub platos_key: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeConfig {
    pub max_ctx: usize,
    pub slots: usize,
    #[serde(default)]
    pub kv_quant: Option<String>,
    #[serde(default)]
    pub auto_residual_compact: Option<bool>,
    pub dflash2_enabled: bool,
    /// Explicit speculative decoding method (`dflash2` | `none`).
    /// When set it wins over the derived behavior (and over
    /// `dflash2_enabled`); when absent, selection is derived from the
    /// legacy flags exactly as before. `skip_serializing_if` keeps the
    /// canonical serialization of profiles that predate this field
    /// byte-identical.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec_method: Option<String>,
    #[serde(default)]
    pub dflash2_draft_conf: Option<f64>,
    #[serde(default)]
    pub dflash2_batch_conf: Option<f64>,
    #[serde(default)]
    pub dflash2_verify_block: Option<u32>,
    #[serde(default)]
    pub qwen4_default_passes: Option<u32>,
    pub cuda_graphs: bool,
    pub prefill_chunk_rows: u32,
    #[serde(default)]
    pub qsa_split_k: Option<u32>,
    #[serde(default)]
    pub moe_m_tile: Option<u32>,
    #[serde(default)]
    pub moe_expert_budget_gib: Option<f64>,
    #[serde(default)]
    pub tir_enabled: Option<bool>,
    #[serde(default)]
    pub nvme_kv_slab: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ple_vram: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gdn_state_fp16: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nvfp4_dense: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch64: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tree_spec: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prewarm_graphs: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_pool_max: Option<usize>,
    #[serde(default)]
    pub extra_env: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SafetyEnvelope {
    pub estimated_vram_gib: f64,
    pub min_free_vram_gib: f64,
    #[serde(default)]
    pub host_ram_reserve_pct: Option<f64>,
    pub max_temp_c: u32,
    pub turbofit_ceiling_tier: String,
    #[serde(default)]
    pub stepdown_ladder: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Scorecard {
    #[serde(default)]
    pub workload_preset: Option<String>,
    #[serde(default)]
    pub short_ttft_ms: Option<f64>,
    #[serde(default)]
    pub cold_6k_prefill_tok_s: Option<f64>,
    #[serde(default)]
    pub warm_prefix_reuse_tok_s: Option<f64>,
    #[serde(default)]
    pub c1_decode_tok_s: Option<f64>,
    #[serde(default)]
    pub c1_code_tir_decode_tok_s: Option<f64>,
    #[serde(default)]
    pub c4_aggregate_tok_s: Option<f64>,
    #[serde(default)]
    pub c8_aggregate_tok_s: Option<f64>,
    #[serde(default)]
    pub parity_canary_passed: Option<bool>,
    #[serde(default)]
    pub composite_score: Option<f64>,
}

/// Split `path.json#profile_id` into `(path, Some(profile_id))`.
pub fn split_profile_spec<'a>(
    spec: &'a str,
    explicit_id: Option<&'a str>,
) -> (&'a str, Option<&'a str>) {
    if let Some((path, frag)) = spec.rsplit_once('#') {
        if !path.is_empty() && !frag.is_empty() {
            return (path, explicit_id.or(Some(frag)));
        }
    }
    (spec, explicit_id)
}

fn canonicalize_value(val: &serde_json::Value) -> serde_json::Value {
    match val {
        serde_json::Value::Object(map) => {
            let mut sorted: BTreeMap<&str, &serde_json::Value> = BTreeMap::new();
            for (k, v) in map {
                sorted.insert(k.as_str(), v);
            }
            let mut out = serde_json::Map::with_capacity(map.len());
            for (k, v) in sorted {
                out.insert(k.to_string(), canonicalize_value(v));
            }
            serde_json::Value::Object(out)
        }
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.iter().map(canonicalize_value).collect())
        }
        other => other.clone(),
    }
}

fn extract_canonical_core(raw: &serde_json::Value) -> Option<serde_json::Value> {
    let obj = raw.as_object()?;
    let mut core = serde_json::Map::new();
    core.insert(
        "hardware_fingerprint".to_string(),
        canonicalize_value(obj.get("hardware_fingerprint")?),
    );
    core.insert(
        "model_target".to_string(),
        canonicalize_value(obj.get("model_target")?),
    );
    core.insert(
        "runtime_config".to_string(),
        canonicalize_value(obj.get("runtime_config")?),
    );
    Some(serde_json::Value::Object(core))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

impl HardwareProfile {
    /// Load a profile from either a standalone JSON file or a registry JSON file
    /// (`{"profiles": [...]}`). Supports `path.json#profile_id` or explicit `profile_id`.
    pub fn load(path_spec: &str, profile_id: Option<&str>) -> Result<Self> {
        let (path_str, wanted_id) = split_profile_spec(path_spec, profile_id);
        let path = Path::new(path_str);
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read hardware profile {}", path.display()))?;
        Self::from_json_str(&text, wanted_id)
            .with_context(|| format!("failed to parse hardware profile {}", path.display()))
    }

    pub fn from_json_str(json: &str, profile_id: Option<&str>) -> Result<Self> {
        let root: serde_json::Value =
            serde_json::from_str(json).context("invalid JSON in hardware profile")?;

        let selected: &serde_json::Value = if let Some(profiles) =
            root.get("profiles").and_then(|v| v.as_array())
        {
            if profiles.is_empty() {
                bail!("profile registry contains no profiles");
            }
            match profile_id {
                Some(id) => profiles
                    .iter()
                    .find(|p| p.get("profile_id").and_then(|v| v.as_str()) == Some(id))
                    .ok_or_else(|| {
                        let available: Vec<&str> = profiles
                            .iter()
                            .filter_map(|p| p.get("profile_id").and_then(|v| v.as_str()))
                            .collect();
                        anyhow!(
                            "profile_id '{}' not found in registry (available: {})",
                            id,
                            available.join(", ")
                        )
                    })?,
                None if profiles.len() == 1 => &profiles[0],
                None => {
                    let available: Vec<&str> = profiles
                        .iter()
                        .filter_map(|p| p.get("profile_id").and_then(|v| v.as_str()))
                        .collect();
                    bail!(
                        "profile registry has {} entries; specify --profile-id <id> or path.json#<id> (available: {})",
                        profiles.len(),
                        available.join(", ")
                    );
                }
            }
        } else {
            if let Some(id) = profile_id {
                let actual = root
                    .get("profile_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("<missing>");
                if actual != id {
                    bail!(
                        "standalone profile_id '{}' does not match requested --profile-id '{}'",
                        actual,
                        id
                    );
                }
            }
            &root
        };

        let mut profile: HardwareProfile =
            serde_json::from_value(selected.clone()).context("profile schema mismatch")?;
        profile.raw_canonical_core = extract_canonical_core(selected);
        Ok(profile)
    }

    /// Compute SHA-256 over sorted-key compact JSON of
    /// `{hardware_fingerprint, model_target, runtime_config}`.
    pub fn canonical_profile_sha256(&self) -> String {
        let core = if let Some(ref raw) = self.raw_canonical_core {
            raw.clone()
        } else {
            let mut map = serde_json::Map::new();
            map.insert(
                "hardware_fingerprint".to_string(),
                canonicalize_value(
                    &serde_json::to_value(&self.hardware_fingerprint)
                        .expect("HardwareFingerprint must serialize"),
                ),
            );
            map.insert(
                "model_target".to_string(),
                canonicalize_value(
                    &serde_json::to_value(&self.model_target).expect("ModelTarget must serialize"),
                ),
            );
            map.insert(
                "runtime_config".to_string(),
                canonicalize_value(
                    &serde_json::to_value(&self.runtime_config)
                        .expect("RuntimeConfig must serialize"),
                ),
            );
            serde_json::Value::Object(map)
        };
        let compact = serde_json::to_string(&core).expect("canonical JSON serialization");
        sha256_hex(compact.as_bytes())
    }

    /// Validate schema version, canonical SHA-256 integrity, and kernel/runtime bounds.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != "1.0.0" {
            bail!(
                "unsupported hardware profile schema_version '{}' (expected '1.0.0')",
                self.schema_version
            );
        }

        if let Some(ref expected) = self.provenance.profile_sha256 {
            let actual = self.canonical_profile_sha256();
            if !expected.eq_ignore_ascii_case(&actual) {
                bail!(
                    "profile '{}' SHA-256 mismatch: expected {}, computed {}",
                    self.profile_id,
                    expected,
                    actual
                );
            }
        }

        let rc = &self.runtime_config;

        if let Some(split_k) = rc.qsa_split_k {
            if ![4, 8, 16, 32, 64].contains(&split_k) {
                bail!(
                    "invalid runtime_config.qsa_split_k={} (allowed: 4, 8, 16, 32, 64)",
                    split_k
                );
            }
        }

        if let Some(m_tile) = rc.moe_m_tile {
            if ![32, 64, 128].contains(&m_tile) {
                bail!(
                    "invalid runtime_config.moe_m_tile={} (allowed: 32, 64, 128)",
                    m_tile
                );
            }
        }

        if let Some(b) = rc.moe_expert_budget_gib {
            if !b.is_finite() || b <= 0.0 {
                bail!(
                    "invalid runtime_config.moe_expert_budget_gib={} (must be finite and > 0)",
                    b
                );
            }
            if b > self.safety_envelope.estimated_vram_gib {
                bail!(
                    "invalid runtime_config.moe_expert_budget_gib={} exceeds \
                     security_envelope.estimated_vram_gib={}",
                    b,
                    self.safety_envelope.estimated_vram_gib
                );
            }
        }

        if !(32..=4096).contains(&rc.prefill_chunk_rows) {
            bail!(
                "invalid runtime_config.prefill_chunk_rows={} (allowed: 32..=4096)",
                rc.prefill_chunk_rows
            );
        }

        if let Some(vb) = rc.dflash2_verify_block {
            if ![4, 6, 8, 12, 16].contains(&vb) {
                bail!(
                    "invalid runtime_config.dflash2_verify_block={} (allowed: 4, 6, 8, 12, 16)",
                    vb
                );
            }
        }

        if let Some(conf) = rc.dflash2_draft_conf {
            if !(0.0..=1.0).contains(&conf) {
                bail!(
                    "invalid runtime_config.dflash2_draft_conf={} (allowed: 0.0..=1.0)",
                    conf
                );
            }
        }

        if let Some(conf) = rc.dflash2_batch_conf {
            if !(0.0..=1.0).contains(&conf) {
                bail!(
                    "invalid runtime_config.dflash2_batch_conf={} (allowed: 0.0..=1.0)",
                    conf
                );
            }
        }

        Ok(())
    }

    /// Collect all `BARBATOS_*` environment variable defaults represented by this profile.
    pub fn env_defaults(&self) -> Vec<(String, String)> {
        let rc = &self.runtime_config;
        let mut entries: Vec<(String, String)> = Vec::new();

        entries.push(("BARBATOS_QWEN4_SLOTS".into(), rc.slots.to_string()));
        if let Some(passes) = rc.qwen4_default_passes {
            entries.push(("BARBATOS_QWEN4_DEFAULT_PASSES".into(), passes.to_string()));
        }
        entries.push((
            "BARBATOS_QWEN4_PREFILL_CHUNK".into(),
            rc.prefill_chunk_rows.to_string(),
        ));
        if let Some(split_k) = rc.qsa_split_k {
            entries.push(("BARBATOS_QSA_SPLIT_K".into(), split_k.to_string()));
        }
        if let Some(m_tile) = rc.moe_m_tile {
            entries.push(("BARBATOS_MOE_M_TILE".into(), m_tile.to_string()));
        }
        if let Some(b) = rc.moe_expert_budget_gib {
            entries.push(("BARBATOS_MOE_EXPERT_BUDGET_GIB".into(), b.to_string()));
        }
        if let Some(conf) = rc.dflash2_draft_conf {
            entries.push(("BARBATOS_DF2_DRAFT_CONF".into(), conf.to_string()));
        }
        if let Some(conf) = rc.dflash2_batch_conf {
            entries.push(("BARBATOS_DF2_BATCH_CONF".into(), conf.to_string()));
        }
        if let Some(vb) = rc.dflash2_verify_block {
            entries.push(("BARBATOS_DF2_VERIFY_BLOCK".into(), vb.to_string()));
        }
        if let Some(tir) = rc.tir_enabled {
            entries.push((
                "BARBATOS_QWEN4_TIR".into(),
                if tir { "1" } else { "0" }.into(),
            ));
        }
        if !rc.cuda_graphs {
            entries.push(("BARBATOS_QWEN4_DISABLE_GRAPH".into(), "1".into()));
        }
        if !rc.dflash2_enabled {
            entries.push(("BARBATOS_QWEN4_DISABLE_SPEC".into(), "1".into()));
        }
        if let Some(ref spec) = rc.spec_method {
            entries.push(("BARBATOS_SPEC".into(), spec.clone()));
        }
        if let Some(ref kvq) = rc.kv_quant {
            entries.push(("BARBATOS_QWEN4_KV_QUANT".into(), kvq.clone()));
        }
        if let Some(ple) = rc.ple_vram {
            entries.push((
                "BARBATOS_QWEN4_PLE_VRAM".into(),
                if ple { "1" } else { "0" }.into(),
            ));
        }
        if let Some(fp16) = rc.gdn_state_fp16 {
            entries.push((
                "BARBATOS_QWEN4_GDN_STATE_FP16".into(),
                if fp16 { "1" } else { "0" }.into(),
            ));
        }
        if let Some(nv4) = rc.nvfp4_dense {
            entries.push((
                "BARBATOS_QWEN4_NVFP4_DENSE".into(),
                if nv4 { "1" } else { "0" }.into(),
            ));
        }
        if let Some(b64) = rc.batch64 {
            entries.push((
                "BARBATOS_QWEN4_BATCH64".into(),
                if b64 { "1" } else { "0" }.into(),
            ));
        }
        if let Some(ref ts) = rc.tree_spec {
            entries.push(("BARBATOS_QWEN4_TREE_SPEC".into(), ts.clone()));
        }
        if let Some(pw) = rc.prewarm_graphs {
            entries.push((
                "BARBATOS_QWEN4_PREWARM_GRAPHS".into(),
                if pw { "1" } else { "0" }.into(),
            ));
        }
        if let Some(pp) = rc.prefix_pool_max {
            entries.push(("BARBATOS_QWEN4_PREFIX_POOL_MAX".into(), pp.to_string()));
        }

        for (k, v) in &rc.extra_env {
            entries.push((k.clone(), v.clone()));
        }

        entries
    }

    /// Apply `BARBATOS_*` environment variable defaults ONLY when not already set in the process
    /// environment (so explicit env vars override the profile, and CLI flags override both).
    pub fn apply_env_defaults(&self) {
        for (k, v) in self.env_defaults() {
            if std::env::var_os(&k).is_none() {
                std::env::set_var(&k, &v);
            }
        }
    }

    /// Format the standardized startup log line.
    pub fn startup_log_line(&self) -> String {
        let sha = self.canonical_profile_sha256();
        let short_sha = &sha[..12.min(sha.len())];
        format!(
            "BARBATOS_PROFILE_ACTIVE id={} sha256={} status={}",
            self.profile_id, short_sha, self.provenance.status
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn priors_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../profiles/initial-priors.v1.json")
    }

    #[test]
    fn valid_load_and_sha_match_all_initial_priors() {
        let path = priors_path();
        let text = std::fs::read_to_string(&path).expect("initial-priors.v1.json must exist");
        let root: serde_json::Value = serde_json::from_str(&text).unwrap();
        let profiles = root["profiles"].as_array().unwrap();
        assert!(!profiles.is_empty());

        for entry in profiles {
            let id = entry["profile_id"].as_str().unwrap();
            let loaded = HardwareProfile::load(path.to_str().unwrap(), Some(id))
                .unwrap_or_else(|e| panic!("failed to load {id}: {e:#}"));
            loaded
                .validate()
                .unwrap_or_else(|e| panic!("validation failed for {id}: {e:#}"));
            let expected = loaded.provenance.profile_sha256.as_deref().unwrap();
            assert_eq!(loaded.canonical_profile_sha256(), expected);

            // Also verify `path.json#profile_id` syntax works.
            let frag_spec = format!("{}#{}", path.display(), id);
            let via_frag = HardwareProfile::load(&frag_spec, None).unwrap();
            assert_eq!(via_frag.profile_id, id);
            assert!(via_frag
                .startup_log_line()
                .starts_with(&format!("BARBATOS_PROFILE_ACTIVE id={id} sha256=")));
        }
    }

    #[test]
    fn tampered_sha_is_rejected() {
        let path = priors_path();
        let mut p = HardwareProfile::load(
            path.to_str().unwrap(),
            Some("sm120-rtxpro6000-96g-twin-reactor-v1"),
        )
        .unwrap();
        p.provenance.profile_sha256 = Some("0".repeat(64));
        let err = p.validate().unwrap_err();
        assert!(
            err.to_string().contains("SHA-256 mismatch"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn invalid_qsa_split_k_and_moe_m_tile_rejected() {
        let path = priors_path();
        let base = HardwareProfile::load(
            path.to_str().unwrap(),
            Some("sm120-rtxpro6000-96g-twin-reactor-v1"),
        )
        .unwrap();

        let mut bad_split = base.clone();
        bad_split.provenance.profile_sha256 = None;
        bad_split.runtime_config.qsa_split_k = Some(12);
        let err = bad_split.validate().unwrap_err();
        assert!(err.to_string().contains("qsa_split_k"), "{err}");

        let mut bad_tile = base.clone();
        bad_tile.provenance.profile_sha256 = None;
        bad_tile.runtime_config.moe_m_tile = Some(96);
        let err = bad_tile.validate().unwrap_err();
        assert!(err.to_string().contains("moe_m_tile"), "{err}");

        let mut bad_chunk = base.clone();
        bad_chunk.provenance.profile_sha256 = None;
        bad_chunk.runtime_config.prefill_chunk_rows = 16;
        assert!(bad_chunk.validate().is_err());

        let mut bad_vb = base.clone();
        bad_vb.provenance.profile_sha256 = None;
        bad_vb.runtime_config.dflash2_verify_block = Some(10);
        assert!(bad_vb.validate().is_err());

        let mut bad_conf = base;
        bad_conf.provenance.profile_sha256 = None;
        bad_conf.runtime_config.dflash2_draft_conf = Some(1.5);
        assert!(bad_conf.validate().is_err());
    }

    #[test]
    fn env_beats_profile_precedence() {
        let _guard = ENV_LOCK.lock().unwrap();
        let path = priors_path();
        let p = HardwareProfile::load(
            path.to_str().unwrap(),
            Some("sm120-rtxpro6000-96g-twin-reactor-v1"),
        )
        .unwrap();

        let tracked = [
            "BARBATOS_QWEN4_SLOTS",
            "BARBATOS_QWEN4_DEFAULT_PASSES",
            "BARBATOS_QWEN4_PREFILL_CHUNK",
            "BARBATOS_QSA_SPLIT_K",
            "BARBATOS_MOE_M_TILE",
            "BARBATOS_DF2_DRAFT_CONF",
            "BARBATOS_DF2_BATCH_CONF",
            "BARBATOS_DF2_VERIFY_BLOCK",
            "BARBATOS_QWEN4_TIR",
            "BARBATOS_QWEN4_DISABLE_GRAPH",
            "BARBATOS_QWEN4_DISABLE_SPEC",
        ];
        let saved: Vec<(&str, Option<String>)> = tracked
            .iter()
            .map(|&k| (k, std::env::var(k).ok()))
            .collect();

        for &k in &tracked {
            std::env::remove_var(k);
        }
        // Pre-set two env vars to verify env beats profile.
        std::env::set_var("BARBATOS_QSA_SPLIT_K", "16");
        std::env::set_var("BARBATOS_QWEN4_SLOTS", "3");

        p.apply_env_defaults();

        assert_eq!(std::env::var("BARBATOS_QSA_SPLIT_K").unwrap(), "16");
        assert_eq!(std::env::var("BARBATOS_QWEN4_SLOTS").unwrap(), "3");
        // Unset vars are populated from the profile.
        assert_eq!(std::env::var("BARBATOS_MOE_M_TILE").unwrap(), "128");
        assert_eq!(
            std::env::var("BARBATOS_QWEN4_PREFILL_CHUNK").unwrap(),
            "2048"
        );
        assert_eq!(std::env::var("BARBATOS_DF2_VERIFY_BLOCK").unwrap(), "8");
        assert_eq!(std::env::var("BARBATOS_QWEN4_TIR").unwrap(), "1");
        assert!(std::env::var("BARBATOS_QWEN4_DISABLE_GRAPH").is_err());
        assert!(std::env::var("BARBATOS_QWEN4_DISABLE_SPEC").is_err());

        // Restore environment.
        for (k, v) in saved {
            match v {
                Some(val) => std::env::set_var(k, val),
                None => std::env::remove_var(k),
            }
        }
    }

    #[test]
    fn expert_budget_env_emission() {
        let path = priors_path();
        let base = HardwareProfile::load(
            path.to_str().unwrap(),
            Some("sm120-rtxpro6000-96g-twin-reactor-v1"),
        )
        .unwrap();

        let mut with_budget = base.clone();
        with_budget.provenance.profile_sha256 = None;
        with_budget.runtime_config.moe_expert_budget_gib = Some(6.5);
        let entries = with_budget.env_defaults();
        assert!(
            entries.contains(&(
                "BARBATOS_MOE_EXPERT_BUDGET_GIB".to_string(),
                "6.5".to_string()
            )),
            "expected BARBATOS_MOE_EXPERT_BUDGET_GIB=6.5 in env defaults: {entries:?}"
        );

        let mut without_budget = base;
        without_budget.provenance.profile_sha256 = None;
        assert!(
            !without_budget
                .env_defaults()
                .iter()
                .any(|(k, _)| k == "BARBATOS_MOE_EXPERT_BUDGET_GIB"),
            "None budget must not emit BARBATOS_MOE_EXPERT_BUDGET_GIB"
        );
    }

    #[test]
    fn expert_budget_validation() {
        let path = priors_path();
        let base = HardwareProfile::load(
            path.to_str().unwrap(),
            Some("sm120-rtxpro6000-96g-twin-reactor-v1"),
        )
        .unwrap();

        for bad in [Some(0.0), Some(-1.0), Some(f64::INFINITY)] {
            let mut p = base.clone();
            p.provenance.profile_sha256 = None;
            p.runtime_config.moe_expert_budget_gib = bad;
            let err = p.validate().unwrap_err();
            assert!(
                err.to_string().contains("moe_expert_budget_gib"),
                "expected budget validation failure for {bad:?}: {err}"
            );
        }

        let vram = base.safety_envelope.estimated_vram_gib;
        let mut over = base.clone();
        over.provenance.profile_sha256 = None;
        over.runtime_config.moe_expert_budget_gib = Some(vram + 1.0);
        let err = over.validate().unwrap_err();
        assert!(
            err.to_string().contains("exceeds"),
            "expected VRAM-envelope overflow rejection: {err}"
        );

        let mut ok = base;
        ok.provenance.profile_sha256 = None;
        ok.runtime_config.moe_expert_budget_gib = Some(6.5);
        ok.validate()
            .expect("budget within envelope and pin cleared must validate");
    }

    #[test]
    fn expert_budget_pin_coverage() {
        let path = priors_path();
        let text = std::fs::read_to_string(&path).expect("initial-priors.v1.json must exist");
        let root: serde_json::Value = serde_json::from_str(&text).unwrap();
        let entry = root["profiles"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["profile_id"].as_str() == Some("sm86-rtx3050-6g-bonsai-v1"))
            .cloned()
            .expect("sm86-rtx3050-6g-bonsai-v1 must exist in initial-priors.v1.json");

        let mut tampered = entry;
        tampered["runtime_config"]["moe_expert_budget_gib"] = serde_json::json!(1.5);
        let tampered_text = serde_json::to_string(&tampered).unwrap();

        let loaded = HardwareProfile::from_json_str(&tampered_text, None)
            .expect("standalone profile with expert-budget field must parse");
        assert_eq!(loaded.runtime_config.moe_expert_budget_gib, Some(1.5));

        // The recorded pin was computed without the new field; because runtime_config is inside
        // the canonical SHA core, adding the field must invalidate the pin.
        let err = loaded.validate().unwrap_err();
        assert!(
            err.to_string().contains("SHA-256 mismatch"),
            "expected SHA-256 mismatch proving pin coverage of the new field: {err}"
        );
    }
}
