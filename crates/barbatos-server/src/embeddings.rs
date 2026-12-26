//! Auxiliary-lane embeddings for Barbatos (MOD-1075).
//!
//! `POST /v1/embeddings` is an encode-only lane beside the generation model:
//! it never runs a decode loop and never touches the main model's KV slots,
//! so Glimmer production serving is undisturbed. The lane is backed by an
//! [`Embedder`] trait with two implementations:
//! - [`Qwen3Embedder`] — the real encoder: a Qwen3-Embedding checkpoint
//!   (native Rust/CUDA forward in barbatos-core, last-token pooling, L2
//!   normalized), loaded when `BARBATOS_EMBEDDINGS_MODEL_PATH` names its
//!   checkpoint directory. Load failure is fatal at startup — a configured
//!   real model must never silently degrade to the fallback.
//! - [`HashingEmbedder`] — a deterministic signed feature-hashing encoder
//!   (word unigrams + character 3-grams, mean pooled, L2-normalized), used
//!   only when no model path is configured, and always reported under its
//!   honest model id `barbatos-hash-embed-v1`. It captures token overlap,
//!   not meaning; do not build semantic retrieval on it.
//!
//! Configuration (environment):
//! - `BARBATOS_EMBEDDINGS_ENABLED` (default `"true"`)
//! - `BARBATOS_EMBEDDINGS_MODEL_PATH` (checkpoint dir; enables the real encoder)
//! - `BARBATOS_EMBEDDINGS_MODEL` (reported model id; defaults to
//!   `"qwen3-embedding-4b"` with a real encoder, else the hash id)
//! - `BARBATOS_EMBEDDINGS_DIMS` (hash encoder only; default `512`)
//! - `BARBATOS_EMBEDDINGS_MAX_INPUTS` (default `128` per request)

use std::sync::Arc;

use serde::{Deserialize, Serialize};

pub const DEFAULT_MODEL_ID: &str = "barbatos-hash-embed-v1";
pub const DEFAULT_DIMS: usize = 512;
pub const DEFAULT_MAX_INPUTS: usize = 128;

/// Encode-only embedding backend. Implementations must be `Send + Sync` so a
/// single lane can serve concurrent requests without disturbing generation.
pub trait Embedder: Send + Sync {
    /// Native vector dimensionality produced by this encoder.
    fn dims(&self) -> usize;
    /// Encode a batch of inputs. Returns one vector per input, in order.
    fn encode(&self, inputs: &[&str]) -> Vec<Vec<f32>>;
}

/// Mean-pool token vectors and L2-normalize the result.
///
/// Empty input yields a zero vector of the given dimension (callers that
/// need a non-degenerate embedding should reject empty text first).
#[allow(dead_code)]
pub fn mean_pool(token_vectors: &[Vec<f32>], dims: usize) -> Vec<f32> {
    let mut acc = vec![0f32; dims];
    for v in token_vectors {
        for (a, x) in acc.iter_mut().zip(v.iter()) {
            *a += *x;
        }
    }
    if !token_vectors.is_empty() {
        for a in acc.iter_mut() {
            *a /= token_vectors.len() as f32;
        }
    }
    l2_normalize(&mut acc);
    acc
}

/// Normalize `v` in place to unit L2 length; zero vectors are left as-is.
pub fn l2_normalize(v: &mut [f32]) {
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 && norm.is_finite() {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

#[allow(dead_code)]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Rank `candidates` by cosine similarity to `query`, best first.
/// Ties break by original candidate index for determinism.
#[allow(dead_code)]
pub fn nearest_neighbors(query: &[f32], candidates: &[Vec<f32>], k: usize) -> Vec<usize> {
    let mut scored: Vec<(usize, f32)> = candidates
        .iter()
        .enumerate()
        .map(|(i, c)| (i, cosine_similarity(query, c)))
        .collect();
    scored.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    scored.into_iter().take(k).map(|(i, _)| i).collect()
}

/// Rough prompt-token estimate (chars/4, min 1 per non-empty input). Documented
/// approximation only — exact token counts require the encoder's tokenizer.
pub fn estimate_prompt_tokens(inputs: &[&str]) -> usize {
    inputs
        .iter()
        .map(|s| s.chars().count().div_ceil(4).max(1))
        .sum()
}

fn hash_feature(feature: &str) -> (usize, f32) {
    // FNV-1a over the feature bytes; low bits pick the bucket, next bit the sign.
    let mut h: u64 = 0xcbf29ce484222325;
    for b in feature.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    let bucket = (h % DEFAULT_DIMS as u64) as usize;
    // Use a separate modulus so sign is not perfectly correlated with bucket.
    let sign = if ((h >> 32) & 1) == 0 { 1.0 } else { -1.0 };
    (bucket, sign)
}

/// Lowercase word tokens; punctuation separates words.
pub fn tokenize(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(str::to_string)
        .collect()
}

/// Deterministic hashing encoder: word unigrams + character 3-grams of each
/// word, signed-hashed into `dims` buckets, then mean-pooled / normalized.
/// No weights, no GPU — useful as the always-available lane and as the
/// reference shape for the future dense-decoder pack.
#[derive(Clone, Debug)]
pub struct HashingEmbedder {
    dims: usize,
}

impl HashingEmbedder {
    pub fn new(dims: usize) -> Self {
        assert!((1..=4096).contains(&dims), "dims must be in 1..=4096");
        Self { dims }
    }

    fn features_for_word(word: &str) -> impl Iterator<Item = String> {
        // Unigram plus char 3-grams (padded so short words still contribute).
        let padded = format!("{word}##");
        let grams: Vec<String> = padded
            .chars()
            .collect::<Vec<_>>()
            .windows(3)
            .map(|w| w.iter().collect())
            .collect();
        std::iter::once(word.to_string()).chain(grams)
    }
}

impl Embedder for HashingEmbedder {
    fn dims(&self) -> usize {
        self.dims
    }

    fn encode(&self, inputs: &[&str]) -> Vec<Vec<f32>> {
        inputs.iter().map(|text| self.encode_one(text)).collect()
    }
}

impl HashingEmbedder {
    fn encode_one(&self, text: &str) -> Vec<f32> {
        // Accumulate per-feature counts first (mean pooling over features),
        // then normalize — same shape as mean_pool over token vectors.
        let mut acc = vec![0f32; self.dims];
        let mut count = 0usize;
        for word in tokenize(text) {
            for feature in Self::features_for_word(&word) {
                let (bucket, sign) = hash_feature(&feature);
                // Scale by a per-bucket constant so the modulo in hash_feature
                // (computed against DEFAULT_DIMS) maps into this embedder's dims.
                let bucket = bucket % self.dims;
                acc[bucket] += sign;
                count += 1;
            }
        }
        if count > 0 {
            for a in acc.iter_mut() {
                *a /= count as f32;
            }
        }
        l2_normalize(&mut acc);
        acc
    }
}

/// Real-encoder implementation: Qwen3-Embedding via the native Barbatos
/// forward (barbatos-core) and the loader's Qwen3 tokenizer. Encoding errors
/// (for example an input over the lane's token cap) panic with the error
/// message; the HTTP handler runs encodes in a blocking task and converts a
/// panic into a 500 `embeddings_panic`, so a bad input can never produce a
/// silently wrong vector.
pub struct Qwen3Embedder {
    encoder: barbatos_core::qwen3_embed::Qwen3Encoder,
    tokenizer: barbatos_loader::qwen3_embed::Qwen3EmbedTokenizer,
}

impl Qwen3Embedder {
    pub fn load(dir: &std::path::Path) -> anyhow::Result<Self> {
        Ok(Self {
            encoder: barbatos_core::qwen3_embed::Qwen3Encoder::load(dir)?,
            tokenizer: barbatos_loader::qwen3_embed::Qwen3EmbedTokenizer::from_dir(dir)?,
        })
    }
}

impl Embedder for Qwen3Embedder {
    fn dims(&self) -> usize {
        self.encoder.dims()
    }

    fn encode(&self, inputs: &[&str]) -> Vec<Vec<f32>> {
        inputs
            .iter()
            .map(|text| {
                let ids = self.tokenizer.encode_for_embedding(text);
                self.encoder
                    .encode_tokens(&ids)
                    .unwrap_or_else(|e| panic!("qwen3 embeddings encode failed: {e}"))
            })
            .collect()
    }
}

/// Runtime configuration for the embeddings lane.
#[derive(Clone, Debug)]
pub struct EmbeddingsConfig {
    pub enabled: bool,
    pub model_id: String,
    pub max_inputs: usize,
    /// Checkpoint directory for the real encoder, when configured.
    pub model_path: Option<std::path::PathBuf>,
}

impl Default for EmbeddingsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            model_id: DEFAULT_MODEL_ID.to_string(),
            max_inputs: DEFAULT_MAX_INPUTS,
            model_path: None,
        }
    }
}

pub const NATIVE_MODEL_ID: &str = "qwen3-embedding-4b";

impl EmbeddingsConfig {
    pub fn from_env() -> Self {
        let enabled = std::env::var("BARBATOS_EMBEDDINGS_ENABLED")
            .map(|v| {
                !matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "no" | "off"
                )
            })
            .unwrap_or(true);
        let model_path = std::env::var("BARBATOS_EMBEDDINGS_MODEL_PATH")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(std::path::PathBuf::from);
        let model_id = std::env::var("BARBATOS_EMBEDDINGS_MODEL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| {
                if model_path.is_some() {
                    NATIVE_MODEL_ID.to_string()
                } else {
                    DEFAULT_MODEL_ID.to_string()
                }
            });
        let max_inputs = std::env::var("BARBATOS_EMBEDDINGS_MAX_INPUTS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|n| *n > 0)
            .unwrap_or(DEFAULT_MAX_INPUTS);
        Self {
            enabled,
            model_id,
            max_inputs,
            model_path,
        }
    }

    pub fn dims_from_env() -> usize {
        std::env::var("BARBATOS_EMBEDDINGS_DIMS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|d| (1..=4096).contains(d))
            .unwrap_or(DEFAULT_DIMS)
    }
}

/// The auxiliary lane itself: config + embedder, shared via `Arc`.
#[derive(Clone)]
pub struct EmbeddingsLane {
    pub config: EmbeddingsConfig,
    embedder: Arc<dyn Embedder>,
}

impl EmbeddingsLane {
    pub fn from_env() -> Self {
        let config = EmbeddingsConfig::from_env();
        if let Some(dir) = &config.model_path {
            // A configured real model that fails to load is a startup error,
            // never a silent fallback to hashing vectors.
            let embedder = Qwen3Embedder::load(dir).unwrap_or_else(|e| {
                panic!(
                    "BARBATOS_EMBEDDINGS_MODEL_PATH={} failed to load: {e:#}",
                    dir.display()
                )
            });
            eprintln!(
                "embeddings: native encoder loaded from {} (model {}, {} dims)",
                dir.display(),
                config.model_id,
                embedder.dims()
            );
            return Self {
                config,
                embedder: Arc::new(embedder),
            };
        }
        let dims = EmbeddingsConfig::dims_from_env();
        Self {
            config,
            embedder: Arc::new(HashingEmbedder::new(dims)),
        }
    }

    #[allow(dead_code)]
    pub fn with_embedder(config: EmbeddingsConfig, embedder: Arc<dyn Embedder>) -> Self {
        Self { config, embedder }
    }

    pub fn dims(&self) -> usize {
        self.embedder.dims()
    }

    pub fn encode(&self, inputs: &[&str]) -> Vec<Vec<f32>> {
        self.embedder.encode(inputs)
    }
}

// ---------------------------------------------------------------------------
// HTTP request / response types (OpenAI-compatible)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
pub struct EmbeddingsRequest {
    /// Single string or batch of strings.
    pub input: serde_json::Value,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub encoding_format: Option<String>,
    #[serde(default)]
    pub dimensions: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct EmbeddingObject {
    pub object: &'static str,
    pub index: usize,
    pub embedding: Vec<f32>,
}

#[derive(Debug, Serialize)]
pub struct EmbeddingsUsage {
    pub prompt_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Debug, Serialize)]
pub struct EmbeddingsResponse {
    pub object: &'static str,
    pub data: Vec<EmbeddingObject>,
    pub model: String,
    pub usage: EmbeddingsUsage,
}

impl EmbeddingsRequest {
    /// Normalize `input` to a list of strings. Returns an error message on
    /// malformed input (non-string, nested arrays, empty strings).
    pub fn inputs(&self) -> Result<Vec<String>, String> {
        match &self.input {
            serde_json::Value::String(s) => {
                if s.trim().is_empty() {
                    Err("input must be a non-empty string".into())
                } else {
                    Ok(vec![s.clone()])
                }
            }
            serde_json::Value::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    match item {
                        serde_json::Value::String(s) if !s.trim().is_empty() => out.push(s.clone()),
                        _ => return Err("input array entries must be non-empty strings".into()),
                    }
                }
                if out.is_empty() {
                    Err("input array must not be empty".into())
                } else {
                    Ok(out)
                }
            }
            _ => Err("input must be a string or an array of strings".into()),
        }
    }
}

/// Shared `POST /v1/embeddings` handler logic for every Barbatos server
/// router (generic/Qwen4 and Glimmer). Returns the response or an
/// OpenAI-shaped error as (status, JSON body).
pub async fn handle_embeddings(
    lane: Arc<EmbeddingsLane>,
    req: EmbeddingsRequest,
) -> Result<EmbeddingsResponse, (axum::http::StatusCode, serde_json::Value)> {
    use axum::http::StatusCode;
    fn err(
        status: StatusCode,
        err_type: &'static str,
        code: &str,
        message: String,
    ) -> (StatusCode, serde_json::Value) {
        (
            status,
            serde_json::json!({"error": {"message": message, "type": err_type, "code": code}}),
        )
    }
    if !lane.config.enabled {
        return Err(err(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "embeddings_disabled",
            "embeddings lane is disabled (BARBATOS_EMBEDDINGS_ENABLED=false)".to_string(),
        ));
    }
    if let Some(fmt) = req.encoding_format.as_deref() {
        if fmt != "float" {
            return Err(err(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "unsupported_encoding_format",
                format!("encoding_format must be \"float\", got {fmt:?}"),
            ));
        }
    }
    let inputs = match req.inputs() {
        Ok(i) => i,
        Err(m) => {
            return Err(err(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_input",
                m,
            ))
        }
    };
    if inputs.len() > lane.config.max_inputs {
        return Err(err(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "too_many_inputs",
            format!(
                "{} inputs exceeds max {} per request",
                inputs.len(),
                lane.config.max_inputs
            ),
        ));
    }
    // Blocking-task encode: GPU/CPU encode work must not stall SSE streams.
    let dims = req.dimensions;
    let resp = tokio::task::spawn_blocking(move || build_response(&lane, &inputs, dims))
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                serde_json::json!({"error": {"message": e.to_string(), "type": "server_error", "code": "embeddings_panic"}}),
            )
        })?;
    match resp {
        Ok(r) => Ok(r),
        Err(m) => Err(err(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_dimensions",
            m,
        )),
    }
}

/// Serve an embeddings-only Barbatos instance: the auxiliary lane running
/// beside a generation server (its own process, its own port), exposing
/// `POST /v1/embeddings`, `/health`, and `/v1/models`. Used by
/// `barbatos serve-embeddings` so the lane can be deployed without touching
/// the production generation binary.
pub async fn serve_embeddings_only(lane: Arc<EmbeddingsLane>, bind: &str) -> anyhow::Result<()> {
    use axum::routing::{get, post};
    use axum::{Json, Router};

    async fn health() -> Json<serde_json::Value> {
        Json(serde_json::json!({"ok": true, "engine": "barbatos-embeddings"}))
    }

    eprintln!(
        "barbatos embeddings: serving model {} ({} dims)",
        lane.config.model_id,
        lane.dims()
    );
    let lane_for_models = Arc::clone(&lane);
    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/health", get(health))
        .route(
            "/v1/models",
            get(move || {
                let lane = Arc::clone(&lane_for_models);
                async move {
                    let mut data = Vec::new();
                    if lane.config.enabled {
                        data.push(serde_json::json!({
                            "id": lane.config.model_id,
                            "object": "model",
                            "owned_by": "barbatos-embeddings",
                            "embedding_dimensions": lane.dims(),
                        }));
                    }
                    Json(serde_json::json!({"object": "list", "data": data}))
                }
            }),
        )
        .route(
            "/v1/embeddings",
            post(move |Json(req): Json<EmbeddingsRequest>| {
                let lane = Arc::clone(&lane);
                async move {
                    handle_embeddings(lane, req)
                        .await
                        .map(Json)
                        .map_err(|(s, v)| (s, Json(v)))
                }
            }),
        );
    let listener = tokio::net::TcpListener::bind(bind).await?;
    eprintln!("barbatos embeddings-only server listening on {bind}");
    axum::serve(listener, app).await?;
    Ok(())
}

/// Build a response from already-encoded vectors, applying optional dimension
/// truncation (Matryoshka-style prefix cut; vectors are already normalized,
/// so truncated prefixes are re-normalized to stay unit length).
pub fn build_response(
    lane: &EmbeddingsLane,
    inputs: &[String],
    requested_dimensions: Option<usize>,
) -> Result<EmbeddingsResponse, String> {
    let refs: Vec<&str> = inputs.iter().map(String::as_str).collect();
    let mut vectors = lane.encode(&refs);
    let dims = if let Some(d) = requested_dimensions {
        if d == 0 || d > lane.dims() {
            return Err(format!("dimensions must be between 1 and {}", lane.dims()));
        }
        d
    } else {
        lane.dims()
    };
    for v in vectors.iter_mut() {
        v.truncate(dims);
        l2_normalize(v);
    }
    let prompt_tokens = estimate_prompt_tokens(&refs);
    Ok(EmbeddingsResponse {
        object: "list",
        data: vectors
            .into_iter()
            .enumerate()
            .map(|(index, embedding)| EmbeddingObject {
                object: "embedding",
                index,
                embedding,
            })
            .collect(),
        model: lane.config.model_id.clone(),
        usage: EmbeddingsUsage {
            prompt_tokens,
            total_tokens: prompt_tokens,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lane() -> EmbeddingsLane {
        EmbeddingsLane::with_embedder(
            EmbeddingsConfig::default(),
            Arc::new(HashingEmbedder::new(64)),
        )
    }

    #[test]
    fn hashing_encoder_is_deterministic_and_unit_norm() {
        let e = HashingEmbedder::new(64);
        let a = e.encode(&["the cat sat on the mat"]);
        let b = e.encode(&["the cat sat on the mat"]);
        assert_eq!(a, b);
        assert_eq!(a[0].len(), 64);
        let norm: f32 = a[0].iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "norm={norm}");
    }

    #[test]
    fn similar_texts_score_higher_than_dissimilar() {
        let e = HashingEmbedder::new(256);
        let query = e.encode(&["rust borrow checker lifetime errors"])[0].clone();
        let rust = e.encode(&["rust ownership and lifetimes in the borrow checker"])[0].clone();
        let cooking = e.encode(&["baking bread with yeast and flour"])[0].clone();
        assert!(cosine_similarity(&query, &rust) > cosine_similarity(&query, &cooking));
    }

    #[test]
    fn nearest_neighbors_retrieves_known_session_topics() {
        // Handful of "known sessions": query should find its own topic first.
        let e = HashingEmbedder::new(256);
        let corpus = [
            "debugging a kernel panic in the GPU scheduler",
            "planning a trip to Lisbon in spring",
            "fixing a borrow checker error in the Rust server",
            "recipes for sourdough starter maintenance",
        ];
        let encoded: Vec<Vec<f32>> = corpus.iter().map(|t| e.encode(&[*t])[0].clone()).collect();
        let q = e.encode(&["borrow checker error while fixing the Rust code"])[0].clone();
        assert_eq!(nearest_neighbors(&q, &encoded, 1), vec![2]);
        let q2 = e.encode(&["sourdough starter feeding schedule"])[0].clone();
        assert_eq!(nearest_neighbors(&q2, &encoded, 1), vec![3]);
    }

    #[test]
    fn mean_pool_and_normalize() {
        let pooled = mean_pool(&[vec![1.0, 0.0], vec![0.0, 1.0]], 2);
        assert!((pooled[0] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
        assert!(pooled[1] > 0.0);
        assert_eq!(mean_pool(&[], 3), vec![0.0, 0.0, 0.0]);
    }

    #[test]
    fn request_inputs_accepts_string_and_batch() {
        let one: EmbeddingsRequest =
            serde_json::from_value(json_like(r#"{"input":"hello world"}"#)).unwrap();
        assert_eq!(one.inputs().unwrap(), vec!["hello world".to_string()]);
        let batch: EmbeddingsRequest =
            serde_json::from_value(json_like(r#"{"input":["a","b c"],"model":"m"}"#)).unwrap();
        assert_eq!(
            batch.inputs().unwrap(),
            vec!["a".to_string(), "b c".to_string()]
        );
        let bad: EmbeddingsRequest = serde_json::from_value(json_like(r#"{"input":[1]}"#)).unwrap();
        assert!(bad.inputs().is_err());
        let empty: EmbeddingsRequest =
            serde_json::from_value(json_like(r#"{"input":"  "}"#)).unwrap();
        assert!(empty.inputs().is_err());
    }

    fn json_like(s: &str) -> serde_json::Value {
        serde_json::from_str(s).unwrap()
    }

    #[test]
    fn build_response_truncates_and_renormalizes() {
        let l = lane();
        let inputs = vec!["hello world".to_string()];
        let resp = build_response(&l, &inputs, Some(16)).unwrap();
        assert_eq!(resp.data[0].embedding.len(), 16);
        let norm: f32 = resp.data[0]
            .embedding
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
            .sqrt();
        assert!((norm - 1.0).abs() < 1e-4);
        assert!(build_response(&l, &inputs, Some(65)).is_err());
        assert!(build_response(&l, &inputs, Some(0)).is_err());
    }

    #[test]
    fn config_defaults_are_sane() {
        let c = EmbeddingsConfig::default();
        assert!(c.enabled && c.max_inputs == DEFAULT_MAX_INPUTS);
        assert_eq!(c.model_id, DEFAULT_MODEL_ID);
    }
}
