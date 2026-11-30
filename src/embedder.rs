use std::borrow::Cow;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use candle_core::{DType, Device, Tensor};
use candle_nn::{Linear, Module, VarBuilder};
use candle_transformers::models::bert::{BertModel, Config, DTYPE};
use tokenizers::{PaddingParams, Tokenizer, TruncationParams};
use tracing::info;

use crate::error::{Result, SandError};

/// Dimension of the default model; code outside tests uses `Embedder::dimension()`.
#[cfg(test)]
pub const EMBEDDING_DIM: usize = 384;

/// Token pooling strategy for sentence embeddings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pooling {
    /// Mean of token embeddings weighted by the attention mask.
    Mean,
    /// First token (`[CLS]`) embedding, as used by BGE v1.5 and Snowflake Arctic models.
    Cls,
}

/// Supported embedding models.
///
/// Each variant carries model metadata: HF repo ID, pinned revision,
/// SHA-256 hashes for integrity verification, pooling strategy, and prefix
/// functions for asymmetric query/document embedding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EmbeddingModel {
    /// MongoDB/mdbr-leaf-ir (default: 6-layer BERT + Dense 384->768 truncated to 384-dim, query prefix)
    #[default]
    MdbrLeafIr,
    /// sentence-transformers/all-MiniLM-L6-v2 (no prefixes, 384-dim)
    AllMiniLmL6V2,
    /// intfloat/e5-small-v2 (query: "query: {text}", document: "passage: {text}", 384-dim)
    E5SmallV2,
    /// BAAI/bge-small-en-v1.5 (CLS pooling, query prefix, no doc prefix, 384-dim)
    BgeSmallEnV15,
    /// BAAI/bge-base-en-v1.5 (CLS pooling, query prefix, no doc prefix, 768-dim)
    BgeBaseEnV15,
    /// Snowflake/snowflake-arctic-embed-xs (CLS pooling, query prefix, no doc prefix, 384-dim)
    SnowflakeArcticEmbedXs,
    /// Snowflake/snowflake-arctic-embed-s (CLS pooling, query prefix, no doc prefix, 384-dim)
    SnowflakeArcticEmbedS,
}

impl EmbeddingModel {
    /// Canonical short name accepted by `SAND_EMBEDDING_MODEL` and stored in DB metadata.
    pub fn name(&self) -> &'static str {
        match self {
            Self::MdbrLeafIr => "mdbr-leaf-ir",
            Self::AllMiniLmL6V2 => "all-MiniLM-L6-v2",
            Self::E5SmallV2 => "e5-small-v2",
            Self::BgeSmallEnV15 => "bge-small-en-v1.5",
            Self::BgeBaseEnV15 => "bge-base-en-v1.5",
            Self::SnowflakeArcticEmbedXs => "snowflake-arctic-embed-xs",
            Self::SnowflakeArcticEmbedS => "snowflake-arctic-embed-s",
        }
    }

    /// Comma-separated list of supported model names for help text and error messages.
    pub const ALL_NAMES: &'static str = "mdbr-leaf-ir, all-MiniLM-L6-v2, snowflake-arctic-embed-xs, snowflake-arctic-embed-s, bge-small-en-v1.5, bge-base-en-v1.5, e5-small-v2";

    /// Embedding dimension for this model.
    pub fn embedding_dim(&self) -> usize {
        match self {
            Self::MdbrLeafIr
            | Self::AllMiniLmL6V2
            | Self::E5SmallV2
            | Self::BgeSmallEnV15
            | Self::SnowflakeArcticEmbedXs
            | Self::SnowflakeArcticEmbedS => 384,
            Self::BgeBaseEnV15 => 768,
        }
    }

    fn pooling(&self) -> Pooling {
        match self {
            Self::MdbrLeafIr | Self::AllMiniLmL6V2 | Self::E5SmallV2 => Pooling::Mean,
            Self::BgeSmallEnV15
            | Self::BgeBaseEnV15
            | Self::SnowflakeArcticEmbedXs
            | Self::SnowflakeArcticEmbedS => Pooling::Cls,
        }
    }

    /// Hugging Face model repository ID.
    pub fn model_id(&self) -> &'static str {
        match self {
            Self::MdbrLeafIr => "MongoDB/mdbr-leaf-ir",
            Self::AllMiniLmL6V2 => "sentence-transformers/all-MiniLM-L6-v2",
            Self::E5SmallV2 => "intfloat/e5-small-v2",
            Self::BgeSmallEnV15 => "BAAI/bge-small-en-v1.5",
            Self::BgeBaseEnV15 => "BAAI/bge-base-en-v1.5",
            Self::SnowflakeArcticEmbedXs => "Snowflake/snowflake-arctic-embed-xs",
            Self::SnowflakeArcticEmbedS => "Snowflake/snowflake-arctic-embed-s",
        }
    }

    /// Pinned git revision for reproducible downloads.
    pub fn revision(&self) -> &'static str {
        match self {
            Self::MdbrLeafIr => "4262131b32c3182bd06e67e92ae69d7bd66e0c5c",
            Self::AllMiniLmL6V2 => "e4ce9877abf3edfe10b0d82785e83bdcb973e22e",
            Self::E5SmallV2 => "ffb93f3bd4047442299a41ebb6fa998a38507c52",
            Self::BgeSmallEnV15 => "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
            Self::BgeBaseEnV15 => "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
            Self::SnowflakeArcticEmbedXs => "d8c86521100d3556476a063fc2342036d45c106f",
            Self::SnowflakeArcticEmbedS => "e596f507467533e48a2e17c007f0e1dacc837b33",
        }
    }

    /// Expected SHA-256 hash of `model.safetensors`.
    pub fn model_sha256(&self) -> &'static str {
        match self {
            Self::MdbrLeafIr => "82691b5531ec8323546aa2246f8a5de073aff3bd0d7d98bec0619d2e51ee1297",
            Self::AllMiniLmL6V2 => {
                "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"
            }
            Self::E5SmallV2 => "45bfa60070649aae2244fbc9d508537779b93b6f353c17b0f95ceccb1c5116c1",
            Self::BgeSmallEnV15 => {
                "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad"
            }
            Self::BgeBaseEnV15 => {
                "c7c1988aae201f80cf91a5dbbd5866409503b89dcaba877ca6dba7dd0a5167d7"
            }
            Self::SnowflakeArcticEmbedXs => {
                "ee789e0b1d6ecbbd5ce37b474af556cc1a1319cee4417d9e3b11f82e90300706"
            }
            Self::SnowflakeArcticEmbedS => {
                "0350e62666ee2403db0223fc7cef6293c951cc63d1d2e71468da9a5aea3b544a"
            }
        }
    }

    /// Expected SHA-256 hash of `2_Dense/model.safetensors`, for models whose
    /// sentence-transformers pipeline applies a Dense projection after pooling.
    pub fn dense_sha256(&self) -> Option<&'static str> {
        match self {
            Self::MdbrLeafIr => {
                Some("b3e7c0e1ef65e39a5ef1ca3bc5e4aef5feafb6e204bd161503145ed062f12c69")
            }
            _ => None,
        }
    }

    /// Expected SHA-256 hash of `tokenizer.json`.
    pub fn tokenizer_sha256(&self) -> &'static str {
        match self {
            Self::MdbrLeafIr => "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
            Self::AllMiniLmL6V2 => {
                "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"
            }
            Self::E5SmallV2 | Self::BgeSmallEnV15 | Self::BgeBaseEnV15 => {
                "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"
            }
            Self::SnowflakeArcticEmbedXs | Self::SnowflakeArcticEmbedS => {
                "91f1def9b9391fdabe028cd3f3fcc4efd34e5d1f08c3bf2de513ebb5911a1854"
            }
        }
    }

    /// Expected SHA-256 hash of `config.json`.
    pub fn config_sha256(&self) -> &'static str {
        match self {
            Self::MdbrLeafIr => "258407cfa27c7e1e502a9c312abebb4f5241bf226972ffc366287f370a3567f1",
            Self::AllMiniLmL6V2 => {
                "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41"
            }
            Self::E5SmallV2 => "5dfb0363cd0243be179c03bcaafd1542d0fbb95e8cbcf575fff3e229342adc2f",
            Self::BgeSmallEnV15 => {
                "094f8e891b932f2000c92cfc663bac4c62069f5d8af5b5278c4306aef3084750"
            }
            Self::BgeBaseEnV15 => {
                "bc00af31a4a31b74040d73370aa83b62da34c90b75eb77bfa7db039d90abd591"
            }
            Self::SnowflakeArcticEmbedXs => {
                "d7d071046ab952af96b7abad788db7ab3fc997b465e1b9914ff39707092254ec"
            }
            Self::SnowflakeArcticEmbedS => {
                "4e519aa92ec40943356032afe458c8829d70c5766b109e4a57490b82f72dcfb7"
            }
        }
    }

    /// Apply query prefix for asymmetric search.
    pub fn prefix_query<'a>(&self, text: &'a str) -> Cow<'a, str> {
        match self {
            Self::AllMiniLmL6V2 => Cow::Borrowed(text),
            Self::E5SmallV2 => Cow::Owned(format!("query: {text}")),
            Self::BgeSmallEnV15
            | Self::BgeBaseEnV15
            | Self::MdbrLeafIr
            | Self::SnowflakeArcticEmbedXs
            | Self::SnowflakeArcticEmbedS => Cow::Owned(format!(
                "Represent this sentence for searching relevant passages: {text}"
            )),
        }
    }

    /// Apply document prefix for asymmetric search.
    pub fn prefix_document<'a>(&self, text: &'a str) -> Cow<'a, str> {
        match self {
            Self::AllMiniLmL6V2
            | Self::BgeSmallEnV15
            | Self::BgeBaseEnV15
            | Self::MdbrLeafIr
            | Self::SnowflakeArcticEmbedXs
            | Self::SnowflakeArcticEmbedS => Cow::Borrowed(text),
            Self::E5SmallV2 => Cow::Owned(format!("passage: {text}")),
        }
    }

    /// Parse from env var or DB metadata value (e.g. `"mdbr-leaf-ir"`, `"all-MiniLM-L6-v2"`).
    pub fn from_env_str(s: &str) -> Option<Self> {
        match s.trim() {
            "mdbr-leaf-ir" => Some(Self::MdbrLeafIr),
            "all-MiniLM-L6-v2" | "all-minilm-l6-v2" => Some(Self::AllMiniLmL6V2),
            "e5-small-v2" => Some(Self::E5SmallV2),
            "bge-small-en-v1.5" => Some(Self::BgeSmallEnV15),
            "bge-base-en-v1.5" => Some(Self::BgeBaseEnV15),
            "snowflake-arctic-embed-xs" => Some(Self::SnowflakeArcticEmbedXs),
            "snowflake-arctic-embed-s" => Some(Self::SnowflakeArcticEmbedS),
            _ => None,
        }
    }

    /// Resolve which model to load given an optional `SAND_EMBEDDING_MODEL` env var
    /// and an optional model name recorded in an existing database's `meta` table.
    ///
    /// Priority:
    /// 1. Explicit `SAND_EMBEDDING_MODEL` environment variable (errors on unknown name)
    /// 2. Model recorded in the existing database (`db_model`) so upgrading defaults never
    ///    breaks existing databases
    /// 3. `EmbeddingModel::default()` (`mdbr-leaf-ir`) for brand-new databases
    pub fn resolve_choice(env_override: Option<&str>, db_model: Option<&str>) -> Result<Self> {
        if let Some(val) = env_override.map(str::trim).filter(|s| !s.is_empty()) {
            return Self::from_env_str(val).ok_or_else(|| {
                SandError::ModelLoading(format!(
                    "Unknown SAND_EMBEDDING_MODEL '{}'. Supported models: {}",
                    val,
                    Self::ALL_NAMES
                ))
            });
        }
        if let Some(recorded) = db_model.map(str::trim).filter(|s| !s.is_empty()) {
            return Self::from_env_str(recorded).ok_or_else(|| {
                SandError::ModelLoading(format!(
                    "Database uses unsupported embedding model '{}'. Supported models: {}",
                    recorded,
                    Self::ALL_NAMES
                ))
            });
        }
        Ok(Self::default())
    }
}

/// Embedder for converting text to L2-normalized vectors.
///
/// # Thread Safety
/// `Embedder` wraps `BertModel`, optional `Linear`, and `Tokenizer`, all of which
/// are `Send + Sync`. It is shared via `Arc<Embedder>` across the MCP server.
pub struct Embedder {
    model: BertModel,
    dense: Option<Linear>,
    tokenizer: Tokenizer,
    device: Device,
    embedding_model: EmbeddingModel,
}

impl Embedder {
    /// Create a new embedder when no existing database metadata is present.
    ///
    /// Reads `SAND_EMBEDDING_MODEL`, defaulting to `mdbr-leaf-ir`.
    pub fn new() -> Result<Self> {
        Self::for_database(None)
    }

    /// Create an embedder matching `db_model` (from `sand.db`'s `meta` table) unless
    /// `SAND_EMBEDDING_MODEL` explicitly overrides it.
    pub fn for_database(db_model: Option<&str>) -> Result<Self> {
        let env_val = std::env::var("SAND_EMBEDDING_MODEL").ok();
        let model = EmbeddingModel::resolve_choice(env_val.as_deref(), db_model)?;
        Self::with_embedding_model(model)
    }

    /// Create an embedder with a specific embedding model variant.
    pub fn with_embedding_model(embedding_model: EmbeddingModel) -> Result<Self> {
        let model_id = embedding_model.model_id();
        let revision = embedding_model.revision();
        info!("Loading embedding model: {}", model_id);

        let device = Device::Cpu;

        let config_path = resolve_verified_file(
            model_id,
            revision,
            "config.json",
            embedding_model.config_sha256(),
        )?;
        let config_bytes = std::fs::read(&config_path)
            .map_err(|e| SandError::ModelLoading(format!("Failed to read config: {}", e)))?;
        let config: Config = serde_json::from_slice(&config_bytes)
            .map_err(|e| SandError::ModelLoading(format!("Failed to parse config: {}", e)))?;

        let tokenizer_path = resolve_verified_file(
            model_id,
            revision,
            "tokenizer.json",
            embedding_model.tokenizer_sha256(),
        )?;
        let mut tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| SandError::Tokenizer(format!("Failed to load tokenizer: {}", e)))?;

        let padding = PaddingParams {
            strategy: tokenizers::PaddingStrategy::BatchLongest,
            ..Default::default()
        };
        let truncation = TruncationParams {
            max_length: 512,
            ..Default::default()
        };
        tokenizer.with_padding(Some(padding));
        tokenizer
            .with_truncation(Some(truncation))
            .map_err(|e| SandError::Tokenizer(format!("Failed to set truncation: {}", e)))?;

        // Zero-copy mmap of verified safetensors weights: avoids reading & hashing 90 MB
        // on every `sand hook recall` / CLI call once the file's SHA-256 stamp matches.
        let model_path = resolve_verified_file(
            model_id,
            revision,
            "model.safetensors",
            embedding_model.model_sha256(),
        )?;
        // SAFETY: `model_path` is an immutable content-addressed snapshot file in the local
        // model cache whose SHA-256 and `(len, mtime)` were verified just above.
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[model_path], DTYPE, &device)
                .map_err(|e| SandError::ModelLoading(format!("Failed to mmap weights: {}", e)))?
        };
        let model = BertModel::load(vb, &config)
            .map_err(|e| SandError::ModelLoading(format!("Failed to load model: {}", e)))?;

        let dense = match embedding_model.dense_sha256() {
            Some(hash) => {
                let dense_path =
                    resolve_verified_file(model_id, revision, "2_Dense/model.safetensors", hash)?;
                let bytes = std::fs::read(&dense_path).map_err(|e| {
                    SandError::ModelLoading(format!("Failed to read Dense weights: {}", e))
                })?;
                let mut tensors =
                    candle_core::safetensors::load_buffer(&bytes, &device).map_err(|e| {
                        SandError::ModelLoading(format!("Failed to load Dense weights: {}", e))
                    })?;
                let weight = tensors.remove("linear.weight").ok_or_else(|| {
                    SandError::ModelLoading("Dense weights lack linear.weight".into())
                })?;
                Some(Linear::new(weight, tensors.remove("linear.bias")))
            }
            None => None,
        };

        info!("Embedding model loaded successfully");

        Ok(Self {
            model,
            dense,
            tokenizer,
            device,
            embedding_model,
        })
    }

    /// Active model variant.
    pub fn model(&self) -> EmbeddingModel {
        self.embedding_model
    }

    /// Embed a single text (raw, no prefix applied).
    pub fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let embeddings = self.embed_batch(&[text])?;
        embeddings.into_iter().next().ok_or_else(|| {
            SandError::Embedding("embed_batch returned empty result for non-empty input".into())
        })
    }

    /// Embed multiple texts at once (raw, no prefix applied).
    pub fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        let encodings = self
            .tokenizer
            .encode_batch(texts.to_vec(), true)
            .map_err(|e| SandError::Tokenizer(format!("Tokenization failed: {}", e)))?;

        let batch_size = texts.len();
        let seq_len = encodings[0].get_ids().len();

        let mut token_ids_flat = Vec::with_capacity(batch_size * seq_len);
        let mut attention_mask_flat = Vec::with_capacity(batch_size * seq_len);
        let mut token_type_ids_flat = Vec::with_capacity(batch_size * seq_len);
        for enc in &encodings {
            token_ids_flat.extend_from_slice(enc.get_ids());
            attention_mask_flat.extend_from_slice(enc.get_attention_mask());
            token_type_ids_flat.extend_from_slice(enc.get_type_ids());
        }

        let token_ids_tensor =
            Tensor::from_vec(token_ids_flat, (batch_size, seq_len), &self.device).map_err(|e| {
                SandError::Embedding(format!("Failed to create token tensor: {}", e))
            })?;

        let attention_mask_tensor =
            Tensor::from_vec(attention_mask_flat, (batch_size, seq_len), &self.device).map_err(
                |e| SandError::Embedding(format!("Failed to create mask tensor: {}", e)),
            )?;

        let token_type_ids_tensor =
            Tensor::from_vec(token_type_ids_flat, (batch_size, seq_len), &self.device).map_err(
                |e| SandError::Embedding(format!("Failed to create type tensor: {}", e)),
            )?;

        let embeddings = self
            .model
            .forward(
                &token_ids_tensor,
                &token_type_ids_tensor,
                Some(&attention_mask_tensor),
            )
            .map_err(|e| SandError::Embedding(format!("Model forward failed: {}", e)))?;

        let pooled = match self.embedding_model.pooling() {
            Pooling::Cls => embeddings
                .narrow(1, 0, 1)
                .and_then(|t| t.squeeze(1))
                .map_err(|e| SandError::Embedding(format!("CLS pooling failed: {}", e)))?,
            Pooling::Mean => {
                let attention_mask_f32 = attention_mask_tensor
                    .to_dtype(DType::F32)
                    .map_err(|e| SandError::Embedding(format!("Mask conversion failed: {}", e)))?
                    .unsqueeze(2)
                    .map_err(|e| SandError::Embedding(format!("Unsqueeze failed: {}", e)))?;

                let masked = embeddings
                    .broadcast_mul(&attention_mask_f32)
                    .map_err(|e| SandError::Embedding(format!("Broadcast mul failed: {}", e)))?;

                let sum_embeddings = masked
                    .sum(1)
                    .map_err(|e| SandError::Embedding(format!("Sum failed: {}", e)))?;

                let sum_mask = attention_mask_f32
                    .sum(1)
                    .and_then(|t| t.clamp(1e-9, f64::INFINITY))
                    .map_err(|e| SandError::Embedding(format!("Mask sum failed: {}", e)))?;

                sum_embeddings
                    .broadcast_div(&sum_mask)
                    .map_err(|e| SandError::Embedding(format!("Division failed: {}", e)))?
            }
        };

        let projected = match &self.dense {
            Some(dense) => dense
                .forward(&pooled)
                .and_then(|t| t.narrow(1, 0, self.dimension()))
                .map_err(|e| SandError::Embedding(format!("Dense layer failed: {}", e)))?,
            None => pooled,
        };

        let final_embeddings = normalize_l2(&projected)?;

        final_embeddings
            .to_vec2()
            .map_err(|e| SandError::Embedding(format!("Tensor to vec failed: {}", e)))
    }

    /// Embed a single query text with model-specific query prefix.
    pub fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        let prefixed = self.embedding_model.prefix_query(text);
        self.embed(&prefixed)
    }

    /// Embed a single document text with model-specific document prefix.
    pub fn embed_document(&self, text: &str) -> Result<Vec<f32>> {
        let prefixed = self.embedding_model.prefix_document(text);
        self.embed(&prefixed)
    }

    /// Embed multiple document texts with model-specific document prefix.
    pub fn embed_document_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        let prefixed: Vec<Cow<'_, str>> = texts
            .iter()
            .map(|t| self.embedding_model.prefix_document(t))
            .collect();
        let refs: Vec<&str> = prefixed.iter().map(|s| s.as_ref()).collect();
        self.embed_batch(&refs)
    }

    /// Get the embedding dimension for the active model.
    pub fn dimension(&self) -> usize {
        self.embedding_model.embedding_dim()
    }
}

/// Locate a cached model file (checking existing HuggingFace cache first, then sand's cache)
/// or download it over HTTPS from Hugging Face.
///
/// The first time a file is seen (or whenever its canonical path, size, or mtime changes),
/// every byte is verified against `expected_sha256` and recorded in a `.verified` stamp so
/// subsequent CLI / `hook recall` invocations skip re-hashing ~90 MB of weights.
fn resolve_verified_file(
    model_id: &str,
    revision: &str,
    filename: &str,
    expected_sha256: &str,
) -> Result<PathBuf> {
    let repo_slug = model_id.replace('/', "--");

    if let Some(hf_path) = hf_cache_file(&repo_slug, revision, filename)
        && hf_path.is_file()
    {
        ensure_file_verified(&hf_path, expected_sha256, filename)?;
        return Ok(hf_path);
    }

    let cache_path = sand_cache_file(&repo_slug, revision, filename);
    if cache_path.is_file() {
        ensure_file_verified(&cache_path, expected_sha256, filename)?;
        return Ok(cache_path);
    }

    let endpoint = std::env::var("HF_ENDPOINT")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "https://huggingface.co".to_string());
    let url = format!(
        "{}/{}/resolve/{}/{}",
        endpoint.trim_end_matches('/'),
        model_id,
        revision,
        filename
    );
    info!("Downloading {} from {}", filename, url);

    let mut req = ureq::get(&url).header("User-Agent", concat!("sand/", env!("CARGO_PKG_VERSION")));
    if let Ok(token) = std::env::var("HF_TOKEN")
        && !token.trim().is_empty()
    {
        req = req.header("Authorization", &format!("Bearer {}", token.trim()));
    }

    let response = req.call().map_err(|e| {
        SandError::ModelLoading(format!(
            "Failed to download {} from {}: {}",
            filename, url, e
        ))
    })?;

    const MAX_MODEL_FILE_BYTES: u64 = 1024 * 1024 * 1024;
    let bytes = response
        .into_body()
        .with_config()
        .limit(MAX_MODEL_FILE_BYTES)
        .read_to_vec()
        .map_err(|e| {
            SandError::ModelLoading(format!("Failed to read response for {}: {}", filename, e))
        })?;

    verify_bytes_hash(&bytes, expected_sha256, filename)?;
    write_file_atomic(&cache_path, &bytes).map_err(|e| {
        SandError::ModelLoading(format!("Failed to write {} to cache: {}", filename, e))
    })?;
    record_verified_stamp(&cache_path, expected_sha256);
    Ok(cache_path)
}

fn ensure_file_verified(path: &Path, expected_sha256: &str, filename: &str) -> Result<()> {
    if let Some((stamp_path, expected_stamp)) = stamp_info(path, expected_sha256)
        && std::fs::read_to_string(&stamp_path)
            .ok()
            .is_some_and(|s| s == expected_stamp)
    {
        return Ok(());
    }

    let bytes = std::fs::read(path).map_err(|e| {
        SandError::ModelLoading(format!("Failed to read cached {}: {}", filename, e))
    })?;
    verify_bytes_hash(&bytes, expected_sha256, filename)?;
    record_verified_stamp(path, expected_sha256);
    Ok(())
}

fn stamp_info(path: &Path, expected_sha256: &str) -> Option<(PathBuf, String)> {
    let canonical = std::fs::canonicalize(path).ok()?;
    let meta = std::fs::metadata(&canonical).ok()?;
    let mtime = meta.modified().ok()?.duration_since(UNIX_EPOCH).ok()?;
    let stamp_dir = sand_models_dir().join(".verified");
    let stamp_path = stamp_dir.join(format!("{expected_sha256}.stamp"));
    let content = format!(
        "{}\n{}\n{}.{}\n",
        canonical.display(),
        meta.len(),
        mtime.as_secs(),
        mtime.subsec_nanos()
    );
    Some((stamp_path, content))
}

fn record_verified_stamp(path: &Path, expected_sha256: &str) {
    if let Some((stamp_path, content)) = stamp_info(path, expected_sha256) {
        let _ = write_file_atomic(&stamp_path, content.as_bytes());
    }
}

fn hf_cache_file(repo_slug: &str, revision: &str, filename: &str) -> Option<PathBuf> {
    let hub_dir = if let Ok(hf_hub_cache) = std::env::var("HF_HUB_CACHE")
        && !hf_hub_cache.is_empty()
    {
        PathBuf::from(hf_hub_cache)
    } else if let Ok(hf_home) = std::env::var("HF_HOME")
        && !hf_home.is_empty()
    {
        PathBuf::from(hf_home).join("hub")
    } else {
        dirs::cache_dir()?.join("huggingface").join("hub")
    };
    Some(
        hub_dir
            .join(format!("models--{repo_slug}"))
            .join("snapshots")
            .join(revision)
            .join(filename),
    )
}

fn sand_models_dir() -> PathBuf {
    dirs::cache_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("sand")
        .join("models")
}

fn sand_cache_file(repo_slug: &str, revision: &str, filename: &str) -> PathBuf {
    sand_models_dir()
        .join(repo_slug)
        .join(revision)
        .join(filename)
}

fn write_file_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("tmp.{}", uuid::Uuid::new_v4()));
    let res = std::fs::File::create(&tmp).and_then(|mut f| {
        f.write_all(bytes)?;
        f.sync_all()
    });
    if let Err(e) = res {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    std::fs::rename(&tmp, path)
}

/// Verify the SHA-256 hash of in-memory bytes against an expected value.
fn verify_bytes_hash(data: &[u8], expected: &str, file_label: &str) -> Result<()> {
    let hex_hash = crate::sha256_hex(data);

    if hex_hash != expected {
        return Err(SandError::ModelLoading(format!(
            "{} integrity check failed: expected SHA-256 {}, got {}",
            file_label, expected, hex_hash
        )));
    }

    Ok(())
}

/// L2 normalize a 2D tensor along dimension 1, guarding against zero-norm rows.
fn normalize_l2(tensor: &Tensor) -> Result<Tensor> {
    let norm = tensor
        .sqr()
        .map_err(|e| SandError::Embedding(format!("Sqr failed: {}", e)))?
        .sum_keepdim(1)
        .map_err(|e| SandError::Embedding(format!("Sum keepdim failed: {}", e)))?
        .sqrt()
        .and_then(|t| t.clamp(1e-12, f64::INFINITY))
        .map_err(|e| SandError::Embedding(format!("Sqrt failed: {}", e)))?;

    tensor
        .broadcast_div(&norm)
        .map_err(|e| SandError::Embedding(format!("Normalize div failed: {}", e)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_model_is_mdbr_leaf_ir() {
        assert_eq!(EmbeddingModel::default(), EmbeddingModel::MdbrLeafIr);
    }

    #[test]
    fn test_resolve_choice_auto_selects_recorded_db_model_when_env_unset() {
        // Brand-new DB with no env var -> MdbrLeafIr default
        assert_eq!(
            EmbeddingModel::resolve_choice(None, None).unwrap(),
            EmbeddingModel::MdbrLeafIr
        );
        // Existing 1.0.0 DB created with all-MiniLM-L6-v2 -> automatically uses AllMiniLmL6V2!
        assert_eq!(
            EmbeddingModel::resolve_choice(None, Some("all-MiniLM-L6-v2")).unwrap(),
            EmbeddingModel::AllMiniLmL6V2
        );
        // Explicit env var wins over DB recorded model (and DB guard checks compatibility)
        assert_eq!(
            EmbeddingModel::resolve_choice(Some("bge-small-en-v1.5"), Some("all-MiniLM-L6-v2"))
                .unwrap(),
            EmbeddingModel::BgeSmallEnV15
        );
        // Unknown env var errors clearly
        assert!(EmbeddingModel::resolve_choice(Some("typo-model"), None).is_err());
    }

    #[test]
    #[ignore] // Requires model download
    fn test_embedder() -> Result<()> {
        let embedder = Embedder::new()?;
        let embedding = embedder.embed("Hello, world!")?;
        assert_eq!(embedding.len(), EMBEDDING_DIM);

        let norm: f32 = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 0.01);
        Ok(())
    }

    #[test]
    #[ignore] // Requires model download
    fn test_all_minilm_l6_v2_embedder() -> Result<()> {
        let embedder = Embedder::with_embedding_model(EmbeddingModel::AllMiniLmL6V2)?;
        let emb = embedder.embed("Hello, world!")?;
        assert_eq!(emb.len(), EMBEDDING_DIM);
        Ok(())
    }

    #[test]
    #[ignore] // Requires model download
    fn test_e5_small_v2_embedder() -> Result<()> {
        let embedder = Embedder::with_embedding_model(EmbeddingModel::E5SmallV2)?;
        let emb = embedder.embed("test")?;
        assert_eq!(emb.len(), EMBEDDING_DIM);

        let query_emb = embedder.embed_query("What is the capital of France?")?;
        let doc_emb = embedder.embed_document("What is the capital of France?")?;
        assert_ne!(query_emb, doc_emb);
        Ok(())
    }

    #[test]
    #[ignore] // Requires model download
    fn test_bge_small_en_v15_embedder() -> Result<()> {
        let embedder = Embedder::with_embedding_model(EmbeddingModel::BgeSmallEnV15)?;
        let emb = embedder.embed("test")?;
        assert_eq!(emb.len(), EMBEDDING_DIM);

        let query_emb = embedder.embed_query("What is the capital of France?")?;
        let doc_emb = embedder.embed_document("What is the capital of France?")?;
        let raw_emb = embedder.embed("What is the capital of France?")?;
        assert_ne!(query_emb, doc_emb);
        assert_eq!(doc_emb, raw_emb);
        Ok(())
    }

    #[test]
    #[ignore] // Requires model download
    fn test_bge_base_en_v15_embedder() -> Result<()> {
        let embedder = Embedder::with_embedding_model(EmbeddingModel::BgeBaseEnV15)?;
        let emb = embedder.embed("test")?;
        assert_eq!(emb.len(), 768);
        assert_eq!(embedder.dimension(), 768);
        Ok(())
    }

    #[test]
    #[ignore] // Requires model download
    fn test_dense_truncation_matches_sentence_transformers() -> Result<()> {
        let embedder = Embedder::with_embedding_model(EmbeddingModel::MdbrLeafIr)?;
        let emb = embedder.embed_query("What database do we use?")?;
        assert_eq!(emb.len(), 384);
        for (got, want) in emb.iter().zip([-0.0131, 0.0369, -0.0369, -0.0232]) {
            assert!((got - want).abs() < 1e-3, "{got} != {want}");
        }
        Ok(())
    }

    #[test]
    #[ignore] // Requires model download
    fn test_snowflake_arctic_embed_models() -> Result<()> {
        for model in [
            EmbeddingModel::SnowflakeArcticEmbedXs,
            EmbeddingModel::SnowflakeArcticEmbedS,
        ] {
            let embedder = Embedder::with_embedding_model(model)?;
            let query_emb = embedder.embed_query("What database do we use?")?;
            let doc_emb = embedder.embed_document("We store vectors in SQLite.")?;
            assert_eq!(query_emb.len(), 384);
            assert_eq!(doc_emb.len(), 384);
            let norm: f32 = query_emb.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 0.01);
        }
        Ok(())
    }

    #[test]
    fn test_embedding_model_from_env_str() {
        assert_eq!(
            EmbeddingModel::from_env_str("e5-small-v2"),
            Some(EmbeddingModel::E5SmallV2)
        );
        assert_eq!(
            EmbeddingModel::from_env_str("bge-small-en-v1.5"),
            Some(EmbeddingModel::BgeSmallEnV15)
        );
        assert_eq!(
            EmbeddingModel::from_env_str("bge-base-en-v1.5"),
            Some(EmbeddingModel::BgeBaseEnV15)
        );
        assert_eq!(
            EmbeddingModel::from_env_str("all-MiniLM-L6-v2"),
            Some(EmbeddingModel::AllMiniLmL6V2)
        );
        assert_eq!(
            EmbeddingModel::from_env_str("mdbr-leaf-ir"),
            Some(EmbeddingModel::MdbrLeafIr)
        );
        assert_eq!(
            EmbeddingModel::from_env_str("snowflake-arctic-embed-xs"),
            Some(EmbeddingModel::SnowflakeArcticEmbedXs)
        );
        assert_eq!(
            EmbeddingModel::from_env_str("snowflake-arctic-embed-s"),
            Some(EmbeddingModel::SnowflakeArcticEmbedS)
        );
        assert_eq!(EmbeddingModel::from_env_str("unknown-model"), None);
    }

    #[test]
    fn test_embedding_model_pooling() {
        assert_eq!(EmbeddingModel::MdbrLeafIr.pooling(), Pooling::Mean);
        assert_eq!(EmbeddingModel::AllMiniLmL6V2.pooling(), Pooling::Mean);
        assert_eq!(EmbeddingModel::E5SmallV2.pooling(), Pooling::Mean);
        assert_eq!(EmbeddingModel::BgeSmallEnV15.pooling(), Pooling::Cls);
        assert_eq!(EmbeddingModel::BgeBaseEnV15.pooling(), Pooling::Cls);
        assert_eq!(
            EmbeddingModel::SnowflakeArcticEmbedXs.pooling(),
            Pooling::Cls
        );
        assert_eq!(
            EmbeddingModel::SnowflakeArcticEmbedS.pooling(),
            Pooling::Cls
        );
    }

    #[test]
    fn test_verify_bytes_hash() {
        let data = b"hello world";
        let expected = "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9";
        assert!(verify_bytes_hash(data, expected, "test").is_ok());
        let err = verify_bytes_hash(data, &"0".repeat(64), "test").unwrap_err();
        assert!(err.to_string().contains("integrity check failed"));
    }

    #[test]
    fn test_normalize_l2_zero_vector_does_not_nan() {
        let zero = Tensor::zeros((1, 4), DType::F32, &Device::Cpu).unwrap();
        let normalized = normalize_l2(&zero).unwrap();
        let vals: Vec<Vec<f32>> = normalized.to_vec2().unwrap();
        assert!(vals[0].iter().all(|v| v.is_finite() && *v == 0.0));
    }
}
