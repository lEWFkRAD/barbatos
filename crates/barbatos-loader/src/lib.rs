//! Pluggable model-pack loader for Barbatos (BASALTMF v2 first, extensible to safetensors/future looped architectures).

pub mod basalt_mf;
mod bpe_common;
mod bpe_ids;
pub mod bulk_read;
mod encode_limit;
pub mod chat_types {
    pub use crate::tokenizer::{
        vision_image_sentinel, ChatImage, ChatMessage, ChatTemplateOptions,
    };
}
pub mod dsv41;
pub mod dsv41_tokenizer;
pub mod glimmer;
pub mod glimmer_tokenizer;
pub mod platform_io;
pub mod qwen3_embed;
pub mod qwen4_tokenizer;
pub mod rowcache;
pub mod tokenizer;
pub mod traits;

pub use basalt_mf::{BasaltContainer, PleNvmeReader, SectionEntry, VISION_SECTION};
pub use dsv41::{EngramHashParams, EngramTokenState, SlotEngramSnapshot};
pub use dsv41_tokenizer::{
    dsv41_reasoning_effort_budget, DeepSeek41Tokenizer, Dsv41ParseEvent, Dsv41StreamParser,
    Dsv41TemplateOptions, Dsv41ThinkingMode,
};
pub use qwen3_embed::{
    layer_tensor, Qwen3EmbedConfig, Qwen3EmbedTokenizer, SafetensorsSet, StDtype, StTensorInfo,
    EMBED_TOKENS, FINAL_NORM, QWEN3_EOS_ID, QWEN3_PAD_ID,
};

pub use qwen4_tokenizer::{is_qwen4_thinking_disabled, Qwen4Tokenizer};
pub use rowcache::{AlignedIoBuf, DirectRowFile, NvmeRowCache, RowWindow, DEFAULT_SECTOR_BYTES};
pub use tokenizer::{
    vision_image_sentinel, ChatImage, ChatMessage, ChatTemplateOptions, InklingTokenizer,
};
pub use traits::{
    DeepSeek41ModelGeometry, DenseI8TensorSpec, Dflash2Geometry, DsparkExpertStageSpec,
    DsparkNvfp4Spec, DsparkSpec, EngramTableSpec, ExpertBlobDesc, ExpertLayerSpec, IndexMode,
    LoopModelGeometry, ModelArch, ModelPack, PleTableSpec, Qwen4ModelGeometry, Qwen4Visit,
    TensorSpec, TokenizerAssets, VisionTowerSpec, Visit,
};
