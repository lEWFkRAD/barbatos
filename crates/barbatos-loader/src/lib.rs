//! Pluggable model-pack loader for Barbatos (BASALTMF v2 first, extensible to safetensors/future looped architectures).

pub mod basalt_mf;
mod bpe_common;
pub mod dsv41;
pub mod platform_io;
pub mod qwen4_tokenizer;
pub mod tokenizer;
pub mod traits;

pub use basalt_mf::{BasaltContainer, SectionEntry, VISION_SECTION};
pub use dsv41::{
    EngramHashParams, EngramTokenState, SlotEngramSnapshot,
};
pub use qwen4_tokenizer::{is_qwen4_thinking_disabled, Qwen4Tokenizer};
pub use tokenizer::{
    vision_image_sentinel, ChatImage, ChatMessage, ChatTemplateOptions, InklingTokenizer,
};
pub use traits::{
    DeepSeek41ModelGeometry, DenseI8TensorSpec, Dflash2Geometry, DsparkExpertStageSpec,
    DsparkNvfp4Spec, DsparkSpec, EngramTableSpec, ExpertBlobDesc, ExpertLayerSpec, IndexMode,
    LoopModelGeometry, ModelArch, ModelPack, PleTableSpec, Qwen4ModelGeometry, Qwen4Visit,
    TensorSpec, TokenizerAssets, VisionTowerSpec, Visit,
};
