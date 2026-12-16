//! Pluggable model-pack loader for Barbatos (BASALTMF v2 first, extensible to safetensors/future looped architectures).

pub mod basalt_mf;
mod bpe_common;
pub mod chat_types;
pub mod platform_io;
pub mod qwen4_tokenizer;
pub mod traits;

pub use basalt_mf::{BasaltContainer, PleNvmeReader, SectionEntry, VISION_SECTION};
pub use chat_types::{vision_image_sentinel, ChatImage, ChatMessage, ChatTemplateOptions};
pub use qwen4_tokenizer::{is_qwen4_thinking_disabled, Qwen4Tokenizer};
pub use traits::{
    DenseI8TensorSpec, ExpertLayerSpec, LoopModelGeometry, ModelArch, ModelPack, PleTableSpec,
    Qwen4ModelGeometry, Qwen4Visit, TensorSpec, TokenizerAssets, VisionTowerSpec, Visit,
};
