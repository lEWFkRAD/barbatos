//! Pluggable model-pack loader for Barbatos (BASALTMF v2 first, extensible to safetensors/future looped architectures).

pub mod basalt_mf;
pub mod platform_io;
pub mod qwen4_tokenizer;
pub mod tokenizer;
pub mod traits;

pub use basalt_mf::{BasaltContainer, SectionEntry};
pub use qwen4_tokenizer::{is_qwen4_thinking_disabled, Qwen4Tokenizer};
pub use tokenizer::{ChatMessage, ChatTemplateOptions, InklingTokenizer};
pub use traits::{
    detect_mtp_geometry, DenseI8TensorSpec, Dflash2Geometry, ExpertLayerSpec, LoopModelGeometry,
    ModelArch, ModelPack, MtpGeometry, PleTableSpec, Qwen4ModelGeometry, Qwen4Visit, TensorSpec,
    TokenizerAssets, Visit,
};
