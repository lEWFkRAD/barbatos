//! Pluggable model-pack loader for Kiln (BASALTMF v2 first, extensible to safetensors/future looped architectures).

pub mod basalt_mf;
pub mod tokenizer;
pub mod traits;

pub use basalt_mf::{BasaltContainer, SectionEntry};
pub use tokenizer::{ChatMessage, ChatTemplateOptions, InklingTokenizer};
pub use traits::{
    Dflash2Geometry, ExpertLayerSpec, LoopModelGeometry, ModelArch, ModelPack, TensorSpec,
    TokenizerAssets, Visit,
};
