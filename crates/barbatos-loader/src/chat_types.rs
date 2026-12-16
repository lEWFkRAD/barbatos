//! Shared chat message, image, and template-option types for Barbatos loaders.

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    /// Images carried alongside the (flattened) text content, in content
    /// order (Phase 6 vision wiring). Empty for text-only messages, which
    /// behave exactly as before this field existed.
    #[serde(default)]
    pub images: Vec<ChatImage>,
}

/// One image carried alongside a chat message (Phase 6 vision wiring).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatImage {
    /// Raw encoded image bytes (PNG or JPEG) as delivered by the client.
    pub data: Vec<u8>,
    /// The exact legacy `[image: ...]` placeholder text this image's
    /// content segment carried before vision wiring. Backends without a
    /// vision tower substitute it back in place of the vision sentinel
    /// and drop the bytes, reproducing the pre-vision flattened content
    /// byte-for-byte.
    pub placeholder: String,
    /// Merged vision-token count for this image, filled in by the
    /// generation layer after preprocessing. Zero until computed; the
    /// Qwen4 token renderer hard-errors on a zero count for a message
    /// that carries images.
    #[serde(default)]
    pub token_count: usize,
}

/// Private-use sentinel delimiters marking an image's position inside a
/// flattened `ChatMessage::content` string (Phase 6 vision wiring). The
/// server normalizer replaces an image part's legacy placeholder with
/// `vision_image_sentinel(k)` (k = the image's index in
/// `ChatMessage::images`) whenever it could extract the image bytes, so
/// the Qwen4 token renderer can emit the real vision token span at
/// exactly that position. Renderers only scan for sentinels in messages
/// that actually carry images, and text that merely contains these
/// codepoints in an image-less message is encoded as ordinary text.
pub const VISION_SENTINEL_OPEN: char = '\u{E000}';
pub const VISION_SENTINEL_CLOSE: char = '\u{E001}';

/// The sentinel string marking image `index`'s position in flattened
/// message content (see `VISION_SENTINEL_OPEN`).
pub fn vision_image_sentinel(index: usize) -> String {
    format!("{VISION_SENTINEL_OPEN}{index}{VISION_SENTINEL_CLOSE}")
}

#[derive(Debug, Clone)]
pub struct ChatTemplateOptions {
    pub reasoning_effort: String,
    pub add_generation_prompt: bool,
    pub preserve_thinking: bool,
}

impl Default for ChatTemplateOptions {
    fn default() -> Self {
        Self {
            reasoning_effort: "high".to_string(),
            add_generation_prompt: true,
            preserve_thinking: false,
        }
    }
}
