//! Triple-locked Tier-1 security gate, secret redaction, and strictly read-only
//! command / code classifiers for Barbatos's native in-loop TIR kernel.
//!
//! Security invariants:
//! - Tier 0 (`python_calc`, `calc`, `ctx_grep`, `ctx_lines`, `ctx_info`)
//!   is stateless/public and safe for remote callers.
//! - Tier 1 (`fs_inspect`, `kb_recall`, `sys_probe`, `cua_inspect`, `fork_think`, `sandbox_*`,
//!   and read-only interception of outer tools) STRICTLY requires ALL THREE locks:
//!   1. A configured local kernel token (non-empty, loaded from `0600` file or config).
//!   2. Strict loopback peer IP (`127.0.0.0/8`, `::1`, or IPv4-mapped `::ffff:127.x`)
//!      AND zero proxy/forwarding headers (`X-Forwarded-For`, `Forwarded`, `X-Real-IP`,
//!      `CF-Connecting-IP`, `True-Client-IP`, etc.).
//!   3. Constant-time HMAC-SHA256 match on `X-Basalt-Kernel-Token` via `subtle::ConstantTimeEq`.

mod auth;
mod cua;
mod path;
mod python;
mod redact;
mod terminal;

pub use auth::{
    is_forwarding_header, is_strict_loopback, AuthDecision, AuthDenyReason, TirSecurityGate,
};
pub use cua::{
    build_cua_inspect_params, is_allowed_cua_inspect_tool, CUA_INSPECT_DEFAULT_MAX_CHARS,
    CUA_INSPECT_MAX_CHARS_LIMIT, CUA_INSPECT_READONLY_TOOLS,
};
pub use path::{is_denied_sensitive_path, is_denied_sensitive_path_in_cwd};
pub use python::{
    is_readonly_execute_code, validate_python_code, TIER0_ALLOWED_MODULES, TIER1_RO_EXTRA_MODULES,
};
pub use redact::redact_secrets;
pub use terminal::{classify_readonly_terminal, classify_readonly_terminal_chain, ReadOnlyRpc};
