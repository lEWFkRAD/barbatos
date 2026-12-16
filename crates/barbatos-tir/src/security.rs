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

use std::collections::HashSet;
use std::net::{IpAddr, Ipv6Addr};
use std::path::Path;
use std::sync::OnceLock;

use anyhow::{bail, Context, Result};
use hmac::{Hmac, Mac};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::Sha256;
use subtle::ConstantTimeEq;

use crate::fsm::TirMode;

type HmacSha256 = Hmac<Sha256>;

/// Exact forwarding/proxy header names that immediately disqualify a request as non-local.
const FORWARDING_HEADERS: &[&str] = &[
    "forwarded",
    "via",
    "x-real-ip",
    "x-client-ip",
    "client-ip",
    "true-client-ip",
    "x-cluster-client-ip",
    "cf-connecting-ip",
    "fastly-client-ip",
    "x-originating-ip",
    "x-remote-ip",
    "x-remote-addr",
    "x-host",
    "x-proxyuser-ip",
    "wl-proxy-client-ip",
    "proxy-connection",
];

/// Forwarding/proxy header prefixes that immediately disqualify a request as non-local.
const FORWARDING_PREFIXES: &[&str] = &[
    "x-forwarded-",
    "x-original-",
    "x-envoy-",
    "x-amzn-",
    "x-azure-",
    "x-appengine-",
    "cf-",
    "tailscale-",
];

/// Exact directory names denied anywhere beneath an allowed root (case-insensitive).
const DENIED_DIR_NAMES: &[&str] = &[
    ".ssh",
    ".gnupg",
    ".aws",
    ".kube",
    ".pki",
    ".password-store",
    ".android",
    ".buzz",
    "browser-profile",
    "secrets",
    "credentials",
    "private",
    "project-backup",
    "backups",
];

/// Filename glob patterns denied everywhere (case-insensitive).
const DENIED_FILE_GLOBS: &[&str] = &[
    ".env",
    ".env.*",
    "*.env",
    "*.env.*",
    "*secret*",
    "*credential*",
    "*password*",
    "*passwd*",
    "*apikey*",
    "*api_key*",
    ".*token*",
    "*_token",
    "*_token.*",
    "*token.txt",
    "*token.json",
    "*.token",
    "auth.json",
    "auth.json.*",
    "*.key",
    "*.pem",
    "*.p12",
    "*.pfx",
    "*.jks",
    "*.kdbx",
    "id_rsa*",
    "id_ed25519*",
    "id_ecdsa*",
    "id_dsa*",
    "authorized_keys*",
    "known_hosts*",
    ".netrc",
    ".npmrc",
    ".pypirc",
    ".pgpass",
    ".bash_history",
    ".zsh_history",
    ".sh_history",
    ".git-credentials",
    ".claude.json*",
    "*-rk.txt",
    "*-key.txt",
    ".fleet-key-*",
    "forge_token",
    "config.yaml*",
];

/// Allowlisted pure-stdlib modules for Tier-0 `python_calc`.
pub const TIER0_ALLOWED_MODULES: &[&str] = &[
    "bisect",
    "calendar",
    "cmath",
    "collections",
    "copy",
    "csv",
    "dataclasses",
    "datetime",
    "decimal",
    "enum",
    "fractions",
    "functools",
    "heapq",
    "itertools",
    "json",
    "math",
    "random",
    "re",
    "statistics",
    "string",
    "typing",
];

/// Extra stdlib modules permitted ONLY in authenticated Tier-1 read-only `execute_code`.
pub const TIER1_RO_EXTRA_MODULES: &[&str] = &[
    "base64",
    "difflib",
    "fnmatch",
    "hashlib",
    "pathlib",
    "pprint",
    "textwrap",
    "time",
    "tomllib",
];

/// Blocked Python builtin/global names in sandboxed code.
const BLOCKED_PYTHON_NAMES: &[&str] = &[
    "FileIO",
    "__import__",
    "breakpoint",
    "compile",
    "delattr",
    "dir",
    "eval",
    "exec",
    "getattr",
    "globals",
    "help",
    "input",
    "locals",
    "memoryview",
    "object",
    "open_code",
    "setattr",
    "super",
    "vars",
];

/// Mutating Python attribute/method names that immediately disqualify read-only `execute_code`.
const MUTATING_PYTHON_ATTRS: &[&str] = &[
    "write_text",
    "write_bytes",
    "write",
    "writelines",
    "truncate",
    "unlink",
    "rmdir",
    "mkdir",
    "rename",
    "replace",
    "chmod",
    "chown",
    "touch",
    "symlink_to",
    "hardlink_to",
    "rmtree",
    "system",
    "popen",
    "remove",
    "makedirs",
];

/// Forbidden `find` flags that mutate or execute commands.
const FORBIDDEN_FIND_FLAGS: &[&str] = &[
    "-exec", "-execdir", "-ok", "-okdir", "-delete", "-fls", "-fprint", "-fprint0", "-fprintf",
];

/// Forbidden `grep` / `rg` flags that execute preprocessors or read arbitrary pattern files.
const FORBIDDEN_GREP_FLAGS: &[&str] = &["--pre", "--pre-glob", "-f", "--file"];

/// Reason a Tier-1 authorization request was denied.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AuthDenyReason {
    Tier1Disabled,
    MissingPeerIp,
    NonLoopbackPeer,
    ForwardingHeaderPresent,
    InvalidHostHeader,
    BrowserOriginPresent,
    MissingToken,
    InvalidToken,
}

impl AuthDenyReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Tier1Disabled => "tier1-disabled",
            Self::MissingPeerIp => "non-local:no-peer",
            Self::NonLoopbackPeer => "non-local:peer",
            Self::ForwardingHeaderPresent => "non-local:forwarded",
            Self::InvalidHostHeader => "non-local:host",
            Self::BrowserOriginPresent => "non-local:origin",
            Self::MissingToken => "missing-token",
            Self::InvalidToken => "bad-token",
        }
    }
}

/// Outcome of `TirSecurityGate::authorize`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AuthDecision {
    Authorized {
        requested_mode: Option<TirMode>,
        cwd: Option<String>,
        kv_rollback: bool,
        scope: String,
    },
    Denied {
        reason: AuthDenyReason,
    },
}

impl AuthDecision {
    pub fn is_authorized(&self) -> bool {
        matches!(self, Self::Authorized { .. })
    }

    pub fn reason(&self) -> &'static str {
        match self {
            Self::Authorized { .. } => "ok",
            Self::Denied { reason } => reason.as_str(),
        }
    }
}

/// Triple-locked security gate guarding Tier-1 host-local TIR capabilities.
#[derive(Clone)]
pub struct TirSecurityGate {
    expected_token: Option<String>,
    hmac_key: [u8; 32],
}

impl std::fmt::Debug for TirSecurityGate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TirSecurityGate")
            .field("configured", &self.expected_token.is_some())
            .finish()
    }
}

fn process_hmac_key() -> [u8; 32] {
    static KEY: OnceLock<[u8; 32]> = OnceLock::new();
    *KEY.get_or_init(|| {
        let mut key = [0u8; 32];
        #[cfg(unix)]
        {
            use std::io::Read;
            if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
                if f.read_exact(&mut key).is_ok() {
                    return key;
                }
            }
        }
        // Fallback if /dev/urandom is unavailable: mix OS-seeded RandomState + PID + timestamp via SHA-256.
        use sha2::Digest;
        use std::collections::hash_map::RandomState;
        use std::hash::{BuildHasher, Hasher};
        let mut hasher = Sha256::new();
        for i in 0u64..4 {
            let rs = RandomState::new();
            let mut h = rs.build_hasher();
            h.write_u64(i);
            hasher.update(h.finish().to_le_bytes());
        }
        hasher.update(std::process::id().to_le_bytes());
        if let Ok(d) = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
            hasher.update(d.as_nanos().to_le_bytes());
        }
        let digest = hasher.finalize();
        key.copy_from_slice(&digest);
        key
    })
}

impl TirSecurityGate {
    /// Create a gate with Tier 1 disabled (all Tier-1 requests will be denied).
    pub fn disabled() -> Self {
        Self {
            expected_token: None,
            hmac_key: process_hmac_key(),
        }
    }

    /// Create a gate from an in-memory kernel token string.
    /// Empty or whitespace-only tokens disable Tier 1.
    pub fn from_token(token: impl Into<String>) -> Self {
        let trimmed = token.into().trim().to_string();
        if trimmed.is_empty() {
            Self::disabled()
        } else {
            Self {
                expected_token: Some(trimmed),
                hmac_key: process_hmac_key(),
            }
        }
    }

    /// Load a kernel token from a file on disk.
    /// Logs a warning on Unix if permissions are broader than `0600` (group/other bits set).
    pub fn from_token_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let meta = std::fs::metadata(path)
                .with_context(|| format!("failed to stat kernel token file {}", path.display()))?;
            let mode = meta.permissions().mode() & 0o777;
            if mode & 0o077 != 0 {
                tracing::warn!(
                    path = %path.display(),
                    mode = format_args!("{mode:04o}"),
                    "TIR kernel token file permissions are broader than 0600; run `chmod 0600`"
                );
            }
        }
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read kernel token file {}", path.display()))?;
        let first_line = raw
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .unwrap_or("");
        if first_line.is_empty() {
            bail!("kernel token file {} contains no token", path.display());
        }
        Ok(Self::from_token(first_line))
    }

    /// Whether Lock 1 (a configured non-empty kernel token) is satisfied.
    pub fn is_configured(&self) -> bool {
        self.expected_token.is_some()
    }

    /// Enforce all three Tier-1 locks:
    /// 1. Configured non-empty kernel token.
    /// 2. Strict loopback peer IP (`127.0.0.0/8`, `::1`, or `::ffff:127.x`) AND zero proxy/forwarding headers.
    /// 3. Constant-time HMAC-SHA256 comparison of `X-Basalt-Kernel-Token` via `subtle::ConstantTimeEq`.
    pub fn authorize<I, K, V>(&self, peer_ip: Option<IpAddr>, headers: I) -> AuthDecision
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<str>,
        V: AsRef<str>,
    {
        // Lock 1: configured kernel token
        let Some(expected) = self.expected_token.as_deref() else {
            return AuthDecision::Denied {
                reason: AuthDenyReason::Tier1Disabled,
            };
        };

        // Lock 2a: strict loopback peer IP
        let Some(ip) = peer_ip else {
            return AuthDecision::Denied {
                reason: AuthDenyReason::MissingPeerIp,
            };
        };
        if !is_strict_loopback(ip) {
            return AuthDecision::Denied {
                reason: AuthDenyReason::NonLoopbackPeer,
            };
        }

        // Scan headers once: enforce Lock 2b (zero forwarding/proxy/origin headers, loopback Host if present)
        // and extract X-Basalt-* headers.
        let mut given_token: Option<String> = None;
        let mut requested_mode: Option<TirMode> = None;
        let mut cwd: Option<String> = None;
        let mut cwd_rejected = false;
        let mut kv_rollback = true;
        let mut scope = "default".to_string();
        let mut host_headers: Vec<String> = Vec::new();

        for (raw_k, raw_v) in headers {
            let key_raw = raw_k.as_ref().trim();
            let val = raw_v.as_ref().trim();
            let norm = key_raw.to_ascii_lowercase().replace('_', "-");

            // Reject any proxy/forwarding header immediately (even if value is empty or spoofed loopback)
            if is_forwarding_header(&norm) {
                return AuthDecision::Denied {
                    reason: AuthDenyReason::ForwardingHeaderPresent,
                };
            }

            if norm == "origin" {
                return AuthDecision::Denied {
                    reason: AuthDenyReason::BrowserOriginPresent,
                };
            }
            if norm == "sec-fetch-site" && !val.eq_ignore_ascii_case("none") {
                return AuthDecision::Denied {
                    reason: AuthDenyReason::BrowserOriginPresent,
                };
            }
            if norm == "host" {
                host_headers.push(val.to_string());
            } else if norm == "x-basalt-kernel-token" {
                // Reject duplicate X-Basalt-Kernel-Token headers to prevent header-smuggling ambiguity.
                if given_token.is_some() {
                    return AuthDecision::Denied {
                        reason: AuthDenyReason::InvalidToken,
                    };
                }
                given_token = Some(val.to_string());
            } else if norm == "x-basalt-tir" {
                requested_mode = TirMode::parse_str(val);
            } else if norm == "x-basalt-cwd" && !val.is_empty() {
                if val.contains('\0') || is_denied_sensitive_path(val) {
                    tracing::warn!("rejected invalid or sensitive X-Basalt-Cwd header");
                    cwd_rejected = true;
                    cwd = None;
                } else if !cwd_rejected {
                    cwd = Some(val.to_string());
                }
            } else if norm == "x-basalt-kv-rollback" {
                if matches!(
                    val.to_ascii_lowercase().as_str(),
                    "0" | "false" | "off" | "no"
                ) {
                    kv_rollback = false;
                }
            } else if norm == "x-basalt-scope" && !val.is_empty() {
                scope = val.to_ascii_lowercase();
            }
        }

        // If Host header(s) were supplied, require exactly one loopback Host (blocks DNS rebinding).
        if !host_headers.is_empty()
            && (host_headers.len() != 1 || !is_loopback_host(&host_headers[0]))
        {
            return AuthDecision::Denied {
                reason: AuthDenyReason::InvalidHostHeader,
            };
        }

        // Lock 3: constant-time HMAC-SHA256 match on X-Basalt-Kernel-Token
        let Some(given) = given_token.as_deref().filter(|s| !s.is_empty()) else {
            return AuthDecision::Denied {
                reason: AuthDenyReason::MissingToken,
            };
        };

        if !self.constant_time_token_eq(given, expected) {
            return AuthDecision::Denied {
                reason: AuthDenyReason::InvalidToken,
            };
        }

        AuthDecision::Authorized {
            requested_mode,
            cwd,
            kv_rollback,
            scope,
        }
    }

    /// Constant-time HMAC-SHA256 token verification via `subtle::ConstantTimeEq`.
    /// Hashing both inputs under the gate HMAC key avoids leaking token length as well as contents.
    pub fn constant_time_token_eq(&self, given: &str, expected: &str) -> bool {
        let mut mac_given =
            HmacSha256::new_from_slice(&self.hmac_key).expect("HMAC accepts any key length");
        mac_given.update(given.as_bytes());
        let tag_given = mac_given.finalize().into_bytes();

        let mut mac_expected =
            HmacSha256::new_from_slice(&self.hmac_key).expect("HMAC accepts any key length");
        mac_expected.update(expected.as_bytes());
        let tag_expected = mac_expected.finalize().into_bytes();

        // Both tags are fixed 32-byte digests; compare in constant time with subtle::ConstantTimeEq.
        bool::from(tag_given.as_slice().ct_eq(tag_expected.as_slice()))
    }
}

/// Returns true ONLY for loopback IPv4 (`127.0.0.0/8`), IPv6 (`::1`), or IPv4-mapped loopback (`::ffff:127.x`).
pub fn is_strict_loopback(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_loopback(),
        IpAddr::V6(v6) => {
            if v6.is_loopback() {
                return true;
            }
            if let Some(v4) = v6.to_ipv4_mapped() {
                return v4.is_loopback();
            }
            false
        }
    }
}

/// Returns true if a normalized lowercase header name (with `_` replaced by `-`) is a proxy/forwarding header.
pub fn is_forwarding_header(normalized_name: &str) -> bool {
    FORWARDING_HEADERS.contains(&normalized_name)
        || FORWARDING_PREFIXES
            .iter()
            .any(|p| normalized_name.starts_with(p))
}

fn is_loopback_host(raw: &str) -> bool {
    let v = raw.trim().to_ascii_lowercase();
    if v.is_empty() {
        return false;
    }
    let host = if let Some(rest) = v.strip_prefix('[') {
        match rest.split_once(']') {
            Some((addr, after)) => {
                if !after.is_empty() {
                    match after.strip_prefix(':') {
                        Some(port) if !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) => {}
                        _ => return false,
                    }
                }
                addr
            }
            None => return false,
        }
    } else if v.matches(':').count() == 1 {
        let (h, port) = v.split_once(':').unwrap();
        if port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        h
    } else {
        v.as_str()
    };

    let host = host.trim_end_matches('.');
    if host == "localhost" {
        return true;
    }
    if let Ok(ip) = host.parse::<IpAddr>() {
        return is_strict_loopback(ip);
    }
    if let Ok(v6) = host.parse::<Ipv6Addr>() {
        return is_strict_loopback(IpAddr::V6(v6));
    }
    false
}

// ---------------------------------------------------------------------------
// Secret redaction
// ---------------------------------------------------------------------------

struct SecretRegexes {
    full_replace: Vec<Regex>,
    url_creds_replace: Regex,
    bearer_replace: Regex,
    kv_replace: Regex,
}

fn secret_regexes() -> &'static SecretRegexes {
    static REGEXES: OnceLock<SecretRegexes> = OnceLock::new();
    REGEXES.get_or_init(|| SecretRegexes {
        full_replace: vec![
            Regex::new(r"(?s)-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----").unwrap(),
            Regex::new(r"(?s)-----BEGIN PGP PRIVATE KEY BLOCK-----.*?-----END PGP PRIVATE KEY BLOCK-----").unwrap(),
            Regex::new(r"\bsk-[A-Za-z0-9_-]{16,}\b").unwrap(),
            Regex::new(r"\brk_(?:live|test)_[A-Za-z0-9]{16,}\b").unwrap(),
            Regex::new(r"\bpk_(?:live|test)_[A-Za-z0-9]{16,}\b").unwrap(),
            Regex::new(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b").unwrap(),
            Regex::new(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b").unwrap(),
            Regex::new(r"\bAKIA[0-9A-Z]{16}\b").unwrap(),
            Regex::new(r"\bhf_[A-Za-z0-9]{20,}\b").unwrap(),
            Regex::new(r"\bAIza[0-9A-Za-z_-]{30,}\b").unwrap(),
            Regex::new(r"\bxox[baprs]-[0-9A-Za-z-]{16,}\b").unwrap(),
            Regex::new(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b").unwrap(),
        ],
        url_creds_replace: Regex::new(r"(https?://)[^:\s/@]+:[^@\s/]+@").unwrap(),
        bearer_replace: Regex::new(r"(?i)\b(Bearer)\s+([A-Za-z0-9_\-./+=]{12,})").unwrap(),
        kv_replace: Regex::new(
            r#"(?i)(['"]?)([A-Za-z0-9_-]*(?:api[_-]?key|secret[_-]?key|auth[_-]?key|private[_-]?key|access[_-]?key|secret|token|password|passwd))\b(['"]?)\s*([:=])\s*['"]?([A-Za-z0-9_\-./+=]{12,})['"]?"#,
        )
        .unwrap(),
    })
}

/// Scrub secret-looking tokens, private keys, and credential assignments from tool output text.
pub fn redact_secrets(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let rx = secret_regexes();
    let mut out = text.to_string();
    for pat in &rx.full_replace {
        out = pat.replace_all(&out, "[REDACTED_SECRET]").into_owned();
    }
    out = rx
        .url_creds_replace
        .replace_all(&out, "$1[REDACTED_SECRET]@")
        .into_owned();
    out = rx
        .bearer_replace
        .replace_all(&out, "$1 [REDACTED]")
        .into_owned();
    rx.kv_replace
        .replace_all(&out, "$1$2$3=[REDACTED]")
        .into_owned()
}

// ---------------------------------------------------------------------------
// Path sensitivity defense-in-depth
// ---------------------------------------------------------------------------

fn glob_match_ci(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.to_ascii_lowercase().chars().collect();
    let t: Vec<char> = text.to_ascii_lowercase().chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_p, mut star_t) = (None, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_p = Some(pi);
            pi += 1;
            star_t = ti;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn check_path_components(p: &Path) -> bool {
    let comps: Vec<String> = p
        .components()
        .filter_map(|c| match c {
            std::path::Component::Normal(s) => Some(s.to_string_lossy().to_ascii_lowercase()),
            _ => None,
        })
        .collect();
    for seg in &comps {
        if DENIED_DIR_NAMES.contains(&seg.as_str()) {
            return true;
        }
    }
    // Block specific sensitive multi-segment system/tool paths:
    // /etc/shadow, /etc/gshadow, /etc/master.passwd, /proc/*/environ, .docker/config.json
    for pair in comps.windows(2) {
        if (pair[0] == "etc"
            && matches!(pair[1].as_str(), "shadow" | "gshadow" | "master.passwd"))
            || (pair[0] == ".docker" && pair[1] == "config.json")
        {
            return true;
        }
    }
    if comps.first().map(String::as_str) == Some("proc")
        && comps.last().map(String::as_str) == Some("environ")
    {
        return true;
    }
    if let Some(leaf) = comps.last() {
        for pat in DENIED_FILE_GLOBS {
            if glob_match_ci(pat, leaf) {
                return true;
            }
        }
    }
    false
}

/// Returns true if a path references a sensitive directory or secret filename pattern.
/// Performs best-effort canonicalization on existing paths (and existing parents) to block symlink escapes.
pub fn is_denied_sensitive_path(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return true;
    }
    let raw_path = Path::new(trimmed);
    if check_path_components(raw_path) {
        return true;
    }

    // Best-effort tilde expansion for canonicalization checks
    let expanded = if let Some(rest) = trimmed.strip_prefix("~/") {
        if let Some(home) = std::env::var_os("HOME") {
            std::path::PathBuf::from(home).join(rest)
        } else {
            raw_path.to_path_buf()
        }
    } else if trimmed == "~" {
        if let Some(home) = std::env::var_os("HOME") {
            std::path::PathBuf::from(home)
        } else {
            raw_path.to_path_buf()
        }
    } else {
        raw_path.to_path_buf()
    };

    if check_path_components(&expanded) {
        return true;
    }

    // Best-effort symlink resolution when path exists (or when parent dir exists)
    if let Ok(canon) = std::fs::canonicalize(&expanded) {
        if check_path_components(&canon) {
            return true;
        }
    } else if let (Some(parent), Some(leaf)) = (expanded.parent(), expanded.file_name()) {
        if !parent.as_os_str().is_empty() {
            if let Ok(canon_parent) = std::fs::canonicalize(parent) {
                if check_path_components(&canon_parent.join(leaf)) {
                    return true;
                }
            }
        }
    }

    false
}

/// Returns true if `raw` (or `cwd.join(raw)` for relative paths) references a sensitive path.
pub fn is_denied_sensitive_path_in_cwd(raw: &str, cwd: Option<&str>) -> bool {
    if is_denied_sensitive_path(raw) {
        return true;
    }
    if let Some(base) = cwd {
        let base_trimmed = base.trim();
        if !base_trimmed.is_empty() {
            if is_denied_sensitive_path(base_trimmed) {
                return true;
            }
            let p = Path::new(raw.trim());
            if !p.is_absolute() {
                let joined = Path::new(base_trimmed).join(p);
                if is_denied_sensitive_path(&joined.to_string_lossy()) {
                    return true;
                }
            }
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Read-only terminal classifier (matches tir_policy.py)
// ---------------------------------------------------------------------------

/// Structured worker RPC produced when a `terminal` command is provably read-only.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReadOnlyRpc {
    pub method: String,
    pub params: Value,
}

// ---------------------------------------------------------------------------
// Read-only CUA inspection allowlist (matches tir_policy.py / tir_worker.py)
// ---------------------------------------------------------------------------

/// Strictly read-only CUA inspection tools permitted through the `cua_inspect`
/// Tier-1 TIR syscall. Mirrors `TirWorker.ALLOWED_CUA_READ_TOOLS` in
/// `kernel/serve/tir_worker.py`; any mutating or unknown CUA tool is refused.
pub const CUA_INSPECT_READONLY_TOOLS: &[&str] = &[
    "get_screen_size",
    "list_windows",
    "list_apps",
    "get_window_state",
    "get_cursor_position",
    "verify_state",
    "parse_visual_regions",
];

/// Default output character budget for `cua_inspect` when `max_chars` is omitted/invalid.
pub const CUA_INSPECT_DEFAULT_MAX_CHARS: usize = 8000;

/// Hard upper bound on caller-supplied `cua_inspect.max_chars`.
pub const CUA_INSPECT_MAX_CHARS_LIMIT: usize = 64_000;

/// Returns true iff `tool` is an allowlisted strictly read-only CUA inspection tool.
pub fn is_allowed_cua_inspect_tool(tool: &str) -> bool {
    CUA_INSPECT_READONLY_TOOLS.contains(&tool)
}

/// Parse and sanitize `cua_inspect` arguments into the worker RPC payload shape:
/// `{ "tool": <allowlisted read-only tool>, "args": <JSON object>, "max_chars": <clamped int> }`.
///
/// Unknown keys are dropped; empty or non-allowlisted `tool`, and non-object `args`,
/// are rejected so a caller can never smuggle a mutating CUA action into the worker.
pub fn build_cua_inspect_params(params: &Value) -> std::result::Result<Value, String> {
    let tool = params
        .get("tool")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    if tool.is_empty() {
        return Err(format!(
            "cua_inspect requires a non-empty 'tool' (allowed: {})",
            CUA_INSPECT_READONLY_TOOLS.join(", ")
        ));
    }
    if !is_allowed_cua_inspect_tool(tool) {
        return Err(format!(
            "cua_inspect tool '{tool}' is not an allowlisted read-only CUA tool (allowed: {})",
            CUA_INSPECT_READONLY_TOOLS.join(", ")
        ));
    }
    let args = match params.get("args") {
        None | Some(Value::Null) => json!({}),
        Some(Value::Object(obj)) => Value::Object(obj.clone()),
        Some(_) => return Err("cua_inspect 'args' must be a JSON object".to_string()),
    };
    let max_chars = params
        .get("max_chars")
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .filter(|n| *n > 0)
        .unwrap_or(CUA_INSPECT_DEFAULT_MAX_CHARS)
        .min(CUA_INSPECT_MAX_CHARS_LIMIT);
    Ok(json!({
        "tool": tool,
        "args": args,
        "max_chars": max_chars,
    }))
}

/// Quote-aware shell metacharacter check for strictly read-only single commands.
///
/// Rejects:
/// - Any newline (`\n`, `\r`) anywhere.
/// - Any backtick (`` ` ``) or parameter/command expansion (`$(`, `${`) outside single quotes.
/// - Any unquoted shell control/redirect operator (`;`, `&`, `>`, `<`, `||`) outside quotes.
///
/// Allows `<`, `>`, `&`, `;`, `||` *inside* single or double quotes so read-only `rg`/`grep`
/// searches for Rust signatures (`-> Result<T>`, `&mut`), HTML/JSX (`<div`), or C/JS statements
/// (`;`, `&&`) are not falsely rejected (and `tir_worker` executes argv directly without a shell).
/// Quote-aware shell token stream and splitter shared by the read-only classifier.
/// Quote-aware shell token stream shared by the read-only classifier.
/// Quote-aware shell token stream shared by the read-only classifier.
struct ShellTokenStream<'a> {
    cmd: &'a str,
}

impl<'a> ShellTokenStream<'a> {
    fn new(cmd: &'a str) -> Self { Self { cmd } }

    /// True on top-level shell metacharacters, newlines, command substitution,
    /// or unbalanced quotes/escapes.
    fn has_meta(&self) -> bool {
        let bytes = self.cmd.as_bytes();
        let (mut sq, mut dq, mut esc) = (false, false, false);
        let mut i = 0;
        while i < bytes.len() {
            let b = bytes[i];
            if b == b'\n' || b == b'\r' { return true; }
            if esc { esc = false; }
            else if b == b'\\' && !sq { esc = true; }
            else if b == b'\'' && !dq { sq = !sq; }
            else if b == b'"' && !sq { dq = !dq; }
            else if !sq && (b == b'`' || (b == b'$' && matches!(bytes.get(i + 1), Some(b'(' | b'{')))) {
                return true;
            } else if !sq && !dq
                && (matches!(b, b';' | b'&' | b'>' | b'<')
                    || (b == b'|' && bytes.get(i + 1) == Some(&b'|')))
            {
                return true;
            }
            i += 1;
        }
        sq || dq || esc
    }

    /// Split on top-level `|`, preserving quotes for tokenization.
    fn split_pipe(&self) -> Option<Vec<String>> {
        let mut parts = Vec::new();
        let mut buf = String::new();
        let (mut sq, mut dq, mut esc) = (false, false, false);
        for ch in self.cmd.chars() {
            if esc { buf.push(ch); esc = false; }
            else if ch == '\\' && !sq { buf.push(ch); esc = true; }
            else if ch == '\'' && !dq { sq = !sq; buf.push(ch); }
            else if ch == '"' && !sq { dq = !dq; buf.push(ch); }
            else if ch == '|' && !sq && !dq { parts.push(std::mem::take(&mut buf)); }
            else { buf.push(ch); }
        }
        if sq || dq || esc { return None; }
        parts.push(buf);
        Some(parts)
    }

    /// Split a chain on top-level `;` / `&&`; rejects `||`, background `&`,
    /// expansions, newlines, unbalanced quotes and >8 segments.
    fn split_chain(&self) -> Option<Vec<String>> {
        let bytes = self.cmd.as_bytes();
        let (mut parts, mut buf) = (Vec::new(), String::new());
        let (mut sq, mut dq, mut esc) = (false, false, false);
        let mut i = 0;
        while i < bytes.len() {
            let b = bytes[i];
            if b == b'\n' || b == b'\r' { return None; }
            if esc {
                let c = self.cmd[i..].chars().next()?;
                buf.push(c); esc = false; i += c.len_utf8(); continue;
            }
            if b == b'\\' && !sq { buf.push('\\'); esc = true; i += 1; continue; }
            if b == b'\'' && !dq { sq = !sq; buf.push('\''); i += 1; continue; }
            if b == b'"' && !sq { dq = !dq; buf.push('"'); i += 1; continue; }
            if !sq && (b == b'`' || (b == b'$' && matches!(bytes.get(i + 1), Some(b'(' | b'{')))) {
                return None;
            }
            if !sq && !dq && (b == b';' || b == b'&') {
                if b == b'&' && bytes.get(i + 1) == Some(&b'&') {
                    i += 2;
                    let seg = std::mem::take(&mut buf).trim().to_string();
                    if seg.is_empty() { return None; }
                    parts.push(seg);
                    if parts.len() > 8 { return None; }
                    continue;
                }
                if b == b'&' {
                    let stderr_dup = i >= 2 && bytes[i - 2] == b'2' && bytes[i - 1] == b'>'
                        && bytes.get(i + 1) == Some(&b'1');
                    if !stderr_dup { return None; }
                } else {
                    i += 1;
                    let seg = std::mem::take(&mut buf).trim().to_string();
                    if !seg.is_empty() {
                        parts.push(seg);
                        if parts.len() > 8 { return None; }
                    }
                    continue;
                }
            }
            if !sq && !dq && b == b'|' && bytes.get(i + 1) == Some(&b'|') { return None; }
            let c = self.cmd[i..].chars().next()?;
            buf.push(c); i += c.len_utf8();
        }
        if sq || dq || esc { return None; }
        let tail = buf.trim().to_string();
        if !tail.is_empty() { parts.push(tail); }
        (!parts.is_empty() && parts.len() <= 8).then_some(parts)
    }

    /// Split shell words with quotes/escapes removed.
    fn tokens(&self) -> Option<Vec<String>> {
        let (mut tokens, mut cur) = (Vec::new(), String::new());
        let (mut in_tok, mut sq, mut dq, mut esc) = (false, false, false, false);
        for ch in self.cmd.chars() {
            if esc { cur.push(ch); in_tok = true; esc = false; }
            else if ch == '\\' && !sq { esc = true; in_tok = true; }
            else if ch == '\'' && !dq { sq = !sq; in_tok = true; }
            else if ch == '"' && !sq { dq = !dq; in_tok = true; }
            else if ch.is_ascii_whitespace() && !sq && !dq {
                if in_tok { tokens.push(std::mem::take(&mut cur)); in_tok = false; }
            } else { cur.push(ch); in_tok = true; }
        }
        if sq || dq || esc { return None; }
        if in_tok { tokens.push(cur); }
        Some(tokens)
    }

    /// Remove harmless stderr-only redirections (`2>/dev/null`, `2>&1`) outside quotes.
    fn strip_safe_stderr(&self) -> Option<String> {
        let cmd = self.cmd;
        let mut out = String::with_capacity(cmd.len());
        let (mut sq, mut dq, mut esc) = (false, false, false);
        let bytes = cmd.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let ch = bytes[i] as char;
            if esc { out.push(ch); esc = false; i += 1; continue; }
            if ch == '\\' && !sq { out.push(ch); esc = true; i += 1; continue; }
            if ch == '\'' && !dq { sq = !sq; out.push(ch); i += 1; continue; }
            if ch == '"' && !sq { dq = !dq; out.push(ch); i += 1; continue; }
            if !sq && !dq && (i == 0 || bytes[i - 1].is_ascii_whitespace()) {
                let rem = &cmd[i..];
                let mlen = ["2>/dev/null", "2>&1"].into_iter().find_map(|m| {
                    let tail = rem.strip_prefix(m)?;
                    matches!(tail.as_bytes().first().copied(), None | Some(b' ' | b'\t' | b'|'))
                        .then_some(m.len())
                });
                if let Some(n) = mlen { i += n; continue; }
            }
            let c = cmd[i..].chars().next()?;
            out.push(c); i += c.len_utf8();
        }
        if sq || dq || esc { return None; }
        Some(out)
    }

    /// Index of the first top-level `&&` outside quotes.
    fn find_and_and(&self) -> Option<usize> {
        let bytes = self.cmd.as_bytes();
        let (mut sq, mut dq, mut esc) = (false, false, false);
        for (i, &b) in bytes.iter().enumerate() {
            if esc { esc = false; }
            else if b == b'\\' && !sq { esc = true; }
            else if b == b'\'' && !dq { sq = !sq; }
            else if b == b'"' && !sq { dq = !dq; }
            else if !sq && !dq && b == b'&' && bytes.get(i + 1) == Some(&b'&') {
                return Some(i);
            }
        }
        None
    }
}

fn is_harmless_echo_separator(seg: &str) -> bool {
    let s = ShellTokenStream::new(seg);
    if s.has_meta() || seg.contains('|') { return false; }
    s.tokens().is_some_and(|toks| {
        !toks.is_empty() && basename(&toks[0]) == "echo"
            && toks[1..].iter().all(|a| !a.contains('$') && !a.contains('`'))
    })
}

fn resolve_cd_dir(dir: &str, base_cwd: Option<&str>) -> Option<String> {
    if dir.is_empty() || dir.starts_with('-') || dir.contains('*') || dir.contains('?')
        || dir.contains('$') || is_denied_sensitive_path_in_cwd(dir, base_cwd)
    {
        return None;
    }
    let effective = if dir.starts_with('/') || dir == "~" || dir.starts_with("~/") {
        dir.to_string()
    } else if let Some(base) = base_cwd {
        Path::new(base).join(dir).to_string_lossy().into_owned()
    } else {
        dir.to_string()
    };
    (!is_denied_sensitive_path(&effective)).then_some(effective)
}

fn parse_safe_cd_segment(seg: &str, base_cwd: Option<&str>) -> Option<String> {
    let s = ShellTokenStream::new(seg);
    if s.has_meta() || seg.contains('|') { return None; }
    let toks = s.tokens()?;
    if toks.len() != 2 || toks[0] != "cd" { return None; }
    resolve_cd_dir(&toks[1], base_cwd)
}

fn rg_type_to_glob(ty: &str) -> Option<&'static str> {
    const TYPES: &[(&str, &str)] = &[
        ("rust", "*.rs"), ("rs", "*.rs"), ("py", "*.py"), ("python", "*.py"), ("ts", "*.ts"),
        ("typescript", "*.ts"), ("tsx", "*.tsx"), ("js", "*.js"), ("javascript", "*.js"),
        ("jsx", "*.jsx"), ("md", "*.md"), ("markdown", "*.md"), ("json", "*.json"),
        ("toml", "*.toml"), ("yaml", "*.yml"), ("yml", "*.yml"), ("sh", "*.sh"),
        ("bash", "*.sh"), ("css", "*.css"), ("html", "*.html"), ("c", "*.c"),
        ("cpp", "*.cpp"), ("cxx", "*.cpp"), ("h", "*.h"), ("header", "*.h"),
        ("cuda", "*.cu"), ("cu", "*.cu"), ("go", "*.go"), ("sql", "*.sql"),
    ];
    let lower = ty.trim().to_ascii_lowercase();
    TYPES.iter().find(|(k, _)| *k == lower).map(|(_, v)| *v)
}

fn is_standard_vendor_exclude_path(pat: &str) -> bool {
    matches!(
        pat.trim().to_ascii_lowercase().as_str(),
        "*node_modules*" | "*/node_modules/*" | "*target*" | "*/target/*" | "*.git*"
            | "*/.git/*" | "*venv*" | "*/venv/*" | "*.venv*" | "*/.venv/*"
            | "*__pycache__*" | "*/__pycache__/*" | "*dist*" | "*/dist/*"
            | "*build*" | "*/build/*"
    )
}

fn unit_name_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[A-Za-z0-9@._:][A-Za-z0-9@._:-]{0,127}$").unwrap())
}

fn git_rev_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[A-Za-z0-9._~^/@][A-Za-z0-9._~^/@-]{0,79}$").unwrap())
}

fn basename(s: &str) -> &str {
    Path::new(s).file_name().and_then(|o| o.to_str()).unwrap_or(s)
}

fn is_digits(s: &str) -> bool { !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) }

fn all_in(args: &[String], allowed: &[&str]) -> bool {
    args.iter().all(|a| allowed.contains(&a.as_str()))
}

#[derive(Default)]
struct GrepArgs<'a> {
    pattern: Option<&'a str>,
    positional: Vec<&'a str>,
    ignore_case: bool,
    invert: bool,
    smart_case: bool,
    fixed: bool,
    glob: Option<String>,
}

/// Shared `grep`/`rg` argument parser. `extras=true` enables rg stage-1 flags
/// (`-S`, `-g`, `-t`, `-m`, `--glob=`, `--type=`, `--max-count=`, `--`).
fn parse_grep_args<'a>(args: &'a [String], extras: bool) -> Option<GrepArgs<'a>> {
    if args.iter().any(|a| FORBIDDEN_GREP_FLAGS.contains(&a.as_str()) || a.starts_with("--pre=")) {
        return None;
    }
    const NOOP: &[&str] = &[
        "-E", "--extended-regexp", "-n", "--line-number", "--no-heading", "-H",
        "--with-filename", "-h", "--no-filename", "-s", "--no-messages", "-w",
        "--word-regexp", "--color=never", "--color=auto",
    ];
    let mut g = GrepArgs::default();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-i" | "--ignore-case" => g.ignore_case = true,
            "-v" | "--invert-match" if !extras => g.invert = true,
            "-S" | "--smart-case" if extras => g.smart_case = true,
            "-F" | "--fixed-strings" => g.fixed = true,
            "-e" | "--regexp" if i + 1 < args.len() && g.pattern.is_none() => {
                if extras { g.pattern = Some(args[i + 1].as_str()); }
                else { g.positional.push(args[i + 1].as_str()); }
                i += 2;
                continue;
            }
            "-g" | "--glob" | "--include" if extras && i + 1 < args.len() => {
                let glob = args[i + 1].as_str();
                if !glob.starts_with('!') || g.glob.is_none() { g.glob = Some(glob.to_string()); }
                i += 2;
                continue;
            }
            "-t" | "--type" if extras && i + 1 < args.len() => {
                if g.glob.is_some() { return None; }
                g.glob = Some(rg_type_to_glob(args[i + 1].as_str())?.to_string());
                i += 2;
                continue;
            }
            "-m" | "--max-count" if extras && i + 1 < args.len() && is_digits(&args[i + 1]) => {
                i += 2;
                continue;
            }
            "--" if extras => {
                g.positional.extend(args[i + 1..].iter().map(String::as_str));
                break;
            }
            s if extras && s.starts_with("--max-count=") => {
                if !is_digits(s.split_once('=').map(|(_, v)| v).unwrap_or("")) { return None; }
            }
            s if extras && (s.starts_with("--glob=") || s.starts_with("--include=")) => {
                let glob = s.split_once('=').map(|(_, v)| v).unwrap_or("");
                if glob.is_empty() { return None; }
                if !glob.starts_with('!') || g.glob.is_none() { g.glob = Some(glob.to_string()); }
            }
            s if extras && s.starts_with("--type=") => {
                if g.glob.is_some() { return None; }
                g.glob = Some(rg_type_to_glob(s.split_once('=').map(|(_, v)| v).unwrap_or(""))?.to_string());
            }
            s if s.starts_with('-') && !s.starts_with("--") && s.len() > 1 => {
                let short = &s[1..];
                let allowed = if extras { "rRniHhEFswS" } else { "ivEFnHhsw" };
                if !short.chars().all(|c| allowed.contains(c)) { return None; }
                g.ignore_case |= short.contains('i');
                g.invert |= short.contains('v');
                g.smart_case |= short.contains('S');
                g.fixed |= short.contains('F');
            }
            s if NOOP.contains(&s) => {}
            s if s.starts_with('-') => return None,
            _ => g.positional.push(a),
        }
        i += 1;
    }
    Some(g)
}

fn parse_pipe_filter(stage2_cmd: &str) -> Option<Value> {
    let toks = ShellTokenStream::new(stage2_cmd.trim()).tokens()?;
    let bin = basename(toks.first()?);
    let args = &toks[1..];
    match bin {
        "head" | "tail" => {
            let mut n = 40usize;
            let mut i = 0;
            while i < args.len() {
                let a = args[i].as_str();
                let parsed = if matches!(a, "-n" | "--lines") {
                    if i + 1 >= args.len() || !is_digits(&args[i + 1]) { return None; }
                    i += 2; args[i - 1].parse::<usize>().ok()?
                } else if let Some(r) = a.strip_prefix("--lines=").or_else(|| a.strip_prefix("-n")) {
                    if !is_digits(r) { return None; }
                    i += 1; r.parse::<usize>().ok()?
                } else if a.starts_with('-') {
                    let r = &a[1..];
                    if !is_digits(r) { return None; }
                    i += 1; r.parse::<usize>().ok()?
                } else { return None; };
                n = parsed.min(200);
            }
            Some(json!({ "op": bin, "n": n }))
        }
        "wc" => all_in(args, &["-l", "-w", "-c", "-m"]).then(|| {
            let flags: Vec<&str> = if args.is_empty() { vec!["-l", "-w", "-c"] }
                else { args.iter().map(String::as_str).collect() };
            json!({ "op": "wc", "flags": flags })
        }),
        "sort" => {
            let mut f = [false; 4]; // reverse, unique, ignore_case, numeric
            for a in args {
                let short = a.strip_prefix('-').filter(|s| !s.is_empty() && !s.starts_with('-'))?;
                for ch in short.chars() {
                    let idx = "rufn".find(ch)?;
                    f[idx] = true;
                }
            }
            Some(json!({
                "op": "sort", "reverse": f[0], "unique": f[1],
                "ignore_case": f[2], "numeric": f[3],
            }))
        }
        "uniq" => {
            let (mut count, mut ignore_case) = (false, false);
            for a in args {
                let short = a.strip_prefix('-').filter(|s| !s.is_empty() && !s.starts_with('-'))?;
                for ch in short.chars() {
                    match ch { 'c' => count = true, 'i' => ignore_case = true, _ => return None }
                }
            }
            Some(json!({ "op": "uniq", "count": count, "ignore_case": ignore_case }))
        }
        "grep" | "rg" => {
            let g = parse_grep_args(args, false)?;
            (g.positional.len() == 1).then(|| json!({
                "op": "grep", "pattern": g.positional[0],
                "ignore_case": g.ignore_case, "invert": g.invert,
            }))
        }
        _ => None,
    }
}

/// Peel a single strictly read-only leading `cd <dir> && <rest>` prefix.
fn peel_leading_cd<'a>(cmd: &'a str, base_cwd: Option<&str>) -> Option<(Option<String>, &'a str)> {
    let trimmed = cmd.trim();
    if !trimmed.starts_with("cd")
        || !trimmed.as_bytes().get(2).is_some_and(|b| b.is_ascii_whitespace())
    {
        return None;
    }
    let idx = ShellTokenStream::new(trimmed).find_and_and()?;
    let cd_part = trimmed[..idx].trim();
    let rest = trimmed[idx + 2..].trim();
    if rest.is_empty() || ShellTokenStream::new(cd_part).has_meta() { return None; }
    let toks = ShellTokenStream::new(cd_part).tokens()?;
    if toks.len() != 2 || toks[0] != "cd" { return None; }
    Some((Some(resolve_cd_dir(&toks[1], base_cwd)?), rest))
}

const LS_SHORT_FLAGS: &str = "aAlhtrSF1ds";
const LS_LONG_FLAGS: &[&str] = &[
    "--all", "--almost-all", "--human-readable", "--reverse", "--classify",
    "--directory", "--color=never", "--color=auto",
];
const GIT_STATUS_FLAGS: &[&str] = &[
    "-s", "--short", "-b", "--branch", "--porcelain", "--porcelain=v1", "--porcelain=v2",
    "-sb", "-bs", "-u", "-uno", "-unormal", "-uall", "--untracked-files=no",
    "--untracked-files=normal", "--untracked-files=all", "--ignored", "--no-ahead-behind",
];
const GIT_BRANCH_FLAGS: &[&str] = &["--show-current", "-a", "--all", "-r", "--list", "-v", "-vv"];
const GIT_SHOW_FLAGS: &[&str] = &[
    "--shortstat", "--name-only", "--name-status", "--no-patch", "-s", "--oneline",
    "--no-color", "--color=never", "--no-ext-diff",
];
const GIT_LOG_FLAGS: &[&str] = &[
    "--oneline", "--stat", "--shortstat", "--name-only", "--name-status", "--graph",
    "--decorate", "--no-decorate", "--abbrev-commit", "--no-merges", "--all", "--first-parent",
];
const GIT_DIFF_FLAGS: &[&str] = &[
    "--shortstat", "--numstat", "--name-only", "--name-status", "--cached", "--staged",
    "--no-color", "--color=never", "--unified=0", "-w", "--ignore-all-space", "-b",
    "--ignore-space-change", "--no-ext-diff",
];

/// Classify a `terminal` shell command into a structured Tier-1 worker RPC iff strictly read-only.
pub fn classify_readonly_terminal(command: &str, cwd: Option<&str>) -> Option<ReadOnlyRpc> {
    let cmd_trimmed = command.trim();
    if cmd_trimmed.is_empty() || cmd_trimmed.len() > 1000 { return None; }
    let (peeled_cwd, after_cd) = match peel_leading_cd(cmd_trimmed, cwd) {
        Some((eff, rest)) => (eff, rest),
        None => (None, cmd_trimmed),
    };
    let effective_cwd = peeled_cwd.as_deref().or(cwd);
    let cleaned = ShellTokenStream::new(after_cd).strip_safe_stderr()?;
    let cmd_clean = cleaned.trim();
    let stream = ShellTokenStream::new(cmd_clean);
    if cmd_clean.is_empty() || stream.has_meta() { return None; }
    let parts = stream.split_pipe()?;
    if parts.len() > 4 { return None; }
    let (stage1, pipe_filter) = if parts.len() == 1 {
        (cmd_clean, None)
    } else {
        let s1 = parts[0].trim();
        if s1.is_empty() { return None; }
        let mut pfs = Vec::with_capacity(parts.len() - 1);
        for p in &parts[1..] { pfs.push(parse_pipe_filter(p)?); }
        (s1, Some(if pfs.len() == 1 { pfs.pop().unwrap() } else { Value::Array(pfs) }))
    };
    let tokens = ShellTokenStream::new(stage1).tokens()?;
    if tokens.is_empty() { return None; }
    let wrap = |method: &str, mut params: Value| -> Option<ReadOnlyRpc> {
        if let (Some(c), Some(obj)) = (effective_cwd, params.as_object_mut()) {
            obj.entry("cwd".to_string()).or_insert_with(|| Value::String(c.to_string()));
        }
        if let (Some(pf), Some(obj)) = (pipe_filter.clone(), params.as_object_mut()) {
            obj.insert("pipe_filter".to_string(), pf);
        }
        Some(ReadOnlyRpc { method: method.to_string(), params })
    };
    let bin = basename(&tokens[0]);
    let args = &tokens[1..];
    let default_target = effective_cwd.unwrap_or(".");
    let cwd = effective_cwd;

    let probe = match (bin, args) {
        ("nvidia-smi", a) if a.is_empty() => Some("nvidia_smi"),
        ("df", a) if all_in(a, &["-h", "-T", "--human-readable"]) => Some("df"),
        ("free", a) if all_in(a, &["-h", "-m", "-g"]) => Some("free"),
        ("ps", a) if a.is_empty() || all_in(a, &["aux", "-aux", "-ef", "-e", "-f"]) => Some("ps"),
        ("ss", a) if !a.is_empty()
            && all_in(a, &["-tlnp", "-tln", "-tulnp", "-tuln", "-ltnp", "-ltn"]) => Some("ss_listen"),
        _ => None,
    };
    if let Some(p) = probe { return wrap("sys_probe", json!({ "probe": p })); }

    match bin {
        "ls" => {
            let (mut show_hidden, mut paths) = (false, Vec::new());
            for a in args {
                if a.starts_with("--") {
                    if !LS_LONG_FLAGS.contains(&a.as_str()) { return None; }
                    show_hidden |= matches!(a.as_str(), "--all" | "--almost-all");
                } else if let Some(s) = a.strip_prefix('-') {
                    if s.is_empty() || !s.chars().all(|c| LS_SHORT_FLAGS.contains(c)) { return None; }
                    show_hidden |= s.contains('a') || s.contains('A');
                } else { paths.push(a.as_str()); }
            }
            if paths.len() > 1 { return None; }
            let target = paths.first().copied().unwrap_or(default_target);
            if is_denied_sensitive_path_in_cwd(target, cwd) { return None; }
            wrap("fs_inspect", json!({ "op": "ls", "path": target, "show_hidden": show_hidden }))
        }
        "cat" | "head" | "tail" | "wc" => {
            let (mut n_lines, mut paths) = (None, Vec::new());
            let mut i = 0;
            while i < args.len() {
                let a = args[i].as_str();
                if matches!(a, "-n" | "--lines") && i + 1 < args.len() && is_digits(&args[i + 1]) {
                    n_lines = args[i + 1].parse().ok();
                    i += 2;
                } else if let Some(n) = a.strip_prefix("-n").filter(|r| is_digits(r)).and_then(|r| r.parse().ok()) {
                    n_lines = Some(n); i += 1;
                } else if matches!(bin, "head" | "tail") && a.starts_with('-') {
                    if !is_digits(&a[1..]) { return None; }
                    n_lines = Some(a[1..].parse().ok()?); i += 1;
                } else if bin == "wc" && matches!(a, "-l" | "-w" | "-c" | "-m") {
                    i += 1;
                } else if a.starts_with('-') { return None; }
                else { paths.push(a); i += 1; }
            }
            if paths.len() != 1 || is_denied_sensitive_path_in_cwd(paths[0], cwd) { return None; }
            let target = paths[0];
            match bin {
                "wc" => wrap("fs_inspect", json!({ "op": "stat", "path": target })),
                "head" => wrap("fs_inspect", json!({
                    "op": "read_lines", "path": target, "start_line": 1,
                    "end_line": n_lines.unwrap_or(40).min(320).max(1),
                })),
                "tail" => wrap("fs_inspect", json!({
                    "op": "read_lines", "path": target,
                    "tail_lines": n_lines.unwrap_or(40).min(320).max(1),
                })),
                _ => wrap("fs_inspect", json!({
                    "op": "read_lines", "path": target, "start_line": 1, "end_line": 320,
                })),
            }
        }
        "sed" => {
            if args.len() != 3 || args[0] != "-n" { return None; }
            let body = args[1].trim().strip_suffix('p')?;
            let (start_line, end_line) = if let Some((s, e)) = body.split_once(',') {
                if !is_digits(s) || !is_digits(e) { return None; }
                let (s, e) = (s.parse::<usize>().ok()?, e.parse::<usize>().ok()?);
                if s == 0 || e < s { return None; }
                (s, e)
            } else {
                let line = body.parse::<usize>().ok().filter(|&l| l > 0 && is_digits(body))?;
                (line, line)
            };
            let target = args[2].as_str();
            if target.starts_with('-') || is_denied_sensitive_path_in_cwd(target, cwd) { return None; }
            wrap("fs_inspect", json!({
                "op": "read_lines", "path": target, "start_line": start_line,
                "end_line": end_line.min(start_line.saturating_add(319)),
            }))
        }
        "rg" | "grep" => {
            let g = parse_grep_args(args, true)?;
            let (pattern, target) = if let Some(p) = g.pattern {
                if g.positional.len() > 1 { return None; }
                (p, g.positional.first().copied().unwrap_or(default_target))
            } else {
                if g.positional.is_empty() || g.positional.len() > 2 { return None; }
                (g.positional[0], g.positional.get(1).copied().unwrap_or(default_target))
            };
            let ignore_case = g.ignore_case || (g.smart_case && !pattern.chars().any(char::is_uppercase));
            if is_denied_sensitive_path_in_cwd(target, cwd) { return None; }
            wrap("fs_inspect", json!({
                "op": "rg", "path": target, "pattern": pattern,
                "ignore_case": ignore_case, "fixed_strings": g.fixed, "glob": g.glob,
            }))
        }
        "find" => {
            if args.iter().any(|a| FORBIDDEN_FIND_FLAGS.contains(&a.as_str())) { return None; }
            let (mut target_arg, mut name_glob, mut max_depth, mut file_type) =
                (None, None::<&str>, 4usize, None::<&str>);
            let mut i = 0;
            if args.first().is_some_and(|a| !a.starts_with('-')) {
                target_arg = Some(args[0].as_str()); i = 1;
            }
            while i < args.len() {
                let a = args[i].as_str();
                if matches!(a, "-name" | "-iname") && i + 1 < args.len() {
                    name_glob = Some(args[i + 1].as_str()); i += 2;
                } else if a == "-maxdepth" && i + 1 < args.len() && is_digits(&args[i + 1]) {
                    max_depth = args[i + 1].parse::<usize>().ok()?.min(8); i += 2;
                } else if a == "-type" && i + 1 < args.len() && matches!(args[i + 1].as_str(), "f" | "d") {
                    file_type = Some(args[i + 1].as_str()); i += 2;
                } else if matches!(a, "-not" | "!") && i + 2 < args.len() && args[i + 1] == "-path"
                    && is_standard_vendor_exclude_path(args[i + 2].as_str())
                {
                    i += 3;
                } else { return None; }
            }
            let target = target_arg.unwrap_or(default_target);
            if is_denied_sensitive_path_in_cwd(target, cwd) { return None; }
            let mut params = json!({
                "op": "find", "path": target, "glob": name_glob.unwrap_or("*"), "max_depth": max_depth,
            });
            if let Some(ft) = file_type { params["file_type"] = Value::String(ft.to_string()); }
            wrap("fs_inspect", params)
        }
        "git" => classify_git(args, default_target, cwd, &wrap),
        "systemctl" => {
            let user_mode = args.iter().any(|a| a == "--user");
            let clean: Vec<&str> = args.iter()
                .filter(|a| !matches!(a.as_str(), "--user" | "--no-pager" | "-l" | "--full"))
                .map(String::as_str).collect();
            if clean.len() != 2 || !matches!(clean[0], "status" | "is-active")
                || !unit_name_re().is_match(clean[1])
            {
                return None;
            }
            wrap("sys_probe", json!({
                "probe": "systemctl_status", "target": clean[1], "user": user_mode,
            }))
        }
        "journalctl" => {
            let (mut user_mode, mut unit, mut n) = (false, None, 40usize);
            let mut i = 0;
            while i < args.len() {
                let a = args[i].as_str();
                if matches!(a, "--user" | "--no-pager" | "-e") {
                    user_mode |= a == "--user"; i += 1;
                } else if matches!(a, "-u" | "--unit") && i + 1 < args.len() {
                    unit = Some(args[i + 1].as_str()); i += 2;
                } else if matches!(a, "-n" | "--lines") && i + 1 < args.len() && is_digits(&args[i + 1]) {
                    n = args[i + 1].parse::<usize>().ok()?.min(80); i += 2;
                } else { return None; }
            }
            let u = unit.filter(|u| unit_name_re().is_match(u))?;
            wrap("sys_probe", json!({
                "probe": "journalctl_tail", "target": u, "user": user_mode, "lines": n,
            }))
        }
        _ => None,
    }
}

fn classify_git(
    args: &[String],
    default_target: &str,
    cwd: Option<&str>,
    wrap: &dyn Fn(&str, Value) -> Option<ReadOnlyRpc>,
) -> Option<ReadOnlyRpc> {
    let banned = |s: &str| {
        matches!(s, "-c" | "--config-env" | "--exec-path" | "--git-dir" | "--work-tree")
            || (s.starts_with("-c") && s.contains('='))
            || ["--config-env=", "--exec-path=", "--git-dir=", "--work-tree="]
                .iter().any(|p| s.starts_with(p))
    };
    if args.is_empty() || args.iter().any(|a| banned(a)) { return None; }
    let mut repo_dir = default_target;
    let mut idx = 0;
    if args[0] == "-C" && args.len() >= 3 {
        repo_dir = args[1].as_str();
        if is_denied_sensitive_path_in_cwd(repo_dir, cwd) { return None; }
        idx = 2;
    } else if is_denied_sensitive_path(repo_dir) { return None; }
    let sub = args.get(idx)?.as_str();
    let rest = &args[idx + 1..];
    match sub {
        "status" if all_in(rest, GIT_STATUS_FLAGS) => wrap(
            "sys_probe", json!({ "probe": "git_status", "target": repo_dir })),
        "branch" if all_in(rest, GIT_BRANCH_FLAGS) => wrap("sys_probe", json!({
            "probe": "git_branch", "target": repo_dir,
            "show_current": rest.iter().any(|r| r == "--show-current"),
        })),
        "rev-parse" => {
            let r: Vec<&str> = rest.iter().map(String::as_str).collect();
            if !matches!(r.as_slice(), ["--abbrev-ref", "HEAD"] | ["HEAD"] | ["--short", "HEAD"]) {
                return None;
            }
            wrap("sys_probe", json!({
                "probe": "git_branch", "target": repo_dir, "show_current": true,
            }))
        }
        "show" => {
            let (mut revs, mut stat_only) = (Vec::new(), false);
            for r in rest {
                let s = r.as_str();
                if s == "--stat" { stat_only = true; }
                else if GIT_SHOW_FLAGS.contains(&s) {}
                else if s.starts_with('-') { return None; }
                else { revs.push(s); }
            }
            if revs.len() > 1 { return None; }
            let rev = revs.first().copied().unwrap_or("HEAD");
            if !git_rev_re().is_match(rev) { return None; }
            wrap("sys_probe", json!({
                "probe": "git_show", "target": repo_dir, "rev": rev, "stat_only": stat_only,
            }))
        }
        "log" => {
            let mut n = 15usize;
            let mut j = 0;
            while j < rest.len() {
                let tok = rest[j].as_str();
                if tok == "-n" && j + 1 < rest.len() && is_digits(&rest[j + 1]) {
                    n = rest[j + 1].parse::<usize>().ok()?.min(30); j += 2;
                } else if tok.starts_with("-n") && is_digits(&tok[2..]) {
                    n = tok[2..].parse::<usize>().ok()?.min(30); j += 1;
                } else if let Some(d) = tok.strip_prefix("--max-count=") {
                    if !is_digits(d) { return None; }
                    n = d.parse::<usize>().ok()?.min(30); j += 1;
                } else if let Some(d) = tok.strip_prefix('-') {
                    if is_digits(d) { n = d.parse::<usize>().ok()?.min(30); }
                    else if !GIT_LOG_FLAGS.contains(&tok) { return None; }
                    j += 1;
                } else { return None; }
            }
            wrap("sys_probe", json!({ "probe": "git_log", "target": repo_dir, "lines": n }))
        }
        "diff" => {
            let mut stat_only = false;
            for r in rest {
                if r == "--stat" { stat_only = true; }
                else if !GIT_DIFF_FLAGS.contains(&r.as_str()) { return None; }
            }
            wrap("sys_probe", json!({
                "probe": "git_diff", "target": repo_dir, "stat_only": stat_only,
            }))
        }
        _ => None,
    }
}

/// Classify a single or compound (`;` / `&&`) strictly read-only `terminal` command.
pub fn classify_readonly_terminal_chain(
    command: &str,
    cwd: Option<&str>,
) -> Option<Vec<(String, ReadOnlyRpc)>> {
    let cmd_trimmed = command.trim();
    if cmd_trimmed.is_empty() || cmd_trimmed.len() > 2000 { return None; }
    if let Some(rpc) = classify_readonly_terminal(cmd_trimmed, cwd) {
        return Some(vec![(cmd_trimmed.to_string(), rpc)]);
    }
    let segments = ShellTokenStream::new(cmd_trimmed).split_chain()?;
    if segments.len() < 2 { return None; }
    let mut effective_cwd: Option<String> = cwd.map(String::from);
    let mut out: Vec<(String, ReadOnlyRpc)> = Vec::new();
    for seg in segments {
        if let Some(next) = parse_safe_cd_segment(&seg, effective_cwd.as_deref()) {
            effective_cwd = Some(next); continue;
        }
        if is_harmless_echo_separator(&seg) { continue; }
        out.push((seg.clone(), classify_readonly_terminal(&seg, effective_cwd.as_deref())?));
        if out.len() > 4 { return None; }
    }
    (!out.is_empty()).then_some(out)
}

// ---------------------------------------------------------------------------
// Read-only execute_code / python_calc static safety classifier
// ---------------------------------------------------------------------------

fn strip_code_fences(code: &str) -> &str {
    let trimmed = code.trim();
    if let Some(after_open) = trimmed.strip_prefix("```") {
        if let Some(nl) = after_open.find('\n') {
            let body = &after_open[nl + 1..];
            if let Some(stripped) = body.strip_suffix("```") {
                return stripped.trim();
            }
        }
    }
    trimmed
}

struct PythonGuardRegexes {
    import_re: Regex,
    from_import_re: Regex,
    dunder_re: Regex,
    attr_re: Regex,
    ident_re: Regex,
    open_re: Regex,
    open_ident_re: Regex,
}

fn python_guard_regexes() -> &'static PythonGuardRegexes {
    static RE: OnceLock<PythonGuardRegexes> = OnceLock::new();
    RE.get_or_init(|| PythonGuardRegexes {
        import_re: Regex::new(r"(?m)(?:^|[;:])\s*import\s+([^\n;#]+)").unwrap(),
        from_import_re: Regex::new(r"(?m)(?:^|[;:])\s*from\s+(\.*)(\S*)\s+import\b").unwrap(),
        dunder_re: Regex::new(r"\b__[A-Za-z0-9_]+__\b").unwrap(),
        attr_re: Regex::new(r"\.\s*([A-Za-z_][A-Za-z0-9_]*)").unwrap(),
        ident_re: Regex::new(r"\b([A-Za-z_][A-Za-z0-9_]*)\b").unwrap(),
        open_re: Regex::new(r"(?:\.\s*|^|[^A-Za-z0-9_])open\s*\(").unwrap(),
        open_ident_re: Regex::new(r"\bopen\b").unwrap(),
    })
}

/// Validate a Python snippet for sandboxed execution.
///
/// - When `allow_tier1_ro == false` (Tier-0 `python_calc`), `open` and `pathlib` are disallowed.
/// - When `allow_tier1_ro == true` (Tier-1 read-only `execute_code` interception), read-only
///   `open(path)` / `open(path, 'r')` / `Path(p).read_text()` are allowed, while ANY write mode
///   (`'w'`, `'a'`, `'x'`, `'+'`, or dynamic mode), mutating method (`write_text`, `unlink`, etc.),
///   or non-allowlisted import (`os`, `subprocess`, `shutil`, `socket`, `requests`, etc.) is rejected.
pub fn validate_python_code(code: &str, allow_tier1_ro: bool) -> std::result::Result<(), String> {
    let src = strip_code_fences(code);
    if src.is_empty() {
        return Err("empty code block".to_string());
    }
    if src.len() > 16_384 {
        return Err(format!("code too long ({} > 16384 chars)", src.len()));
    }

    // Dunder format / traversal guard in string literals too
    if src.contains(".__") || src.contains("[__") {
        return Err("dunder attribute traversal is not allowed".to_string());
    }

    let allowed_mods: HashSet<&str> = if allow_tier1_ro {
        TIER0_ALLOWED_MODULES
            .iter()
            .chain(TIER1_RO_EXTRA_MODULES.iter())
            .copied()
            .collect()
    } else {
        TIER0_ALLOWED_MODULES.iter().copied().collect()
    };

    let rx = python_guard_regexes();
    // Strip comments (outside strings) for cleaner token/regex scanning
    let code_no_comments = strip_python_comments(src);

    // Mask non-f-string literal contents while keeping f-string `{...}` expressions intact!
    let stripped_strings = mask_python_strings(&code_no_comments);

    // Reject non-ASCII identifiers / code tokens outside string literals (blocks PEP 3131 NFKC bypasses).
    if stripped_strings.chars().any(|c| !c.is_ascii()) {
        return Err("non-ASCII identifiers are not allowed".to_string());
    }

    // 1. Validate all `import ...` and `from ... import ...` statements (line-start, `;`, and `:` suites)
    for cap in rx.import_re.captures_iter(&stripped_strings) {
        for item in cap[1].split(',') {
            let mod_name = item.split_whitespace().next().unwrap_or("").trim();
            let root = mod_name.split('.').next().unwrap_or("");
            if !root.is_empty() && !allowed_mods.contains(root) {
                return Err(format!("import of '{mod_name}' is not allowed"));
            }
            if mod_name.split('.').any(|seg| seg.starts_with('_')) {
                return Err(format!("private module import '{mod_name}' is not allowed"));
            }
        }
    }

    for cap in rx.from_import_re.captures_iter(&stripped_strings) {
        if !cap[1].is_empty() {
            return Err("relative imports are not allowed".to_string());
        }
        let mod_name = &cap[2];
        let root = mod_name.split('.').next().unwrap_or("");
        if !allowed_mods.contains(root) {
            return Err(format!("import from '{mod_name}' is not allowed"));
        }
        if mod_name.split('.').any(|seg| seg.starts_with('_')) {
            return Err(format!("private module import '{mod_name}' is not allowed"));
        }
    }

    // 2. Check blocked builtins / identifiers outside string literals (including inside f-string `{...}`)
    // Block dunder identifiers like `__builtins__`, `__subclasses__`
    if let Some(m) = rx.dunder_re.find(&stripped_strings) {
        return Err(format!("dunder identifier '{}' is not allowed", m.as_str()));
    }

    for cap in rx.attr_re.captures_iter(&stripped_strings) {
        let attr = &cap[1];
        if attr.starts_with("__")
            || attr == "format_map"
            || attr == "FileIO"
            || attr == "open_code"
        {
            return Err(format!("attribute access '{attr}' is not allowed"));
        }
        if allow_tier1_ro && MUTATING_PYTHON_ATTRS.contains(&attr) {
            return Err(format!(
                "mutating attribute '{attr}' is not allowed in read-only sandbox"
            ));
        }
    }

    for cap in rx.ident_re.captures_iter(&stripped_strings) {
        let ident = &cap[1];
        if BLOCKED_PYTHON_NAMES.contains(&ident) {
            return Err(format!("name '{ident}' is not allowed"));
        }
        if !allow_tier1_ro && (ident == "open" || ident == "type") {
            return Err(format!("name '{ident}' is not allowed in Tier-0 sandbox"));
        }
    }

    // 3. In Tier-1 read-only mode, disallow aliasing/passing `open` and verify every `open(...)` / `.open(...)` call
    if allow_tier1_ro {
        for m in rx.open_ident_re.find_iter(&stripped_strings) {
            if !stripped_strings[m.end()..].trim_start().starts_with('(') {
                return Err(
                    "aliasing or indirect reference to open is not allowed in read-only sandbox"
                        .to_string(),
                );
            }
        }
        check_readonly_open_calls(&code_no_comments)?;
    }

    Ok(())
}

/// Convenience boolean check: returns `true` iff `execute_code` is strictly read-only and safe to intercept.
pub fn is_readonly_execute_code(code: &str) -> bool {
    validate_python_code(code, true).is_ok()
}

fn strip_python_comments(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let chars: Vec<char> = src.chars().collect();
    let mut i = 0;
    let mut quote: Option<char> = None;
    let mut triple = false;
    while i < chars.len() {
        let c = chars[i];
        if let Some(q) = quote {
            out.push(c);
            if c == '\\' && i + 1 < chars.len() {
                i += 1;
                out.push(chars[i]);
            } else if triple {
                if c == q && i + 2 < chars.len() && chars[i + 1] == q && chars[i + 2] == q {
                    out.push(q);
                    out.push(q);
                    i += 2;
                    quote = None;
                    triple = false;
                }
            } else if c == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        if c == '#' {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if c == '\'' || c == '"' {
            if i + 2 < chars.len() && chars[i + 1] == c && chars[i + 2] == c {
                quote = Some(c);
                triple = true;
                out.push(c);
                out.push(c);
                out.push(c);
                i += 3;
                continue;
            } else {
                quote = Some(c);
                triple = false;
                out.push(c);
                i += 1;
                continue;
            }
        }
        out.push(c);
        i += 1;
    }
    out
}

#[derive(Clone, Copy)]
enum MaskFrame {
    Str {
        quote: char,
        triple: bool,
        is_fstring: bool,
    },
    FExpr {
        brace_depth: usize,
    },
}

fn is_fstring_prefix(chars: &[char], quote_idx: usize) -> bool {
    let mut start = quote_idx;
    while start > 0 && quote_idx - start < 2 {
        let prev = chars[start - 1];
        if matches!(prev, 'f' | 'F' | 'r' | 'R' | 'u' | 'U' | 'b' | 'B') {
            start -= 1;
        } else {
            break;
        }
    }
    if start == quote_idx {
        return false;
    }
    // Prefix letters must not be part of a preceding identifier.
    if start > 0 {
        let before = chars[start - 1];
        if before.is_alphanumeric() || before == '_' {
            return false;
        }
    }
    chars[start..quote_idx]
        .iter()
        .any(|&ch| ch == 'f' || ch == 'F')
}

/// Replace contents of Python string literals with spaces so identifier regexes do not false-positive
/// on words inside strings (while keeping newlines, quotes, AND f-string `{...}` interpolation
/// expressions intact so security checks still inspect code executed inside f-strings).
fn mask_python_strings(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let chars: Vec<char> = src.chars().collect();
    let mut stack: Vec<MaskFrame> = Vec::new();
    let mut i = 0;

    while i < chars.len() {
        let c = chars[i];
        match stack.last().copied() {
            Some(MaskFrame::Str {
                quote: q,
                triple: is_triple,
                is_fstring: fstr,
            }) => {
                if c == '\\' && i + 1 < chars.len() {
                    out.push(' ');
                    out.push(' ');
                    i += 2;
                    continue;
                }
                if is_triple {
                    if c == q && i + 2 < chars.len() && chars[i + 1] == q && chars[i + 2] == q {
                        out.push(q);
                        out.push(q);
                        out.push(q);
                        i += 3;
                        stack.pop();
                        continue;
                    }
                } else if c == q {
                    out.push(q);
                    i += 1;
                    stack.pop();
                    continue;
                }
                if fstr {
                    if c == '{' {
                        if i + 1 < chars.len() && chars[i + 1] == '{' {
                            out.push(' ');
                            out.push(' ');
                            i += 2;
                            continue;
                        }
                        out.push(' ');
                        stack.push(MaskFrame::FExpr { brace_depth: 0 });
                        i += 1;
                        continue;
                    }
                    if c == '}' && i + 1 < chars.len() && chars[i + 1] == '}' {
                        out.push(' ');
                        out.push(' ');
                        i += 2;
                        continue;
                    }
                }
                out.push(if c == '\n' { '\n' } else { ' ' });
                i += 1;
                continue;
            }
            Some(MaskFrame::FExpr { brace_depth }) => {
                if c == '\'' || c == '"' {
                    let fstr = is_fstring_prefix(&chars, i);
                    if i + 2 < chars.len() && chars[i + 1] == c && chars[i + 2] == c {
                        stack.push(MaskFrame::Str {
                            quote: c,
                            triple: true,
                            is_fstring: fstr,
                        });
                        out.push(c);
                        out.push(c);
                        out.push(c);
                        i += 3;
                    } else {
                        stack.push(MaskFrame::Str {
                            quote: c,
                            triple: false,
                            is_fstring: fstr,
                        });
                        out.push(c);
                        i += 1;
                    }
                    continue;
                }
                if c == '{' {
                    if let Some(MaskFrame::FExpr { brace_depth: bd }) = stack.last_mut() {
                        *bd += 1;
                    }
                    out.push('{');
                    i += 1;
                    continue;
                }
                if c == '}' {
                    if brace_depth == 0 {
                        stack.pop();
                        out.push(' ');
                    } else {
                        if let Some(MaskFrame::FExpr { brace_depth: bd }) = stack.last_mut() {
                            *bd -= 1;
                        }
                        out.push('}');
                    }
                    i += 1;
                    continue;
                }
                out.push(c);
                i += 1;
                continue;
            }
            None => {
                if c == '\'' || c == '"' {
                    let fstr = is_fstring_prefix(&chars, i);
                    if i + 2 < chars.len() && chars[i + 1] == c && chars[i + 2] == c {
                        stack.push(MaskFrame::Str {
                            quote: c,
                            triple: true,
                            is_fstring: fstr,
                        });
                        out.push(c);
                        out.push(c);
                        out.push(c);
                        i += 3;
                    } else {
                        stack.push(MaskFrame::Str {
                            quote: c,
                            triple: false,
                            is_fstring: fstr,
                        });
                        out.push(c);
                        i += 1;
                    }
                    continue;
                }
                out.push(c);
                i += 1;
            }
        }
    }
    out
}

fn extract_receiver_ident_before_dot(src: &str, dot_idx: usize) -> Option<&str> {
    let before = src[..dot_idx].trim_end();
    let start = before
        .char_indices()
        .rfind(|&(_, c)| !(c.is_ascii_alphanumeric() || c == '_'))
        .map(|(i, c)| i + c.len_utf8())
        .unwrap_or(0);
    let ident = &before[start..];
    if ident.is_empty() {
        None
    } else {
        Some(ident)
    }
}

fn is_simple_int_literal(expr: &str) -> bool {
    let e = expr.trim();
    let digits = e.strip_prefix('-').or_else(|| e.strip_prefix('+')).unwrap_or(e);
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

fn check_readonly_open_calls(src: &str) -> std::result::Result<(), String> {
    let open_re = &python_guard_regexes().open_re;
    let bytes = src.as_bytes();
    for m in open_re.find_iter(src) {
        let open_paren = m.end() - 1;
        // Extract balanced argument list inside `open(...)`
        let Some(args_slice) = extract_balanced_parens(src, open_paren) else {
            return Err("unclosed open() call".to_string());
        };
        let args = split_top_level_args(args_slice);
        // Check if this is `.open(...)` (dot prefix) vs builtin `open(path, mode=...)`.
        // Also distinguish unbound class method `Path.open(self, mode)` from bound `p.open(mode)`.
        let is_method = bytes[m.start()] == b'.';
        let is_unbound_path_open = is_method
            && matches!(
                extract_receiver_ident_before_dot(src, m.start()),
                Some(
                    "Path"
                        | "PosixPath"
                        | "WindowsPath"
                        | "PurePath"
                        | "PurePosixPath"
                        | "PureWindowsPath"
                )
            );
        let mut mode_expr: Option<&str> = None;
        let mut positional_count = 0usize;

        for (idx, raw_arg) in args.iter().enumerate() {
            let arg = raw_arg.trim();
            if arg.starts_with('*') {
                return Err(
                    "argument unpacking (*args/**kwargs) in open() is not allowed in read-only sandbox"
                        .to_string(),
                );
            }
            if let Some((k, v)) = arg.split_once('=') {
                if !v.starts_with('=') {
                    let key = k.trim();
                    if key == "opener" {
                        return Err(
                            "custom opener in open() is not allowed in read-only sandbox"
                                .to_string(),
                        );
                    }
                    if key == "mode" {
                        if mode_expr.is_some() {
                            return Err("duplicate mode argument in open()".to_string());
                        }
                        mode_expr = Some(v.trim());
                    }
                    continue;
                }
            }

            positional_count += 1;
            if (!is_method || is_unbound_path_open) && idx == 1 {
                // `open(path, mode)` or unbound `Path.open(self, mode)` -> mode is at idx 1
                mode_expr = Some(arg);
            } else if is_method && !is_unbound_path_open {
                if idx == 0 {
                    // Bound `Path(p).open(mode, buffering, ...)` -> mode is at idx 0
                    mode_expr = Some(arg);
                } else if idx == 1 && !is_simple_int_literal(arg) {
                    // Prevent unbound class aliases like `P = Path; P.open('r', 'w')` from passing mode at idx 1
                    return Err(
                        "non-integer buffering argument in .open() is not allowed in read-only sandbox"
                            .to_string(),
                    );
                }
            }
        }

        if positional_count > 6 {
            return Err("too many positional arguments in open()".to_string());
        }

        if let Some(expr) = mode_expr {
            let Some(lit) = parse_simple_string_literal(expr) else {
                return Err("dynamic open() mode is not allowed in read-only sandbox".to_string());
            };
            let mval = lit.trim();
            if mval.contains('w')
                || mval.contains('a')
                || mval.contains('x')
                || mval.contains('+')
                || !matches!(mval, "r" | "rt" | "tr" | "rb" | "br")
            {
                return Err(format!(
                    "write mode '{mval}' is not allowed in read-only sandbox"
                ));
            }
        }
    }
    Ok(())
}

fn extract_balanced_parens(s: &str, open_idx: usize) -> Option<&str> {
    let mut depth = 0usize;
    let mut in_squote = false;
    let mut in_dquote = false;
    let mut escaped = false;
    for (offset, ch) in s[open_idx..].char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && (in_squote || in_dquote) {
            escaped = true;
            continue;
        }
        if ch == '\'' && !in_dquote {
            in_squote = !in_squote;
            continue;
        }
        if ch == '"' && !in_squote {
            in_dquote = !in_dquote;
            continue;
        }
        if !in_squote && !in_dquote {
            if ch == '(' {
                depth += 1;
            } else if ch == ')' {
                depth -= 1;
                if depth == 0 {
                    return Some(&s[open_idx + 1..open_idx + offset]);
                }
            }
        }
    }
    None
}

fn split_top_level_args(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut in_squote = false;
    let mut in_dquote = false;
    let mut escaped = false;
    let mut start = 0usize;
    for (i, ch) in s.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && (in_squote || in_dquote) {
            escaped = true;
            continue;
        }
        if ch == '\'' && !in_dquote {
            in_squote = !in_squote;
            continue;
        }
        if ch == '"' && !in_squote {
            in_dquote = !in_dquote;
            continue;
        }
        if !in_squote && !in_dquote {
            match ch {
                '(' | '[' | '{' => depth += 1,
                ')' | ']' | '}' => depth = depth.saturating_sub(1),
                ',' if depth == 0 => {
                    out.push(&s[start..i]);
                    start = i + 1;
                }
                _ => {}
            }
        }
    }
    let tail = &s[start..];
    if !tail.trim().is_empty() {
        out.push(tail);
    }
    out
}

fn parse_simple_string_literal(expr: &str) -> Option<&str> {
    let e = expr.trim();
    if e.len() >= 2
        && ((e.starts_with('\'') && e.ends_with('\''))
            || (e.starts_with('"') && e.ends_with('"')))
    {
        let inner = &e[1..e.len() - 1];
        let q = e.chars().next().unwrap();
        if !inner.contains(q) {
            return Some(inner);
        }
    }
    None
}
