//! Triple-locked Tier-1 security gate, secret redaction, and strictly read-only
//! command / code classifiers for Kiln's native in-loop TIR kernel.
//!
//! Security invariants:
//! - Tier 0 (`python_calc`, `calc`, `tax_lookup`, `ctx_grep`, `ctx_lines`, `ctx_info`)
//!   is stateless/public and safe for remote callers.
//! - Tier 1 (`fs_inspect`, `kb_recall`, `sys_probe`, `fork_think`, `sandbox_*`, and
//!   read-only interception of outer tools) STRICTLY requires ALL THREE locks:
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
    "io",
    "itertools",
    "json",
    "math",
    "mpmath",
    "operator",
    "random",
    "re",
    "statistics",
    "string",
    "sympy",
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

impl TirSecurityGate {
    /// Create a gate with Tier 1 disabled (all Tier-1 requests will be denied).
    pub fn disabled() -> Self {
        Self {
            expected_token: None,
            hmac_key: *b"kiln-tir-kernel-gate-hmac-v1-key",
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
                hmac_key: *b"kiln-tir-kernel-gate-hmac-v1-key",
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
                given_token = Some(val.to_string());
            } else if norm == "x-basalt-tir" {
                requested_mode = TirMode::parse_str(val);
            } else if norm == "x-basalt-cwd" && !val.is_empty() {
                cwd = Some(val.to_string());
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
    if host == "localhost" || host == "0.0.0.0" || host == "::" {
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
    kv_replace: Regex,
}

fn secret_regexes() -> &'static SecretRegexes {
    static REGEXES: OnceLock<SecretRegexes> = OnceLock::new();
    REGEXES.get_or_init(|| SecretRegexes {
        full_replace: vec![
            Regex::new(r"(?s)-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----").unwrap(),
            Regex::new(r"\bsk-[A-Za-z0-9_-]{16,}\b").unwrap(),
            Regex::new(r"\brk_(?:live|test)_[A-Za-z0-9]{16,}\b").unwrap(),
            Regex::new(r"\bpk_(?:live|test)_[A-Za-z0-9]{16,}\b").unwrap(),
            Regex::new(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b").unwrap(),
            Regex::new(r"\bAIza[0-9A-Za-z_-]{30,}\b").unwrap(),
            Regex::new(r"\bxox[baprs]-[0-9A-Za-z-]{16,}\b").unwrap(),
        ],
        kv_replace: Regex::new(
            r"(?i)\b(api[_-]?key|secret|token|password|bearer)\s*([:=])\s*['\x22]?([A-Za-z0-9_\-./+=]{20,})['\x22]?",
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
    rx.kv_replace.replace_all(&out, "$1=[REDACTED]").into_owned()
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

/// Returns true if a path references a sensitive directory or secret filename pattern.
pub fn is_denied_sensitive_path(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return true;
    }
    let p = Path::new(trimmed);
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
    if let Some(leaf) = comps.last() {
        for pat in DENIED_FILE_GLOBS {
            if glob_match_ci(pat, leaf) {
                return true;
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

fn shell_meta_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[;&><`\n\r]|\|\||\$\(|\$\{").unwrap())
}

fn unit_name_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[A-Za-z0-9@._:-]{1,128}$").unwrap())
}

fn git_rev_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[A-Za-z0-9._~^/@-]{1,80}$").unwrap())
}

fn split_pipe_outside_quotes(cmd: &str) -> Option<Vec<String>> {
    let mut parts = Vec::new();
    let mut buf = String::new();
    let mut in_squote = false;
    let mut in_dquote = false;
    let mut escaped = false;
    for ch in cmd.chars() {
        if escaped {
            buf.push(ch);
            escaped = false;
            continue;
        }
        if ch == '\\' && !in_squote {
            buf.push(ch);
            escaped = true;
            continue;
        }
        if ch == '\'' && !in_dquote {
            in_squote = !in_squote;
            buf.push(ch);
            continue;
        }
        if ch == '"' && !in_squote {
            in_dquote = !in_dquote;
            buf.push(ch);
            continue;
        }
        if ch == '|' && !in_squote && !in_dquote {
            parts.push(std::mem::take(&mut buf));
            continue;
        }
        buf.push(ch);
    }
    if in_squote || in_dquote || escaped {
        return None;
    }
    parts.push(buf);
    Some(parts)
}

fn shlex_split(input: &str) -> Option<Vec<String>> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut in_squote = false;
    let mut in_dquote = false;
    let mut escaped = false;

    for ch in input.chars() {
        if escaped {
            current.push(ch);
            in_token = true;
            escaped = false;
            continue;
        }
        if ch == '\\' && !in_squote {
            escaped = true;
            in_token = true;
            continue;
        }
        if ch == '\'' && !in_dquote {
            in_squote = !in_squote;
            in_token = true;
            continue;
        }
        if ch == '"' && !in_squote {
            in_dquote = !in_dquote;
            in_token = true;
            continue;
        }
        if ch.is_ascii_whitespace() && !in_squote && !in_dquote {
            if in_token {
                tokens.push(std::mem::take(&mut current));
                in_token = false;
            }
            continue;
        }
        current.push(ch);
        in_token = true;
    }
    if in_squote || in_dquote || escaped {
        return None;
    }
    if in_token {
        tokens.push(current);
    }
    Some(tokens)
}

fn basename(s: &str) -> &str {
    Path::new(s)
        .file_name()
        .and_then(|o| o.to_str())
        .unwrap_or(s)
}

fn parse_pipe_filter(stage2_cmd: &str) -> Option<Value> {
    let toks = shlex_split(stage2_cmd.trim())?;
    if toks.is_empty() {
        return None;
    }
    let bin = basename(&toks[0]);
    let args = &toks[1..];
    match bin {
        "head" | "tail" => {
            let mut n: usize = 40;
            let mut i = 0;
            while i < args.len() {
                let a = args[i].as_str();
                if matches!(a, "-n" | "--lines")
                    && i + 1 < args.len()
                    && args[i + 1].bytes().all(|b| b.is_ascii_digit())
                {
                    n = args[i + 1].parse::<usize>().ok()?.min(200);
                    i += 2;
                } else if let Some(rest) = a.strip_prefix("-n") {
                    if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                        n = rest.parse::<usize>().ok()?.min(200);
                        i += 1;
                    } else {
                        return None;
                    }
                } else {
                    let rest = a.strip_prefix('-')?;
                    if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                        n = rest.parse::<usize>().ok()?.min(200);
                        i += 1;
                    } else {
                        return None;
                    }
                }
            }
            Some(json!({ "op": bin, "n": n }))
        }
        "wc" => {
            if args
                .iter()
                .all(|a| matches!(a.as_str(), "-l" | "-w" | "-c" | "-m"))
            {
                let flags: Vec<&str> = if args.is_empty() {
                    vec!["-l", "-w", "-c"]
                } else {
                    args.iter().map(String::as_str).collect()
                };
                Some(json!({ "op": "wc", "flags": flags }))
            } else {
                None
            }
        }
        "sort" => {
            if args
                .iter()
                .all(|a| matches!(a.as_str(), "-r" | "-u" | "-f" | "-n"))
            {
                Some(json!({
                    "op": "sort",
                    "reverse": args.iter().any(|a| a == "-r"),
                    "unique": args.iter().any(|a| a == "-u"),
                    "ignore_case": args.iter().any(|a| a == "-f"),
                    "numeric": args.iter().any(|a| a == "-n"),
                }))
            } else {
                None
            }
        }
        "uniq" => {
            if args.iter().all(|a| matches!(a.as_str(), "-c" | "-i")) {
                Some(json!({
                    "op": "uniq",
                    "count": args.iter().any(|a| a == "-c"),
                    "ignore_case": args.iter().any(|a| a == "-i"),
                }))
            } else {
                None
            }
        }
        "grep" | "rg" => {
            if args
                .iter()
                .any(|a| FORBIDDEN_GREP_FLAGS.contains(&a.as_str()) || a.starts_with("--pre="))
            {
                return None;
            }
            let mut ignore_case = false;
            let mut invert = false;
            let mut pos = Vec::new();
            for a in args {
                match a.as_str() {
                    "-i" | "--ignore-case" => ignore_case = true,
                    "-v" | "--invert-match" => invert = true,
                    "-E" | "-F" | "-n" | "-H" | "--color=never" => {}
                    s if s.starts_with('-') => return None,
                    _ => pos.push(a.as_str()),
                }
            }
            if pos.len() != 1 {
                return None;
            }
            Some(json!({
                "op": "grep",
                "pattern": pos[0],
                "ignore_case": ignore_case,
                "invert": invert,
            }))
        }
        _ => None,
    }
}

/// Classify a `terminal` shell command into a structured Tier-1 worker RPC if and ONLY if it is
/// strictly read-only. Returns `None` for any mutation, redirect (`>`, `<`), chain (`;`, `&&`, `||`),
/// subshell (`$(...)`, backticks), unknown binary, or sensitive path — ensuring it ALWAYS passes
/// cleanly through to the outer harness (Modesty).
pub fn classify_readonly_terminal(command: &str, cwd: Option<&str>) -> Option<ReadOnlyRpc> {
    let cmd_trimmed = command.trim();
    if cmd_trimmed.is_empty() || cmd_trimmed.len() > 1000 {
        return None;
    }
    if shell_meta_re().is_match(cmd_trimmed) {
        return None;
    }

    let parts = split_pipe_outside_quotes(cmd_trimmed)?;
    if parts.len() > 2 {
        return None;
    }
    let (stage1, pipe_filter) = if parts.len() == 2 {
        let pf = parse_pipe_filter(&parts[1])?;
        let s1 = parts[0].trim();
        if s1.is_empty() {
            return None;
        }
        (s1, Some(pf))
    } else {
        (cmd_trimmed, None)
    };

    let tokens = shlex_split(stage1)?;
    if tokens.is_empty() {
        return None;
    }

    let wrap = |method: &str, mut params: Value| -> Option<ReadOnlyRpc> {
        if let Some(c) = cwd {
            if let Some(obj) = params.as_object_mut() {
                obj.entry("cwd".to_string())
                    .or_insert_with(|| Value::String(c.to_string()));
            }
        }
        if let Some(pf) = pipe_filter.clone() {
            if let Some(obj) = params.as_object_mut() {
                obj.insert("pipe_filter".to_string(), pf);
            }
        }
        Some(ReadOnlyRpc {
            method: method.to_string(),
            params,
        })
    };

    let bin = basename(&tokens[0]);
    let args = &tokens[1..];
    let default_target = cwd.unwrap_or(".");

    match bin {
        "ls" => {
            let paths: Vec<&str> = args
                .iter()
                .filter(|a| !a.starts_with('-'))
                .map(String::as_str)
                .collect();
            if paths.len() > 1 {
                return None;
            }
            let target = paths.first().copied().unwrap_or(default_target);
            if is_denied_sensitive_path(target) {
                return None;
            }
            let show_hidden = args
                .iter()
                .any(|a| a.starts_with('-') && (a == "--all" || a[1..].contains('a')));
            wrap(
                "fs_inspect",
                json!({ "op": "ls", "path": target, "show_hidden": show_hidden }),
            )
        }
        "cat" | "head" | "tail" | "wc" => {
            let mut n_lines: Option<usize> = None;
            let mut paths: Vec<&str> = Vec::new();
            let mut i = 0;
            while i < args.len() {
                let a = args[i].as_str();
                if matches!(a, "-n" | "--lines")
                    && i + 1 < args.len()
                    && args[i + 1].bytes().all(|b| b.is_ascii_digit())
                {
                    n_lines = args[i + 1].parse::<usize>().ok();
                    i += 2;
                    continue;
                }
                if let Some(rest) = a.strip_prefix("-n") {
                    if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                        n_lines = rest.parse::<usize>().ok();
                        i += 1;
                        continue;
                    }
                }
                if bin == "wc" && matches!(a, "-l" | "-w" | "-c" | "-m") {
                    i += 1;
                    continue;
                }
                if a.starts_with('-') {
                    return None;
                }
                paths.push(a);
                i += 1;
            }
            if paths.len() != 1 {
                return None;
            }
            let target = paths[0];
            if is_denied_sensitive_path(target) {
                return None;
            }
            let max_read = 160usize;
            match bin {
                "wc" => wrap("fs_inspect", json!({ "op": "stat", "path": target })),
                "head" => {
                    let end = n_lines.unwrap_or(40).min(max_read).max(1);
                    wrap(
                        "fs_inspect",
                        json!({ "op": "read_lines", "path": target, "start_line": 1, "end_line": end }),
                    )
                }
                "tail" => {
                    let cnt = n_lines.unwrap_or(40).min(max_read).max(1);
                    wrap(
                        "fs_inspect",
                        json!({ "op": "read_lines", "path": target, "tail_lines": cnt }),
                    )
                }
                _ => wrap(
                    "fs_inspect",
                    json!({ "op": "read_lines", "path": target, "start_line": 1, "end_line": max_read }),
                ),
            }
        }
        "rg" | "grep" => {
            if args
                .iter()
                .any(|a| FORBIDDEN_GREP_FLAGS.contains(&a.as_str()) || a.starts_with("--pre="))
            {
                return None;
            }
            let mut ignore_case = false;
            let mut fixed = false;
            let mut glob: Option<&str> = None;
            let mut positional: Vec<&str> = Vec::new();
            let mut i = 0;
            while i < args.len() {
                let a = args[i].as_str();
                match a {
                    "-i" | "--ignore-case" => ignore_case = true,
                    "-F" | "--fixed-strings" => fixed = true,
                    "-n" | "-r" | "-R" | "-rn" | "-nr" | "-in" | "-ni" | "-rni" | "-rin"
                    | "-nri" | "-H" | "--line-number" | "--no-heading" => {
                        if a[1..].contains('i') {
                            ignore_case = true;
                        }
                    }
                    "-g" | "--glob" | "--include" if i + 1 < args.len() => {
                        glob = Some(args[i + 1].as_str());
                        i += 2;
                        continue;
                    }
                    s if s.starts_with('-') => return None,
                    _ => positional.push(a),
                }
                i += 1;
            }
            if positional.is_empty() || positional.len() > 2 {
                return None;
            }
            let pattern = positional[0];
            let target = positional.get(1).copied().unwrap_or(default_target);
            if is_denied_sensitive_path(target) {
                return None;
            }
            wrap(
                "fs_inspect",
                json!({
                    "op": "rg",
                    "path": target,
                    "pattern": pattern,
                    "ignore_case": ignore_case,
                    "fixed_strings": fixed,
                    "glob": glob,
                }),
            )
        }
        "find" => {
            if args
                .iter()
                .any(|a| FORBIDDEN_FIND_FLAGS.contains(&a.as_str()))
            {
                return None;
            }
            let mut target_arg: Option<&str> = None;
            let mut name_glob: Option<&str> = None;
            let mut max_depth: usize = 4;
            let mut file_type: Option<&str> = None;
            let mut i = 0;
            if let Some(first) = args.first() {
                if !first.starts_with('-') {
                    target_arg = Some(first.as_str());
                    i = 1;
                }
            }
            while i < args.len() {
                let a = args[i].as_str();
                if matches!(a, "-name" | "-iname") && i + 1 < args.len() {
                    name_glob = Some(args[i + 1].as_str());
                    i += 2;
                } else if a == "-maxdepth"
                    && i + 1 < args.len()
                    && args[i + 1].bytes().all(|b| b.is_ascii_digit())
                {
                    max_depth = args[i + 1].parse::<usize>().ok()?.min(8);
                    i += 2;
                } else if a == "-type"
                    && i + 1 < args.len()
                    && matches!(args[i + 1].as_str(), "f" | "d")
                {
                    file_type = Some(args[i + 1].as_str());
                    i += 2;
                } else {
                    return None;
                }
            }
            let target = target_arg.unwrap_or(default_target);
            if is_denied_sensitive_path(target) {
                return None;
            }
            let mut params = json!({
                "op": "find",
                "path": target,
                "glob": name_glob.unwrap_or("*"),
                "max_depth": max_depth,
            });
            if let Some(ft) = file_type {
                params["file_type"] = Value::String(ft.to_string());
            }
            wrap("fs_inspect", params)
        }
        "git" => {
            if args.is_empty()
                || args.iter().any(|a| {
                    matches!(
                        a.as_str(),
                        "-c" | "--config-env" | "--exec-path" | "--git-dir" | "--work-tree"
                    )
                })
            {
                return None;
            }
            let mut repo_dir = default_target;
            let mut idx = 0;
            if args[0] == "-C" && args.len() >= 3 {
                repo_dir = args[1].as_str();
                if is_denied_sensitive_path(repo_dir) {
                    return None;
                }
                idx = 2;
            }
            if idx >= args.len() {
                return None;
            }
            let sub = args[idx].as_str();
            let rest = &args[idx + 1..];
            match sub {
                "status" => wrap(
                    "sys_probe",
                    json!({ "probe": "git_status", "target": repo_dir }),
                ),
                "branch" => {
                    if rest.iter().all(|r| {
                        matches!(
                            r.as_str(),
                            "--show-current" | "-a" | "--all" | "-r" | "--list" | "-v" | "-vv"
                        )
                    }) {
                        wrap(
                            "sys_probe",
                            json!({
                                "probe": "git_branch",
                                "target": repo_dir,
                                "show_current": rest.iter().any(|r| r == "--show-current"),
                            }),
                        )
                    } else {
                        None
                    }
                }
                "rev-parse" => {
                    let r: Vec<&str> = rest.iter().map(String::as_str).collect();
                    if r == ["--abbrev-ref", "HEAD"]
                        || r == ["HEAD"]
                        || r == ["--short", "HEAD"]
                    {
                        wrap(
                            "sys_probe",
                            json!({ "probe": "git_branch", "target": repo_dir, "show_current": true }),
                        )
                    } else {
                        None
                    }
                }
                "show" => {
                    if rest
                        .iter()
                        .any(|r| r.starts_with("--output") || r.starts_with("--ext-diff"))
                    {
                        return None;
                    }
                    let revs: Vec<&str> = rest
                        .iter()
                        .filter(|r| !r.starts_with('-'))
                        .map(String::as_str)
                        .collect();
                    if revs.len() > 1 {
                        return None;
                    }
                    let rev = revs.first().copied().unwrap_or("HEAD");
                    if !git_rev_re().is_match(rev) {
                        return None;
                    }
                    wrap(
                        "sys_probe",
                        json!({
                            "probe": "git_show",
                            "target": repo_dir,
                            "rev": rev,
                            "stat_only": rest.iter().any(|r| r == "--stat"),
                        }),
                    )
                }
                "log" => {
                    let mut n: usize = 15;
                    let mut j = 0;
                    while j < rest.len() {
                        let tok = rest[j].as_str();
                        if tok == "-n"
                            && j + 1 < rest.len()
                            && rest[j + 1].bytes().all(|b| b.is_ascii_digit())
                        {
                            n = rest[j + 1].parse::<usize>().ok()?.min(30);
                            j += 2;
                            continue;
                        } else if let Some(d) = tok.strip_prefix('-') {
                            if !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()) {
                                n = d.parse::<usize>().ok()?.min(30);
                            }
                        }
                        j += 1;
                    }
                    wrap(
                        "sys_probe",
                        json!({ "probe": "git_log", "target": repo_dir, "lines": n }),
                    )
                }
                "diff" => {
                    if rest
                        .iter()
                        .any(|r| r.starts_with("--output") || r.starts_with("--ext-diff"))
                    {
                        return None;
                    }
                    wrap(
                        "sys_probe",
                        json!({
                            "probe": "git_diff",
                            "target": repo_dir,
                            "stat_only": rest.iter().any(|r| r == "--stat"),
                        }),
                    )
                }
                // All mutating git subcommands (commit, push, pull, reset, checkout, add, rm, etc.) pass through!
                _ => None,
            }
        }
        "systemctl" => {
            let user_mode = args.iter().any(|a| a == "--user");
            let clean: Vec<&str> = args
                .iter()
                .filter(|a| !matches!(a.as_str(), "--user" | "--no-pager" | "-l" | "--full"))
                .map(String::as_str)
                .collect();
            if clean.len() == 2
                && matches!(clean[0], "status" | "is-active")
                && unit_name_re().is_match(clean[1])
            {
                wrap(
                    "sys_probe",
                    json!({ "probe": "systemctl_status", "target": clean[1], "user": user_mode }),
                )
            } else {
                None
            }
        }
        "journalctl" => {
            let user_mode = args.iter().any(|a| a == "--user");
            let mut unit: Option<&str> = None;
            let mut n: usize = 40;
            let mut i = 0;
            while i < args.len() {
                let a = args[i].as_str();
                if matches!(a, "--user" | "--no-pager" | "-e") {
                    i += 1;
                } else if matches!(a, "-u" | "--unit") && i + 1 < args.len() {
                    unit = Some(args[i + 1].as_str());
                    i += 2;
                } else if matches!(a, "-n" | "--lines")
                    && i + 1 < args.len()
                    && args[i + 1].bytes().all(|b| b.is_ascii_digit())
                {
                    n = args[i + 1].parse::<usize>().ok()?.min(80);
                    i += 2;
                } else {
                    return None;
                }
            }
            let u = unit?;
            if unit_name_re().is_match(u) {
                wrap(
                    "sys_probe",
                    json!({ "probe": "journalctl_tail", "target": u, "user": user_mode, "lines": n }),
                )
            } else {
                None
            }
        }
        "nvidia-smi" if args.is_empty() => wrap("sys_probe", json!({ "probe": "nvidia_smi" })),
        "df" if args
            .iter()
            .all(|a| matches!(a.as_str(), "-h" | "-T" | "--human-readable")) =>
        {
            wrap("sys_probe", json!({ "probe": "df" }))
        }
        "free" if args
            .iter()
            .all(|a| matches!(a.as_str(), "-h" | "-m" | "-g")) =>
        {
            wrap("sys_probe", json!({ "probe": "free" }))
        }
        _ => None,
    }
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
    semi_import_re: Regex,
    dunder_re: Regex,
    attr_re: Regex,
    ident_re: Regex,
    open_re: Regex,
}

fn python_guard_regexes() -> &'static PythonGuardRegexes {
    static RE: OnceLock<PythonGuardRegexes> = OnceLock::new();
    RE.get_or_init(|| PythonGuardRegexes {
        import_re: Regex::new(r"(?m)^\s*import\s+([^\n;#]+)").unwrap(),
        from_import_re: Regex::new(r"(?m)^\s*from\s+(\.*)(\S*)\s+import\b").unwrap(),
        semi_import_re: Regex::new(r";\s*(?:import|from)\s+([A-Za-z0-9_.]+)").unwrap(),
        dunder_re: Regex::new(r"\b__[A-Za-z0-9_]+__\b").unwrap(),
        attr_re: Regex::new(r"\.([A-Za-z_][A-Za-z0-9_]*)").unwrap(),
        ident_re: Regex::new(r"\b([A-Za-z_][A-Za-z0-9_]*)\b").unwrap(),
        open_re: Regex::new(r"(?:\.|^|[^A-Za-z0-9_])open\s*\(").unwrap(),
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

    // 1. Validate all `import ...` and `from ... import ...` statements
    for cap in rx.import_re.captures_iter(&code_no_comments) {
        for item in cap[1].split(',') {
            let mod_name = item.split_whitespace().next().unwrap_or("").trim();
            let root = mod_name.split('.').next().unwrap_or("");
            if !root.is_empty() && !allowed_mods.contains(root) {
                return Err(format!("import of '{mod_name}' is not allowed"));
            }
        }
    }

    for cap in rx.from_import_re.captures_iter(&code_no_comments) {
        if !cap[1].is_empty() {
            return Err("relative imports are not allowed".to_string());
        }
        let mod_name = &cap[2];
        let root = mod_name.split('.').next().unwrap_or("");
        if !allowed_mods.contains(root) {
            return Err(format!("import from '{mod_name}' is not allowed"));
        }
    }

    // Also catch semicolon-separated inline imports like `x = 1; import os`
    for cap in rx.semi_import_re.captures_iter(&code_no_comments) {
        let mod_name = &cap[1];
        let root = mod_name.split('.').next().unwrap_or("");
        if !allowed_mods.contains(root) {
            return Err(format!("import of '{mod_name}' is not allowed"));
        }
    }

    // 2. Check blocked builtins / identifiers outside string literals
    let stripped_strings = mask_python_strings(&code_no_comments);

    // Block dunder identifiers like `__builtins__`, `__subclasses__`
    if let Some(m) = rx.dunder_re.find(&stripped_strings) {
        return Err(format!("dunder identifier '{}' is not allowed", m.as_str()));
    }

    for cap in rx.attr_re.captures_iter(&stripped_strings) {
        let attr = &cap[1];
        if attr.starts_with("__") || attr == "format_map" {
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

    // 3. In Tier-1 read-only mode, verify every `open(...)` / `.open(...)` call uses ONLY read-only modes
    if allow_tier1_ro {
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

/// Replace contents of Python string literals with spaces so identifier regexes do not false-positive
/// on words inside strings (while keeping newlines and quotes intact).
fn mask_python_strings(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let chars: Vec<char> = src.chars().collect();
    let mut i = 0;
    let mut quote: Option<char> = None;
    let mut triple = false;
    while i < chars.len() {
        let c = chars[i];
        if let Some(q) = quote {
            if c == '\\' && i + 1 < chars.len() {
                out.push(' ');
                out.push(' ');
                i += 2;
                continue;
            }
            if triple {
                if c == q && i + 2 < chars.len() && chars[i + 1] == q && chars[i + 2] == q {
                    out.push(q);
                    out.push(q);
                    out.push(q);
                    i += 3;
                    quote = None;
                    triple = false;
                    continue;
                }
            } else if c == q {
                out.push(q);
                i += 1;
                quote = None;
                continue;
            }
            out.push(if c == '\n' { '\n' } else { ' ' });
            i += 1;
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
        // Check if this is `Path.open(...)` (dot prefix) vs builtin `open(path, mode=...)`
        let is_method = bytes[m.start()] == b'.';
        let mut mode_expr: Option<&str> = None;

        for (idx, raw_arg) in args.iter().enumerate() {
            let arg = raw_arg.trim();
            if let Some((k, v)) = arg.split_once('=') {
                if k.trim() == "mode" && !v.starts_with('=') {
                    mode_expr = Some(v.trim());
                }
            } else if (!is_method && idx == 1) || (is_method && idx == 0) {
                // For `open(path, mode)` -> idx 1; for `Path(p).open(mode)` -> idx 0
                mode_expr = Some(arg);
            }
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
