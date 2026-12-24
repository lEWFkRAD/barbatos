//! Triple-locked Tier-1 security gate, loopback validation, and forwarding-header checks.

use std::net::{IpAddr, Ipv6Addr};
use std::path::Path;
use std::sync::OnceLock;

use anyhow::{bail, Context, Result};
use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use subtle::ConstantTimeEq;

use crate::fsm::TirMode;

use super::path::is_denied_sensitive_path;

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

    /// Whether `other` holds the same token as this gate (constant-time). Used at start-up to
    /// refuse a remote-worker token that is a copy of the host kernel token.
    pub fn same_token_as(&self, other: &TirSecurityGate) -> bool {
        match (
            self.expected_token.as_deref(),
            other.expected_token.as_deref(),
        ) {
            (Some(a), Some(b)) => self.constant_time_token_eq(a, b),
            _ => false,
        }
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
                        Some(port)
                            if !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) => {}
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
