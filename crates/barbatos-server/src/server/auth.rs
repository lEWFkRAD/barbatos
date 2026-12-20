//! Control-plane authentication, security header validation, and overlay path policy.

use std::net::{IpAddr, Ipv6Addr, SocketAddr};
use std::path::{Path as FsPath, PathBuf};

use axum::http::{HeaderMap, StatusCode};
use axum::Json;
use barbatos_tir::{AuthDecision, TirSecurityGate};
use serde_json::Value;

use super::openai_error;

fn is_security_relevant_header(norm: &str) -> bool {
    norm == "host"
        || norm == "origin"
        || norm == "sec-fetch-site"
        || norm.starts_with("x-basalt-")
        || barbatos_tir::is_forwarding_header(norm)
}

/// Extract header pairs for security/auth evaluation.
/// Never silently drops non-UTF-8 security-relevant headers: fails closed immediately if any
/// `host`, `origin`, `sec-fetch-site`, `x-basalt-*`, or forwarding header (after `_` -> `-`)
/// has a non-UTF-8 value.
pub(super) fn extract_auth_header_pairs(
    headers: &HeaderMap,
) -> std::result::Result<Vec<(&str, &str)>, &'static str> {
    let mut pairs = Vec::with_capacity(headers.len());
    for (k, v) in headers.iter() {
        let raw_name = k.as_str();
        let norm = raw_name.trim().to_ascii_lowercase().replace('_', "-");
        match v.to_str() {
            Ok(vs) => pairs.push((raw_name, vs)),
            Err(_) => {
                if is_security_relevant_header(&norm) {
                    return Err("non-utf8 security-relevant header");
                }
            }
        }
    }
    Ok(pairs)
}

fn is_strict_loopback_host(raw: &str) -> bool {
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
        let Some((h, port)) = v.split_once(':') else {
            return false;
        };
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
        return barbatos_tir::is_strict_loopback(ip);
    }
    if let Ok(v6) = host.parse::<Ipv6Addr>() {
        return barbatos_tir::is_strict_loopback(IpAddr::V6(v6));
    }
    false
}

fn allow_unauth_loopback_control() -> bool {
    matches!(
        std::env::var("BARBATOS_ALLOW_UNAUTH_LOOPBACK_CONTROL")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("1") | Some("true") | Some("TRUE") | Some("yes")
    )
}

fn check_unauth_loopback_request(
    peer: Option<SocketAddr>,
    pairs: &[(&str, &str)],
) -> std::result::Result<(), &'static str> {
    let is_lb = peer
        .map(|p| barbatos_tir::is_strict_loopback(p.ip()))
        .unwrap_or(false);
    if !is_lb {
        return Err("non-loopback peer");
    }

    let mut host_headers: Vec<&str> = Vec::new();
    for &(k, v) in pairs {
        let norm = k.trim().to_ascii_lowercase().replace('_', "-");
        if barbatos_tir::is_forwarding_header(&norm) {
            return Err("forwarding header present");
        }
        if norm == "origin" {
            return Err("browser origin header present");
        }
        if norm == "sec-fetch-site" && !v.trim().eq_ignore_ascii_case("none") {
            return Err("cross-site sec-fetch-site header");
        }
        if norm == "host" {
            host_headers.push(v.trim());
        }
    }

    if !host_headers.is_empty()
        && (host_headers.len() != 1 || !is_strict_loopback_host(host_headers[0]))
    {
        return Err("invalid or non-loopback host header");
    }

    Ok(())
}

pub(crate) fn require_control_auth(
    security_gate: &TirSecurityGate,
    peer: Option<SocketAddr>,
    headers: &HeaderMap,
) -> std::result::Result<(), (StatusCode, Json<Value>)> {
    let pairs = match extract_auth_header_pairs(headers) {
        Ok(p) => p,
        Err(reason) => {
            tracing::warn!(peer = ?peer, reason, "control auth denied: invalid header");
            return Err(openai_error(
                StatusCode::FORBIDDEN,
                "authentication_error",
                "invalid_header",
                "control auth denied: invalid security header",
            ));
        }
    };

    if !security_gate.is_configured() {
        if !allow_unauth_loopback_control() {
            tracing::warn!(
                peer = ?peer,
                "control auth denied: kernel token not configured (set --tir-kernel-token-file or BARBATOS_ALLOW_UNAUTH_LOOPBACK_CONTROL=1)"
            );
            return Err(openai_error(
                StatusCode::FORBIDDEN,
                "authentication_error",
                "control_auth_unconfigured",
                "control endpoints require a configured kernel token",
            ));
        }
        if let Err(reason) = check_unauth_loopback_request(peer, &pairs) {
            tracing::warn!(peer = ?peer, reason, "unauthenticated loopback control request denied");
            return Err(openai_error(
                StatusCode::FORBIDDEN,
                "authentication_error",
                "control_auth_denied",
                format!("control auth denied: {reason}"),
            ));
        }
        tracing::warn!(
            peer = ?peer,
            "allowing unauthenticated loopback control request via BARBATOS_ALLOW_UNAUTH_LOOPBACK_CONTROL=1"
        );
        return Ok(());
    }

    match security_gate.authorize(peer.map(|p| p.ip()), pairs) {
        AuthDecision::Authorized { .. } => Ok(()),
        AuthDecision::Denied { reason } => {
            tracing::warn!(peer = ?peer, reason = reason.as_str(), "control auth denied");
            Err(openai_error(
                StatusCode::FORBIDDEN,
                "authentication_error",
                reason.as_str(),
                format!("control auth denied: {}", reason.as_str()),
            ))
        }
    }
}

pub(super) fn validate_overlay_path(raw: &FsPath) -> std::result::Result<PathBuf, &'static str> {
    let raw_str = raw.to_string_lossy();
    if raw_str.trim().is_empty() || raw_str.contains('\0') {
        return Err("overlay path must be non-empty");
    }
    if barbatos_tir::is_denied_sensitive_path(&raw_str) {
        return Err("overlay path is denied by sensitive-path policy");
    }

    let canon = std::fs::canonicalize(raw)
        .map_err(|_| "overlay path does not exist or cannot be resolved")?;
    let canon_str = canon.to_string_lossy();
    if barbatos_tir::is_denied_sensitive_path(&canon_str) {
        return Err("overlay path resolves to a denied sensitive path");
    }

    let meta = std::fs::metadata(&canon).map_err(|_| "overlay path metadata unavailable")?;
    if !meta.is_file() {
        return Err("overlay path must reference a regular file");
    }

    if let Ok(root_env) = std::env::var("BARBATOS_OVERLAY_ROOT") {
        let trimmed = root_env.trim();
        if !trimmed.is_empty() {
            let root_canon = std::fs::canonicalize(trimmed)
                .map_err(|_| "configured BARBATOS_OVERLAY_ROOT cannot be resolved")?;
            if !canon.starts_with(&root_canon) {
                return Err("overlay path is outside BARBATOS_OVERLAY_ROOT");
            }
            return Ok(canon);
        }
    }

    let mut allowed_roots: Vec<PathBuf> = Vec::new();
    if let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) {
        if let Ok(p) = std::fs::canonicalize(home) {
            allowed_roots.push(p);
        }
    }
    if std::env::var("BARBATOS_ALLOW_TMP_OVERLAY").as_deref() == Ok("1") {
        if let Ok(p) = std::fs::canonicalize(std::env::temp_dir()) {
            allowed_roots.push(p);
        }
        if let Ok(p) = std::fs::canonicalize("/tmp") {
            if !allowed_roots.contains(&p) {
                allowed_roots.push(p);
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        if let Ok(p) = std::fs::canonicalize(cwd) {
            if !allowed_roots.contains(&p) {
                allowed_roots.push(p);
            }
        }
    }

    if !allowed_roots.iter().any(|root| canon.starts_with(root)) {
        return Err("overlay path is outside allowed directories");
    }
    Ok(canon)
}
