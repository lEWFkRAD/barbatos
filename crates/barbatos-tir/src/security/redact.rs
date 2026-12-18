//! Secret and credential redaction for TIR tool outputs.

use std::sync::OnceLock;

use regex::Regex;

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
            Regex::new(
                r"(?s)-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----(?:.*?-----END [A-Z0-9 ]*PRIVATE KEY-----|.*)",
            )
            .unwrap(),
            Regex::new(
                r"(?s)-----BEGIN PGP PRIVATE KEY BLOCK-----(?:.*?-----END PGP PRIVATE KEY BLOCK-----|.*)",
            )
            .unwrap(),
            Regex::new(r"\bsk-[A-Za-z0-9_-]{16,}\b").unwrap(),
            Regex::new(r"\brk_(?:live|test)_[A-Za-z0-9]{16,}\b").unwrap(),
            Regex::new(r"\bpk_(?:live|test)_[A-Za-z0-9]{16,}\b").unwrap(),
            Regex::new(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b").unwrap(),
            Regex::new(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b").unwrap(),
            Regex::new(r"\bAKIA[0-9A-Z]{16}\b").unwrap(),
            Regex::new(r"\bhf_[A-Za-z0-9]{20,}\b").unwrap(),
            Regex::new(r"\bAIza[0-9A-Za-z_-]{30,}\b").unwrap(),
            Regex::new(r"\bxox[baprs]-[0-9A-Za-z-]{16,}\b").unwrap(),
            Regex::new(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")
                .unwrap(),
        ],
        url_creds_replace: Regex::new(r"([A-Za-z][A-Za-z0-9+.-]*://)[^:\s/@]+:[^@\s/]+@").unwrap(),
        bearer_replace: Regex::new(r"(?i)\b(Bearer|Basic|Token)\s+([A-Za-z0-9_\-./+=]{12,})")
            .unwrap(),
        kv_replace: Regex::new(
            r#"(?i)(['"]?)([A-Za-z0-9_-]*(?:api[_-]?key|secret[_-]?key|auth[_-]?key|private[_-]?key|access[_-]?key|secret|token|password|passwd))\b(['"]?)\s*([:=])\s*['"]?([A-Za-z0-9_\-./+=@:!$%*?&]{12,})['"]?"#,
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
