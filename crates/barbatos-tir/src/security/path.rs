//! Sensitive-path deny-listing and symlink-escape defense-in-depth.

use std::path::Path;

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
        if (pair[0] == "etc" && matches!(pair[1].as_str(), "shadow" | "gshadow" | "master.passwd"))
            || (pair[0] == ".docker" && pair[1] == "config.json")
        {
            return true;
        }
    }
    if comps.first().map(String::as_str) == Some("proc") {
        let leaf = comps.last().map(String::as_str);
        let third = comps.get(2).map(String::as_str);
        if matches!(
            leaf,
            Some("environ" | "cmdline" | "maps" | "mem" | "auxv" | "mountinfo" | "status")
        ) || matches!(
            third,
            Some("environ" | "cmdline" | "maps" | "mem" | "fd" | "root" | "auxv" | "mountinfo")
        ) {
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

    // Best-effort symlink resolution walking upward through existing ancestors so multi-level
    // non-existent suffixes beneath a symlink pointing to a sensitive dir (e.g. link/a/b -> ~/.ssh/a/b)
    // are still resolved and caught.
    if let Ok(canon) = std::fs::canonicalize(&expanded) {
        if check_path_components(&canon) {
            return true;
        }
    } else {
        let mut probe = expanded.clone();
        let mut suffix: Vec<std::ffi::OsString> = Vec::new();
        while let Some(name) = probe.file_name().map(|n| n.to_os_string()) {
            suffix.push(name);
            if !probe.pop() || probe.as_os_str().is_empty() {
                break;
            }
            if let Ok(canon_anc) = std::fs::canonicalize(&probe) {
                let mut resolved = canon_anc;
                for part in suffix.iter().rev() {
                    resolved.push(part);
                }
                if check_path_components(&resolved) {
                    return true;
                }
                break;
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
