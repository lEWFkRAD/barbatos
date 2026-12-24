//! Strictly read-only shell/terminal command and chain classifier (matches `tir_policy.py`).

use std::path::Path;
use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::path::{is_denied_sensitive_path, is_denied_sensitive_path_in_cwd};

/// Forbidden `find` flags that mutate or execute commands.
const FORBIDDEN_FIND_FLAGS: &[&str] = &[
    "-exec", "-execdir", "-ok", "-okdir", "-delete", "-fls", "-fprint", "-fprint0", "-fprintf",
];

/// Forbidden `grep` / `rg` flags that execute preprocessors or read arbitrary pattern files.
const FORBIDDEN_GREP_FLAGS: &[&str] = &["--pre", "--pre-glob", "-f", "--file"];

/// Most paths one read-only `grep`/`rg` may name. Must match `RG_MAX_PATHS` in `tir_worker.py`.
const MAX_GREP_PATHS: usize = 8;
/// Largest `-A/-B/-C` value taken in-loop. Must match `RG_MAX_CONTEXT` in `tir_worker.py`.
const MAX_GREP_CONTEXT: usize = 40;

/// Parse a `grep -A/-B/-C` line count. Larger or malformed values are not clamped: the
/// command goes to the outer harness so its output is never silently different.
fn parse_grep_context(raw: &str) -> Option<usize> {
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    raw.parse::<usize>().ok().filter(|n| *n <= MAX_GREP_CONTEXT)
}

/// Structured worker RPC produced when a `terminal` command is provably read-only.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReadOnlyRpc {
    pub method: String,
    pub params: Value,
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
fn has_unquoted_shell_meta(cmd: &str) -> bool {
    let bytes = cmd.as_bytes();
    let mut in_squote = false;
    let mut in_dquote = false;
    let mut escaped = false;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' || b == b'\r' {
            return true;
        }
        if escaped {
            escaped = false;
            i += 1;
            continue;
        }
        if b == b'\\' && !in_squote {
            escaped = true;
            i += 1;
            continue;
        }
        if b == b'\'' && !in_dquote {
            in_squote = !in_squote;
            i += 1;
            continue;
        }
        if b == b'"' && !in_squote {
            in_dquote = !in_dquote;
            i += 1;
            continue;
        }
        if !in_squote {
            if b == b'`' {
                return true;
            }
            if b == b'$' && matches!(bytes.get(i + 1), Some(b'(' | b'{')) {
                return true;
            }
        }
        if !in_squote && !in_dquote {
            if matches!(b, b';' | b'&' | b'>' | b'<') {
                return true;
            }
            if b == b'|' && bytes.get(i + 1) == Some(&b'|') {
                return true;
            }
        }
        i += 1;
    }
    in_squote || in_dquote || escaped
}

/// Split a compound shell command on top-level `;` or `&&` outside quotes.
/// Returns `None` if the command contains newlines, unbalanced quotes, `||`, single background `&`,
/// backticks/`$(`/`${` outside single quotes, or more than 8 segments.
fn split_chain_outside_quotes(cmd: &str) -> Option<Vec<String>> {
    let bytes = cmd.as_bytes();
    let mut parts = Vec::new();
    let mut buf = String::new();
    let mut in_squote = false;
    let mut in_dquote = false;
    let mut escaped = false;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' || b == b'\r' {
            return None;
        }
        if escaped {
            let c = cmd[i..].chars().next()?;
            buf.push(c);
            escaped = false;
            i += c.len_utf8();
            continue;
        }
        if b == b'\\' && !in_squote {
            buf.push('\\');
            escaped = true;
            i += 1;
            continue;
        }
        if b == b'\'' && !in_dquote {
            in_squote = !in_squote;
            buf.push('\'');
            i += 1;
            continue;
        }
        if b == b'"' && !in_squote {
            in_dquote = !in_dquote;
            buf.push('"');
            i += 1;
            continue;
        }
        if !in_squote && (b == b'`' || (b == b'$' && matches!(bytes.get(i + 1), Some(b'(' | b'{'))))
        {
            return None;
        }
        if !in_squote && !in_dquote {
            if b == b';' {
                let seg = std::mem::take(&mut buf).trim().to_string();
                if !seg.is_empty() {
                    parts.push(seg);
                    if parts.len() > 8 {
                        return None;
                    }
                }
                i += 1;
                continue;
            }
            if b == b'&' {
                if bytes.get(i + 1) == Some(&b'&') {
                    let seg = std::mem::take(&mut buf).trim().to_string();
                    if seg.is_empty() {
                        return None;
                    }
                    parts.push(seg);
                    if parts.len() > 8 {
                        return None;
                    }
                    i += 2;
                    continue;
                }
                // Allow `2>&1` inside a segment; reject background `&` anywhere else.
                let is_stderr_dup = i >= 2
                    && bytes[i - 2] == b'2'
                    && bytes[i - 1] == b'>'
                    && bytes.get(i + 1) == Some(&b'1');
                if !is_stderr_dup {
                    return None;
                }
            }
            if b == b'|' && bytes.get(i + 1) == Some(&b'|') {
                return None;
            }
        }
        let c = cmd[i..].chars().next()?;
        buf.push(c);
        i += c.len_utf8();
    }
    if in_squote || in_dquote || escaped {
        return None;
    }
    let tail = buf.trim().to_string();
    if !tail.is_empty() {
        parts.push(tail);
    }
    if parts.is_empty() || parts.len() > 8 {
        return None;
    }
    Some(parts)
}

/// Returns `true` if a chain segment is a harmless literal separator `echo` (e.g. `echo ---`,
/// `echo "=== assets ==="`, `echo`) with no redirections, pipes, or expansions.
fn is_harmless_echo_separator(seg: &str) -> bool {
    if has_unquoted_shell_meta(seg) || seg.contains('|') {
        return false;
    }
    let Some(toks) = shlex_split(seg) else {
        return false;
    };
    if toks.is_empty() || basename(&toks[0]) != "echo" {
        return false;
    }
    toks[1..]
        .iter()
        .all(|a| !a.contains('$') && !a.contains('`'))
}

/// Parse a standalone safe `cd <dir>` segment and return the resolved effective cwd.
fn parse_safe_cd_segment(seg: &str, base_cwd: Option<&str>) -> Option<String> {
    if has_unquoted_shell_meta(seg) || seg.contains('|') {
        return None;
    }
    let toks = shlex_split(seg)?;
    if toks.len() != 2 || toks[0] != "cd" {
        return None;
    }
    let dir = toks[1].as_str();
    if dir.is_empty()
        || dir.starts_with('-')
        || dir.contains('*')
        || dir.contains('?')
        || dir.contains('$')
        || is_denied_sensitive_path_in_cwd(dir, base_cwd)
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
    if is_denied_sensitive_path(&effective) {
        return None;
    }
    Some(effective)
}

fn rg_type_to_glob(ty: &str) -> Option<&'static str> {
    match ty.trim().to_ascii_lowercase().as_str() {
        "rust" | "rs" => Some("*.rs"),
        "py" | "python" => Some("*.py"),
        "ts" | "typescript" => Some("*.ts"),
        "tsx" => Some("*.tsx"),
        "js" | "javascript" => Some("*.js"),
        "jsx" => Some("*.jsx"),
        "md" | "markdown" => Some("*.md"),
        "json" => Some("*.json"),
        "toml" => Some("*.toml"),
        "yaml" | "yml" => Some("*.yml"),
        "sh" | "bash" => Some("*.sh"),
        "css" => Some("*.css"),
        "html" => Some("*.html"),
        "c" => Some("*.c"),
        "cpp" | "cxx" => Some("*.cpp"),
        "h" | "header" => Some("*.h"),
        "cuda" | "cu" => Some("*.cu"),
        "go" => Some("*.go"),
        "sql" => Some("*.sql"),
        _ => None,
    }
}

fn is_standard_vendor_exclude_path(pat: &str) -> bool {
    let lower = pat.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "*node_modules*"
            | "*/node_modules/*"
            | "*target*"
            | "*/target/*"
            | "*.git*"
            | "*/.git/*"
            | "*venv*"
            | "*/venv/*"
            | "*.venv*"
            | "*/.venv/*"
            | "*__pycache__*"
            | "*/__pycache__/*"
            | "*dist*"
            | "*/dist/*"
            | "*build*"
            | "*/build/*"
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
                } else if let Some(rest) =
                    a.strip_prefix("--lines=").or_else(|| a.strip_prefix("-n"))
                {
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
            let mut reverse = false;
            let mut unique = false;
            let mut ignore_case = false;
            let mut numeric = false;
            for a in args {
                let short = a.strip_prefix('-')?;
                if short.is_empty() || short.starts_with('-') {
                    return None;
                }
                for ch in short.chars() {
                    match ch {
                        'r' => reverse = true,
                        'u' => unique = true,
                        'f' => ignore_case = true,
                        'n' => numeric = true,
                        _ => return None,
                    }
                }
            }
            Some(json!({
                "op": "sort",
                "reverse": reverse,
                "unique": unique,
                "ignore_case": ignore_case,
                "numeric": numeric,
            }))
        }
        "uniq" => {
            let mut count = false;
            let mut ignore_case = false;
            for a in args {
                let short = a.strip_prefix('-')?;
                if short.is_empty() || short.starts_with('-') {
                    return None;
                }
                for ch in short.chars() {
                    match ch {
                        'c' => count = true,
                        'i' => ignore_case = true,
                        _ => return None,
                    }
                }
            }
            Some(json!({
                "op": "uniq",
                "count": count,
                "ignore_case": ignore_case,
            }))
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
            let mut i = 0;
            while i < args.len() {
                let a = args[i].as_str();
                match a {
                    "-i" | "--ignore-case" => ignore_case = true,
                    "-v" | "--invert-match" => invert = true,
                    "-e" | "--regexp" if i + 1 < args.len() => {
                        pos.push(args[i + 1].as_str());
                        i += 2;
                        continue;
                    }
                    "-E" | "--extended-regexp" | "-F" | "--fixed-strings" | "-n"
                    | "--line-number" | "-H" | "--with-filename" | "-h" | "--no-filename"
                    | "-s" | "--no-messages" | "-w" | "--word-regexp" | "--color=never"
                    | "--color=auto" => {}
                    s if s.starts_with('-') && !s.starts_with("--") && s.len() > 1 => {
                        let short = &s[1..];
                        if !short.chars().all(|c| {
                            matches!(c, 'i' | 'v' | 'E' | 'F' | 'n' | 'H' | 'h' | 's' | 'w')
                        }) {
                            return None;
                        }
                        if short.contains('i') {
                            ignore_case = true;
                        }
                        if short.contains('v') {
                            invert = true;
                        }
                    }
                    s if s.starts_with('-') => return None,
                    _ => pos.push(a),
                }
                i += 1;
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

/// Peel a single strictly read-only leading `cd <dir> && <rest>` prefix.
///
/// Only succeeds when:
/// - the command begins with `cd` + whitespace and contains a top-level `&&` outside quotes,
/// - the `cd` segment parses to exactly `["cd", dir]` with no flags or shell metacharacters,
/// - neither `dir` nor the resolved cwd is a denied sensitive path.
fn peel_leading_cd<'a>(cmd: &'a str, base_cwd: Option<&str>) -> Option<(Option<String>, &'a str)> {
    let trimmed = cmd.trim();
    if !trimmed.starts_with("cd")
        || !trimmed
            .as_bytes()
            .get(2)
            .is_some_and(|b| b.is_ascii_whitespace())
    {
        return None;
    }

    // Locate the first `&&` outside single/double quotes.
    let mut in_squote = false;
    let mut in_dquote = false;
    let mut escaped = false;
    let bytes = trimmed.as_bytes();
    let mut split_idx: Option<usize> = None;
    let mut i = 0;
    while i < bytes.len() {
        let ch = bytes[i] as char;
        if escaped {
            escaped = false;
            i += 1;
            continue;
        }
        if ch == '\\' && !in_squote {
            escaped = true;
            i += 1;
            continue;
        }
        if ch == '\'' && !in_dquote {
            in_squote = !in_squote;
            i += 1;
            continue;
        }
        if ch == '"' && !in_squote {
            in_dquote = !in_dquote;
            i += 1;
            continue;
        }
        if !in_squote && !in_dquote && ch == '&' && bytes.get(i + 1) == Some(&b'&') {
            split_idx = Some(i);
            break;
        }
        i += 1;
    }
    let idx = split_idx?;
    let cd_part = trimmed[..idx].trim();
    let rest = trimmed[idx + 2..].trim();
    if rest.is_empty() || has_unquoted_shell_meta(cd_part) {
        return None;
    }
    let cd_toks = shlex_split(cd_part)?;
    if cd_toks.len() != 2 || cd_toks[0] != "cd" {
        return None;
    }
    let dir = cd_toks[1].as_str();
    if dir.is_empty()
        || dir.starts_with('-')
        || dir.contains('*')
        || dir.contains('?')
        || dir.contains('$')
        || is_denied_sensitive_path_in_cwd(dir, base_cwd)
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
    if is_denied_sensitive_path(&effective) {
        return None;
    }
    Some((Some(effective), rest))
}

/// Remove strictly harmless standalone stderr-only redirections (`2>/dev/null`, `2>&1`)
/// outside single/double quotes so read-only commands with stderr suppression can still
/// be intercepted safely. Any other `<` or `>` redirection is left untouched so
/// `shell_meta_re()` rejects it.
fn strip_safe_stderr_redirects(cmd: &str) -> Option<String> {
    let mut out = String::with_capacity(cmd.len());
    let mut in_squote = false;
    let mut in_dquote = false;
    let mut escaped = false;
    let bytes = cmd.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let ch = bytes[i] as char;
        if escaped {
            out.push(ch);
            escaped = false;
            i += 1;
            continue;
        }
        if ch == '\\' && !in_squote {
            out.push(ch);
            escaped = true;
            i += 1;
            continue;
        }
        if ch == '\'' && !in_dquote {
            in_squote = !in_squote;
            out.push(ch);
            i += 1;
            continue;
        }
        if ch == '"' && !in_squote {
            in_dquote = !in_dquote;
            out.push(ch);
            i += 1;
            continue;
        }
        if !in_squote && !in_dquote {
            let preceded_ok = i == 0 || bytes[i - 1].is_ascii_whitespace();
            if preceded_ok {
                let rem = &cmd[i..];
                let matched_len = if rem.starts_with("2>/dev/null") {
                    Some("2>/dev/null".len())
                } else if rem.starts_with("2>&1") {
                    Some("2>&1".len())
                } else {
                    None
                };
                if let Some(mlen) = matched_len {
                    let next_b = bytes.get(i + mlen).copied();
                    let followed_ok =
                        matches!(next_b, None | Some(b' ') | Some(b'\t') | Some(b'|'));
                    if followed_ok {
                        i += mlen;
                        continue;
                    }
                }
            }
        }
        // Preserve multi-byte UTF-8 characters safely.
        let c = cmd[i..].chars().next()?;
        out.push(c);
        i += c.len_utf8();
    }
    if in_squote || in_dquote || escaped {
        return None;
    }
    Some(out)
}

/// Classify a `terminal` shell command into a structured Tier-1 worker RPC if and ONLY if it is
/// strictly read-only. Returns `None` for any mutation, non-stderr redirect (`>`, `<`), chain
/// (`;`, `&&`, `||`, except a single safe leading `cd <dir> &&`), subshell (`$(...)`, backticks),
/// unknown binary, or sensitive path — ensuring it ALWAYS passes cleanly through to the outer
/// harness (Modesty).
pub fn classify_readonly_terminal(command: &str, cwd: Option<&str>) -> Option<ReadOnlyRpc> {
    let cmd_trimmed = command.trim();
    if cmd_trimmed.is_empty() || cmd_trimmed.len() > 1000 {
        return None;
    }

    let (peeled_cwd, after_cd) = match peel_leading_cd(cmd_trimmed, cwd) {
        Some((eff, rest)) => (eff, rest),
        None => (None, cmd_trimmed),
    };
    let effective_cwd: Option<&str> = peeled_cwd.as_deref().or(cwd);

    let cleaned = strip_safe_stderr_redirects(after_cd)?;
    let cmd_clean = cleaned.trim();
    if cmd_clean.is_empty() || has_unquoted_shell_meta(cmd_clean) {
        return None;
    }

    let parts = split_pipe_outside_quotes(cmd_clean)?;
    if parts.len() > 4 {
        return None;
    }
    let (stage1, pipe_filter) = if parts.len() == 2 {
        let pf = parse_pipe_filter(&parts[1])?;
        let s1 = parts[0].trim();
        if s1.is_empty() {
            return None;
        }
        (s1, Some(pf))
    } else if parts.len() >= 3 {
        let mut pfs = Vec::with_capacity(parts.len() - 1);
        for p in &parts[1..] {
            pfs.push(parse_pipe_filter(p)?);
        }
        let s1 = parts[0].trim();
        if s1.is_empty() {
            return None;
        }
        (s1, Some(Value::Array(pfs)))
    } else {
        (cmd_clean, None)
    };

    let tokens = shlex_split(stage1)?;
    if tokens.is_empty() {
        return None;
    }

    let wrap = |method: &str, mut params: Value| -> Option<ReadOnlyRpc> {
        if let Some(c) = effective_cwd {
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
    let default_target = effective_cwd.unwrap_or(".");
    let cwd = effective_cwd;

    match bin {
        "ls" => {
            let mut paths: Vec<&str> = Vec::new();
            let mut show_hidden = false;
            for a in args {
                if a.starts_with("--") {
                    match a.as_str() {
                        "--all" | "--almost-all" => show_hidden = true,
                        "--human-readable" | "--reverse" | "--classify" | "--directory"
                        | "--color=never" | "--color=auto" => {}
                        _ => return None,
                    }
                } else if let Some(short) = a.strip_prefix('-') {
                    if short.is_empty()
                        || !short.chars().all(|c| {
                            matches!(
                                c,
                                'a' | 'A' | 'l' | 'h' | 't' | 'r' | 'S' | 'F' | '1' | 'd' | 's'
                            )
                        })
                    {
                        return None;
                    }
                    if short.contains('a') || short.contains('A') {
                        show_hidden = true;
                    }
                } else {
                    paths.push(a.as_str());
                }
            }
            if paths.len() > 1 {
                return None;
            }
            let target = paths.first().copied().unwrap_or(default_target);
            if is_denied_sensitive_path_in_cwd(target, cwd) {
                return None;
            }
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
                if matches!(bin, "head" | "tail") {
                    if let Some(rest) = a.strip_prefix('-') {
                        if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                            n_lines = rest.parse::<usize>().ok();
                            i += 1;
                            continue;
                        }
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
            if is_denied_sensitive_path_in_cwd(target, cwd) {
                return None;
            }
            let max_read = 320usize;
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
        "sed" => {
            // Strictly allow only read-only line-slice form: `sed -n '<start>,<end>p' <path>` or `sed -n '<line>p' <path>`.
            if args.len() != 3 || args[0] != "-n" {
                return None;
            }
            let expr = args[1].trim();
            let body = expr.strip_suffix('p')?;
            let (start_line, end_line) = if let Some((s, e)) = body.split_once(',') {
                if s.is_empty()
                    || e.is_empty()
                    || !s.bytes().all(|b| b.is_ascii_digit())
                    || !e.bytes().all(|b| b.is_ascii_digit())
                {
                    return None;
                }
                let start = s.parse::<usize>().ok()?;
                let end = e.parse::<usize>().ok()?;
                if start == 0 || end < start {
                    return None;
                }
                (start, end)
            } else {
                if body.is_empty() || !body.bytes().all(|b| b.is_ascii_digit()) {
                    return None;
                }
                let line = body.parse::<usize>().ok()?;
                if line == 0 {
                    return None;
                }
                (line, line)
            };
            let target = args[2].as_str();
            if target.starts_with('-') || is_denied_sensitive_path_in_cwd(target, cwd) {
                return None;
            }
            let clamped_end = end_line.min(start_line.saturating_add(319));
            wrap(
                "fs_inspect",
                json!({
                    "op": "read_lines",
                    "path": target,
                    "start_line": start_line,
                    "end_line": clamped_end,
                }),
            )
        }
        "rg" | "grep" => {
            if args
                .iter()
                .any(|a| FORBIDDEN_GREP_FLAGS.contains(&a.as_str()) || a.starts_with("--pre="))
            {
                return None;
            }
            let mut ignore_case = false;
            let mut smart_case = false;
            let mut fixed = false;
            let mut files_only = false;
            let mut count = false;
            let mut only_matching = false;
            let mut ctx_before: usize = 0;
            let mut ctx_after: usize = 0;
            let mut glob: Option<String> = None;
            let mut explicit_pattern: Option<&str> = None;
            let mut positional: Vec<&str> = Vec::new();
            let mut i = 0;
            while i < args.len() {
                let a = args[i].as_str();
                match a {
                    "-i" | "--ignore-case" => ignore_case = true,
                    "-S" | "--smart-case" => smart_case = true,
                    "-F" | "--fixed-strings" => fixed = true,
                    "-l" | "--files-with-matches" => files_only = true,
                    "-c" | "--count" => count = true,
                    "-o" | "--only-matching" => only_matching = true,
                    "-A" | "-B" | "-C" | "--after-context" | "--before-context" | "--context"
                        if i + 1 < args.len() =>
                    {
                        let n = parse_grep_context(args[i + 1].as_str())?;
                        if !matches!(a, "-B" | "--before-context") {
                            ctx_after = n;
                        }
                        if !matches!(a, "-A" | "--after-context") {
                            ctx_before = n;
                        }
                        i += 2;
                        continue;
                    }
                    s if s.starts_with("--after-context=")
                        || s.starts_with("--before-context=")
                        || s.starts_with("--context=") =>
                    {
                        let (key, v) = s.split_once('=')?;
                        let n = parse_grep_context(v)?;
                        if key != "--before-context" {
                            ctx_after = n;
                        }
                        if key != "--after-context" {
                            ctx_before = n;
                        }
                    }
                    // Attached short form: `-A3`, `-B2`, `-C1`.
                    s if s.len() > 2
                        && (s.starts_with("-A") || s.starts_with("-B") || s.starts_with("-C"))
                        && s[2..].bytes().all(|b| b.is_ascii_digit()) =>
                    {
                        let n = parse_grep_context(&s[2..])?;
                        if !s.starts_with("-B") {
                            ctx_after = n;
                        }
                        if !s.starts_with("-A") {
                            ctx_before = n;
                        }
                    }
                    "-E" | "--extended-regexp" | "-n" | "--line-number" | "--no-heading" | "-H"
                    | "--with-filename" | "-h" | "--no-filename" | "-s" | "--no-messages"
                    | "-w" | "--word-regexp" | "--color=never" | "--color=auto" => {}
                    "-e" | "--regexp" if i + 1 < args.len() && explicit_pattern.is_none() => {
                        explicit_pattern = Some(args[i + 1].as_str());
                        i += 2;
                        continue;
                    }
                    "-g" | "--glob" | "--include" if i + 1 < args.len() => {
                        let g = args[i + 1].as_str();
                        // Prefer positive inclusion globs over vendor negative globs (`!target`, `!*.lock`)
                        // which `tir_worker` already excludes.
                        if !g.starts_with('!') || glob.is_none() {
                            glob = Some(g.to_string());
                        }
                        i += 2;
                        continue;
                    }
                    s if s.starts_with("--glob=") || s.starts_with("--include=") => {
                        let g = s.split_once('=').map(|(_, v)| v).unwrap_or("");
                        if g.is_empty() {
                            return None;
                        }
                        if !g.starts_with('!') || glob.is_none() {
                            glob = Some(g.to_string());
                        }
                    }
                    "-t" | "--type" if i + 1 < args.len() => {
                        let mapped = rg_type_to_glob(args[i + 1].as_str())?;
                        if glob.is_none() {
                            glob = Some(mapped.to_string());
                        } else {
                            return None;
                        }
                        i += 2;
                        continue;
                    }
                    s if s.starts_with("--type=") => {
                        let ty = s.split_once('=').map(|(_, v)| v).unwrap_or("");
                        let mapped = rg_type_to_glob(ty)?;
                        if glob.is_none() {
                            glob = Some(mapped.to_string());
                        } else {
                            return None;
                        }
                    }
                    "-m" | "--max-count"
                        if i + 1 < args.len()
                            && !args[i + 1].is_empty()
                            && args[i + 1].bytes().all(|b| b.is_ascii_digit()) =>
                    {
                        i += 2;
                        continue;
                    }
                    s if s.starts_with("--max-count=") => {
                        let v = s.split_once('=').map(|(_, v)| v).unwrap_or("");
                        if v.is_empty() || !v.bytes().all(|b| b.is_ascii_digit()) {
                            return None;
                        }
                    }
                    "--" => {
                        positional.extend(args[i + 1..].iter().map(String::as_str));
                        break;
                    }
                    s if s.starts_with('-') && !s.starts_with("--") && s.len() > 1 => {
                        let short = &s[1..];
                        if !short.chars().all(|c| {
                            matches!(
                                c,
                                'r' | 'R'
                                    | 'n'
                                    | 'i'
                                    | 'H'
                                    | 'h'
                                    | 'E'
                                    | 'F'
                                    | 's'
                                    | 'w'
                                    | 'S'
                                    | 'l'
                                    | 'c'
                                    | 'o'
                            )
                        }) {
                            return None;
                        }
                        if short.contains('l') {
                            files_only = true;
                        }
                        if short.contains('c') {
                            count = true;
                        }
                        if short.contains('o') {
                            only_matching = true;
                        }
                        if short.contains('i') {
                            ignore_case = true;
                        }
                        if short.contains('S') {
                            smart_case = true;
                        }
                        if short.contains('F') {
                            fixed = true;
                        }
                    }
                    s if s.starts_with('-') => return None,
                    _ => positional.push(a),
                }
                i += 1;
            }
            let (pattern, targets): (&str, Vec<&str>) = if let Some(pat) = explicit_pattern {
                (pat, positional.clone())
            } else {
                if positional.is_empty() {
                    return None;
                }
                (positional[0], positional[1..].to_vec())
            };
            if targets.len() > MAX_GREP_PATHS {
                return None;
            }
            // The worker runs exactly one of these forms per call; anything else goes outer.
            let has_context = ctx_before > 0 || ctx_after > 0;
            if [files_only, count, only_matching, has_context]
                .iter()
                .filter(|b| **b)
                .count()
                > 1
            {
                return None;
            }
            if smart_case && !pattern.chars().any(|c| c.is_uppercase()) {
                ignore_case = true;
            }
            if targets
                .iter()
                .any(|t| t.is_empty() || is_denied_sensitive_path_in_cwd(t, cwd))
            {
                return None;
            }
            let target = targets.first().copied().unwrap_or(default_target);
            if is_denied_sensitive_path_in_cwd(target, cwd) {
                return None;
            }
            let mut params = json!({
                "op": "rg",
                "path": target,
                "pattern": pattern,
                "ignore_case": ignore_case,
                "fixed_strings": fixed,
                "glob": glob,
            });
            if let Some(obj) = params.as_object_mut() {
                if targets.len() > 1 {
                    obj.insert("paths".to_string(), json!(targets));
                }
                if files_only {
                    obj.insert("files_only".to_string(), json!(true));
                }
                if count {
                    obj.insert("count".to_string(), json!(true));
                }
                if only_matching {
                    obj.insert("only_matching".to_string(), json!(true));
                }
                if has_context {
                    obj.insert("context_before".to_string(), json!(ctx_before));
                    obj.insert("context_after".to_string(), json!(ctx_after));
                }
            }
            wrap("fs_inspect", params)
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
                } else if matches!(a, "-not" | "!")
                    && i + 2 < args.len()
                    && args[i + 1] == "-path"
                    && is_standard_vendor_exclude_path(args[i + 2].as_str())
                {
                    // `tir_worker` `find` already skips standard vendor/build directories.
                    i += 3;
                } else {
                    return None;
                }
            }
            let target = target_arg.unwrap_or(default_target);
            if is_denied_sensitive_path_in_cwd(target, cwd) {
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
                    let s = a.as_str();
                    s == "-c"
                        || (s.starts_with("-c") && s.contains('='))
                        || s == "--config-env"
                        || s.starts_with("--config-env=")
                        || s == "--exec-path"
                        || s.starts_with("--exec-path=")
                        || s == "--git-dir"
                        || s.starts_with("--git-dir=")
                        || s == "--work-tree"
                        || s.starts_with("--work-tree=")
                })
            {
                return None;
            }
            let mut repo_dir = default_target;
            let mut idx = 0;
            if args[0] == "-C" && args.len() >= 3 {
                repo_dir = args[1].as_str();
                if is_denied_sensitive_path_in_cwd(repo_dir, cwd) {
                    return None;
                }
                idx = 2;
            } else if is_denied_sensitive_path(repo_dir) {
                return None;
            }
            if idx >= args.len() {
                return None;
            }
            let sub = args[idx].as_str();
            let rest = &args[idx + 1..];
            match sub {
                "status" => {
                    if !rest.iter().all(|r| {
                        matches!(
                            r.as_str(),
                            "-s" | "--short"
                                | "-b"
                                | "--branch"
                                | "--porcelain"
                                | "--porcelain=v1"
                                | "--porcelain=v2"
                                | "-sb"
                                | "-bs"
                                | "-u"
                                | "-uno"
                                | "-unormal"
                                | "-uall"
                                | "--untracked-files=no"
                                | "--untracked-files=normal"
                                | "--untracked-files=all"
                                | "--ignored"
                                | "--no-ahead-behind"
                        )
                    }) {
                        return None;
                    }
                    wrap(
                        "sys_probe",
                        json!({ "probe": "git_status", "target": repo_dir }),
                    )
                }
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
                    if r == ["--abbrev-ref", "HEAD"] || r == ["HEAD"] || r == ["--short", "HEAD"] {
                        wrap(
                            "sys_probe",
                            json!({ "probe": "git_branch", "target": repo_dir, "show_current": true }),
                        )
                    } else {
                        None
                    }
                }
                "show" => {
                    let mut revs: Vec<&str> = Vec::new();
                    let mut stat_only = false;
                    for r in rest {
                        let s = r.as_str();
                        match s {
                            "--stat" => stat_only = true,
                            "--shortstat" | "--name-only" | "--name-status" | "--no-patch"
                            | "-s" | "--oneline" | "--no-color" | "--color=never"
                            | "--no-ext-diff" => {}
                            _ if s.starts_with('-') => return None,
                            _ => revs.push(s),
                        }
                    }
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
                            "stat_only": stat_only,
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
                            && !rest[j + 1].is_empty()
                            && rest[j + 1].bytes().all(|b| b.is_ascii_digit())
                        {
                            n = rest[j + 1].parse::<usize>().ok()?.min(30);
                            j += 2;
                            continue;
                        } else if let Some(d) = tok.strip_prefix("-n") {
                            if !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()) {
                                n = d.parse::<usize>().ok()?.min(30);
                                j += 1;
                                continue;
                            }
                            return None;
                        } else if let Some(d) = tok.strip_prefix("--max-count=") {
                            if !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()) {
                                n = d.parse::<usize>().ok()?.min(30);
                                j += 1;
                                continue;
                            }
                            return None;
                        } else if let Some(d) = tok.strip_prefix('-') {
                            if !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()) {
                                n = d.parse::<usize>().ok()?.min(30);
                                j += 1;
                                continue;
                            }
                        }
                        if matches!(
                            tok,
                            "--oneline"
                                | "--stat"
                                | "--shortstat"
                                | "--name-only"
                                | "--name-status"
                                | "--graph"
                                | "--decorate"
                                | "--no-decorate"
                                | "--abbrev-commit"
                                | "--no-merges"
                                | "--all"
                                | "--first-parent"
                        ) {
                            j += 1;
                            continue;
                        }
                        return None;
                    }
                    wrap(
                        "sys_probe",
                        json!({ "probe": "git_log", "target": repo_dir, "lines": n }),
                    )
                }
                "diff" => {
                    let mut stat_only = false;
                    for r in rest {
                        match r.as_str() {
                            "--stat" => stat_only = true,
                            "--shortstat"
                            | "--numstat"
                            | "--name-only"
                            | "--name-status"
                            | "--cached"
                            | "--staged"
                            | "--no-color"
                            | "--color=never"
                            | "--unified=0"
                            | "-w"
                            | "--ignore-all-space"
                            | "-b"
                            | "--ignore-space-change"
                            | "--no-ext-diff" => {}
                            _ => return None,
                        }
                    }
                    wrap(
                        "sys_probe",
                        json!({
                            "probe": "git_diff",
                            "target": repo_dir,
                            "stat_only": stat_only,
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
        "free"
            if args
                .iter()
                .all(|a| matches!(a.as_str(), "-h" | "-m" | "-g")) =>
        {
            wrap("sys_probe", json!({ "probe": "free" }))
        }
        "ps" if args.is_empty()
            || args
                .iter()
                .all(|a| matches!(a.as_str(), "aux" | "-aux" | "-ef" | "-e" | "-f")) =>
        {
            wrap("sys_probe", json!({ "probe": "ps" }))
        }
        "ss" if args.iter().all(|a| {
            matches!(
                a.as_str(),
                "-tlnp" | "-tln" | "-tulnp" | "-tuln" | "-ltnp" | "-ltn"
            )
        }) && !args.is_empty() =>
        {
            wrap("sys_probe", json!({ "probe": "ss_listen" }))
        }
        _ => None,
    }
}

/// Classify a single or compound (`;` / `&&`) strictly read-only `terminal` command into 1..=4
/// parallelizable Tier-1 worker RPCs.
///
/// Harmless literal separator `echo` segments (`echo ---`, `echo "=== ..."`) are skipped and safe
/// `cd <dir>` segments update `effective_cwd` for subsequent commands. If ANY non-separator
/// segment is mutating, unknown, sensitive, or fails `classify_readonly_terminal`, returns `None`
/// so the entire compound command passes cleanly through to the outer harness.
pub fn classify_readonly_terminal_chain(
    command: &str,
    cwd: Option<&str>,
) -> Option<Vec<(String, ReadOnlyRpc)>> {
    let cmd_trimmed = command.trim();
    if cmd_trimmed.is_empty() || cmd_trimmed.len() > 2000 {
        return None;
    }
    // Fast path for single commands (including single `cd <dir> && <cmd>`).
    if let Some(rpc) = classify_readonly_terminal(cmd_trimmed, cwd) {
        return Some(vec![(cmd_trimmed.to_string(), rpc)]);
    }
    let segments = split_chain_outside_quotes(cmd_trimmed)?;
    if segments.len() < 2 {
        return None;
    }
    let mut effective_cwd: Option<String> = cwd.map(String::from);
    let mut out: Vec<(String, ReadOnlyRpc)> = Vec::new();
    for seg in segments {
        if let Some(next_cwd) = parse_safe_cd_segment(&seg, effective_cwd.as_deref()) {
            effective_cwd = Some(next_cwd);
            continue;
        }
        if is_harmless_echo_separator(&seg) {
            continue;
        }
        let rpc = classify_readonly_terminal(&seg, effective_cwd.as_deref())?;
        out.push((seg, rpc));
        if out.len() > 4 {
            return None;
        }
    }
    if out.is_empty() {
        return None;
    }
    Some(out)
}
