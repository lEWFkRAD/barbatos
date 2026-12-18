//! Static safety classifier for Tier-0 `python_calc` and Tier-1 read-only `execute_code`.

use std::collections::HashSet;
use std::sync::OnceLock;

use regex::Regex;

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
    "base64", "difflib", "fnmatch", "hashlib", "pathlib", "pprint", "textwrap", "time", "tomllib",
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
    if !stripped_strings.is_ascii() {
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
        if attr.starts_with("__") || attr == "format_map" || attr == "FileIO" || attr == "open_code"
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
    let digits = e
        .strip_prefix('-')
        .or_else(|| e.strip_prefix('+'))
        .unwrap_or(e);
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

fn byte_in_python_string_mask(src: &str) -> Vec<bool> {
    let mut mask = vec![false; src.len()];
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut quote: Option<u8> = None;
    let mut triple = false;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            mask[i] = true;
            if b == b'\\' && i + 1 < bytes.len() {
                mask[i + 1] = true;
                i += 2;
                continue;
            }
            if triple {
                if b == q && i + 2 < bytes.len() && bytes[i + 1] == q && bytes[i + 2] == q {
                    mask[i + 1] = true;
                    mask[i + 2] = true;
                    i += 3;
                    quote = None;
                    triple = false;
                    continue;
                }
            } else if b == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        if b == b'\'' || b == b'"' {
            mask[i] = true;
            if i + 2 < bytes.len() && bytes[i + 1] == b && bytes[i + 2] == b {
                mask[i + 1] = true;
                mask[i + 2] = true;
                quote = Some(b);
                triple = true;
                i += 3;
            } else {
                quote = Some(b);
                triple = false;
                i += 1;
            }
            continue;
        }
        i += 1;
    }
    mask
}

fn check_readonly_open_calls(src: &str) -> std::result::Result<(), String> {
    let open_re = &python_guard_regexes().open_re;
    let bytes = src.as_bytes();
    let in_string = byte_in_python_string_mask(src);
    for m in open_re.find_iter(src) {
        // Ignore `open(` occurrences inside string literals / docstrings.
        if in_string.get(m.start()).copied().unwrap_or(false)
            || in_string
                .get(m.end().saturating_sub(1))
                .copied()
                .unwrap_or(false)
        {
            continue;
        }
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
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    let mut quote: Option<u8> = None;
    let mut triple = false;
    let mut i = open_idx;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if triple {
                if b == q && i + 2 < bytes.len() && bytes[i + 1] == q && bytes[i + 2] == q {
                    i += 3;
                    quote = None;
                    triple = false;
                    continue;
                }
            } else if b == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        if b == b'\'' || b == b'"' {
            if i + 2 < bytes.len() && bytes[i + 1] == b && bytes[i + 2] == b {
                quote = Some(b);
                triple = true;
                i += 3;
            } else {
                quote = Some(b);
                triple = false;
                i += 1;
            }
            continue;
        }
        if b == b'(' {
            depth += 1;
        } else if b == b')' {
            depth -= 1;
            if depth == 0 {
                return Some(&s[open_idx + 1..i]);
            }
        }
        i += 1;
    }
    None
}

fn split_top_level_args(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    let mut quote: Option<u8> = None;
    let mut triple = false;
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if triple {
                if b == q && i + 2 < bytes.len() && bytes[i + 1] == q && bytes[i + 2] == q {
                    i += 3;
                    quote = None;
                    triple = false;
                    continue;
                }
            } else if b == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        if b == b'\'' || b == b'"' {
            if i + 2 < bytes.len() && bytes[i + 1] == b && bytes[i + 2] == b {
                quote = Some(b);
                triple = true;
                i += 3;
            } else {
                quote = Some(b);
                triple = false;
                i += 1;
            }
            continue;
        }
        match b {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                out.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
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
        && ((e.starts_with('\'') && e.ends_with('\'')) || (e.starts_with('"') && e.ends_with('"')))
    {
        let inner = &e[1..e.len() - 1];
        let q = e.chars().next().unwrap();
        if !inner.contains(q) {
            return Some(inner);
        }
    }
    None
}
