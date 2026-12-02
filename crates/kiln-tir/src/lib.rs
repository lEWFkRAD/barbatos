//! Native In-Loop TIR FSM, triple-locked security gate, Tier-0 engine, and `0600` Unix-socket
//! Tier-1 worker client for Kiln.

pub mod fsm;
pub mod security;
pub mod tier0;
pub mod worker_client;

pub use fsm::{
    format_fold_marker, format_hop_marker, format_inkling2_tool_result, format_rollback_marker,
    HopRecord, KvAction, PassOutcome, TirDispatchDecision, TirMode, TirSessionConfig,
    TirSessionFsm, ToolCall, ToolCallDetector, INTERCEPT_CANDIDATE_TOOLS, TAG_CONTENT_INVOKE_TOOL_JSON,
    TAG_CONTENT_TEXT, TAG_CONTENT_TOOL_CALL, TAG_END_MESSAGE, TAG_MESSAGE_MODEL, TAG_MESSAGE_TOOL,
    TIER0_TOOL_NAMES, TIER1_KERNEL_NAMES,
};
pub use security::{
    classify_readonly_terminal, is_denied_sensitive_path, is_forwarding_header,
    is_readonly_execute_code, is_strict_loopback, redact_secrets, validate_python_code,
    AuthDecision, AuthDenyReason, ReadOnlyRpc, TirSecurityGate,
};
pub use tier0::{
    extract_calc_arg, tax_lookup, CtxInfo, Tier0Engine, Tier0Result, DEFAULT_PYTHON_CALC_TIMEOUT,
    DEFAULT_TIER0_MAX_OUTPUT_CHARS,
};
pub use worker_client::{
    TirWorkerClient, TirWorkerConfig, WorkerResponse, DEFAULT_MAX_OUTPUT_BYTES,
    DEFAULT_MAX_RPC_LINE_BYTES, DEFAULT_WORKER_TIMEOUT,
};

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};
    use std::collections::HashSet;
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::net::UnixListener;

    fn unique_temp_path(label: &str) -> PathBuf {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "kiln-tir-test-{label}-{}-{nanos}-{n}",
            std::process::id()
        ))
    }

    // =========================================================================
    // 1. Triple-Locked Security Gate Tests
    // =========================================================================

    #[test]
    fn security_disabled_gate_denies_loopback_with_token() {
        let gate = TirSecurityGate::disabled();
        assert!(!gate.is_configured());
        let decision = gate.authorize(
            Some(IpAddr::V4(Ipv4Addr::LOCALHOST)),
            [("X-Basalt-Kernel-Token", "secret-token-123")],
        );
        assert_eq!(
            decision,
            AuthDecision::Denied {
                reason: AuthDenyReason::Tier1Disabled
            }
        );
    }

    #[test]
    fn security_authorizes_strict_loopback_v4_v6_and_mapped() {
        let gate = TirSecurityGate::from_token("kiln-super-secret-kernel-token-01");
        assert!(gate.is_configured());

        let v4 = IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1));
        let v6 = IpAddr::V6(Ipv6Addr::LOCALHOST);
        let mapped = IpAddr::V6("::ffff:127.0.0.1".parse::<Ipv6Addr>().unwrap());

        for ip in [v4, v6, mapped] {
            let dec = gate.authorize(
                Some(ip),
                [
                    ("Host", "127.0.0.1:8012"),
                    ("X-Basalt-Kernel-Token", "kiln-super-secret-kernel-token-01"),
                    ("X-Basalt-TIR", "kernel_merge"),
                    ("X-Basalt-Cwd", "/home/jeffrey-watts/kiln"),
                    ("X-Basalt-Scope", "code"),
                ],
            );
            assert!(dec.is_authorized(), "expected {ip} to authorize: {dec:?}");
            match dec {
                AuthDecision::Authorized {
                    requested_mode,
                    cwd,
                    kv_rollback,
                    scope,
                } => {
                    assert_eq!(requested_mode, Some(TirMode::KernelMerge));
                    assert_eq!(cwd.as_deref(), Some("/home/jeffrey-watts/kiln"));
                    assert!(kv_rollback);
                    assert_eq!(scope, "code");
                }
                _ => unreachable!(),
            }
        }
    }

    #[test]
    fn security_rejects_spoofed_or_remote_peer_ips() {
        let gate = TirSecurityGate::from_token("tok-abc-123");
        let headers = [("X-Basalt-Kernel-Token", "tok-abc-123")];

        assert_eq!(
            gate.authorize(None, headers),
            AuthDecision::Denied {
                reason: AuthDenyReason::MissingPeerIp
            }
        );

        let remote_ips: Vec<IpAddr> = vec![
            "10.0.0.5".parse().unwrap(),
            "192.168.1.42".parse().unwrap(),
            "203.0.113.9".parse().unwrap(),
            "100.64.0.1".parse().unwrap(),
            "2001:db8::1".parse().unwrap(),
            "::ffff:203.0.113.9".parse().unwrap(),
        ];
        for ip in remote_ips {
            assert_eq!(
                gate.authorize(Some(ip), headers),
                AuthDecision::Denied {
                    reason: AuthDenyReason::NonLoopbackPeer
                },
                "remote IP {ip} must be rejected"
            );
        }
    }

    #[test]
    fn security_rejects_all_proxy_and_forwarding_headers() {
        let gate = TirSecurityGate::from_token("tok-abc-123");
        let loopback = Some(IpAddr::V4(Ipv4Addr::LOCALHOST));

        for hdr in [
            ("X-Forwarded-For", "127.0.0.1"),
            ("x-forwarded-for", "203.0.113.9"),
            ("Forwarded", "for=127.0.0.1"),
            ("X-Real-IP", "127.0.0.1"),
            ("CF-Connecting-IP", "203.0.113.9"),
            ("True-Client-IP", "10.0.0.1"),
            ("X_Forwarded_Proto", "https"),
            ("Tailscale-User-Login", "user@example.com"),
            ("Via", "1.1 caddy"),
        ] {
            let dec = gate.authorize(
                loopback,
                [("X-Basalt-Kernel-Token", "tok-abc-123"), hdr],
            );
            assert_eq!(
                dec,
                AuthDecision::Denied {
                    reason: AuthDenyReason::ForwardingHeaderPresent
                },
                "forwarding header {} must be rejected",
                hdr.0
            );
        }
    }

    #[test]
    fn security_rejects_missing_and_bad_tokens_and_browser_origin() {
        let gate = TirSecurityGate::from_token("exact-secret-token-999");
        let loopback = Some(IpAddr::V4(Ipv4Addr::LOCALHOST));

        assert_eq!(
            gate.authorize(loopback, [("Host", "localhost:8012")]),
            AuthDecision::Denied {
                reason: AuthDenyReason::MissingToken
            }
        );
        assert_eq!(
            gate.authorize(loopback, [("X-Basalt-Kernel-Token", "wrong-token")]),
            AuthDecision::Denied {
                reason: AuthDenyReason::InvalidToken
            }
        );
        assert_eq!(
            gate.authorize(
                loopback,
                [("X-Basalt-Kernel-Token", "exact-secret-token-998")]
            ),
            AuthDecision::Denied {
                reason: AuthDenyReason::InvalidToken
            }
        );
        assert_eq!(
            gate.authorize(
                loopback,
                [
                    ("X-Basalt-Kernel-Token", "exact-secret-token-999"),
                    ("Origin", "https://evil.example"),
                ]
            ),
            AuthDecision::Denied {
                reason: AuthDenyReason::BrowserOriginPresent
            }
        );
        assert_eq!(
            gate.authorize(
                loopback,
                [
                    ("X-Basalt-Kernel-Token", "exact-secret-token-999"),
                    ("Host", "evil.example:8012"),
                ]
            ),
            AuthDecision::Denied {
                reason: AuthDenyReason::InvalidHostHeader
            }
        );
    }

    #[test]
    fn security_loads_token_from_0600_file_and_rejects_empty() {
        let path = unique_temp_path("token");
        std::fs::write(&path, "  file-kernel-token-xyz \n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
        let gate = TirSecurityGate::from_token_file(&path).unwrap();
        let dec = gate.authorize(
            Some(IpAddr::V4(Ipv4Addr::LOCALHOST)),
            [("X-Basalt-Kernel-Token", "file-kernel-token-xyz")],
        );
        assert!(dec.is_authorized());

        std::fs::write(&path, "   \n\n").unwrap();
        assert!(TirSecurityGate::from_token_file(&path).is_err());
        let _ = std::fs::remove_file(&path);
    }

    // =========================================================================
    // 2. Secret Redaction Tests
    // =========================================================================

    #[test]
    fn redact_secrets_scrubs_keys_tokens_and_pem_blocks() {
        let sample = "\
openai=sk-proj_1234567890abcdefABCDEF
github=ghp_0123456789abcdefghijKLMN
stripe=rk_live_0123456789abcdef1234
google=AIzaSyD-0123456789abcdef_0123456789ab
slack=xoxb-1234567890-Ab3dEf7h
api_key: supersecretvalue1234567890abcdef
-----BEGIN RSA PRIVATE KEY-----
MIIEowIBAAKCAQEAtestkeymaterial
-----END RSA PRIVATE KEY-----
normal_line=hello_world
";
        let scrubbed = redact_secrets(sample);
        assert!(!scrubbed.contains("sk-proj_1234567890"));
        assert!(!scrubbed.contains("ghp_0123456789"));
        assert!(!scrubbed.contains("rk_live_0123456789"));
        assert!(!scrubbed.contains("AIzaSyD-"));
        assert!(!scrubbed.contains("xoxb-1234567890"));
        assert!(!scrubbed.contains("supersecretvalue1234567890"));
        assert!(!scrubbed.contains("MIIEowIBAAKCAQEAtestkeymaterial"));
        assert!(scrubbed.contains("[REDACTED_SECRET]"));
        assert!(scrubbed.contains("api_key=[REDACTED]"));
        assert!(scrubbed.contains("normal_line=hello_world"));
    }

    // =========================================================================
    // 3. Read-Only vs Mutating Safety Classification Tests
    // =========================================================================

    #[test]
    fn terminal_classifier_rejects_mutating_and_chained_commands() {
        let mutating = [
            "rm -rf /tmp/foo",
            "rm file.txt",
            "mv a.txt b.txt",
            "cp a.txt b.txt",
            "touch new.txt",
            "mkdir newdir",
            "git commit -m 'update'",
            "git push origin main",
            "git checkout -b hack",
            "git reset --hard HEAD~1",
            "git add .",
            "echo hello > out.txt",
            "cat Cargo.toml >> leak.txt",
            "ls && rm foo",
            "ls; uname -a",
            "cat $(which ls)",
            "find . -name '*.tmp' -delete",
            "find . -exec rm {} +",
            "rg --pre=sh pattern .",
            "systemctl restart kiln.service",
            "cat .env",
            "cat ~/.ssh/id_rsa",
        ];
        for cmd in mutating {
            assert!(
                classify_readonly_terminal(cmd, Some("/home/jeffrey-watts/kiln")).is_none(),
                "mutating/unsafe command must pass through (return None): {cmd}"
            );
        }
    }

    #[test]
    fn terminal_classifier_intercepts_strictly_readonly_commands_and_safe_pipes() {
        let cwd = Some("/home/jeffrey-watts/kiln");

        let rpc = classify_readonly_terminal("ls -la crates", cwd).unwrap();
        assert_eq!(rpc.method, "fs_inspect");
        assert_eq!(rpc.params["op"], "ls");
        assert_eq!(rpc.params["show_hidden"], true);

        let rpc = classify_readonly_terminal("head -n 25 Cargo.toml", cwd).unwrap();
        assert_eq!(rpc.method, "fs_inspect");
        assert_eq!(rpc.params["op"], "read_lines");
        assert_eq!(rpc.params["end_line"], 25);

        let rpc = classify_readonly_terminal("rg -i TirMode crates", cwd).unwrap();
        assert_eq!(rpc.method, "fs_inspect");
        assert_eq!(rpc.params["op"], "rg");
        assert_eq!(rpc.params["ignore_case"], true);

        let rpc = classify_readonly_terminal("git status", cwd).unwrap();
        assert_eq!(rpc.method, "sys_probe");
        assert_eq!(rpc.params["probe"], "git_status");

        let rpc = classify_readonly_terminal("git log -n 10", cwd).unwrap();
        assert_eq!(rpc.method, "sys_probe");
        assert_eq!(rpc.params["probe"], "git_log");
        assert_eq!(rpc.params["lines"], 10);

        let rpc = classify_readonly_terminal("git diff --stat", cwd).unwrap();
        assert_eq!(rpc.method, "sys_probe");
        assert_eq!(rpc.params["probe"], "git_diff");
        assert_eq!(rpc.params["stat_only"], true);

        // Safe 2-stage read-only pipe -> pure-worker pipe_filter
        let rpc = classify_readonly_terminal("ls crates | head -n 5", cwd).unwrap();
        assert_eq!(rpc.method, "fs_inspect");
        assert_eq!(rpc.params["pipe_filter"]["op"], "head");
        assert_eq!(rpc.params["pipe_filter"]["n"], 5);

        // 3-stage pipe must pass through
        assert!(classify_readonly_terminal("ls crates | sort | head -n 5", cwd).is_none());
    }

    #[test]
    fn execute_code_classifier_rejects_mutations_and_allows_readonly() {
        let mutating_snippets = [
            "with open('out.txt', 'w') as f:\n    f.write('x')",
            "open('out.txt', mode='a')",
            "open('out.txt', 'r+')",
            "mode = 'r'\nopen('out.txt', mode)",
            "from pathlib import Path\nPath('a.txt').write_text('hello')",
            "from pathlib import Path\nPath('a.txt').unlink()",
            "from pathlib import Path\nPath('a.txt').open('wb')",
            "import os\nos.remove('a.txt')",
            "import subprocess\nsubprocess.run(['ls'])",
            "eval('1+1')",
            "x.__class__.__mro__",
        ];
        for code in mutating_snippets {
            assert!(
                !is_readonly_execute_code(code),
                "mutating/unsafe execute_code must NOT be intercepted: {code}"
            );
        }

        let readonly_snippets = [
            "import json\nwith open('Cargo.toml', 'r') as f:\n    data = f.read()\nprint(len(data))",
            "from pathlib import Path\ntxt = Path('README.md').read_text()\nprint(len(txt.splitlines()))",
            "import math, statistics\nprint(statistics.mean([1, 2, 3, 4]))",
            "open('data.bin', mode='rb').read()",
        ];
        for code in readonly_snippets {
            assert!(
                is_readonly_execute_code(code),
                "read-only execute_code should be intercepted: {code}"
            );
        }
    }

    // =========================================================================
    // 4. Live Async Unix-Socket TirWorkerClient Tests
    // =========================================================================

    #[tokio::test]
    async fn worker_client_round_trip_ping_redaction_and_truncation() {
        let sock_path = unique_temp_path("worker.sock");
        let _ = std::fs::remove_file(&sock_path);
        let listener = UnixListener::bind(&sock_path).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&sock_path, std::fs::Permissions::from_mode(0o600)).unwrap();
        }

        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut reader = BufReader::new(stream);
            let mut line = String::new();
            while reader.read_line(&mut line).await.unwrap() > 0 {
                let req: Value = serde_json::from_str(line.trim()).unwrap();
                let method = req["method"].as_str().unwrap_or("");
                let resp = match method {
                    "ping" => json!({"ok": true, "output": "pong", "ms": 0.4}),
                    "fs_inspect" => json!({
                        "ok": true,
                        "output": format!(
                            "file={} token=sk-live_secretkey1234567890abcdef",
                            req["params"]["path"].as_str().unwrap_or("")
                        ),
                        "ms": 1.2
                    }),
                    "big_output" => json!({
                        "ok": true,
                        "output": "A".repeat(500),
                        "ms": 0.9
                    }),
                    "policy_fail" => json!({
                        "ok": false,
                        "error": "POLICY_DENIED: restricted directory '.ssh'",
                        "ms": 0.2
                    }),
                    _ => json!({"ok": false, "error": "unknown method", "ms": 0.1}),
                };
                let mut wire = serde_json::to_vec(&resp).unwrap();
                wire.push(b'\n');
                reader.get_mut().write_all(&wire).await.unwrap();
                reader.get_mut().flush().await.unwrap();
                line.clear();
            }
        });

        let client = TirWorkerClient::new(
            TirWorkerConfig::new(&sock_path)
                .with_timeout(Duration::from_secs(2))
                .with_max_output_bytes(120),
        );

        assert!(client.check_socket_permissions().unwrap());

        let ping_ms = client.ping().await.unwrap();
        assert!(ping_ms >= 0.0);

        let inspect = client
            .call("fs_inspect", json!({"op": "stat", "path": "Cargo.toml"}))
            .await
            .unwrap();
        assert!(inspect.ok);
        assert!(inspect.output.contains("file=Cargo.toml"));
        assert!(!inspect.output.contains("sk-live_secretkey1234567890abcdef"));
        assert!(inspect.output.contains("[REDACTED_SECRET]"));

        let big = client.call("big_output", json!({})).await.unwrap();
        assert!(big.ok);
        assert!(big.output.contains("[truncated at 120 bytes]"));

        let denied = client.call("policy_fail", json!({})).await.unwrap();
        assert!(!denied.ok);
        assert!(denied.output.starts_with("ERROR: POLICY_DENIED"));

        client.disconnect().await;
        server.abort();
        let _ = std::fs::remove_file(&sock_path);
    }

    #[tokio::test]
    async fn worker_client_enforces_timeout() {
        let sock_path = unique_temp_path("worker-timeout.sock");
        let _ = std::fs::remove_file(&sock_path);
        let listener = UnixListener::bind(&sock_path).unwrap();

        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut reader = BufReader::new(stream);
            let mut line = String::new();
            let _ = reader.read_line(&mut line).await;
            // Deliberately hang longer than client timeout
            tokio::time::sleep(Duration::from_secs(5)).await;
        });

        let client = TirWorkerClient::new(
            TirWorkerConfig::new(&sock_path).with_timeout(Duration::from_millis(80)),
        );
        let err = client.call("fs_inspect", json!({"op": "ls"})).await.unwrap_err();
        assert!(
            err.to_string().contains("timed out"),
            "unexpected error: {err}"
        );

        server.abort();
        let _ = std::fs::remove_file(&sock_path);
    }

    #[tokio::test]
    async fn worker_client_auto_reconnects_after_drop() {
        let sock_path = unique_temp_path("worker-reconnect.sock");
        let _ = std::fs::remove_file(&sock_path);
        let listener = UnixListener::bind(&sock_path).unwrap();
        let accepted = Arc::new(AtomicUsize::new(0));
        let accepted_srv = Arc::clone(&accepted);

        let server = tokio::spawn(async move {
            for _ in 0..3 {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let conn_no = accepted_srv.fetch_add(1, Ordering::SeqCst) + 1;
                let mut reader = BufReader::new(stream);
                let mut line = String::new();
                if reader.read_line(&mut line).await.unwrap_or(0) > 0 {
                    let resp = json!({"ok": true, "output": format!("conn-{conn_no}"), "ms": 0.5});
                    let mut wire = serde_json::to_vec(&resp).unwrap();
                    wire.push(b'\n');
                    let _ = reader.get_mut().write_all(&wire).await;
                    let _ = reader.get_mut().flush().await;
                }
                // Close connection immediately after serving 1 RPC to force client reconnect on next call
            }
        });

        let client = TirWorkerClient::from_socket(&sock_path);
        let r1 = client.call("echo", json!({})).await.unwrap();
        assert_eq!(r1.output, "conn-1");
        let r2 = client.call("echo", json!({})).await.unwrap();
        assert_eq!(r2.output, "conn-2");
        assert!(accepted.load(Ordering::SeqCst) >= 2);

        server.abort();
        let _ = std::fs::remove_file(&sock_path);
    }

    // =========================================================================
    // 5. Tier-0 Engine Tests
    // =========================================================================

    #[test]
    fn tier0_ctx_grep_lines_and_info() {
        let prompt = "Header line\nRevenue 2026: $1,250,000\nExpense 2026: $420,000\nFooter note";
        let eng = Tier0Engine::new(prompt);

        let info = eng.ctx_info();
        assert_eq!(info.lines, 4);
        assert_eq!(info.chars, prompt.chars().count());

        let lines = eng.ctx_lines(2, 3);
        assert_eq!(
            lines,
            "2: Revenue 2026: $1,250,000\n3: Expense 2026: $420,000"
        );

        let hits = eng.ctx_grep("2026", 10, false).unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].0, 2);
        assert_eq!(hits[1].0, 3);

        let ci_hits = eng.ctx_grep("revenue", 10, true).unwrap();
        assert_eq!(ci_hits.len(), 1);
        assert_eq!(ci_hits[0].0, 2);
    }

    #[test]
    fn tier0_tax_lookup_topics_and_aliases() {
        let list = tax_lookup("list");
        let arr = list.as_array().unwrap();
        assert!(arr.iter().any(|v| v == "1031"));
        assert!(arr.iter().any(|v| v == "brackets_2026"));

        let sec1031 = tax_lookup("1031");
        assert!(sec1031["title"].as_str().unwrap().contains("1031"));

        let alias = tax_lookup("scorp");
        assert!(alias["title"].as_str().unwrap().contains("1367"));

        let unknown = tax_lookup("nonexistent_rule_xyz");
        assert!(unknown.get("error").is_some());
    }

    #[tokio::test]
    async fn tier0_python_calc_executes_math_blocks_fs_and_enforces_timeout() {
        let eng = Tier0Engine::new("line1 alpha\nline2 beta 42\nline3 gamma")
            .with_timeout(Duration::from_millis(1200));

        // Pure math with auto-printed trailing expression
        let res = eng.python_calc("from decimal import Decimal\nDecimal('12.50') * 4").await;
        assert!(res.ok, "python_calc failed: {}", res.output);
        assert_eq!(res.output, "50.00");

        // In-memory ctx_grep inside python_calc
        let res = eng.python_calc("ctx_grep('beta')").await;
        assert!(res.ok, "ctx_grep in python_calc failed: {}", res.output);
        assert!(res.output.contains("beta 42"));

        // Forbidden OS / file access rejected statically
        let res = eng.python_calc("import os\nos.listdir('.')").await;
        assert!(!res.ok);
        assert!(res.output.starts_with("ERROR:"));

        let res = eng.python_calc("open('/etc/passwd').read()").await;
        assert!(!res.ok);
        assert!(res.output.starts_with("ERROR:"));

        // Hard timeout enforcement
        let fast_eng = Tier0Engine::new("").with_timeout(Duration::from_millis(150));
        let res = fast_eng.python_calc("while True:\n    pass").await;
        assert!(!res.ok);
        assert!(res.output.contains("timeout"), "got: {}", res.output);
    }

    // =========================================================================
    // 6. Native In-Loop TIR FSM Tests
    // =========================================================================

    #[test]
    fn fsm_streaming_detector_handles_split_inkling2_and_json_tool_calls() {
        let mut det = ToolCallDetector::new();

        // Split `<|content_tool_call|>...<|end_message|>` across awkward byte boundaries
        let mut calls = Vec::new();
        for chunk in [
            "thinking... <|cont",
            "ent_tool_call|>{\"name\":\"fs_in",
            "spect\",\"arguments\":{\"op\":\"ls\",\"path\":\"src\"}}<|end_",
            "message|> more text",
        ] {
            calls.extend(det.feed(chunk));
        }
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "fs_inspect");
        assert_eq!(calls[0].arguments["op"], "ls");

        // Native Inkling-2 `<|message_model|>name<|content_invoke_tool_json|>...<|end_message|>`
        let mut calls2 = Vec::new();
        for chunk in [
            "<|message_model|>python_ca",
            "lc<|content_invoke_tool_json|>{\"name\":\"python_calc\",\"args\":{\"code\":\"2+2\"}}<|end_message|>",
        ] {
            calls2.extend(det.feed(chunk));
        }
        assert_eq!(calls2.len(), 1);
        assert_eq!(calls2[0].name, "python_calc");
        assert_eq!(calls2[0].arguments["code"], "2+2");

        // Bare standalone JSON tool call
        let calls3 = det.feed("{\"name\": \"tax_lookup\", \"arguments\": {\"topic\": \"1031\"}}");
        assert_eq!(calls3.len(), 1);
        assert_eq!(calls3[0].name, "tax_lookup");
        assert_eq!(calls3[0].arguments["topic"], "1031");
    }

    #[test]
    fn fsm_dispatch_routes_tier0_tier1_fork_refused_and_passthrough() {
        let mut client_tools = HashSet::new();
        for t in [
            "read_file",
            "terminal",
            "execute_code",
            "edit_file",
            "memory",
        ] {
            client_tools.insert(t.to_string());
        }

        // Authorized local KernelMerge FSM
        let mut fsm = TirSessionFsm::new(TirSessionConfig {
            mode: TirMode::KernelMerge,
            tier1_authorized: true,
            cwd: Some("/home/jeffrey-watts/kiln".to_string()),
            client_tool_names: client_tools.clone(),
            ..Default::default()
        });

        // Tier 0
        let dec = fsm.feed_stream(
            "<|content_tool_call|>{\"name\":\"python_calc\",\"arguments\":{\"code\":\"6*7\"}}<|end_message|>",
        );
        assert!(matches!(
            dec.as_slice(),
            [TirDispatchDecision::InterceptTier0 { tool_name, .. }] if tool_name == "python_calc"
        ));

        // Tier 1 kernel syscall
        let dec = fsm.decide(&ToolCall {
            name: "fs_inspect".into(),
            arguments: json!({"op": "outline", "path": "crates/kiln-tir/src/lib.rs"}),
            raw_payload: String::new(),
        });
        assert!(matches!(
            dec,
            TirDispatchDecision::InterceptTier1 { ref worker_method, .. } if worker_method == "fs_inspect"
        ));

        // ForkThink
        let dec = fsm.decide(&ToolCall {
            name: "fork_think".into(),
            arguments: json!({"tasks": ["check security.rs", "check fsm.rs"], "max_tokens": 512}),
            raw_payload: String::new(),
        });
        assert!(matches!(
            dec,
            TirDispatchDecision::ForkThink { ref tasks, max_tokens: 512, .. } if tasks.len() == 2
        ));

        // Read-only terminal intercepted; mutating terminal passed through!
        let ro_term = fsm.decide(&ToolCall {
            name: "terminal".into(),
            arguments: json!({"command": "git status"}),
            raw_payload: String::new(),
        });
        assert!(matches!(
            ro_term,
            TirDispatchDecision::InterceptTier1 { ref worker_method, .. } if worker_method == "sys_probe"
        ));

        let mut_term = fsm.decide(&ToolCall {
            name: "terminal".into(),
            arguments: json!({"command": "git push origin main"}),
            raw_payload: String::new(),
        });
        assert!(matches!(
            mut_term,
            TirDispatchDecision::PassThroughToOuter { .. }
        ));

        // Read-only execute_code intercepted; mutating execute_code passed through!
        let ro_py = fsm.decide(&ToolCall {
            name: "execute_code".into(),
            arguments: json!({"code": "with open('Cargo.toml', 'r') as f:\n    print(len(f.read()))"}),
            raw_payload: String::new(),
        });
        assert!(matches!(ro_py, TirDispatchDecision::InterceptTier1Calc { .. }));

        let mut_py = fsm.decide(&ToolCall {
            name: "execute_code".into(),
            arguments: json!({"code": "with open('out.txt', 'w') as f:\n    f.write('x')"}),
            raw_payload: String::new(),
        });
        assert!(matches!(
            mut_py,
            TirDispatchDecision::PassThroughToOuter { .. }
        ));

        // Mutating memory action & edit_file ALWAYS pass through!
        let mut_mem = fsm.decide(&ToolCall {
            name: "memory".into(),
            arguments: json!({"action": "write", "key": "foo", "value": "bar"}),
            raw_payload: String::new(),
        });
        assert!(matches!(
            mut_mem,
            TirDispatchDecision::PassThroughToOuter { .. }
        ));

        let edit = fsm.decide(&ToolCall {
            name: "edit_file".into(),
            arguments: json!({"path": "a.rs", "old": "1", "new": "2"}),
            raw_payload: String::new(),
        });
        assert!(matches!(edit, TirDispatchDecision::PassThroughToOuter { .. }));

        // Unauthorized caller: Tier 0 still works, Tier 1 kernel syscall is REFUSED, outer tools pass through
        let unauth_fsm = TirSessionFsm::new(TirSessionConfig {
            mode: TirMode::KernelMerge,
            tier1_authorized: false,
            client_tool_names: client_tools,
            ..Default::default()
        });
        assert!(matches!(
            unauth_fsm.decide(&ToolCall {
                name: "fs_inspect".into(),
                arguments: json!({"op": "ls"}),
                raw_payload: String::new(),
            }),
            TirDispatchDecision::RefusedTier1 { .. }
        ));
        assert!(matches!(
            unauth_fsm.decide(&ToolCall {
                name: "read_file".into(),
                arguments: json!({"path": "Cargo.toml"}),
                raw_payload: String::new(),
            }),
            TirDispatchDecision::PassThroughToOuter { .. }
        ));
        assert!(matches!(
            unauth_fsm.decide(&ToolCall {
                name: "tax_lookup".into(),
                arguments: json!({"topic": "1031"}),
                raw_payload: String::new(),
            }),
            TirDispatchDecision::InterceptTier0 { .. }
        ));
    }

    #[test]
    fn fsm_kv_rollback_triggers_on_all_failed_and_excludes_sandbox_test() {
        let mut fsm = TirSessionFsm::new(TirSessionConfig {
            mode: TirMode::KernelMerge,
            tier1_authorized: true,
            ..Default::default()
        });

        // Under 32 tokens burned -> NO rollback
        let small_fail = fsm.record_pass(
            &[PassOutcome {
                tool_name: "fs_inspect".into(),
                summary: "fs_inspect(ls /nope)".into(),
                output: "ERROR: path not found".into(),
                latency_ms: 1.0,
                is_tier0: false,
                is_error: true,
            }],
            20,
        );
        assert_eq!(small_fail, KvAction::None);
        assert_eq!(fsm.failure_streak(), 1);
        assert_eq!(fsm.rollback_count(), 0);

        // sandbox_test failing with >= 32 tokens -> EXCLUDED from rollback!
        let sandbox_fail = fsm.record_pass(
            &[PassOutcome {
                tool_name: "sandbox_test".into(),
                summary: "sandbox_test(pytest)".into(),
                output: "ERROR: 1 test failed".into(),
                latency_ms: 45.0,
                is_tier0: false,
                is_error: true,
            }],
            120,
        );
        assert_eq!(sandbox_fail, KvAction::None);
        assert_eq!(fsm.failure_streak(), 2);
        assert_eq!(fsm.rollback_count(), 0);

        // All calls fail (non-sandbox_test) with >= 32 tokens -> Rollback triggered!
        let rb = fsm.record_pass(
            &[PassOutcome {
                tool_name: "python_calc".into(),
                summary: "python_calc: 1/0".into(),
                output: "ERROR: ZeroDivisionError: division by zero".into(),
                latency_ms: 2.3,
                is_tier0: true,
                is_error: true,
            }],
            64,
        );
        match rb {
            KvAction::Rollback {
                min_tokens_burned,
                tokens_reclaimed,
                tool_name,
                rollback_index,
                tombstone_block,
                telemetry_marker,
            } => {
                assert_eq!(min_tokens_burned, 32);
                assert_eq!(tokens_reclaimed, 64);
                assert_eq!(tool_name, "python_calc");
                assert_eq!(rollback_index, 1);
                assert!(tombstone_block.contains("<|message_tool|>python_calc<|content_text|>"));
                assert!(telemetry_marker.contains("[tir:kv-rollback] reclaimed 64 failed tokens after python_calc error"));
            }
            other => panic!("expected KvAction::Rollback, got {other:?}"),
        }
        assert_eq!(fsm.rollback_count(), 1);

        // Partial success resets failure streak and does NOT rollback
        let mixed = fsm.record_pass(
            &[
                PassOutcome {
                    tool_name: "fs_inspect".into(),
                    summary: "fs_inspect(stat a)".into(),
                    output: "ERROR: missing".into(),
                    latency_ms: 1.0,
                    is_tier0: false,
                    is_error: true,
                },
                PassOutcome {
                    tool_name: "fs_inspect".into(),
                    summary: "fs_inspect(stat b)".into(),
                    output: "b: type=file, size=42B".into(),
                    latency_ms: 1.0,
                    is_tier0: false,
                    is_error: false,
                },
            ],
            80,
        );
        assert_eq!(mixed, KvAction::None);
        assert_eq!(fsm.failure_streak(), 0);
    }

    #[test]
    fn fsm_deep_turn_kv_fold_triggers_at_4_hops_and_1200_older_tokens() {
        let mut fsm = TirSessionFsm::new(TirSessionConfig {
            mode: TirMode::KernelMerge,
            tier1_authorized: true,
            ..Default::default()
        });

        let ok_pass = |idx: usize| {
            vec![PassOutcome {
                tool_name: "fs_inspect".into(),
                summary: format!("fs_inspect(read file_{idx}.rs)"),
                output: format!("contents of file_{idx} ok"),
                latency_ms: 3.2,
                is_tier0: false,
                is_error: false,
            }]
        };

        // Hops 1..3: fewer than 4 hops -> no fold
        assert_eq!(fsm.record_pass(&ok_pass(1), 700), KvAction::None);
        assert_eq!(fsm.record_pass(&ok_pass(2), 650), KvAction::None);
        assert_eq!(fsm.record_pass(&ok_pass(3), 300), KvAction::None);
        assert_eq!(fsm.fold_count(), 0);

        // Hop 4: now 4 hops total; older 2 hops (hop 1 + hop 2) = 1350 >= 1200 tokens -> Fold!
        let act = fsm.record_pass(&ok_pass(4), 250);
        match act {
            KvAction::Fold {
                hops_compressed,
                older_tokens,
                digest_tokens,
                tokens_saved,
                digest_block,
                telemetry_marker,
            } => {
                assert_eq!(hops_compressed, 2);
                assert_eq!(older_tokens, 1350);
                assert_eq!(tokens_saved, older_tokens - digest_tokens);
                assert!(tokens_saved > 1000);
                assert!(digest_block.contains("<|message_tool|>tir_kv_fold<|content_text|>"));
                assert!(telemetry_marker.contains("[tir:kv-fold] compressed 2 older TIR hops"));
                assert!(telemetry_marker.contains(&format!("saved {tokens_saved} tok")));
            }
            other => panic!("expected KvAction::Fold, got {other:?}"),
        }
        assert_eq!(fsm.fold_count(), 1);
        // Folded summary hop + 2 most recent verbatim hops = 3 hops retained
        assert_eq!(fsm.hops().len(), 3);
    }

    #[test]
    fn fsm_deep_turn_kv_fold_does_not_trigger_below_1200_older_tokens() {
        let mut fsm = TirSessionFsm::new(TirSessionConfig {
            mode: TirMode::KernelMerge,
            tier1_authorized: true,
            ..Default::default()
        });
        for i in 1..=4 {
            let act = fsm.record_pass(
                &[PassOutcome {
                    tool_name: "fs_inspect".into(),
                    summary: format!("hop {i}"),
                    output: "ok".into(),
                    latency_ms: 1.0,
                    is_tier0: false,
                    is_error: false,
                }],
                200, // older 2 hops = 400 < 1200
            );
            assert_eq!(act, KvAction::None);
        }
        assert_eq!(fsm.fold_count(), 0);
    }

    // =========================================================================
    // 7. Modesty `TirEventParser` Exact Marker Format Compatibility Verification
    // =========================================================================

    #[derive(Debug, PartialEq)]
    enum ParsedModestyEvent {
        TirHop {
            tool: String,
            summary: String,
            output_preview: String,
            latency_ms: f64,
            ok: bool,
        },
        KvRollback {
            tokens_reclaimed: u64,
            tool: String,
        },
        KvFold {
            hops_compressed: u32,
            tokens_saved: u64,
        },
    }

    /// Exact mirror of `modesty-core`'s `TirEventParser::parse_line` to guarantee 100% SSE wire compatibility.
    fn modesty_parse_line(raw: &str) -> Option<ParsedModestyEvent> {
        let line = raw.trim();
        if line.is_empty() {
            return None;
        }
        fn parse_u64_after<'a>(s: &'a str, kw: &str) -> Option<(u64, &'a str)> {
            let pos = s.find(kw)?;
            let rest = s[pos + kw.len()..].trim_start();
            let end = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
            if end == 0 {
                return None;
            }
            Some((rest[..end].parse::<u64>().ok()?, &rest[end..]))
        }

        if let Some(rest) = line.strip_prefix("[tir:kv-rollback]") {
            let (tokens, after_num) = parse_u64_after(rest, "reclaimed")?;
            let after_phrase = after_num.trim_start().strip_prefix("failed")?.trim_start();
            let after_tokens = after_phrase.strip_prefix("tokens")?.trim_start();
            let after_after = after_tokens.strip_prefix("after")?.trim_start();
            let err_pos = after_after.rfind("error")?;
            let tool = after_after[..err_pos].trim();
            if !tool.is_empty() {
                return Some(ParsedModestyEvent::KvRollback {
                    tokens_reclaimed: tokens,
                    tool: tool.to_string(),
                });
            }
            return None;
        }

        if line.contains("compressed") && line.contains("saved") {
            let (hops, after_h) = parse_u64_after(line, "compressed")?;
            if after_h.trim_start().starts_with("older") {
                let (saved, after_s) = parse_u64_after(after_h, "saved")?;
                if after_s.trim_start().starts_with("tok") {
                    return Some(ParsedModestyEvent::KvFold {
                        hops_compressed: hops as u32,
                        tokens_saved: saved,
                    });
                }
            }
            return None;
        }

        let after_open = line.strip_prefix('[')?;
        let close = after_open.find(']')?;
        let tag = &after_open[..close];
        let tool = tag.strip_prefix("tir:").unwrap_or(tag);
        let rest = after_open[close + 1..].trim();
        let before_ms_close = rest.strip_suffix("ms)")?;
        let lparen = before_ms_close.rfind('(')?;
        let ms: f64 = before_ms_close[lparen + 1..].trim().parse().ok()?;
        let body = before_ms_close[..lparen].trim();
        let (summary_raw, out_raw) = body.split_once("=>")?;
        let summary = summary_raw.trim();
        let out = out_raw.trim();
        let ok = !out.to_ascii_lowercase().contains("error:")
            && !out.to_ascii_lowercase().starts_with("fail");
        Some(ParsedModestyEvent::TirHop {
            tool: tool.to_string(),
            summary: summary.to_string(),
            output_preview: out.chars().take(200).collect(),
            latency_ms: ms,
            ok,
        })
    }

    #[test]
    fn telemetry_markers_match_modesty_tir_event_parser_exactly() {
        let t1_hop = format_hop_marker(
            "fs_inspect",
            "fs_inspect(outline lib.rs)",
            "L1-L40 mod tests\nL42 fn main",
            4.7,
            false,
        );
        let parsed_t1 = modesty_parse_line(&t1_hop).expect("Tier-1 hop marker must parse");
        match parsed_t1 {
            ParsedModestyEvent::TirHop {
                tool,
                summary,
                latency_ms,
                ok,
                ..
            } => {
                assert_eq!(tool, "fs_inspect");
                assert_eq!(summary, "fs_inspect(outline lib.rs)");
                assert!((latency_ms - 4.7).abs() < 0.01);
                assert!(ok);
            }
            other => panic!("unexpected event: {other:?}"),
        }

        let t0_err_hop = format_hop_marker(
            "python_calc",
            "python_calc: 1/0",
            "ERROR: ZeroDivisionError",
            1.5,
            true,
        );
        let parsed_t0 = modesty_parse_line(&t0_err_hop).expect("Tier-0 hop marker must parse");
        match parsed_t0 {
            ParsedModestyEvent::TirHop { tool, ok, .. } => {
                assert_eq!(tool, "python_calc");
                assert!(!ok);
            }
            other => panic!("unexpected event: {other:?}"),
        }

        let rb = format_rollback_marker(58, "fs_inspect", 2);
        assert_eq!(
            modesty_parse_line(&rb),
            Some(ParsedModestyEvent::KvRollback {
                tokens_reclaimed: 58,
                tool: "fs_inspect".into(),
            })
        );

        let fold = format_fold_marker(3, 1450, 180, 1270);
        assert_eq!(
            modesty_parse_line(&fold),
            Some(ParsedModestyEvent::KvFold {
                hops_compressed: 3,
                tokens_saved: 1270,
            })
        );
    }

    #[test]
    fn fsm_nested_fork_think_and_empty_tasks_refused() {
        let child_fsm = TirSessionFsm::new(TirSessionConfig {
            mode: TirMode::KernelMerge,
            tier1_authorized: true,
            fork_depth: 1,
            ..Default::default()
        });
        let dec = child_fsm.decide(&ToolCall {
            name: "fork_think".into(),
            arguments: json!({"tasks": ["a", "b"]}),
            raw_payload: String::new(),
        });
        assert!(matches!(dec, TirDispatchDecision::RefusedTier1 { .. }));

        let root_fsm = TirSessionFsm::new(TirSessionConfig {
            mode: TirMode::KernelMerge,
            tier1_authorized: true,
            fork_depth: 0,
            ..Default::default()
        });
        let empty = root_fsm.decide(&ToolCall {
            name: "fork_think".into(),
            arguments: json!({"tasks": []}),
            raw_payload: String::new(),
        });
        assert!(matches!(empty, TirDispatchDecision::RefusedTier1 { .. }));
    }

    #[test]
    fn sensitive_path_guard_blocks_keys_env_and_ssh() {
        assert!(is_denied_sensitive_path(".env"));
        assert!(is_denied_sensitive_path("project/.env.local"));
        assert!(is_denied_sensitive_path("/home/user/.ssh/id_ed25519"));
        assert!(is_denied_sensitive_path("certs/server.pem"));
        assert!(is_denied_sensitive_path("config.yaml"));
        assert!(is_denied_sensitive_path("secrets/db.txt"));
        assert!(!is_denied_sensitive_path("crates/kiln-tir/src/security.rs"));
        assert!(!is_denied_sensitive_path("Cargo.toml"));
    }

    #[tokio::test]
    async fn tier0_unified_execute_dispatches_all_tier0_tools() {
        let eng = Tier0Engine::new("alpha\nbeta 100\ngamma 200");
        let r_info = eng.execute("ctx_info", &json!({})).await;
        assert!(r_info.ok);
        assert!(r_info.output.contains("\"lines\":3"));

        let r_lines = eng
            .execute("ctx_lines", &json!({"start": 2, "end": 3}))
            .await;
        assert!(r_lines.ok);
        assert!(r_lines.output.contains("2: beta 100"));

        let r_grep = eng
            .execute("ctx_grep", &json!({"pattern": "gamma"}))
            .await;
        assert!(r_grep.ok);
        assert!(r_grep.output.contains("3: gamma 200"));

        let r_tax = eng
            .execute("tax_lookup", &json!({"topic": "brackets_2026"}))
            .await;
        assert!(r_tax.ok);
        assert!(r_tax.output.contains("32200"));

        let r_calc = eng
            .execute("python_calc", &json!({"code": "sum(range(1, 11))"}))
            .await;
        assert!(r_calc.ok);
        assert_eq!(r_calc.output, "55");
    }

    #[test]
    fn streaming_detector_ignores_non_tool_json_and_handles_args_first() {
        let mut det = ToolCallDetector::new();
        let calls = det.feed(
            "User object {\"name\": \"Alice\", \"age\": 30} then {\"args\": {\"topic\": \"qbi\"}, \"name\": \"tax_lookup\"}",
        );
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "tax_lookup");
        assert_eq!(calls[0].arguments["topic"], "qbi");
    }

    #[tokio::test]
    async fn worker_client_recovers_cleanly_after_timeout() {
        let sock_path = unique_temp_path("worker-timeout-recover.sock");
        let _ = std::fs::remove_file(&sock_path);
        let listener = UnixListener::bind(&sock_path).unwrap();

        let server = tokio::spawn(async move {
            let mut conn_no = 0usize;
            while let Ok((stream, _)) = listener.accept().await {
                conn_no += 1;
                tokio::spawn(async move {
                    let mut reader = BufReader::new(stream);
                    let mut line = String::new();
                    if reader.read_line(&mut line).await.unwrap_or(0) > 0 {
                        if conn_no == 1 {
                            // Connection 1: hang past timeout
                            tokio::time::sleep(Duration::from_secs(2)).await;
                        } else {
                            // Connection 2: respond immediately
                            let wire = b"{\"ok\":true,\"output\":\"pong\",\"ms\":0.3}\n";
                            let _ = reader.get_mut().write_all(wire).await;
                            let _ = reader.get_mut().flush().await;
                        }
                    }
                });
            }
        });

        let client = TirWorkerClient::new(
            TirWorkerConfig::new(&sock_path).with_timeout(Duration::from_millis(80)),
        );
        assert!(client.call("slow", json!({})).await.is_err());
        let ms = client.ping().await.unwrap();
        assert!(ms >= 0.0);

        server.abort();
        let _ = std::fs::remove_file(&sock_path);
    }
}
