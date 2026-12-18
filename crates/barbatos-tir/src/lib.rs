//! Native In-Loop TIR FSM, triple-locked security gate, Tier-0 engine, and `0600` Unix-socket
//! Tier-1 worker client for Barbatos.

pub mod batch;
pub mod fsm;
pub mod security;
pub mod tier0;
pub mod worker_client;

pub use batch::{
    build_batch_telemetry_block, canonical_dedup_key, canonical_json, default_max_batch_size,
    execute_single_kernel_decision, execute_tir_batch, is_decision_parallel_eligible,
    parse_tool_batch_json, plan_tir_batch_waves, BatchCallResult, BatchExecMode, TirBatchExecution,
    TirBatchJournalCall, TirBatchJournalEntry, TirBatchWave, DEFAULT_MAX_BATCH_SIZE,
    HARD_MAX_BATCH_SIZE, READONLY_WORKER_METHODS,
};
pub use fsm::{
    format_batch_header_marker, format_batch_hop_marker, format_fold_marker, format_hop_marker,
    format_inkling2_tool_result, format_rollback_marker, HopRecord, Inkling2StreamEvent,
    Inkling2StreamParser, KvAction, PassOutcome, TirDispatchDecision, TirMode, TirSessionConfig,
    TirSessionFsm, ToolCall, ToolCallDetector, INTERCEPT_CANDIDATE_TOOLS,
    TAG_CONTENT_INVOKE_TOOL_JSON, TAG_CONTENT_TEXT, TAG_CONTENT_THINKING, TAG_CONTENT_TOOL_BATCH,
    TAG_CONTENT_TOOL_CALL, TAG_END_MESSAGE, TAG_END_SAMPLING, TAG_MESSAGE_MODEL, TAG_MESSAGE_TOOL,
    TIER0_TOOL_NAMES, TIER1_KERNEL_NAMES,
};
pub use security::{
    build_cua_inspect_params, classify_readonly_terminal, classify_readonly_terminal_chain,
    is_allowed_cua_inspect_tool, is_denied_sensitive_path, is_denied_sensitive_path_in_cwd,
    is_forwarding_header, is_readonly_execute_code, is_strict_loopback, redact_secrets,
    validate_python_code, AuthDecision, AuthDenyReason, ReadOnlyRpc, TirSecurityGate,
    CUA_INSPECT_DEFAULT_MAX_CHARS, CUA_INSPECT_MAX_CHARS_LIMIT, CUA_INSPECT_READONLY_TOOLS,
};
pub use tier0::{
    extract_calc_arg, CtxInfo, Tier0Engine, Tier0Result, DEFAULT_PYTHON_CALC_TIMEOUT,
    DEFAULT_TIER0_MAX_OUTPUT_CHARS,
};
pub use worker_client::{
    TirWorkerClient, TirWorkerConfig, WorkerResponse, WorkerTransport, DEFAULT_MAX_OUTPUT_BYTES,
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
        let base = if cfg!(target_os = "macos") {
            std::path::PathBuf::from("/tmp")
        } else {
            std::env::temp_dir()
        };
        let short_label: String = label.chars().take(12).collect();
        base.join(format!(
            "btir-{short_label}-{}-{}-{n}",
            std::process::id(),
            nanos % 1_000_000_000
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
        let gate = TirSecurityGate::from_token("barbatos-super-secret-kernel-token-01");
        assert!(gate.is_configured());

        let v4 = IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1));
        let v6 = IpAddr::V6(Ipv6Addr::LOCALHOST);
        let mapped = IpAddr::V6("::ffff:127.0.0.1".parse::<Ipv6Addr>().unwrap());

        for ip in [v4, v6, mapped] {
            let dec = gate.authorize(
                Some(ip),
                [
                    ("Host", "127.0.0.1:8012"),
                    (
                        "X-Basalt-Kernel-Token",
                        "barbatos-super-secret-kernel-token-01",
                    ),
                    ("X-Basalt-TIR", "kernel_merge"),
                    ("X-Basalt-Cwd", "/home/jeffrey-watts/barbatos"),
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
                    assert_eq!(cwd.as_deref(), Some("/home/jeffrey-watts/barbatos"));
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
            let dec = gate.authorize(loopback, [("X-Basalt-Kernel-Token", "tok-abc-123"), hdr]);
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
            "systemctl restart barbatos.service",
            "cat .env",
            "cat ~/.ssh/id_rsa",
        ];
        for cmd in mutating {
            assert!(
                classify_readonly_terminal(cmd, Some("/home/jeffrey-watts/barbatos")).is_none(),
                "mutating/unsafe command must pass through (return None): {cmd}"
            );
        }
    }

    #[test]
    fn terminal_classifier_intercepts_strictly_readonly_commands_and_safe_pipes() {
        let cwd = Some("/home/jeffrey-watts/barbatos");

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

        // Safe 3-stage read-only pipe -> sequential pure-worker pipe_filter array
        let rpc = classify_readonly_terminal("ls crates | sort | head -n 5", cwd).unwrap();
        assert_eq!(rpc.method, "fs_inspect");
        let pf = rpc.params["pipe_filter"].as_array().unwrap();
        assert_eq!(pf.len(), 2);
        assert_eq!(pf[0]["op"], "sort");
        assert_eq!(pf[1]["op"], "head");
        assert_eq!(pf[1]["n"], 5);

        // Safe 4-stage read-only pipe (e.g. `ps aux | grep -iE ... | grep -v grep | head -10`)
        let rpc = classify_readonly_terminal(
            "ps aux | grep -iE 'barbatos|tir_worker' | grep -v grep | head -10",
            cwd,
        )
        .unwrap();
        assert_eq!(rpc.method, "sys_probe");
        assert_eq!(rpc.params["probe"], "ps");
        let pf4 = rpc.params["pipe_filter"].as_array().unwrap();
        assert_eq!(pf4.len(), 3);
        assert_eq!(pf4[0]["op"], "grep");
        assert_eq!(pf4[0]["ignore_case"], true);
        assert_eq!(pf4[1]["op"], "grep");
        assert_eq!(pf4[1]["invert"], true);
        assert_eq!(pf4[2]["op"], "head");
        assert_eq!(pf4[2]["n"], 10);

        // 5-stage pipe must pass through
        assert!(classify_readonly_terminal(
            "ls crates | sort | uniq | grep -v foo | head -n 5",
            cwd
        )
        .is_none());

        // Quoted Rust/HTML metacharacters (`<`, `>`, `&`, `;`, `||`) + `--type rust` + `-not -path`
        let rpc = classify_readonly_terminal(
            "rg -n 'fn foo(x: &str) -> Result<Option<u32>>' crates --type rust | head -20",
            cwd,
        )
        .unwrap();
        assert_eq!(rpc.method, "fs_inspect");
        assert_eq!(rpc.params["op"], "rg");
        assert_eq!(rpc.params["glob"], "*.rs");
        assert_eq!(
            rpc.params["pattern"],
            "fn foo(x: &str) -> Result<Option<u32>>"
        );

        let rpc = classify_readonly_terminal(
            "find crates -maxdepth 3 -name '*.rs' -not -path '*/target/*' 2>/dev/null | head -15",
            cwd,
        )
        .unwrap();
        assert_eq!(rpc.method, "fs_inspect");
        assert_eq!(rpc.params["op"], "find");
        assert_eq!(rpc.params["glob"], "*.rs");

        // Compound read-only chain with `echo ---` separator -> parallel Tier-1 RPCs
        let chain = classify_readonly_terminal_chain(
            "cd crates && ls barbatos-tir | head -10; echo ---; rg -n 'classify_readonly' barbatos-tir --type rust | head -10",
            cwd,
        )
        .unwrap();
        assert_eq!(chain.len(), 2);
        assert_eq!(chain[0].1.method, "fs_inspect");
        assert_eq!(chain[0].1.params["op"], "ls");
        assert_eq!(
            chain[0].1.params["cwd"],
            "/home/jeffrey-watts/barbatos/crates"
        );
        assert_eq!(chain[1].1.method, "fs_inspect");
        assert_eq!(chain[1].1.params["op"], "rg");
        assert_eq!(chain[1].1.params["glob"], "*.rs");

        // Any mutating or unsafe segment inside a chain MUST reject the entire chain!
        assert!(classify_readonly_terminal_chain("ls crates; rm -rf /tmp/foo", cwd).is_none());
        assert!(
            classify_readonly_terminal_chain("ls crates; echo ---; cat ~/.ssh/id_rsa", cwd)
                .is_none()
        );
        assert!(
            classify_readonly_terminal_chain("ls crates; echo $(whoami); ls crates", cwd).is_none()
        );

        // Safe leading `cd <dir> && <readonly>` + `2>/dev/null` + `sed -n` + `grep -riE` + `head -20` + `ps`/`ss`
        let rpc = classify_readonly_terminal(
            "cd crates && grep -riE 'TirMode' barbatos-tir 2>/dev/null | head -20",
            cwd,
        )
        .unwrap();
        assert_eq!(rpc.method, "fs_inspect");
        assert_eq!(rpc.params["op"], "rg");
        assert_eq!(rpc.params["ignore_case"], true);
        assert_eq!(rpc.params["cwd"], "/home/jeffrey-watts/barbatos/crates");
        assert_eq!(rpc.params["pipe_filter"]["op"], "head");
        assert_eq!(rpc.params["pipe_filter"]["n"], 20);

        let rpc = classify_readonly_terminal("sed -n '10,45p' Cargo.toml 2>&1", cwd).unwrap();
        assert_eq!(rpc.method, "fs_inspect");
        assert_eq!(rpc.params["op"], "read_lines");
        assert_eq!(rpc.params["start_line"], 10);
        assert_eq!(rpc.params["end_line"], 45);

        let rpc = classify_readonly_terminal("head -30 Cargo.toml", cwd).unwrap();
        assert_eq!(rpc.method, "fs_inspect");
        assert_eq!(rpc.params["op"], "read_lines");
        assert_eq!(rpc.params["end_line"], 30);

        let rpc = classify_readonly_terminal("ss -tlnp 2>/dev/null | grep 8010", cwd).unwrap();
        assert_eq!(rpc.method, "sys_probe");
        assert_eq!(rpc.params["probe"], "ss_listen");
        assert_eq!(rpc.params["pipe_filter"]["op"], "grep");

        let rpc = classify_readonly_terminal("ps aux | grep barbatos", cwd).unwrap();
        assert_eq!(rpc.method, "sys_probe");
        assert_eq!(rpc.params["probe"], "ps");

        // Unsafe `cd` / redirects / mutating `sed -i` / multi-chain must STILL pass through
        assert!(classify_readonly_terminal("cd ~/.ssh && ls", cwd).is_none());
        assert!(classify_readonly_terminal("cd crates && ls && rm foo", cwd).is_none());
        assert!(classify_readonly_terminal("sed -i 's/a/b/' Cargo.toml", cwd).is_none());
        assert!(classify_readonly_terminal("cat Cargo.toml >/dev/null", cwd).is_none());
        assert!(classify_readonly_terminal("cat Cargo.toml 2>/tmp/err.log", cwd).is_none());
        assert!(classify_readonly_terminal("cd - && ls", cwd).is_none());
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
        let err = client
            .call("fs_inspect", json!({"op": "ls"}))
            .await
            .unwrap_err();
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

    #[tokio::test]
    async fn tier0_python_calc_executes_math_blocks_fs_and_enforces_timeout() {
        let eng = Tier0Engine::new("line1 alpha\nline2 beta 42\nline3 gamma")
            .with_timeout(Duration::from_millis(1200));

        // Pure math with auto-printed trailing expression
        let res = eng
            .python_calc("from decimal import Decimal\nDecimal('12.50') * 4")
            .await;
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
        let calls3 = det.feed("{\"name\": \"ctx_grep\", \"arguments\": {\"pattern\": \"alpha\"}}");
        assert_eq!(calls3.len(), 1);
        assert_eq!(calls3[0].name, "ctx_grep");
        assert_eq!(calls3[0].arguments["pattern"], "alpha");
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
            cwd: Some("/home/jeffrey-watts/barbatos".to_string()),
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
            arguments: json!({"op": "outline", "path": "crates/barbatos-tir/src/lib.rs"}),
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
        assert!(matches!(
            ro_py,
            TirDispatchDecision::InterceptTier1Calc { .. }
        ));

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
        assert!(matches!(
            edit,
            TirDispatchDecision::PassThroughToOuter { .. }
        ));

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
                name: "ctx_info".into(),
                arguments: json!({}),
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
                assert!(telemetry_marker.contains(
                    "[tir:kv-rollback] reclaimed 64 failed tokens after python_calc error"
                ));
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
        assert!(!is_denied_sensitive_path(
            "crates/barbatos-tir/src/security.rs"
        ));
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

        let r_grep = eng.execute("ctx_grep", &json!({"pattern": "gamma"})).await;
        assert!(r_grep.ok);
        assert!(r_grep.output.contains("3: gamma 200"));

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
            "User object {\"name\": \"Alice\", \"age\": 30} then {\"args\": {\"pattern\": \"beta\"}, \"name\": \"ctx_grep\"}",
        );
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "ctx_grep");
        assert_eq!(calls[0].arguments["pattern"], "beta");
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

    // =========================================================================
    // 8. Security, Parser, FSM & Worker-Client Hardening Regression Tests
    // =========================================================================

    #[tokio::test]
    async fn tier0_python_calc_blocks_sandbox_escapes_and_allows_safe_mem_db() {
        let eng = Tier0Engine::new("alpha 1\nbeta 2").with_timeout(Duration::from_millis(2000));

        // Blocked modules & attributes: io.FileIO, operator.attrgetter
        let escape_cases = [
            "import io\nio.FileIO('/etc/passwd').read()",
            "from io import FileIO\nFileIO('/etc/passwd')",
            "import operator\noperator.attrgetter('__class__')(1)",
            "from operator import attrgetter\nattrgetter('__class__')(1)",
            // PEP 3131 NFKC / non-ASCII identifier bypasses (Cyrillic 'с' and fullwidth)
            "().__\u{0441}lass__",
            "\u{ff4f}\u{ff50}\u{ff45}\u{ff4e}('/etc/passwd')",
            // f-string dunder & eval bypasses
            "f'{().__class__.__base__}'",
            "f\"{eval('1+1')}\"",
            // Single-line suite import bypass
            "if True: import os\nos.listdir('.')",
            // mem_db() SQLite ATTACH DATABASE / PRAGMA / set_authorizer escape
            "con = mem_db()\ncon.execute(\"ATTACH DATABASE '/tmp/barbatos_pwn.db' AS pwn\")",
            "con = mem_db()\ncon.execute('PRAGMA database_list')",
            "con = mem_db()\ncon.set_authorizer(None)",
        ];
        for code in escape_cases {
            let res = eng.python_calc(code).await;
            assert!(
                !res.ok,
                "Tier-0 python_calc MUST reject sandbox escape: {code} (got: {})",
                res.output
            );
            assert!(
                res.output.starts_with("ERROR:"),
                "expected ERROR prefix for {code}, got: {}",
                res.output
            );
        }

        // Safe in-memory SQLite operations and StringIO still work cleanly
        let ok_db = eng
            .python_calc(
                "con = mem_db()\ncon.execute('CREATE TABLE t (x INT)')\ncon.execute('INSERT INTO t VALUES (41), (1)')\ncon.execute('SELECT x FROM t ORDER BY x').fetchall()",
            )
            .await;
        assert!(ok_db.ok, "safe mem_db query failed: {}", ok_db.output);
        assert_eq!(ok_db.output, "[(1,), (41,)]");

        let ok_sio = eng
            .python_calc("s = StringIO()\ns.write('hello')\ns.getvalue()")
            .await;
        assert!(ok_sio.ok, "safe StringIO failed: {}", ok_sio.output);
        assert_eq!(ok_sio.output, "hello");
    }

    #[test]
    fn python_validator_blocks_suite_imports_open_bypass_and_fstring_eval() {
        let bad_tier1 = [
            "if True: import os",
            "def f(): from os import system",
            "open('out.txt', *args)",
            "open('out.txt', **kwargs)",
            "open('out.txt', 'r', opener=fn)",
            "f = open\nf('out.txt', 'w')",
            "from pathlib import Path\nPath.open(Path('out.txt'), 'w')",
            "import io\nio.FileIO('out.txt', 'w')",
            "io.open_code('x.py')",
            "f\"{eval('1+1')}\"",
            "f'{().__class__}'",
            "().__\u{0441}lass__",
        ];
        for code in bad_tier1 {
            assert!(
                !is_readonly_execute_code(code),
                "unsafe execute_code must be rejected: {code}"
            );
        }

        // Valid read-only code with `f = open(...)`, `Path.open(..., 'r')`, and normal f-strings passes
        let good_tier1 = [
            "f = open('Cargo.toml', 'r')\nprint(len(f.read()))",
            "from pathlib import Path\nPath.open(Path('Cargo.toml'), 'r').read()",
            "x = 42\nprint(f'answer = {x + 1}')",
        ];
        for code in good_tier1 {
            assert!(
                is_readonly_execute_code(code),
                "valid read-only execute_code should pass: {code}"
            );
        }
    }

    #[test]
    fn security_gate_rejects_unspecified_hosts_duplicate_tokens_and_bad_cwd() {
        let gate = TirSecurityGate::from_token("tok-secret-123");
        let loopback = Some(IpAddr::V4(Ipv4Addr::LOCALHOST));

        // 0.0.0.0 and :: are NOT loopback hosts
        for bad_host in ["0.0.0.0", "0.0.0.0:8012", "::", "[::]:8012"] {
            assert_eq!(
                gate.authorize(
                    loopback,
                    [
                        ("X-Basalt-Kernel-Token", "tok-secret-123"),
                        ("Host", bad_host)
                    ],
                ),
                AuthDecision::Denied {
                    reason: AuthDenyReason::InvalidHostHeader
                },
                "unspecified host {bad_host} must be rejected"
            );
        }

        // Duplicate X-Basalt-Kernel-Token headers rejected
        assert_eq!(
            gate.authorize(
                loopback,
                [
                    ("X-Basalt-Kernel-Token", "wrong-token"),
                    ("X-Basalt-Kernel-Token", "tok-secret-123"),
                ],
            ),
            AuthDecision::Denied {
                reason: AuthDenyReason::InvalidToken
            }
        );

        // Null byte or sensitive X-Basalt-Cwd is stripped (never accepted)
        for bad_cwd in ["/tmp/safe\0evil", "/home/user/.ssh", "/etc/shadow"] {
            let dec = gate.authorize(
                loopback,
                [
                    ("X-Basalt-Kernel-Token", "tok-secret-123"),
                    ("X-Basalt-Cwd", bad_cwd),
                ],
            );
            match dec {
                AuthDecision::Authorized { cwd, .. } => {
                    assert!(
                        cwd.is_none(),
                        "invalid/sensitive cwd {bad_cwd:?} must not be accepted"
                    );
                }
                other => panic!("unexpected auth decision: {other:?}"),
            }
        }
    }

    #[test]
    fn sensitive_path_blocks_system_secrets_and_symlinks() {
        for p in [
            "/etc/shadow",
            "/proc/self/environ",
            "/home/user/.bash_history",
            "/home/user/.zsh_history",
            "/home/user/.git-credentials",
            "/home/user/.docker/config.json",
        ] {
            assert!(
                is_denied_sensitive_path(p),
                "sensitive path must be denied: {p}"
            );
        }

        #[cfg(unix)]
        {
            let dir = unique_temp_path("symlink-test");
            std::fs::create_dir_all(&dir).unwrap();
            let secret_file = dir.join(".env");
            std::fs::write(&secret_file, "SECRET=1\n").unwrap();
            let link_path = dir.join("harmless.txt");
            std::os::unix::fs::symlink(&secret_file, &link_path).unwrap();

            assert!(
                is_denied_sensitive_path(&link_path.to_string_lossy()),
                "symlink pointing to .env must be denied via canonicalization"
            );
            assert!(
                is_denied_sensitive_path_in_cwd("harmless.txt", Some(&dir.to_string_lossy())),
                "relative symlink inside cwd pointing to .env must be denied"
            );

            let _ = std::fs::remove_file(&link_path);
            let _ = std::fs::remove_file(&secret_file);
            let _ = std::fs::remove_dir(&dir);
        }
    }

    #[test]
    fn terminal_classifier_enforces_strict_flag_allowlists_and_rejects_leading_dash_targets() {
        let cwd = Some("/home/jeffrey-watts/barbatos");
        let rejected = [
            "systemctl status -evil",
            "journalctl -u -evil",
            "git show -evil",
            "git log --output=/tmp/pwn",
            "git log --ext-diff",
            "git diff --output=/tmp/pwn",
            "git diff --ext-diff",
            "git diff --unknown-flag",
            "git status --unknown-flag",
            "ls --unknown-flag crates",
            "ls -Z crates",
        ];
        for cmd in rejected {
            assert!(
                classify_readonly_terminal(cmd, cwd).is_none(),
                "command with unknown flag or leading-dash target must return None: {cmd}"
            );
        }
    }

    #[test]
    fn redact_secrets_handles_env_vars_json_bearer_aws_hf_pat_jwt_pgp_and_urls() {
        let sample = "\
OPENAI_API_KEY=my_openai_secret_123456
TIR_KERNEL_TOKEN=kernel_tok_987654
DB_PASSWORD=superpass1234
{\"api_key\": \"json_secret_value_1234\"}
Authorization: Bearer bearer_token_abcdef123456
aws=AKIAIOSFODNN7EXAMPLE
hf=hf_abcdefghijklmnopqrstuvwxyz1234
gh=github_pat_11ABCDEFGH0123456789_abcdefghijklmnop
jwt=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U
url=https://alice:s3cr3tp4ss@git.example.com/repo.git
-----BEGIN PGP PRIVATE KEY BLOCK-----
lQOYBGPtestpgpsecretmaterial
-----END PGP PRIVATE KEY BLOCK-----
safe_text=hello_world
";
        let scrubbed = redact_secrets(sample);
        for leaked in [
            "my_openai_secret_123456",
            "kernel_tok_987654",
            "superpass1234",
            "json_secret_value_1234",
            "bearer_token_abcdef123456",
            "AKIAIOSFODNN7EXAMPLE",
            "hf_abcdefghijklmnopqrstuvwxyz1234",
            "github_pat_11ABCDEFGH0123456789",
            "eyJhbGciOiJIUzI1NiJ9",
            "alice:s3cr3tp4ss",
            "lQOYBGPtestpgpsecretmaterial",
        ] {
            assert!(
                !scrubbed.contains(leaked),
                "secret must be redacted ({leaked}):\n{scrubbed}"
            );
        }
        assert!(scrubbed.contains("OPENAI_API_KEY=[REDACTED]"));
        assert!(scrubbed.contains("TIR_KERNEL_TOKEN=[REDACTED]"));
        assert!(scrubbed.contains("DB_PASSWORD=[REDACTED]"));
        assert!(scrubbed.contains("Authorization: Bearer [REDACTED]"));
        assert!(scrubbed.contains("safe_text=hello_world"));
    }

    #[test]
    fn fsm_motor_delegate_accepts_task_and_enforces_budget_and_sensitive_fs_inspect() {
        let mut fsm = TirSessionFsm::new(TirSessionConfig {
            mode: TirMode::KernelMerge,
            tier1_authorized: true,
            max_tir_calls: 2,
            ..Default::default()
        });

        // motor_delegate({"task": "...", "max_tokens": 512}) succeeds
        let dec = fsm.decide(&ToolCall {
            name: "motor_delegate".into(),
            arguments: json!({"task": "Prove sum of first n odds is n^2", "max_tokens": 512}),
            raw_payload: String::new(),
        });
        assert!(matches!(
            dec,
            TirDispatchDecision::MotorDelegate {
                ref subproblem,
                budget_tokens: 512,
                ..
            } if subproblem == "Prove sum of first n odds is n^2"
        ));

        // Direct fs_inspect on sensitive paths is refused
        let sens = fsm.decide(&ToolCall {
            name: "fs_inspect".into(),
            arguments: json!({"op": "read_lines", "path": "/etc/shadow"}),
            raw_payload: String::new(),
        });
        assert!(matches!(sens, TirDispatchDecision::RefusedTier1 { .. }));

        // Exhaust max_tir_calls budget -> decide() refuses further TIR calls
        fsm.record_pass(
            &[
                PassOutcome {
                    tool_name: "python_calc".into(),
                    summary: "1+1".into(),
                    output: "2".into(),
                    latency_ms: 1.0,
                    is_tier0: true,
                    is_error: false,
                },
                PassOutcome {
                    tool_name: "python_calc".into(),
                    summary: "2+2".into(),
                    output: "4".into(),
                    latency_ms: 1.0,
                    is_tier0: true,
                    is_error: false,
                },
            ],
            20,
        );
        let over_budget = fsm.decide(&ToolCall {
            name: "python_calc".into(),
            arguments: json!({"code": "3+3"}),
            raw_payload: String::new(),
        });
        assert!(matches!(
            over_budget,
            TirDispatchDecision::RefusedTier1 { .. }
        ));
    }

    #[test]
    fn fsm_pass_outcome_and_kv_fold_decoupling_and_reindexing() {
        // Output starting with "ERROR:" is NOT treated as failure when is_error == false
        let non_err = PassOutcome {
            tool_name: "fs_inspect".into(),
            summary: "read log".into(),
            output: "ERROR: sample line inside app.log".into(),
            latency_ms: 1.0,
            is_tier0: false,
            is_error: false,
        };
        assert!(!non_err.failed());

        // KV fold works even when kv_rollback_enabled == false, and re-indexes hop_index sequentially
        let mut fsm = TirSessionFsm::new(TirSessionConfig {
            mode: TirMode::KernelMerge,
            tier1_authorized: true,
            kv_rollback_enabled: false,
            kv_fold_enabled: true,
            ..Default::default()
        });
        let mk = |i: usize| {
            vec![PassOutcome {
                tool_name: "fs_inspect".into(),
                summary: format!("read_{i}"),
                output: format!("ok_{i}"),
                latency_ms: 1.0,
                is_tier0: false,
                is_error: false,
            }]
        };
        assert_eq!(fsm.record_pass(&mk(1), 700), KvAction::None);
        assert_eq!(fsm.record_pass(&mk(2), 700), KvAction::None);
        assert_eq!(fsm.record_pass(&mk(3), 250), KvAction::None);
        let fold = fsm.record_pass(&mk(4), 250);
        assert!(matches!(fold, KvAction::Fold { .. }));
        let indices: Vec<usize> = fsm.hops().iter().map(|h| h.hop_index).collect();
        assert_eq!(indices, vec![1, 2, 3]);
    }

    #[test]
    fn fsm_split_trailing_tool_ident_handles_multibyte_utf8_without_panic() {
        for (input, exp_before, exp_ident) in [
            ("done — python_calc", "done — ", Some("python_calc")),
            ("🚀fs_inspect", "🚀", Some("fs_inspect")),
            ("中文read_file", "中文", Some("read_file")),
            ("emoji only 🎉", "emoji only 🎉", None),
        ] {
            let (before, ident) = fsm::split_trailing_tool_ident(input);
            assert_eq!(before, exp_before);
            assert_eq!(ident.as_deref(), exp_ident);
        }

        // End-to-end through Inkling2StreamParser with multi-byte UTF-8 before invoke tag
        let raw = "结果—python_calc<|content_invoke_tool_json|>{\"code\":\"1+1\"}<|end_message|>";
        let mut p = Inkling2StreamParser::new();
        let mut events = p.feed(raw);
        events.extend(p.finish());
        assert!(events.iter().any(|e| matches!(
            e,
            Inkling2StreamEvent::ToolCall(tc) if tc.name == "python_calc"
        )));
    }

    #[test]
    fn tool_call_detector_handles_split_bare_json_prefix_across_chunks() {
        let mut det = ToolCallDetector::new();
        let mut calls = Vec::new();
        for chunk in [
            "prefix text {\"na",
            "me\": \"python_calc\", \"argu",
            "ments\": {\"code\": \"6*7\"}}",
        ] {
            calls.extend(det.feed(chunk));
        }
        calls.extend(det.flush());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "python_calc");
        assert_eq!(calls[0].arguments["code"], "6*7");
    }

    #[test]
    fn inkling2_stream_parser_strips_end_sampling_across_all_states_and_chunk_sizes() {
        let samples = [
            "<|message_model|><|content_text|>Hello world<|content_model_end_sampling|>",
            "<|message_model|><|content_thinking|>Thinking...<|content_model_end_sampling|>",
            "<|message_model|><|content_model_end_sampling|>",
            "Stray text<|content_model_end_sampling|>",
            "<|message_model|><|content_text|>Done<|end_message|><|content_model_end_sampling|>",
        ];
        for raw in samples {
            for step in [1usize, 3, 7, raw.len()] {
                let mut p = Inkling2StreamParser::new();
                let mut content = String::new();
                let mut reasoning = String::new();
                let bytes = raw.as_bytes();
                let mut i = 0;
                while i < bytes.len() {
                    let mut j = (i + step).min(bytes.len());
                    while j < bytes.len() && !raw.is_char_boundary(j) {
                        j += 1;
                    }
                    for ev in p.feed(&raw[i..j]) {
                        match ev {
                            Inkling2StreamEvent::Content(s) => content.push_str(&s),
                            Inkling2StreamEvent::Reasoning(s) => reasoning.push_str(&s),
                            Inkling2StreamEvent::ToolCall(_) => {}
                        }
                    }
                    i = j;
                }
                for ev in p.finish() {
                    match ev {
                        Inkling2StreamEvent::Content(s) => content.push_str(&s),
                        Inkling2StreamEvent::Reasoning(s) => reasoning.push_str(&s),
                        Inkling2StreamEvent::ToolCall(_) => {}
                    }
                }
                assert!(
                    !content.contains(TAG_END_SAMPLING) && !content.contains("<|content_model"),
                    "TAG_END_SAMPLING leaked into content (step={step}): {content:?}"
                );
                assert!(
                    !reasoning.contains(TAG_END_SAMPLING) && !reasoning.contains("<|content_model"),
                    "TAG_END_SAMPLING leaked into reasoning (step={step}): {reasoning:?}"
                );
            }
        }
    }

    #[tokio::test]
    async fn worker_client_never_retries_mutating_methods_and_preserves_other_callers_conn() {
        let sock_path = unique_temp_path("worker-mutating-noretry.sock");
        let _ = std::fs::remove_file(&sock_path);
        let listener = UnixListener::bind(&sock_path).unwrap();
        let req_count = Arc::new(AtomicUsize::new(0));
        let req_count_srv = Arc::clone(&req_count);

        let server = tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let rc = Arc::clone(&req_count_srv);
                tokio::spawn(async move {
                    let mut reader = BufReader::new(stream);
                    let mut line = String::new();
                    if reader.read_line(&mut line).await.unwrap_or(0) > 0 {
                        rc.fetch_add(1, Ordering::SeqCst);
                        // Drop connection immediately without replying (simulates crash mid-mutation)
                    }
                });
            }
        });

        let client = TirWorkerClient::from_socket(&sock_path);
        assert!(client
            .call("sandbox_patch", json!({"patch": "x"}))
            .await
            .is_err());
        assert_eq!(
            req_count.load(Ordering::SeqCst),
            1,
            "mutating sandbox_patch must NEVER be auto-retried"
        );

        server.abort();
        let _ = std::fs::remove_file(&sock_path);
    }

    // =========================================================================
    // 5. Read-only CUA inspection syscall (`cua_inspect`)
    // =========================================================================

    #[test]
    fn cua_inspect_allowlist_and_param_parsing() {
        assert_eq!(
            CUA_INSPECT_READONLY_TOOLS,
            &[
                "get_screen_size",
                "list_windows",
                "list_apps",
                "get_window_state",
                "get_cursor_position",
                "verify_state",
                "parse_visual_regions",
            ]
        );
        for tool in CUA_INSPECT_READONLY_TOOLS {
            assert!(is_allowed_cua_inspect_tool(tool), "{tool} must be allowed");
        }
        for denied in [
            "",
            "click",
            "type_text",
            "key_press",
            "screenshot",
            "get_screenshot",
            "drag",
            "GET_SCREEN_SIZE",
        ] {
            assert!(
                !is_allowed_cua_inspect_tool(denied),
                "mutating/unknown tool {denied:?} must be denied"
            );
        }

        // Sanitizes payload: only tool/args/max_chars survive, args object preserved.
        let params = build_cua_inspect_params(&json!({
            "tool": "get_window_state",
            "args": {"window_id": 42, "include_tree": true},
            "max_chars": 512,
            "extra_injected": "drop me"
        }))
        .unwrap();
        assert_eq!(
            params,
            json!({
                "tool": "get_window_state",
                "args": {"window_id": 42, "include_tree": true},
                "max_chars": 512
            })
        );

        // Missing/null args default to {} and missing max_chars uses the default budget.
        let params = build_cua_inspect_params(&json!({"tool": "get_screen_size"})).unwrap();
        assert_eq!(
            params,
            json!({
                "tool": "get_screen_size",
                "args": {},
                "max_chars": CUA_INSPECT_DEFAULT_MAX_CHARS
            })
        );
        let params =
            build_cua_inspect_params(&json!({"tool": "list_windows", "args": null})).unwrap();
        assert_eq!(params["args"], json!({}));

        // max_chars is clamped into 1..=CUA_INSPECT_MAX_CHARS_LIMIT.
        let zero = build_cua_inspect_params(&json!({"tool": "list_apps", "max_chars": 0})).unwrap();
        assert_eq!(zero["max_chars"], json!(CUA_INSPECT_DEFAULT_MAX_CHARS));
        let huge = build_cua_inspect_params(&json!({"tool": "list_apps", "max_chars": 9_999_999}))
            .unwrap();
        assert_eq!(huge["max_chars"], json!(CUA_INSPECT_MAX_CHARS_LIMIT));

        // Empty / non-allowlisted tool and non-object args are hard errors.
        assert!(build_cua_inspect_params(&json!({})).is_err());
        assert!(build_cua_inspect_params(&json!({"tool": "  "})).is_err());
        let err =
            build_cua_inspect_params(&json!({"tool": "click", "args": {"x": 1}})).unwrap_err();
        assert!(
            err.contains("not an allowlisted read-only CUA tool"),
            "{err}"
        );
        let err = build_cua_inspect_params(&json!({"tool": "list_windows", "args": ["bad"]}))
            .unwrap_err();
        assert!(err.contains("must be a JSON object"), "{err}");
    }

    #[test]
    fn cua_inspect_dispatches_to_tier1_worker_and_refuses_unlisted_tools() {
        let fsm = TirSessionFsm::new(TirSessionConfig {
            mode: TirMode::KernelMerge,
            tier1_authorized: true,
            readonly_only: true,
            cwd: Some("/home/jeffrey-watts/barbatos".to_string()),
            ..Default::default()
        });

        let dec = fsm.decide(&ToolCall {
            name: "cua_inspect".into(),
            arguments: json!({
                "tool": "get_window_state",
                "args": {"window_id": 7},
                "max_chars": 256
            }),
            raw_payload: String::new(),
        });
        match dec {
            TirDispatchDecision::InterceptTier1 {
                worker_method,
                worker_params,
                summary,
                ..
            } => {
                assert_eq!(worker_method, "cua_inspect");
                assert_eq!(
                    worker_params,
                    json!({
                        "tool": "get_window_state",
                        "args": {"window_id": 7},
                        "max_chars": 256
                    })
                );
                assert_eq!(summary, "cua_inspect(get_window_state)");
            }
            other => panic!("expected InterceptTier1, got {other:?}"),
        }

        // Read-only CUA syscall is parallel-eligible and dedups canonically.
        let dec_parallel = fsm.decide(&ToolCall {
            name: "cua_inspect".into(),
            arguments: json!({"tool": "get_screen_size", "args": {}}),
            raw_payload: String::new(),
        });
        assert!(is_decision_parallel_eligible(&dec_parallel));
        assert_eq!(
            canonical_dedup_key(&dec_parallel).unwrap(),
            r#"t1:cua_inspect:{"args":{},"max_chars":8000,"tool":"get_screen_size"}"#
        );
        assert!(READONLY_WORKER_METHODS.contains(&"cua_inspect"));

        // Non-allowlisted / mutating CUA tool must be refused, never dispatched.
        let refused = fsm.decide(&ToolCall {
            name: "cua_inspect".into(),
            arguments: json!({"tool": "click", "args": {"x": 10, "y": 20}}),
            raw_payload: String::new(),
        });
        assert!(
            matches!(refused, TirDispatchDecision::RefusedTier1 { .. }),
            "click must be refused, got {refused:?}"
        );

        // Malformed args must be refused.
        let refused = fsm.decide(&ToolCall {
            name: "cua_inspect".into(),
            arguments: json!({"tool": "list_windows", "args": "not-an-object"}),
            raw_payload: String::new(),
        });
        assert!(matches!(refused, TirDispatchDecision::RefusedTier1 { .. }));

        // Unauthorized callers cannot reach cua_inspect even with an allowlisted tool.
        let unauth = TirSessionFsm::new(TirSessionConfig {
            mode: TirMode::KernelMerge,
            tier1_authorized: false,
            ..Default::default()
        });
        let refused = unauth.decide(&ToolCall {
            name: "cua_inspect".into(),
            arguments: json!({"tool": "list_windows"}),
            raw_payload: String::new(),
        });
        assert!(matches!(refused, TirDispatchDecision::RefusedTier1 { .. }));
    }

    #[test]
    fn wave2_security_regressions_triple_quote_proc_symlink_and_redaction() {
        // 1. Triple-quoted string inside open() cannot hide a write mode argument.
        let bypass_attempt = r#"open("""foo")""", "w")"#;
        assert!(
            !is_readonly_execute_code(bypass_attempt),
            "triple-quoted open() write bypass must be rejected"
        );
        let bypass_squote = r#"open('''bar')''', 'a')"#;
        assert!(
            !is_readonly_execute_code(bypass_squote),
            "single-triple-quoted open() write bypass must be rejected"
        );
        // Meanwhile, literal "open(" inside a docstring/string is NOT a real open() call.
        let harmless_doc = r#"msg = "do not call open('x', 'w') here"; print(len(msg))"#;
        assert!(
            is_readonly_execute_code(harmless_doc),
            "string literal mentioning open() must not false-positive"
        );

        // 2. /proc sensitive entries beyond environ are blocked.
        for p in [
            "/proc/self/cmdline",
            "/proc/self/maps",
            "/proc/self/mem",
            "/proc/self/fd/3",
            "/proc/self/root/etc/passwd",
        ] {
            assert!(
                is_denied_sensitive_path(p),
                "sensitive /proc path {p} must be denied"
            );
        }

        // 3. Multi-level non-existent path beneath a symlink pointing to .ssh is caught.
        let tmp = std::env::temp_dir().join(format!("barbatos_sym_test_{}", std::process::id()));
        let ssh_dir = tmp.join(".ssh");
        let link = tmp.join("innocent_link");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&ssh_dir).unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&ssh_dir, &link).unwrap();
            let nested = link.join("sub").join("deep").join("nonexistent_key");
            assert!(
                is_denied_sensitive_path(&nested.to_string_lossy()),
                "nested non-existent path under symlink to .ssh must be denied"
            );
        }
        let _ = std::fs::remove_dir_all(&tmp);

        // 4. Redaction covers non-HTTP DSNs, Basic/Token auth, and truncated PEM blocks.
        let sample = "db=postgres://admin:supersecret99@db.internal:5432/prod \
                      auth=Basic dXNlcjpwYXNzMTIzNDU2 \
                      -----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEAtokenBodyTruncated";
        let scrubbed = redact_secrets(sample);
        assert!(!scrubbed.contains("supersecret99"), "DSN password leaked: {scrubbed}");
        assert!(!scrubbed.contains("dXNlcjpwYXNzMTIzNDU2"), "Basic auth leaked: {scrubbed}");
        assert!(!scrubbed.contains("MIIEpAIBAAKCAQEA"), "truncated PEM leaked: {scrubbed}");
    }
}
