# MOD-874 Validation & Bug Report — {{matrix_row}} ({{model_label}})

- **Report ID:** `{{report_id}}`
- **Generated At (UTC):** `{{generated_at}}`
- **Run Mode:** `{{run_mode}}`
- **Matrix Row:** `{{matrix_row}}` (`{{matrix_description}}`)
- **Model Target:** `{{model_label}}`
- **Profile ID:** `{{profile_id}}`
- **Profile SHA-256:** `{{profile_sha256}}`
- **Provenance Status:** `{{provenance_status}}`
- **Overall Verdict:** `{{verdict}}`

---

## 1. Hardware Fingerprint

| Field | Value |
|---|---|
| Vendor / Backend | `{{vendor}}` / `{{backend}}` |
| Arch Tag | `{{arch_tag}}` |
| GPU Model | `{{gpu_model}}` (count: `{{gpu_count}}`) |
| VRAM / Memory Class | `{{vram_gib}} GiB` (`{{mem_class}}`) |
| Bandwidth | `{{bandwidth_gbps}} GB/s` |
| Host RAM | `{{host_ram_gib}} GiB` |
| Driver / CUDA Min | `{{driver_min}}` / `{{cuda_min}}` |

---

## 2. Preserved Engine Gate Order (MOD-84 -> D3 -> MOD-5)

1. **Gate 1 — MOD-84 Compile Proof:** `{{gate_mod84_status}}` — {{gate_mod84_detail}}
2. **Gate 2 — D3 After-Hours & Schedule Guard:** `{{gate_d3_status}}` — {{gate_d3_detail}}
3. **Gate 3 — MOD-5 on Fenrir / Xid Guard:** `{{gate_mod5_status}}` — {{gate_mod5_detail}}

---

## 3. Install / Uninstall / Reinstall Loop Results

| Phase | Status | Details |
|---|---|---|
| `install` (HF `lEWFkRAD/Barbatos-Packs`) | `{{loop_install_status}}` | {{loop_install_detail}} |
| `first-run probe` (`bootstrap`) | `{{loop_probe_status}}` | {{loop_probe_detail}} |
| `SHA-256 pack verify` | `{{loop_sha_status}}` | {{loop_sha_detail}} |
| `serve /health & /v1/models` | `{{loop_serve_status}}` | {{loop_serve_detail}} |
| `chat turn` | `{{loop_chat_status}}` | {{loop_chat_detail}} |
| `uninstall` (clean removal) | `{{loop_uninstall_status}}` | {{loop_uninstall_detail}} |
| `reinstall` (clean state) | `{{loop_reinstall_status}}` | {{loop_reinstall_detail}} |

---

## 4. Hill-Climb Metrics (`Muse Glimmer` / `Qwen4`)

| Metric | Value |
|---|---|
| Workload Preset | `{{workload_preset}}` |
| Trials Run / Accepted | `{{trials_run}}` / `{{accepted_trials}}` |
| Parity Canary | `{{parity_canary_passed}}` |
| Composite Score | `{{composite_score}}` |
| Short TTFT (ms) | `{{short_ttft_ms}}` |
| Cold Prefill (tok/s) | `{{cold_6k_prefill_tok_s}}` |
| Warm Prefix Reuse (tok/s) | `{{warm_prefix_reuse_tok_s}}` |
| C1 Decode (tok/s) | `{{c1_decode_tok_s}}` |

---

## 5. Observed Anomalies, Xid / Thermal / VRAM Headroom

{{anomalies_section}}

---

## 6. Follow-Up Actions

{{followup_section}}
