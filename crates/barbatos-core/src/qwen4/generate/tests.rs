use super::helpers::{
    aligned_piggyback_take, clip_take_before_df2_tail, is_redundant_tir_tool_schema,
    parse_df2_prefill_tail, parse_piggyback_chunk, parse_piggyback_disabled,
    tool_call_may_intercept_tir, DeltaBatchBuf,
};
use super::logprobs::build_qwen4_token_logprob;
use super::{effective_think_ceiling, hop_budget, require_room, ContextOverflow};
use crate::qwen4::TopKLogitSummary;

#[test]
fn physical_limits() {
    assert!(require_room(7, 1, 8).is_ok());
    for (p, n) in [(8, 1), (9, 0), (7, usize::MAX)] {
        assert!(require_room(p, n, 8).unwrap_err().is::<ContextOverflow>());
    }
    assert_eq!(hop_budget(None, Some(16000), 6144), Some(6144));
    assert_eq!(hop_budget(Some(usize::MAX), Some(16000), 6144), Some(16000));
}

mod logprob_tests {
    use super::*;

    #[test]
    fn builds_exact_openai_token_logprob_from_topk_summary() {
        let summary = TopKLogitSummary {
            token_ids: vec![33, 32, 34],
            probs: vec![0.80, 0.15, 0.04],
            entropy: 0.62,
            margin: 0.65,
            loop_drift: 0.0,
            hidden_state: None,
        };
        let bytes_for = |tid: u32| match tid {
            32 => b"A".to_vec(),
            33 => b"B".to_vec(),
            34 => b"C".to_vec(),
            _ => b"?".to_vec(),
        };
        let lp = build_qwen4_token_logprob(bytes_for, 33, &summary, 2);
        assert_eq!(lp.token, "B");
        assert_eq!(lp.bytes, vec![b'B']);
        assert!((lp.logprob - (0.80f64).ln()).abs() < 1e-6);
        assert_eq!(lp.top_logprobs.len(), 2);
        assert_eq!(lp.top_logprobs[0].token, "B");
        assert_eq!(lp.top_logprobs[1].token, "A");
        assert!((lp.top_logprobs[1].logprob - (0.15f64).ln()).abs() < 1e-6);
        assert!((lp.entropy - 0.62).abs() < 1e-6);
        assert!((lp.margin - 0.65).abs() < 1e-6);
    }

    #[test]
    fn tail_sample_outside_topk_stays_finite_and_bounded() {
        let summary = TopKLogitSummary {
            token_ids: vec![1, 2],
            probs: vec![0.70, 0.25],
            entropy: 0.8,
            margin: 0.45,
            loop_drift: 0.0,
            hidden_state: None,
        };
        let lp = build_qwen4_token_logprob(|_| b"D".to_vec(), 99, &summary, 0);
        assert!(lp.logprob.is_finite());
        assert!(lp.logprob <= (0.05f64 + 1e-6).ln());
        assert!(lp.top_logprobs.is_empty());
    }

    #[test]
    fn effective_think_ceiling_caps_unbounded_only_when_configured() {
        // Default (cap=0) matches legacy `max_tokens - min(max_tokens/4, 2048)`.
        assert_eq!(effective_think_ceiling(16384, None, 0), Some(14336));
        assert_eq!(effective_think_ceiling(256, None, 6144), None);

        // Configured default cap applies to unbounded callers (`None`), never overrides explicit budget.
        assert_eq!(effective_think_ceiling(16384, None, 6144), Some(6144));
        assert_eq!(effective_think_ceiling(4096, None, 6144), Some(3072));
        assert_eq!(
            effective_think_ceiling(16384, Some(12288), 6144),
            Some(14336)
        );
        assert_eq!(effective_think_ceiling(16384, None, 32), Some(128));
    }
}

mod qwen4_tir_dedup_tests {
    use super::{is_redundant_tir_tool_schema, tool_call_may_intercept_tir};
    use std::collections::HashSet;

    #[test]
    fn redundant_tir_tool_schema_deduplication_works() {
        let mut client = HashSet::new();
        client.insert("read_file".to_string());
        client.insert("search_files".to_string());
        client.insert("hindsight_recall".to_string());

        assert!(is_redundant_tir_tool_schema(
            "fs_inspect",
            true,
            &client,
            true
        ));
        assert!(is_redundant_tir_tool_schema(
            "kb_recall",
            true,
            &client,
            true
        ));
        assert!(is_redundant_tir_tool_schema(
            "ctx_grep", true, &client, true
        ));
        assert!(is_redundant_tir_tool_schema(
            "ctx_lines",
            true,
            &client,
            true
        ));
        assert!(is_redundant_tir_tool_schema(
            "ctx_info", true, &client, true
        ));

        // Unique TIR capabilities are NEVER deduplicated.
        assert!(!is_redundant_tir_tool_schema(
            "python_calc",
            true,
            &client,
            true
        ));
        assert!(!is_redundant_tir_tool_schema(
            "sys_probe",
            true,
            &client,
            true
        ));
        assert!(!is_redundant_tir_tool_schema(
            "sandbox_patch",
            true,
            &client,
            true
        ));
        assert!(!is_redundant_tir_tool_schema(
            "sandbox_test",
            true,
            &client,
            true
        ));

        // When intercept is off or dedup is disabled, keep all TIR schemas.
        assert!(!is_redundant_tir_tool_schema(
            "fs_inspect",
            false,
            &client,
            true
        ));
        assert!(!is_redundant_tir_tool_schema(
            "fs_inspect",
            true,
            &client,
            false
        ));

        // TIR-only callers with no outer tools keep every TIR schema.
        let empty = HashSet::new();
        assert!(!is_redundant_tir_tool_schema(
            "fs_inspect",
            true,
            &empty,
            true
        ));
        assert!(!is_redundant_tir_tool_schema(
            "kb_recall",
            true,
            &empty,
            true
        ));
    }

    #[test]
    fn tool_call_may_intercept_tir_preserves_dflash2_for_outer_tools() {
        // TIR disabled or outer tool already emitted -> never blocks speculation.
        assert!(!tool_call_may_intercept_tir("", false, false, false));
        assert!(!tool_call_may_intercept_tir(
            "<function=read_file>",
            true,
            true,
            false
        ));

        // Before `<function=...>` header closes, stay conservative.
        assert!(tool_call_may_intercept_tir(
            "\n<function=write_fi",
            true,
            false,
            false
        ));

        // Confirmed pure outer tools stay in full DFlash2 speculation!
        assert!(!tool_call_may_intercept_tir(
            "\n<function=write_file>\n<parameter=path>",
            true,
            false,
            false
        ));
        assert!(!tool_call_may_intercept_tir(
            "\n<function=edit_file>\n<parameter=path>",
            true,
            false,
            false
        ));
        assert!(!tool_call_may_intercept_tir(
            "\n<function=web_fetch>\n<parameter=url>",
            true,
            false,
            false
        ));
        assert!(!tool_call_may_intercept_tir(
            "\n<function=mcp_plugin>\n<parameter=plugin>",
            true,
            false,
            false
        ));

        // TIR Tier-0, Tier-1, and transparent-intercept candidates still guard rollback safety.
        assert!(tool_call_may_intercept_tir(
            "\n<function=python_calc>\n",
            true,
            false,
            false
        ));
        assert!(tool_call_may_intercept_tir(
            "\n<function=sys_probe>\n",
            true,
            false,
            false
        ));
        assert!(tool_call_may_intercept_tir(
            "\n<function=read_file>\n",
            true,
            false,
            false
        ));
        assert!(tool_call_may_intercept_tir(
            "\n<function=terminal>\n",
            true,
            false,
            false
        ));

        // Pending TIR batch always stays conservative because closing an outer call flushes it.
        assert!(tool_call_may_intercept_tir(
            "\n<function=write_file>\n",
            true,
            false,
            true
        ));
    }
}

mod piggyback_tile_tests {
    use super::*;

    #[test]
    fn piggyback_env_parsers_handle_defaults_clamps_and_false_values() {
        assert_eq!(parse_df2_prefill_tail(None), 2048);
        assert_eq!(parse_df2_prefill_tail(Some("512")), 512);
        assert_eq!(parse_df2_prefill_tail(Some(" 1024 ")), 1024);
        assert_eq!(parse_df2_prefill_tail(Some("16")), 64);
        assert_eq!(parse_df2_prefill_tail(Some("4096")), 2048);
        assert_eq!(parse_df2_prefill_tail(Some("bogus")), 2048);

        assert!(!parse_piggyback_disabled(None));
        assert!(!parse_piggyback_disabled(Some("")));
        assert!(!parse_piggyback_disabled(Some("   ")));
        assert!(!parse_piggyback_disabled(Some("0")));
        assert!(!parse_piggyback_disabled(Some(" 0 ")));
        assert!(!parse_piggyback_disabled(Some("false")));
        assert!(!parse_piggyback_disabled(Some("FALSE")));
        assert!(parse_piggyback_disabled(Some("1")));
        assert!(parse_piggyback_disabled(Some("true")));

        assert_eq!(parse_piggyback_chunk(None, 512), 512);
        assert_eq!(parse_piggyback_chunk(Some("256"), 512), 256);
        assert_eq!(parse_piggyback_chunk(Some("4"), 512), 16);
        assert_eq!(parse_piggyback_chunk(Some("4096"), 512), 1024);
        assert_eq!(parse_piggyback_chunk(Some("bad"), 256), 256);
    }

    #[test]
    fn aligned_piggyback_take_fits_tile_buckets_without_tail_wave() {
        // Target 256 with dec_now in 1..=24 keeps M = take + dec_now == 256 when remaining > 256.
        for dec in 1..=24usize {
            let take = aligned_piggyback_take(1000, 256, 1000, dec);
            assert_eq!(take + dec, 256, "dec={dec}");
        }
        // Target 512 and 128 buckets align identically.
        assert_eq!(aligned_piggyback_take(2000, 512, 1000, 12), 500);
        assert_eq!(aligned_piggyback_take(2000, 128, 1000, 24), 104);
        // dec_now > QWEN4_MAX_BATCH_DECODE clamps to mixed piggyback's 24-lane decode cap.
        assert_eq!(aligned_piggyback_take(2000, 256, 1000, 48), 232);
        // Floor of 64 (or cap when target_chunk < 64) prevents tiny chunks.
        assert_eq!(aligned_piggyback_take(2000, 72, 1000, 24), 64);
        assert_eq!(aligned_piggyback_take(2000, 32, 1000, 8), 32);
        // When remaining <= cap, take all remaining in one pass instead of splitting.
        assert_eq!(aligned_piggyback_take(256, 256, 1000, 8), 256);
        assert_eq!(aligned_piggyback_take(200, 256, 1000, 8), 200);
        assert_eq!(aligned_piggyback_take(0, 256, 1000, 8), 0);
        // Respects max_piggy_rows ceiling.
        assert_eq!(aligned_piggyback_take(1000, 512, 300, 8), 300);
    }

    #[test]
    fn clip_take_before_df2_tail_keeps_pre_tail_tokens_on_piggyback_path() {
        // Crossing df2_start while piggybacking clips take to df2_start - off.
        assert_eq!(clip_take_before_df2_tail(508, 508, 952, true, true), 444);
        // Already ending at or before df2_start: unchanged.
        assert_eq!(clip_take_before_df2_tail(0, 508, 952, true, true), 508);
        assert_eq!(clip_take_before_df2_tail(508, 444, 952, true, true), 444);
        // Already at or past df2_start: unchanged.
        assert_eq!(clip_take_before_df2_tail(952, 256, 952, true, true), 256);
        assert_eq!(clip_take_before_df2_tail(1000, 256, 952, true, true), 256);
        // Not needing DF2 tail (e.g. dec_now >= df2_max_batch) or cannot piggyback: unchanged.
        assert_eq!(clip_take_before_df2_tail(508, 508, 952, true, false), 508);
        assert_eq!(clip_take_before_df2_tail(508, 508, 952, false, true), 508);
    }

    #[test]
    fn stop_filter_never_leaks_stop_sequence_across_split_tokens() {
        use super::super::decode::push_content_with_stop_filter;
        let stops = vec!["END_HERE".to_string(), "###".to_string()];
        let mut pending = String::new();
        let mut buf = DeltaBatchBuf::with_capacity(64);
        let mut emitted = String::new();
        let chunks = ["Hello ", "wor", "ld END_", "HERE trailing junk"];
        let mut stopped = false;
        for c in chunks {
            if push_content_with_stop_filter(c, &mut pending, &stops, &mut buf) {
                stopped = true;
                break;
            }
        }
        buf.flush(&mut |s, _| emitted.push_str(s));
        assert!(stopped);
        assert_eq!(emitted, "Hello world ");
        assert!(pending.is_empty());
    }
}

mod async_overlap_tests {
    use super::*;

    #[test]
    fn delta_batch_buf_coalesces_adjacent_same_mode_and_preserves_order() {
        let mut buf = DeltaBatchBuf::with_capacity(64);
        buf.push("Hel", true);
        buf.push("lo", true);
        buf.push(" ", true);
        buf.push("world", false);
        buf.push("!", false);
        buf.push("", false);
        buf.push("again", true);

        let mut seen: Vec<(String, bool)> = Vec::new();
        buf.flush(&mut |s, r| seen.push((s.to_string(), r)));
        assert_eq!(
            seen,
            vec![
                ("Hello ".to_string(), true),
                ("world!".to_string(), false),
                ("again".to_string(), true),
            ]
        );
        // Second flush is a no-op and buffers are reused cleanly.
        seen.clear();
        buf.flush(&mut |s, r| seen.push((s.to_string(), r)));
        assert!(seen.is_empty());
    }

    #[test]
    fn no_lt_fast_path_condition_is_exact_for_all_tag_prefixes() {
        let needles = ["</think>", "<think>", "<tool_call>", "<tool_batch>"];
        for needle in needles {
            for k in 1..=needle.len() {
                assert!(
                    needle.as_bytes()[..k].contains(&b'<'),
                    "every non-empty prefix of {needle} must contain '<'"
                );
            }
        }
    }
}
