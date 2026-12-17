//! Scope wide kernels to actual, already-validated BatchSpec targets. All switches
//! are immutable for the lifetime of CUDA graphs. No effect on prefill or decode.
use std::sync::OnceLock;

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(super) struct Paths {
    pub hc: bool,
    pub shared: bool,
    pub head: bool,
    pub gemm: bool,
    pub decode64: bool,
}

impl Paths {
    #[inline]
    pub(super) fn has_verify32(self) -> bool {
        self.hc || self.shared || self.head || self.gemm
    }

    pub(super) fn configured() -> Self {
        static CONFIG: OnceLock<Paths> = OnceLock::new();
        *CONFIG.get_or_init(|| {
            let enabled = |name| std::env::var(name).as_deref() == Ok("1");
            Self {
                hc: enabled("BARBATOS_QWEN4_VERIFY_HC32"),
                shared: enabled("BARBATOS_QWEN4_VERIFY_SHEXP32"),
                head: enabled("BARBATOS_QWEN4_VERIFY_HEAD32"),
                gemm: enabled("BARBATOS_QWEN4_VERIFY_GEMM32"),
                decode64: false,
            }
        })
    }

    /// Geometry is (hidden width, HC count, low rank, shared FF width).
    /// Routes ANY validated `BatchSpec { b, k }` rectangle (`2 <= b <= cap`, `2 <= k <= MAX_K`,
    /// `rows == b * k`):
    /// - `rows in 25..=32` -> `SinglePass32` (`verify32`, respecting per-path flags `self`)
    /// - `rows in 33..=48` (with `SPEC24` cap) -> `Batch64` (`decode64 = true`, all fast paths on)
    pub(super) fn for_target(
        self,
        cuda: bool,
        cap: usize,
        spec: Option<(usize, usize)>,
        rows: usize,
        geom: (usize, usize, usize, usize),
    ) -> Self {
        let Some((b, k)) = spec else {
            return Self::default();
        };
        let eff_cap = cap.min(super::QWEN4_BATCH_SPEC_MAX_B_SPEC24);
        if !cuda
            || b < 2
            || b > eff_cap
            || !(2..=super::QWEN4_BATCH_SPEC_MAX_K).contains(&k)
            || b.checked_mul(k) != Some(rows)
            || geom != (2048, 4, 256, 512)
        {
            return Self::default();
        }
        if cap == super::QWEN4_BATCH_SPEC_MAX_B_SPEC24 && (33..=48).contains(&rows) {
            return Self {
                hc: true,
                shared: true,
                head: true,
                gemm: true,
                decode64: true,
            };
        }
        if (25..=32).contains(&rows) {
            return Self {
                head: self.hc && self.head,
                decode64: false,
                ..self
            };
        }
        Self::default()
    }

    /// Pure opt-in activation for the wide batch decode kernels
    /// (`BARBATOS_QWEN4_BATCH64=1` -> rows 25..=64, `BARBATOS_QWEN4_BATCH128=1` -> rows 25..=128,
    /// Linux CUDA, odd or even).
    /// Requires the latched decode cap to be 64 or 128 and the Qwen4-35B-A3B geometry.
    pub(super) fn for_batch_decode64(
        cuda: bool,
        decode_cap: usize,
        rows: usize,
        geom: (usize, usize, usize, usize),
    ) -> Self {
        if !cuda
            || !(decode_cap == super::QWEN4_MAX_BATCH_DECODE_64
                || decode_cap == super::QWEN4_MAX_BATCH_DECODE_128)
            || !(super::QWEN4_MAX_BATCH_DECODE + 1..=decode_cap).contains(&rows)
            || geom != (2048, 4, 256, 512)
        {
            return Self::default();
        }
        Self {
            hc: true,
            shared: true,
            head: true,
            gemm: true,
            decode64: true,
        }
    }
}

/// Latched opt-in for the rows 25..=32 dense BF16 router and Q8 attn_out GEMM routes
/// (`BARBATOS_QWEN4_VERIFY_BF16_32=1`). Default OFF leaves all legacy paths untouched.
pub(super) fn bf16_gemm32_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("BARBATOS_QWEN4_VERIFY_BF16_32").as_deref() == Ok("1"))
}

/// Latched snapshot of the process-wide Qwen4 speculative / wide-kernel flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct SpecFlagsSnapshot {
    pub wide_spec: bool,
    pub spec16: bool,
    pub spec24: bool,
    pub mixed_spec: bool,
    pub draft_lru: bool,
    pub hc32: bool,
    pub shexp32: bool,
    pub head32: bool,
    pub gemm32: bool,
    pub max_batch_decode: usize,
    pub max_slots: usize,
}

impl SpecFlagsSnapshot {
    pub fn current() -> Self {
        static SNAP: OnceLock<SpecFlagsSnapshot> = OnceLock::new();
        *SNAP.get_or_init(|| {
            let enabled = |name| std::env::var(name).as_deref() == Ok("1");
            let paths = Paths::configured();
            let wide_spec = cfg!(target_os = "linux")
                && enabled("BARBATOS_QWEN4_WIDE_SPEC_BATCH");
            let spec16 = enabled("BARBATOS_QWEN4_SPEC16");
            Self {
                wide_spec,
                spec16,
                spec24: wide_spec && spec16 && enabled("BARBATOS_QWEN4_SPEC24"),
                mixed_spec: super::qwen4_mixed_spec_enabled(),
                draft_lru: enabled("BARBATOS_QWEN4_DRAFT_LRU"),
                hc32: paths.hc,
                shexp32: paths.shared,
                head32: paths.head,
                gemm32: paths.gemm,
                max_batch_decode: super::qwen4_max_batch_decode(),
                max_slots: super::qwen4_max_slots(),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const G: (usize, usize, usize, usize) = (2048, 4, 256, 512);
    const ALL: Paths = Paths {
        hc: true,
        shared: true,
        head: true,
        gemm: true,
        decode64: false,
    };
    #[test]
    fn only_supported_rectangles() {
        let off = Paths::default();
        let decode64_all = Paths {
            hc: true,
            shared: true,
            head: true,
            gemm: true,
            decode64: true,
        };
        for b in 0..=32 {
            for k in 0..=10 {
                for cap in [6, 12, 16, 24] {
                    let rows = b * k;
                    let got = ALL.for_target(true, cap, Some((b, k)), rows, G);
                    let valid = b >= 2 && b <= cap && (2..=8).contains(&k);
                    let expected = if valid && cap == 24 && (33..=48).contains(&rows) {
                        decode64_all
                    } else if valid && (25..=32).contains(&rows) {
                        ALL
                    } else {
                        off
                    };
                    assert_eq!(got, expected, "b={b} k={k} cap={cap} rows={rows}");
                }
            }
        }
        for r in 0..=40 {
            assert_eq!(ALL.for_target(true, 16, None, r, G), off);
            assert_eq!(ALL.for_target(false, 16, Some((16, 2)), r, G), off);
            assert_eq!(
                ALL.for_target(true, 16, Some((16, 2)), r, G),
                if r == 32 { ALL } else { off }
            );
            assert_eq!(
                ALL.for_target(true, 6, Some((4, 8)), r, G),
                if r == 32 { ALL } else { off }
            );
            assert_eq!(
                ALL.for_target(true, 6, Some((5, 6)), r, G),
                if r == 30 { ALL } else { off }
            );
            assert_eq!(
                ALL.for_target(true, 6, Some((6, 5)), r, G),
                if r == 30 { ALL } else { off }
            );
        }
        assert_eq!(ALL.for_target(true, 16, Some((usize::MAX, 2)), 32, G), off);
        for g in [
            (1024, 4, 256, 512),
            (2048, 3, 256, 512),
            (2048, 4, 128, 512),
            (2048, 4, 256, 1024),
        ] {
            assert_eq!(ALL.for_target(true, 16, Some((13, 2)), 26, g), off);
            assert_eq!(ALL.for_target(true, 6, Some((4, 8)), 32, g), off);
        }
    }
    #[test]
    fn independent_opt_ins() {
        for mask in 0..16 {
            let selected = Paths {
                hc: mask & 1 != 0,
                shared: mask & 2 != 0,
                head: mask & 4 != 0,
                gemm: mask & 8 != 0,
                decode64: false,
            };
            let got = selected.for_target(true, 16, Some((14, 2)), 28, G);
            assert_eq!(got.hc, selected.hc);
            assert_eq!(got.shared, selected.shared);
            assert_eq!(got.head, selected.hc && selected.head);
            assert_eq!(got.gemm, selected.gemm);
        }
    }
    #[test]
    fn snapshot_serializes_all_keys() {
        let v = serde_json::to_value(SpecFlagsSnapshot::current()).unwrap();
        let obj = v.as_object().expect("snapshot must serialize as an object");
        for key in [
            "wide_spec",
            "spec16",
            "spec24",
            "mixed_spec",
            "draft_lru",
            "hc32",
            "shexp32",
            "head32",
            "gemm32",
            "max_batch_decode",
            "max_slots",
        ] {
            assert!(obj.contains_key(key), "missing key {key}");
        }
        assert_eq!(obj.len(), 11);
    }

    #[test]
    fn latched_mode_matches_process() {
        let p = Paths::configured();
        assert_eq!(
            p.hc,
            std::env::var("BARBATOS_QWEN4_VERIFY_HC32").as_deref() == Ok("1")
        );
        assert_eq!(
            p.shared,
            std::env::var("BARBATOS_QWEN4_VERIFY_SHEXP32").as_deref() == Ok("1")
        );
        assert_eq!(
            p.head,
            std::env::var("BARBATOS_QWEN4_VERIFY_HEAD32").as_deref() == Ok("1")
        );
        assert_eq!(
            p.gemm,
            std::env::var("BARBATOS_QWEN4_VERIFY_GEMM32").as_deref() == Ok("1")
        );
        assert_eq!(
            bf16_gemm32_enabled(),
            std::env::var("BARBATOS_QWEN4_VERIFY_BF16_32").as_deref() == Ok("1")
        );
    }

    #[test]
    fn batch64_paths_activation_covers_rows_and_decode_cap() {
        let off = Paths::default();
        let on = Paths {
            hc: true,
            shared: true,
            head: true,
            gemm: true,
            decode64: true,
        };
        for cuda in [false, true] {
            for decode_cap in [24usize, 64, 128] {
                for rows in [24usize, 25, 32, 33, 64, 65, 96, 127, 128, 129] {
                    let expected = cuda
                        && (decode_cap == 64 || decode_cap == 128)
                        && (25..=decode_cap).contains(&rows);
                    let got = Paths::for_batch_decode64(cuda, decode_cap, rows, G);
                    assert_eq!(
                        got,
                        if expected { on } else { off },
                        "cuda={cuda} decode_cap={decode_cap} rows={rows}"
                    );
                }
            }
        }
        for g in [
            (1024, 4, 256, 512),
            (2048, 3, 256, 512),
            (2048, 4, 128, 512),
            (2048, 4, 256, 1024),
        ] {
            assert_eq!(Paths::for_batch_decode64(true, 64, 25, g), off);
            assert_eq!(Paths::for_batch_decode64(true, 64, 64, g), off);
            assert_eq!(Paths::for_batch_decode64(true, 128, 96, g), off);
            assert_eq!(Paths::for_batch_decode64(true, 128, 128, g), off);
        }
    }

    #[test]
    fn batch64_paths_ignores_env_wide_flags_when_inactive() {
        let base = Paths::configured();
        assert!(!base.decode64);
        assert_eq!(Paths::for_batch_decode64(true, 24, 32, G), Paths::default());
    }

    #[test]
    fn spec24_routes_rows_34_to_48_into_batch64_kernels() {
        let off = Paths::default();
        let decode64_all = Paths {
            hc: true,
            shared: true,
            head: true,
            gemm: true,
            decode64: true,
        };
        for b in 0..=28 {
            for k in 0..=8 {
                let rows = b * k;
                let got_off_base = off.for_target(true, 24, Some((b, k)), rows, G);
                let got_all_base = ALL.for_target(true, 24, Some((b, k)), rows, G);
                let valid = (2..=24).contains(&b) && (2..=8).contains(&k);
                if valid && (33..=48).contains(&rows) {
                    assert_eq!(
                        got_off_base, decode64_all,
                        "SPEC24 B={b} K={k} (rows={rows}) must force batch64"
                    );
                    assert_eq!(
                        got_all_base, decode64_all,
                        "SPEC24 B={b} K={k} (rows={rows}) must force batch64"
                    );
                } else if valid && (25..=32).contains(&rows) {
                    assert_eq!(got_off_base, off, "B={b} K={k}");
                    assert_eq!(got_all_base, ALL, "B={b} K={k}");
                } else {
                    assert_eq!(got_off_base, off, "B={b} K={k}");
                    assert_eq!(got_all_base, off, "B={b} K={k}");
                }
            }
        }
        // Non-CUDA, mismatched rows, or wrong geometry must stay off.
        assert_eq!(off.for_target(false, 24, Some((24, 2)), 48, G), off);
        assert_eq!(off.for_target(true, 24, Some((24, 2)), 47, G), off);
        assert_eq!(off.for_target(true, 24, Some((24, 2)), 48, (1024, 4, 256, 512)), off);
        assert_eq!(off.for_target(true, 16, Some((17, 2)), 34, G), off);
    }
}
