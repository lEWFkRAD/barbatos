//! Looped Qwen4-35B-A3B execution runtime, weights, and DFlash2 speculator.

pub mod dsv41;
// Simple tc_iq_parity.rs via path attribute
#[cfg(test)]
#[path = "tc_iq_parity.rs"]
mod dsv41_tc_iq_parity;
pub mod qwen4;
pub mod qwen4_dflash2;
pub mod qwen4_weights;
pub mod session_types;

pub use qwen4::runtime::Qwen4PeerRuntime;
pub use qwen4::tir_runner::Qwen4TirOptions;
pub use qwen4::{
    compute_ple_row_ids, KvQuant, Qwen4DraftBackend, Qwen4Drafter, Qwen4Executor, Qwen4LoopConfig,
    Qwen4SamplingParams, Qwen4SlotStateGpu, Qwen4SpecSlotState, Qwen4SpecStepResult,
    Qwen4TokenLogprob, Qwen4TopLogprob, SpecMethod, SpecTapRequest, TopKLogitSummary,
    QWEN4_MAX_BATCH_DECODE, QWEN4_MAX_EXEC_ROWS,
};
pub use qwen4_dflash2::{
    Qwen4Dflash2BatchStats, Qwen4Dflash2BucketStat, Qwen4Dflash2Config, Qwen4Dflash2Runtime,
    Qwen4Dflash2SlotState, Qwen4Dflash2Weights, Qwen4TapMode, QDF2_BLOCK, QDF2_MAX_DRAFTS,
};
pub use qwen4_weights::{
    Qwen4GdnWeights, Qwen4HcWeights, Qwen4LayerWeights, Qwen4MixerWeights, Qwen4PleLayerWeights,
    Qwen4QsaWeights, Qwen4Weights,
};
pub use session_types::{ChatTurnRequest, EngineEvent, TurnPriority};
