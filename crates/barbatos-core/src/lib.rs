//! Looped execution engine, weights, unified cognitive runtime, and DFlash2 speculator.

pub mod coupling;
pub mod dflash2;
pub mod dual_motor;
pub mod executor;
pub mod qwen4;
pub mod qwen4_dflash2;
pub mod qwen4_executor;
pub mod qwen4_loop_v4;
pub mod qwen4_weights;
pub mod runtime;
pub mod weights;

pub use coupling::{
    BarycenterCommit, ByteTrieArena, EvoiAction, EvoiConfig, EvoiDecision, EvoiState,
    HandoffPacket, HandoffResponse, LoopDivergenceProbe, PlatosKeyBridge,
};
pub use dflash2::{Dflash2Runtime, Dflash2Weights, SpeculationStats, DF2_MAX_DRAFTS};
pub use dual_motor::{
    DecodePauseGuard, DualCostLedger, DualMotorCoordinator, MotorId, Qwen4PeerRuntime,
    Qwen4TirOptions, RequestJournalEntry, ThreePoolTokenBudget,
};
pub use executor::{
    sample_token, BatchDecodeItem, Inkling2Executor, LoopScheduleMode,
    MicroSlotTables, PagedKvArenaGpu, SlotMicroGpu, MAX_BATCH_DECODE, MAX_EXEC_ROWS,
};
pub use qwen4_dflash2::{
    Qwen4Dflash2Config, Qwen4Dflash2Runtime, Qwen4Dflash2SlotState, Qwen4Dflash2Weights,
    Qwen4TapMode, QDF2_BLOCK, QDF2_MAX_DRAFTS,
};
pub use qwen4::{Qwen4TokenLogprob, Qwen4TopLogprob};
pub use qwen4_executor::{
    compute_ple_row_ids, mtp_slot_sizes, mtp_tensor_names, Qwen4DraftBackend, Qwen4Drafter,
    Qwen4Executor, Qwen4LoopConfig, Qwen4MtpRuntime, Qwen4MtpScratch, Qwen4MtpSlotState,
    Qwen4MtpWeights, Qwen4SamplingParams, Qwen4SlotStateGpu, Qwen4SpecSlotState,
    Qwen4SpecStepResult, SpecMethod, SpecTapRequest, TopKLogitSummary, QMTP_DEFAULT_MAX_DRAFTS,
    QWEN4_MAX_BATCH_DECODE, QWEN4_MAX_EXEC_ROWS,
};
pub use qwen4_loop_v4::{Qwen4LoopAdapterV4, Qwen4LoopV4Meta};
pub use qwen4_weights::{
    Qwen4GdnWeights, Qwen4HcWeights, Qwen4LayerWeights, Qwen4MixerWeights, Qwen4PleLayerWeights,
    Qwen4QsaWeights, Qwen4Weights,
};
pub use runtime::{ChatTurnRequest, EngineConfig, EngineEvent, BarbatosEngine, TurnPriority};
pub use weights::{Inkling2Weights, LayerWeights, LoopCtrlWeights};
