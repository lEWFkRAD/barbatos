//! Looped execution engine, weights, unified cognitive runtime, and DFlash2 / Corpus N-Gram speculator.

pub mod dflash2;
pub mod executor;
pub mod runtime;
pub mod weights;

pub use dflash2::{Dflash2Runtime, Dflash2Weights, SpeculationStats, DF2_MAX_DRAFTS};
pub use executor::{
    sample_token, BatchDecodeItem, CorpusNgramDrafter, Inkling2Executor, LoopScheduleMode,
    MicroSlotTables, PagedKvArenaGpu, SlotMicroGpu, MAX_BATCH_DECODE, MAX_EXEC_ROWS,
};
pub use runtime::{ChatTurnRequest, EngineConfig, EngineEvent, KilnEngine};
pub use weights::{Inkling2Weights, LayerWeights, LoopCtrlWeights};
