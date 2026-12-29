//! Shared expensive-lobe sample-budget ABI and GPU upload seam.

mod gpu;

pub(crate) use gpu::{prepare_lobe_sample_budget, GpuLobeSampleBudget, LobeSampleBudgetGpu};

#[cfg(test)]
mod shader_tests;
