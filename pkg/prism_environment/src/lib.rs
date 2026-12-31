//! Deterministic environment/weather truth for Prism — the M0 contract slice.
//!
//! This crate owns the single authority for time of day, weather, and the
//! derived surface/media quantities that renderers, audio, physics and gameplay
//! are allowed to *read*. The only writable inputs are explicit commands
//! (`set_weather`, `blend_to`); everything else is a function of `(seed, step,
//! commands)` so a replay of the same log reproduces the same bytes.
//!
//! # What is implemented here
//!
//! - [`EnvironmentState`]: the 512-byte truth (measured 296 B), integer only.
//! - [`EnvironmentFrame`]: the 72-byte, version-checked wire frame plus its
//!   length-prefixed region/flash blocks ([`FrameBundle`]).
//! - [`EnvironmentState::resolve_at`]: the single point-resolution function, so
//!   a view can never disagree with gameplay about the weather at a position.
//! - [`EnvironmentState::tick`]: one fixed 50 ms step, including the surface
//!   integrator that produces wetness, snow and ice.
//!
//! # What is deliberately absent
//!
//! No `std`, no allocation, no float, no clock, no random source, no GPU. A
//! profile registry, the command queue and the authoring pipeline land in later
//! milestones; the design document
//! (`docs/prism_environment_engine_design_zh.md`) marks them `PLANNED`.
//!
//! # Example
//!
//! ```
//! use prism_environment::{EnvironmentState, EnvironmentFrame};
//!
//! let mut state = EnvironmentState::new(0x5EED);
//! state.set_weather(39_321, 26_214); // coverage 0.6, precip 0.4 in Q0.16
//! for _ in 0..40 {
//!     state.tick();
//! }
//! let frame = EnvironmentFrame::from_state(&state);
//! assert_eq!(frame.day, 0);
//! ```

#![no_std]
#![warn(missing_docs)]
#![warn(missing_debug_implementations)]

#[cfg(test)]
extern crate alloc;
#[cfg(test)]
extern crate std;

pub mod command;
pub mod consumers;
pub mod driver;
pub mod fixed;
pub mod frame;
pub mod hash;
pub mod hazard;
pub mod health;
pub mod machine;
pub mod profile;
pub mod replay;
pub mod resolve;
pub mod snapshot;
pub mod state;
pub mod step;
pub mod sun;
pub mod system;
pub mod validate;
pub mod wire;

pub use crate::command::{
    apply, apply_with_snapshot, reset_to, ApplyError, Channel, Command, MAX_BLEND_MS, MAX_SCALE_Q8,
    MIN_BLEND_MS,
};
pub use crate::consumers::{audio_inputs, render_inputs, AudioInputs, RenderInputs};
pub use crate::driver::{Driver, DriverStats, PUBLISH_EVERY};
pub use crate::fixed::{Q16, Q8_ONE};
pub use crate::frame::{
    validate_time, DecodeError, EnvironmentFrame, FlashFrame, FrameBundle, RegionFrame, FLAG_FLASH,
    FLAG_REGIONS, FLASH_BLOCK_BYTES, FLASH_MAX_PER_TICK, FRAME_BODY_BYTES, FRAME_MAGIC,
    FRAME_MAX_BYTES, FRAME_VERSION, MAX_FRAME_BYTES, REGION_BLOCK_BYTES,
};
pub use crate::hash::{bundle_digest, state_digest, Digest64};
pub use crate::hazard::{Lightning, MIN_INTENSITY_Q16, MIN_STORM_Q16, PEAK_PERMILLE};
pub use crate::health::{DegradeReason, Health, HealthEvent, ViewLimits};
pub use crate::machine::{
    WeatherMachine, MAX_DWELL_TICKS, MAX_MACHINE_BLEND_MS, MIN_DWELL_TICKS, MIN_MACHINE_BLEND_MS,
};
pub use crate::profile::{
    builtin, nearest, Profile, PROFILE_CLEAR, PROFILE_OVERCAST, PROFILE_RAIN, PROFILE_STORM,
};
pub use crate::replay::{digest_trace, first_divergence, is_sorted, replay, trace_digest, Replay};
pub use crate::resolve::{visibility_m, ScalarSet};
pub use crate::snapshot::{crc32, SnapshotError, SNAPSHOT_BYTES, SNAPSHOT_MAGIC, SNAPSHOT_VERSION};
pub use crate::state::{
    Claim, ClaimSource, Clock, EnvironmentState, Media, RegionState, SurfaceState, Transition,
    Weather, CHANNEL_MAX, DAY_MS, DT_MS, REGION_MAX,
};
pub use crate::step::{
    approach_i16, approach_i32, approach_u16, MAX_COVERAGE_STEP, MAX_HUMIDITY_STEP,
    MAX_PRECIP_STEP, MAX_STORM_STEP, MAX_TEMP_STEP_Q16, MAX_WIND_STEP, PRECIP_TRIGGER_Q,
};
pub use crate::system::{
    SystemError, SystemTable, WeatherSystem, HAZARD_BITS, HAZARD_FOG_BANK, HAZARD_FREEZE,
    HAZARD_GUST, HAZARD_HAIL, HAZARD_LIGHTNING, SYSTEM_MAX, SYSTEM_MAX_ID,
};
pub use crate::validate::{validate_state, Violation};
pub use crate::wire::{
    decode_judgment, decode_view, encode_judgment_delta, encode_judgment_key, encode_view_delta,
    encode_view_key, JudgmentSample, ViewSample, WireError,
};

#[cfg(test)]
#[path = "../text/unit/contract.rs"]
mod text_contract;

#[cfg(test)]
#[path = "../text/unit/frame.rs"]
mod text_frame;

#[cfg(test)]
#[path = "../text/unit/resolve_step.rs"]
mod text_resolve_step;

#[cfg(test)]
#[path = "../text/unit/replay.rs"]
mod text_replay;

#[cfg(test)]
#[path = "../text/unit/scenarios.rs"]
mod text_scenarios;

#[cfg(test)]
#[path = "../text/unit/budget.rs"]
mod text_budget;

#[cfg(test)]
#[path = "../text/unit/fuzz.rs"]
mod text_fuzz;

#[cfg(test)]
#[path = "../text/unit/health.rs"]
mod text_health;

#[cfg(test)]
#[path = "../text/unit/machine.rs"]
mod text_machine;

#[cfg(test)]
#[path = "../text/unit/profile.rs"]
mod text_profile;

#[cfg(test)]
#[path = "../text/unit/system.rs"]
mod text_system;

#[cfg(test)]
#[path = "../text/unit/hazard.rs"]
mod text_hazard;

#[cfg(test)]
#[path = "../text/unit/wire.rs"]
mod text_wire;

#[cfg(test)]
#[path = "../text/unit/snapshot.rs"]
mod text_snapshot;
