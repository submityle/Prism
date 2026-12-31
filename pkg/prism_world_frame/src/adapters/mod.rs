//! Bindings from the frame's stage contracts to the engine's subsystems.
//!
//! Each adapter is behind the feature that pulls its subsystem in, so a host
//! that installs only one of them links only that one. None of them contains
//! scheduling logic: an adapter translates a frame callback into the subsystem's
//! own API call and translates the subsystem's outcome back into a receipt.

#[cfg(feature = "physics")]
pub mod physics;
#[cfg(feature = "residency")]
pub mod residency;
#[cfg(feature = "simulation")]
pub mod simulation;
