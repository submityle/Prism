//! Micro-scale occlusion: normal-map-derived micro bent normal + cavity AO.
//!
//! # Conventions
//! * `no_std`: containers via `alloc`; math via `prism_math`; transcendentals
//!   via `prism_math::ops` (never `f32::exp`).
//! * All items are deterministic pure functions with `#[cfg(test)]` coverage.

pub mod micro_occlusion;
