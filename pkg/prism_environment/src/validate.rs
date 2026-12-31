//! Invariant checks for the truth.
//!
//! The state type can express values that no correct system ever produces
//! (`tod_ms >= DAY_MS`, a region with a radius but no influence, a claim with an
//! authority above `Editor`). Those are exactly the shapes a corrupt save or a
//! malicious command would produce, so they are rejected here rather than
//! trusted and repaired silently.

use crate::command::{MAX_BLEND_MS, MAX_SCALE_Q8};
use crate::state::{ClaimSource, EnvironmentState, DAY_MS, REGION_MAX};

/// A violated invariant, with the slot that violated it when there is one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Violation {
    /// `tod_ms` at or beyond [`DAY_MS`].
    TimeOfDay,
    /// Time scale above [`MAX_SCALE_Q8`].
    TimeScale,
    /// A derived surface quantity above 1.0.
    SurfaceRange,
    /// A region with influence but no radius.
    RegionRadius {
        /// Offending slot.
        slot: u8,
    },
    /// A claim with an authority above `Editor`.
    ClaimPriority {
        /// Offending channel.
        channel: u8,
    },
    /// A claim whose source byte is not a known [`ClaimSource`].
    ClaimSource {
        /// Offending channel.
        channel: u8,
    },
    /// Transition duration outside `0..=MAX_BLEND_MS`.
    BlendDuration,
    /// Transition elapsed beyond its duration.
    BlendOverrun,
}

impl Violation {
    /// A one-line human description, for logs and test failures.
    #[must_use]
    pub const fn describe(self) -> &'static str {
        match self {
            Self::TimeOfDay => "tod_ms out of range",
            Self::TimeScale => "scale_q8 out of range",
            Self::SurfaceRange => "surface derived value above 1.0",
            Self::RegionRadius { .. } => "active region with zero radius",
            Self::ClaimPriority { .. } => "claim priority above Editor",
            Self::ClaimSource { .. } => "claim source byte unknown",
            Self::BlendDuration => "transition duration out of range",
            Self::BlendOverrun => "transition elapsed beyond duration",
        }
    }
}

/// Check every invariant. Returns the first violation found.
///
/// # Errors
///
/// The first [`Violation`] encountered, scanning in declaration order so the
/// report is deterministic.
pub fn validate_state(state: &EnvironmentState) -> Result<(), Violation> {
    if state.clock.tod_ms >= DAY_MS {
        return Err(Violation::TimeOfDay);
    }
    if state.clock.scale_q8 > MAX_SCALE_Q8 {
        return Err(Violation::TimeScale);
    }
    let surface = &state.surface;
    for value in [
        surface.wetness_milli,
        surface.ice_milli,
        surface.puddle_milli,
        surface.mud_milli,
        surface.dust_milli,
    ] {
        if value > 1000 {
            return Err(Violation::SurfaceRange);
        }
    }
    // The carries are the fractional part of a 1/256 unit, so their natural
    // range is 0..=255 — bounding them at 200 would reject perfectly valid
    // states (`acc % 256` really does reach 255). What must hold is that a
    // saturated value has no leftover fraction, otherwise a value pinned at 1.0
    // keeps "growing" invisibly and never dries out in a measurable way.
    if surface.wetness_milli == 1000 && surface.wetness_carry != 0 {
        return Err(Violation::SurfaceRange);
    }
    if surface.ice_milli == 1000 && surface.ice_carry != 0 {
        return Err(Violation::SurfaceRange);
    }
    let mut slot = 0;
    while slot < REGION_MAX {
        let region = &state.regions[slot];
        if region.weight != 0 && region.radius_m == 0 {
            return Err(Violation::RegionRadius { slot: slot as u8 });
        }
        // A falloff band wider than the region would make the plateau negative
        // and the weight function non-monotone; reject it at the source.
        if region.blend_m > region.radius_m {
            return Err(Violation::RegionRadius { slot: slot as u8 });
        }
        if region.flags & !1 != 0 {
            return Err(Violation::RegionRadius { slot: slot as u8 });
        }
        slot += 1;
    }
    let mut channel = 0;
    while channel < crate::state::CHANNEL_MAX {
        let claim = &state.claims[channel];
        if claim.active {
            if claim.priority > ClaimSource::Editor as u8 {
                return Err(Violation::ClaimPriority {
                    channel: channel as u8,
                });
            }
            if ClaimSource::from_u8(claim.source).is_none() {
                return Err(Violation::ClaimSource {
                    channel: channel as u8,
                });
            }
        }
        channel += 1;
    }
    if state.transition.duration_ms > MAX_BLEND_MS {
        return Err(Violation::BlendDuration);
    }
    if state.transition.duration_ms != 0
        && state.transition.elapsed_ms > state.transition.duration_ms
    {
        return Err(Violation::BlendOverrun);
    }
    Ok(())
}
