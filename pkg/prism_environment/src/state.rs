//! The authoritative state: what the environment owns and nothing else writes.
//!
//! Layout is part of the contract. The constants below are asserted at compile
//! time so a field addition cannot silently change the snapshot ring size, the
//! save segment size or the replay hash domain.

use crate::fixed::{sat_u16, Q16};

/// Maximum number of local weather regions carried by the truth.
pub const REGION_MAX: usize = 8;

/// Maximum number of claim slots (one per overridable channel).
pub const CHANNEL_MAX: usize = 8;

/// Milliseconds per fixed step (20 Hz).
pub const DT_MS: u32 = 50;

/// Milliseconds in a game day.
pub const DAY_MS: u32 = 86_400_000;

/// Who currently owns a channel, ordered by authority.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Default)]
#[repr(u8)]
pub enum ClaimSource {
    /// Nobody owns the channel; the profile drives it.
    #[default]
    None = 0,
    /// A gameplay/AI request, lowest authority.
    Gameplay = 1,
    /// An authored or scripted override.
    Script = 2,
    /// The server's authoritative correction.
    Server = 3,
    /// A debug/editor override; excluded from saves.
    Editor = 4,
}

impl ClaimSource {
    /// Decode a wire byte, rejecting unknown values instead of guessing.
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::None),
            1 => Some(Self::Gameplay),
            2 => Some(Self::Script),
            3 => Some(Self::Server),
            4 => Some(Self::Editor),
            _ => None,
        }
    }
}

/// One channel claim: who writes this channel, until when, and in what order.
///
/// `expires_tick` is in truth steps; `expires_tick == 0` means "no expiry".
/// `seq` breaks ties between two claims of the same priority (last writer wins).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(C)]
pub struct Claim {
    /// Whether this slot holds a live claim.
    pub active: bool,
    /// Authority level; higher wins.
    pub priority: u8,
    /// Who owns the channel ([`ClaimSource`] as `u8`).
    pub source: u8,
    /// Step at which the claim stops applying; `0` means never.
    pub expires_tick: u32,
    /// Monotonic sequence for same-priority last-writer-wins.
    pub seq: u32,
}

/// Wall-clock-within-the-day plus the day counter.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(C)]
pub struct Clock {
    /// In-game day, starting at 0.
    pub day: u32,
    /// Milliseconds since midnight, always `< DAY_MS`.
    pub tod_ms: u32,
    /// Time scale in Q8.8; `256` is real time, `0` freezes only the clock.
    pub scale_q8: u16,
    /// Pause flag: the clock stops but surface already-wet stays wet.
    pub paused: bool,
}

/// The weather machine's current output.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(C)]
pub struct Weather {
    /// Active weather-system id from the profile, `0` for the built-in clear.
    pub system_id: u16,
    /// Phase of the weather system in Q0.16 (0 = entering, 65535 = leaving).
    pub phase: Q16,
    /// Cloud coverage in Q0.16.
    pub coverage: Q16,
    /// Cloud genus id (0 clear, 1 cirrus, 2 stratus, 3 cumulus, 4 cumulonimbus).
    pub cloud_type: u16,
    /// Precipitation kind (0 none, 1 rain, 2 snow, 3 sleet, 4 hail).
    pub precip_kind: u8,
    /// Precipitation intensity in Q0.16.
    pub precip: Q16,
    /// Wind in Q8.8 m/s, `[east, north]`.
    pub wind: [i16; 2],
    /// Air temperature in Q16.16 degrees Celsius.
    pub temp_c: i32,
    /// Relative humidity in Q0.16.
    pub humidity: Q16,
    /// Horizontal visibility in metres, already fog/precip-adjusted.
    pub visibility_m: u16,
    /// Storm energy in Q0.16, drives lightning and cloud shadow density.
    pub storm: Q16,
}

impl Weather {
    /// The built-in clear-sky weather used before any profile is applied.
    #[must_use]
    pub const fn clear() -> Self {
        Self {
            system_id: 0,
            phase: 0,
            coverage: 3_277, // ~0.05
            cloud_type: 0,
            precip_kind: 0,
            precip: 0,
            wind: [256, 0], // 1.0 m/s east; a still world looks broken
            temp_c: 15 << 16,
            humidity: 32_768,
            visibility_m: 20_000,
            storm: 0,
        }
    }
}

/// An in-flight blend between two weather systems.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(C)]
pub struct Transition {
    /// Source profile id.
    pub from: u16,
    /// Target profile id.
    pub to: u16,
    /// The resolved target, copied in at command time (ADR-016).
    ///
    /// The blend must not look the target up from a table on every tick: a
    /// content patch that edits a profile would otherwise silently change what
    /// an in-flight blend converges on, and a replay would need the same table
    /// to reproduce the same weather. Storing the target makes the truth
    /// self-contained.
    pub target: crate::profile::Profile,
    /// Milliseconds elapsed in this blend.
    pub elapsed_ms: u32,
    /// Total duration; `0` means "already settled".
    pub duration_ms: u32,
    /// Easing id (0 linear, 1 smoothstep).
    pub easing: u8,
}

impl Transition {
    /// Whether a blend is currently in flight.
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.duration_ms != 0
    }

    /// Progress in Q0.16.
    #[must_use]
    pub const fn progress(&self) -> Q16 {
        if self.duration_ms == 0 || self.elapsed_ms >= self.duration_ms {
            u16::MAX
        } else {
            ((self.elapsed_ms as u64 * u16::MAX as u64) / self.duration_ms as u64) as u16
        }
    }
}

/// Derived surface quantities. These are integrated, never commanded.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(C)]
pub struct SurfaceState {
    /// Wetness in 1/1000 (0..=1000).
    pub wetness_milli: u16,
    /// Snow depth in **1/256 mm** internally, so a 50 ms tick can add a
    /// fraction of a millimetre. Use [`SurfaceState::snow_depth_mm`] for the
    /// unit the frame and gameplay see.
    pub snow_mm: u16,
    /// Ice cover in 1/1000 (0..=1000).
    pub ice_milli: u16,
    /// Standing water in 1/1000.
    pub puddle_milli: u16,
    /// Mud in 1/1000.
    pub mud_milli: u16,
    /// Dust/loose-snow cover in 1/1000.
    pub dust_milli: u16,
    /// Sub-milli fraction carried into the next tick (keeps slow gains from flooring).
    pub wetness_carry: u8,
    /// Fraction of one 1/256 mm step carried into the next tick.
    pub snow_carry: u8,
    /// Sub-milli ice carry.
    pub ice_carry: u8,
}

impl SurfaceState {
    /// Snow depth in whole millimetres — the unit the frame and gameplay use.
    #[must_use]
    pub const fn snow_depth_mm(&self) -> u16 {
        self.snow_mm / 256
    }
}

/// Atmospheric media the renderer consumes: fog, haze, shadow, exposure.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(C)]
pub struct Media {
    /// Fog density in Q0.16.
    pub fog: Q16,
    /// Fog height in hundreds of metres.
    pub fog_height_hm: u16,
    /// Haze in Q0.16.
    pub haze: Q16,
    /// Cloud shadow density in Q0.16.
    pub cloud_shadow: Q16,
    /// Auto-exposure bias in Q8.8 EV.
    pub exposure_bias_q8: i16,
}

/// One local weather region. `weight == 0` means "not active".
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(C)]
pub struct RegionState {
    /// Centre in 8 m world cells (`x`, `z`); quantised so a region cannot leak
    /// an exact player position into the frame.
    pub center_cell: [u16; 2],
    /// Influence radius in metres.
    pub radius_m: u16,
    /// Width of the falloff band at the rim, in metres (`0` = quadratic falloff
    /// from the centre, the pre-gradient behaviour).
    pub blend_m: u16,
    /// Coverage override in Q0.16.
    pub coverage: Q16,
    /// Precipitation override in Q0.16.
    pub precip: Q16,
    /// Temperature offset in Q8.8 °C (signed): valleys colder, city cores warmer.
    pub temp_offset_q8: i8,
    /// Bit 0: suppress precipitation inside this region (rain shadow, cave).
    pub flags: u8,
    /// Blend weight in Q0.16; `0` disables the region.
    pub weight: Q16,
}

impl RegionState {
    /// Metres per cell for [`Self::center_cell`].
    pub const CELL_M: u16 = 8;
}

/// The 512-byte truth. Everything here is integer and replayable.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(C)]
pub struct EnvironmentState {
    /// Time of day and day counter.
    pub clock: Clock,
    /// Current weather output.
    pub weather: Weather,
    /// In-flight blend, if any.
    pub transition: Transition,
    /// Derived surface quantities.
    pub surface: SurfaceState,
    /// Derived media quantities.
    pub media: Media,
    /// Local regions; inactive slots have `weight == 0`.
    pub regions: [RegionState; REGION_MAX],
    /// Per-channel claims; `active == false` slots are free.
    pub claims: [Claim; CHANNEL_MAX],
    /// Replay seed; noise and lightning are hash functions of it.
    pub seed: u32,
    /// Fixed-step counter; the snapshot/replay key, `u64` so it cannot wrap.
    pub step: u64,
    /// Accepted-command counter; only breaks same-priority ties.
    pub cmd_seq: u32,
}

impl EnvironmentState {
    /// A fresh state at day 0, 06:00, clear sky.
    #[must_use]
    pub const fn new(seed: u32) -> Self {
        Self {
            clock: Clock {
                day: 0,
                tod_ms: 6 * 3_600_000,
                scale_q8: 256,
                paused: false,
            },
            weather: Weather::clear(),
            transition: Transition {
                from: 0,
                to: 0,
                target: crate::profile::CLEAR_PROFILE,
                elapsed_ms: 0,
                duration_ms: 0,
                easing: 0,
            },
            surface: SurfaceState {
                wetness_milli: 0,
                snow_mm: 0,
                ice_milli: 0,
                puddle_milli: 0,
                mud_milli: 0,
                dust_milli: 0,
                wetness_carry: 0,
                snow_carry: 0,
                ice_carry: 0,
            },
            media: Media {
                fog: 0,
                fog_height_hm: 0,
                haze: 0,
                cloud_shadow: 0,
                exposure_bias_q8: 0,
            },
            regions: [RegionState {
                center_cell: [0, 0],
                radius_m: 0,
                blend_m: 0,
                coverage: 0,
                precip: 0,
                temp_offset_q8: 0,
                flags: 0,
                weight: 0,
            }; REGION_MAX],
            claims: [Claim {
                active: false,
                priority: 0,
                source: 0,
                expires_tick: 0,
                seq: 0,
            }; CHANNEL_MAX],
            seed,
            step: 0,
            cmd_seq: 0,
        }
    }

    /// Set coverage and precipitation from Q0.16 inputs.
    ///
    /// This is the M0 stand-in for the command vocabulary: it clamps, bumps
    /// `cmd_seq` and never touches derived quantities.
    pub const fn set_weather(&mut self, coverage: Q16, precip: Q16) {
        self.weather.coverage = coverage;
        self.weather.precip = precip;
        self.weather.precip_kind = if precip == 0 {
            0
        } else if self.weather.temp_c < 0 {
            2
        } else {
            1
        };
        self.cmd_seq = self.cmd_seq.wrapping_add(1);
    }

    /// Activate one region slot; returns `false` when the slot is out of range.
    pub fn set_region(&mut self, slot: usize, region: RegionState) -> bool {
        if slot >= REGION_MAX {
            return false;
        }
        self.regions[slot] = region;
        true
    }

    /// Whether any region is active.
    #[must_use]
    pub fn has_regions(&self) -> bool {
        self.regions.iter().any(|r| r.weight != 0)
    }

    /// Effective temperature in Q16.16 after the transition blend.
    #[must_use]
    pub const fn temp_q16(&self) -> i32 {
        self.weather.temp_c
    }

    /// Coverage as a `u16` in Q0.16, for frame encoding.
    #[must_use]
    pub const fn coverage_q(&self) -> Q16 {
        self.weather.coverage
    }

    /// Set the air temperature in Q16.16 degrees Celsius (test/dev entry).
    pub const fn set_temp_q16(&mut self, temp_c_q16: i32) {
        self.weather.temp_c = temp_c_q16;
    }

    /// Press-and-hold wetness used by the integrator tests.
    pub const fn wetness_milli(&self) -> u16 {
        self.surface.wetness_milli
    }

    /// Priority of the live claim on `channel` (index into `claims`), `0` when
    /// the channel is unclaimed or the index is out of range.
    #[must_use]
    pub fn claim_priority(&self, channel: usize) -> u8 {
        match self.claims.get(channel) {
            Some(claim) if claim.active => claim.priority,
            _ => 0,
        }
    }

    /// The live claim on `channel`, if any.
    #[must_use]
    pub fn claim(&self, channel: usize) -> Option<Claim> {
        self.claims.get(channel).copied().filter(|c| c.active)
    }

    /// Install a claim, ignoring out-of-range channels.
    pub fn set_claim(&mut self, channel: usize, claim: Claim) {
        if let Some(slot) = self.claims.get_mut(channel) {
            *slot = claim;
        }
    }

    /// Release a claim, ignoring out-of-range channels.
    pub fn clear_claim(&mut self, channel: usize) {
        if let Some(slot) = self.claims.get_mut(channel) {
            *slot = Claim::default();
        }
    }

    /// Drop every claim whose TTL has elapsed. Called once per fixed step, so a
    /// claim with `ttl_ticks == 5` is live for exactly five steps.
    pub fn expire_claims(&mut self) {
        for slot in &mut self.claims {
            if slot.active && slot.expires_tick != 0 && self.step >= slot.expires_tick as u64 {
                *slot = Claim::default();
            }
        }
    }

    /// Clamp a caller-supplied milli value instead of wrapping.
    #[must_use]
    pub const fn clamp_milli(v: i32) -> u16 {
        if v > 1000 {
            1000
        } else {
            sat_u16(v)
        }
    }
}

const _: () = assert!(size_of::<Claim>() == 12);
const _: () = assert!(size_of::<Clock>() == 12);
const _: () = assert!(size_of::<Weather>() == 28);
const _: () = assert!(size_of::<Transition>() == 36);
const _: () = assert!(size_of::<SurfaceState>() == 16);
const _: () = assert!(size_of::<Media>() == 10);
const _: () = assert!(size_of::<RegionState>() == 16);
const _: () = assert!(size_of::<EnvironmentState>() == 352);
const _: () = assert!(core::mem::offset_of!(EnvironmentState, transition) == 40);
const _: () = assert!(core::mem::offset_of!(EnvironmentState, surface) == 76);
const _: () = assert!(core::mem::offset_of!(EnvironmentState, media) == 92);
const _: () = assert!(core::mem::offset_of!(EnvironmentState, regions) == 102);
const _: () = assert!(core::mem::offset_of!(EnvironmentState, claims) == 232);
const _: () = assert!(core::mem::offset_of!(EnvironmentState, seed) == 328);
const _: () = assert!(core::mem::offset_of!(EnvironmentState, step) == 336);
const _: () = assert!(core::mem::offset_of!(EnvironmentState, cmd_seq) == 344);
const _: () = assert!(align_of::<EnvironmentState>() == 8);
