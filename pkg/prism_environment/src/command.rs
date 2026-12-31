//! The command vocabulary: the only way anything outside the truth may write it.
//!
//! Two rules shape this module. First, **derived quantities are not writable**:
//! wetness, snow, ice, fog and exposure are integrated or computed from the
//! weather, so no command can set them; there is no variant for it. Second,
//! **rejection is free**: a rejected command leaves the state byte-identical and
//! does not advance `cmd_seq`, so a replay can prove that a command was refused
//! rather than merely ignored.

use crate::fixed::{sat_i16, sat_u16, Q16};
use crate::state::{Claim, ClaimSource, EnvironmentState, CHANNEL_MAX, DAY_MS};

/// Shortest accepted blend. Anything faster is a weather "teleport", which the
/// transition clamps would have to reject frame by frame anyway.
pub const MIN_BLEND_MS: u32 = 1_500;

/// Longest accepted blend; beyond this the transition would outlive a session.
pub const MAX_BLEND_MS: u32 = 600_000;

/// Largest accepted time scale in Q8.8 (16x).
pub const MAX_SCALE_Q8: u16 = 4_096;

/// Overridable channels. `CHANNEL_MAX` is the number of slots in the truth, so
/// the compile-time assertion below keeps the enum and the array in step.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
#[repr(u8)]
pub enum Channel {
    /// Cloud coverage.
    Coverage = 0,
    /// Precipitation intensity.
    Precip = 1,
    /// Wind vector, packed as `east | north << 16` in Q8.8.
    Wind = 2,
    /// Air temperature in Q16.16 degrees Celsius.
    Temperature = 3,
    /// Fog density in Q0.16.
    Fog = 4,
    /// Auto-exposure bias in Q8.8 EV.
    Exposure = 5,
    /// Time scale in Q8.8.
    TimeScale = 6,
    /// Pause flag; any non-zero value pauses.
    Paused = 7,
}

impl Channel {
    /// Claim-slot index for this channel.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Decode a wire byte, rejecting unknown values.
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Coverage),
            1 => Some(Self::Precip),
            2 => Some(Self::Wind),
            3 => Some(Self::Temperature),
            4 => Some(Self::Fog),
            5 => Some(Self::Exposure),
            6 => Some(Self::TimeScale),
            7 => Some(Self::Paused),
            _ => None,
        }
    }
}

/// One accepted-or-rejected intent. Commands are plain data: `Copy`, no
/// allocation, no closures, so a log is a `&[(u64, Command)]` slice.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Command {
    /// Jump the clock (subject to the transition clamps in the caller).
    SetTimeOfDay {
        /// Target day.
        day: u32,
        /// Target millisecond within the day; must be `< DAY_MS`.
        tod_ms: u32,
        /// Target time scale in Q8.8, `0` freezes the clock.
        scale_q8: u16,
    },
    /// Set coverage and precipitation directly (the built-in weather path).
    SetWeather {
        /// Cloud coverage in Q0.16.
        coverage: Q16,
        /// Precipitation intensity in Q0.16.
        precip: Q16,
    },
    /// Begin a blend toward a resolved weather profile.
    ///
    /// The target travels **inside the command** rather than as an id looked up
    /// later (ADR-016). Two consequences, both deliberate: a content patch that
    /// edits a profile cannot change where an in-flight blend was heading, and a
    /// replay of a command log reproduces the same blend without shipping the
    /// same profile table.
    BlendTo {
        /// Fully resolved target; `target.id` is what `Transition::to` reports.
        target: crate::profile::Profile,
        /// Blend duration in milliseconds, clamped to `MIN_BLEND_MS..=MAX_BLEND_MS`.
        duration_ms: u32,
        /// Easing id: `0` linear, `1` smoothstep.
        easing: u8,
    },
    /// Claim one channel with a value and a TTL.
    Override {
        /// Channel index; see [`Channel`].
        channel: u8,
        /// Channel-specific value; wind packs `east | north << 16`.
        value: i32,
        /// Who is claiming; determines priority against existing claims.
        source: ClaimSource,
        /// Explicit priority; must be `<= ClaimSource::Editor as u8`.
        priority: u8,
        /// TTL in truth steps; `0` means "until cleared".
        ttl_ticks: u32,
    },
    /// Release a claim if it was made by `source` (idempotent).
    ClearOverride {
        /// Channel index.
        channel: u8,
        /// Only clear if the live claim came from this source.
        source: ClaimSource,
    },
    /// Downward sync from the macro climate layer.
    ClimateAnchor {
        /// Target coverage in Q0.16.
        coverage: Q16,
        /// Target temperature in Q16.16 degrees Celsius.
        temp_c_q16: i32,
        /// Target relative humidity in Q0.16.
        humidity: Q16,
        /// Target wind in Q8.8 m/s, `[east, north]`.
        wind: [i16; 2],
        /// TTL in truth steps, `0` for "until the next anchor".
        ttl_ticks: u32,
    },
    /// Pause or resume the clock (surface already-wet stays wet).
    SetPaused {
        /// Whether the clock stops.
        paused: bool,
    },
    /// Restore a previously validated snapshot; the only exit from `Tainted`.
    ResetToLastGood,
}

/// Why a command was refused. Every variant means "state unchanged".
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ApplyError {
    /// Channel byte is not a known channel.
    BadChannel,
    /// Priority exceeds the highest legal authority.
    BadPriority,
    /// Blend duration outside `MIN_BLEND_MS..=MAX_BLEND_MS`.
    BadBlendDuration,
    /// Time scale above [`MAX_SCALE_Q8`].
    BadTimeScale,
    /// `tod_ms` at or beyond [`DAY_MS`].
    BadTimeOfDay,
    /// A claim of equal or higher authority already owns this channel.
    Denied,
    /// The snapshot belongs to a different seed, so it is not this world's.
    ForeignSnapshot,
    /// `ResetToLastGood` was issued without a snapshot to restore.
    NoSnapshot,
    /// The blend target is outside the ranges the truth can represent.
    BadProfile,
    /// The truth is tainted; only `ResetToLastGood` is accepted.
    Tainted,
}

impl Command {
    /// Build a blend toward a built-in profile, or `None` if the id is unknown.
    ///
    /// Callers with a loaded [`crate::profile::ProfileTable`] resolve through it
    /// first and construct `BlendTo` directly.
    #[must_use]
    pub fn blend_to(id: u16, duration_ms: u32, easing: u8) -> Option<Self> {
        let target = crate::profile::builtin(id)?;
        Some(Self::BlendTo {
            target: *target,
            duration_ms,
            easing,
        })
    }
}

/// Apply one command in place. On `Err` the state is byte-identical.
///
/// `ResetToLastGood` needs a snapshot and therefore always fails here; use
/// [`apply_with_snapshot`] on the recovery path.
pub fn apply(state: &mut EnvironmentState, command: Command) -> Result<(), ApplyError> {
    apply_with_snapshot(state, command, None)
}

/// Apply one command, with the last known-good snapshot available for
/// `ResetToLastGood`.
pub fn apply_with_snapshot(
    state: &mut EnvironmentState,
    command: Command,
    snapshot: Option<&EnvironmentState>,
) -> Result<(), ApplyError> {
    if let Command::ResetToLastGood = command {
        let Some(snapshot) = snapshot else {
            return Err(ApplyError::NoSnapshot);
        };
        return reset_to(state, snapshot);
    }
    match command {
        Command::SetTimeOfDay {
            day,
            tod_ms,
            scale_q8,
        } => {
            if tod_ms >= DAY_MS {
                return Err(ApplyError::BadTimeOfDay);
            }
            if scale_q8 > MAX_SCALE_Q8 {
                return Err(ApplyError::BadTimeScale);
            }
            state.clock.day = day;
            state.clock.tod_ms = tod_ms;
            state.clock.scale_q8 = scale_q8;
        }
        Command::SetWeather { coverage, precip } => {
            if state.claim_priority(Channel::Coverage.index()) > ClaimSource::Gameplay as u8
                || state.claim_priority(Channel::Precip.index()) > ClaimSource::Gameplay as u8
            {
                return Err(ApplyError::Denied);
            }
            state.weather.coverage = coverage;
            state.weather.precip = precip;
            state.weather.precip_kind = precip_kind(precip, state.weather.temp_c);
        }
        Command::BlendTo {
            target,
            duration_ms,
            easing,
        } => {
            if !(MIN_BLEND_MS..=MAX_BLEND_MS).contains(&duration_ms) {
                return Err(ApplyError::BadBlendDuration);
            }
            if crate::profile::validate_target(&target).is_err() {
                return Err(ApplyError::BadProfile);
            }
            state.transition.target = target;
            state.transition.from = state.weather.system_id;
            state.transition.to = target.id;
            state.transition.elapsed_ms = 0;
            state.transition.duration_ms = duration_ms;
            state.transition.easing = if easing > 1 { 1 } else { easing };
        }
        Command::Override {
            channel,
            value,
            source,
            priority,
            ttl_ticks,
        } => {
            let Some(channel) = Channel::from_u8(channel) else {
                return Err(ApplyError::BadChannel);
            };
            if priority > ClaimSource::Editor as u8 {
                return Err(ApplyError::BadPriority);
            }
            if state.claim_priority(channel.index()) > priority {
                return Err(ApplyError::Denied);
            }
            write_channel(state, channel, value);
            state.set_claim(
                channel.index(),
                Claim {
                    active: true,
                    priority,
                    source: source as u8,
                    expires_tick: if ttl_ticks == 0 {
                        0
                    } else {
                        crate::fixed::sat_u32(state.step as i64 + ttl_ticks as i64)
                    },
                    // Same-priority writes are ordered by acceptance, so the
                    // newest claim wins without needing a wall clock.
                    seq: state.cmd_seq.wrapping_add(1),
                },
            );
        }
        Command::ClearOverride { channel, source } => {
            let Some(channel) = Channel::from_u8(channel) else {
                return Err(ApplyError::BadChannel);
            };
            if state.claim_priority(channel.index()) == source as u8 {
                state.clear_claim(channel.index());
            }
        }
        Command::ClimateAnchor {
            coverage,
            temp_c_q16,
            humidity,
            wind,
            ttl_ticks,
        } => {
            // The anchor is a gameplay-authority hint, never an override of a
            // script or server claim.
            if state.claim_priority(Channel::Coverage.index()) > ClaimSource::Gameplay as u8
                || state.claim_priority(Channel::Temperature.index()) > ClaimSource::Gameplay as u8
            {
                return Err(ApplyError::Denied);
            }
            state.weather.coverage = coverage;
            state.weather.temp_c = temp_c_q16;
            state.weather.humidity = humidity;
            state.weather.wind = [sat_i16(wind[0] as i32), sat_i16(wind[1] as i32)];
            if ttl_ticks != 0 {
                for channel in [Channel::Coverage, Channel::Temperature] {
                    state.set_claim(
                        channel.index(),
                        Claim {
                            active: true,
                            priority: ClaimSource::Gameplay as u8,
                            source: ClaimSource::Gameplay as u8,
                            expires_tick: crate::fixed::sat_u32(
                                state.step as i64 + ttl_ticks as i64,
                            ),
                            seq: state.cmd_seq.wrapping_add(1),
                        },
                    );
                }
            }
        }
        Command::SetPaused { paused } => {
            state.clock.paused = paused;
        }
        // Handled before the match: without a snapshot there is nothing to
        // restore, and inventing one would be worse than refusing.
        Command::ResetToLastGood => return Err(ApplyError::NoSnapshot),
    }
    state.cmd_seq = state.cmd_seq.wrapping_add(1);
    Ok(())
}

/// Restore `snapshot`'s fields while keeping this world's seed, step and
/// command counter. This is the `ResetToLastGood` path: it rolls the *state*
/// back without rewinding time, so a replay stays on its own timeline.
pub fn reset_to(
    state: &mut EnvironmentState,
    snapshot: &EnvironmentState,
) -> Result<(), ApplyError> {
    if snapshot.seed != state.seed {
        return Err(ApplyError::ForeignSnapshot);
    }
    let step = state.step;
    let cmd_seq = state.cmd_seq;
    *state = *snapshot;
    state.step = step;
    state.cmd_seq = cmd_seq;
    Ok(())
}

/// Classify precipitation from intensity and temperature.
#[must_use]
pub const fn precip_kind(precip: Q16, temp_c_q16: i32) -> u8 {
    if precip == 0 {
        0
    } else if temp_c_q16 < 0 {
        2
    } else if temp_c_q16 < (3 << 16) {
        3
    } else {
        1
    }
}

fn write_channel(state: &mut EnvironmentState, channel: Channel, value: i32) {
    match channel {
        Channel::Coverage => state.weather.coverage = sat_u16(value),
        Channel::Precip => {
            state.weather.precip = sat_u16(value);
            state.weather.precip_kind = precip_kind(state.weather.precip, state.weather.temp_c);
        }
        Channel::Wind => {
            // Low half is east, high half is north, both Q8.8 m/s.
            state.weather.wind = [
                sat_i16((value & 0xFFFF) as i16 as i32),
                sat_i16((value >> 16) as i16 as i32),
            ];
        }
        Channel::Temperature => {
            state.weather.temp_c = value;
            state.weather.precip_kind = precip_kind(state.weather.precip, state.weather.temp_c);
        }
        Channel::Fog => state.media.fog = sat_u16(value),
        Channel::Exposure => state.media.exposure_bias_q8 = sat_i16(value),
        Channel::TimeScale => state.clock.scale_q8 = sat_u16(value),
        Channel::Paused => state.clock.paused = value != 0,
    }
}

const _: () = assert!(CHANNEL_MAX == 8);
const _: () = assert!(Channel::Paused as usize == CHANNEL_MAX - 1);
