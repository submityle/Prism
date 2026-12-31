//! Executable evidence for the memory and ABI contract.
//!
//! These assertions duplicate the `const` asserts on purpose: a `const` assert
//! fails the build with a line number, this file names the field that drifted.
//! The layout is what the snapshot ring, the save segment and the replay hash
//! all index by, so a silent 8-byte shift is a save-corruption bug, not a style
//! issue.

use super::*;

#[test]
fn state_fits_the_documented_budget() {
    assert_eq!(size_of::<EnvironmentState>(), 352);
    assert!(size_of::<EnvironmentState>() <= 512);
    assert_eq!(align_of::<EnvironmentState>(), 8);
}

#[test]
fn state_field_offsets_are_stable() {
    assert_eq!(core::mem::offset_of!(EnvironmentState, clock), 0);
    assert_eq!(core::mem::offset_of!(EnvironmentState, weather), 12);
    assert_eq!(core::mem::offset_of!(EnvironmentState, transition), 40);
    assert_eq!(core::mem::offset_of!(EnvironmentState, surface), 76);
    assert_eq!(core::mem::offset_of!(EnvironmentState, media), 92);
    assert_eq!(core::mem::offset_of!(EnvironmentState, regions), 102);
    assert_eq!(core::mem::offset_of!(EnvironmentState, claims), 232);
    assert_eq!(core::mem::offset_of!(EnvironmentState, seed), 328);
    assert_eq!(core::mem::offset_of!(EnvironmentState, step), 336);
    assert_eq!(core::mem::offset_of!(EnvironmentState, cmd_seq), 344);
}

#[test]
fn frame_offsets_match_the_abi_table() {
    assert_eq!(size_of::<EnvironmentFrame>(), FRAME_BODY_BYTES);
    assert_eq!(core::mem::offset_of!(EnvironmentFrame, magic), 0);
    assert_eq!(core::mem::offset_of!(EnvironmentFrame, version), 4);
    assert_eq!(core::mem::offset_of!(EnvironmentFrame, flags), 5);
    assert_eq!(core::mem::offset_of!(EnvironmentFrame, sim_tick), 8);
    assert_eq!(core::mem::offset_of!(EnvironmentFrame, day), 16);
    assert_eq!(core::mem::offset_of!(EnvironmentFrame, tod_ms), 20);
    assert_eq!(
        core::mem::offset_of!(EnvironmentFrame, sun_elev_centi_deg),
        24
    );
    assert_eq!(
        core::mem::offset_of!(EnvironmentFrame, sun_azim_centi_deg),
        26
    );
    assert_eq!(core::mem::offset_of!(EnvironmentFrame, weather), 28);
    assert_eq!(core::mem::offset_of!(EnvironmentFrame, surface), 48);
    assert_eq!(core::mem::offset_of!(EnvironmentFrame, media), 60);
    assert_eq!(core::mem::offset_of!(EnvironmentFrame, exposure_ev_q8), 70);
}

#[test]
fn block_sizes_add_up_to_the_receive_limit() {
    assert_eq!(REGION_BLOCK_BYTES, 2 + REGION_MAX * 16);
    assert_eq!(FLASH_BLOCK_BYTES, 2 + FLASH_MAX_PER_TICK * 12);
    assert_eq!(
        FRAME_MAX_BYTES,
        FRAME_BODY_BYTES + REGION_BLOCK_BYTES + FLASH_BLOCK_BYTES
    );
    const { assert!(FRAME_MAX_BYTES <= MAX_FRAME_BYTES) };
}

#[test]
fn core_has_no_floating_point() {
    for (name, src) in [
        ("state.rs", include_str!("../../src/state.rs")),
        ("step.rs", include_str!("../../src/step.rs")),
        ("resolve.rs", include_str!("../../src/resolve.rs")),
        ("fixed.rs", include_str!("../../src/fixed.rs")),
        ("sun.rs", include_str!("../../src/sun.rs")),
    ] {
        for line in src.lines() {
            let code = line.trim();
            if code.starts_with("//") {
                continue; // doc comments describe the gate, they are not subject to it
            }
            for needle in ["f32", "f64"] {
                assert!(
                    !code.contains(needle),
                    "{name} contains {needle}: the truth must stay integer-only\n{code}"
                );
            }
        }
    }
}

#[test]
fn default_state_is_a_well_formed_morning() {
    let state = EnvironmentState::new(0x5EED);
    assert_eq!(state.clock.day, 0);
    assert_eq!(state.clock.tod_ms, 6 * 3_600_000);
    assert_eq!(state.step, 0);
    assert_eq!(state.cmd_seq, 0);
    assert_eq!(state.weather.precip, 0);
    assert!(!state.has_regions());
    assert!(state.clock.tod_ms < DAY_MS);
}
