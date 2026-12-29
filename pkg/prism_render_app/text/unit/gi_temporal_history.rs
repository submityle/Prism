use crate::lighting::{
    GI_TEMPORAL_SAMPLE_CAP, GI_TEMPORAL_SHADER_VERSION, GiHistorySlot, accumulate_gi_history,
};
use prism_render_architecture::history::{EpochCategory, HistoryEpochs};

fn slot(surface: u64, radiance: [f32; 3], samples: u32) -> GiHistorySlot {
    GiHistorySlot {
        surface,
        radiance,
        samples,
    }
}

fn epochs() -> (HistoryEpochs, HistoryEpochs) {
    let current = HistoryEpochs {
        scene: 4,
        lighting: 9,
        material: 2,
        origin: 7,
    };
    (current, current)
}

fn step(
    history: Option<GiHistorySlot>,
    current: [f32; 3],
    surface: u64,
) -> crate::lighting::GiHistoryStep {
    let (live, cached) = epochs();
    accumulate_gi_history(
        history,
        current,
        surface,
        live,
        cached,
        GI_TEMPORAL_SHADER_VERSION,
    )
}

#[test]
fn a_fresh_slot_starts_at_exactly_the_current_radiance() {
    let blended = step(None, [0.25, 0.5, 0.75], 3);
    assert_eq!(blended.samples, 1);
    assert_eq!(blended.radiance[0].to_bits(), 0.25_f32.to_bits());
    assert_eq!(blended.radiance[1].to_bits(), 0.5_f32.to_bits());
    assert_eq!(blended.radiance[2].to_bits(), 0.75_f32.to_bits());
}

#[test]
fn a_constant_input_converges_to_the_constant() {
    let mut history = None;
    for _ in 0..12 {
        let blended = step(history, [1.0, 1.0, 1.0], 11);
        history = Some(slot(11, blended.radiance, blended.samples));
    }
    let history = history.expect("the loop ran twelve frames");
    assert_eq!(history.samples, GI_TEMPORAL_SAMPLE_CAP);
    for channel in history.radiance {
        assert!(
            (channel - 1.0).abs() < 1.0e-6,
            "constant input must converge to the constant, got {channel}"
        );
    }
}

#[test]
fn a_saturated_slot_moves_at_most_one_over_cap_plus_one_per_frame() {
    let mut history = None;
    for _ in 0..GI_TEMPORAL_SAMPLE_CAP {
        let blended = step(history, [1.0, 1.0, 1.0], 5);
        history = Some(slot(5, blended.radiance, blended.samples));
    }
    let before = history.expect("history was filled");
    assert_eq!(before.samples, GI_TEMPORAL_SAMPLE_CAP);
    let after = step(history, [0.0, 0.0, 0.0], 5);
    assert_eq!(after.samples, GI_TEMPORAL_SAMPLE_CAP, "the cap must not grow");
    let expected = before.radiance[0] * (GI_TEMPORAL_SAMPLE_CAP as f32)
        / (GI_TEMPORAL_SAMPLE_CAP as f32 + 1.0);
    assert!(
        (after.radiance[0] - expected).abs() < 1.0e-6,
        "expected <= 1/(cap+1) movement, got {} vs {expected}",
        after.radiance[0]
    );
    assert!(
        after.radiance[0] > 0.85,
        "one frame must not darken a saturated history below 8/9"
    );
}

#[test]
fn a_different_surface_restarts_the_accumulation() {
    let blended = step(Some(slot(7, [5.0, 5.0, 5.0], 6)), [0.5, 0.5, 0.5], 9);
    assert_eq!(blended.samples, 1);
    assert_eq!(blended.radiance, [0.5, 0.5, 0.5]);
}

#[test]
fn an_empty_history_slot_restarts_the_accumulation() {
    let blended = step(Some(slot(3, [5.0, 5.0, 5.0], 0)), [0.5, 0.5, 0.5], 3);
    assert_eq!(blended.samples, 1);
    assert_eq!(blended.radiance, [0.5, 0.5, 0.5]);
}

#[test]
fn scene_lighting_and_material_epochs_reset_the_history() {
    for category in [
        EpochCategory::Scene,
        EpochCategory::Lighting,
        EpochCategory::Material,
    ] {
        let cached = HistoryEpochs::ZERO;
        let live = cached.bumped(category);
        let blended = accumulate_gi_history(
            Some(slot(4, [1.0, 1.0, 1.0], 6)),
            [0.0, 0.0, 0.0],
            4,
            live,
            cached,
            GI_TEMPORAL_SHADER_VERSION,
        );
        assert_eq!(
            blended.samples, 1,
            "{category:?} must discard the accumulated history"
        );
        assert_eq!(blended.radiance, [0.0, 0.0, 0.0]);
    }
}

#[test]
fn a_camera_cut_or_origin_rebase_keeps_the_history() {
    // GI radiance carries no camera term: the same surface accumulates across a
    // camera cut instead of restarting, which is what makes the history useful
    // for a moving camera at all.
    let cached = HistoryEpochs::ZERO;
    let live = cached.bumped(EpochCategory::Origin);
    let blended = accumulate_gi_history(
        Some(slot(4, [1.0, 1.0, 1.0], 6)),
        [0.0, 0.0, 0.0],
        4,
        live,
        cached,
        GI_TEMPORAL_SHADER_VERSION,
    );
    assert_eq!(blended.samples, 7);
    assert!(blended.radiance[0] > 0.8);
}

#[test]
fn a_shader_version_change_discards_the_history() {
    let (live, cached) = epochs();
    let blended = accumulate_gi_history(
        Some(slot(4, [1.0, 1.0, 1.0], 6)),
        [0.0, 0.0, 0.0],
        4,
        live,
        cached,
        GI_TEMPORAL_SHADER_VERSION.wrapping_sub(1),
    );
    assert_eq!(blended.samples, 1);
    assert_eq!(blended.radiance, [0.0, 0.0, 0.0]);
}

#[test]
fn accumulation_is_bit_deterministic() {
    fn run() -> Vec<u32> {
        let mut history = None;
        let mut words = Vec::new();
        for frame in 0..16 {
            let value = (frame as f32 * 0.37).sin();
            let blended = step(history, [value, -value, value * 0.5], 21);
            history = Some(slot(21, blended.radiance, blended.samples));
            words.extend(blended.radiance.iter().map(|value| value.to_bits()));
            words.push(blended.samples);
        }
        words
    }
    assert_eq!(run(), run());
}

#[test]
fn noise_variance_falls_with_accumulation() {
    // A deterministic uniform noise source stands in for the reservoir's
    // per-surface sample hash: the accumulator's variance across independent
    // sequences must shrink roughly like 1/n, and it must reach at least a
    // quarter of the single-sample variance by the cap.
    fn variance(values: &[f32]) -> f32 {
        let mean = values.iter().sum::<f32>() / values.len() as f32;
        values
            .iter()
            .map(|value| (value - mean) * (value - mean))
            .sum::<f32>()
            / values.len() as f32
    }
    fn samples(seed: u64) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(1);
        (0..GI_TEMPORAL_SAMPLE_CAP)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let unit = (state >> 40) as f32 / 16_777_216.0;
                0.5 + unit
            })
            .collect()
    }
    let trials = 256;
    let mut single = Vec::new();
    let mut accumulated = Vec::new();
    for trial in 0..trials {
        let sequence = samples(trial as u64);
        let mut history = None;
        for value in &sequence {
            let blended = step(history, [*value, *value, *value], 1);
            history = Some(slot(1, blended.radiance, blended.samples));
        }
        let history = history.expect("the sequence has at least one sample");
        assert_eq!(history.samples, GI_TEMPORAL_SAMPLE_CAP);
        single.push(sequence[0]);
        accumulated.push(history.radiance[0]);
    }
    let single = variance(&single);
    let accumulated = variance(&accumulated);
    assert!(
        accumulated < single * 0.25,
        "accumulation must cut the variance at least 4x, got {single} -> {accumulated}"
    );
}

#[test]
fn a_lane_is_current_only_while_every_invalidating_epoch_matches() {
    let (current, cached) = epochs();
    assert!(crate::lighting::gi_history_is_current(
        current,
        cached,
        GI_TEMPORAL_SHADER_VERSION
    ));
    for category in [
        EpochCategory::Scene,
        EpochCategory::Lighting,
        EpochCategory::Material,
    ] {
        let moved = current.bumped(category);
        assert!(
            !crate::lighting::gi_history_is_current(moved, cached, GI_TEMPORAL_SHADER_VERSION),
            "{category:?} must restart the lane"
        );
    }
    assert!(
        !crate::lighting::gi_history_is_current(current, cached, GI_TEMPORAL_SHADER_VERSION - 1),
        "a stale blend shader must restart the lane"
    );
}

#[test]
fn a_camera_cut_alone_leaves_the_lane_current() {
    // GI radiance is a surface property here: a moved camera changes which
    // surfaces are visible, not what their accumulated irradiance means.
    let (current, cached) = epochs();
    let moved_camera = current.bumped(EpochCategory::Origin);
    assert!(crate::lighting::gi_history_is_current(
        moved_camera,
        cached,
        GI_TEMPORAL_SHADER_VERSION
    ));
}
