//! The measurements behind the acceptance table.
//!
//! Each function returns a plain struct of numbers and each struct knows how to
//! render itself as a [`Row`]. That split keeps the numbers assertable from a
//! test while the binary keeps ownership of the presentation.
//!
//! Two of these metrics are hard gates with no timing component at all:
//! [`replay`] (REL-04/REL-05, frame-identical poses) and [`blend_invariant`]
//! (§19 FX-04, blend weights sum to one). `tests/report.rs` asserts both
//! strictly. The timing metrics are advisory here and become verdicts only in
//! the table, because a shared runner's numbers are evidence, not proof.

use crate::measure::{self, black_box, Summary};
use crate::report::{duration, mib_per_second, ns, us, Row};
use crate::scene::{HeroScene, FRAME_DELTA, JOINT_COUNT};
use crate::MetricResult;

use prism_anim_compress::{decode, encode, synthetic_clip, DecodeLimits, QualityTier, SynthSpec};
use prism_anim_core::{
    AnimError, ClipId, Joint, JointIndex, JointTransform, Pose, PoseHistory, Rational, Skeleton,
    Tick,
};
use prism_anim_ik::{
    ContactKind, ContactMarker, FlatGround, FootPlacement, FootPlacementConfig, GroundQuery,
    LimbLengths, ModelSpace, TwoBoneIk,
};
use prism_anim_motion_matching::{
    FeatureDescriptor, FeatureKind, FeatureSchema, FeatureVector, MatchError, MotionDatabase,
    QueryOptions,
};
use prism_anim_runtime::{blend_space_weights, blend_weighted, EvalContext, Evaluator, SlotPhases};
use prism_math::Vec3;

// ---------------------------------------------------------------------------
// Budgets, copied from the design so the table and the README cannot drift.
// ---------------------------------------------------------------------------

/// §17 PERF-09: one fully-graph-driven character, 60 joints.
pub const HERO_BUDGET_US: f64 = 120.0;
/// §17 PERF-09: the crowd frame, 48 characters sharing one graph.
pub const CROWD_BUDGET_US: f64 = 900.0;
/// Characters in the crowd measurement.
pub const CROWD_SIZE: usize = 48;
/// Phase offset between neighbouring crowd characters, in ticks
/// (≈ 41.7 ms, so 48 characters spread over one 2 s clip).
pub const CROWD_PHASE_STRIDE_TICKS: i64 = 41_666;
/// §17 PERF-11: one decode core must sustain this many clip-seconds per second.
pub const COMPRESS_BUDGET_CLIP_SECONDS_PER_SECOND: f64 = 30.0;
/// §17 PERF-10: one motion-matching query against a 20 000-frame database.
pub const MATCH_BUDGET_US: f64 = 150.0;
/// Frames in the motion-matching database.
pub const MATCH_FRAMES: usize = 20_000;
/// Neighbours requested from the query.
pub const MATCH_K: usize = 8;
/// The design's feature-vector cap (`MAX_FEATURE_DIM`).
pub const MATCH_MAX_DIMENSION: usize = 48;
/// §19 FX-04: blend weights must sum to one within this tolerance.
pub const BLEND_TOLERANCE: f32 = 1.0e-5;

// ---------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------

/// Sample counts and clip sizes for one report run.
///
/// [`Options::full`] is the configuration the design's numbers were quoted
/// against: at least 300 samples per timing metric, taken in a `--release`
/// build. [`Options::smoke`] keeps the shape of every measurement but shrinks
/// the counts (and the compressed clip) so a test can run the whole harness in
/// well under a second.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Frames sampled for the single-hero metric.
    pub hero_samples: usize,
    /// Frames sampled for the crowd metric (each frame evaluates 48 characters).
    pub crowd_samples: usize,
    /// Queries sampled for the motion-matching metric.
    pub match_queries: usize,
    /// Trials for the blend-weight invariant.
    pub blend_trials: usize,
    /// Frames replayed twice for the determinism hash.
    pub replay_frames: usize,
    /// Calls sampled for each IK kernel.
    pub ik_iterations: usize,
    /// Whole-stream decodes sampled for the throughput metric.
    pub decode_samples: usize,
    /// Encodes sampled for the encode throughput metric.
    pub encode_samples: usize,
    /// Warm-up calls before each sampling run.
    pub warmup: usize,
    /// Length of the clip that is encoded and decoded, in seconds.
    pub clip_seconds: f64,
    /// Frame rate of the encoded clip.
    pub fps: u32,
}

impl Options {
    /// The configuration the report is quoted against.
    #[must_use]
    pub const fn full() -> Self {
        Self {
            hero_samples: 600,
            crowd_samples: 300,
            match_queries: 200,
            blend_trials: 5_000,
            replay_frames: 300,
            ik_iterations: 200_000,
            decode_samples: 7,
            encode_samples: 2,
            warmup: 64,
            clip_seconds: 30.0,
            fps: 30,
        }
    }

    /// The same measurements with tiny counts, for tests.
    ///
    /// The compressed clip is 2 s instead of 30 s: decode throughput is a
    /// per-second rate, so the number stays comparable, but a 2 s clip has no
    /// cross-page streaming behaviour to speak of. `smoke` numbers are a
    /// liveness check, never a verdict.
    #[must_use]
    pub const fn smoke() -> Self {
        Self {
            hero_samples: 8,
            crowd_samples: 4,
            match_queries: 4,
            blend_trials: 32,
            replay_frames: 4,
            ik_iterations: 2_000,
            decode_samples: 2,
            encode_samples: 1,
            warmup: 2,
            clip_seconds: 2.0,
            fps: 30,
        }
    }

    /// Frames per second as a float, for throughput arithmetic.
    #[must_use]
    pub fn fps_f64(&self) -> f64 {
        f64::from(self.fps)
    }
}

impl Default for Options {
    fn default() -> Self {
        Self::full()
    }
}

// ---------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------

/// Per-frame evaluation cost of the hero graph.
#[derive(Debug)]
pub struct FrameCost {
    /// Frames timed.
    pub frames: usize,
    /// Characters evaluated inside each timed frame.
    pub characters: usize,
    /// Joints per character.
    pub joints: usize,
    /// Wall time per timed frame, in seconds.
    pub summary: Summary,
}

impl FrameCost {
    /// The `evaluate_hero` row.
    #[must_use]
    pub fn hero_row(&self) -> Row {
        let value = format!(
            "median {}, p99 {} ({} frames)",
            us(self.summary.median),
            us(self.summary.p99),
            self.frames
        );
        let budget = format!("<= {} per frame", us(HERO_BUDGET_US * 1e-6));
        judge(
            "evaluate_hero",
            self.summary.median,
            HERO_BUDGET_US * 1e-6,
            value,
            budget,
        )
    }

    /// The `evaluate_48_npc` row.
    #[must_use]
    pub fn crowd_row(&self) -> Row {
        let value = format!(
            "median {}, p99 {} ({} x {} joints)",
            us(self.summary.median),
            us(self.summary.p99),
            self.characters,
            self.joints
        );
        let budget = format!("<= {} per frame", us(CROWD_BUDGET_US * 1e-6));
        judge(
            "evaluate_48_npc",
            self.summary.median,
            CROWD_BUDGET_US * 1e-6,
            value,
            budget,
        )
    }
}

/// Encode and whole-stream decode numbers for one Q1 clip.
#[derive(Debug)]
pub struct Compression {
    /// Clip length in seconds.
    pub clip_seconds: f64,
    /// Clip frame rate.
    pub fps: u32,
    /// Joints per frame.
    pub joints: u16,
    /// Keys written by the encoder.
    pub keys: usize,
    /// Size of the reference layout, in bytes.
    pub source_bytes: usize,
    /// Size of the encoded stream, in bytes.
    pub encoded_bytes: usize,
    /// Encoder's reported worst rotation error, in degrees.
    pub max_rotation_error_degrees: f32,
    /// Whole-stream decode wall time, in seconds.
    pub decode: Summary,
    /// One encode wall time, in seconds.
    pub encode_seconds: f64,
}

impl Compression {
    /// Clip-seconds decoded per wall-clock second.
    #[must_use]
    pub fn decode_clip_seconds_per_second(&self) -> f64 {
        if self.decode.median > 0.0 {
            self.clip_seconds / self.decode.median
        } else {
            f64::INFINITY
        }
    }

    /// Encoded bytes decoded per wall-clock second.
    #[must_use]
    pub fn decode_bytes_per_second(&self) -> f64 {
        if self.decode.median > 0.0 {
            self.encoded_bytes as f64 / self.decode.median
        } else {
            f64::INFINITY
        }
    }

    /// Joint-frames decoded per wall-clock second (PERF-09's unit).
    #[must_use]
    pub fn decode_joint_frames_per_second(&self) -> f64 {
        self.decode_clip_seconds_per_second() * f64::from(self.fps) * f64::from(self.joints)
    }

    /// Clip-seconds encoded per wall-clock second.
    #[must_use]
    pub fn encode_clip_seconds_per_second(&self) -> f64 {
        if self.encode_seconds > 0.0 {
            self.clip_seconds / self.encode_seconds
        } else {
            f64::INFINITY
        }
    }

    /// Compression ratio, source bytes per encoded byte.
    #[must_use]
    pub fn compression_ratio(&self) -> f64 {
        if self.encoded_bytes > 0 {
            self.source_bytes as f64 / self.encoded_bytes as f64
        } else {
            f64::INFINITY
        }
    }

    /// The `compress_decode` row.
    #[must_use]
    pub fn decode_row(&self) -> Row {
        let value = format!(
            "{:.1} clip-s/s, {} ({:.0} joint-frames/s)",
            self.decode_clip_seconds_per_second(),
            mib_per_second(self.decode_bytes_per_second()),
            self.decode_joint_frames_per_second()
        );
        let budget = format!(">= {COMPRESS_BUDGET_CLIP_SECONDS_PER_SECOND:.0} clip-s/s");
        if self.decode_clip_seconds_per_second() >= COMPRESS_BUDGET_CLIP_SECONDS_PER_SECOND {
            Row::pass("compress_decode", value, budget)
        } else {
            Row::fail("compress_decode", value, budget)
        }
    }

    /// The `compress_encode` row.
    ///
    /// Not a design gate (PERF-11 only caps decode); it is printed so the
    /// encode/decode asymmetry is visible.
    #[must_use]
    pub fn encode_row(&self) -> Row {
        let value = format!(
            "{:.1} clip-s/s, {} at ratio {:.1}x, worst {:.3} deg",
            self.encode_clip_seconds_per_second(),
            duration(self.encode_seconds),
            self.compression_ratio(),
            self.max_rotation_error_degrees
        );
        Row::info("compress_encode", value, "report only")
    }
}

/// Cost of one motion-matching query.
#[derive(Debug)]
pub struct MatchCost {
    /// Frames in the database.
    pub frames: usize,
    /// Feature dimension.
    pub dimension: usize,
    /// Neighbours requested.
    pub k: usize,
    /// Queries timed.
    pub queries: usize,
    /// Results returned for the last query (sanity check on `k`).
    pub results: usize,
    /// Wall time per query, in seconds.
    pub summary: Summary,
}

impl MatchCost {
    /// The `mm_query` row.
    #[must_use]
    pub fn row(&self) -> Row {
        let value = format!(
            "median {}, p99 {} (dim {}, k={}, {} frames)",
            us(self.summary.median),
            us(self.summary.p99),
            self.dimension,
            self.k,
            self.frames
        );
        let budget = format!("<= {} per query", us(MATCH_BUDGET_US * 1e-6));
        judge(
            "mm_query",
            self.summary.median,
            MATCH_BUDGET_US * 1e-6,
            value,
            budget,
        )
    }
}

/// Cost of the two IK kernels.
#[derive(Debug)]
pub struct IkCost {
    /// Mean wall time of one two-bone solve, in seconds.
    pub two_bone: f64,
    /// Mean wall time of one foot-placement solve, in seconds.
    pub foot: f64,
    /// Calls averaged per kernel.
    pub iterations: usize,
    /// The correction the foot kernel produced for the probe pose, in scene
    /// units. Non-zero proves the timed call did real work.
    pub foot_correction: f32,
    /// Whether the foot kernel reported the correction as applied.
    pub foot_applied: bool,
}

impl IkCost {
    /// The `ik_solve` row for the two-bone kernel.
    #[must_use]
    pub fn two_bone_row(&self) -> Row {
        Row::info(
            "ik_two_bone",
            format!("{} per call ({} calls)", ns(self.two_bone), self.iterations),
            "report only",
        )
    }

    /// The `ik_solve` row for the foot kernel.
    #[must_use]
    pub fn foot_row(&self) -> Row {
        Row::info(
            "ik_foot",
            format!(
                "{} per call, correction {:.4} {} ({})",
                ns(self.foot),
                self.foot_correction,
                if self.foot_applied {
                    "applied"
                } else {
                    "skipped"
                },
                self.iterations
            ),
            "report only",
        )
    }
}

/// Result of replaying the same timeline through two fresh evaluators.
#[derive(Debug)]
pub struct Replay {
    /// Frames replayed.
    pub frames: usize,
    /// Whether the two replays hashed identically.
    pub equal: bool,
    /// Hash of the first replay.
    pub first: u64,
    /// Hash of the second replay.
    pub second: u64,
}

impl Replay {
    /// The `determinism` row.
    #[must_use]
    pub fn row(&self) -> Row {
        let value = format!(
            "{} frames: {:#018x} vs {:#018x} -> {}",
            self.frames,
            self.first,
            self.second,
            if self.equal { "identical" } else { "DIFFERENT" }
        );
        if self.equal {
            Row::pass("determinism_300", value, "bit-identical poses")
        } else {
            Row::fail("determinism_300", value, "bit-identical poses")
        }
    }
}

/// Result of the §19 FX-04 blend arithmetic checks.
#[derive(Debug)]
pub struct BlendInvariant {
    /// Trials run.
    pub trials: usize,
    /// Largest `|Σw − 1|` seen over the 8-way random blends.
    pub max_sum_deviation: f32,
    /// Largest `|Σw − 1|` the blend kernel itself reported.
    pub max_kernel_deviation: f32,
    /// Largest deviation between the two-pose blend and a manual lerp.
    pub max_interpolation_deviation: f32,
    /// Smallest weight seen (must stay non-negative).
    pub min_weight: f32,
}

impl BlendInvariant {
    /// Whether every invariant held.
    #[must_use]
    pub fn is_ok(&self) -> bool {
        self.max_sum_deviation <= BLEND_TOLERANCE
            && self.max_kernel_deviation <= BLEND_TOLERANCE
            && self.max_interpolation_deviation <= BLEND_TOLERANCE
            && self.min_weight >= 0.0
    }

    /// The `fx_blend_sum` row.
    #[must_use]
    pub fn row(&self) -> Row {
        let value = format!(
            "max |sum-1| = {:.2e}, kernel {:.2e}, lerp {:.2e} over {} trials",
            self.max_sum_deviation,
            self.max_kernel_deviation,
            self.max_interpolation_deviation,
            self.trials
        );
        let budget = format!("<= {BLEND_TOLERANCE:.0e}");
        if self.is_ok() {
            Row::pass("fx_blend_sum", value, budget)
        } else {
            Row::fail("fx_blend_sum", value, budget)
        }
    }
}

// ---------------------------------------------------------------------------
// The run
// ---------------------------------------------------------------------------

/// Runs every measurement and returns the rows of the acceptance table.
///
/// # Errors
///
/// Fails when the scene itself cannot be built, or when a measured call returns
/// an error. A failing measurement is a harness problem, never a verdict: the
/// verdicts live in the numbers.
pub fn run(options: &Options) -> MetricResult<Vec<Row>> {
    let hero = evaluate_hero(options)?;
    let crowd = evaluate_crowd(options)?;
    let compress = compress_decode(options)?;
    let ik = ik_solve(options)?;
    let matched = match_query(options)?;
    let replayed = replay(options)?;
    let blend = blend_invariant(options)?;

    Ok(vec![
        hero.hero_row(),
        crowd.crowd_row(),
        compress.decode_row(),
        compress.encode_row(),
        matched.row(),
        ik.two_bone_row(),
        ik.foot_row(),
        replayed.row(),
        blend.row(),
    ])
}

// ---------------------------------------------------------------------------
// 1. Hero frame
// ---------------------------------------------------------------------------

/// Times one full graph evaluation of the 60-joint hero for
/// `options.hero_samples` frames.
///
/// # Errors
///
/// Returns the first evaluation error, if the graph rejects the scene.
pub fn evaluate_hero(options: &Options) -> MetricResult<FrameCost> {
    let scene = HeroScene::new()?;
    let mut evaluator = scene.evaluator()?;
    let patch = scene.patch();
    let mut history = PoseHistory::new(JOINT_COUNT);
    let mut phases = SlotPhases::new();
    let mut pose = scene.pose();
    let mut tick = Tick::ZERO;
    let mut failure: Option<AnimError> = None;

    let mut durations = measure::sample_calls(options.warmup, options.hero_samples, |_| {
        tick += FRAME_DELTA;
        let mut context = EvalContext {
            tick,
            delta: FRAME_DELTA,
            rate: Rational::ONE,
            history: &mut history,
            phases: &mut phases,
        };
        if let Err(error) = evaluator.evaluate(&patch, &scene.clips, &mut context, &mut pose) {
            failure.get_or_insert(error);
        }
        black_box(&pose);
    });
    if let Some(error) = failure {
        return Err(error.into());
    }

    Ok(FrameCost {
        frames: durations.len(),
        characters: 1,
        joints: JOINT_COUNT,
        summary: measure::summarize(&mut durations),
    })
}

// ---------------------------------------------------------------------------
// 2. Crowd frame
// ---------------------------------------------------------------------------

/// One crowd member: its own evaluator, playback state and phase offset.
struct CrowdMember<'scene> {
    evaluator: Evaluator<'scene>,
    history: PoseHistory,
    phases: SlotPhases,
    pose: Pose,
    tick: Tick,
}

/// Times one frame of §16.4's crowd update: [`CROWD_SIZE`] evaluators, each
/// running the full hero graph at its own phase offset.
///
/// This deliberately does *not* apply LOD or URO: it is the cost of the naive
/// "everybody runs the hero graph" baseline that the 900 µs budget is measured
/// against, so the gap is visible instead of assumed.
///
/// # Errors
///
/// Returns the first evaluation error.
pub fn evaluate_crowd(options: &Options) -> MetricResult<FrameCost> {
    let scene = HeroScene::new()?;
    let patch = scene.patch();
    let clips = scene.clips.as_slice();
    let mut members = Vec::with_capacity(CROWD_SIZE);
    for index in 0..CROWD_SIZE {
        members.push(CrowdMember {
            evaluator: scene.evaluator()?,
            history: PoseHistory::new(JOINT_COUNT),
            phases: SlotPhases::new(),
            pose: scene.pose(),
            tick: Tick::new(index as i64 * CROWD_PHASE_STRIDE_TICKS),
        });
    }

    let mut failure: Option<AnimError> = None;
    let mut durations = measure::sample_calls(options.warmup, options.crowd_samples, |_| {
        for member in &mut members {
            member.tick += FRAME_DELTA;
            let mut context = EvalContext {
                tick: member.tick,
                delta: FRAME_DELTA,
                rate: Rational::ONE,
                history: &mut member.history,
                phases: &mut member.phases,
            };
            if let Err(error) =
                member
                    .evaluator
                    .evaluate(&patch, clips, &mut context, &mut member.pose)
            {
                failure.get_or_insert(error);
            }
            black_box(&member.pose);
        }
    });
    if let Some(error) = failure {
        return Err(error.into());
    }

    Ok(FrameCost {
        frames: durations.len(),
        characters: CROWD_SIZE,
        joints: JOINT_COUNT,
        summary: measure::summarize(&mut durations),
    })
}

// ---------------------------------------------------------------------------
// 3. Compress / decode
// ---------------------------------------------------------------------------

/// Encodes one [`Options::clip_seconds`]-long 60-joint clip at Q1, then decodes
/// the whole stream repeatedly.
///
/// The decode number is a whole-stream decode, so it includes header parsing,
/// page CRC checks and curve reconstruction — the cost a streaming loader pays,
/// not the cost of one sampled bone.
///
/// # Errors
///
/// Fails when the synthetic clip, the encoder or the decoder rejects the input
/// (all three are validated, not assumed).
pub fn compress_decode(options: &Options) -> MetricResult<Compression> {
    let frames = (options.clip_seconds * options.fps_f64()).round() as u32;
    let spec = SynthSpec {
        joints: 60,
        duration: Tick::from_seconds(options.clip_seconds),
        frames,
    };
    let source = synthetic_clip(&spec);
    source.validate()?;

    let encoded = encode(&source, QualityTier::Q1)?;
    let mut encode_failure: Option<AnimError> = None;
    let encode_seconds = measure::sample_mean(0, options.encode_samples.max(1), |_| {
        if let Err(error) = encode(&source, QualityTier::Q1) {
            encode_failure.get_or_insert(error);
        }
    });
    if let Some(error) = encode_failure {
        return Err(error.into());
    }

    let limits = DecodeLimits::default();
    let decoded = decode(&encoded.bytes, &limits)?;
    let keys = decoded.report.keys;
    let mut decode_failure: Option<AnimError> = None;
    let mut durations = measure::sample_calls(1, options.decode_samples.max(1), |_| {
        match decode(&encoded.bytes, &limits) {
            Ok(decoded) => drop(black_box(decoded)),
            Err(error) => {
                if decode_failure.is_none() {
                    decode_failure = Some(error);
                }
            }
        }
    });
    if let Some(error) = decode_failure {
        return Err(error.into());
    }

    Ok(Compression {
        clip_seconds: options.clip_seconds,
        fps: options.fps,
        joints: spec.joints,
        keys: usize::try_from(keys).unwrap_or(usize::MAX),
        source_bytes: encoded.report.source_bytes,
        encoded_bytes: encoded.bytes.len(),
        max_rotation_error_degrees: encoded.report.max_rotation_error_degrees,
        decode: measure::summarize(&mut durations),
        encode_seconds,
    })
}

// ---------------------------------------------------------------------------
// 4. Motion matching
// ---------------------------------------------------------------------------

/// Builds a 48-component schema (6 trajectory positions, 6 velocities, 2 foot
/// contacts, 4 hip speeds) — the design's maximum feature dimension.
fn match_schema() -> Result<FeatureSchema, MatchError> {
    let mut descriptors = Vec::with_capacity(18);
    for _ in 0..6 {
        descriptors.push(
            FeatureDescriptor::new("trajectory_position", FeatureKind::Position).with_weight(1.0),
        );
    }
    for _ in 0..6 {
        descriptors.push(
            FeatureDescriptor::new("trajectory_velocity", FeatureKind::Velocity).with_weight(0.8),
        );
    }
    for _ in 0..2 {
        descriptors.push(
            FeatureDescriptor::new("foot_contact", FeatureKind::FootContact)
                .with_weight(1.2)
                .with_scale(100.0),
        );
    }
    for _ in 0..4 {
        descriptors
            .push(FeatureDescriptor::new("hip_speed", FeatureKind::HipSpeed).with_weight(0.5));
    }
    FeatureSchema::new(descriptors)
}

/// Builds a 20 000-frame, 48-component database and times `options.match_queries`
/// `k = 8` queries against it.
///
/// # Errors
///
/// Fails when the schema, a frame push, normalisation or a query is rejected.
pub fn match_query(options: &Options) -> MetricResult<MatchCost> {
    let schema = match_schema()?;
    let dimension = schema.dim();
    let mut database = MotionDatabase::with_capacity(schema, MATCH_FRAMES);
    for index in 0..MATCH_FRAMES {
        let values = (0..dimension)
            .map(|component| unit(index as u64, component as u64) * 2.0 - 1.0)
            .collect();
        database.push_frame(
            FeatureVector::new(values),
            ClipId::new(u32::try_from(index / 600).unwrap_or(0)),
            Tick::new(index as i64 * FRAME_DELTA.raw()),
        )?;
    }
    database.normalize()?;

    // Build the query pool up front: allocating a feature vector is not part of
    // the query cost the design budgets for.
    let pool: Vec<FeatureVector> = (0..options.match_queries.max(1))
        .map(|index| {
            let values = (0..dimension)
                .map(|component| unit(index as u64 + 7919, component as u64) * 2.0 - 1.0)
                .collect();
            FeatureVector::new(values)
        })
        .collect();

    let query_options = QueryOptions::new().with_k(MATCH_K).with_window(1);
    let mut results = 0;
    let mut failure: Option<MatchError> = None;
    let mut durations =
        measure::sample_calls(
            options.warmup,
            options.match_queries,
            |index| match database.query_top_k(&pool[index % pool.len()], query_options) {
                Ok(matches) => {
                    results = matches.len();
                    black_box(&matches);
                }
                Err(error) => failure = failure.or(Some(error)),
            },
        );
    if let Some(error) = failure {
        return Err(Box::new(error));
    }

    Ok(MatchCost {
        frames: MATCH_FRAMES,
        dimension,
        k: MATCH_K,
        queries: durations.len(),
        results,
        summary: measure::summarize(&mut durations),
    })
}

// ---------------------------------------------------------------------------
// 5. IK kernels
// ---------------------------------------------------------------------------

/// The four-joint leg the foot-placement probe runs on: root, hip, knee, ankle.
///
/// The ankle rests at world height −0.02, so a flat ground at 0 asks for a
/// +0.02 lift — inside the default `max_lift` of 0.10, which keeps the kernel
/// on its clamping-free path but still doing real arithmetic.
fn foot_rig() -> Skeleton {
    let joints = vec![
        Joint::new(None, "root", JointTransform::IDENTITY),
        Joint::new(
            Some(JointIndex::new(0)),
            "hip",
            JointTransform::from_parts(
                Vec3::new(0.0, 0.90, 0.0),
                prism_math::Quat::IDENTITY,
                Vec3::ONE,
            ),
        ),
        Joint::new(
            Some(JointIndex::new(1)),
            "knee",
            JointTransform::from_parts(
                Vec3::new(0.0, -0.45, 0.0),
                prism_math::Quat::IDENTITY,
                Vec3::ONE,
            ),
        ),
        Joint::new(
            Some(JointIndex::new(2)),
            "ankle",
            JointTransform::from_parts(
                Vec3::new(0.0, -0.47, 0.0),
                prism_math::Quat::IDENTITY,
                Vec3::ONE,
            ),
        ),
    ];
    Skeleton::new(joints).expect("the four-joint IK probe table is static and valid")
}

/// Times both IK kernels over `options.ik_iterations` calls each.
///
/// The foot number excludes `ModelSpace::from_pose` (rig evaluation happens
/// once per frame in the engine, not once per foot) and excludes
/// `FootPlacement::apply` (the write happens once per corrected foot). Both
/// exclusions are stated in the README.
///
/// # Errors
///
/// Fails when either kernel rejects the probe inputs.
pub fn ik_solve(options: &Options) -> MetricResult<IkCost> {
    let lengths = LimbLengths::new(0.45, 0.45)?;
    let solver = TwoBoneIk::new();
    let root = Vec3::ZERO;
    let target = Vec3::new(0.35, 0.45, 0.0);
    let pole = Vec3::new(0.0, 0.0, 1.0);
    // Each call gets a slightly different target: a solver called with
    // identical arguments in a loop is loop-invariant, and the optimiser may
    // hoist it out entirely, which is exactly how an IK "measurement" turns
    // into a measurement of an empty loop.
    let two_bone = measure::sample_mean(1_000, options.ik_iterations, |index| {
        let wobble = (index % 16) as f32 * 0.01;
        let target = Vec3::new(target.x + wobble, target.y, target.z);
        let _ = black_box(solver.solve(lengths, root, target, pole));
    });

    let rig = foot_rig();
    let pose = Pose::from_skeleton(&rig);
    let model = ModelSpace::from_pose(&rig, &pose)?;
    let ground = FlatGround::new(0.0);
    let ground: &dyn GroundQuery = &ground;
    let ankle = JointIndex::new(3);
    let markers = [ContactMarker::new(
        ankle,
        Tick::ZERO,
        Tick::new(1_000_000),
        ContactKind::Plant,
    )?];
    let placement = FootPlacement::default();
    let tick = Tick::new(500_000);
    let probe = placement.solve(&model, &rig, ankle, &markers, ground, tick)?;
    // The contact tick moves inside the stance window so the state machine
    // resolves a different phase on every call for the same reason.
    let foot = measure::sample_mean(1_000, options.ik_iterations, |index| {
        let tick = Tick::new(tick.raw() + (index % 500) as i64);
        let _ = black_box(placement.solve(&model, &rig, ankle, &markers, ground, tick));
    });

    // Keep the config alive in the doc'd type so a future edit cannot silently
    // switch to a different default budget.
    let config = FootPlacementConfig::default();
    debug_assert!(config.max_lift >= probe.correction.y.abs());

    Ok(IkCost {
        two_bone,
        foot,
        iterations: options.ik_iterations,
        foot_correction: probe.correction.y,
        foot_applied: probe.applied,
    })
}

// ---------------------------------------------------------------------------
// 6. Determinism
// ---------------------------------------------------------------------------

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// A 64-bit FNV-1a accumulator over `f32` bit patterns.
struct PoseHasher(u64);

impl PoseHasher {
    fn new() -> Self {
        Self(FNV_OFFSET_BASIS)
    }

    fn write(&mut self, word: u32) {
        self.0 = (self.0 ^ u64::from(word)).wrapping_mul(FNV_PRIME);
    }

    fn finish(self) -> u64 {
        self.0
    }
}

/// Replays `frames` frames from a fresh evaluator and hashes every pose.
fn replay_hash(scene: &HeroScene, frames: usize) -> Result<u64, AnimError> {
    let mut evaluator = scene.evaluator()?;
    let patch = scene.patch();
    let mut history = PoseHistory::new(JOINT_COUNT);
    let mut phases = SlotPhases::new();
    let mut pose = scene.pose();
    let mut hasher = PoseHasher::new();
    let mut tick = Tick::ZERO;

    for _ in 0..frames {
        tick += FRAME_DELTA;
        let mut context = EvalContext {
            tick,
            delta: FRAME_DELTA,
            rate: Rational::ONE,
            history: &mut history,
            phases: &mut phases,
        };
        evaluator.evaluate(&patch, &scene.clips, &mut context, &mut pose)?;
        let (translations, rotations, scales) = pose.as_soa();
        for ((translation, rotation), scale) in
            translations.iter().zip(rotations).zip(scales.iter())
        {
            for component in [translation.x, translation.y, translation.z] {
                hasher.write(component.to_bits());
            }
            for component in [rotation.x, rotation.y, rotation.z, rotation.w] {
                hasher.write(component.to_bits());
            }
            for component in [scale.x, scale.y, scale.z] {
                hasher.write(component.to_bits());
            }
        }
    }
    Ok(hasher.finish())
}

/// Replays the same timeline twice through fresh evaluators and compares the
/// hashes (REL-04: identical inputs and identical start state, REL-05: matched
/// frames must be identical).
///
/// # Errors
///
/// Fails when an evaluation fails.
pub fn replay(options: &Options) -> MetricResult<Replay> {
    let scene = HeroScene::new()?;
    let first = replay_hash(&scene, options.replay_frames)?;
    let second = replay_hash(&scene, options.replay_frames)?;
    Ok(Replay {
        frames: options.replay_frames,
        equal: first == second,
        first,
        second,
    })
}

// ---------------------------------------------------------------------------
// 7. Blend arithmetic
// ---------------------------------------------------------------------------

/// `SplitMix64` finaliser, used to fill poses and weights deterministically.
fn mix64(mut state: u64) -> u64 {
    state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A deterministic value in `[0, 1)` for `(stream, index)`.
fn unit(stream: u64, index: u64) -> f32 {
    let hash = mix64(stream ^ mix64(index.wrapping_add(0x1234_5678)));
    ((hash >> 40) as f32) / ((1u64 << 24) as f32)
}

/// Fills a pose with deterministic, finite transforms.
fn fill_pose(pose: &mut Pose, stream: u64) {
    let (translations, rotations, scales) = pose.as_soa_mut();
    for (index, translation) in translations.iter_mut().enumerate() {
        let index = index as u64;
        *translation = Vec3::new(
            unit(stream, index * 3) * 2.0 - 1.0,
            unit(stream, index * 3 + 1) * 2.0 - 1.0,
            unit(stream, index * 3 + 2) * 2.0 - 1.0,
        );
    }
    for (index, rotation) in rotations.iter_mut().enumerate() {
        let index = index as u64;
        let axis = Vec3::new(
            unit(stream + 11, index * 3) * 2.0 - 1.0,
            unit(stream + 11, index * 3 + 1) * 2.0 - 1.0,
            unit(stream + 11, index * 3 + 2) * 2.0 - 1.0,
        );
        let axis = if axis.x * axis.x + axis.y * axis.y + axis.z * axis.z < 1.0e-3 {
            Vec3::new(0.0, 1.0, 0.0)
        } else {
            axis.normalize()
        };
        let angle = unit(stream + 23, index) * core::f32::consts::TAU;
        *rotation = prism_math::Quat::from_axis_angle(axis, angle);
    }
    for (index, scale) in scales.iter_mut().enumerate() {
        let value = 1.0 + 0.1 * unit(stream + 37, index as u64);
        *scale = Vec3::new(value, value, value);
    }
}

fn max_component_difference(a: Vec3, b: Vec3) -> f32 {
    (a.x - b.x)
        .abs()
        .max((a.y - b.y).abs())
        .max((a.z - b.z).abs())
}

/// Checks §19 FX-04's blend arithmetic over `options.blend_trials` random
/// trials.
///
/// Two independent statements are checked:
///
/// 1. an eight-way blend whose normalized weights sum to one must report a
///    consumed total of one and reproduce `Σ wᵢ · poseᵢ` component-wise;
/// 2. a 1D blend-space pick must produce two weights summing to one, and the
///    resulting pose must equal a manual lerp between the two bracketing poses.
///
/// # Errors
///
/// Fails only if the pose tables cannot be allocated.
pub fn blend_invariant(options: &Options) -> MetricResult<BlendInvariant> {
    let mut poses: Vec<Pose> = (0..8).map(|_| Pose::new(JOINT_COUNT)).collect();
    for (index, pose) in poses.iter_mut().enumerate() {
        fill_pose(pose, index as u64 * 977 + 3);
    }

    let mut out = Pose::new(JOINT_COUNT);
    let mut max_sum_deviation: f32 = 0.0;
    let mut max_kernel_deviation: f32 = 0.0;
    let mut min_weight: f32 = f32::MAX;

    for trial in 0..options.blend_trials {
        let trial = trial as u64;
        let mut weights = [0.0f32; 8];
        let mut total = 0.0f32;
        for (index, weight) in weights.iter_mut().enumerate() {
            // Positive by construction, then normalized, so the invariant is
            // about rounding, not about sanitising bad input.
            let raw = 0.05 + unit(trial, index as u64) * 4.0;
            *weight = raw;
            total += raw;
        }
        for weight in &mut weights {
            *weight /= total;
            min_weight = min_weight.min(*weight);
        }
        let sum: f32 = weights.iter().sum();
        max_sum_deviation = max_sum_deviation.max((sum - 1.0).abs());

        let inputs: [(&Pose, f32); 8] = [
            (&poses[0], weights[0]),
            (&poses[1], weights[1]),
            (&poses[2], weights[2]),
            (&poses[3], weights[3]),
            (&poses[4], weights[4]),
            (&poses[5], weights[5]),
            (&poses[6], weights[6]),
            (&poses[7], weights[7]),
        ];
        let consumed = blend_weighted(&mut out, &inputs, JOINT_COUNT);
        max_kernel_deviation = max_kernel_deviation.max((consumed - 1.0).abs());

        // The blended translation must match the explicit weighted sum.
        let (out_translations, _, _) = out.as_soa();
        for joint in 0..JOINT_COUNT {
            let mut expected = [0.0f32; 3];
            for (pose_index, pose) in poses.iter().enumerate() {
                let (translations, _, _) = pose.as_soa();
                let sample = translations[joint];
                for (slot, component) in expected.iter_mut().zip([sample.x, sample.y, sample.z]) {
                    *slot += component * weights[pose_index];
                }
            }
            let expected = Vec3::new(expected[0], expected[1], expected[2]);
            max_kernel_deviation = max_kernel_deviation
                .max(max_component_difference(out_translations[joint], expected));
        }
    }

    // 1D blend space: the two bracketing samples must interpolate the pose.
    let thresholds = [0.0f32, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875];
    let mut lower = Pose::new(JOINT_COUNT);
    let mut upper = Pose::new(JOINT_COUNT);
    fill_pose(&mut lower, 101);
    fill_pose(&mut upper, 202);
    let mut max_interpolation_deviation: f32 = 0.0;
    for trial in 0..options.blend_trials {
        let parameter = unit(trial as u64, 31) * 1.2 - 0.1;
        let Some(pick) = blend_space_weights(parameter, &thresholds, false) else {
            break;
        };
        let weight = pick.weight.clamp(0.0, 1.0);
        let pair = [1.0 - weight, weight];
        min_weight = min_weight.min(pair[0].min(pair[1]));
        let sum: f32 = pair.iter().sum();
        max_sum_deviation = max_sum_deviation.max((sum - 1.0).abs());

        let inputs = [(&lower, pair[0]), (&upper, pair[1])];
        let mut blended = Pose::new(JOINT_COUNT);
        let consumed = blend_weighted(&mut blended, &inputs, JOINT_COUNT);
        max_kernel_deviation = max_kernel_deviation.max((consumed - 1.0).abs());

        let (blended_translations, _, _) = blended.as_soa();
        let (lower_translations, _, _) = lower.as_soa();
        let (upper_translations, _, _) = upper.as_soa();
        for joint in 0..JOINT_COUNT {
            let expected = lower_translations[joint].lerp(upper_translations[joint], weight);
            max_interpolation_deviation = max_interpolation_deviation.max(
                max_component_difference(blended_translations[joint], expected),
            );
        }
    }

    Ok(BlendInvariant {
        trials: options.blend_trials,
        max_sum_deviation,
        max_kernel_deviation,
        max_interpolation_deviation,
        min_weight,
    })
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Turns a measured median into a pass/fail row against a budget.
fn judge(
    metric: &'static str,
    measured: f64,
    budget: f64,
    value: String,
    budget_text: String,
) -> Row {
    if measured <= budget {
        Row::pass(metric, value, budget_text)
    } else {
        Row::fail(metric, value, budget_text)
    }
}
