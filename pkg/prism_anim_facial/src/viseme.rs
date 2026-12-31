//! Lip-sync: visemes, phoneme mapping and time-keyed viseme tracks.
//!
//! Design §11.3 keeps speech recognition offline: an authored or recognised
//! phoneme track is baked into [`VisemeKey`]s on the animation timeline, and
//! the runtime only samples it. This module implements that runtime half.
//!
//! # Co-articulation model
//!
//! Every key radiates an envelope around its tick:
//!
//! - it rises over `attack` ticks ending at the key,
//! - it holds at full weight until the *next* key's tick,
//! - it then releases over `release` ticks.
//!
//! Overlapping envelopes are summed and, if the sum exceeds `1`, scaled down so
//! the reported weights always satisfy `Σ w ≤ 1`. Both ramps use smoothstep, so
//! every weight is C0 continuous: the largest possible change per tick is
//! bounded by [`VisemeTrack::max_step_per_tick`] (a smoothstep's slope peaks at
//! `1.5`, two envelopes can move at once, and normalisation adds headroom, so
//! the documented bound is `4 · (1/attack + 1/release)`).
//!
//! At most [`MAX_ACTIVE_KEYS`] keys contribute to one sample; a denser track is
//! truncated deterministically (earliest key wins) rather than becoming
//! unbounded work.

use alloc::vec::Vec;
use core::ops::Index;

use prism_anim_core::Tick;

use crate::error::FaceError;
use crate::util::{clamp_unit, smoothstep};

/// Number of visemes in the inventory.
pub const VISEME_COUNT: usize = 16;

/// Upper bound on keys in one [`VisemeTrack`].
pub const MAX_VISEME_KEYS: usize = 4096;

/// Upper bound on keys that contribute to a single sample.
pub const MAX_ACTIVE_KEYS: usize = 8;

/// The viseme inventory (Preston Blair-style, 16 shapes).
///
/// The order is the storage order of [`VisemeWeights`]; it is part of the
/// serialisation contract and must not change.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Viseme {
    /// Silence / rest.
    Sil,
    /// Bilabial closure (`p`, `b`, `m`).
    Pp,
    /// Labiodental (`f`, `v`).
    Ff,
    /// Dental (`th`, `dh`).
    Th,
    /// Alveolar stop (`d`, `t`).
    Dd,
    /// Velar stop (`k`, `g`).
    Kk,
    /// Palato-alveolar (`ch`, `jh`, `sh`, `zh`).
    Ch,
    /// Sibilant (`s`, `z`).
    Ss,
    /// Nasal (`n`, `ng`).
    Nn,
    /// Rhotic / lateral (`r`, `l`, `er`).
    Rr,
    /// Open vowel (`aa`, `ay`, `hh`).
    Aa,
    /// Mid-open vowel (`ae`, `ah`).
    Ae,
    /// Mid vowel (`eh`, `ey`).
    Eh,
    /// Close front vowel (`ih`, `iy`, `y`).
    Ih,
    /// Back rounded vowel (`ao`, `aw`, `ow`, `oy`).
    Oh,
    /// Close back vowel (`uh`, `uw`, `w`).
    Uh,
}

impl Viseme {
    /// Every viseme, in storage order.
    pub const ALL: [Self; VISEME_COUNT] = [
        Self::Sil,
        Self::Pp,
        Self::Ff,
        Self::Th,
        Self::Dd,
        Self::Kk,
        Self::Ch,
        Self::Ss,
        Self::Nn,
        Self::Rr,
        Self::Aa,
        Self::Ae,
        Self::Eh,
        Self::Ih,
        Self::Oh,
        Self::Uh,
    ];

    /// Dense storage index in `[0, VISEME_COUNT)`.
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Viseme for a storage index, or `None` when out of range.
    pub const fn from_index(index: usize) -> Option<Self> {
        if index < VISEME_COUNT {
            Some(Self::ALL[index])
        } else {
            None
        }
    }

    /// Short stable label used by authoring tools and diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sil => "sil",
            Self::Pp => "pp",
            Self::Ff => "ff",
            Self::Th => "th",
            Self::Dd => "dd",
            Self::Kk => "kk",
            Self::Ch => "ch",
            Self::Ss => "ss",
            Self::Nn => "nn",
            Self::Rr => "rr",
            Self::Aa => "aa",
            Self::Ae => "ae",
            Self::Eh => "eh",
            Self::Ih => "ih",
            Self::Oh => "oh",
            Self::Uh => "uh",
        }
    }
}

/// `ARPAbet` phoneme to viseme mapping, sorted by base label.
///
/// Entries are base labels without a stress digit: `AA1` and `AA0` both map
/// through `"AA"`, which is why [`viseme_for_phoneme`] strips trailing digits
/// before the lookup. The table is checked for sortedness and full viseme
/// coverage by the test suite.
pub const PHONEME_TABLE: &[(&str, Viseme)] = &[
    ("AA", Viseme::Aa),
    ("AE", Viseme::Ae),
    ("AH", Viseme::Ae),
    ("AO", Viseme::Oh),
    ("AW", Viseme::Oh),
    ("AY", Viseme::Aa),
    ("B", Viseme::Pp),
    ("CH", Viseme::Ch),
    ("D", Viseme::Dd),
    ("DH", Viseme::Th),
    ("EH", Viseme::Eh),
    ("ER", Viseme::Rr),
    ("EY", Viseme::Eh),
    ("F", Viseme::Ff),
    ("G", Viseme::Kk),
    ("HH", Viseme::Aa),
    ("IH", Viseme::Ih),
    ("IY", Viseme::Ih),
    ("JH", Viseme::Ch),
    ("K", Viseme::Kk),
    ("L", Viseme::Rr),
    ("M", Viseme::Pp),
    ("N", Viseme::Nn),
    ("NG", Viseme::Nn),
    ("OW", Viseme::Oh),
    ("OY", Viseme::Oh),
    ("P", Viseme::Pp),
    ("PAU", Viseme::Sil),
    ("R", Viseme::Rr),
    ("S", Viseme::Ss),
    ("SH", Viseme::Ch),
    ("SIL", Viseme::Sil),
    ("T", Viseme::Dd),
    ("TH", Viseme::Th),
    ("UH", Viseme::Uh),
    ("UW", Viseme::Uh),
    ("V", Viseme::Ff),
    ("W", Viseme::Uh),
    ("Y", Viseme::Ih),
    ("Z", Viseme::Ss),
    ("ZH", Viseme::Ch),
];

/// Maps an `ARPAbet` phoneme (optionally suffixed with a stress digit) to a
/// viseme.
///
/// The lookup is case-sensitive and `O(log n)`. `None` means the label is not
/// part of the inventory, which callers turn into a diagnostic plus a zero
/// weight (design §11.4), never a panic.
pub fn viseme_for_phoneme(phoneme: &str) -> Option<Viseme> {
    let base = phoneme.trim_end_matches(|ch: char| ch.is_ascii_digit());
    PHONEME_TABLE
        .binary_search_by(|(label, _)| (*label).cmp(base))
        .ok()
        .map(|index| PHONEME_TABLE[index].1)
}

/// A full viseme weight set; one weight per [`Viseme`].
///
/// The sum is always `≤ 1` when produced by [`VisemeTrack::sample`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VisemeWeights {
    weights: [f32; VISEME_COUNT],
}

impl VisemeWeights {
    /// All weights zero (silence).
    pub const fn zero() -> Self {
        Self {
            weights: [0.0; VISEME_COUNT],
        }
    }

    /// Weight of `viseme`.
    pub fn get(&self, viseme: Viseme) -> f32 {
        self.weights[viseme.index()]
    }

    /// Sets the weight of `viseme` (clamped into `[0, 1]`).
    pub fn set(&mut self, viseme: Viseme, weight: f32) {
        self.weights[viseme.index()] = clamp_unit(weight);
    }

    /// Raw weights in [`Viseme::ALL`] order.
    pub const fn as_slice(&self) -> &[f32; VISEME_COUNT] {
        &self.weights
    }

    /// Sum of all weights.
    pub fn sum(&self) -> f32 {
        self.weights.iter().sum()
    }

    /// Viseme with the largest weight, or `None` when every weight is zero.
    pub fn dominant(&self) -> Option<Viseme> {
        let mut best: Option<(usize, f32)> = None;
        for (index, weight) in self.weights.iter().copied().enumerate() {
            if weight <= 0.0 {
                continue;
            }
            if best.is_none_or(|(_, current)| weight > current) {
                best = Some((index, weight));
            }
        }
        best.map(|(index, _)| Viseme::ALL[index])
    }
}

impl Index<Viseme> for VisemeWeights {
    type Output = f32;

    fn index(&self, viseme: Viseme) -> &Self::Output {
        &self.weights[viseme.index()]
    }
}

/// One authored viseme event on the timeline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VisemeKey {
    tick: Tick,
    viseme: Viseme,
    weight: f32,
}

impl VisemeKey {
    /// Builds a key. The weight is clamped into `[0, 1]`.
    pub fn new(tick: Tick, viseme: Viseme, weight: f32) -> Self {
        Self {
            tick,
            viseme,
            weight: clamp_unit(weight),
        }
    }

    /// Key time.
    pub const fn tick(&self) -> Tick {
        self.tick
    }

    /// Viseme the key drives.
    pub const fn viseme(&self) -> Viseme {
        self.viseme
    }

    /// Authored weight in `[0, 1]`.
    pub const fn weight(&self) -> f32 {
        self.weight
    }
}

/// A time-keyed viseme track with attack/release co-articulation.
#[derive(Clone, Debug, PartialEq)]
pub struct VisemeTrack {
    keys: Vec<VisemeKey>,
    attack: Tick,
    release: Tick,
}

impl VisemeTrack {
    /// Builds a track from keys, sorted strictly by tick.
    ///
    /// Default smoothing is `40 ms` attack and `60 ms` release.
    /// Fails on an empty track, a track over [`MAX_VISEME_KEYS`], keys that
    /// are not strictly increasing, or a non-finite weight.
    pub fn new(keys: Vec<VisemeKey>) -> Result<Self, FaceError> {
        let track = Self {
            keys,
            attack: Tick::new(40_000),
            release: Tick::new(60_000),
        };
        track.validate()?;
        Ok(track)
    }

    /// Replaces the co-articulation time constants (must be positive ticks).
    pub fn with_smoothing(mut self, attack: Tick, release: Tick) -> Result<Self, FaceError> {
        if attack.raw() <= 0 {
            return Err(FaceError::InvalidTimeConstant { field: "attack" });
        }
        if release.raw() <= 0 {
            return Err(FaceError::InvalidTimeConstant { field: "release" });
        }
        self.attack = attack;
        self.release = release;
        Ok(self)
    }

    /// Builds a track from `(tick, phoneme, weight)` samples.
    ///
    /// Unknown phonemes are an error ([`FaceError::UnknownPhoneme`]).
    pub fn from_phonemes(samples: &[(Tick, &str, f32)]) -> Result<Self, FaceError> {
        let mut keys = Vec::with_capacity(samples.len());
        for (tick, phoneme, weight) in samples {
            let viseme = viseme_for_phoneme(phoneme).ok_or(FaceError::UnknownPhoneme)?;
            keys.push(VisemeKey::new(*tick, viseme, *weight));
        }
        Self::new(keys)
    }

    fn validate(&self) -> Result<(), FaceError> {
        if self.keys.is_empty() {
            return Err(FaceError::EmptyVisemeTrack);
        }
        if self.keys.len() > MAX_VISEME_KEYS {
            return Err(FaceError::VisemeKeyLimit {
                limit: MAX_VISEME_KEYS,
                actual: self.keys.len(),
            });
        }
        for (index, key) in self.keys.iter().enumerate() {
            if !key.weight.is_finite() {
                return Err(FaceError::NonFiniteVisemeWeight { index });
            }
            if index > 0 && key.tick.raw() <= self.keys[index - 1].tick.raw() {
                return Err(FaceError::UnsortedVisemeKey { index });
            }
        }
        Ok(())
    }

    /// Keys in time order.
    pub fn keys(&self) -> &[VisemeKey] {
        &self.keys
    }

    /// Attack time constant.
    pub const fn attack(&self) -> Tick {
        self.attack
    }

    /// Release time constant.
    pub const fn release(&self) -> Tick {
        self.release
    }

    /// First key tick.
    pub fn start(&self) -> Tick {
        self.keys.first().map(|key| key.tick).unwrap_or(Tick::ZERO)
    }

    /// Last key tick.
    pub fn end(&self) -> Tick {
        self.keys.last().map(|key| key.tick).unwrap_or(Tick::ZERO)
    }

    /// Documented upper bound on the per-tick weight change of any single
    /// viseme, in weight units per tick.
    ///
    /// Two envelopes can move at once, each with smoothstep peak slope `1.5`,
    /// and the `Σ ≤ 1` rescale adds headroom; the bound below rounds that up to
    /// `4 · (1/attack + 1/release)`.
    pub fn max_step_per_tick(&self) -> f32 {
        let attack = self.attack.raw().max(1) as f32;
        let release = self.release.raw().max(1) as f32;
        4.0 * (1.0 / attack + 1.0 / release)
    }

    /// Samples the track at `tick`.
    ///
    /// Weights are non-negative, never exceed `1` individually, sum to `≤ 1`
    /// (within `1e-6`), and are C0 continuous (see
    /// [`VisemeTrack::max_step_per_tick`]). Before the first key's attack
    /// window the result is silence; after the last key the final viseme is
    /// held.
    pub fn sample(&self, tick: Tick) -> VisemeWeights {
        let mut out = VisemeWeights::zero();
        if self.keys.is_empty() {
            return out;
        }
        let attack = self.attack.raw().max(1);
        let release = self.release.raw().max(1);
        let low = tick.raw().saturating_sub(release);
        let high = tick.raw().saturating_add(attack);
        // A key's envelope reaches one release past the *next* key's tick, so
        // the window starts one key earlier than `low` would suggest.
        let start = self
            .keys
            .partition_point(|key| key.tick.raw() < low)
            .saturating_sub(1);
        let mut sum = 0.0f32;
        let mut active = 0usize;
        for (index, key) in self.keys.iter().enumerate().skip(start) {
            if key.tick.raw() > high || active >= MAX_ACTIVE_KEYS {
                break;
            }
            let envelope = self.envelope(index, tick.raw(), attack, release);
            if envelope <= 0.0 {
                continue;
            }
            active += 1;
            sum += envelope;
            let slot = key.viseme.index();
            out.weights[slot] += envelope;
        }
        if sum > 1.0 {
            let inverse = 1.0 / sum;
            for weight in &mut out.weights {
                *weight = (*weight * inverse).min(1.0);
            }
        }
        out
    }

    /// Envelope of key `index` at `time` (raw ticks).
    fn envelope(&self, index: usize, time: i64, attack: i64, release: i64) -> f32 {
        let key = self.keys[index];
        let weight = clamp_unit(key.weight);
        if time < key.tick.raw() {
            let progress = (time - (key.tick.raw() - attack)) as f32 / attack as f32;
            if progress <= 0.0 {
                return 0.0;
            }
            return weight * smoothstep(progress);
        }
        match self.keys.get(index + 1) {
            Some(next) => {
                let progress = 1.0 - (time - next.tick.raw()) as f32 / release as f32;
                if progress <= 0.0 {
                    0.0
                } else {
                    weight * smoothstep(progress)
                }
            }
            None => weight,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_anim_core::TICKS_PER_SECOND;

    fn tick_ms(ms: i64) -> Tick {
        Tick::new(ms * 1_000)
    }

    #[test]
    fn phoneme_table_is_sorted_and_covers_every_viseme() {
        for pair in PHONEME_TABLE.windows(2) {
            assert!(pair[0].0 < pair[1].0, "table not sorted at {:?}", pair[1].0);
        }
        let mut seen = [false; VISEME_COUNT];
        for (_, viseme) in PHONEME_TABLE {
            seen[viseme.index()] = true;
        }
        assert!(seen.iter().all(|hit| *hit), "uncovered viseme: {seen:?}");
        assert!(PHONEME_TABLE.len() >= 15);
    }

    #[test]
    fn phoneme_lookup_handles_stress_digits_and_unknowns() {
        assert_eq!(viseme_for_phoneme("AA"), Some(Viseme::Aa));
        assert_eq!(viseme_for_phoneme("AA1"), Some(Viseme::Aa));
        assert_eq!(viseme_for_phoneme("SIL"), Some(Viseme::Sil));
        assert_eq!(viseme_for_phoneme("ZH2"), Some(Viseme::Ch));
        assert_eq!(viseme_for_phoneme("XX"), None);
        assert_eq!(viseme_for_phoneme("aa"), None);
        assert_eq!(viseme_for_phoneme(""), None);
        for index in 0..VISEME_COUNT {
            assert_eq!(Viseme::from_index(index), Some(Viseme::ALL[index]));
            assert!(!Viseme::ALL[index].as_str().is_empty());
        }
        assert_eq!(Viseme::from_index(VISEME_COUNT), None);
    }

    #[test]
    fn weights_are_sane() {
        let mut weights = VisemeWeights::zero();
        assert_eq!(weights.sum(), 0.0);
        assert_eq!(weights.dominant(), None);
        weights.set(Viseme::Oh, 5.0);
        weights.set(Viseme::Aa, 0.3);
        assert_eq!(weights.get(Viseme::Oh), 1.0);
        assert_eq!(weights[Viseme::Aa], 0.3);
        assert_eq!(weights.dominant(), Some(Viseme::Oh));
        assert!((weights.sum() - 1.3).abs() < 1.0e-6);
    }

    #[test]
    fn sample_is_continuous_and_bounded() {
        let keys = vec![
            VisemeKey::new(tick_ms(100), Viseme::Aa, 0.8),
            VisemeKey::new(tick_ms(220), Viseme::Pp, 0.6),
            VisemeKey::new(tick_ms(340), Viseme::Oh, 0.9),
            VisemeKey::new(tick_ms(500), Viseme::Sil, 0.0),
        ];
        let track = VisemeTrack::new(keys).unwrap();
        let bound = track.max_step_per_tick();
        let mut previous = track.sample(Tick::ZERO);
        for tick in 1..=(TICKS_PER_SECOND / 1000 * 700) {
            let sample = track.sample(Tick::new(tick));
            let sum = sample.sum();
            assert!(sum <= 1.0 + 1.0e-6, "sum was {sum} at tick {tick}");
            for viseme in Viseme::ALL {
                let step = (sample[viseme] - previous[viseme]).abs();
                assert!(
                    step <= bound,
                    "step {step} exceeded bound {bound} for {} at tick {tick}",
                    viseme.as_str()
                );
                assert!((0.0..=1.0).contains(&sample[viseme]));
            }
            previous = sample;
        }
    }

    #[test]
    fn envelope_rises_holds_and_releases() {
        let keys = vec![
            VisemeKey::new(tick_ms(100), Viseme::Aa, 1.0),
            VisemeKey::new(tick_ms(300), Viseme::Pp, 0.5),
        ];
        let track = VisemeTrack::new(keys)
            .unwrap()
            .with_smoothing(tick_ms(40), tick_ms(60))
            .unwrap();
        // Before the attack window: silence.
        assert_eq!(track.sample(tick_ms(10)).get(Viseme::Aa), 0.0);
        // Attack midpoint.
        let attack_mid = track.sample(tick_ms(80)).get(Viseme::Aa);
        assert!(attack_mid > 0.0 && attack_mid < 1.0);
        // Hold.
        assert!((track.sample(tick_ms(200)).get(Viseme::Aa) - 1.0).abs() < 1.0e-6);
        // Release halfway through the release window.
        let release_mid = track.sample(tick_ms(330)).get(Viseme::Aa);
        assert!(release_mid > 0.0 && release_mid < 1.0);
        // After the release the first viseme is gone, the last key holds.
        assert_eq!(track.sample(tick_ms(500)).get(Viseme::Aa), 0.0);
        assert!((track.sample(tick_ms(500)).get(Viseme::Pp) - 0.5).abs() < 1.0e-6);
    }

    #[test]
    fn overlapping_keys_are_normalized() {
        let keys = vec![
            VisemeKey::new(tick_ms(100), Viseme::Aa, 0.9),
            VisemeKey::new(tick_ms(120), Viseme::Pp, 0.9),
        ];
        let track = VisemeTrack::new(keys).unwrap();
        let sample = track.sample(tick_ms(120));
        assert!(sample.sum() <= 1.0 + 1.0e-6);
        assert!(sample.get(Viseme::Pp) > 0.0);
        assert!(sample.get(Viseme::Aa) > 0.0);
    }

    #[test]
    fn from_phonemes_maps_and_errors() {
        let track = VisemeTrack::from_phonemes(&[
            (tick_ms(0), "SIL", 0.0),
            (tick_ms(100), "AA1", 0.9),
            (tick_ms(250), "M", 0.7),
        ])
        .unwrap();
        assert_eq!(track.keys()[1].viseme(), Viseme::Aa);
        assert_eq!(track.keys()[2].viseme(), Viseme::Pp);
        assert_eq!(
            VisemeTrack::from_phonemes(&[(Tick::ZERO, "QQ", 1.0)]).unwrap_err(),
            FaceError::UnknownPhoneme
        );
    }

    #[test]
    fn validation_rejects_malformed_tracks() {
        assert_eq!(
            VisemeTrack::new(Vec::new()).unwrap_err(),
            FaceError::EmptyVisemeTrack
        );
        let unsorted = vec![
            VisemeKey::new(tick_ms(100), Viseme::Aa, 1.0),
            VisemeKey::new(tick_ms(100), Viseme::Pp, 1.0),
        ];
        assert_eq!(
            VisemeTrack::new(unsorted).unwrap_err(),
            FaceError::UnsortedVisemeKey { index: 1 }
        );
        assert_eq!(
            VisemeTrack::new(vec![VisemeKey::new(Tick::ZERO, Viseme::Aa, 1.0)])
                .unwrap()
                .with_smoothing(Tick::ZERO, tick_ms(10))
                .unwrap_err(),
            FaceError::InvalidTimeConstant { field: "attack" }
        );
        let too_many: Vec<VisemeKey> = (0..=MAX_VISEME_KEYS as i64)
            .map(|index| VisemeKey::new(tick_ms(index), Viseme::Aa, 1.0))
            .collect();
        assert!(matches!(
            VisemeTrack::new(too_many).unwrap_err(),
            FaceError::VisemeKeyLimit { .. }
        ));
    }

    #[test]
    fn degenerate_ticks_do_not_panic() {
        let track =
            VisemeTrack::new(vec![VisemeKey::new(Tick::ZERO, Viseme::Aa, 1.0)]).unwrap();
        for raw in [i64::MIN, -1, 0, 1, i64::MAX] {
            let sample = track.sample(Tick::new(raw));
            assert!(sample.sum() <= 1.0 + 1.0e-6);
        }
    }
}
