//! The `PRSMG1` text format: deterministic, strict and third-party-free.
//!
//! Design §22.1 requires import/export to be reproducible (same input, same
//! bytes) and to reject a bad asset at a locatable field rather than silently
//! repairing it. This module therefore defines one canonical spelling for every
//! value and a parser that accepts *only* that spelling.
//!
//! # Grammar
//!
//! Line-oriented, one record per line, `\n` separated, and the file ends with
//! `end\n`. Every line is `record key=value key=value …` with a single ASCII
//! space between tokens. The first line is the magic `PRSMG1`.
//!
//! ```text
//! PRSMG1
//! montage name= token clip= u32 duration= i64 frame= i64
//! section id= u32 name= token start= i64 end= i64 loop= once|loop
//!         align= frame|free fallback= u32|-
//! link section= u32 target= u32
//! slot id= u8 clip= u32 duration= i64 loop= 0|1 rate= i64/i64
//!      inert= i64/i64/i64 vel= 0x8hex
//! transition from= u32 to= u32 duration= i64
//!            cond= on_end | on_notify:token | on_input:token | on_bool:token:0|1
//! track id= u32 name= token
//! notify track= u32 time= i64 kind= gameplay|cosmetic name= token
//!        payload= empty | scalar:0x8hex | point:0x8hex,0x8hex,0x8hex | tag:token
//! end
//! ```
//!
//! Record order is fixed: header, montage, sections, links, slots, transitions,
//! tracks, notifies, end. Indices are dense and ascending, which is what lets a
//! reader detect a truncated file and what makes a textual diff a meaningful
//! review of a gameplay asset.
//!
//! # Why floats are hex
//!
//! `f32` to decimal to `f32` is not injective for `-0.0`, `NaN` payloads or the
//! shortest-representation boundary cases, and different `std` versions are free
//! to change the shortest form. Notifies carry gameplay numbers, so the format
//! stores the IEEE-754 bit pattern and rejects non-finite values outright: two
//! machines either agree byte for byte or the asset is refused.
//!
//! # Why the parser does not recurse
//!
//! A montage is a flat record list, so a recursive-descent parser would only add
//! stack depth an attacker could drive. This parser is a loop over lines with a
//! small stage machine; every collection is bounded by the constants in
//! [`crate::montage`].

use alloc::boxed::Box;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use prism_anim_core::{ClipId, Rational, SlotIndex, Tick};
use prism_anim_runtime::InertializeSettings;

use crate::error::{AuthoringError, AuthoringResult};
use crate::montage::{
    check_token, AnimNotify, LoopMode, MontageAsset, MontageSection, NotifyKind, NotifyPayload,
    NotifyTrack, SlotAsset, SlotBinding, TransitionCondition, TransitionRule,
};

/// First line of every asset.
pub const MAGIC: &str = "PRSMG1";

/// Maximum number of lines the parser reads.
pub const MAX_TEXT_LINES: usize = 8192;

/// Maximum length of one line, in bytes.
pub const MAX_LINE_BYTES: usize = 512;

/// Records in the order they may appear.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Stage {
    Montage,
    Sections,
    Links,
    Slots,
    Transitions,
    Tracks,
    Notifies,
    End,
}

impl Stage {
    fn of(record: &str) -> Option<Self> {
        match record {
            "montage" => Some(Self::Montage),
            "section" => Some(Self::Sections),
            "link" => Some(Self::Links),
            "slot" => Some(Self::Slots),
            "transition" => Some(Self::Transitions),
            "track" => Some(Self::Tracks),
            "notify" => Some(Self::Notifies),
            "end" => Some(Self::End),
            _ => None,
        }
    }
}

/// Parsed `key=value` pairs with consumption tracking.
///
/// Consumption is what turns "missing field" and "unknown key" into distinct,
/// precise errors: a key is unknown only if nobody asked for it, and a required
/// key is missing only if it was never present. Both are checked against the
/// same pair list, so neither can hide the other.
struct Fields<'a> {
    pairs: Vec<(&'a str, &'a str)>,
    taken: Vec<bool>,
}

impl<'a> Fields<'a> {
    fn parse(rest: &'a str) -> AuthoringResult<Self> {
        let mut pairs: Vec<(&'a str, &'a str)> = Vec::new();
        for token in rest.split(' ') {
            if token.is_empty() {
                continue;
            }
            let Some((key, value)) = token.split_once('=') else {
                return Err(AuthoringError::InvalidToken {
                    field: "field",
                    text: token.into(),
                });
            };
            if pairs.iter().any(|(existing, _)| *existing == key) {
                return Err(AuthoringError::DuplicateKey { key: key.into() });
            }
            pairs.push((key, value));
        }
        let taken = vec![false; pairs.len()];
        Ok(Self { pairs, taken })
    }

    fn take(&mut self, key: &'static str) -> AuthoringResult<&'a str> {
        for (index, (existing, value)) in self.pairs.iter().enumerate() {
            if *existing == key {
                self.taken[index] = true;
                return Ok(value);
            }
        }
        Err(AuthoringError::MissingField { key })
    }

    fn take_u32(&mut self, key: &'static str) -> AuthoringResult<u32> {
        let text = self.take(key)?;
        let value = parse_canonical_i64(text)?;
        u32::try_from(value).map_err(|_| AuthoringError::Number {
            key,
            text: text.into(),
        })
    }

    fn take_u8(&mut self, key: &'static str) -> AuthoringResult<u8> {
        let text = self.take(key)?;
        let value = parse_canonical_i64(text)?;
        u8::try_from(value).map_err(|_| AuthoringError::Number {
            key,
            text: text.into(),
        })
    }

    fn take_i64(&mut self, key: &'static str) -> AuthoringResult<i64> {
        let text = self.take(key)?;
        parse_canonical_i64(text).map_err(|_| AuthoringError::Number {
            key,
            text: text.into(),
        })
    }

    fn take_bool(&mut self, key: &'static str) -> AuthoringResult<bool> {
        match self.take(key)? {
            "0" => Ok(false),
            "1" => Ok(true),
            other => Err(AuthoringError::InvalidToken {
                field: key,
                text: other.into(),
            }),
        }
    }

    fn take_token(&mut self, key: &'static str) -> AuthoringResult<Box<str>> {
        let text = self.take(key)?;
        check_token(key, text)?;
        Ok(text.into())
    }

    fn finish(&self) -> AuthoringResult<()> {
        for (index, (key, _)) in self.pairs.iter().enumerate() {
            if !self.taken[index] {
                return Err(AuthoringError::UnknownKey { key: (*key).into() });
            }
        }
        Ok(())
    }
}

/// Accepts only the canonical decimal spelling of an `i64`.
///
/// Rejected on purpose: a leading `+`, leading zeros (`007`), `-0`, an empty
/// body, more than 19 digits, and any non-digit. Canonical-only input is what
/// makes `to_text(from_text(text)) == text` for every text the writer produces
/// *and* makes two semantically equal hand-written files differ only when they
/// truly differ.
fn parse_canonical_i64(text: &str) -> AuthoringResult<i64> {
    let body = text.strip_prefix('-').unwrap_or(text);
    if body.is_empty() || body.len() > 19 || !body.bytes().all(|b| b.is_ascii_digit()) {
        return Err(AuthoringError::Number {
            key: "integer",
            text: text.into(),
        });
    }
    if body.len() > 1 && body.starts_with('0') {
        return Err(AuthoringError::Number {
            key: "integer",
            text: text.into(),
        });
    }
    if text.starts_with('-') && body == "0" {
        return Err(AuthoringError::Number {
            key: "integer",
            text: text.into(),
        });
    }
    text.parse::<i64>().map_err(|_| AuthoringError::Number {
        key: "integer",
        text: text.into(),
    })
}

/// Accepts only `0x` followed by eight lowercase hex digits.
fn parse_hex32(field: &'static str, text: &str) -> AuthoringResult<u32> {
    let Some(digits) = text.strip_prefix("0x") else {
        return Err(AuthoringError::InvalidToken {
            field,
            text: text.into(),
        });
    };
    if digits.len() != 8
        || !digits
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(AuthoringError::InvalidToken {
            field,
            text: text.into(),
        });
    }
    u32::from_str_radix(digits, 16).map_err(|_| AuthoringError::InvalidToken {
        field,
        text: text.into(),
    })
}

/// Reads a finite `f32` from its hex bit pattern.
fn parse_float(field: &'static str, text: &str) -> AuthoringResult<f32> {
    let value = f32::from_bits(parse_hex32(field, text)?);
    if value.is_finite() {
        Ok(value)
    } else {
        Err(AuthoringError::NonFinite { field })
    }
}

impl MontageAsset {
    /// Serializes this montage to the canonical `PRSMG1` text.
    ///
    /// # Errors
    ///
    /// - [`AuthoringError::InvalidToken`] when a name, tag or transition
    ///   parameter is not a canonical token. The writer refuses to emit text the
    ///   parser would reject, so a serialized asset is always re-readable.
    /// - [`AuthoringError::NonFinite`] when a notify payload holds `NaN` or an
    ///   infinity, which the format deliberately cannot represent.
    pub fn to_text(&self) -> AuthoringResult<String> {
        check_token("montage.name", &self.name)?;
        let mut out = String::with_capacity(64 + self.sections.len() * 96);
        out.push_str(MAGIC);
        out.push('\n');
        out.push_str(&format!(
            "montage name={} clip={} duration={} frame={}\n",
            self.name,
            self.base_clip.get(),
            self.duration.raw(),
            self.frame_duration.raw()
        ));

        for (index, section) in self.sections.iter().enumerate() {
            check_token("section.name", &section.name)?;
            let fallback = section
                .fallback
                .map_or_else(|| String::from("-"), |target| target.to_string());
            let align = if section.unaligned_start {
                "free"
            } else {
                "frame"
            };
            out.push_str(&format!(
                "section id={index} name={} start={} end={} loop={} align={align} fallback={fallback}\n",
                section.name,
                section.start.raw(),
                section.end.raw(),
                section.loop_mode.as_str()
            ));
        }
        for (index, section) in self.sections.iter().enumerate() {
            for target in &section.next {
                out.push_str(&format!("link section={index} target={target}\n"));
            }
        }
        for (index, binding) in self.slots.iter().enumerate() {
            let asset = &binding.asset;
            let inertial = asset.inertialize;
            out.push_str(&format!(
                "slot id={} clip={} duration={} loop={} rate={}/{} inert={}/{}/{} vel=0x{:08x}\n",
                binding.slot.get(),
                asset.clip.get(),
                asset.duration.raw(),
                u8::from(asset.looped),
                asset.playback_rate.num(),
                asset.playback_rate.den(),
                inertial.duration.raw(),
                inertial.min_duration.raw(),
                inertial.max_duration.raw(),
                inertial.velocity_threshold.to_bits()
            ));
            let _ = index;
        }
        for (index, rule) in self.transitions.iter().enumerate() {
            out.push_str(&format!(
                "transition from={} to={} duration={} cond={}\n",
                rule.from_section,
                rule.to_section,
                rule.duration.raw(),
                condition_text(&rule.condition)?
            ));
            let _ = index;
        }
        for (index, track) in self.notify_tracks.iter().enumerate() {
            check_token("track.name", &track.name)?;
            out.push_str(&format!("track id={index} name={}\n", track.name));
        }
        for (index, track) in self.notify_tracks.iter().enumerate() {
            for notify in &track.notifies {
                check_token("notify.name", &notify.name)?;
                out.push_str(&format!(
                    "notify track={index} time={} kind={} name={} payload={}\n",
                    notify.time.raw(),
                    notify.kind.as_str(),
                    notify.name,
                    payload_text(&notify.payload)?
                ));
            }
        }
        out.push_str("end\n");
        Ok(out)
    }

    /// Parses the canonical `PRSMG1` text.
    ///
    /// Parsing checks structure only (spelling, ordering, bounds, limits); the
    /// semantic rules — section overlaps, cycles, slot caps — belong to
    /// [`MontageAsset::validate`], so an editor can load a draft and show every
    /// problem at once. Calling `validate()` on the result is what a build step
    /// or the runtime loader must do before use.
    ///
    /// # Errors
    ///
    /// See the module documentation for the grammar; every failure is one of the
    /// `AUTH_PARSE_*`, `AUTH_LIMIT_EXCEEDED`, `AUTH_INVALID_TOKEN` or
    /// `AUTH_NON_FINITE` codes.
    pub fn from_text(text: &str) -> AuthoringResult<Self> {
        if !text.ends_with('\n') {
            let lines = text.split_terminator('\n').count();
            return Err(AuthoringError::Truncated {
                line: u32::try_from(lines + 1).unwrap_or(u32::MAX),
            });
        }
        let mut lines = text.split_terminator('\n');
        match lines.next() {
            Some(MAGIC) => {}
            _ => return Err(AuthoringError::Header),
        }
        let body: Vec<&str> = lines.collect();
        if body.len() > MAX_TEXT_LINES {
            return Err(AuthoringError::Limit {
                what: "lines",
                limit: MAX_TEXT_LINES as u64,
                actual: body.len() as u64,
            });
        }

        let mut stage = Stage::Montage;
        let mut montage: Option<MontageAsset> = None;
        let mut tracks: Vec<NotifyTrack> = Vec::new();
        let mut finished = false;

        for (offset, line) in body.iter().enumerate() {
            let number = u32::try_from(offset + 2).unwrap_or(u32::MAX);
            if line.len() > MAX_LINE_BYTES {
                return Err(AuthoringError::Limit {
                    what: "line_bytes",
                    limit: MAX_LINE_BYTES as u64,
                    actual: line.len() as u64,
                });
            }
            if finished {
                return Err(AuthoringError::TrailingGarbage { line: number });
            }
            let (record, rest) = match line.split_once(' ') {
                Some((record, rest)) => (record, rest),
                None => (*line, ""),
            };
            let Some(rank) = Stage::of(record) else {
                return Err(AuthoringError::UnknownRecord {
                    name: record.into(),
                });
            };
            if rank < stage {
                return Err(AuthoringError::RecordOrder {
                    record: record_name(rank),
                    index: 0,
                });
            }
            stage = rank;
            match record {
                "montage" => {
                    let mut fields = Fields::parse(rest)?;
                    let name = fields.take_token("name")?;
                    let clip = fields.take_u32("clip")?;
                    let duration = fields.take_i64("duration")?;
                    let frame = fields.take_i64("frame")?;
                    fields.finish()?;
                    montage = Some(MontageAsset::new(
                        name,
                        ClipId::new(clip),
                        Tick::new(duration),
                        Tick::new(frame),
                    ));
                }
                "section" => {
                    let asset = montage.as_mut().ok_or(AuthoringError::RecordOrder {
                        record: "montage",
                        index: 0,
                    })?;
                    let mut fields = Fields::parse(rest)?;
                    let id = fields.take_u32("id")?;
                    let name = fields.take_token("name")?;
                    let start = fields.take_i64("start")?;
                    let end = fields.take_i64("end")?;
                    let loop_text = fields.take("loop")?;
                    let mode = LoopMode::parse(loop_text).ok_or(AuthoringError::InvalidToken {
                        field: "loop",
                        text: loop_text.into(),
                    })?;
                    let align = fields.take("align")?;
                    let unaligned_start = match align {
                        "frame" => false,
                        "free" => true,
                        other => {
                            return Err(AuthoringError::InvalidToken {
                                field: "align",
                                text: other.into(),
                            });
                        }
                    };
                    let fallback_text = fields.take("fallback")?;
                    let fallback = if fallback_text == "-" {
                        None
                    } else {
                        let value = parse_canonical_i64(fallback_text).map_err(|_| {
                            AuthoringError::Number {
                                key: "fallback",
                                text: fallback_text.into(),
                            }
                        })?;
                        Some(u32::try_from(value).map_err(|_| AuthoringError::Number {
                            key: "fallback",
                            text: fallback_text.into(),
                        })?)
                    };
                    fields.finish()?;
                    if id as usize != asset.sections.len() {
                        return Err(AuthoringError::RecordOrder {
                            record: "section",
                            index: id,
                        });
                    }
                    asset.sections.push(MontageSection {
                        name,
                        start: Tick::new(start),
                        end: Tick::new(end),
                        loop_mode: mode,
                        next: Vec::new(),
                        fallback,
                        unaligned_start,
                    });
                }
                "link" => {
                    let asset = montage.as_mut().ok_or(AuthoringError::RecordOrder {
                        record: "montage",
                        index: 0,
                    })?;
                    let mut fields = Fields::parse(rest)?;
                    let section = fields.take_u32("section")?;
                    let target = fields.take_u32("target")?;
                    fields.finish()?;
                    let entry = asset
                        .sections
                        .get_mut(section as usize)
                        .ok_or(AuthoringError::UnknownSection { section })?;
                    entry.next.push(target);
                }
                "slot" => {
                    let asset = montage.as_mut().ok_or(AuthoringError::RecordOrder {
                        record: "montage",
                        index: 0,
                    })?;
                    let mut fields = Fields::parse(rest)?;
                    let slot = fields.take_u8("id")?;
                    let clip = fields.take_u32("clip")?;
                    let duration = fields.take_i64("duration")?;
                    let looped = fields.take_bool("loop")?;
                    let rate_text = fields.take("rate")?;
                    let (num, den) = split_pair("rate", rate_text)?;
                    let rate =
                        Rational::new(num, den).map_err(|_| AuthoringError::InvalidToken {
                            field: "rate",
                            text: rate_text.into(),
                        })?;
                    let inert_text = fields.take("inert")?;
                    let inert_parts = split_triple("inert", inert_text)?;
                    let velocity = parse_float("vel", fields.take("vel")?)?;
                    fields.finish()?;
                    asset.slots.push(SlotBinding::new(
                        SlotIndex::new(slot),
                        SlotAsset {
                            clip: ClipId::new(clip),
                            duration: Tick::new(duration),
                            looped,
                            playback_rate: rate,
                            inertialize: InertializeSettings {
                                duration: Tick::new(inert_parts.0),
                                max_duration: Tick::new(inert_parts.2),
                                min_duration: Tick::new(inert_parts.1),
                                velocity_threshold: velocity,
                            },
                        },
                    ));
                }
                "transition" => {
                    let asset = montage.as_mut().ok_or(AuthoringError::RecordOrder {
                        record: "montage",
                        index: 0,
                    })?;
                    let mut fields = Fields::parse(rest)?;
                    let from_section = fields.take_u32("from")?;
                    let to_section = fields.take_u32("to")?;
                    let duration = fields.take_i64("duration")?;
                    let condition = parse_condition(fields.take("cond")?)?;
                    fields.finish()?;
                    asset.transitions.push(TransitionRule {
                        from_section,
                        to_section,
                        duration: Tick::new(duration),
                        condition,
                    });
                }
                "track" => {
                    if montage.is_none() {
                        return Err(AuthoringError::RecordOrder {
                            record: "montage",
                            index: 0,
                        });
                    }
                    let mut fields = Fields::parse(rest)?;
                    let id = fields.take_u32("id")?;
                    let name = fields.take_token("name")?;
                    fields.finish()?;
                    if id as usize != tracks.len() {
                        return Err(AuthoringError::RecordOrder {
                            record: "track",
                            index: id,
                        });
                    }
                    tracks.push(NotifyTrack::new(name));
                }
                "notify" => {
                    if montage.is_none() {
                        return Err(AuthoringError::RecordOrder {
                            record: "montage",
                            index: 0,
                        });
                    }
                    let mut fields = Fields::parse(rest)?;
                    let track = fields.take_u32("track")?;
                    let time = fields.take_i64("time")?;
                    let kind_text = fields.take("kind")?;
                    let kind =
                        NotifyKind::parse(kind_text).ok_or(AuthoringError::InvalidToken {
                            field: "kind",
                            text: kind_text.into(),
                        })?;
                    let name = fields.take_token("name")?;
                    let payload = parse_payload(fields.take("payload")?)?;
                    fields.finish()?;
                    let entry = tracks
                        .get_mut(track as usize)
                        .ok_or(AuthoringError::UnknownSection { section: track })?;
                    entry.notifies.push(AnimNotify {
                        time: Tick::new(time),
                        kind,
                        name,
                        payload,
                    });
                }
                "end" => {
                    let fields = Fields::parse(rest)?;
                    fields.finish()?;
                    finished = true;
                }
                _ => unreachable_record(record)?,
            }
        }

        let mut asset = montage.ok_or(AuthoringError::Truncated {
            line: u32::try_from(body.len() + 2).unwrap_or(u32::MAX),
        })?;
        if !finished {
            return Err(AuthoringError::Truncated {
                line: u32::try_from(body.len() + 2).unwrap_or(u32::MAX),
            });
        }
        asset.notify_tracks = tracks;
        Ok(asset)
    }
}

/// Unreachable by construction, but total without panicking.
fn unreachable_record(record: &str) -> AuthoringResult<()> {
    Err(AuthoringError::UnknownRecord {
        name: record.into(),
    })
}

/// Static record name for an order diagnostic.
fn record_name(stage: Stage) -> &'static str {
    match stage {
        Stage::Montage => "montage",
        Stage::Sections => "section",
        Stage::Links => "link",
        Stage::Slots => "slot",
        Stage::Transitions => "transition",
        Stage::Tracks => "track",
        Stage::Notifies => "notify",
        Stage::End => "end",
    }
}

/// Splits `num/den` as two canonical integers.
fn split_pair(field: &'static str, text: &str) -> AuthoringResult<(i64, i64)> {
    let Some((num, den)) = text.split_once('/') else {
        return Err(AuthoringError::InvalidToken {
            field,
            text: text.into(),
        });
    };
    let parse = |part: &str| {
        parse_canonical_i64(part).map_err(|_| AuthoringError::InvalidToken {
            field,
            text: text.into(),
        })
    };
    Ok((parse(num)?, parse(den)?))
}

/// Splits `a/b/c` as three canonical integers.
fn split_triple(field: &'static str, text: &str) -> AuthoringResult<(i64, i64, i64)> {
    let mut parts = text.split('/');
    let (Some(first), Some(second), Some(third), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(AuthoringError::InvalidToken {
            field,
            text: text.into(),
        });
    };
    let parse = |part: &str| {
        parse_canonical_i64(part).map_err(|_| AuthoringError::InvalidToken {
            field,
            text: text.into(),
        })
    };
    Ok((parse(first)?, parse(second)?, parse(third)?))
}

/// Canonical text of a transition condition.
fn condition_text(condition: &TransitionCondition) -> AuthoringResult<String> {
    match condition {
        TransitionCondition::OnEnd => Ok(String::from("on_end")),
        TransitionCondition::OnNotify(name) => {
            check_token("transition.condition", name)?;
            Ok(format!("on_notify:{name}"))
        }
        TransitionCondition::OnInput(name) => {
            check_token("transition.condition", name)?;
            Ok(format!("on_input:{name}"))
        }
        TransitionCondition::OnBool { name, value } => {
            check_token("transition.condition", name)?;
            Ok(format!("on_bool:{name}:{}", u8::from(*value)))
        }
    }
}

/// Parses a canonical transition condition.
fn parse_condition(text: &str) -> AuthoringResult<TransitionCondition> {
    let mut parts = text.split(':');
    let Some(head) = parts.next() else {
        return Err(AuthoringError::InvalidToken {
            field: "cond",
            text: text.into(),
        });
    };
    match head {
        "on_end" => {
            if parts.next().is_some() {
                return Err(AuthoringError::InvalidToken {
                    field: "cond",
                    text: text.into(),
                });
            }
            Ok(TransitionCondition::OnEnd)
        }
        "on_notify" | "on_input" | "on_bool" => {
            let Some(name) = parts.next() else {
                return Err(AuthoringError::InvalidToken {
                    field: "cond",
                    text: text.into(),
                });
            };
            check_token("cond", name)?;
            match head {
                "on_notify" if parts.next().is_none() => {
                    Ok(TransitionCondition::OnNotify(name.into()))
                }
                "on_input" if parts.next().is_none() => {
                    Ok(TransitionCondition::OnInput(name.into()))
                }
                "on_bool" => {
                    let Some(value) = parts.next() else {
                        return Err(AuthoringError::InvalidToken {
                            field: "cond",
                            text: text.into(),
                        });
                    };
                    let value = match value {
                        "0" => false,
                        "1" => true,
                        _ => {
                            return Err(AuthoringError::InvalidToken {
                                field: "cond",
                                text: text.into(),
                            });
                        }
                    };
                    if parts.next().is_some() {
                        return Err(AuthoringError::InvalidToken {
                            field: "cond",
                            text: text.into(),
                        });
                    }
                    Ok(TransitionCondition::OnBool {
                        name: name.into(),
                        value,
                    })
                }
                _ => Err(AuthoringError::InvalidToken {
                    field: "cond",
                    text: text.into(),
                }),
            }
        }
        _ => Err(AuthoringError::InvalidToken {
            field: "cond",
            text: text.into(),
        }),
    }
}

/// Canonical text of a notify payload.
fn payload_text(payload: &NotifyPayload) -> AuthoringResult<String> {
    match payload {
        NotifyPayload::Empty => Ok(String::from("empty")),
        NotifyPayload::Scalar(value) => {
            if !value.is_finite() {
                return Err(AuthoringError::NonFinite {
                    field: "notify.payload",
                });
            }
            Ok(format!("scalar:0x{:08x}", value.to_bits()))
        }
        NotifyPayload::Point(point) => {
            if !point.iter().all(|value| value.is_finite()) {
                return Err(AuthoringError::NonFinite {
                    field: "notify.payload",
                });
            }
            Ok(format!(
                "point:0x{:08x},0x{:08x},0x{:08x}",
                point[0].to_bits(),
                point[1].to_bits(),
                point[2].to_bits()
            ))
        }
        NotifyPayload::Tag(tag) => {
            check_token("notify.payload", tag)?;
            Ok(format!("tag:{tag}"))
        }
    }
}

/// Parses a canonical notify payload.
fn parse_payload(text: &str) -> AuthoringResult<NotifyPayload> {
    if text == "empty" {
        return Ok(NotifyPayload::Empty);
    }
    let Some((head, rest)) = text.split_once(':') else {
        return Err(AuthoringError::InvalidToken {
            field: "payload",
            text: text.into(),
        });
    };
    match head {
        "scalar" => Ok(NotifyPayload::Scalar(parse_float("payload", rest)?)),
        "point" => {
            let mut parts = rest.split(',');
            let (Some(x), Some(y), Some(z), None) =
                (parts.next(), parts.next(), parts.next(), parts.next())
            else {
                return Err(AuthoringError::InvalidToken {
                    field: "payload",
                    text: text.into(),
                });
            };
            Ok(NotifyPayload::Point([
                parse_float("payload", x)?,
                parse_float("payload", y)?,
                parse_float("payload", z)?,
            ]))
        }
        "tag" => {
            check_token("payload", rest)?;
            Ok(NotifyPayload::Tag(rest.into()))
        }
        _ => Err(AuthoringError::InvalidToken {
            field: "payload",
            text: text.into(),
        }),
    }
}

#[cfg(test)]
mod tests;
