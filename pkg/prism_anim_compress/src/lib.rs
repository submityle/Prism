//! Animation clip compression and bounded decoding (Q0/Q1/Q2).
//!
//! This crate owns the `PRSAC1` clip bitstream: a self-describing container
//! that stores key-reduced, quantized animation channels and a decoder that
//! treats every count and length in the stream as hostile input.
//!
//! # Pipeline
//!
//! ```text
//! SourceClip ──encode──▶ EncodedClip { bytes, EncodeReport }
//!                            │
//!                            ▼
//! bytes ──decode(limits)──▶ DecodedClip { curves, DecodeReport }
//! ```
//!
//! - [`encode()`] reduces keys per channel with Douglas–Peucker, picks a code
//!   width per segment from the *measured* error, and folds constant channels.
//! - [`decode()`] enforces [`DecodeLimits`] before every allocation, uses
//!   checked arithmetic throughout, rejects truncated streams and trailing
//!   bytes, and never panics on malformed input.
//!
//! # Container
//!
//! A stream is a fixed header, a page table and the channel body cut into
//! [`PAGE_SIZE`] pages, each carrying its own CRC32; [`decode_page_range`]
//! returns one verified page for streaming callers. Ticks are stored either as
//! a delta-of-delta run or as a uniform grid ([`TimeMode`]), and every segment
//! picks the smallest payload codec ([`CodecMode`]: raw packed codes, or the
//! adaptive coder in [`arith`] with order 0/1/2 prediction) — the choice is
//! reported per segment in [`SegmentReport`].
//!
//! # Quality tiers
//!
//! | tier | rotation | translation / scale |
//! |------|----------|---------------------|
//! | [`QualityTier::Q0`] | 0.05° | 0.0002 units |
//! | [`QualityTier::Q1`] | 0.3°  | 0.001 units |
//! | [`QualityTier::Q2`] | 1.0°  | 0.005 units |
//!
//! Errors are measured by decoding the planned payload, never estimated.
//!
//! # Invariants
//!
//! - **Deterministic**: encoding the same clip twice yields byte-identical
//!   output, and decoding the same bytes twice yields identical values.
//! - **Bounded**: no decoder allocation exceeds the stream length or the
//!   configured limits; no recursion; no `unwrap` on untrusted data.
//! - **Finite**: the encoder rejects non-finite input and the decoder rejects
//!   non-finite payloads, so a decoded clip never produces NaN poses.
//! - **No unsafe code**: `#![forbid(unsafe_code)]` at the crate root.

#![forbid(unsafe_code)]

pub mod arith;
pub mod bits;
pub mod crc;
pub mod decode;
pub mod encode;
pub mod format;
mod measure;
pub mod model;
mod plan;
pub mod quantize;
pub mod reduce;
pub mod synth;

pub use arith::{decode_fields, encode_fields};
pub use bits::{BitReader, BitWriter, ByteReader, ByteWriter};
pub use crc::crc32;
pub use decode::{
    decode, decode_page_range, ClipPage, DecodeReport, DecodedClip, DecodedTrack,
    DecodedTrackReport,
};
pub use encode::{
    encode, encode_with, EncodeOptions, EncodeReport, EncodedClip, SegmentReport, TrackReport,
};
pub use format::{
    codec_field_widths, ChannelKind, CodecMode, DecodeLimits, QualityTier, TimeMode,
    FORMAT_VERSION, HEADER_LEN, MAGIC, MAX_JOINTS, PAGE_SIZE,
};
pub use model::{SourceClip, SourceTrack, Vec3Key};
pub use quantize::{QuatCodes, VectorBounds};
pub use reduce::{
    build_quat_curve, build_vec3_curve, curve_is_cyclic, measurement_ticks, reduce_quat,
    reduce_vec3, QuatReduction, Vec3Reduction,
};
pub use synth::{synthetic_clip, SynthSpec};
