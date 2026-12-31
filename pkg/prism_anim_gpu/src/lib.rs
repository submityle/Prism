//! `wgpu` compute twin of Prism's animation kernels.
//!
//! The design doc's `§12` splits pose evaluation across three paths by distance:
//! `CPU` skinning for the few characters in the foreground, `GPU` sampling plus
//! skinning for mid-field crowds, and pre-baked `VAT` playback for the far field
//! (`§12.2`). This crate is the `GPU` half of those paths, written in the
//! workspace's established `CPU`-golden-versus-`GPU`-twin style: every kernel
//! here has a scalar reference in the same module, and every kernel has an
//! integration test that evaluates both and holds the device result to the
//! tolerance documented below.
//!
//! # What `GPU` results may be used for
//!
//! `GPU` output is presentation-only. `§12.1` is explicit that a `GPU` result
//! never participates in authoritative state — it is never read back to drive
//! gameplay logic or network synchronisation. Everything in this crate is
//! therefore a *derived* value: a pose the renderer draws, not a pose the
//! simulation trusts. The authoritative pose stays on the `CPU` in
//! `prism_anim_core`, and the readbacks in the test suites exist to verify the
//! twin, not to feed the engine.
//!
//! # Kernels
//!
//! * [`skinning`] — linear blend skinning with four influences per joint:
//!   bind-pose positions and normals in, model-space positions and normals out,
//!   blended through a per-frame joint palette of model-space matrices.
//! * [`curve_sample`] — one Hermite key segment evaluated per lane, mirroring
//!   [`prism_anim_core::curve::HermiteCurve`]'s `h00`/`h10`/`h01`/`h11` basis
//!   and its "tangents are value units per tick" convention, so the `GPU` twin
//!   reproduces the `CPU` sampler rather than approximating it.
//! * [`vat_decode`] — quantized vertex-animation-texture frame decode
//!   (`min + range * code / 65535`) folded with the joint-palette compose in a
//!   single dispatch, for the far-field crowd path.
//!
//! # Tolerances
//!
//! The parity suites compare `CPU` and `GPU` component-wise with
//!
//! ```text
//! abs_diff < 1e-4 || rel_diff < 1e-3
//! ```
//!
//! which the rest of the workspace uses for its `GPU` twins. The device is
//! allowed to fuse the same multiply-adds the scalar reference spells out
//! separately, so exact equality would over-constrain every kernel and turn a
//! legitimate compiler choice into a test failure. The tolerance is still far
//! tighter than any real drift the suites must catch, and each suite proves that
//! with an explicit negative control: a deliberately wrong constant (a perturbed
//! palette entry, a wrong segment span, a wrong quantization range) must make the
//! same comparison fail.
//!
//! # Hosts without a `GPU`
//!
//! [`GpuContext::try_headless`] returns [`None`] when no adapter is available, so
//! every parity test skips with a one-line reason instead of failing and the
//! crate stays green in a sandbox while still genuinely executing its dispatches
//! on a machine with a real device. [`adapter_info`] reports which device ran the
//! suite (`"<name> (<backend>)"`).
//!
//! The crate forbids `unsafe` and only uses the safe `wgpu`, `bytemuck` and
//! `prism_math` surfaces.
//!
//! Provenance: standard linear blend skinning, cubic Hermite interpolation and
//! `u16` quantization decode, expressed as `wgpu` compute shaders. No Unreal
//! Engine source or derived code.

#![forbid(unsafe_code)]

pub mod context;
pub mod curve_sample;
pub mod layout;
pub mod skinning;
pub mod vat_decode;

pub use context::{adapter_info, block_on, GpuContext};
pub use curve_sample::{reference_curve_sample, CurveSegment, GpuCurveSample, SEGMENT_BYTES};
pub use layout::{pack_u16x4, palette_columns, unpack_u16x4, WORDS_PER_U16X4};
pub use skinning::{GpuSkinning, SkinnedVertex, SkinningInput};
pub use vat_decode::{reference_vat_decode, GpuVatDecode, VatChannel, VatFrame, VAT_CODE_MAX};
