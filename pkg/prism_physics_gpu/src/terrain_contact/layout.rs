//! Host-side packing for the terrain contact kernel.
//!
//! Every struct here is byte-for-byte the `WGSL` struct of the same role in
//! `shaders/terrain_contact.wgsl`, and the pair is kept honest by three things:
//! `#[repr(C)]` plus `Pod`, a compile-time size assertion against the stride the
//! shader's `@workgroup_size` arithmetic assumes, and a unit test that packs a
//! known shape and checks the raw bytes. A silent layout drift between host and
//! device is the one class of bug that would still `cargo test` green while
//! producing garbage, so it gets asserted twice.
//!
//! # Why two limbs
//!
//! `WGSL` has no 64-bit integer type, but the terrain narrow phase needs
//! micrometre coordinates and their products. Rather than drop precision, the
//! kernel carries a signed 64-bit integer as `(hi: i32, lo: u32)` — two's
//! complement, `hi * 2^32 + lo` — and implements the handful of operations the
//! algorithm needs (`add`, `sub`, `neg`, `abs`, compare, a 32x32-to-64 multiply,
//! and one long division) on that pair. The design document derives why 64 bits
//! suffices where the `CPU` reference uses 128.
//!
//! Provenance: plain `wgpu` buffer packing; no Unreal Engine source or derived
//! code.

use bytemuck::{Pod, Zeroable};

use super::{TerrainBox, TerrainContactClass, TerrainPair, TerrainTriangle};

/// A signed 64-bit integer as `(hi: i32, lo: u32)`, `hi * 2^32 + lo`.
///
/// Field order matches the `WGSL` `I64` struct, and its 4-byte alignment is what
/// keeps the enclosing structs' strides equal to the sum of their members.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub(crate) struct GpuI64 {
    /// Low 32 bits, unsigned.
    pub(crate) lo: u32,
    /// High 32 bits, signed.
    pub(crate) hi: i32,
}

impl GpuI64 {
    /// Splits an `i64` into its two limbs.
    pub(crate) const fn from_i64(value: i64) -> GpuI64 {
        GpuI64 {
            lo: value as u32,
            hi: (value >> 32) as i32,
        }
    }

    /// Reassembles the `i64` this packing represents.
    pub(crate) const fn to_i64(self) -> i64 {
        ((self.hi as i64) << 32) | (self.lo as i64)
    }

    /// Packs a micrometre triple.
    pub(crate) const fn from_vec(value: [i64; 3]) -> [GpuI64; 3] {
        [
            GpuI64::from_i64(value[0]),
            GpuI64::from_i64(value[1]),
            GpuI64::from_i64(value[2]),
        ]
    }

    /// Unpacks a micrometre triple.
    pub(crate) const fn to_vec(value: [GpuI64; 3]) -> [i64; 3] {
        [value[0].to_i64(), value[1].to_i64(), value[2].to_i64()]
    }
}

/// Upload form of one [`TerrainBox`], matching the `WGSL` `TerrainBox` struct.
///
/// The `Q16.16` basis rides as three `vec4<i32>` rows with the `w` lane unused,
/// which keeps each row 16-byte aligned and the struct stride 96 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct GpuBox {
    /// Box centre in micrometres.
    pub(crate) center_um: [GpuI64; 3],
    /// Half extents in micrometres.
    pub(crate) half_extents_um: [GpuI64; 3],
    /// World direction of each local axis in `Q16.16`, `w` unused.
    pub(crate) basis_q16: [[i32; 4]; 3],
}

/// Upload form of one [`TerrainTriangle`], matching the `WGSL` `TerrainTriangle`
/// struct: three corners then the normal, whose `w` lane is unused.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct GpuTriangle {
    /// Triangle corners in micrometres.
    pub(crate) corners_um: [[GpuI64; 3]; 3],
    /// Surface normal in `Q16.16`, `w` unused.
    pub(crate) normal_q16: [i32; 4],
}

/// Upload form of one [`TerrainPair`], two indices.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct GpuPair {
    /// Index into the box table.
    pub(crate) box_index: u32,
    /// Index into the triangle table.
    pub(crate) triangle_index: u32,
}

/// Readback form of one contact slot, 64 bytes.
///
/// The output is dense: one slot per `(pair, rank)` in pair-major order, with
/// `valid = 0` marking a rank the pair did not fill. Keeping the slots dense is
/// the crate's stated convention — it lets the parity test compare index by index
/// and lets [`crate::scan`] compact survivors without a second pass.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct GpuSlot {
    /// Terrain-side witness in micrometres.
    pub(crate) point_a_um: [GpuI64; 3],
    /// Body-side witness in micrometres.
    pub(crate) point_b_um: [GpuI64; 3],
    /// Penetration depth in micrometres.
    pub(crate) depth_um: GpuI64,
    /// One when this rank holds a point, zero when it is unused.
    pub(crate) valid: u32,
    /// Contact family code, see [`TerrainContactClass::code`].
    pub(crate) family: u32,
}

/// Uniform parameters, matching the `WGSL` `Params` struct.
///
/// Eight `u32` lanes keep the block 32 bytes, the smallest `uniform` stride that
/// is also a multiple of the 16-byte alignment a `uniform` binding requires.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct GpuParams {
    /// Number of pairs in the pair table.
    pub(crate) num_pairs: u32,
    /// Point slots each pair's output group holds.
    pub(crate) points_per_pair: u32,
    /// Number of boxes in the box table.
    pub(crate) num_boxes: u32,
    /// Number of triangles in the triangle table.
    pub(crate) num_triangles: u32,
    /// Padding to the 32-byte uniform size.
    pub(crate) pad0: u32,
    /// Padding to the 32-byte uniform size.
    pub(crate) pad1: u32,
    /// Padding to the 32-byte uniform size.
    pub(crate) pad2: u32,
    /// Padding to the 32-byte uniform size.
    pub(crate) pad3: u32,
}

// Compile-time assertions that the host strides equal the `WGSL` strides the
// kernel indexes with. These fail the build rather than the parity test, because
// a layout drift produces plausible-looking garbage rather than an error.
const _: () = assert!(size_of::<GpuI64>() == 8, "GpuI64 must be two 4-byte limbs");
const _: () = assert!(
    size_of::<GpuBox>() == 96,
    "GpuBox must match the WGSL stride"
);
const _: () = assert!(
    size_of::<GpuTriangle>() == 88,
    "GpuTriangle must match the WGSL stride"
);
const _: () = assert!(size_of::<GpuPair>() == 8, "GpuPair must be two u32 indices");
const _: () = assert!(
    size_of::<GpuSlot>() == 64,
    "GpuSlot must match the WGSL stride"
);
const _: () = assert!(
    size_of::<GpuParams>() == 32,
    "GpuParams must be a 32-byte uniform block"
);

/// Packs a box table for upload.
pub(crate) fn pack_boxes(boxes: &[TerrainBox]) -> Vec<GpuBox> {
    boxes
        .iter()
        .map(|shape| GpuBox {
            center_um: GpuI64::from_vec(shape.center_um),
            half_extents_um: GpuI64::from_vec(shape.half_extents_um),
            basis_q16: [
                [
                    shape.basis_q16[0][0],
                    shape.basis_q16[0][1],
                    shape.basis_q16[0][2],
                    0,
                ],
                [
                    shape.basis_q16[1][0],
                    shape.basis_q16[1][1],
                    shape.basis_q16[1][2],
                    0,
                ],
                [
                    shape.basis_q16[2][0],
                    shape.basis_q16[2][1],
                    shape.basis_q16[2][2],
                    0,
                ],
            ],
        })
        .collect()
}

/// Packs a triangle table for upload.
pub(crate) fn pack_triangles(triangles: &[TerrainTriangle]) -> Vec<GpuTriangle> {
    triangles
        .iter()
        .map(|triangle| GpuTriangle {
            corners_um: [
                GpuI64::from_vec(triangle.corners_um[0]),
                GpuI64::from_vec(triangle.corners_um[1]),
                GpuI64::from_vec(triangle.corners_um[2]),
            ],
            normal_q16: [
                triangle.normal_q16[0],
                triangle.normal_q16[1],
                triangle.normal_q16[2],
                0,
            ],
        })
        .collect()
}

/// Packs a pair table for upload.
pub(crate) fn pack_pairs(pairs: &[TerrainPair]) -> Vec<GpuPair> {
    pairs
        .iter()
        .map(|pair| GpuPair {
            box_index: pair.box_index,
            triangle_index: pair.triangle_index,
        })
        .collect()
}

/// Decodes one readback slot, or [`None`] when the rank was unused.
///
/// A slot with a non-zero validity flag but an unknown family code also decodes
/// to [`None`]: a kernel that wrote a family this build does not define is a
/// version mismatch, and reporting it as "no contact here" is the conservative
/// reading, since the alternative is to publish a point whose witness semantics
/// are unknown.
pub(crate) fn unpack_slot(
    slot: &GpuSlot,
) -> Option<(TerrainContactClass, [i64; 3], [i64; 3], i64)> {
    if slot.valid == 0 {
        return None;
    }
    let class = TerrainContactClass::from_code(slot.family)?;
    Some((
        class,
        GpuI64::to_vec(slot.point_a_um),
        GpuI64::to_vec(slot.point_b_um),
        slot.depth_um.to_i64(),
    ))
}
