//! Cross-face (cube-sphere) seam **normal smoothing band**.
//!
//! [`crate::face_seam::weld_face_seam`] closes the crack structurally: both faces
//! index one pooled vertex per shared spherical point, and that vertex carries the
//! unit bisector of the two sides' normals. That is a *single-ring* rule, because
//! only the seam vertices are pooled. The first ring of vertices off the seam is
//! still each face's own normal, so the two faces meet the seam with different
//! slopes and the lighting keeps a hard edge one lattice step in from the crack
//! even though the crack itself is gone.
//!
//! This module adds the band that removes that edge. It is a CPU attribute pass
//! over normals only; nothing here touches GPU or a render frame.
//!
//! # Three rings, three rules
//!
//! Given a band width `b` and a lattice distance `d` from the seam edge:
//!
//! * `d == 0` (the seam ring) is **pinned**: the output normal is the welded
//!   vertex's normal, copied bit for bit from [`weld_face_seam`]. The shipped
//!   bisector rule is reused, never re-derived, so a `b == 0` call reproduces the
//!   weld exactly.
//! * `1 <= d <= b` (inside the band) is **smoothed** by the integer weight below.
//! * `d > b` (outside the band) is **returned verbatim**: the input normal's bits
//!   are copied, so a caller can chain band passes without re-normalising what
//!   this pass did not touch.
//!
//! # The weight
//!
//! Weights are integers and the evaluation order is fixed, so the result is a
//! pure function of the bits of `(own normal, seam normal, d, b)`:
//!
//! ```text
//! denominator = b + 1
//! numerator   = denominator - d          // in 1..=b
//! keep        = (denominator - numerator) as f32   // == d as f32
//! take        = numerator as f32
//! mixed       = own * keep + seam * take            // component 0, 1, 2 in order
//! n_out       = normalize(mixed / denominator as f32)
//! ```
//!
//! So the seam normal's share is `take / denominator = (b + 1 - d) / (b + 1)`,
//! which is `1 - d / (b + 1)`: a linear tent that is 1 at the seam, falls off by
//! one step per ring, and reaches 0 exactly one ring past the band. For a seam
//! where the two sides are symmetric about the welded normal by `±theta`, ring
//! `d` of width `b` lands at
//!
//! ```text
//! phi(d, b) = atan( d * sin(theta) / ((b + 1) + d * (cos(theta) - 1)) )
//! ```
//!
//! and the cross-seam angle is `2 * phi`; it is strictly decreasing in `b` for
//! every fixed `d`, which is the monotonicity the tests assert.
//!
//! # Order independence
//!
//! A side is ingested as an unordered set of [`FaceSeamBandVertex`]: each vertex
//! carries its own in-face integer lattice coordinate, and [`FaceSeamBandSide`]
//! sorts them into the canonical `ring * (segments + 1) + along` order at
//! construction. Every later loop runs over that canonical order, so permuting
//! the input — including reversing it — produces bitwise identical output.
//!
//! # Budgets
//!
//! Everything that can fail is checked before the first write: budget shape,
//! band width caps, lattice agreement, the pairing, normal length and finiteness,
//! coordinate range, the closed-form work/byte counts, and every in-band blend is
//! computed once (and discarded) before the output buffers are reserved. A
//! rejected call therefore leaves the caller's buffers untouched.

use alloc::vec::Vec;

use crate::face_seam::{
    face_seam_neighbor, weld_face_seam, FaceAxis, FaceEdge, FaceSeamError, FaceSeamLimits,
    FaceSeamNeighbor, FaceSeamRow, FaceSeamVertex, FACE_SEAM_MAX_LOD,
};

/// Largest band width this module accepts, in rings off the seam.
///
/// Equal to the shipped ladder's `|ΔLOD|` cap for the same reason: a band deeper
/// than the deepest conformed seam cannot be shaded by the meshes that feed it.
/// The cap also bounds every closed-form count below, so a caller cannot ask for
/// an allocation that grows without a limit.
pub const FACE_SEAM_NORMAL_BAND_MAX_WIDTH: u32 = 8;

/// Smallest cosine this module demands between the two sides' seam normals.
///
/// The band exists *because* the two sides disagree at the seam, so any positive
/// threshold would refuse the very input the pass is for. Zero still rejects
/// normals more than 90° apart as an implausible terrain seam, and it is exactly
/// what keeps the reused bisector well conditioned: with `cos >= 0` the sum of
/// two unit vectors has length at least `sqrt(2)`.
pub const FACE_SEAM_NORMAL_BAND_MIN_SEAM_COS: f32 = 0.0;

/// One sample of one side of a band.
///
/// The vertex identifies *itself*: [`FaceSeamBandVertex::lattice`] is its integer
/// coordinate on the side's own face lattice, so a side can be handed over in any
/// order and still land on the same canonical slot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceSeamBandVertex {
    /// Position in the face's local frame, in metres.
    pub position: [f32; 3],
    /// Outlook normal; unit length within
    /// [`FaceSeamNormalBandLimits::max_normal_length_error`].
    pub normal: [f32; 3],
    /// In-face integer lattice coordinate `[u, v]`, each in `0..=segments`.
    ///
    /// The axis the side's seam edge runs along is the coordinate that varies;
    /// the other one is the ring distance. Both are derived here, so a vertex
    /// cannot disagree with itself the way a separate `(ring, along)` pair could.
    pub lattice: [u32; 2],
}

/// One side of a seam normal band: the seam row plus the rings inward from it.
///
/// A side covers the *whole* cube edge (`segments + 1` samples per ring) and the
/// rings `0..=rings`, i.e. a dense ribbon. Partial (tile-sized) sub-ribbons are
/// out of scope for the same reason [`FaceSeamRow`] stops at full edges: the
/// seam lattice is one integer index space, and a caller that splits a face into
/// tiles per edge can run one band per sub-ribbon without a second
/// implementation.
#[derive(Clone, Debug, PartialEq)]
pub struct FaceSeamBandSide {
    edge: FaceEdge,
    segments: u32,
    rings: u32,
    samples: Vec<FaceSeamBandVertex>,
}

impl FaceSeamBandSide {
    /// Ingests one side and puts it in canonical `ring * (segments + 1) + along`
    /// order.
    ///
    /// # Errors
    ///
    /// [`FaceSeamNormalBandError::LatticeNotPowerOfTwo`] when `segments` is not a
    /// power of two, [`FaceSeamNormalBandError::LatticeOutOfRange`] when it
    /// exceeds `2^FACE_SEAM_MAX_LOD`, [`FaceSeamNormalBandError::NonFiniteVertex`]
    /// when a position or normal is not finite,
    /// [`FaceSeamNormalBandError::BandTooDeep`] when a vertex sits more than
    /// [`FACE_SEAM_NORMAL_BAND_MAX_WIDTH`] rings from the seam, and
    /// [`FaceSeamNormalBandError::BandIncomplete`] when the vertices are not a
    /// dense ring-major cover of the ribbon (a hole, a duplicate, or a missing
    /// sample).
    pub fn new(
        edge: FaceEdge,
        segments: u32,
        mut vertices: Vec<FaceSeamBandVertex>,
    ) -> Result<Self, FaceSeamNormalBandError> {
        check_segments(segments)?;
        let mut rings = 0u32;
        for vertex in &vertices {
            check_lattice(segments, vertex.lattice)?;
            check_finite(vertex)?;
            let ring = ring_of(edge, segments, vertex.lattice);
            if ring > FACE_SEAM_NORMAL_BAND_MAX_WIDTH {
                return Err(FaceSeamNormalBandError::BandTooDeep);
            }
            rings = rings.max(ring);
        }
        // One unstable sort, no allocation. Equal keys are refused by the dense
        // cover check below, so the tie order cannot leak into the result.
        vertices.sort_unstable_by_key(|vertex| key_of(edge, segments, vertex.lattice));
        let stride = stride_of(segments)?;
        let expected = (rings as usize + 1)
            .checked_mul(stride)
            .ok_or(FaceSeamNormalBandError::SizeOverflow)?;
        if vertices.len() != expected {
            return Err(FaceSeamNormalBandError::BandIncomplete);
        }
        for (slot, vertex) in vertices.iter().enumerate() {
            if key_of(edge, segments, vertex.lattice) != slot as u64 {
                return Err(FaceSeamNormalBandError::BandIncomplete);
            }
        }
        Ok(Self {
            edge,
            segments,
            rings,
            samples: vertices,
        })
    }

    /// The face edge this side's seam lies on.
    pub const fn edge(&self) -> FaceEdge {
        self.edge
    }

    /// The number of cells along the seam, `2^lod`.
    pub const fn segments(&self) -> u32 {
        self.segments
    }

    /// The largest ring distance from the seam present on this side.
    pub const fn rings(&self) -> u32 {
        self.rings
    }

    /// The samples, in canonical `ring * (segments + 1) + along` order.
    pub fn samples(&self) -> &[FaceSeamBandVertex] {
        &self.samples
    }

    /// The sample `ring` lattice steps from the seam at along-seam index `along`.
    pub fn sample(&self, ring: u32, along: u32) -> Option<FaceSeamBandVertex> {
        if ring > self.rings || along > self.segments {
            return None;
        }
        let index = (ring as usize)
            .checked_mul(stride_of(self.segments).ok()?)?
            .checked_add(along as usize)?;
        self.samples.get(index).copied()
    }

    /// The seam ring alone, as the row the shipped weld consumes.
    fn seam_row(&self) -> Result<FaceSeamRow, FaceSeamNormalBandError> {
        let stride = stride_of(self.segments)?;
        let mut vertices = Vec::new();
        vertices
            .try_reserve(stride)
            .map_err(|_| FaceSeamNormalBandError::AllocationFailed)?;
        for sample in self.samples.iter().take(stride) {
            vertices.push(FaceSeamVertex {
                position: sample.position,
                normal: sample.normal,
            });
        }
        FaceSeamRow::new(self.edge, self.segments.trailing_zeros(), vertices)
            .map_err(FaceSeamNormalBandError::from)
    }
}

/// Admission budgets for one band pass. Every field is checked before the first
/// allocation and before the first write.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceSeamNormalBandLimits {
    /// Largest accepted vertex count on either side.
    pub max_vertices: usize,
    /// Largest accepted along-seam lattice edge count inside the band,
    /// `2 * segments * (band_width + 1)`.
    pub max_edges: usize,
    /// Largest accepted work-unit budget.
    pub max_work_units: usize,
    /// Largest accepted peak byte budget.
    pub max_bytes: usize,
    /// Largest accepted band width, in rings. Capped by
    /// [`FACE_SEAM_NORMAL_BAND_MAX_WIDTH`] whatever this says.
    pub max_band_width: u32,
    /// Largest accepted absolute position component; must be finite and positive.
    pub max_abs_coordinate: f32,
    /// Largest accepted distance between the two sides' seam-ring positions, in
    /// metres. Checked by the reused weld, which is where the positions of ring
    /// `0` are consumed.
    pub max_seam_gap: f32,
    /// Largest accepted `|length(normal) - 1|`; a normal inside the tolerance is
    /// normalised before it is blended, one outside is refused.
    pub max_normal_length_error: f32,
}

/// Work and effect accounting for one band pass.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FaceSeamNormalBandStats {
    /// Cells along the seam.
    pub segments: u32,
    /// Band width, in rings.
    pub band_width: u32,
    /// Samples on the source side, all rings.
    pub source_vertices: usize,
    /// Samples on the neighbor side, all rings.
    pub neighbor_vertices: usize,
    /// Seam-ring samples identified across the two faces, `segments + 1`.
    pub shared_seam_vertices: usize,
    /// Vertices whose normal is the welded one, `2 * (segments + 1)`.
    pub pinned_vertices: usize,
    /// Vertices re-blended inside the band, `2 * band_width * (segments + 1)`.
    pub smoothed_vertices: usize,
    /// Vertices past the band, copied verbatim.
    pub untouched_vertices: usize,
    /// Along-seam lattice edges the band re-shades.
    pub band_edges: usize,
    /// Work units spent.
    pub work_units: usize,
    /// Peak bytes held while building.
    pub peak_bytes: usize,
    /// Index of the source side's first written normal in the caller's buffer.
    pub source_base: usize,
    /// Index of the neighbor side's first written normal in the caller's buffer.
    pub neighbor_base: usize,
    /// Largest angle, in radians, between the two sides' *input* normals at
    /// lattice distance 1; zero when either side has a single ring.
    pub seam_angle_before: f32,
    /// The same angle after the pass; equal to [`Self::seam_angle_before`] when
    /// `band_width` is zero.
    pub seam_angle_after: f32,
}

/// Failure of one band pass or one of its admission checks.
///
/// [`FaceSeamNormalBandError::Seam`] carries the reused weld's own verdict
/// verbatim, so a seam gap or an unusable budget is reported with the shipped
/// enum instead of a second spelling of it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FaceSeamNormalBandError {
    /// The reused [`weld_face_seam`] rejected the seam ring.
    Seam(FaceSeamError),
    /// A [`FaceSeamNormalBandLimits`] field is non-finite or outside its domain.
    LimitsInvalid,
    /// The requested band width exceeds [`FACE_SEAM_NORMAL_BAND_MAX_WIDTH`].
    BandWidthOutOfRange,
    /// The requested band width exceeds [`FaceSeamNormalBandLimits::max_band_width`].
    BandWidthExceedsLimit,
    /// A side carries fewer rings than the requested band width.
    BandWidthNotCovered,
    /// A sample sits more than [`FACE_SEAM_NORMAL_BAND_MAX_WIDTH`] rings off the seam.
    BandTooDeep,
    /// A side's `segments` is not a power of two.
    LatticeNotPowerOfTwo,
    /// A side's `segments` or one of its lattice coordinates is past its lattice.
    LatticeOutOfRange,
    /// The two sides do not share a lattice spacing.
    LatticeMismatch,
    /// The two sides are not on paired face edges.
    FaceEdgeMismatch,
    /// A side's vertices are not a dense ring-major cover of its ribbon.
    BandIncomplete,
    /// A position or normal component is not finite.
    NonFiniteVertex,
    /// A position exceeds [`FaceSeamNormalBandLimits::max_abs_coordinate`].
    CoordinateRange,
    /// A normal is further than
    /// [`FaceSeamNormalBandLimits::max_normal_length_error`] from unit length.
    NormalNotUnit,
    /// An in-band blend collapsed to the zero vector, which happens when the two
    /// blended directions are exactly opposed at the ring where the weights tie.
    BandNormalDegenerate,
    /// The vertex budget is exceeded.
    VertexLimit,
    /// The along-seam edge budget is exceeded.
    EdgeLimit,
    /// The work budget is exceeded.
    WorkLimit,
    /// The byte budget is exceeded.
    ByteLimit,
    /// A count does not fit the target integer width.
    SizeOverflow,
    /// The allocator rejected a reservation.
    AllocationFailed,
}

impl From<FaceSeamError> for FaceSeamNormalBandError {
    fn from(error: FaceSeamError) -> Self {
        Self::Seam(error)
    }
}

/// One smoothed band: each side's normals in canonical ring-major order.
///
/// For side `S` with `rings_S` rings the normal of `(ring, along)` sits at
/// `ring * (segments + 1) + along`, so the seam ring is the first
/// `segments + 1` entries and the band grows inward from there.
#[derive(Clone, Debug, PartialEq)]
pub struct FaceSeamNormalBand {
    segments: u32,
    source_rings: u32,
    neighbor_rings: u32,
    source_normals: Vec<[f32; 3]>,
    neighbor_normals: Vec<[f32; 3]>,
    stats: FaceSeamNormalBandStats,
}

impl FaceSeamNormalBand {
    /// Cells along the seam.
    pub const fn segments(&self) -> u32 {
        self.segments
    }

    /// The source side's normals, canonical ring-major order.
    pub fn source_normals(&self) -> &[[f32; 3]] {
        &self.source_normals
    }

    /// The neighbor side's normals, canonical ring-major order.
    pub fn neighbor_normals(&self) -> &[[f32; 3]] {
        &self.neighbor_normals
    }

    /// Work and effect accounting.
    pub const fn stats(&self) -> FaceSeamNormalBandStats {
        self.stats
    }

    /// The source normal of `(ring, along)`.
    pub fn source_normal(&self, ring: u32, along: u32) -> Option<[f32; 3]> {
        self.normal_at(&self.source_normals, self.source_rings, ring, along)
    }

    /// The neighbor normal of `(ring, along)`.
    pub fn neighbor_normal(&self, ring: u32, along: u32) -> Option<[f32; 3]> {
        self.normal_at(&self.neighbor_normals, self.neighbor_rings, ring, along)
    }

    /// Reads one canonical slot of one side.
    fn normal_at(
        &self,
        normals: &[[f32; 3]],
        rings: u32,
        ring: u32,
        along: u32,
    ) -> Option<[f32; 3]> {
        if ring > rings || along > self.segments {
            return None;
        }
        let index = (ring as usize)
            .checked_mul(stride_of(self.segments).ok()?)?
            .checked_add(along as usize)?;
        normals.get(index).copied()
    }
}

/// Smoothes the normals of a band of rings off a cross-face seam.
///
/// Ring `0` reproduces [`weld_face_seam`]'s normals bit for bit (the bisector
/// rule is reused, not re-derived), rings `1..=band_width` are blended toward
/// them with the integer weight of the module docs, and every ring past
/// `band_width` is returned unchanged.
///
/// # Errors
///
/// [`FaceSeamNormalBandError::LimitsInvalid`] for an unusable budget,
/// [`FaceSeamNormalBandError::BandWidthOutOfRange`] /
/// [`FaceSeamNormalBandError::BandWidthExceedsLimit`] /
/// [`FaceSeamNormalBandError::BandWidthNotCovered`] for the width,
/// [`FaceSeamNormalBandError::LatticeMismatch`] /
/// [`FaceSeamNormalBandError::FaceEdgeMismatch`] for two sides that are not the
/// same seam, [`FaceSeamNormalBandError::NormalNotUnit`] /
/// [`FaceSeamNormalBandError::CoordinateRange`] for input outside the tolerance,
/// [`FaceSeamNormalBandError::BandNormalDegenerate`] for a collapsed blend, the
/// vertex/edge/work/byte limits when the band does not fit, and
/// [`FaceSeamNormalBandError::Seam`] for the reused weld's own verdicts (a seam
/// gap, an allocation failure, or the vertex/work/byte limits it re-checks).
pub fn smooth_face_seam_normals(
    source: &FaceSeamBandSide,
    neighbor: &FaceSeamBandSide,
    band_width: u32,
    limits: FaceSeamNormalBandLimits,
) -> Result<FaceSeamNormalBand, FaceSeamNormalBandError> {
    let mut source_normals: Vec<[f32; 3]> = Vec::new();
    let mut neighbor_normals: Vec<[f32; 3]> = Vec::new();
    let stats = smooth_face_seam_normals_into(
        source,
        neighbor,
        band_width,
        limits,
        &mut source_normals,
        &mut neighbor_normals,
    )?;
    Ok(FaceSeamNormalBand {
        segments: source.segments,
        source_rings: source.rings,
        neighbor_rings: neighbor.rings,
        source_normals,
        neighbor_normals,
        stats,
    })
}

/// Appends one band pass to two existing normal streams.
///
/// The layout of each side's block is documented on [`FaceSeamNormalBand`;
/// `stats()`]`::source_base` and `::neighbor_base` name where each block starts.
/// Capacity is reserved before anything is pushed, and every fallible step runs
/// before that reservation, so a rejected call leaves both buffers exactly as it
/// found them.
///
/// # Errors
///
/// All of [`smooth_face_seam_normals`]'s errors.
pub fn smooth_face_seam_normals_into(
    source: &FaceSeamBandSide,
    neighbor: &FaceSeamBandSide,
    band_width: u32,
    limits: FaceSeamNormalBandLimits,
    source_normals: &mut Vec<[f32; 3]>,
    neighbor_normals: &mut Vec<[f32; 3]>,
) -> Result<FaceSeamNormalBandStats, FaceSeamNormalBandError> {
    let admission = admit(source, neighbor, band_width, limits)?;
    let pairing = face_seam_neighbor(source.edge());

    // Ring 0 is the shipped weld's vertex pool: building the two seam rows and
    // welding them is the only way to reuse the bisector rule without copying it.
    let source_row = source.seam_row()?;
    let neighbor_row = neighbor.seam_row()?;
    let weld = weld_face_seam(&source_row, &neighbor_row, weld_limits(limits))?;

    // Admission pass: every in-band blend is computed and discarded, so a
    // rejected call cannot leave a half-written buffer behind.
    for ring in 1..=band_width {
        for along in 0..=admission.segments {
            let paired = pairing.map_lattice(along, admission.segments, admission.segments)?;
            read_normal(
                source,
                ring,
                along,
                band_width,
                weld.source_to_welded(),
                weld.normals(),
            )?;
            read_normal(
                neighbor,
                ring,
                paired,
                band_width,
                weld.neighbor_to_welded(),
                weld.normals(),
            )?;
        }
    }

    let source_base = source_normals.len();
    let neighbor_base = neighbor_normals.len();
    source_normals
        .try_reserve(admission.source_len)
        .map_err(|_| FaceSeamNormalBandError::AllocationFailed)?;
    neighbor_normals
        .try_reserve(admission.neighbor_len)
        .map_err(|_| FaceSeamNormalBandError::AllocationFailed)?;

    // Write pass. `read_normal` is pure, and the admission pass just proved it
    // succeeds for every in-band slot; rings outside the band cannot fail at all.
    for ring in 0..=source.rings {
        for along in 0..=admission.segments {
            source_normals.push(read_normal(
                source,
                ring,
                along,
                band_width,
                weld.source_to_welded(),
                weld.normals(),
            )?);
        }
    }
    for ring in 0..=neighbor.rings {
        for along in 0..=admission.segments {
            neighbor_normals.push(read_normal(
                neighbor,
                ring,
                along,
                band_width,
                weld.neighbor_to_welded(),
                weld.normals(),
            )?);
        }
    }

    let (seam_angle_before, seam_angle_after) = measure_first_ring(
        source,
        neighbor,
        &pairing,
        admission.segments,
        Written {
            source: source_normals.as_slice(),
            neighbor: neighbor_normals.as_slice(),
            source_base,
            neighbor_base,
        },
    )?;

    Ok(FaceSeamNormalBandStats {
        segments: admission.segments,
        band_width,
        source_vertices: admission.source_len,
        neighbor_vertices: admission.neighbor_len,
        shared_seam_vertices: admission.stride,
        pinned_vertices: admission.stride.saturating_mul(2),
        smoothed_vertices: admission.smoothed,
        untouched_vertices: admission.untouched,
        band_edges: admission.band_edges,
        work_units: admission.work_units,
        peak_bytes: admission.peak_bytes,
        source_base,
        neighbor_base,
        seam_angle_before,
        seam_angle_after,
    })
}

/// The closed-form shape and budget of one pass, computed before any allocation.
struct Admission {
    /// Cells along the seam.
    segments: u32,
    /// Samples per ring, `segments + 1`.
    stride: usize,
    /// Source samples, all rings.
    source_len: usize,
    /// Neighbor samples, all rings.
    neighbor_len: usize,
    /// Vertices re-blended inside the band.
    smoothed: usize,
    /// Vertices past the band.
    untouched: usize,
    /// Along-seam lattice edges the band re-shades.
    band_edges: usize,
    /// Work units.
    work_units: usize,
    /// Peak bytes.
    peak_bytes: usize,
}

/// Checks the budget shape, the two lattices, the pairing and the input
/// attributes, then computes the closed-form counts.
fn admit(
    source: &FaceSeamBandSide,
    neighbor: &FaceSeamBandSide,
    band_width: u32,
    limits: FaceSeamNormalBandLimits,
) -> Result<Admission, FaceSeamNormalBandError> {
    check_limits(&limits)?;
    if band_width > FACE_SEAM_NORMAL_BAND_MAX_WIDTH {
        return Err(FaceSeamNormalBandError::BandWidthOutOfRange);
    }
    if band_width > limits.max_band_width {
        return Err(FaceSeamNormalBandError::BandWidthExceedsLimit);
    }
    if source.segments != neighbor.segments {
        return Err(FaceSeamNormalBandError::LatticeMismatch);
    }
    if face_seam_neighbor(source.edge).face_edge() != neighbor.edge {
        return Err(FaceSeamNormalBandError::FaceEdgeMismatch);
    }
    if source.rings < band_width || neighbor.rings < band_width {
        return Err(FaceSeamNormalBandError::BandWidthNotCovered);
    }
    for vertex in source.samples.iter().chain(neighbor.samples.iter()) {
        check_attribute(vertex, &limits)?;
    }

    let segments = source.segments;
    let stride = stride_of(segments)?;
    let source_len = source.samples.len();
    let neighbor_len = neighbor.samples.len();
    let smoothed = (band_width as usize)
        .checked_mul(stride)
        .and_then(|band| band.checked_mul(2))
        .ok_or(FaceSeamNormalBandError::SizeOverflow)?;
    let untouched = (source.rings - band_width) as usize * stride
        + (neighbor.rings - band_width) as usize * stride;
    let band_edges = (segments as usize)
        .checked_mul(band_width as usize + 1)
        .and_then(|count| count.checked_mul(2))
        .ok_or(FaceSeamNormalBandError::SizeOverflow)?;
    if source_len > limits.max_vertices || neighbor_len > limits.max_vertices {
        return Err(FaceSeamNormalBandError::VertexLimit);
    }
    if band_edges > limits.max_edges {
        return Err(FaceSeamNormalBandError::EdgeLimit);
    }
    // Eight units per sample: the unit-length check, the two blend inputs, the
    // blend, the normalisation and the write, over both passes.
    let work_units = source_len
        .checked_add(neighbor_len)
        .and_then(|samples| samples.checked_mul(8))
        .ok_or(FaceSeamNormalBandError::SizeOverflow)?;
    if work_units > limits.max_work_units {
        return Err(FaceSeamNormalBandError::WorkLimit);
    }
    // The weld's own peak (56 bytes per pooled sample with equal lattices), the
    // two seam rows it consumes (48 bytes per sample), and the two output blocks
    // (24 bytes per sample). All three are counted as if they coexisted.
    let peak_bytes = stride
        .checked_mul(56 + 48)
        .and_then(|bytes| {
            source_len
                .checked_add(neighbor_len)
                .and_then(|samples| samples.checked_mul(24))
                .and_then(|out| bytes.checked_add(out))
        })
        .ok_or(FaceSeamNormalBandError::SizeOverflow)?;
    if peak_bytes > limits.max_bytes {
        return Err(FaceSeamNormalBandError::ByteLimit);
    }
    Ok(Admission {
        segments,
        stride,
        source_len,
        neighbor_len,
        smoothed,
        untouched,
        band_edges,
        work_units,
        peak_bytes,
    })
}

/// Rejects an unusable budget.
fn check_limits(limits: &FaceSeamNormalBandLimits) -> Result<(), FaceSeamNormalBandError> {
    if !limits.max_abs_coordinate.is_finite() || limits.max_abs_coordinate <= 0.0 {
        return Err(FaceSeamNormalBandError::LimitsInvalid);
    }
    if !limits.max_seam_gap.is_finite() || limits.max_seam_gap < 0.0 {
        return Err(FaceSeamNormalBandError::LimitsInvalid);
    }
    if !limits.max_normal_length_error.is_finite()
        || limits.max_normal_length_error < 0.0
        || limits.max_normal_length_error >= 1.0
    {
        return Err(FaceSeamNormalBandError::LimitsInvalid);
    }
    Ok(())
}

/// Checks one sample's attributes against the numeric budgets.
fn check_attribute(
    vertex: &FaceSeamBandVertex,
    limits: &FaceSeamNormalBandLimits,
) -> Result<(), FaceSeamNormalBandError> {
    if !vertex.position.iter().all(|value| value.is_finite())
        || !vertex.normal.iter().all(|value| value.is_finite())
    {
        return Err(FaceSeamNormalBandError::NonFiniteVertex);
    }
    for coordinate in vertex.position {
        if coordinate.abs() > limits.max_abs_coordinate {
            return Err(FaceSeamNormalBandError::CoordinateRange);
        }
    }
    let length = length3(vertex.normal);
    if !length.is_finite() || (length - 1.0).abs() > limits.max_normal_length_error {
        return Err(FaceSeamNormalBandError::NormalNotUnit);
    }
    Ok(())
}

/// The normal of one canonical slot: pinned on the seam, blended inside the
/// band, verbatim outside it.
fn read_normal(
    side: &FaceSeamBandSide,
    ring: u32,
    along: u32,
    band_width: u32,
    welded: &[u32],
    pool_normals: &[[f32; 3]],
) -> Result<[f32; 3], FaceSeamNormalBandError> {
    let sample = side
        .sample(ring, along)
        .ok_or(FaceSeamNormalBandError::BandIncomplete)?;
    if ring > band_width {
        return Ok(sample.normal);
    }
    let pooled = *welded
        .get(along as usize)
        .ok_or(FaceSeamNormalBandError::BandIncomplete)?;
    let seam = *pool_normals
        .get(pooled as usize)
        .ok_or(FaceSeamNormalBandError::BandIncomplete)?;
    if ring == 0 {
        return Ok(seam);
    }
    blend(unit(sample.normal)?, seam, band_width, ring)
}

/// The integer-weighted blend of one in-band normal toward the seam normal.
///
/// `band_width >= 1` and `1 <= ring <= band_width` are guaranteed by the caller
/// (`read_normal` checks `ring > band_width` first), which is what keeps
/// `denominator - ring` in `0..denominator` and the `u32` arithmetic total.
fn blend(
    own: [f32; 3],
    seam: [f32; 3],
    band_width: u32,
    ring: u32,
) -> Result<[f32; 3], FaceSeamNormalBandError> {
    let denominator = band_width + 1;
    let numerator = denominator.saturating_sub(ring);
    let keep = denominator.saturating_sub(numerator) as f32;
    let take = numerator as f32;
    let scale = denominator as f32;
    let mixed = [
        own[0] * keep + seam[0] * take,
        own[1] * keep + seam[1] * take,
        own[2] * keep + seam[2] * take,
    ];
    // Dividing by the denominator keeps the formula literal in the docs; it is a
    // positive scale, so the normalisation of the next step is unaffected by it.
    unit([mixed[0] / scale, mixed[1] / scale, mixed[2] / scale])
}

/// The two output blocks of one pass, as they sit in the caller's buffers.
struct Written<'a> {
    /// The source side's normals.
    source: &'a [[f32; 3]],
    /// The neighbor side's normals.
    neighbor: &'a [[f32; 3]],
    /// Where the source block starts.
    source_base: usize,
    /// Where the neighbor block starts.
    neighbor_base: usize,
}

/// The largest cross-seam normal angle at lattice distance 1, before and after.
///
/// Lattice distance 1 is where the shipped single-ring rule leaves the hard edge,
/// so it is the honest place to measure the band's effect. A side with a single
/// ring has no distance-1 sample and reports zero for both.
fn measure_first_ring(
    source: &FaceSeamBandSide,
    neighbor: &FaceSeamBandSide,
    pairing: &FaceSeamNeighbor,
    segments: u32,
    written: Written<'_>,
) -> Result<(f32, f32), FaceSeamNormalBandError> {
    if source.rings == 0 || neighbor.rings == 0 {
        return Ok((0.0, 0.0));
    }
    let stride = stride_of(segments)?;
    let mut before = 0.0f32;
    let mut after = 0.0f32;
    for along in 0..=segments {
        let paired = pairing.map_lattice(along, segments, segments)?;
        let near = unit(
            source
                .sample(1, along)
                .ok_or(FaceSeamNormalBandError::BandIncomplete)?
                .normal,
        )?;
        let far = unit(
            neighbor
                .sample(1, paired)
                .ok_or(FaceSeamNormalBandError::BandIncomplete)?
                .normal,
        )?;
        before = before.max(angle_between(near, far));
        let near_out = *written
            .source
            .get(written.source_base + stride + along as usize)
            .ok_or(FaceSeamNormalBandError::BandIncomplete)?;
        let far_out = *written
            .neighbor
            .get(written.neighbor_base + stride + paired as usize)
            .ok_or(FaceSeamNormalBandError::BandIncomplete)?;
        after = after.max(angle_between(near_out, far_out));
    }
    Ok((before, after))
}

/// The budgets handed to the reused weld.
///
/// Everything the caller budgeted is passed through unchanged; the two fields
/// the band owns are fixed: the seam-normal cosine threshold is
/// [`FACE_SEAM_NORMAL_BAND_MIN_SEAM_COS`] because the band exists for disagreeing
/// normals, and no triangle is ever emitted.
fn weld_limits(limits: FaceSeamNormalBandLimits) -> FaceSeamLimits {
    FaceSeamLimits {
        max_vertices: limits.max_vertices,
        max_triangles: 0,
        max_work_units: limits.max_work_units,
        max_bytes: limits.max_bytes,
        max_abs_coordinate: limits.max_abs_coordinate,
        max_seam_gap: limits.max_seam_gap,
        min_normal_cos: FACE_SEAM_NORMAL_BAND_MIN_SEAM_COS,
    }
}

/// Checks that a side's lattice is a power of two the shipped parameter format
/// can represent.
fn check_segments(segments: u32) -> Result<(), FaceSeamNormalBandError> {
    if segments == 0 || !segments.is_power_of_two() {
        return Err(FaceSeamNormalBandError::LatticeNotPowerOfTwo);
    }
    if segments > 1u32 << FACE_SEAM_MAX_LOD {
        return Err(FaceSeamNormalBandError::LatticeOutOfRange);
    }
    Ok(())
}

/// Checks that one lattice coordinate lies on the side's lattice.
fn check_lattice(segments: u32, lattice: [u32; 2]) -> Result<(), FaceSeamNormalBandError> {
    if lattice[0] > segments || lattice[1] > segments {
        return Err(FaceSeamNormalBandError::LatticeOutOfRange);
    }
    Ok(())
}

/// Checks that a sample has finite coordinates.
fn check_finite(vertex: &FaceSeamBandVertex) -> Result<(), FaceSeamNormalBandError> {
    if vertex.position.iter().all(|value| value.is_finite())
        && vertex.normal.iter().all(|value| value.is_finite())
    {
        Ok(())
    } else {
        Err(FaceSeamNormalBandError::NonFiniteVertex)
    }
}

/// `segments + 1` samples per ring.
fn stride_of(segments: u32) -> Result<usize, FaceSeamNormalBandError> {
    (segments as usize)
        .checked_add(1)
        .ok_or(FaceSeamNormalBandError::SizeOverflow)
}

/// Splits a lattice coordinate into `(along, constant)` for an edge's axis.
///
/// The edge's `axis()` names the coordinate that *varies* along the seam, which
/// is the same convention [`FaceEdge::param`] uses; the other coordinate is the
/// ring distance's constant.
const fn split(axis: FaceAxis, lattice: [u32; 2]) -> (u32, u32) {
    match axis {
        FaceAxis::U => (lattice[0], lattice[1]),
        FaceAxis::V => (lattice[1], lattice[0]),
    }
}

/// A sample's lattice distance from the seam edge.
fn ring_of(edge: FaceEdge, segments: u32, lattice: [u32; 2]) -> u32 {
    let (_, constant) = split(edge.axis(), lattice);
    constant.abs_diff(edge.constant_index(segments))
}

/// A sample's along-seam lattice index.
fn along_of(edge: FaceEdge, lattice: [u32; 2]) -> u32 {
    split(edge.axis(), lattice).0
}

/// The canonical slot of a sample, `ring * (segments + 1) + along`.
///
/// Saturating at the top only for defence in depth: [`FaceSeamBandSide::new`]
/// validates every coordinate before the first call, and the dense-cover check
/// re-derives the same key afterwards, so an out-of-range coordinate is refused
/// rather than silently slotted.
fn key_of(edge: FaceEdge, segments: u32, lattice: [u32; 2]) -> u64 {
    let ring = ring_of(edge, segments, lattice) as u64;
    let along = along_of(edge, lattice) as u64;
    ring.saturating_mul(segments as u64 + 1)
        .saturating_add(along)
}

/// The Euclidean length of a vector.
fn length3(vector: [f32; 3]) -> f32 {
    libm::sqrtf(dot3(vector, vector))
}

/// The dot product of two vectors.
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The unit vector along `vector`.
fn unit(vector: [f32; 3]) -> Result<[f32; 3], FaceSeamNormalBandError> {
    let length = length3(vector);
    if !length.is_finite() || length <= 0.0 {
        return Err(FaceSeamNormalBandError::BandNormalDegenerate);
    }
    Ok([vector[0] / length, vector[1] / length, vector[2] / length])
}

/// The angle between two unit vectors, in radians.
fn angle_between(a: [f32; 3], b: [f32; 3]) -> f32 {
    libm::acosf(dot3(a, b).clamp(-1.0, 1.0))
}
