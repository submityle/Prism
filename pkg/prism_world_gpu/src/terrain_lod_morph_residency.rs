//! Residency for terrain LOD morph target buffers.
//!
//! [`TerrainLodMorphBatch`] stages one transition band and
//! [`crate::GpuTerrainLodMorph`] owns the fixed-capacity target of one such
//! band, but a terrain frame draws many bands and each one has to stay resident
//! across frames. This module is the missing piece between the two: a cache of
//! morphed targets keyed by the seam band that produced them, plus the host
//! accounting that decides whether a request is admitted at all.
//!
//! ## Key
//!
//! A transition band belongs to the *face owner*: the block whose face carries
//! the dual-contoured sheet, with the LOD ladder running towards the neighbour
//! across one of its four edges. The key is therefore `(owner, edge)` and never
//! the LOD pair or the ladder weight. Those are content: a neighbour that
//! changes LOD keeps the same key and forces an explicit rebuild through
//! [`TerrainLodMorphChange::Rebuilt`], so a LOD change can neither leak a second
//! resident entry nor silently keep a stale band at a stale weight.
//!
//! The neighbour identity is not stored because it is derived:
//! [`TerrainLodMorphBandKey::neighbor`] is the same-LOD neighbour and
//! [`TerrainLodMorphBandKey::coarser_neighbor`] is the coarser one, both a pure
//! function of the key. A key is stable for as long as its owner tile exists; an
//! owner that splits or merges is a genuinely different band, because its face
//! geometry changes with the tile.
//!
//! ## Rebuild rule
//!
//! `insert` and `upload_band` compare the staged band against the resident copy
//! in this order:
//!
//! 1. [`TerrainLodMorphRebuildReason::TemplateChanged`] — the caller's template
//!    version moved, so the bake itself is different.
//! 2. [`TerrainLodMorphRebuildReason::ShapeChanged`] — a different vertex count,
//!    which is the only rebuild that reallocates. It outranks the ladder because
//!    the buffers are sized by the count, so a request that moves both must
//!    reallocate.
//! 3. [`TerrainLodMorphRebuildReason::LadderChanged`] — same key and shape,
//!    different `level`/`delta`, so every weight moves.
//! 4. [`TerrainLodMorphRebuildReason::GeometryChanged`] — same shape and ladder,
//!    different vertex bytes.
//!
//! Otherwise the request is [`TerrainLodMorphChange::Unchanged`]: no upload, no
//! allocation, no generation bump, no byte growth. Rebuilding in place is
//! incremental by construction — only the rebuilt band is re-uploaded — and
//! idempotent, because the GPU content is a pure function of the staged bytes:
//! evicting a band and inserting the identical input again reproduces the same
//! records bit for bit.
//!
//! ## Fail-closed admission
//!
//! A band owns three buffers (vertices, records, dispatch uniform), so its
//! footprint is `vertices * 64 + vertices * 16 + 16` bytes. Every limit — the
//! resident band count, one band's vertices and bytes, and the resident totals —
//! is checked with checked arithmetic in [`TerrainLodMorphResidency::plan`],
//! before anything is allocated, uploaded or acknowledged. A rejected request
//! leaves the resident set, the byte counters and the generation untouched, and
//! the two-phase `plan`/`commit` split means the GPU cache first admits a plan,
//! then allocates, then commits the accounting, so an allocation failure cannot
//! leave accounting that claims storage which does not exist.

use core::fmt;
use std::collections::HashMap;

use bytemuck::{bytes_of, cast_slice};
use prism_world_terrain::{TileEdge, TileKey};

use crate::gpu::GpuContext;
use crate::terrain_lod_morph::{
    MorphLadderWeight, TerrainLodMorphBatch, TerrainLodMorphError, TerrainLodMorphVertex,
    TERRAIN_LOD_MORPH_PARAMS_BYTES, TERRAIN_LOD_MORPH_RECORD_BYTES, TERRAIN_LOD_MORPH_VERTEX_BYTES,
    TERRAIN_LOD_MORPH_WGSL, TERRAIN_LOD_MORPH_WORKGROUP,
};

/// Stable identity of one resident morph band.
///
/// The identity is the face owner plus the edge it morphs across, which is
/// exactly how the CPU ladder names a band; see the module documentation for why
/// the LOD pair is content and not identity.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct TerrainLodMorphBandKey {
    owner: TileKey,
    edge: TileEdge,
}

impl TerrainLodMorphBandKey {
    /// Builds the key of the band `owner` draws across `edge`.
    #[must_use]
    pub const fn new(owner: TileKey, edge: TileEdge) -> Self {
        Self { owner, edge }
    }

    /// The face owner of the band.
    #[must_use]
    pub const fn owner(self) -> TileKey {
        self.owner
    }

    /// The edge of the owner face the band straddles.
    #[must_use]
    pub const fn edge(self) -> TileEdge {
        self.edge
    }

    /// The same-LOD neighbour across [`Self::edge`], derived from the key.
    #[must_use]
    pub fn neighbor(self) -> TileKey {
        self.owner.neighbor(self.edge)
    }

    /// The coarser neighbour across [`Self::edge`], when the owner is the finer
    /// side of the seam.
    #[must_use]
    pub fn coarser_neighbor(self) -> Option<TileKey> {
        self.owner.coarser_neighbor(self.edge)
    }

    /// Dense rank of [`Self::edge`], so iteration order is deterministic even
    /// though `TileEdge` itself has no `Ord`.
    #[must_use]
    pub const fn edge_rank(self) -> u8 {
        match self.edge {
            TileEdge::West => 0,
            TileEdge::East => 1,
            TileEdge::South => 2,
            TileEdge::North => 3,
        }
    }
}

/// Byte footprint of one morphed band: vertices, records and dispatch uniform.
fn band_bytes(vertices: usize) -> Option<u64> {
    let vertices = u64::try_from(vertices).ok()?;
    vertices
        .checked_mul(TERRAIN_LOD_MORPH_VERTEX_BYTES)?
        .checked_add(vertices.checked_mul(TERRAIN_LOD_MORPH_RECORD_BYTES)?)?
        .checked_add(TERRAIN_LOD_MORPH_PARAMS_BYTES)
}

/// Admission limits of one resident set.
///
/// Every field is a hard limit: a request that needs more is rejected with a
/// typed error before the resident set changes. The per-band limits are the
/// "single tile" bounds; the totals bound the whole cache.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TerrainLodMorphResidencyBudget {
    /// Maximum number of resident bands.
    pub max_bands: usize,
    /// Maximum vertices in one band.
    pub max_band_vertices: usize,
    /// Maximum bytes one band may own.
    pub max_band_bytes: u64,
    /// Maximum vertices resident across every band.
    pub max_vertices: usize,
    /// Maximum bytes resident across every band.
    pub max_bytes: u64,
}

impl TerrainLodMorphResidencyBudget {
    /// Budget admitting `max_bands` bands of at most `max_vertices` vertices
    /// each, with both totals sized to the same vertex ceiling.
    #[must_use]
    pub const fn for_vertices(max_vertices: usize, max_bands: usize) -> Self {
        let bytes = (max_vertices as u64)
            .saturating_mul(TERRAIN_LOD_MORPH_VERTEX_BYTES + TERRAIN_LOD_MORPH_RECORD_BYTES)
            .saturating_add(TERRAIN_LOD_MORPH_PARAMS_BYTES);
        Self {
            max_bands,
            max_band_vertices: max_vertices,
            max_band_bytes: bytes,
            max_vertices,
            max_bytes: bytes,
        }
    }
}

/// Why a resident band had to be rebuilt.
///
/// The variants are declared in the order the comparison applies, so a request
/// that changes both the template and the ladder reports `TemplateChanged`, and
/// one that changes both the shape and the ladder reports `ShapeChanged`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TerrainLodMorphRebuildReason {
    /// The caller's template version changed.
    TemplateChanged,
    /// A different vertex count; the only rebuild that reallocates.
    ShapeChanged,
    /// Same key, different ladder `level`/`delta`.
    LadderChanged,
    /// Same shape and ladder, different vertex bytes.
    GeometryChanged,
}

/// What one admission did to the resident set.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TerrainLodMorphChange {
    /// The key was absent and is now resident.
    Inserted,
    /// The resident content already matched byte for byte; nothing moved.
    Unchanged,
    /// The key was resident with different content and was rebuilt in place.
    Rebuilt(TerrainLodMorphRebuildReason),
}

impl TerrainLodMorphChange {
    /// Returns whether the resident set changed at all.
    #[must_use]
    pub const fn is_changed(self) -> bool {
        !matches!(self, Self::Unchanged)
    }

    /// Returns whether the band's GPU storage has to be (re)allocated.
    #[must_use]
    pub const fn needs_allocation(self) -> bool {
        match self {
            Self::Inserted => true,
            Self::Unchanged => false,
            Self::Rebuilt(reason) => matches!(reason, TerrainLodMorphRebuildReason::ShapeChanged),
        }
    }
}

/// A residency request that passed every check and is ready to commit.
///
/// A plan is pure: building it validates the staged band and admits it against
/// the budget without touching the resident set, so a caller can allocate its
/// device storage in between and drop the plan if that allocation fails. Plans
/// are single-use and must be committed before the next `plan` call on the same
/// residency, which is what [`TerrainLodMorphResidency::commit`] re-checks.
#[derive(Clone, Debug)]
pub struct TerrainLodMorphPlan {
    key: TerrainLodMorphBandKey,
    template_version: u32,
    change: TerrainLodMorphChange,
    weight: MorphLadderWeight,
    vertices: Box<[TerrainLodMorphVertex]>,
    bytes: u64,
}

impl TerrainLodMorphPlan {
    /// The band this plan places.
    #[must_use]
    pub const fn key(&self) -> TerrainLodMorphBandKey {
        self.key
    }

    /// The template version the plan was admitted with.
    #[must_use]
    pub const fn template_version(&self) -> u32 {
        self.template_version
    }

    /// What committing this plan would do to the resident set.
    #[must_use]
    pub const fn change(&self) -> TerrainLodMorphChange {
        self.change
    }

    /// The ladder weight every vertex of the band carries.
    #[must_use]
    pub const fn weight(&self) -> MorphLadderWeight {
        self.weight
    }

    /// Vertices the band will hold.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    /// Bytes the band will own.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }
}

/// Borrowed view of one resident band in the host mirror.
#[derive(Clone, Copy, Debug)]
pub struct TerrainLodMorphResidentBand<'a> {
    key: TerrainLodMorphBandKey,
    weight: MorphLadderWeight,
    template_version: u32,
    vertices: &'a [TerrainLodMorphVertex],
    bytes: u64,
}

impl<'a> TerrainLodMorphResidentBand<'a> {
    /// The band key.
    #[must_use]
    pub const fn key(&self) -> TerrainLodMorphBandKey {
        self.key
    }

    /// The ladder weight the band was baked at.
    #[must_use]
    pub const fn weight(&self) -> MorphLadderWeight {
        self.weight
    }

    /// The template version the band was baked with.
    #[must_use]
    pub const fn template_version(&self) -> u32 {
        self.template_version
    }

    /// The resident vertices, exactly as they were admitted.
    #[must_use]
    pub const fn vertices(&self) -> &'a [TerrainLodMorphVertex] {
        self.vertices
    }

    /// Vertices the band holds.
    #[must_use]
    pub const fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    /// Bytes the band owns.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }
}

/// Accounting of a band that just left the resident set.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TerrainLodMorphReleasedBand {
    /// The band that was released.
    pub key: TerrainLodMorphBandKey,
    /// Vertices it held.
    pub vertices: usize,
    /// Bytes it owned.
    pub bytes: u64,
    /// The ladder weight it was last baked at.
    pub weight: MorphLadderWeight,
    /// The template version it was last baked with.
    pub template_version: u32,
}

/// Typed rejection of a residency request.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TerrainLodMorphResidencyError {
    /// The staged batch holds no vertices, so it describes no band.
    EmptyBand,
    /// The band needs more vertices than [`TerrainLodMorphResidencyBudget::max_band_vertices`].
    BandVertexLimitExceeded {
        /// Vertices requested.
        required: usize,
        /// Admitted vertices per band.
        limit: usize,
    },
    /// The band needs more bytes than [`TerrainLodMorphResidencyBudget::max_band_bytes`].
    BandByteLimitExceeded {
        /// Bytes requested.
        required: u64,
        /// Admitted bytes per band.
        limit: u64,
    },
    /// The resident set would hold more bands than [`TerrainLodMorphResidencyBudget::max_bands`].
    BandLimitExceeded {
        /// Bands required after the request.
        required: usize,
        /// Admitted bands.
        limit: usize,
    },
    /// The resident set would hold more vertices than
    /// [`TerrainLodMorphResidencyBudget::max_vertices`].
    VertexBudgetExceeded {
        /// Vertices required after the request.
        required: usize,
        /// Admitted vertices.
        limit: usize,
    },
    /// The resident set would hold more bytes than [`TerrainLodMorphResidencyBudget::max_bytes`].
    ByteBudgetExceeded {
        /// Bytes required after the request.
        required: u64,
        /// Admitted bytes.
        limit: u64,
    },
    /// A vertex carries a different ladder weight than the band's first vertex.
    BandWeightMismatch {
        /// Index of the offending vertex.
        vertex: usize,
    },
    /// A staged vertex violates the morph ABI contract.
    InvalidVertex {
        /// Index of the offending vertex.
        index: usize,
        /// The contract violation.
        cause: TerrainLodMorphError,
    },
    /// The band is not resident.
    UnknownBand,
    /// An incremental upload requested a different vertex count.
    ShapeChanged {
        /// Vertices the resident band holds.
        resident: usize,
        /// Vertices the upload requested.
        requested: usize,
    },
    /// One band's storage exceeds the device's maximum buffer size.
    DeviceBandLimit {
        /// Bytes one band would own.
        bytes: u64,
        /// The device limit.
        limit: u64,
    },
    /// The readback destination cannot hold the resident records.
    ReadbackTooSmall {
        /// Bytes required.
        required: u64,
        /// Bytes available.
        available: u64,
    },
    /// A byte footprint does not fit a `u64`.
    ArithmeticOverflow,
}

impl fmt::Display for TerrainLodMorphResidencyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyBand => write!(formatter, "morph band holds no vertices"),
            Self::BandVertexLimitExceeded { required, limit } => {
                write!(
                    formatter,
                    "morph band needs {required} vertices, limit {limit}"
                )
            }
            Self::BandByteLimitExceeded { required, limit } => {
                write!(
                    formatter,
                    "morph band needs {required} bytes, limit {limit}"
                )
            }
            Self::BandLimitExceeded { required, limit } => {
                write!(
                    formatter,
                    "morph residency needs {required} bands, limit {limit}"
                )
            }
            Self::VertexBudgetExceeded { required, limit } => {
                write!(
                    formatter,
                    "morph residency needs {required} vertices, limit {limit}"
                )
            }
            Self::ByteBudgetExceeded { required, limit } => {
                write!(
                    formatter,
                    "morph residency needs {required} bytes, limit {limit}"
                )
            }
            Self::BandWeightMismatch { vertex } => {
                write!(
                    formatter,
                    "morph band vertex {vertex} carries a different ladder weight"
                )
            }
            Self::InvalidVertex { index, cause } => {
                write!(formatter, "morph band vertex {index} is invalid: {cause}")
            }
            Self::UnknownBand => write!(formatter, "morph band is not resident"),
            Self::ShapeChanged {
                resident,
                requested,
            } => {
                write!(
                    formatter,
                    "morph upload changed shape: resident {resident} vertices, requested {requested}"
                )
            }
            Self::DeviceBandLimit { bytes, limit } => {
                write!(
                    formatter,
                    "morph band needs {bytes} bytes, device buffer limit {limit}"
                )
            }
            Self::ReadbackTooSmall {
                required,
                available,
            } => {
                write!(
                    formatter,
                    "morph readback needs {required} bytes, destination holds {available}"
                )
            }
            Self::ArithmeticOverflow => write!(formatter, "morph residency byte count overflowed"),
        }
    }
}

impl std::error::Error for TerrainLodMorphResidencyError {}

/// Host accounting of resident morph bands, without device storage.
///
/// The type owns the admitted vertices, so it is the exact identity a GPU cache
/// mirrors: two admittances are the same resident content if and only if the
/// vertex slices compare equal. It is usable on its own for tests and for a path
/// that streams bands before a device exists.
#[derive(Debug)]
pub struct TerrainLodMorphResidency {
    budget: TerrainLodMorphResidencyBudget,
    bands: HashMap<TerrainLodMorphBandKey, ResidentBand>,
    generation: u64,
    resident_vertices: usize,
    resident_bytes: u64,
}

impl TerrainLodMorphResidency {
    /// Creates an empty resident set under `budget`.
    #[must_use]
    pub fn new(budget: TerrainLodMorphResidencyBudget) -> Self {
        Self {
            budget,
            bands: HashMap::new(),
            generation: 0,
            resident_vertices: 0,
            resident_bytes: 0,
        }
    }

    /// The admission limits of this set.
    #[must_use]
    pub const fn budget(&self) -> TerrainLodMorphResidencyBudget {
        self.budget
    }

    /// Monotonic counter of real content changes; `0` means empty and never
    /// changed, and it only moves when a band's content, membership or shape
    /// actually changes.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Number of resident bands.
    #[must_use]
    pub fn band_count(&self) -> usize {
        self.bands.len()
    }

    /// Whether no band is resident.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bands.is_empty()
    }

    /// Vertices resident across every band.
    #[must_use]
    pub const fn resident_vertices(&self) -> usize {
        self.resident_vertices
    }

    /// Bytes resident across every band.
    #[must_use]
    pub const fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    /// Whether `key` is resident.
    #[must_use]
    pub fn contains(&self, key: TerrainLodMorphBandKey) -> bool {
        self.bands.contains_key(&key)
    }

    /// Borrowed view of the resident band at `key`.
    #[must_use]
    pub fn band(&self, key: TerrainLodMorphBandKey) -> Option<TerrainLodMorphResidentBand<'_>> {
        self.bands.get(&key).map(|band| band.view(key))
    }

    /// Every resident band, ordered by owner and then [`TerrainLodMorphBandKey::edge_rank`].
    #[must_use]
    pub fn bands(&self) -> Vec<TerrainLodMorphResidentBand<'_>> {
        let mut views: Vec<_> = self
            .bands
            .iter()
            .map(|(key, band)| band.view(*key))
            .collect();
        views.sort_by_key(|view| (view.key().owner(), view.key().edge_rank()));
        views
    }

    /// Validates and admits a band without changing the resident set.
    ///
    /// # Errors
    ///
    /// [`TerrainLodMorphResidencyError::EmptyBand`],
    /// [`TerrainLodMorphResidencyError::InvalidVertex`] and
    /// [`TerrainLodMorphResidencyError::BandWeightMismatch`] when the staged
    /// batch is not one lattice band, the budget variants when the resulting
    /// resident set would exceed a limit, and
    /// [`TerrainLodMorphResidencyError::ArithmeticOverflow`] when the footprint
    /// does not fit a `u64`.
    pub fn plan(
        &self,
        key: TerrainLodMorphBandKey,
        template_version: u32,
        batch: &TerrainLodMorphBatch,
    ) -> Result<TerrainLodMorphPlan, TerrainLodMorphResidencyError> {
        let staged = stage_band(batch)?;
        let change = match self.bands.get(&key) {
            Some(band) => band.classify(template_version, &staged),
            None => TerrainLodMorphChange::Inserted,
        };
        if change.is_changed() {
            self.admit(key, staged.vertices.len(), staged.bytes)?;
        }
        Ok(TerrainLodMorphPlan {
            key,
            template_version,
            change,
            weight: staged.weight,
            vertices: staged.vertices.into(),
            bytes: staged.bytes,
        })
    }

    /// Validates and admits an in-place content update of a resident band.
    ///
    /// The vertex count must not change; a different shape is a rebuild, which
    /// [`Self::plan`] admits and [`TerrainLodMorphChange::needs_allocation`]
    /// marks for reallocation.
    ///
    /// # Errors
    ///
    /// [`TerrainLodMorphResidencyError::UnknownBand`] when `key` is absent and
    /// [`TerrainLodMorphResidencyError::ShapeChanged`] when the staged band has a
    /// different vertex count, plus the staged-band errors of [`Self::plan`].
    pub fn plan_upload(
        &self,
        key: TerrainLodMorphBandKey,
        template_version: u32,
        batch: &TerrainLodMorphBatch,
    ) -> Result<TerrainLodMorphPlan, TerrainLodMorphResidencyError> {
        let staged = stage_band(batch)?;
        let Some(band) = self.bands.get(&key) else {
            return Err(TerrainLodMorphResidencyError::UnknownBand);
        };
        if band.vertices.len() != staged.vertices.len() {
            return Err(TerrainLodMorphResidencyError::ShapeChanged {
                resident: band.vertices.len(),
                requested: staged.vertices.len(),
            });
        }
        let change = band.classify(template_version, &staged);
        Ok(TerrainLodMorphPlan {
            key,
            template_version,
            change,
            weight: staged.weight,
            vertices: staged.vertices.into(),
            bytes: staged.bytes,
        })
    }

    /// Applies an admitted plan to the resident set.
    ///
    /// The admission is re-checked against the current state, so a plan built
    /// before an intervening commit is rejected instead of corrupting the
    /// accounting. An [`TerrainLodMorphChange::Unchanged`] plan changes nothing,
    /// not even the generation.
    ///
    /// # Errors
    ///
    /// The same budget variants as [`Self::plan`].
    pub fn commit(
        &mut self,
        plan: TerrainLodMorphPlan,
    ) -> Result<TerrainLodMorphChange, TerrainLodMorphResidencyError> {
        if !plan.change.is_changed() {
            return Ok(TerrainLodMorphChange::Unchanged);
        }
        let band = ResidentBand {
            weight: plan.weight,
            template_version: plan.template_version,
            vertices: plan.vertices,
            bytes: plan.bytes,
        };
        let required = self.admit(plan.key, band.vertices.len(), band.bytes)?;
        self.resident_vertices = required.vertices;
        self.resident_bytes = required.bytes;
        self.bands.insert(plan.key, band);
        self.generation = self.generation.saturating_add(1);
        Ok(plan.change)
    }

    /// Validates, admits and commits a band in one call.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::plan`] and [`Self::commit`].
    pub fn insert(
        &mut self,
        key: TerrainLodMorphBandKey,
        template_version: u32,
        batch: &TerrainLodMorphBatch,
    ) -> Result<TerrainLodMorphChange, TerrainLodMorphResidencyError> {
        let plan = self.plan(key, template_version, batch)?;
        self.commit(plan)
    }

    /// Validates, admits and commits an in-place content update in one call.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::plan_upload`].
    pub fn upload_band(
        &mut self,
        key: TerrainLodMorphBandKey,
        template_version: u32,
        batch: &TerrainLodMorphBatch,
    ) -> Result<TerrainLodMorphChange, TerrainLodMorphResidencyError> {
        let plan = self.plan_upload(key, template_version, batch)?;
        self.commit(plan)
    }

    /// Releases a resident band, returning its accounting when it existed.
    #[must_use = "a missing band changes nothing, so the released accounting is the only result"]
    pub fn remove(&mut self, key: TerrainLodMorphBandKey) -> Option<TerrainLodMorphReleasedBand> {
        let band = self.bands.remove(&key)?;
        self.resident_vertices = self.resident_vertices.saturating_sub(band.vertices.len());
        self.resident_bytes = self.resident_bytes.saturating_sub(band.bytes);
        self.generation = self.generation.saturating_add(1);
        Some(TerrainLodMorphReleasedBand {
            key,
            vertices: band.vertices.len(),
            bytes: band.bytes,
            weight: band.weight,
            template_version: band.template_version,
        })
    }

    /// Releases every resident band.
    pub fn clear(&mut self) {
        if self.bands.is_empty() {
            return;
        }
        self.bands.clear();
        self.resident_vertices = 0;
        self.resident_bytes = 0;
        self.generation = self.generation.saturating_add(1);
    }

    /// Resident totals after replacing `key` with `vertices`/`bytes`.
    fn requirements(
        &self,
        key: TerrainLodMorphBandKey,
        vertices: usize,
        bytes: u64,
    ) -> Result<Requirements, TerrainLodMorphResidencyError> {
        let (old_vertices, old_bytes) = match self.bands.get(&key) {
            Some(band) => (band.vertices.len(), band.bytes),
            None => (0, 0),
        };
        let bands = self
            .bands
            .len()
            .checked_add(usize::from(!self.bands.contains_key(&key)))
            .ok_or(TerrainLodMorphResidencyError::ArithmeticOverflow)?;
        let vertices = self
            .resident_vertices
            .checked_sub(old_vertices)
            .and_then(|total| total.checked_add(vertices))
            .ok_or(TerrainLodMorphResidencyError::ArithmeticOverflow)?;
        let bytes = self
            .resident_bytes
            .checked_sub(old_bytes)
            .and_then(|total| total.checked_add(bytes))
            .ok_or(TerrainLodMorphResidencyError::ArithmeticOverflow)?;
        Ok(Requirements {
            bands,
            vertices,
            bytes,
        })
    }

    /// Admits replacing `key` with a band of `vertices`/`bytes`.
    fn admit(
        &self,
        key: TerrainLodMorphBandKey,
        vertices: usize,
        bytes: u64,
    ) -> Result<Requirements, TerrainLodMorphResidencyError> {
        if vertices > self.budget.max_band_vertices {
            return Err(TerrainLodMorphResidencyError::BandVertexLimitExceeded {
                required: vertices,
                limit: self.budget.max_band_vertices,
            });
        }
        if bytes > self.budget.max_band_bytes {
            return Err(TerrainLodMorphResidencyError::BandByteLimitExceeded {
                required: bytes,
                limit: self.budget.max_band_bytes,
            });
        }
        let required = self.requirements(key, vertices, bytes)?;
        if required.bands > self.budget.max_bands {
            return Err(TerrainLodMorphResidencyError::BandLimitExceeded {
                required: required.bands,
                limit: self.budget.max_bands,
            });
        }
        if required.vertices > self.budget.max_vertices {
            return Err(TerrainLodMorphResidencyError::VertexBudgetExceeded {
                required: required.vertices,
                limit: self.budget.max_vertices,
            });
        }
        if required.bytes > self.budget.max_bytes {
            return Err(TerrainLodMorphResidencyError::ByteBudgetExceeded {
                required: required.bytes,
                limit: self.budget.max_bytes,
            });
        }
        Ok(required)
    }
}

/// Resident totals a request would produce.
struct Requirements {
    bands: usize,
    vertices: usize,
    bytes: u64,
}

/// One admitted band in the host mirror.
#[derive(Debug)]
struct ResidentBand {
    weight: MorphLadderWeight,
    template_version: u32,
    vertices: Box<[TerrainLodMorphVertex]>,
    bytes: u64,
}

impl ResidentBand {
    fn view(&self, key: TerrainLodMorphBandKey) -> TerrainLodMorphResidentBand<'_> {
        TerrainLodMorphResidentBand {
            key,
            weight: self.weight,
            template_version: self.template_version,
            vertices: &self.vertices,
            bytes: self.bytes,
        }
    }

    /// Classifies a staged band against this resident copy, in the documented
    /// rebuild order.
    fn classify(&self, template_version: u32, staged: &StagedBand<'_>) -> TerrainLodMorphChange {
        use TerrainLodMorphChange::{Rebuilt, Unchanged};
        use TerrainLodMorphRebuildReason::{
            GeometryChanged, LadderChanged, ShapeChanged, TemplateChanged,
        };
        if self.template_version != template_version {
            return Rebuilt(TemplateChanged);
        }
        if self.vertices.len() != staged.vertices.len() {
            return Rebuilt(ShapeChanged);
        }
        if self.weight != staged.weight {
            return Rebuilt(LadderChanged);
        }
        if *self.vertices != *staged.vertices {
            return Rebuilt(GeometryChanged);
        }
        Unchanged
    }
}

/// One staged band that passed the ABI checks.
struct StagedBand<'a> {
    weight: MorphLadderWeight,
    vertices: &'a [TerrainLodMorphVertex],
    bytes: u64,
}

/// Validates that `batch` is exactly one lattice band and measures it.
fn stage_band(
    batch: &TerrainLodMorphBatch,
) -> Result<StagedBand<'_>, TerrainLodMorphResidencyError> {
    let vertices = batch.vertices();
    let Some(first) = vertices.first() else {
        return Err(TerrainLodMorphResidencyError::EmptyBand);
    };
    let weight = first
        .validate()
        .map_err(|cause| TerrainLodMorphResidencyError::InvalidVertex { index: 0, cause })?;
    for (index, vertex) in vertices.iter().enumerate().skip(1) {
        let vertex_weight = vertex
            .validate()
            .map_err(|cause| TerrainLodMorphResidencyError::InvalidVertex { index, cause })?;
        if vertex_weight != weight {
            return Err(TerrainLodMorphResidencyError::BandWeightMismatch { vertex: index });
        }
    }
    let bytes =
        band_bytes(vertices.len()).ok_or(TerrainLodMorphResidencyError::ArithmeticOverflow)?;
    Ok(StagedBand {
        weight,
        vertices,
        bytes,
    })
}

/// One resident band on the device.
struct GpuBand {
    vertices: wgpu::Buffer,
    records: wgpu::Buffer,
    params: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    vertex_count: u32,
    bytes: u64,
}

/// Borrowed view of one resident GPU band.
#[derive(Clone, Copy, Debug)]
pub struct TerrainLodMorphGpuBand<'a> {
    key: TerrainLodMorphBandKey,
    weight: MorphLadderWeight,
    template_version: u32,
    vertex_count: u32,
    bytes: u64,
    vertices: &'a wgpu::Buffer,
    records: &'a wgpu::Buffer,
    params: &'a wgpu::Buffer,
}

impl<'a> TerrainLodMorphGpuBand<'a> {
    /// The band key.
    #[must_use]
    pub const fn key(&self) -> TerrainLodMorphBandKey {
        self.key
    }

    /// The ladder weight the band targets.
    #[must_use]
    pub const fn weight(&self) -> MorphLadderWeight {
        self.weight
    }

    /// The template version the band was baked with.
    #[must_use]
    pub const fn template_version(&self) -> u32 {
        self.template_version
    }

    /// Vertices the band holds.
    #[must_use]
    pub const fn vertex_count(&self) -> u32 {
        self.vertex_count
    }

    /// Bytes the band owns.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Bytes of morph records the band can be read back into.
    #[must_use]
    pub fn record_bytes(&self) -> u64 {
        u64::from(self.vertex_count) * TERRAIN_LOD_MORPH_RECORD_BYTES
    }

    /// The morph vertex buffer the kernel reads.
    #[must_use]
    pub const fn vertices(&self) -> &'a wgpu::Buffer {
        self.vertices
    }

    /// The morphed record buffer the kernel writes.
    #[must_use]
    pub const fn records(&self) -> &'a wgpu::Buffer {
        self.records
    }

    /// The dispatch uniform of this band.
    #[must_use]
    pub const fn params(&self) -> &'a wgpu::Buffer {
        self.params
    }
}

/// Device residency for terrain LOD morph target buffers.
///
/// The cache owns one compute pipeline for every band, and per band the three
/// buffers the kernel binds. Per-band buffers instead of one slab keep every
/// binding at offset zero, which is what makes the `256`-byte storage-binding
/// alignment a non-issue, and they make a rebuild an incremental write of the
/// rebuilt band alone.
pub struct TerrainLodMorphCache {
    context: GpuContext,
    residency: TerrainLodMorphResidency,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    bands: HashMap<TerrainLodMorphBandKey, GpuBand>,
}

impl TerrainLodMorphCache {
    /// Creates an empty cache on `context` under `budget`.
    ///
    /// # Errors
    ///
    /// [`TerrainLodMorphResidencyError::DeviceBandLimit`] when one band could
    /// exceed the device's maximum buffer size. This is a construction-time
    /// check so that no later admission can produce an unallocatable band.
    pub fn new(
        context: &GpuContext,
        budget: TerrainLodMorphResidencyBudget,
    ) -> Result<Self, TerrainLodMorphResidencyError> {
        let device = context.device();
        let limit = device.limits().max_buffer_size;
        if budget.max_band_bytes > limit {
            return Err(TerrainLodMorphResidencyError::DeviceBandLimit {
                bytes: budget.max_band_bytes,
                limit,
            });
        }
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("terrain lod morph residency bindings"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(TERRAIN_LOD_MORPH_PARAMS_BYTES),
                    },
                    count: None,
                },
                storage_entry(1, TERRAIN_LOD_MORPH_VERTEX_BYTES, true),
                storage_entry(2, TERRAIN_LOD_MORPH_RECORD_BYTES, false),
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("terrain lod morph residency"),
            source: wgpu::ShaderSource::Wgsl(TERRAIN_LOD_MORPH_WGSL.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("terrain lod morph residency layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("terrain lod morph residency pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some(crate::terrain_lod_morph::TERRAIN_LOD_MORPH_ENTRY),
            compilation_options: Default::default(),
            cache: None,
        });
        Ok(Self {
            context: context.clone(),
            residency: TerrainLodMorphResidency::new(budget),
            pipeline,
            layout,
            bands: HashMap::new(),
        })
    }

    /// The admission limits of this cache.
    #[must_use]
    pub const fn budget(&self) -> TerrainLodMorphResidencyBudget {
        self.residency.budget()
    }

    /// The host accounting this cache mirrors.
    #[must_use]
    pub const fn residency(&self) -> &TerrainLodMorphResidency {
        &self.residency
    }

    /// Monotonic counter of real content changes.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.residency.generation()
    }

    /// Number of resident bands.
    #[must_use]
    pub fn band_count(&self) -> usize {
        self.residency.band_count()
    }

    /// Whether no band is resident.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.residency.is_empty()
    }

    /// Bytes resident across every band.
    #[must_use]
    pub const fn resident_bytes(&self) -> u64 {
        self.residency.resident_bytes()
    }

    /// Whether `key` is resident.
    #[must_use]
    pub fn contains(&self, key: TerrainLodMorphBandKey) -> bool {
        self.residency.contains(key)
    }

    /// Borrowed view of the resident GPU band at `key`.
    #[must_use]
    pub fn band(&self, key: TerrainLodMorphBandKey) -> Option<TerrainLodMorphGpuBand<'_>> {
        let host = self.residency.band(key)?;
        let gpu = self.bands.get(&key)?;
        Some(TerrainLodMorphGpuBand {
            key,
            weight: host.weight(),
            template_version: host.template_version(),
            vertex_count: gpu.vertex_count,
            bytes: gpu.bytes,
            vertices: &gpu.vertices,
            records: &gpu.records,
            params: &gpu.params,
        })
    }

    /// Admits and uploads one band, allocating only when the shape changed.
    ///
    /// # Errors
    ///
    /// The admission errors of [`TerrainLodMorphResidency::plan`], plus
    /// [`TerrainLodMorphResidencyError::ArithmeticOverflow`] when a buffer size
    /// does not fit a `u64`. The device is only touched after the plan is
    /// admitted, and a failed allocation leaves the residency untouched.
    pub fn insert(
        &mut self,
        key: TerrainLodMorphBandKey,
        template_version: u32,
        batch: &TerrainLodMorphBatch,
    ) -> Result<TerrainLodMorphChange, TerrainLodMorphResidencyError> {
        let plan = self.residency.plan(key, template_version, batch)?;
        let change = plan.change();
        let fresh = if change.needs_allocation() {
            Some(self.create_band(plan.vertex_count(), plan.bytes())?)
        } else {
            None
        };
        let change = self.residency.commit(plan)?;
        if let Some(gpu) = fresh {
            self.bands.insert(key, gpu);
        }
        if change.is_changed() {
            self.write_band(key)?;
        }
        Ok(change)
    }

    /// Uploads an in-place content update of a resident band.
    ///
    /// The recorded vertices are rewritten, the buffers keep their size, and no
    /// other band is touched.
    ///
    /// # Errors
    ///
    /// The errors of [`TerrainLodMorphResidency::plan_upload`].
    pub fn upload_band(
        &mut self,
        key: TerrainLodMorphBandKey,
        template_version: u32,
        batch: &TerrainLodMorphBatch,
    ) -> Result<TerrainLodMorphChange, TerrainLodMorphResidencyError> {
        let plan = self.residency.plan_upload(key, template_version, batch)?;
        let change = self.residency.commit(plan)?;
        if change.is_changed() {
            self.write_band(key)?;
        }
        Ok(change)
    }

    /// Encodes the morph dispatch of one resident band.
    ///
    /// # Errors
    ///
    /// [`TerrainLodMorphResidencyError::UnknownBand`] when `key` is not resident.
    pub fn encode(
        &self,
        key: TerrainLodMorphBandKey,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<u32, TerrainLodMorphResidencyError> {
        let gpu = self
            .bands
            .get(&key)
            .ok_or(TerrainLodMorphResidencyError::UnknownBand)?;
        let workgroups = gpu.vertex_count.div_ceil(TERRAIN_LOD_MORPH_WORKGROUP);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("terrain lod morph residency"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &gpu.bind_group, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
        Ok(workgroups)
    }

    /// Encodes every resident band, ordered by owner and then edge rank.
    ///
    /// # Errors
    ///
    /// [`TerrainLodMorphResidencyError::UnknownBand`] for a band whose device
    /// storage is missing, which the cache never produces on its own.
    pub fn encode_all(
        &self,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<usize, TerrainLodMorphResidencyError> {
        let mut keys: Vec<_> = self.bands.keys().copied().collect();
        keys.sort_by_key(|key| (key.owner(), key.edge_rank()));
        for key in &keys {
            self.encode(*key, encoder)?;
        }
        Ok(keys.len())
    }

    /// Encodes the morph and copies the band's records into `destination`.
    ///
    /// # Errors
    ///
    /// [`TerrainLodMorphResidencyError::UnknownBand`],
    /// [`TerrainLodMorphResidencyError::ReadbackTooSmall`] when the destination
    /// cannot hold `offset + records` bytes, and
    /// [`TerrainLodMorphResidencyError::ArithmeticOverflow`] when that range
    /// does not fit a `u64`.
    pub fn encode_readback(
        &self,
        key: TerrainLodMorphBandKey,
        encoder: &mut wgpu::CommandEncoder,
        destination: &wgpu::Buffer,
        offset: u64,
    ) -> Result<u64, TerrainLodMorphResidencyError> {
        let gpu = self
            .bands
            .get(&key)
            .ok_or(TerrainLodMorphResidencyError::UnknownBand)?;
        let bytes = u64::from(gpu.vertex_count)
            .checked_mul(TERRAIN_LOD_MORPH_RECORD_BYTES)
            .ok_or(TerrainLodMorphResidencyError::ArithmeticOverflow)?;
        let required = offset
            .checked_add(bytes)
            .ok_or(TerrainLodMorphResidencyError::ArithmeticOverflow)?;
        if destination.size() < required {
            return Err(TerrainLodMorphResidencyError::ReadbackTooSmall {
                required,
                available: destination.size(),
            });
        }
        // The readback is only meaningful after the dispatch that fills the
        // records, so the morph is encoded here rather than left to the caller.
        self.encode(key, encoder)?;
        if bytes > 0 {
            encoder.copy_buffer_to_buffer(&gpu.records, 0, destination, offset, bytes);
        }
        Ok(bytes)
    }

    /// Releases a resident band and its device storage.
    #[must_use = "a missing band changes nothing, so the released accounting is the only result"]
    pub fn remove(&mut self, key: TerrainLodMorphBandKey) -> Option<TerrainLodMorphReleasedBand> {
        let released = self.residency.remove(key)?;
        self.bands.remove(&key);
        Some(released)
    }

    /// Releases every resident band and its device storage.
    pub fn clear(&mut self) {
        if self.bands.is_empty() {
            return;
        }
        self.bands.clear();
        self.residency.clear();
    }

    /// Allocates the three buffers and the bind group of one band.
    fn create_band(
        &self,
        vertex_count: usize,
        bytes: u64,
    ) -> Result<GpuBand, TerrainLodMorphResidencyError> {
        let count = u64::try_from(vertex_count)
            .map_err(|_| TerrainLodMorphResidencyError::ArithmeticOverflow)?;
        let vertex_bytes = count
            .checked_mul(TERRAIN_LOD_MORPH_VERTEX_BYTES)
            .ok_or(TerrainLodMorphResidencyError::ArithmeticOverflow)?;
        let record_bytes = count
            .checked_mul(TERRAIN_LOD_MORPH_RECORD_BYTES)
            .ok_or(TerrainLodMorphResidencyError::ArithmeticOverflow)?;
        let device = self.context.device();
        let vertices = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain lod morph residency vertices"),
            size: vertex_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let records = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain lod morph residency records"),
            size: record_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain lod morph residency dispatch"),
            size: TERRAIN_LOD_MORPH_PARAMS_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("terrain lod morph residency band"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: vertices.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: records.as_entire_binding(),
                },
            ],
        });
        Ok(GpuBand {
            vertices,
            records,
            params,
            bind_group,
            vertex_count: u32::try_from(vertex_count)
                .map_err(|_| TerrainLodMorphResidencyError::ArithmeticOverflow)?,
            bytes,
        })
    }

    /// Rewrites the three buffers of one resident band from the host mirror.
    fn write_band(&self, key: TerrainLodMorphBandKey) -> Result<(), TerrainLodMorphResidencyError> {
        let host = self
            .residency
            .band(key)
            .ok_or(TerrainLodMorphResidencyError::UnknownBand)?;
        let gpu = self
            .bands
            .get(&key)
            .ok_or(TerrainLodMorphResidencyError::UnknownBand)?;
        if host.vertex_count() != gpu.vertex_count as usize {
            return Err(TerrainLodMorphResidencyError::UnknownBand);
        }
        let queue = self.context.queue();
        queue.write_buffer(&gpu.vertices, 0, cast_slice(host.vertices()));
        queue.write_buffer(&gpu.params, 0, bytes_of(&[gpu.vertex_count, 0, 0, 0]));
        Ok(())
    }
}

/// One storage entry of the morph bindings.
fn storage_entry(binding: u32, size: u64, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(size),
        },
        count: None,
    }
}

impl fmt::Debug for TerrainLodMorphCache {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TerrainLodMorphCache")
            .field("bands", &self.residency.band_count())
            .field("resident_bytes", &self.residency.resident_bytes())
            .field("generation", &self.residency.generation())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
#[path = "../text/unit/terrain_lod_morph_residency.rs"]
mod terrain_lod_morph_residency_tests;
