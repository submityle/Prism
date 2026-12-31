//! Depth-source preprocessing: level 0 of the chain built from a depth target.
//!
//! `super::GpuTerrainHzbChain` reduces levels `1..n` but leaves level 0 to its
//! caller. The only path it had was [`super::GpuTerrainHzbChain::upload_seed`]:
//! the host expanded a per-cell depth grid into `(depth, depth)` pairs and
//! uploaded it. That path duplicates the depth image in CPU work, cannot express
//! a cell whose texels disagree (`near != far`), and can never be aligned with
//! what the renderer's depth target actually holds.
//!
//! This module is the other path. [`GpuTerrainHzbDepthPrepass`] reads the render
//! graph's depth target on the device, folds the texel block of every level-0
//! cell into that cell's `(near, far)` pair, and hands the chain to the existing
//! reduction. Nothing is read back to the host in between, so the chain is built
//! from the same depth bits the renderer produced.
//!
//! # Depth word
//!
//! The chain's word is `u32` fixed point (smaller is nearer,
//! [`TERRAIN_HZB_DEPTH_FAR`] is "no occluder"). A depth target holds normalised
//! depth in `[0, 1]`, and for non-negative IEEE-754 binary32 values the bit
//! pattern is an order embedding of the value, so
//! [`terrain_hzb_depth_word`] is a lossless, exact conversion for every legal
//! depth and a fail-closed [`TERRAIN_HZB_DEPTH_FAR`] for every illegal one.
//!
//! # Budgets
//!
//! Four quantities are checked before the first `create_buffer`: the bytes the
//! pass writes into level 0, the chain's read-back staging, the dispatch count
//! (this pass plus the reductions), and the worst-case number of texel samples
//! the kernel reads. All four are closed forms of the geometry alone, so a
//! budget one byte or one dispatch short refuses the stage before the device is
//! touched, which [`TerrainHzbDepthCounters`] is the observable proof of.

use bytemuck::cast_slice;

use super::{
    GpuTerrainHzbChain, TerrainHzbAdmission, TerrainHzbError, TerrainHzbLayout,
    TERRAIN_HZB_CELL_WORDS, TERRAIN_HZB_DEPTH_FAR, TERRAIN_HZB_WORD_BYTES, TERRAIN_HZB_WORKGROUP,
};

/// Entry point of the single-sample depth preprocessing kernel.
pub const TERRAIN_HZB_DEPTH_ENTRY: &str = "terrain_hzb_depth_main";

/// Entry point of the multisampled depth preprocessing kernel.
pub const TERRAIN_HZB_DEPTH_MSAA_ENTRY: &str = "terrain_hzb_depth_msaa_main";

/// The single-sample preprocessing kernel.
pub const TERRAIN_HZB_DEPTH_WGSL: &str = include_str!("../shaders/terrain_hzb_depth.wgsl");

/// The multisampled preprocessing kernel.
///
/// Identical to [`TERRAIN_HZB_DEPTH_WGSL`] except for the texture declaration,
/// the `samples` override and the per-texel fold; the depth-word rule is the
/// same text in both, which `text/unit/terrain_hzb_depth.rs` asserts.
pub const TERRAIN_HZB_DEPTH_MSAA_WGSL: &str =
    include_str!("../shaders/terrain_hzb_depth_msaa.wgsl");

/// Bytes of the prepass's own uniform block: `(base_x, base_y, source_x,
/// source_y)` as four `u32` bit patterns.
///
/// The cull uniform's row [`super::TERRAIN_HZB_LAYOUT_ROW`] carries the grid but
/// has no room for the depth target's extent, so the prepass owns this block
/// rather than widening the shared ABI.
pub const TERRAIN_HZB_DEPTH_UNIFORM_BYTES: u64 = 16;

/// The largest accepted depth-target extent, per axis.
///
/// The point is not a hardware limit but an arithmetic one: the block mapping
/// multiplies a cell index by the source extent (`u32`), and the sample budget
/// is a product of both extents. 8192 keeps every intermediate inside `u32` with
/// room to spare and covers every swapchain a terrain frame would cull against.
pub const TERRAIN_HZB_DEPTH_MAX_SOURCE: u32 = 8_192;

/// The largest accepted sample count of a multisampled depth target.
///
/// `1`, `2` and `4` are the counts every backend must support for a depth
/// format; the kernel loops the count as a pipeline override.
pub const TERRAIN_HZB_DEPTH_MAX_SAMPLES: u32 = 4;

// ---------------------------------------------------------------------------
// The depth word
// ---------------------------------------------------------------------------

/// One normalised depth bit pattern as a chain depth word.
///
/// The chain's words are `u32` fixed point: `0` is nearest, smaller is nearer,
/// [`TERRAIN_HZB_DEPTH_FAR`] is "no occluder". A normalised depth in `[0, 1]` is
/// non-negative and finite, and for those values the IEEE-754 binary32 bit
/// pattern is strictly monotone in the value, so the pattern *is* the word:
/// lossless, exact, and reachable without a single float operation.
///
/// ```text
/// value                 word
/// +/-0                  0                      (-0 would sort as huge)
/// (0, 1)                bits(value)            exact, monotone
/// 1.0                   TERRAIN_HZB_DEPTH_FAR  the far plane is empty
/// NaN, +/-inf           TERRAIN_HZB_DEPTH_FAR  no information
/// < 0 or > 1            TERRAIN_HZB_DEPTH_FAR  outside the depth range
/// ```
///
/// Every illegal value maps to [`TERRAIN_HZB_DEPTH_FAR`] in *both* words, which
/// is exactly the chain's unrecorded cell: it can never be the minimum and it
/// always poisons the maximum, so "no information" never fabricates an occluder.
/// The legal range is clamped to [`TERRAIN_HZB_DEPTH_FAR`]` - 1` so a real depth
/// can never collide with the sentinel; the clamp is unreachable for a value
/// below `1.0` and exists so the rule is stated in one place.
#[must_use]
pub fn terrain_hzb_depth_word(bits: u32) -> u32 {
    let magnitude = bits & MAGNITUDE_MASK;
    if magnitude == 0 {
        // `+0` and `-0` are the same depth, and `-0`'s pattern alone would sort
        // as the largest magnitude, so the magnitude decides, not the pattern.
        return 0;
    }
    if bits & SIGN_BIT != 0 {
        // A negative depth is not a depth; treat it as no information.
        return TERRAIN_HZB_DEPTH_FAR;
    }
    if magnitude >= FAR_PLANE_BITS {
        // `1.0` is the far plane, `+inf` and NaN have a larger exponent still,
        // and anything above `1.0` is outside the depth range.
        return TERRAIN_HZB_DEPTH_FAR;
    }
    // A legal pattern can never reach the sentinel (the largest legal pattern is
    // `0x3F7F_FFFF`); the clamp states that as one rule for host and device.
    magnitude.min(TERRAIN_HZB_DEPTH_FAR - 1)
}

/// Bit pattern of `1.0`, the far plane of a normalised depth target.
const FAR_PLANE_BITS: u32 = 0x3F80_0000;

/// The sign bit of a binary32 value.
const SIGN_BIT: u32 = 0x8000_0000;

/// The mask of a binary32 value's magnitude.
const MAGNITUDE_MASK: u32 = 0x7FFF_FFFF;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Why a depth source was refused.
///
/// Every variant is decided from the geometry and the budget alone, so a
/// rejection can never be the result of a device query: it happens before the
/// first `create_buffer`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TerrainHzbDepthError {
    /// A depth target extent is zero or larger than
    /// [`TERRAIN_HZB_DEPTH_MAX_SOURCE`].
    SourceExtentInvalid {
        /// The refused extent.
        source: [u32; 2],
    },
    /// The level-0 grid has a zero axis.
    CellsInvalid {
        /// The refused grid.
        cells: [u32; 2],
    },
    /// The sample count is not one of `1`, `2`, `4`.
    SampleCountInvalid {
        /// The refused count.
        samples: u32,
    },
    /// The sampling was built for a different level-0 grid than the chain's.
    CellsMismatch {
        /// The sampling's grid.
        sampling: [u32; 2],
        /// The layout's grid.
        layout: [u32; 2],
    },
    /// The chain admission was not computed for the layout beside it.
    ChainMismatch {
        /// The field that disagreed.
        field: &'static str,
    },
    /// The bytes written into level 0 exceed the budget.
    PreprocessBytesExceedBudget {
        /// Bytes the pass would write.
        required: u64,
        /// Bytes the budget allows.
        limit: u64,
    },
    /// The chain's read-back staging exceeds the budget.
    StagingBytesExceedBudget {
        /// Bytes the staging needs.
        required: u64,
        /// Bytes the budget allows.
        limit: u64,
    },
    /// The dispatch count exceeds the budget.
    DispatchCountExceedsBudget {
        /// Dispatches the build would issue.
        required: u32,
        /// Dispatches the budget allows.
        limit: u32,
    },
    /// The worst-case texel sample count exceeds the budget.
    SampleCountExceedsBudget {
        /// Samples the pass would read.
        required: u64,
        /// Samples the budget allows.
        limit: u64,
    },
    /// A product left `u32`/`u64`.
    ArithmeticOverflow,
    /// The depth view's texture is not the extent the sampling declares.
    TargetExtentMismatch {
        /// The extent the sampling declares.
        expected: [u32; 2],
        /// The extent the view's texture reports.
        actual: [u32; 2],
    },
    /// The depth view's texture has a different sample count.
    TargetSampleMismatch {
        /// The count the sampling declares.
        expected: u32,
        /// The count the view's texture reports.
        actual: u32,
    },
    /// The view's texture has no depth aspect.
    TargetIsNotDepth,
    /// The target is not a two-dimensional texture.
    TargetDimensionUnsupported,
    /// The target has more than one mip level or array layer.
    TargetSubresourcesUnsupported {
        /// The mip levels the target declares or tracks.
        mip_levels: u32,
        /// The array layers the target declares or tracks.
        array_layers: u32,
    },
    /// The source buffer is not one bit pattern per texel (or per sample).
    TexelCountMismatch {
        /// Bit patterns required.
        required: usize,
        /// Bit patterns supplied.
        available: usize,
    },
}

impl core::fmt::Display for TerrainHzbDepthError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::SourceExtentInvalid { source } => write!(
                formatter,
                "the depth target extent {}x{} is zero, larger than {} or not \
                 representable",
                source[0], source[1], TERRAIN_HZB_DEPTH_MAX_SOURCE
            ),
            Self::CellsInvalid { cells } => write!(
                formatter,
                "the level-0 grid {}x{} has a zero axis",
                cells[0], cells[1]
            ),
            Self::SampleCountInvalid { samples } => write!(
                formatter,
                "a depth target with {samples} samples is not 1, 2 or {TERRAIN_HZB_DEPTH_MAX_SAMPLES}"
            ),
            Self::CellsMismatch { sampling, layout } => write!(
                formatter,
                "the sampling covers a {}x{} grid but the chain covers {}x{}",
                sampling[0], sampling[1], layout[0], layout[1]
            ),
            Self::ChainMismatch { field } => write!(
                formatter,
                "the chain admission field {field} was not computed for this layout"
            ),
            Self::PreprocessBytesExceedBudget { required, limit } => write!(
                formatter,
                "the depth prepass writes {required} bytes into level 0 but the budget allows {limit}"
            ),
            Self::StagingBytesExceedBudget { required, limit } => write!(
                formatter,
                "the chain read-back staging needs {required} bytes but the budget allows {limit}"
            ),
            Self::DispatchCountExceedsBudget { required, limit } => write!(
                formatter,
                "the depth build issues {required} dispatches but the budget allows {limit}"
            ),
            Self::SampleCountExceedsBudget { required, limit } => write!(
                formatter,
                "the depth prepass reads {required} texel samples but the budget allows {limit}"
            ),
            Self::ArithmeticOverflow => {
                formatter.write_str("a depth-source word or byte total left its integer type")
            }
            Self::TargetExtentMismatch { expected, actual } => write!(
                formatter,
                "the depth target is {}x{} but the sampling declares {}x{}",
                actual[0], actual[1], expected[0], expected[1]
            ),
            Self::TargetSampleMismatch { expected, actual } => write!(
                formatter,
                "the depth target holds {actual} samples but the sampling declares {expected}"
            ),
            Self::TargetIsNotDepth => {
                formatter.write_str("the depth source must be a texture with a depth aspect")
            }
            Self::TargetDimensionUnsupported => formatter.write_str(
                "the depth source must be a 2D texture; a 1D or 3D target has no \
                 single depth plane to fold",
            ),
            Self::TargetSubresourcesUnsupported {
                mip_levels,
                array_layers,
            } => write!(
                formatter,
                "the depth source declares {mip_levels} mip levels and {array_layers} \
                 array layers; level 0 of a single layer is the only source the \
                 prepass reads"
            ),
            Self::TexelCountMismatch {
                required,
                available,
            } => write!(
                formatter,
                "the depth source needs {required} texel bit patterns but holds {available}"
            ),
        }
    }
}

impl core::error::Error for TerrainHzbDepthError {}

// ---------------------------------------------------------------------------
// Sampling geometry
// ---------------------------------------------------------------------------

/// How a depth target maps onto a level-0 grid.
///
/// The mapping is the one the kernel performs, in the same integer arithmetic,
/// so a host fold and a device fold of the same target agree word for word.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TerrainHzbDepthSampling {
    source: [u32; 2],
    cells: [u32; 2],
    sample_count: u32,
}

impl TerrainHzbDepthSampling {
    /// The mapping of a `source`-texel depth target onto a `cells` grid.
    ///
    /// # Errors
    ///
    /// Returns [`TerrainHzbDepthError::SourceExtentInvalid`] for a zero or
    /// oversized extent, [`TerrainHzbDepthError::CellsInvalid`] for a zero grid,
    /// [`TerrainHzbDepthError::SampleCountInvalid`] for a sample count other
    /// than `1`, `2`, `4`, and [`TerrainHzbDepthError::ArithmeticOverflow`] when
    /// an intermediate product would leave `u32` (which the extent and grid caps
    /// already exclude, so this is a belt-and-braces check the kernel relies on).
    pub fn new(
        source: [u32; 2],
        cells: [u32; 2],
        sample_count: u32,
    ) -> Result<Self, TerrainHzbDepthError> {
        if cells[0] == 0 || cells[1] == 0 {
            return Err(TerrainHzbDepthError::CellsInvalid { cells });
        }
        if source[0] == 0
            || source[1] == 0
            || source[0] > TERRAIN_HZB_DEPTH_MAX_SOURCE
            || source[1] > TERRAIN_HZB_DEPTH_MAX_SOURCE
        {
            return Err(TerrainHzbDepthError::SourceExtentInvalid { source });
        }
        if !matches!(sample_count, 1 | 2 | 4) {
            return Err(TerrainHzbDepthError::SampleCountInvalid {
                samples: sample_count,
            });
        }
        // The kernel computes `index * source` and `(index + 1) * source` in
        // `u32`; prove here that the largest of them fits, so the device and the
        // host cannot disagree by wrapping.
        let widest = u64::from(cells[0].max(cells[1]));
        let finest = u64::from(source[0].max(source[1]));
        let worst = widest
            .checked_mul(finest)
            .and_then(|product| product.checked_add(widest))
            .ok_or(TerrainHzbDepthError::ArithmeticOverflow)?;
        if worst > u64::from(u32::MAX) {
            return Err(TerrainHzbDepthError::ArithmeticOverflow);
        }
        Ok(Self {
            source,
            cells,
            sample_count,
        })
    }

    /// The mapping of a depth target onto `layout`'s level-0 grid.
    ///
    /// # Errors
    ///
    /// As [`Self::new`].
    pub fn for_layout(
        layout: &TerrainHzbLayout,
        source: [u32; 2],
        sample_count: u32,
    ) -> Result<Self, TerrainHzbDepthError> {
        Self::new(source, layout.base(), sample_count)
    }

    /// The depth target's texel extent.
    #[must_use]
    pub fn source(&self) -> [u32; 2] {
        self.source
    }

    /// The level-0 grid extent, in cells.
    #[must_use]
    pub fn cells(&self) -> [u32; 2] {
        self.cells
    }

    /// Samples per texel, `1` for a single-sample target.
    #[must_use]
    pub fn sample_count(&self) -> u32 {
        self.sample_count
    }

    /// Whether this sampling needs the multisampled kernel.
    #[must_use]
    pub fn is_multisampled(&self) -> bool {
        self.sample_count > 1
    }

    /// The kernel that performs this sampling.
    ///
    /// One kernel per texture type, because WGSL has no polymorphic depth
    /// texture: a multisampled view cannot be bound to a `texture_depth_2d`, and
    /// binding the wrong one is a pipeline-creation error rather than a fold
    /// difference, which is the failure mode we want.
    #[must_use]
    pub fn wgsl(&self) -> &'static str {
        if self.is_multisampled() {
            TERRAIN_HZB_DEPTH_MSAA_WGSL
        } else {
            TERRAIN_HZB_DEPTH_WGSL
        }
    }

    /// The entry point of [`Self::wgsl`].
    #[must_use]
    pub fn entry_point(&self) -> &'static str {
        if self.is_multisampled() {
            TERRAIN_HZB_DEPTH_MSAA_ENTRY
        } else {
            TERRAIN_HZB_DEPTH_ENTRY
        }
    }

    /// Level-0 cells.
    #[must_use]
    pub fn entries(&self) -> u32 {
        self.cells[0].saturating_mul(self.cells[1])
    }

    /// The per-axis loop bound the kernel uses, and therefore the bound the
    /// sample budget is derived from.
    ///
    /// `ceil(source / cells) + 1`. The exact worst-case block is never larger
    /// than this, and equals it for a target at least as fine as the grid; when
    /// the target is coarser than the grid the bound is at most one texel per
    /// axis loose, which the kernel's clamped coordinate re-reads harmlessly.
    #[must_use]
    pub fn block_extent(&self) -> [u32; 2] {
        [
            block_extent(self.cells[0], self.source[0]),
            block_extent(self.cells[1], self.source[1]),
        ]
    }

    /// The exact worst-case block over every cell of the grid, per axis.
    ///
    /// This is the diagnostic counterpart of [`Self::block_extent`]: it sweeps
    /// the grid instead of bounding it, so the tests can pin how loose the
    /// static bound is.
    #[must_use]
    pub fn exact_block_max(&self) -> [u32; 2] {
        let mut widest = [0_u32; 2];
        for (axis, widest_axis) in widest.iter_mut().enumerate() {
            for index in 0..self.cells[axis] {
                let block = block_end(index, self.cells[axis], self.source[axis])
                    .saturating_sub(block_begin(index, self.cells[axis], self.source[axis]))
                    .saturating_add(1);
                *widest_axis = (*widest_axis).max(block);
            }
        }
        widest
    }

    /// The texels `(x, y)` covers, as inclusive `begin`/`end` pairs, or `None`
    /// when the cell does not exist.
    #[must_use]
    pub fn block(&self, x: u32, y: u32) -> Option<([u32; 2], [u32; 2])> {
        if x >= self.cells[0] || y >= self.cells[1] {
            return None;
        }
        Some((
            [
                block_begin(x, self.cells[0], self.source[0]),
                block_begin(y, self.cells[1], self.source[1]),
            ],
            [
                block_end(x, self.cells[0], self.source[0]),
                block_end(y, self.cells[1], self.source[1]),
            ],
        ))
    }

    /// The worst-case texel samples one cell reads.
    #[must_use]
    pub fn samples_per_cell(&self) -> u64 {
        let extent = self.block_extent();
        u64::from(extent[0])
            .saturating_mul(u64::from(extent[1]))
            .saturating_mul(u64::from(self.sample_count))
    }

    /// The worst-case texel samples the whole pass reads.
    #[must_use]
    pub fn total_samples(&self) -> u64 {
        u64::from(self.entries()).saturating_mul(self.samples_per_cell())
    }

    /// Level-0 words: one `(near, far)` pair per cell, folded from `texels`.
    ///
    /// `texels` is one bit pattern per depth-target texel in row-major order.
    /// The fold is the kernel's, step for step: map each texel to a word, then
    /// take `min` into `near` and `max` into `far`.
    ///
    /// # Errors
    ///
    /// Returns [`TerrainHzbError::DepthSourceMismatch`] when `texels` is not
    /// exactly one pattern per texel.
    pub fn words(&self, texels: &[u32]) -> Result<Vec<u32>, TerrainHzbError> {
        let required = (u64::from(self.source[0]) * u64::from(self.source[1])) as usize;
        if texels.len() != required {
            return Err(TerrainHzbError::DepthSourceMismatch {
                required,
                available: texels.len(),
            });
        }
        let source_x = self.source[0];
        Ok(self.fold_extents(|[texel_x, texel_y]| {
            let at = (u64::from(texel_y) * u64::from(source_x) + u64::from(texel_x)) as usize;
            let word = terrain_hzb_depth_word(texels.get(at).copied().unwrap_or(
                // Unreachable: the source extent was validated against the
                // buffer length above.
                TERRAIN_HZB_DEPTH_FAR,
            ));
            // One depth per texel contributes the same value to both extremes.
            (word, word)
        }))
    }

    /// Reduces the per-cell texel blocks to level-0 words.
    ///
    /// `extent_at` gives one cell texel's contribution as `(near, far)`. A
    /// single-sampled texel contributes its word to both; a multisampled texel
    /// contributes its minimum to `near` and its maximum to `far`, so the cell's
    /// words stay the extremes of everything the cell covers and the result does
    /// not depend on the order the driver reports samples in.
    fn fold_extents<T>(&self, mut extent_at: T) -> Vec<u32>
    where
        T: FnMut([u32; 2]) -> (u32, u32),
    {
        let extent = self.block_extent();
        let mut words = Vec::with_capacity(
            (u64::from(self.entries()) * u64::from(TERRAIN_HZB_CELL_WORDS)) as usize,
        );
        for y in 0..self.cells[1] {
            for x in 0..self.cells[0] {
                let mut nearest = TERRAIN_HZB_DEPTH_FAR;
                let mut farthest = 0_u32;
                let begin_y = block_begin(y, self.cells[1], self.source[1]);
                let end_y = block_end(y, self.cells[1], self.source[1]);
                let begin_x = block_begin(x, self.cells[0], self.source[0]);
                let end_x = block_end(x, self.cells[0], self.source[0]);
                for step_y in 0..extent[1] {
                    let texel_y = (begin_y + step_y).min(end_y);
                    for step_x in 0..extent[0] {
                        let texel_x = (begin_x + step_x).min(end_x);
                        let (near, far) = extent_at([texel_x, texel_y]);
                        if near < nearest {
                            nearest = near;
                        }
                        if far > farthest {
                            farthest = far;
                        }
                    }
                }
                words.push(nearest);
                words.push(farthest);
            }
        }
        words
    }

    /// Level-0 words of a multisampled target.
    ///
    /// `samples` is one bit pattern per texel per sample, in row-major texel order
    /// with each texel's samples adjacent. A cell's `near` is the minimum over
    /// every sample of every texel it covers and its `far` is the maximum over the
    /// same set, which is exactly what the kernel folds.
    ///
    /// # Why the extremes and not one resolved value
    ///
    /// A cell's `far` is what the cull rule compares against the occluder's near
    /// depth: under-reporting it would let a cell whose geometry is partly in
    /// front of the occluder be discarded, which is a hole in the frame rather
    /// than a missed optimisation. Taking the nearest sample as *the* depth of a
    /// texel (the obvious resolve) does under-report `far` on every silhouette
    /// texel, because the samples that lie behind the edge are dropped. Folding
    /// the extremes keeps the chain's own invariant — a level's `near` is the
    /// minimum of its children and its `far` their maximum — and it stays
    /// order-independent because `min`/`max` are associative and commutative.
    ///
    /// The cost is that a texel whose samples disagree reports a wider depth span
    /// than any single sample, i.e. the cell culls slightly less. That is the
    /// conservative direction: fewer cells certified, never a wrongly certified
    /// one.
    ///
    /// # Errors
    ///
    /// Returns [`TerrainHzbDepthError::TexelCountMismatch`] when `samples` is
    /// not one pattern per texel per sample.
    pub fn msaa_words(&self, samples: &[u32]) -> Result<Vec<u32>, TerrainHzbDepthError> {
        let texels = u64::from(self.source[0]) * u64::from(self.source[1]);
        let required = (texels * u64::from(self.sample_count)) as usize;
        if samples.len() != required {
            return Err(TerrainHzbDepthError::TexelCountMismatch {
                required,
                available: samples.len(),
            });
        }
        let per_texel = self.sample_count as usize;
        let source_x = self.source[0];
        Ok(self.fold_extents(|[texel_x, texel_y]| {
            let first = ((u64::from(texel_y) * u64::from(source_x) + u64::from(texel_x)) as usize)
                .saturating_mul(per_texel);
            let mut nearest = TERRAIN_HZB_DEPTH_FAR;
            let mut farthest = 0_u32;
            for sample in 0..per_texel {
                let bits = samples.get(first + sample).copied().unwrap_or(
                    // Unreachable: the buffer length was checked above.
                    TERRAIN_HZB_DEPTH_FAR,
                );
                let word = terrain_hzb_depth_word(bits);
                if word < nearest {
                    nearest = word;
                }
                if word > farthest {
                    farthest = word;
                }
            }
            (nearest, farthest)
        }))
    }
}

/// The sampling a render-graph depth target declares.
///
/// The target is the graph's depth attachment, so the prepass takes its geometry
/// from the same description the graph compiles: [`TextureDesc::size`] resolved
/// against the frame's `swapchain` extent gives the pixel extent, and
/// [`TextureDesc::sample_count`] gives the MSAA count. Nothing about the target's
/// shape is restated by the caller, so a graph that resizes its depth target
/// moves the prepass with it.
///
/// The description is checked against what the prepass can actually read: a
/// two-dimensional depth format, one mip level and one array layer. A target that
/// fails those checks is refused here, before any device work, because a
/// mipmapped or layered depth target has no single level-0 plane to fold.
///
/// The native view is passed separately to
/// [`GpuTerrainHzbDepthPrepass::for_graph_target`], which re-checks the imported
/// texture against this sampling, so a texture that does not match its own
/// description is a refusal rather than a silently wrong fold.
///
/// # Errors
///
/// Returns [`TerrainHzbDepthError::TargetDimensionUnsupported`] for a non-2D
/// target, [`TerrainHzbDepthError::TargetIsNotDepth`] for a format without a
/// depth plane, [`TerrainHzbDepthError::TargetSubresourcesUnsupported`] when the
/// target has several mip levels or array layers, and otherwise the same errors
/// as [`TerrainHzbDepthSampling::for_layout`] for a target too large to fold.
pub fn terrain_hzb_depth_sampling_from_target(
    target: &crate::planet_terrain_render_graph::PlanetTerrainTarget,
    swapchain: prism_render_driver::Extent3d,
    layout: &TerrainHzbLayout,
) -> Result<TerrainHzbDepthSampling, TerrainHzbDepthError> {
    let descriptor = &target.descriptor;
    if descriptor.dimension != prism_render_driver::TextureDimension::D2 {
        return Err(TerrainHzbDepthError::TargetDimensionUnsupported);
    }
    if !descriptor.format.has_depth() {
        return Err(TerrainHzbDepthError::TargetIsNotDepth);
    }
    let extent = descriptor.size.resolve(swapchain);
    if descriptor.mip_level_count != 1
        || target.imported.mip_levels != 1
        || target.imported.array_layers != 1
        || extent.depth_or_array_layers != 1
    {
        return Err(TerrainHzbDepthError::TargetSubresourcesUnsupported {
            mip_levels: descriptor.mip_level_count.max(target.imported.mip_levels),
            array_layers: extent
                .depth_or_array_layers
                .max(target.imported.array_layers),
        });
    }
    TerrainHzbDepthSampling::for_layout(
        layout,
        [extent.width, extent.height],
        descriptor.sample_count,
    )
}

/// `ceil(source / cells) + 1`, the kernel's static per-axis block bound.
fn block_extent(cells: u32, source: u32) -> u32 {
    // `saturating_*` rather than `+`: `source` is validated, but the bound is the
    // one place where a future widening of the cap would overflow first.
    source.div_ceil(cells).saturating_add(1)
}

/// The first texel of `index`, rounded towards the earlier texel.
fn block_begin(index: u32, cells: u32, source: u32) -> u32 {
    (index * source) / cells
}

/// The last texel of `index`, rounded towards the later texel.
fn block_end(index: u32, cells: u32, source: u32) -> u32 {
    // `(index + 1) * source` cannot overflow: both are bounded by the source and
    // grid caps, and the multiply is checked by the caller's admission.
    ((index + 1).saturating_mul(source).div_ceil(cells)).saturating_sub(1)
}

// ---------------------------------------------------------------------------
// Budget
// ---------------------------------------------------------------------------

/// The four limits a depth source is checked against, in this order: the bytes
/// the pass writes, the chain's staging, the dispatch count, the sample count.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TerrainHzbDepthBudget {
    /// Largest accepted byte count written into level 0 (`entries * 8`).
    pub max_preprocess_bytes: u64,
    /// Largest accepted chain read-back staging bytes.
    pub max_staging_bytes: u64,
    /// Largest accepted dispatch count of one build (`1 + levels - 1`).
    pub max_dispatches: u32,
    /// Largest accepted worst-case texel sample count.
    pub max_samples: u64,
}

impl Default for TerrainHzbDepthBudget {
    /// The exact-fit budget of the documented reference geometry: a `64x64`
    /// level-0 grid over a `64x64` single-sample depth target.
    ///
    /// That is one of the two geometries the byte model is pinned on, so a
    /// default budget admits it and nothing larger. A layout that cannot exist is
    /// impossible here; if one ever were produced, the fallback refuses
    /// everything rather than admitting by accident.
    fn default() -> Self {
        match TerrainHzbLayout::new([64, 64]) {
            Ok(layout) => {
                Self::for_layout_and_source(&layout, [64, 64], 1).unwrap_or(Self::refuse_all())
            }
            Err(_) => Self::refuse_all(),
        }
    }
}

impl TerrainHzbDepthBudget {
    /// A budget that admits no depth source at all.
    ///
    /// The `Default` budget's fallback and the starting point for a caller that
    /// builds its limits field by field: every field is zero, so the first check
    /// (the prepass bytes) refuses immediately and nothing is created.
    #[must_use]
    pub fn refuse_all() -> Self {
        Self {
            max_preprocess_bytes: 0,
            max_staging_bytes: 0,
            max_dispatches: 0,
            max_samples: 0,
        }
    }

    /// A budget that admits exactly one build of `source` over `layout`.
    ///
    /// # Errors
    ///
    /// As [`TerrainHzbDepthSampling::new`], and
    /// [`TerrainHzbDepthError::ArithmeticOverflow`] when the chain's own byte
    /// model leaves its type.
    pub fn for_layout_and_source(
        layout: &TerrainHzbLayout,
        source: [u32; 2],
        sample_count: u32,
    ) -> Result<Self, TerrainHzbDepthError> {
        let sampling = TerrainHzbDepthSampling::for_layout(layout, source, sample_count)?;
        let chain = super::TerrainHzbBudget::bytes_for(layout.base(), 0)
            .ok_or(TerrainHzbDepthError::ArithmeticOverflow)?;
        let admission = TerrainHzbDepthAdmission::for_sampling(&sampling, &chain, layout)?;
        Ok(Self {
            max_preprocess_bytes: admission.preprocess_bytes,
            max_staging_bytes: admission.staging_bytes,
            max_dispatches: admission.dispatch_count,
            max_samples: admission.samples,
        })
    }

    /// Checks all four limits for one depth source, in the documented order.
    ///
    /// No check touches a device, so a rejection happens before the caller (or
    /// [`GpuTerrainHzbDepthPrepass::new`]) creates anything.
    ///
    /// # Errors
    ///
    /// Returns the corresponding budget variant,
    /// [`TerrainHzbDepthError::CellsMismatch`]/[`TerrainHzbDepthError::ChainMismatch`]
    /// when the pieces do not belong together, or
    /// [`TerrainHzbDepthError::ArithmeticOverflow`].
    pub fn admit(
        &self,
        sampling: &TerrainHzbDepthSampling,
        chain: &TerrainHzbAdmission,
        layout: &TerrainHzbLayout,
    ) -> Result<TerrainHzbDepthAdmission, TerrainHzbDepthError> {
        let admission = TerrainHzbDepthAdmission::for_sampling(sampling, chain, layout)?;
        if admission.preprocess_bytes > self.max_preprocess_bytes {
            return Err(TerrainHzbDepthError::PreprocessBytesExceedBudget {
                required: admission.preprocess_bytes,
                limit: self.max_preprocess_bytes,
            });
        }
        if admission.staging_bytes > self.max_staging_bytes {
            return Err(TerrainHzbDepthError::StagingBytesExceedBudget {
                required: admission.staging_bytes,
                limit: self.max_staging_bytes,
            });
        }
        if admission.dispatch_count > self.max_dispatches {
            return Err(TerrainHzbDepthError::DispatchCountExceedsBudget {
                required: admission.dispatch_count,
                limit: self.max_dispatches,
            });
        }
        if admission.samples > self.max_samples {
            return Err(TerrainHzbDepthError::SampleCountExceedsBudget {
                required: admission.samples,
                limit: self.max_samples,
            });
        }
        Ok(admission)
    }
}

/// The totals one depth source was admitted with.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TerrainHzbDepthAdmission {
    /// Levels in the chain this pass seeds, including level 0.
    pub levels: u32,
    /// Level-0 cells.
    pub cells: u32,
    /// The depth target's texel extent.
    pub source: [u32; 2],
    /// Samples per texel.
    pub sample_count: u32,
    /// The kernel's per-axis block bound.
    pub block: [u32; 2],
    /// Bytes the pass writes into level 0: `cells * 8`.
    pub preprocess_bytes: u64,
    /// Bytes of the chain's read-back staging.
    pub staging_bytes: u64,
    /// Dispatches one build issues: the prepass plus `levels - 1` reductions.
    pub dispatch_count: u32,
    /// Worst-case texel samples the prepass reads.
    pub samples: u64,
    /// Workgroups the prepass launches.
    pub workgroups: u32,
    /// Threads the prepass launches.
    pub threads: u32,
}

impl TerrainHzbDepthAdmission {
    /// The totals of one depth source over `layout`, with `chain` as the
    /// admission of the chain it seeds.
    fn for_sampling(
        sampling: &TerrainHzbDepthSampling,
        chain: &TerrainHzbAdmission,
        layout: &TerrainHzbLayout,
    ) -> Result<Self, TerrainHzbDepthError> {
        if sampling.cells() != layout.base() {
            return Err(TerrainHzbDepthError::CellsMismatch {
                sampling: sampling.cells(),
                layout: layout.base(),
            });
        }
        if chain.levels != layout.levels() {
            return Err(TerrainHzbDepthError::ChainMismatch { field: "levels" });
        }
        if chain.entries != layout.entries() {
            return Err(TerrainHzbDepthError::ChainMismatch { field: "entries" });
        }
        if chain.chain_words != layout.words() {
            return Err(TerrainHzbDepthError::ChainMismatch {
                field: "chain_words",
            });
        }
        if chain.chain_bytes != layout.bytes().max(4) {
            return Err(TerrainHzbDepthError::ChainMismatch {
                field: "chain_bytes",
            });
        }
        if chain.staging_bytes != chain.chain_bytes {
            return Err(TerrainHzbDepthError::ChainMismatch {
                field: "staging_bytes",
            });
        }
        let cells = u64::from(sampling.entries());
        let preprocess_bytes = cells
            .checked_mul(u64::from(TERRAIN_HZB_CELL_WORDS) * TERRAIN_HZB_WORD_BYTES)
            .ok_or(TerrainHzbDepthError::ArithmeticOverflow)?;
        let dispatch_count = chain
            .reduce_dispatches
            .checked_add(1)
            .ok_or(TerrainHzbDepthError::ArithmeticOverflow)?;
        let workgroups = sampling.entries().div_ceil(TERRAIN_HZB_WORKGROUP).max(1);
        Ok(Self {
            levels: layout.levels(),
            cells: sampling.entries(),
            source: sampling.source(),
            sample_count: sampling.sample_count(),
            block: sampling.block_extent(),
            preprocess_bytes,
            staging_bytes: chain.staging_bytes,
            dispatch_count,
            samples: sampling.total_samples(),
            workgroups,
            threads: workgroups.saturating_mul(TERRAIN_HZB_WORKGROUP),
        })
    }
}

// ---------------------------------------------------------------------------
// Counters
// ---------------------------------------------------------------------------

/// Running counts of depth prepasses built and refused.
///
/// A refusal is the interesting case, and these counters are the observable
/// proof that nothing was created for it: they are bumped before the first
/// `create_buffer` and only on the admitting path.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TerrainHzbDepthCounters {
    /// Prepasses admitted and built.
    pub stages_built: u64,
    /// Prepasses refused by a budget or by the depth target.
    pub stages_refused: u64,
    /// Dispatches the built prepasses issued in total.
    pub dispatches: u64,
}

impl TerrainHzbDepthCounters {
    /// Records one admitted prepass.
    pub fn record_build(&mut self, admission: &TerrainHzbDepthAdmission) {
        self.stages_built = self.stages_built.saturating_add(1);
        self.dispatches = self
            .dispatches
            .saturating_add(u64::from(admission.dispatch_count));
    }

    /// Records one refused prepass.
    pub fn record_refusal(&mut self) {
        self.stages_refused = self.stages_refused.saturating_add(1);
    }

    /// Every prepass this counter has seen.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.stages_built.saturating_add(self.stages_refused)
    }
}

// ---------------------------------------------------------------------------
// Device stage
// ---------------------------------------------------------------------------

/// The depth preprocessing pipeline: one dispatch that writes level 0 of a
/// chain from a depth target.
#[derive(Debug)]
pub struct GpuTerrainHzbDepthPrepass {
    sampling: TerrainHzbDepthSampling,
    admission: TerrainHzbDepthAdmission,
    uniforms: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
}

/// The depth target a prepass reads: its extent, its sample count and its view.
///
/// Bundling the three is not cosmetic. The extent and the sample count decide the
/// block geometry and the kernel variant, while the view is what the bind group
/// reads, and a caller that passes them separately can pass a view that does not
/// match the numbers it declared. [`GpuTerrainHzbDepthPrepass::new`] re-checks the
/// real texture against all three (its private `check_target`),
/// and this struct is what makes that check a check of *one* claim rather than of
/// three loosely coupled arguments.
pub struct TerrainHzbDepthTarget<'a> {
    source: [u32; 2],
    sample_count: u32,
    view: &'a wgpu::TextureView,
}

impl<'a> TerrainHzbDepthTarget<'a> {
    /// Declares `view` as a `source`-sized target with `sample_count` samples.
    ///
    /// Nothing is validated here: an extent that exceeds
    /// [`TERRAIN_HZB_DEPTH_MAX_SOURCE`], a sample count that exceeds
    /// [`TERRAIN_HZB_DEPTH_MAX_SAMPLES`] or a view that disagrees with either is
    /// refused by [`GpuTerrainHzbDepthPrepass::new`], before any buffer exists.
    #[must_use]
    pub fn new(source: [u32; 2], sample_count: u32, view: &'a wgpu::TextureView) -> Self {
        Self {
            source,
            sample_count,
            view,
        }
    }

    /// The declared texel extent.
    #[must_use]
    pub fn source(&self) -> [u32; 2] {
        self.source
    }

    /// The declared samples per texel.
    #[must_use]
    pub fn sample_count(&self) -> u32 {
        self.sample_count
    }

    /// The view the prepass reads.
    #[must_use]
    pub fn view(&self) -> &'a wgpu::TextureView {
        self.view
    }
}

/// A render-graph depth target together with the frame that resolves it.
///
/// The graph stores a `TextureDesc`, whose size may be a fraction of the
/// swapchain, so the extent only exists relative to a frame; the native view is
/// the graph's imported view, which this crate cannot obtain from the graph
/// itself. Holding the three makes
/// [`GpuTerrainHzbDepthPrepass::for_graph_target`] a check of one claim, exactly
/// as [`TerrainHzbDepthTarget`] does for the numeric path.
pub struct TerrainHzbDepthGraphTarget<'a> {
    target: &'a crate::planet_terrain_render_graph::PlanetTerrainTarget,
    swapchain: prism_render_driver::Extent3d,
    view: &'a wgpu::TextureView,
}

impl<'a> TerrainHzbDepthGraphTarget<'a> {
    /// Binds the graph's depth `target`, the frame's `swapchain` extent and the
    /// native `view` the graph imported.
    #[must_use]
    pub fn new(
        target: &'a crate::planet_terrain_render_graph::PlanetTerrainTarget,
        swapchain: prism_render_driver::Extent3d,
        view: &'a wgpu::TextureView,
    ) -> Self {
        Self {
            target,
            swapchain,
            view,
        }
    }

    /// The graph's depth target.
    #[must_use]
    pub fn target(&self) -> &'a crate::planet_terrain_render_graph::PlanetTerrainTarget {
        self.target
    }

    /// The frame extent the target's size resolves against.
    #[must_use]
    pub fn swapchain(&self) -> prism_render_driver::Extent3d {
        self.swapchain
    }

    /// The imported view.
    #[must_use]
    pub fn view(&self) -> &'a wgpu::TextureView {
        self.view
    }
}

impl GpuTerrainHzbDepthPrepass {
    /// Validates, budgets and compiles the preprocessing pipeline.
    ///
    /// The order is deliberate and is the whole fail-closed contract:
    ///
    /// 1. the sampling is derived from the chain's layout,
    /// 2. the depth view's texture is checked against that sampling,
    /// 3. all four budgets are checked,
    /// 4. only then is the 16-byte uniform buffer created.
    ///
    /// So a refusal at step 2 or 3 leaves the device untouched, and `counters`
    /// records which happened.
    ///
    /// # Errors
    ///
    /// Returns the [`TerrainHzbDepthError`] of the first failing step; nothing
    /// is created on that path.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        budget: &TerrainHzbDepthBudget,
        chain: &GpuTerrainHzbChain,
        target: &TerrainHzbDepthTarget<'_>,
        counters: &mut TerrainHzbDepthCounters,
    ) -> Result<Self, TerrainHzbDepthError> {
        let layout = chain.layout();
        let chain_admission = chain.admission();
        let sampling =
            TerrainHzbDepthSampling::for_layout(layout, target.source(), target.sample_count())
                .inspect_err(|_| counters.record_refusal())?;
        Self::check_target(&sampling, target.view()).inspect_err(|_| counters.record_refusal())?;
        let admission = budget
            .admit(&sampling, &chain_admission, layout)
            .inspect_err(|_| counters.record_refusal())?;

        // Everything below this line allocates; every line above it refuses.
        let geometry = [
            sampling.cells()[0] as i32,
            sampling.cells()[1] as i32,
            sampling.source()[0] as i32,
            sampling.source()[1] as i32,
        ];
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain_hzb_depth_geometry"),
            size: TERRAIN_HZB_DEPTH_UNIFORM_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&uniforms, 0, cast_slice(&geometry));
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("terrain_hzb_depth"),
            source: wgpu::ShaderSource::Wgsl(sampling.wgsl().into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("terrain_hzb_depth_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(TERRAIN_HZB_DEPTH_UNIFORM_BYTES),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(chain_admission.chain_bytes),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: sampling.sample_count() > 1,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("terrain_hzb_depth_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        // The sample count is a pipeline override, so the inner loop bound is a
        // constant per pipeline instead of a uniform load per texel.
        //
        // The single-sample kernel declares no override at all, so passing one
        // would be a "constant not found in the shader" error rather than a
        // silently ignored value: the empty slice is the correct argument, not a
        // default.
        let constants: &[(&str, f64)] = if sampling.is_multisampled() {
            &[("samples", f64::from(sampling.sample_count()))]
        } else {
            &[]
        };
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("terrain_hzb_depth_pipeline"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some(sampling.entry_point()),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants,
                ..Default::default()
            },
            cache: None,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("terrain_hzb_depth_bind_group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: chain.chain_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(target.view()),
                },
            ],
        });
        let stage = Self {
            sampling,
            admission,
            uniforms,
            pipeline,
            bind_group,
        };
        counters.record_build(&admission);
        Ok(stage)
    }

    /// Builds a prepass whose geometry comes from a render-graph depth target.
    ///
    /// This is the frame-facing constructor: pass the graph's
    /// [`PlanetTerrainTarget`] depth attachment, the frame's `swapchain` extent
    /// and the native view the graph imported, and the sampling is resolved from
    /// the graph description exactly as the render pass resolves it. The result
    /// is the same prepass [`Self::new`] would build from those numbers, so the
    /// two entry points cannot diverge.
    ///
    /// [`PlanetTerrainTarget`]: crate::planet_terrain_render_graph::PlanetTerrainTarget
    ///
    /// # Errors
    ///
    /// Returns the error of
    /// [`terrain_hzb_depth_sampling_from_target`] when the target is not a
    /// single-layer 2D depth texture, and otherwise every error of [`Self::new`].
    /// A refusal records one refusal on `counters` and leaves the device
    /// untouched.
    pub fn for_graph_target(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        budget: &TerrainHzbDepthBudget,
        chain: &GpuTerrainHzbChain,
        target: &TerrainHzbDepthGraphTarget<'_>,
        counters: &mut TerrainHzbDepthCounters,
    ) -> Result<Self, TerrainHzbDepthError> {
        let sampling = terrain_hzb_depth_sampling_from_target(
            target.target(),
            target.swapchain(),
            chain.layout(),
        )
        .inspect_err(|_| counters.record_refusal())?;
        let resolved =
            TerrainHzbDepthTarget::new(sampling.source(), sampling.sample_count(), target.view());
        Self::new(device, queue, budget, chain, &resolved, counters)
    }

    /// Rejects a depth view whose texture is not what the sampling declares.
    ///
    /// Checking the real texture rather than trusting the caller is what keeps
    /// `source` honest: a wrong extent would silently read the wrong texels,
    /// which the byte-parity tests could only catch, not prevent.
    fn check_target(
        sampling: &TerrainHzbDepthSampling,
        depth: &wgpu::TextureView,
    ) -> Result<(), TerrainHzbDepthError> {
        let texture = depth.texture();
        if !texture.format().has_depth_aspect() {
            return Err(TerrainHzbDepthError::TargetIsNotDepth);
        }
        let actual = [texture.width(), texture.height()];
        if actual != sampling.source() {
            return Err(TerrainHzbDepthError::TargetExtentMismatch {
                expected: sampling.source(),
                actual,
            });
        }
        if texture.sample_count() != sampling.sample_count() {
            return Err(TerrainHzbDepthError::TargetSampleMismatch {
                expected: sampling.sample_count(),
                actual: texture.sample_count(),
            });
        }
        Ok(())
    }

    /// The mapping this prepass uses.
    #[must_use]
    pub fn sampling(&self) -> &TerrainHzbDepthSampling {
        &self.sampling
    }

    /// The totals this prepass was admitted with.
    #[must_use]
    pub fn admission(&self) -> TerrainHzbDepthAdmission {
        self.admission
    }

    /// The 16-byte geometry uniform the kernel reads.
    #[must_use]
    pub fn uniform_buffer(&self) -> &wgpu::Buffer {
        &self.uniforms
    }

    /// The bind group the preprocessing pass uses.
    #[must_use]
    pub fn bind_group(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }

    /// Records the one preprocessing dispatch: level 0 of `chain` is written
    /// from the depth target.
    ///
    /// The dispatch covers every level-0 cell; cells past the grid return
    /// immediately, so the workgroup count is the bound rather than the exact
    /// thread count.
    pub fn record_preprocess(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("terrain_hzb_depth_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(self.admission.workgroups, 1, 1);
    }

    /// Records the whole build: level 0 from the depth target, then every
    /// reduction level.
    ///
    /// Both halves go into one encoder, so the depth never leaves the device and
    /// the chain is complete when the submit returns.
    pub fn record_build_from_depth(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        chain: &GpuTerrainHzbChain,
    ) {
        self.record_preprocess(encoder);
        chain.record_reduce(encoder);
    }
}
