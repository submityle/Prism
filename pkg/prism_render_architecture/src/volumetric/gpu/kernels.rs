//! `GPU` compute-kernel dispatch contract for the volumetric subsystem
//! (design section 17, milestone M8).
//!
//! The sibling `volumetric` `CPU` modules own the golden reference and every
//! per-frame decision: [`super::super::noise`] and [`super::super::modeling`]
//! define the density field, [`super::super::weather`] the advection,
//! [`super::super::raymarch`] the step/skip/early-out policy,
//! [`super::super::scatter`] and [`super::super::multiscatter`] the phase and
//! energy, [`super::super::shadow`] the light-space march, and
//! [`super::super::temporal`] the reprojection plan. This module owns only the
//! *contract* for running those same numerical passes as `GPU` compute
//! dispatches authored in `WESL`: which bind-group resources each kernel binds,
//! the workgroup tiling it launches with, the dispatch-domain shape that sizes
//! the launch, and the stable `WESL` entry-point name the shader codegen emits.
//!
//! It mirrors [`crate::cloth::gpu::kernels`] so both read identically in `CPU`
//! tests, and — like it — carries no `GPU` handles, no floats and no
//! allocation, so the descriptor table is a pure deterministic function of a
//! [`VolumetricKernel`] tag.
//!
//! **Shader-twin, capability-gated tile policy.** The `WESL` kernels these
//! descriptors anticipate are authored in `shaders/volumetric_clouds.wesl` and
//! compile + type-check through the render-world `ShaderCache` / `wesl`
//! pipeline (see `prism_render_scene::shading::volumetric_clouds`), and each
//! [`VolumetricKernel::wesl_entry_point`] name is pinned against a live
//! `@compute fn` in that twin. Those kernels are dispatched by that render node
//! and have dedicated on-device parity tests for hardware runs. The workgroup
//! tiles below are the shader ABI: a 4x4x4
//! voxel brick for the 3D density/`LUT` bakes and an 8x8 tile for the 2D
//! screen/shadow passes. [`ComputeWorkgroupLimits`] makes the portability rule
//! explicit: the exact shader tile is selected only when the adapter admits
//! every axis and the total invocation count. This is a capability policy, not
//! an unverified claim that one tile is fastest on every architecture.

/// The bind-group resource counts a kernel declares, grouped by binding class.
///
/// The renderer builds the concrete `GPU` bind-group layout from these counts;
/// the contract layer only needs the shape (how many of each class) to validate
/// that a kernel binds at least one resource and to size descriptor pools.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct BindGroupLayout {
    /// Read/write `storage` buffers (weather cells, multi-scatter `LUT` axes,
    /// the compacted temporal history metadata).
    pub storage_buffers: u32,
    /// Read-only `uniform` buffers (per-frame camera/sun/wind constants, the
    /// ray-march step policy, the storm-stage curve block).
    pub uniform_buffers: u32,
    /// Writable `storage` textures (the baked 3D density cache, the low-res
    /// scattering/transmittance target, the light-space cloud-shadow map).
    pub storage_textures: u32,
    /// Sampled (read-only) textures bound with a sampler (the weather map, the
    /// Perlin-Worley noise atlases, the previous-frame history colour, the
    /// shared atmosphere `LUT`).
    pub sampled_textures: u32,
}

impl BindGroupLayout {
    /// Total number of bindings across every class.
    ///
    /// Saturating so a pathological descriptor can never overflow the count the
    /// descriptor-pool sizing reads. A valid kernel always returns a positive
    /// total (it reads or writes at least one resource).
    #[must_use]
    pub fn total(self) -> u32 {
        self.storage_buffers
            .saturating_add(self.uniform_buffers)
            .saturating_add(self.storage_textures)
            .saturating_add(self.sampled_textures)
    }
}

/// The workgroup (thread-group) tiling a compute kernel is launched with.
///
/// This is the `@workgroup_size` the `WESL` shader declares; the dispatch
/// divides the [`DispatchDomain`] extent by this tile to get the group count.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct WorkgroupSize {
    /// Threads along X.
    pub x: u32,
    /// Threads along Y (1 for 1D linear kernels).
    pub y: u32,
    /// Threads along Z (1 for 1D/2D kernels).
    pub z: u32,
}

impl WorkgroupSize {
    /// Number of invocations one workgroup contains (`x * y * z`).
    ///
    /// Saturating so an over-large declared tile can never overflow the linear
    /// invocation count [`linear_group_count`] divides against.
    #[must_use]
    pub fn invocations_per_group(self) -> u32 {
        self.x.saturating_mul(self.y).saturating_mul(self.z)
    }

    /// Returns `true` when every axis is non-zero, i.e. the tile can actually
    /// dispatch work. A zero axis would make [`Self::invocations_per_group`]
    /// zero and the dispatch a no-op, which is always a contract bug.
    #[must_use]
    pub fn is_nonzero(self) -> bool {
        self.x != 0 && self.y != 0 && self.z != 0
    }

    /// Returns `true` when the tile is a 3D brick (every axis `> 1`), used by
    /// the volumetric bakes over a 3D index space.
    #[must_use]
    pub fn is_brick(self) -> bool {
        self.x > 1 && self.y > 1 && self.z > 1
    }

    /// Returns `true` when this shader-declared tile fits the adapter's
    /// per-axis and total-invocation limits.
    #[must_use]
    pub fn fits(self, limits: ComputeWorkgroupLimits) -> bool {
        self.is_nonzero()
            && self.x <= limits.max_workgroup_size_x
            && self.y <= limits.max_workgroup_size_y
            && self.z <= limits.max_workgroup_size_z
            && u128::from(self.x)
                .saturating_mul(u128::from(self.y))
                .saturating_mul(u128::from(self.z))
                <= u128::from(limits.max_invocations_per_workgroup)
    }
}

/// Compute limits relevant to the fixed workgroup ABI used by the volumetric
/// cloud shaders. This mirrors the corresponding WebGPU limits without making
/// the architecture crate depend on `wgpu`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ComputeWorkgroupLimits {
    /// Maximum invocations in one compute workgroup.
    pub max_invocations_per_workgroup: u32,
    /// Maximum X dimension of one workgroup.
    pub max_workgroup_size_x: u32,
    /// Maximum Y dimension of one workgroup.
    pub max_workgroup_size_y: u32,
    /// Maximum Z dimension of one workgroup.
    pub max_workgroup_size_z: u32,
    /// Maximum workgroups in one dispatch dimension.
    pub max_workgroups_per_dimension: u32,
}

impl ComputeWorkgroupLimits {
    /// Creates a limit record from a live backend's compute limits.
    #[must_use]
    pub const fn new(
        max_invocations_per_workgroup: u32,
        max_workgroup_size_x: u32,
        max_workgroup_size_y: u32,
        max_workgroup_size_z: u32,
        max_workgroups_per_dimension: u32,
    ) -> Self {
        Self {
            max_invocations_per_workgroup,
            max_workgroup_size_x,
            max_workgroup_size_y,
            max_workgroup_size_z,
            max_workgroups_per_dimension,
        }
    }

    /// The WebGPU baseline used for backend-neutral planning tests.
    #[must_use]
    pub const fn webgpu_baseline() -> Self {
        Self::new(256, 256, 256, 64, 65_535)
    }

    /// Returns `true` when a dispatch's group counts fit the adapter's
    /// per-dimension dispatch limit.
    #[must_use]
    pub const fn dispatch_fits(self, groups: (u32, u32, u32)) -> bool {
        groups.0 <= self.max_workgroups_per_dimension
            && groups.1 <= self.max_workgroups_per_dimension
            && groups.2 <= self.max_workgroups_per_dimension
    }
}

/// Why a shader-declared volumetric workgroup cannot run on an adapter.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum WorkgroupSupportFailure {
    /// One of the declared axes is zero.
    ZeroAxis,
    /// The X axis exceeds the adapter limit.
    XAxis,
    /// The Y axis exceeds the adapter limit.
    YAxis,
    /// The Z axis exceeds the adapter limit.
    ZAxis,
    /// The product of the axes exceeds the adapter invocation limit.
    Invocations,
}

/// A kernel whose exact shader tile is not admitted by the live adapter.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct WorkgroupSupportError {
    /// Kernel that could not be scheduled.
    pub kernel: VolumetricKernel,
    /// Exact tile declared by that kernel's shader.
    pub workgroup: WorkgroupSize,
    /// Adapter limits used for the decision.
    pub limits: ComputeWorkgroupLimits,
    /// First failed capability check.
    pub failure: WorkgroupSupportFailure,
}

/// The shape of the index space a kernel is dispatched over.
///
/// The renderer reads the live extent for the matching shape from the frame
/// plan ([`super::pipeline`]) and turns it into a group count; the contract
/// layer only records which shape a kernel expects so the launch is sized
/// against the right magnitude.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum DispatchDomain {
    /// A 2D grid of weather-map texels (the semi-Lagrangian advection pass).
    WeatherTexel,
    /// A 3D voxel grid of the cloud-domain density cache (noise bake and
    /// density-field modelling composition).
    DensityVoxel,
    /// The small 3D multiple-scatter `LUT` (cosine x optical-depth x albedo).
    MultiscatterLut,
    /// A 2D grid of low-resolution ray-march tiles (checkerboard / quarter-res
    /// view integration and the octave-scatter resolve).
    ScreenTile,
    /// A 2D grid of light-space texels (the cloud-shadow / `AVSM` march that
    /// feeds the shared virtual shadow map).
    ShadowTexel,
    /// A 2D grid of full-resolution screen pixels (the temporal reprojection /
    /// upsample resolve that reconstructs the full-res cloud buffer).
    ScreenPixel,
}

impl DispatchDomain {
    /// Returns `true` when the domain is a 3D index space (voxel grid or the
    /// multi-scatter `LUT`), which the brick-tiled kernels launch over.
    #[must_use]
    pub fn is_volumetric(self) -> bool {
        matches!(
            self,
            DispatchDomain::DensityVoxel | DispatchDomain::MultiscatterLut
        )
    }
}

/// A fully described `GPU` compute dispatch for one volumetric pass.
///
/// This is the immutable contract the renderer consumes to build and record a
/// dispatch: the resource layout, the workgroup tiling, and the domain shape.
/// It carries no `GPU` handles — those are resolved when the backend lands.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct KernelDescriptor {
    /// The kernel this descriptor belongs to.
    pub kernel: VolumetricKernel,
    /// The bind-group resource counts the kernel declares.
    pub layout: BindGroupLayout,
    /// The workgroup tiling the kernel is launched with.
    pub workgroup: WorkgroupSize,
    /// The index-space shape the dispatch is sized against.
    pub domain: DispatchDomain,
}

/// Every `GPU` compute kernel the volumetric subsystem dispatches, in frame
/// order (design section 17, milestone M8: noise / modelling / ray-march /
/// scatter / cloud-shadow / upsample, plus the weather advection that feeds
/// modelling and the multi-scatter `LUT` bake that feeds scatter).
///
/// The passes map onto the `CPU` golden modules one-to-one: weather advection
/// ([`super::super::weather`]), the Perlin-Worley bake ([`super::super::noise`]),
/// density-field composition ([`super::super::modeling`]), the multi-scatter
/// `LUT` ([`super::super::multiscatter`]), the view ray-march
/// ([`super::super::raymarch`]), the octave-scatter resolve
/// ([`super::super::scatter`]), the light-space shadow march
/// ([`super::super::shadow`] / [`super::super::avsm`]), and the temporal
/// upsample ([`super::super::temporal`]).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum VolumetricKernel {
    /// Advect the weather map one step with the semi-Lagrangian back-trace, so
    /// coverage/type/precip evolve under the wind field.
    WeatherAdvect,
    /// Bake the Perlin-Worley base + detail noise into the 3D density cache the
    /// modelling and ray-march passes sample.
    NoiseBake,
    /// Compose the density field: coverage remap, cloud-type shape, height
    /// gradient and detail erosion into the cache the ray-march reads.
    Modeling,
    /// Pre-integrate the environment multiple-scatter `LUT` (cosine x depth x
    /// albedo) the scatter resolve gathers energy from.
    MultiscatterLutBake,
    /// Low-resolution view ray-march: adaptive step, empty-space skip, early
    /// out, accumulating single scattering and transmittance per tile.
    Raymarch,
    /// Octave-scatter resolve: fold the multi-scatter `LUT` and dual-lobe phase
    /// into the ray-march result to approximate multiple scattering.
    ScatterResolve,
    /// Light-space cloud-shadow / `AVSM` march producing the deep-shadow curve
    /// the shared virtual shadow map and god-ray injection consume.
    ShadowMarch,
    /// Temporal reprojection + upsample: reconstruct the full-resolution cloud
    /// buffer from the low-res ray-march and the reprojected history.
    Upsample,
}

impl VolumetricKernel {
    /// Every kernel, in a stable frame order, for descriptor-table iteration
    /// and exhaustiveness tests.
    pub const ALL: [VolumetricKernel; 8] = [
        VolumetricKernel::WeatherAdvect,
        VolumetricKernel::NoiseBake,
        VolumetricKernel::Modeling,
        VolumetricKernel::MultiscatterLutBake,
        VolumetricKernel::Raymarch,
        VolumetricKernel::ScatterResolve,
        VolumetricKernel::ShadowMarch,
        VolumetricKernel::Upsample,
    ];

    /// The stable `WESL` entry-point name the shader codegen emits for this
    /// kernel. Unique across kernels so the pipeline cache keys on it.
    #[must_use]
    pub fn wesl_entry_point(self) -> &'static str {
        match self {
            VolumetricKernel::WeatherAdvect => "volumetric_weather_advect",
            VolumetricKernel::NoiseBake => "volumetric_noise_bake",
            VolumetricKernel::Modeling => "volumetric_modeling",
            VolumetricKernel::MultiscatterLutBake => "volumetric_multiscatter_lut_bake",
            VolumetricKernel::Raymarch => "volumetric_raymarch",
            VolumetricKernel::ScatterResolve => "volumetric_scatter_resolve",
            VolumetricKernel::ShadowMarch => "volumetric_shadow_march",
            VolumetricKernel::Upsample => "volumetric_upsample",
        }
    }

    /// Selects this kernel's exact shader tile after checking live adapter
    /// limits. There is no silent smaller/larger fallback: changing a
    /// `@workgroup_size` requires a different compiled shader variant.
    pub fn select_workgroup(
        self,
        limits: ComputeWorkgroupLimits,
    ) -> Result<WorkgroupSize, WorkgroupSupportError> {
        let workgroup = self.descriptor().workgroup;
        let failure = if !workgroup.is_nonzero() {
            Some(WorkgroupSupportFailure::ZeroAxis)
        } else if workgroup.x > limits.max_workgroup_size_x {
            Some(WorkgroupSupportFailure::XAxis)
        } else if workgroup.y > limits.max_workgroup_size_y {
            Some(WorkgroupSupportFailure::YAxis)
        } else if workgroup.z > limits.max_workgroup_size_z {
            Some(WorkgroupSupportFailure::ZAxis)
        } else if u128::from(workgroup.x)
            .saturating_mul(u128::from(workgroup.y))
            .saturating_mul(u128::from(workgroup.z))
            > u128::from(limits.max_invocations_per_workgroup)
        {
            Some(WorkgroupSupportFailure::Invocations)
        } else {
            None
        };
        match failure {
            Some(failure) => Err(WorkgroupSupportError {
                kernel: self,
                workgroup,
                limits,
                failure,
            }),
            None => Ok(workgroup),
        }
    }

    /// Validates every shader tile in stable frame order.
    pub fn validate_workgroups(
        limits: ComputeWorkgroupLimits,
    ) -> Result<(), WorkgroupSupportError> {
        for kernel in Self::ALL {
            kernel.select_workgroup(limits)?;
        }
        Ok(())
    }

    /// Returns `true` when the pass writes a resource a later pass in the same
    /// frame reads (the bake/advection/march producers), so the frame plan must
    /// insert a barrier before its consumer. The two terminal resolves
    /// (`ScatterResolve` into the view buffer, `Upsample` into the full-res
    /// target) are consumed by downstream compositing, not by another
    /// volumetric pass, so they return `false`.
    #[must_use]
    pub fn produces_for_later_pass(self) -> bool {
        matches!(
            self,
            VolumetricKernel::WeatherAdvect
                | VolumetricKernel::NoiseBake
                | VolumetricKernel::Modeling
                | VolumetricKernel::MultiscatterLutBake
                | VolumetricKernel::Raymarch
                | VolumetricKernel::ShadowMarch
        )
    }

    /// The full dispatch contract for this kernel.
    ///
    /// The workgroup tiles are the exact shader ABI: the 3D density and `LUT`
    /// bakes use a 4x4x4 voxel brick, and the 2D screen / shadow passes use an
    /// 8x8 tile. Every descriptor binds at least one resource and has a
    /// non-zero tile, which the `CPU` tests enforce; live adapters are checked
    /// with [`Self::select_workgroup`].
    #[must_use]
    pub fn descriptor(self) -> KernelDescriptor {
        let brick = WorkgroupSize { x: 4, y: 4, z: 4 };
        let tile = WorkgroupSize { x: 8, y: 8, z: 1 };
        let (layout, workgroup, domain) = match self {
            VolumetricKernel::WeatherAdvect => (
                // Weather cell storage + wind uniform; samples the previous
                // weather map to back-trace.
                BindGroupLayout {
                    storage_buffers: 1,
                    uniform_buffers: 1,
                    storage_textures: 1,
                    sampled_textures: 1,
                },
                tile,
                DispatchDomain::WeatherTexel,
            ),
            VolumetricKernel::NoiseBake | VolumetricKernel::Modeling => (
                // NoiseBake writes the density cache from the tiling
                // Perlin-Worley atlases; Modeling reads that noise plus the
                // weather map and writes the composed density cache. Both bind
                // the same shape: two sampled textures, one param uniform and
                // the density-cache storage texture, over the voxel grid.
                BindGroupLayout {
                    storage_buffers: 0,
                    uniform_buffers: 1,
                    storage_textures: 1,
                    sampled_textures: 2,
                },
                brick,
                DispatchDomain::DensityVoxel,
            ),
            VolumetricKernel::MultiscatterLutBake => (
                // Writes the small 3D multi-scatter LUT; a uniform holds the
                // octave attenuation/contribution params.
                BindGroupLayout {
                    storage_buffers: 0,
                    uniform_buffers: 1,
                    storage_textures: 1,
                    sampled_textures: 0,
                },
                brick,
                DispatchDomain::MultiscatterLut,
            ),
            VolumetricKernel::Raymarch => (
                // Samples the density cache + shadow map + atmosphere LUT,
                // writes the low-res scattering/transmittance target; two
                // uniforms carry camera and the ray-march step policy.
                BindGroupLayout {
                    storage_buffers: 0,
                    uniform_buffers: 2,
                    storage_textures: 1,
                    sampled_textures: 3,
                },
                tile,
                DispatchDomain::ScreenTile,
            ),
            VolumetricKernel::ScatterResolve => (
                // Reads the low-res ray-march target + multi-scatter LUT, writes
                // the resolved scattering; a uniform carries the phase params.
                BindGroupLayout {
                    storage_buffers: 0,
                    uniform_buffers: 1,
                    storage_textures: 1,
                    sampled_textures: 2,
                },
                tile,
                DispatchDomain::ScreenTile,
            ),
            VolumetricKernel::ShadowMarch => (
                // Samples the density cache, writes the light-space cloud-shadow
                // map (AVSM curve); a uniform carries the sun transform.
                BindGroupLayout {
                    storage_buffers: 1,
                    uniform_buffers: 1,
                    storage_textures: 1,
                    sampled_textures: 1,
                },
                tile,
                DispatchDomain::ShadowTexel,
            ),
            VolumetricKernel::Upsample => (
                // Reads the low-res resolved target + previous-frame history,
                // writes the full-res cloud buffer; a uniform carries the
                // reprojection matrices and the history-clamp params.
                BindGroupLayout {
                    storage_buffers: 0,
                    uniform_buffers: 1,
                    storage_textures: 1,
                    sampled_textures: 2,
                },
                tile,
                DispatchDomain::ScreenPixel,
            ),
        };
        KernelDescriptor {
            kernel: self,
            layout,
            workgroup,
            domain,
        }
    }
}

/// Number of workgroups needed to cover `invocations` at `group` invocations
/// per group.
///
/// A saturating ceiling division: a zero group size or zero invocation count
/// yields zero groups (nothing to dispatch) rather than dividing by zero, and
/// the count never overflows.
#[must_use]
pub fn linear_group_count(invocations: u32, group: u32) -> u32 {
    if group == 0 || invocations == 0 {
        return 0;
    }
    let last = invocations - 1;
    (last / group) + 1
}

#[cfg(test)]
mod tests {
    use super::{
        linear_group_count, BindGroupLayout, ComputeWorkgroupLimits, DispatchDomain,
        VolumetricKernel, WorkgroupSize, WorkgroupSupportFailure,
    };
    use alloc::collections::BTreeSet;

    #[test]
    fn every_kernel_has_a_nonzero_workgroup() {
        for kernel in VolumetricKernel::ALL {
            let d = kernel.descriptor();
            assert!(
                d.workgroup.is_nonzero(),
                "{kernel:?} declared a zero workgroup axis"
            );
            assert!(d.workgroup.invocations_per_group() > 0);
        }
    }

    #[test]
    fn every_kernel_binds_at_least_one_resource() {
        for kernel in VolumetricKernel::ALL {
            assert!(
                kernel.descriptor().layout.total() > 0,
                "{kernel:?} bound no resources"
            );
        }
    }

    #[test]
    fn every_kernel_writes_at_least_one_target() {
        // Every volumetric pass produces a texture (density cache, LUT, low-res
        // target, shadow map, or full-res buffer); none is read-only.
        for kernel in VolumetricKernel::ALL {
            assert!(
                kernel.descriptor().layout.storage_textures > 0,
                "{kernel:?} wrote no storage texture"
            );
        }
    }

    #[test]
    fn descriptor_kernel_tag_matches_its_key() {
        for kernel in VolumetricKernel::ALL {
            assert_eq!(kernel.descriptor().kernel, kernel);
        }
    }

    #[test]
    fn entry_points_are_unique_and_prefixed() {
        let mut names = BTreeSet::new();
        for kernel in VolumetricKernel::ALL {
            let name = kernel.wesl_entry_point();
            assert!(name.starts_with("volumetric_"), "{kernel:?} bad prefix");
            assert!(names.insert(name), "duplicate entry point for {kernel:?}");
        }
        assert_eq!(names.len(), VolumetricKernel::ALL.len());
    }

    #[test]
    fn volumetric_bakes_are_bricks_and_screen_passes_are_tiles() {
        for kernel in VolumetricKernel::ALL {
            let d = kernel.descriptor();
            if d.domain.is_volumetric() {
                assert!(d.workgroup.is_brick(), "{kernel:?} 3D domain wants a brick");
            } else {
                assert_eq!(d.workgroup.z, 1, "{kernel:?} 2D domain wants z==1");
                assert!(d.workgroup.x > 1 && d.workgroup.y > 1);
            }
        }
    }

    #[test]
    fn only_terminal_resolves_are_not_producers() {
        for kernel in VolumetricKernel::ALL {
            let produces = kernel.produces_for_later_pass();
            let terminal = matches!(
                kernel,
                VolumetricKernel::ScatterResolve | VolumetricKernel::Upsample
            );
            assert_eq!(produces, !terminal, "{kernel:?} producer flag mismatch");
        }
    }

    #[test]
    fn descriptor_is_deterministic() {
        for kernel in VolumetricKernel::ALL {
            assert_eq!(kernel.descriptor(), kernel.descriptor());
        }
    }

    #[test]
    fn layout_total_saturates() {
        let layout = BindGroupLayout {
            storage_buffers: u32::MAX,
            uniform_buffers: 1,
            storage_textures: 1,
            sampled_textures: 1,
        };
        assert_eq!(layout.total(), u32::MAX);
    }

    #[test]
    fn invocations_per_group_saturates() {
        let tile = WorkgroupSize {
            x: u32::MAX,
            y: 2,
            z: 2,
        };
        assert_eq!(tile.invocations_per_group(), u32::MAX);
    }

    #[test]
    fn linear_group_count_is_saturating_ceil_div() {
        assert_eq!(linear_group_count(0, 64), 0);
        assert_eq!(linear_group_count(100, 0), 0);
        assert_eq!(linear_group_count(64, 64), 1);
        assert_eq!(linear_group_count(65, 64), 2);
        assert_eq!(linear_group_count(128, 64), 2);
        assert_eq!(linear_group_count(u32::MAX, 1), u32::MAX);
    }

    #[test]
    fn exact_shader_tiles_fit_the_webgpu_baseline() {
        let limits = ComputeWorkgroupLimits::webgpu_baseline();
        assert_eq!(VolumetricKernel::validate_workgroups(limits), Ok(()));
        for kernel in VolumetricKernel::ALL {
            let tile = kernel.select_workgroup(limits).unwrap();
            assert!(tile.fits(limits));
            assert_eq!(tile.invocations_per_group(), 64);
        }
    }

    #[test]
    fn policy_rejects_an_adapter_that_cannot_host_the_3d_tile() {
        let limits = ComputeWorkgroupLimits::new(32, 256, 256, 64, 65_535);
        let error = VolumetricKernel::NoiseBake
            .select_workgroup(limits)
            .unwrap_err();
        assert_eq!(error.failure, WorkgroupSupportFailure::Invocations);
        assert_eq!(error.workgroup, WorkgroupSize { x: 4, y: 4, z: 4 });
    }

    #[test]
    fn policy_checks_each_axis_before_invocation_count() {
        let limits = ComputeWorkgroupLimits::new(256, 8, 8, 2, 65_535);
        let error = VolumetricKernel::NoiseBake
            .select_workgroup(limits)
            .unwrap_err();
        assert_eq!(error.failure, WorkgroupSupportFailure::ZAxis);
    }

    #[test]
    fn dispatch_limit_is_explicit_and_independent_of_tile_support() {
        let limits = ComputeWorkgroupLimits::new(64, 8, 8, 4, 7);
        assert!(VolumetricKernel::validate_workgroups(limits).is_ok());
        assert!(limits.dispatch_fits((7, 7, 7)));
        assert!(!limits.dispatch_fits((8, 7, 7)));
    }

    #[test]
    fn domain_volumetric_classification() {
        assert!(DispatchDomain::DensityVoxel.is_volumetric());
        assert!(DispatchDomain::MultiscatterLut.is_volumetric());
        assert!(!DispatchDomain::ScreenTile.is_volumetric());
        assert!(!DispatchDomain::WeatherTexel.is_volumetric());
        assert!(!DispatchDomain::ShadowTexel.is_volumetric());
        assert!(!DispatchDomain::ScreenPixel.is_volumetric());
    }
}
