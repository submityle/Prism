//! GPU-side production resource for the shared expensive-lobe budget.
//!
//! The resource owns the upload ABI and buffer, rather than leaving the CPU
//! `LobeSampleBudget` as an unconsumed settings value. The production resolve
//! inserts [`LobeSampleBudgetGpu::buffer`] at group 7 / binding 9; changing the
//! runtime quality or scale then changes the values visible to that shader
//! without a pipeline permutation.

use bevy_ecs::{prelude::*, world::FromWorld};
use bevy_render::{
    render_resource::{Buffer, BufferInitDescriptor, BufferUsages},
    renderer::{RenderDevice, RenderQueue},
};
use bytemuck::{Pod, Zeroable};
use prism_render_shading::{LobeSampleBudget, LobeSamplingPolicy, ShadingQuality};

use super::super::runtime::PrismShadingSettings;

/// The host representation imported by `shaders/lobe_budget.wesl`.
///
/// The first five words are the exact CPU budget order. The remaining words
/// make the block a 32-byte uniform and carry a monotonic revision plus the
/// expensive-lobe limit derived from the effective (possibly scaled) budget.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Pod, Zeroable)]
pub(crate) struct GpuLobeSampleBudget {
    pub(crate) sss_separable_taps: u32,
    pub(crate) sss_preintegration_steps: u32,
    pub(crate) translucency_profile_samples: u32,
    pub(crate) multiscatter_dir_samples: u32,
    pub(crate) multiscatter_march_samples: u32,
    pub(crate) total_samples: u32,
    pub(crate) revision: u32,
    pub(crate) max_full_lobes: u32,
}

impl GpuLobeSampleBudget {
    pub(crate) const fn from_budget(
        quality: ShadingQuality,
        budget: LobeSampleBudget,
        revision: u32,
    ) -> Self {
        Self {
            sss_separable_taps: budget.sss_separable_taps,
            sss_preintegration_steps: budget.sss_preintegration_steps,
            translucency_profile_samples: budget.translucency_profile_samples,
            multiscatter_dir_samples: budget.multiscatter_dir_samples,
            multiscatter_march_samples: budget.multiscatter_march_samples,
            total_samples: budget.total_samples(),
            revision,
            max_full_lobes: LobeSamplingPolicy::for_budget(quality, budget).max_full_lobes(),
        }
    }
}

/// GPU buffer for one effective runtime budget.
#[derive(Resource)]
pub(crate) struct LobeSampleBudgetGpu {
    buffer: Buffer,
    uploaded: GpuLobeSampleBudget,
    budget: LobeSampleBudget,
    revision: u32,
}

impl FromWorld for LobeSampleBudgetGpu {
    fn from_world(world: &mut World) -> Self {
        let device = world.resource::<RenderDevice>();
        let settings = PrismShadingSettings::default();
        let budget = settings.lobe_sample_budget();
        let uploaded = GpuLobeSampleBudget::from_budget(settings.shading_quality, budget, 0);
        let buffer = device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("prism expensive-lobe sample budget"),
            contents: bytemuck::bytes_of(&uploaded),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        });
        Self {
            buffer,
            uploaded,
            budget,
            revision: 0,
        }
    }
}

impl LobeSampleBudgetGpu {
    /// Uploads the effective budget exactly when its value changes.
    pub(crate) fn upload(
        &mut self,
        queue: &RenderQueue,
        quality: ShadingQuality,
        budget: LobeSampleBudget,
    ) -> bool {
        let max_full_lobes = LobeSamplingPolicy::for_budget(quality, budget).max_full_lobes();
        if self.budget == budget && self.uploaded.max_full_lobes == max_full_lobes {
            return false;
        }
        self.revision = self.revision.wrapping_add(1).max(1);
        self.uploaded = GpuLobeSampleBudget::from_budget(quality, budget, self.revision);
        queue.write_buffer(&self.buffer, 0, bytemuck::bytes_of(&self.uploaded));
        self.budget = budget;
        true
    }

    pub(crate) fn buffer(&self) -> &Buffer {
        &self.buffer
    }
}

/// Render-world producer: runtime quality -> clamped CPU budget -> GPU buffer.
pub(crate) fn prepare_lobe_sample_budget(
    settings: Res<PrismShadingSettings>,
    mut gpu: ResMut<LobeSampleBudgetGpu>,
    queue: Res<RenderQueue>,
) {
    let _ = gpu.upload(
        &queue,
        settings.shading_quality,
        settings.lobe_sample_budget(),
    );
}

#[cfg(test)]
mod tests {
    use std::mem::{offset_of, size_of};

    use prism_render_shading::{LobeSampleBudget, ShadingQuality};

    use super::GpuLobeSampleBudget;

    #[test]
    fn gpu_lobe_budget_abi_is_eight_words_with_policy_limit_last() {
        assert_eq!(size_of::<GpuLobeSampleBudget>(), 8 * size_of::<u32>());
        assert_eq!(offset_of!(GpuLobeSampleBudget, sss_separable_taps), 0);
        assert_eq!(offset_of!(GpuLobeSampleBudget, total_samples), 20);
        assert_eq!(offset_of!(GpuLobeSampleBudget, revision), 24);
        assert_eq!(offset_of!(GpuLobeSampleBudget, max_full_lobes), 28);
    }

    #[test]
    fn scaled_budget_changes_uploaded_expensive_lobe_limit() {
        let canonical = ShadingQuality::High.budget();
        let scaled = canonical.with_global_scale(0.5);
        let full = GpuLobeSampleBudget::from_budget(ShadingQuality::High, canonical, 7);
        let reduced = GpuLobeSampleBudget::from_budget(ShadingQuality::High, scaled, 8);

        assert_eq!(full.total_samples, canonical.total_samples());
        assert_eq!(full.max_full_lobes, u32::MAX);
        assert_eq!(reduced.total_samples, scaled.total_samples());
        assert_eq!(reduced.max_full_lobes, 1);
        assert!(reduced.total_samples < full.total_samples);
    }

    #[test]
    fn quality_is_part_of_the_uploaded_policy_even_for_the_same_budget() {
        let budget = LobeSampleBudget::for_quality(ShadingQuality::Medium);
        let medium = GpuLobeSampleBudget::from_budget(ShadingQuality::Medium, budget, 1);
        let high = GpuLobeSampleBudget::from_budget(ShadingQuality::High, budget, 2);

        assert_eq!(medium.total_samples, high.total_samples);
        assert_eq!(medium.max_full_lobes, 2);
        assert_eq!(high.max_full_lobes, 1);
    }
}
