//! One physical scene allocation, with independently bounded storage views.
//!
//! The prefix also describes the live regions to a future fused traversal. The
//! existing trace and candidate kernels bind exact slices, so padding and spare
//! capacity can never become triangles or attribute records.

use super::{TraceGpuError, NODE_WORDS, TRIANGLE_WORDS};
use prism_render_architecture::ray_scene::RayHitAttributeRecord;

pub(super) const SCENE_PREFIX_WORDS: usize = 16;
const SCENE_MAGIC: u32 = 0x5053_434e;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct SceneRange {
    pub offset: u64,
    pub size: u64,
    pub capacity: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct PackedSceneLayout {
    pub ranges: [SceneRange; 3],
    pub size: u64,
}

impl PackedSceneLayout {
    pub fn new(
        sizes: [u64; 3],
        alignment: u32,
        binding_limit: u64,
        allocation_limit: u64,
    ) -> Result<Self, TraceGpuError> {
        let alignment = u64::from(alignment).max(4);
        if !alignment.is_power_of_two() {
            return Err(TraceGpuError::StorageBindingLimit);
        }
        for size in sizes {
            if size == 0 || size % 4 != 0 || size > binding_limit {
                return Err(TraceGpuError::StorageBindingLimit);
            }
        }
        // Prefer independently growing regions. At the allocation limit, drop
        // spare capacity before rejecting a scene that still fits exactly.
        for round_capacity in [true, false] {
            let mut cursor = (SCENE_PREFIX_WORDS * 4) as u64;
            let mut ranges = [SceneRange {
                offset: 0,
                size: 0,
                capacity: 0,
            }; 3];
            for (range, size) in ranges.iter_mut().zip(sizes) {
                let capacity = if round_capacity {
                    size.checked_next_power_of_two()
                        .ok_or(TraceGpuError::BufferSizeOverflow)?
                        .min(binding_limit)
                } else {
                    size
                };
                let offset = cursor
                    .checked_add(alignment - 1)
                    .ok_or(TraceGpuError::BufferSizeOverflow)?
                    & !(alignment - 1);
                cursor = offset
                    .checked_add(capacity)
                    .ok_or(TraceGpuError::BufferSizeOverflow)?;
                *range = SceneRange {
                    offset,
                    size,
                    capacity,
                };
            }
            // These are separate bindings. The whole allocation need only fit
            // max_buffer_size, not max_storage_buffer_binding_size.
            if cursor <= allocation_limit && cursor / 4 <= u64::from(u32::MAX) {
                return Ok(Self {
                    ranges,
                    size: cursor,
                });
            }
        }
        Err(TraceGpuError::StorageBindingLimit)
    }

    pub fn prefix(self, has_attributes: bool) -> [u32; SCENE_PREFIX_WORDS] {
        let [nodes, triangles, attributes] = self.ranges;
        [
            SCENE_MAGIC,
            1,
            SCENE_PREFIX_WORDS as u32,
            (self.size / 4) as u32,
            (nodes.offset / 4) as u32,
            (nodes.size / 4) as u32,
            (triangles.offset / 4) as u32,
            (triangles.size / 4) as u32,
            (attributes.offset / 4) as u32,
            (attributes.size / 4) as u32,
            (nodes.size / (NODE_WORDS * 4) as u64) as u32,
            (triangles.size / (TRIANGLE_WORDS * 4) as u64) as u32,
            if has_attributes {
                (attributes.size / (RayHitAttributeRecord::WORDS * 4) as u64) as u32
            } else {
                0
            },
            0,
            0,
            0,
        ]
    }
}

/// Use the canonical intersection/interpolation kernel with one scene binding.
/// The separate-view variant remains available when the allocation exceeds a
/// single binding's limit. Neither variant changes accepted scene contents.
pub(super) fn packed_trace_shader_source() -> String {
    let mut source = super::TRACE_WGSL.to_owned();
    for (slot, name) in [(4, "nodes"), (6, "triangles"), (8, "attributes")] {
        let read = format!("return {name}[i];");
        let length = format!("return arrayLength(&{name});");
        assert!(source.contains(&read) && source.contains(&length));
        source = source
            .replace(
                &read,
                &format!("return scene_words[scene_words[{slot}u]+i];"),
            )
            .replace(&length, &format!("return scene_words[{}u];", slot + 1));
    }
    for (binding, name) in [(0, "nodes"), (1, "triangles"), (2, "attributes")] {
        let declaration =
            format!("@group(0) @binding({binding}) var<storage, read> {name}: array<u32>;\n");
        assert!(source.contains(&declaration));
        source = source.replace(
            &declaration,
            if binding == 0 {
                "@group(0) @binding(0) var<storage, read> scene_words: array<u32>;\n"
            } else {
                ""
            },
        );
    }
    let dispatch = "let ri=gid.x;if(ri>=arrayLength(&rays)/12u){return;}";
    assert!(source.contains(dispatch));
    source = source.replace(
        dispatch,
        &format!("{dispatch}\nif(!packed_scene_valid()) {{clear_hit(ri*HIT_WORDS,2u);return;}}"),
    );
    source.push_str(&format!(
        r#"
fn packed_scene_valid()->bool {{
    let bound=arrayLength(&scene_words);
    if(bound<{SCENE_PREFIX_WORDS}u) {{return false;}}
    let total=scene_words[3u];
    if(scene_words[0u]!={SCENE_MAGIC}u || scene_words[1u]!=1u
        || scene_words[2u]!={SCENE_PREFIX_WORDS}u || total>bound
        || total<{SCENE_PREFIX_WORDS}u || scene_words[13u]!=0u
        || scene_words[14u]!=0u || scene_words[15u]!=0u) {{return false;}}
    var end={SCENE_PREFIX_WORDS}u;
    for(var region=0u;region<3u;region++) {{
        let offset=scene_words[4u+region*2u];
        let words=scene_words[5u+region*2u];
        if(offset<end || offset>total || words==0u || words>total-offset) {{return false;}}
        end=offset+words;
    }}
    return scene_words[5u]%12u==0u && scene_words[7u]%12u==0u
        && scene_words[9u]%40u==0u && scene_words[10u]>0u && scene_words[11u]>0u
        && scene_words[10u]==scene_words[5u]/12u
        && scene_words[11u]==scene_words[7u]/12u
        && (scene_words[12u]==0u || (scene_words[12u]==scene_words[9u]/40u
            && scene_words[12u]==scene_words[11u]));
}}
"#
    ));
    source
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_views_exclude_capacity_and_prefix_records_only_live_counts() {
        let layout = PackedSceneLayout::new([48, 144, 480], 256, 1024, 4096).unwrap();
        assert_eq!(layout.ranges.map(|r| r.offset), [256, 512, 768]);
        assert_eq!(layout.ranges.map(|r| r.capacity), [64, 256, 512]);
        assert_eq!(layout.ranges.map(|r| r.size), [48, 144, 480]);
        assert_eq!(layout.size, 1280);
        let words = layout.prefix(true);
        assert_eq!(&words[4..10], &[64, 12, 128, 36, 192, 120]);
        assert_eq!(&words[10..], &[1, 3, 3, 0, 0, 0]);
        assert_eq!(layout.prefix(false)[12], 0);
    }

    #[test]
    fn total_can_exceed_single_binding_limit_without_truncating_any_view() {
        let layout = PackedSceneLayout::new([768, 768, 768], 256, 1024, 4096).unwrap();
        assert!(layout.size > 1024);
        assert_eq!(layout.ranges.map(|r| r.size), [768; 3]);
        assert!(PackedSceneLayout::new([768; 3], 256, 1024, 2304).is_err());
        assert!(PackedSceneLayout::new([1028, 48, 160], 256, 1024, 4096).is_err());
    }

    #[test]
    fn drops_spare_capacity_before_rejecting_a_scene_near_the_allocation_limit() {
        let layout = PackedSceneLayout::new([960; 3], 256, 1024, 3300).unwrap();
        assert_eq!(layout.ranges.map(|r| r.capacity), [960; 3]);
        assert_eq!(layout.size, 3264);
        assert!(layout.ranges.iter().all(|r| r.offset % 256 == 0));
    }

    #[test]
    fn invalid_alignment_zero_and_overflow_are_rejected_before_allocation() {
        for (sizes, alignment, limit, allocation) in [
            ([48, 48, 160], 192, 1024, 4096),
            ([0, 48, 160], 256, 1024, 4096),
            ([49, 48, 160], 256, 1024, 4096),
            ([1 << 63, 48, 160], 256, u64::MAX, u64::MAX),
        ] {
            assert!(PackedSceneLayout::new(sizes, alignment, limit, allocation).is_err());
        }
    }
}
