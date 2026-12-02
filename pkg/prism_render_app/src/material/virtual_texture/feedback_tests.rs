use super::*;
use prism_render_driver_null::{NullDevice, NullInstance, NullQueue};
use prism_render_material::{MaterialSamplerPolicy, MaterialVtFormat};
use prism_render_runtime::RenderRuntime;
use std::sync::Mutex;

fn descriptor(texture: u32, width: u32, height: u32, page: u32) -> MaterialVtSourceDescriptor {
    MaterialVtSourceDescriptor::new(
        texture,
        width,
        height,
        1,
        page,
        (width.max(height).ilog2() + 1) as u8,
        MaterialVtFormat::Rgba8Unorm,
    )
    .unwrap()
}

fn bytes(records: &[[u32; 4]]) -> Vec<u8> {
    records
        .iter()
        .flat_map(|record| record.iter().flat_map(|word| word.to_le_bytes()))
        .collect()
}

struct OriginFixture {
    runtime: RenderRuntime<NullInstance>,
    owner: NativeMaterialVt<NullDevice>,
    sources: NativeVtSources,
    materials: RenderMaterials,
    image: prism_asset::AssetId<prism_image::Image>,
}

impl OriginFixture {
    fn new() -> Self {
        let runtime =
            RenderRuntime::headless(NullInstance::new(), rhi::Extent3d::new_2d(4, 4)).unwrap();
        let owner = NativeMaterialVt::new(
            &runtime,
            super::super::NativeVtConfig {
                page_size: 2,
                gutter_px: 1,
                tiles_per_row: 2,
                atlas_layers: 2,
                max_entries: 8,
                format: MaterialVtFormat::Rgba8Unorm,
            },
        )
        .unwrap();
        let image = prism_asset::AssetId::new(prism_asset::AssetIndex::from_parts(1, 1));
        let mut materials = RenderMaterials::new(4);
        let handle = materials.registry_mut().allocate().unwrap();
        let mut record = prism_render_material::fallback_material_record(handle, 1);
        record.textures = materials
            .resolve_textures(
                handle.index,
                [(11, crate::material::TextureRequest::Image(image))],
            )
            .unwrap();
        materials.publish(record).unwrap();
        let mut fixture = Self {
            runtime,
            owner,
            sources: NativeVtSources::default(),
            materials,
            image,
        };
        fixture.replace_source();
        fixture
    }

    fn replace_source(&mut self) {
        use prism_render_material::{MaterialVtSourceLayout, MaterialVtSourceSnapshot};
        let texture = self.materials.texture_slot(self.image).unwrap().index;
        let descriptor = descriptor(texture, 4, 4, 2);
        let layout = MaterialVtSourceLayout::new(descriptor).unwrap();
        let snapshot =
            MaterialVtSourceSnapshot::new(descriptor, vec![7; layout.byte_len() as usize]).unwrap();
        self.sources.insert(self.image, snapshot).unwrap();
    }

    fn origin(&self) -> NativeVtFeedbackOrigin {
        NativeVtScheduler::default()
            .feedback_origin(&self.runtime, &self.owner, &self.sources, &self.materials)
            .unwrap()
    }
}

fn working_page(x: u16) -> TexturePageKey {
    TexturePageKey {
        texture: 7,
        mip: 0,
        layer: 0,
        x,
        y: 0,
    }
}

#[test]
fn working_set_unions_rotating_batches_and_preserves_observation_frames() {
    let fixture = OriginFixture::new();
    let origin = fixture.origin();
    let mut working = FeedbackWorkingSet::default();
    assert!(working.set_origin(Some(origin.clone())));
    assert!(working.merge(&origin, 1, 2, [working_page(2), working_page(0)]));
    assert!(working.merge(&origin, 2, 3, [working_page(1), working_page(2)]));
    assert_eq!(
        working.demand(),
        vec![working_page(0), working_page(1), working_page(2)]
    );
    assert_eq!(working.pages[&working_page(0)], 1);
    assert_eq!(working.pages[&working_page(2)], 2);
    assert!(
        !working.set_origin(Some(fixture.origin())),
        "equal origin must keep aggregate"
    );
    assert!(working.merge(&origin, 3, 3, []));
    assert_eq!(
        working.pages[&working_page(0)],
        1,
        "empty batches do not refresh old pages"
    );
    assert!(!working.expire(33), "exactly 32 frames remains eligible");
    assert!(working.expire(34));
    assert_eq!(working.demand(), vec![working_page(1), working_page(2)]);
    assert!(
        working.expire(35),
        "TTL must expire even without another readback"
    );
    assert!(working.demand().is_empty());
    assert_eq!(working.origin.as_ref(), Some(&origin));
    assert!(
        !working.merge(&origin, 1, 35, [working_page(0)]),
        "delayed tickets cannot resurrect expired observations"
    );
}

#[test]
fn quiet_rotating_batches_keep_the_same_sorted_working_demand() {
    let fixture = OriginFixture::new();
    let origin = fixture.origin();
    let mut working = FeedbackWorkingSet::default();
    working.set_origin(Some(origin.clone()));
    working.merge(
        &origin,
        0,
        0,
        [working_page(0), working_page(1), working_page(2)],
    );
    let expected = working.demand();
    for frame in 1..96 {
        assert!(!working.set_origin(Some(fixture.origin())));
        assert!(!working.expire(frame));
        assert!(working.merge(&origin, frame, frame, [working_page((frame % 3) as u16)]));
        assert_eq!(
            working.demand(),
            expected,
            "quiet demand must not depend on this frame's subset"
        );
        assert_eq!(working.origin.as_ref(), Some(&origin));
        assert_eq!(working.pages.len(), working.oldest.len());
    }
}

#[test]
fn working_set_eviction_is_bounded_oldest_first_and_order_independent() {
    let origin = OriginFixture::new().origin();
    let mut forward = FeedbackWorkingSet::default();
    let mut reverse = FeedbackWorkingSet::default();
    let initial: Vec<_> = (0..MAX_NATIVE_VT_FEEDBACK as u16)
        .map(working_page)
        .collect();
    for working in [&mut forward, &mut reverse] {
        working.set_origin(Some(origin.clone()));
        assert!(working.merge(&origin, 1, 1, initial.iter().copied()));
        assert!(working.merge(&origin, 2, 2, [working_page(0)]));
    }
    let next: Vec<_> = (MAX_NATIVE_VT_FEEDBACK as u16..MAX_NATIVE_VT_FEEDBACK as u16 + 32)
        .map(working_page)
        .collect();
    forward.merge(&origin, 3, 3, next.iter().copied());
    reverse.merge(&origin, 3, 3, next.iter().rev().copied());
    assert_eq!(forward.pages, reverse.pages);
    assert_eq!(forward.oldest, reverse.oldest);
    assert_eq!(forward.pages.len(), MAX_NATIVE_VT_FEEDBACK);
    assert_eq!(forward.oldest.len(), MAX_NATIVE_VT_FEEDBACK);
    assert_eq!(
        forward.pages[&working_page(0)],
        2,
        "refreshed page survives older pages"
    );
    assert!((1..=32).all(|x| !forward.pages.contains_key(&working_page(x))));

    // Equal-age truncation also uses the key, not iterator order.
    let ties: Vec<_> = (0..MAX_NATIVE_VT_FEEDBACK as u16 + 32)
        .map(working_page)
        .collect();
    forward.set_origin(None);
    reverse.set_origin(None);
    forward.set_origin(Some(origin.clone()));
    reverse.set_origin(Some(origin.clone()));
    for chunk in ties.chunks(32) {
        forward.merge(&origin, 4, 4, chunk.iter().copied());
    }
    for chunk in ties.rchunks(32) {
        reverse.merge(&origin, 4, 4, chunk.iter().rev().copied());
    }
    assert_eq!(forward.pages, reverse.pages);
    assert_eq!(forward.pages.len(), MAX_NATIVE_VT_FEEDBACK);
    assert_eq!(
        forward.pages.first_key_value().unwrap().0,
        &working_page(32)
    );
}

#[test]
fn working_set_origin_changes_clear_pages_and_never_restamp_stale_demand() {
    let mut fixture = OriginFixture::new();
    let mut working = FeedbackWorkingSet::default();
    let mut old = fixture.origin();
    working.set_origin(Some(old.clone()));
    for change in 0..4 {
        assert!(working.merge(&old, 1, 1, [working_page(0)]));
        match change {
            0 => fixture.replace_source(),
            1 => fixture.owner.recreate_for_device(&fixture.runtime).unwrap(),
            2 => {
                // A live heap cannot be resized. Replace its owning registry,
                // then re-admit the same logical image reference on that heap.
                let mut materials = RenderMaterials::new(4);
                let handle = materials.registry_mut().allocate().unwrap();
                let mut record = prism_render_material::fallback_material_record(handle, 1);
                record.textures = materials
                    .resolve_textures(
                        handle.index,
                        [(11, crate::material::TextureRequest::Image(fixture.image))],
                    )
                    .unwrap();
                materials.publish(record).unwrap();
                fixture.materials = materials;
            }
            _ => {
                fixture.runtime.recover_device().unwrap();
                fixture.owner.recreate_for_device(&fixture.runtime).unwrap();
            }
        }
        let current = fixture.origin();
        assert_ne!(old, current, "origin identity change {change}");
        assert!(working.set_origin(Some(current.clone())));
        assert!(working.pages.is_empty());
        assert!(working.oldest.is_empty());
        assert!(!working.merge(&old, 1, 2, [working_page(0)]));
        assert!(working.merge(&current, 2, 2, [working_page(1)]));
        assert_eq!(working.demand(), vec![working_page(1)]);
        old = current;
    }
    assert!(
        working.set_origin(None),
        "missing owner/sources clears the aggregate"
    );
    assert!(!working.merge(&old, 3, 3, [working_page(2)]));
    assert!(working.pages.is_empty());
}

#[test]
fn parser_sorts_identical_demand_independently_of_row_rotation() {
    let sources = BTreeMap::from([(7, descriptor(7, 20, 12, 4)), (9, descriptor(9, 12, 36, 4))]);
    let a = [[9, 1, 0, 2], [7, 0, 4, 2], [7, 2, 0, 0], [9, 1, 0, 2]];
    let b = [[7, 2, 0, 0], [9, 1, 0, 2], [7, 0, 4, 2], [7, 2, 0, 0]];
    let (a, rejected) = parse_feedback(&[bytes(&a)], a.len(), &sources).unwrap();
    let (b, _) = parse_feedback(&[bytes(&b)], b.len(), &sources).unwrap();
    assert_eq!(rejected, 0);
    assert_eq!(
        a, b,
        "quiet demand identity must not depend on traversal order"
    );
    assert_eq!(a.len(), 3);
    assert!(a.windows(2).all(|pair| pair[0] < pair[1]));
}

#[test]
fn parser_rejects_unknown_stale_extent_mips_and_coordinates() {
    let sources = BTreeMap::from([(7, descriptor(7, 20, 12, 4))]);
    let records = [
        [NO_VIRTUAL_TEXTURE, u32::MAX, u32::MAX, u32::MAX], // ordinary background
        [PORTABLE_TEXTURE_ATLAS, 0, 0, 0],
        [99, 0, 0, 0], // missing/replaced source
        [7, 5, 0, 0],  // past full floor mip chain
        [7, 0, 5, 0],  // x == pages_x
        [7, 0, 0, 3],  // y == pages_y
        [7, 1, 3, 0],  // correct mip-specific bound is ceil(10/4)=3
        [7, 0, 65536, 0],
        [7, 32, 0, 0], // checked before shift
        [7, 4, 0, 0],  // legitimate 1x1 tail
    ];
    let (pages, rejected) = parse_feedback(&[bytes(&records)], records.len(), &sources).unwrap();
    assert_eq!(rejected, 8);
    assert_eq!(
        pages,
        vec![TexturePageKey {
            texture: 7,
            mip: 4,
            layer: 0,
            x: 0,
            y: 0
        }]
    );
}

#[test]
fn parser_enforces_exact_payload_and_fixed_budget_before_decoding() {
    let sources = BTreeMap::new();
    assert!(parse_feedback(&[], 1, &sources).is_err());
    assert!(parse_feedback(&[vec![0; 15]], 1, &sources).is_err());
    assert!(parse_feedback(&[vec![0; 32]], 1, &sources).is_err());
    assert!(parse_feedback(&[vec![], vec![]], 1, &sources).is_err());
    assert!(parse_feedback(&[vec![]], 0, &sources).is_err());
    assert!(parse_feedback(&[vec![]], MAX_NATIVE_VT_FEEDBACK + 1, &sources).is_err());
    let background = vec![255; MAX_NATIVE_VT_FEEDBACK * RECORD_BYTES];
    assert_eq!(
        parse_feedback(&[background], MAX_NATIVE_VT_FEEDBACK, &sources).unwrap(),
        (vec![], 0)
    );
}

fn pixel_index(sample: u32, pixels: u32, samples: u32, phase: u32) -> u32 {
    let start = sample * (pixels / samples) + sample * (pixels % samples) / samples;
    let end = (sample + 1) * (pixels / samples) + (sample + 1) * (pixels % samples) / samples;
    let span = end - start;
    let center = span / 2;
    let shift = phase % span;
    start
        + if shift >= span - center {
            shift - (span - center)
        } else {
            shift + center
        }
}

#[test]
fn samples_span_entire_target_without_product_overflow() {
    for (width, height) in [(8, 8), (16, 12), (32, 32), (16384, 16384), (u32::MAX, 1)] {
        let plan = plan_samples(&[[width, height]], 6, 7);
        assert_eq!(plan.len(), 1);
        let sample = plan[0];
        assert!(sample.slots as usize <= MAX_NATIVE_VT_FEEDBACK);
        assert_eq!(
            sample.slots,
            sample.samples * sample.lanes * RECORDS_PER_LANE as u32
        );
        let pixels = u64::from(width) * u64::from(height);
        let selected: Vec<_> = (0..sample.samples)
            .map(|i| pixel_index(i, pixels as u32, sample.samples, sample.sample_phase))
            .collect();
        assert!(selected.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(u64::from(*selected.last().unwrap()) < pixels);
        assert!(u64::from(*selected.last().unwrap()) >= pixels / 2);
        if pixels * 6 * RECORDS_PER_LANE as u64 <= MAX_NATIVE_VT_FEEDBACK as u64 {
            assert_eq!(
                u64::from(sample.samples),
                pixels,
                "small fixtures sample every pixel"
            );
        }
    }
}

#[test]
fn sample_phase_visits_every_pixel_in_32_square_six_row_regression() {
    let mut seen = BTreeSet::new();
    let mut shape = None;
    for frame in 0..13 {
        let sampling = plan_samples(&[[32, 32]], 6, frame)[0];
        assert_eq!(sampling.samples, 85);
        assert_eq!(sampling.slots, 4080);
        let current = (sampling.samples, sampling.slots, sampling.lanes);
        assert_eq!(*shape.get_or_insert(current), current);
        assert_eq!(sampling.sample_phase, frame as u32);
        for sample in 0..sampling.samples {
            let pixel = pixel_index(sample, 1024, sampling.samples, sampling.sample_phase);
            let start = u64::from(sample) * 1024 / u64::from(sampling.samples);
            let end = u64::from(sample + 1) * 1024 / u64::from(sampling.samples);
            assert!(u64::from(pixel) >= start && u64::from(pixel) < end);
            seen.insert(pixel);
        }
    }
    assert_eq!(
        seen.len(),
        1024,
        "all pixels are covered within the 32-frame TTL"
    );
}

#[test]
fn stratum_rotation_stays_in_bounds_at_u32_pixel_limit() {
    for samples in [1, 2, 85, 512] {
        for phase in [0, 1, u32::MAX / 2, u32::MAX] {
            for sample in 0..samples {
                let pixel = pixel_index(sample, u32::MAX, samples, phase);
                let start = u64::from(sample) * u64::from(u32::MAX) / u64::from(samples);
                let end = u64::from(sample + 1) * u64::from(u32::MAX) / u64::from(samples);
                assert!(u64::from(pixel) >= start && u64::from(pixel) < end);
            }
        }
    }
}

#[test]
fn large_row_sweeps_do_not_lock_rows_to_one_pixel_phase() {
    let rows = MAX_NATIVE_VT_FEEDBACK as u32 / RECORDS_PER_LANE as u32 + 1;
    for frame in [
        0,
        1,
        u64::from(rows) - 1,
        u64::from(rows),
        u64::from(rows) + 1,
    ] {
        let sample = plan_samples(&[[2, 1]], rows, frame)[0];
        assert_eq!(sample.row_phase, (frame % u64::from(rows)) as u32);
        assert_eq!(sample.sample_phase, ((frame / u64::from(rows)) % 2) as u32);
    }
}

#[test]
fn multiview_union_uses_disjoint_output_ranges_with_one_global_budget() {
    let extents = [[8, 8], [16, 12], [32, 32]];
    let plan = plan_samples(&extents, 6, 9);
    assert_eq!(plan.len(), 3);
    assert_eq!(plan[0].offset, 0);
    for pair in plan.windows(2) {
        assert_eq!(pair[0].offset + pair[0].slots, pair[1].offset);
    }
    assert!(plan.iter().map(|s| s.slots as usize).sum::<usize>() <= MAX_NATIVE_VT_FEEDBACK);
    assert!(plan.iter().all(|s| s.samples > 0 && s.lanes == 6));
    assert!(plan.iter().all(|s| s.slots % RECORDS_PER_LANE as u32 == 0));
    assert!(plan_samples(&[], 6, 0).is_empty());
    assert!(plan_samples(&[[1, 1]], 0, 0).is_empty());
}

#[test]
fn oversized_material_rows_and_view_counts_rotate_without_increasing_budget() {
    let rows = MAX_NATIVE_VT_FEEDBACK as u32 + 11;
    let mut seen = BTreeSet::new();
    for frame in 0..rows as u64 {
        let sample = plan_samples(&[[1, 1]], rows, frame)[0];
        assert_eq!(sample.slots as usize, MAX_NATIVE_VT_FEEDBACK);
        for lane in 0..sample.lanes {
            seen.insert((sample.row_phase % rows + lane) % rows);
        }
    }
    assert_eq!(seen.len(), rows as usize, "every row remains eligible");
    let lane_budget = MAX_NATIVE_VT_FEEDBACK / RECORDS_PER_LANE;
    let views = vec![[1, 1]; lane_budget + 1];
    let first = plan_samples(&views, 1, 0);
    let next = plan_samples(&views, 1, 1);
    assert_eq!(first.len(), lane_budget);
    assert_eq!(next.len(), lane_budget);
    assert_eq!(first[0].view, 0);
    assert_eq!(next.last().unwrap().view, lane_budget);
}

#[test]
fn rotating_views_advance_rows_per_view_without_periodic_starvation() {
    let count = MAX_NATIVE_VT_FEEDBACK / RECORDS_PER_LANE;
    // With frame-based row rotation and equal view/row periods each view
    // would permanently miss the same half of its rows.
    let views = vec![[1, 1]; count * 2];
    let rows = views.len() as u32;
    let mut seen = vec![BTreeSet::new(); views.len()];
    for frame in 0..views.len() as u64 * 2 {
        let plan = plan_samples(&views, rows, frame);
        assert_eq!(
            plan.iter().map(|s| s.slots as usize).sum::<usize>(),
            MAX_NATIVE_VT_FEEDBACK
        );
        for sample in plan {
            assert_eq!(sample.lanes, 1);
            seen[sample.view].insert(sample.row_phase);
        }
    }
    assert!(seen
        .iter()
        .all(|rows_seen| rows_seen.len() == rows as usize));
}

#[test]
fn row_rotation_survives_u32_frame_rollover_without_resetting() {
    let rows = 521;
    let first = plan_samples(&[[1, 1]], rows, u64::from(u32::MAX));
    let next = plan_samples(&[[1, 1]], rows, u64::from(u32::MAX) + 1);
    assert_eq!(next[0].row_phase, (first[0].row_phase + 1) % rows);
}

#[test]
fn generated_shader_constants_follow_canonical_material_schema() {
    let source = feedback_shader();
    assert!(!source.contains('$'));
    for (name, expected) in [
        ("HEADER_WORDS", size_of::<GpuMaterialHeader>() / 4),
        (
            "HEADER_ACTIVE",
            offset_of!(GpuMaterialHeader, is_active) / 4,
        ),
        (
            "HEADER_OFFSET",
            offset_of!(GpuMaterialHeader, texture_offset) / 4,
        ),
        (
            "HEADER_COUNT",
            offset_of!(GpuMaterialHeader, texture_count) / 4,
        ),
        ("ROW_WORDS", size_of::<GpuMaterialTexture>() / 4),
        (
            "ROW_ID",
            offset_of!(GpuMaterialTexture, virtual_texture_id) / 4,
        ),
        (
            "ROW_WIDTH",
            offset_of!(GpuMaterialTexture, virtual_texture_width) / 4,
        ),
        (
            "ROW_HEIGHT",
            offset_of!(GpuMaterialTexture, virtual_texture_height) / 4,
        ),
        (
            "ROW_PAGE_SIZE",
            offset_of!(GpuMaterialTexture, virtual_texture_page_size) / 4,
        ),
        (
            "ROW_SAMPLER_FLAGS",
            offset_of!(GpuMaterialTexture, sampler_flags) / 4,
        ),
        (
            "ROW_SAMPLER_LOD_MIN",
            offset_of!(GpuMaterialTexture, sampler_lod_min) / 4,
        ),
        (
            "ROW_SAMPLER_LOD_MAX",
            offset_of!(GpuMaterialTexture, sampler_lod_max) / 4,
        ),
        (
            "ROW_SAMPLER_ANISOTROPY",
            offset_of!(GpuMaterialTexture, sampler_anisotropy) / 4,
        ),
        ("RECORDS_PER_LANE", RECORDS_PER_LANE),
    ] {
        assert!(
            source.contains(&format!("const {name}: u32 = {expected}u;")),
            "{name}"
        );
    }
    assert_eq!(size_of::<GpuMaterialHeader>() % 4, 0);
    assert_eq!(size_of::<GpuMaterialTexture>(), 12 * size_of::<u32>());
    assert_eq!(source.matches("var<storage,").count(), 4);
    assert_eq!(
        shader_word_constant("OPTICAL_TEXTURE_COUNT_WORD"),
        DIRECTIONAL_PARAMETER_TEXTURE_COUNT_WORD
    );
    assert_eq!(
        shader_word_constant("HEADER_OPTICAL_OFFSET"),
        offset_of!(GpuMaterialHeader, optical_parameter_offset) / 4
    );
    assert_eq!(
        shader_word_constant("HEADER_OPTICAL_SIZE"),
        offset_of!(GpuMaterialHeader, optical_parameter_size) / 4
    );
    assert_eq!(source.matches("texture_2d<").count(), 2);
}

/// Read using the generated shader schema, rather than known numeric offsets.
fn shader_word_constant(name: &str) -> usize {
    feedback_shader()
        .lines()
        .find_map(|line| {
            line.strip_prefix(&format!("const {name}: u32 = "))?
                .strip_suffix("u;")?
                .parse()
                .ok()
        })
        .unwrap()
}

#[test]
fn raw_shader_row_addressing_tracks_nonzero_material_and_texture_offsets() {
    let mut headers = vec![GpuMaterialHeader::default(); 4];
    headers[2].is_active = 1;
    headers[2].texture_offset = 3;
    headers[2].texture_count = 2;
    let mut rows = vec![GpuMaterialTexture::default(); 6];
    rows[4].virtual_texture_id = 91;
    rows[4].virtual_texture_width = 20;
    rows[4].virtual_texture_height = 12;
    rows[4].virtual_texture_page_size = 4;
    rows[4].sampler_flags = 0x75;
    rows[4].sampler_lod_min = 1.25_f32.to_bits();
    rows[4].sampler_lod_max = 3.5_f32.to_bits();
    rows[4].sampler_anisotropy = 8;
    let h: &[u32] = bytemuck::cast_slice(&headers);
    let r: &[u32] = bytemuck::cast_slice(&rows);
    let base = 2 * shader_word_constant("HEADER_WORDS");
    assert_eq!(h[base + shader_word_constant("HEADER_ACTIVE")], 1);
    let offset = h[base + shader_word_constant("HEADER_OFFSET")];
    let count = h[base + shader_word_constant("HEADER_COUNT")];
    // Phase 1, lane 0 selects the second real row of this material.
    let row = (offset + 1 % count) as usize * shader_word_constant("ROW_WORDS");
    assert_eq!(r[row + shader_word_constant("ROW_ID")], 91);
    assert_eq!(r[row + shader_word_constant("ROW_WIDTH")], 20);
    assert_eq!(r[row + shader_word_constant("ROW_HEIGHT")], 12);
    assert_eq!(r[row + shader_word_constant("ROW_PAGE_SIZE")], 4);
    assert_eq!(r[row + shader_word_constant("ROW_SAMPLER_FLAGS")], 0x75);
    assert_eq!(
        r[row + shader_word_constant("ROW_SAMPLER_LOD_MIN")],
        1.25_f32.to_bits()
    );
    assert_eq!(
        r[row + shader_word_constant("ROW_SAMPLER_LOD_MAX")],
        3.5_f32.to_bits()
    );
    assert_eq!(r[row + shader_word_constant("ROW_SAMPLER_ANISOTROPY")], 8);
}

const EMPTY_LANE: [[u32; 4]; RECORDS_PER_LANE] = [[NO_VIRTUAL_TEXTURE, 0, 0, 0]; RECORDS_PER_LANE];

// Golden records are explicit, including unused slots. No CPU copy of the
// shader's sampling algorithm can stand in for executing feedback.wgsl.
fn expected_lane(taps: &[(usize, u32, u32, u32)]) -> [[u32; 4]; RECORDS_PER_LANE] {
    let mut records = EMPTY_LANE;
    for &(slot, mip, x, y) in taps {
        records[slot] = [7, mip, x, y];
    }
    records
}

fn feedback_row(flags: u32, low: f32, high: f32) -> GpuMaterialTexture {
    GpuMaterialTexture {
        virtual_texture_id: 7,
        virtual_texture_width: 32,
        virtual_texture_height: 32,
        virtual_texture_page_size: 4,
        sampler_flags: flags,
        sampler_lod_min: low.to_bits(),
        sampler_lod_max: high.to_bits(),
        ..Default::default()
    }
}

struct ShaderFixture {
    device: Arc<prism_render_driver_wgpu::WgpuDevice>,
    queue: prism_render_driver_wgpu::WgpuQueue,
    buffers: MaterialParameterBuffers,
    target: RenderTarget,
    batch: Arc<Batch<prism_render_driver_wgpu::WgpuDevice>>,
}

impl ShaderFixture {
    #[expect(
        clippy::print_stderr,
        reason = "report physical GPU admission or explicit skips"
    )]
    fn new() -> Option<Self> {
        use prism_render_driver_wgpu::{require_hardware_gpu, HardwareDeviceError, WgpuInstance};
        let (device, queue) = match WgpuInstance::new().request_default_hardware_device() {
            Ok(pair) => pair,
            Err(HardwareDeviceError::NoAdapter) => {
                assert!(
                    !require_hardware_gpu(),
                    "physical GPU required for VT feedback"
                );
                eprintln!("SKIPPED VT feedback shader: no physical GPU");
                return None;
            }
            Err(HardwareDeviceError::NonHardware(evidence)) => {
                assert!(!require_hardware_gpu(), "physical GPU required: {evidence}");
                eprintln!("SKIPPED VT feedback shader: {evidence}");
                return None;
            }
            Err(HardwareDeviceError::Device(error)) => panic!("physical GPU device: {error}"),
        };
        eprintln!("VT feedback GPU: {:?}", device.wgpu_adapter().get_info());
        let device = Arc::new(device);
        let buffers =
            MaterialParameterBuffers::new_owned(device.clone(), 4, 8, 8, rhi::BufferUsages::NONE);
        let target = RenderTarget::new(&*device, rhi::Extent3d::new_2d(1, 1));
        let snapshot = buffers.snapshot().unwrap();
        let sampling = plan_samples(&[[1, 1]], 1, 0);
        let key = BatchKey::new(&snapshot, &[target], &sampling);
        let pipeline = Arc::new(Pipeline::new(device.clone(), 0));
        let batch = Arc::new(Batch::new(
            pipeline,
            snapshot,
            key,
            &[target],
            &sampling,
            RECORDS_PER_LANE,
        ));
        Some(Self {
            device,
            queue,
            buffers,
            target,
            batch,
        })
    }

    fn sample(&self, row: GpuMaterialTexture, data: [f32; 4]) -> Vec<[u32; 4]> {
        self.sample_material(2, row, data)
    }

    fn sample_material(
        &self,
        material: u32,
        row: GpuMaterialTexture,
        data: [f32; 4],
    ) -> Vec<[u32; 4]> {
        use prism_render_architecture::particle::half_float_f16::f32_to_f16_bits;
        let snapshot = self.buffers.snapshot().unwrap();
        // Nonzero material ID and texture offset exercise the actual raw ABI.
        let mut headers = [GpuMaterialHeader::default(); 4];
        headers[material as usize].is_active = 1;
        headers[material as usize].texture_offset = 3;
        headers[material as usize].texture_count = 1;
        let mut rows = [GpuMaterialTexture::default(); 8];
        rows[3] = row;
        self.queue
            .write_buffer(snapshot.headers(), 0, bytemuck::cast_slice(&headers));
        self.queue
            .write_buffer(snapshot.textures(), 0, bytemuck::cast_slice(&rows));
        let write = |texture, data: &[u8], stride| {
            self.queue.write_texture(
                rhi::TextureWrite {
                    texture,
                    mip_level: 0,
                    origin: [0; 3],
                    size: rhi::Extent3d::new_2d(1, 1),
                },
                data,
                rhi::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(stride),
                    rows_per_image: Some(1),
                },
            )
        };
        write(self.target.surface_id_texture(), &material.to_le_bytes(), 4);
        write(
            self.target.surface_data_texture(),
            bytemuck::cast_slice(&data.map(f32_to_f16_bits)),
            8,
        );
        let sampling = plan_samples(&[[1, 1]], 1, 0);
        self.batch
            .write_uniforms(&[self.target], &sampling, &self.queue);
        let recorded = self
            .batch
            .graph(&[self.target], &sampling)
            .execute(&*self.device, &self.queue)
            .unwrap();
        // Use the production asynchronous ticket and its unchanged byte cap.
        let mut ticket = self
            .queue
            .request_buffer_readback(
                &[rhi::BufferReadbackRange {
                    buffer: self.batch.output.unwrap(),
                    offset: 0,
                    size: (RECORDS_PER_LANE * RECORD_BYTES) as u64,
                }],
                (MAX_NATIVE_VT_FEEDBACK * RECORD_BYTES) as u64,
            )
            .unwrap();
        // Waiting is confined to this hardware test; production only polls.
        assert!(self.queue.wait_idle());
        let ranges = ticket
            .try_complete()
            .unwrap()
            .expect("GPU ticket completed after wait");
        assert_eq!(ranges.len(), 1);
        assert_eq!(ranges[0].len(), RECORDS_PER_LANE * RECORD_BYTES);
        let records = ranges[0]
            .chunks_exact(RECORD_BYTES)
            .map(|record| {
                core::array::from_fn(|i| {
                    u32::from_le_bytes(record[i * 4..i * 4 + 4].try_into().unwrap())
                })
            })
            .collect();
        recorded.release(&*self.device);
        records
    }
}

impl Drop for ShaderFixture {
    fn drop(&mut self) {
        assert!(self.queue.wait_idle());
        self.target.destroy(&*self.device);
    }
}

#[test]
fn gpu_feedback_ignores_cleared_pixels_with_active_material_zero() {
    let Some(fixture) = ShaderFixture::new() else {
        return;
    };
    for material in [0, 2] {
        assert_eq!(
            fixture.sample_material(material, feedback_row(0, 0.0, 32.0), [0.0; 4]),
            EMPTY_LANE,
            "background and coverage holes must not request an active material {material}",
        );
        assert_eq!(
            fixture.sample_material(
                material,
                feedback_row(0, 0.0, 32.0),
                [0.0, 0.0, 0.0, 1.0 / 32.0]
            ),
            expected_lane(&[(0, 0, 0, 0)]),
            "real UV zero must remain eligible, including material {material}",
        );
    }
}

#[test]
fn gpu_feedback_requests_sampler_texels_mips_and_neighbor_pages() {
    let Some(fixture) = ShaderFixture::new() else {
        return;
    };
    let center = [0.5, 0.5, 0.0, 1.0 / 32.0]; // raw LOD zero
    let four = expected_lane(&[(0, 0, 3, 3), (1, 0, 4, 3), (2, 0, 3, 4), (3, 0, 4, 4)]);
    let four_mip1 = expected_lane(&[(0, 1, 1, 1), (1, 1, 2, 1), (2, 1, 1, 2), (3, 1, 2, 2)]);
    let mut cases = vec![
        (
            "default nearest",
            feedback_row(0, 0.0, 32.0),
            center,
            expected_lane(&[(0, 0, 4, 4)]),
        ),
        (
            "zero footprint",
            feedback_row(0, 0.0, 32.0),
            [0.5, 0.5, 0.0, 0.0],
            EMPTY_LANE,
        ),
        (
            "four independent neighbor pages",
            feedback_row(0x30, 0.0, 32.0),
            center,
            four,
        ),
        (
            "nearest mip rounds half up",
            feedback_row(0, 1.5, 1.5),
            center,
            expected_lane(&[(0, 2, 1, 1)]),
        ),
        (
            "nearest mip below half",
            feedback_row(0, 1.25, 1.25),
            center,
            expected_lane(&[(0, 1, 2, 2)]),
        ),
        (
            "fractional nearest texels",
            feedback_row(0x40, 1.25, 1.25),
            center,
            expected_lane(&[(0, 1, 2, 2), (4, 2, 1, 1)]),
        ),
        (
            "eight independent trilinear pages",
            feedback_row(0x70, 0.5, 0.5),
            center,
            expected_lane(&[
                (0, 0, 3, 3),
                (1, 0, 4, 3),
                (2, 0, 3, 4),
                (3, 0, 4, 4),
                (4, 1, 1, 1),
                (5, 1, 2, 1),
                (6, 1, 1, 2),
                (7, 1, 2, 2),
            ]),
        ),
        (
            "integral lod leaves second mip empty",
            feedback_row(0x70, 1.0, 1.0),
            center,
            four_mip1,
        ),
        (
            "tail leaves second mip empty",
            feedback_row(0x70, 32.0, 32.0),
            center,
            expected_lane(&[(0, 5, 0, 0), (1, 5, 0, 0), (2, 5, 0, 0), (3, 5, 0, 0)]),
        ),
        (
            "positive clamp selects min and ignores mag",
            feedback_row(0x10, 1.0, 1.0),
            center,
            expected_lane(&[(0, 1, 2, 2)]),
        ),
        (
            "positive clamp selects linear min",
            feedback_row(0x20, 1.0, 1.0),
            center,
            four_mip1,
        ),
        (
            "zero clamp selects mag and ignores min",
            feedback_row(0x20, 0.0, 0.0),
            [0.5, 0.5, 0.0, 0.0625],
            expected_lane(&[(0, 0, 4, 4)]),
        ),
        (
            "zero clamp selects linear mag",
            feedback_row(0x10, 0.0, 0.0),
            [0.5, 0.5, 0.0, 0.0625],
            four,
        ),
        (
            "repeat seam requests opposite pages",
            feedback_row(0x35, 0.0, 32.0),
            [0.0, 0.0, 0.0, 1.0 / 32.0],
            expected_lane(&[(0, 0, 7, 7), (1, 0, 0, 7), (2, 0, 7, 0), (3, 0, 0, 0)]),
        ),
        (
            "repeat negative and positive periods",
            feedback_row(0x05, 0.0, 32.0),
            [-0.125, 1.125, 0.0, 1.0 / 32.0],
            expected_lane(&[(0, 0, 7, 1)]),
        ),
        (
            "mirror period two",
            feedback_row(0x0a, 0.0, 32.0),
            [-0.125, 1.125, 0.0, 1.0 / 32.0],
            expected_lane(&[(0, 0, 1, 7)]),
        ),
        (
            "mirror folded nearest tie",
            feedback_row(0x0a, 0.0, 32.0),
            [1.5, -0.5, 0.0, 1.0 / 32.0],
            expected_lane(&[(0, 0, 4, 4)]),
        ),
        (
            "mirror bilinear seam stays on edge",
            feedback_row(0x3a, 0.0, 32.0),
            [1.0, 0.0, 0.0, 1.0 / 32.0],
            expected_lane(&[(0, 0, 7, 0), (1, 0, 7, 0), (2, 0, 7, 0), (3, 0, 7, 0)]),
        ),
        (
            "border UV one nearest is pure border",
            feedback_row(0x0f, 0.0, 32.0),
            [1.0, 0.5, 0.0, 1.0 / 32.0],
            EMPTY_LANE,
        ),
        (
            "border negative nearest is pure border",
            feedback_row(0x0f, 0.0, 32.0),
            [-0.00390625, 0.5, 0.0, 1.0 / 32.0],
            EMPTY_LANE,
        ),
        (
            "border bilinear origin has one source tap",
            feedback_row(0x3f, 0.0, 32.0),
            [0.0, 0.0, 0.0, 1.0 / 32.0],
            expected_lane(&[(3, 0, 0, 0)]),
        ),
        (
            "border bilinear UV one has one source tap",
            feedback_row(0x3f, 0.0, 32.0),
            [1.0, 1.0, 0.0, 1.0 / 32.0],
            expected_lane(&[(0, 0, 7, 7)]),
        ),
        (
            "border outside center retains half-texel neighbors",
            feedback_row(0x3f, 0.0, 32.0),
            [-0.00390625, 0.5, 0.0, 1.0 / 32.0],
            expected_lane(&[(1, 0, 0, 3), (3, 0, 0, 4)]),
        ),
        (
            "mixed repeat U border V",
            feedback_row(0x3d, 0.0, 32.0),
            [0.0, 1.0, 0.0, 1.0 / 32.0],
            expected_lane(&[(0, 0, 7, 7), (1, 0, 0, 7)]),
        ),
        (
            "edge clamps UV one nearest",
            feedback_row(0, 0.0, 32.0),
            [1.0, 1.0, 0.0, 1.0 / 32.0],
            expected_lane(&[(0, 0, 7, 7)]),
        ),
    ];
    let mut rectangular = feedback_row(0, 0.0, 32.0);
    rectangular.virtual_texture_width = 16;
    rectangular.virtual_texture_height = 64;
    cases.push((
        "scalar footprint uses taller source axis",
        rectangular,
        [0.5, 0.5, 0.0, 0.125],
        expected_lane(&[(0, 3, 0, 1)]),
    ));
    rectangular.virtual_texture_width = 64;
    rectangular.virtual_texture_height = 16;
    cases.push((
        "scalar footprint uses wider source axis",
        rectangular,
        [0.5, 0.5, 0.0, 0.125],
        expected_lane(&[(0, 3, 1, 0)]),
    ));
    rectangular.virtual_texture_width = 20;
    rectangular.virtual_texture_height = 12;
    cases.push((
        "NPOT floored mip extent",
        rectangular,
        [1.0, 1.0, 0.0, 0.125],
        expected_lane(&[(0, 1, 2, 1)]),
    ));
    cases.push((
        "NPOT actual tail clamps lod",
        rectangular,
        [1.0, 1.0, 0.0, 8.0],
        expected_lane(&[(0, 4, 0, 0)]),
    ));
    for (name, row, data, expected) in cases {
        assert!(row.sampler_policy().is_valid(), "{name}");
        let records = fixture.sample(row, data);
        assert_eq!(records.as_slice(), expected, "{name}");
        let sources = BTreeMap::from([(
            7,
            descriptor(7, row.virtual_texture_width, row.virtual_texture_height, 4),
        )]);
        let (pages, rejected) =
            parse_feedback(&[bytes(&records)], RECORDS_PER_LANE, &sources).unwrap();
        assert_eq!(rejected, 0, "{name}");
        let unique: BTreeSet<_> = expected
            .into_iter()
            .filter(|r| r[0] != NO_VIRTUAL_TEXTURE)
            .collect();
        assert_eq!(pages.len(), unique.len(), "parser must deduplicate {name}");
    }
}

#[test]
fn gpu_feedback_policy_validation_matches_cpu_and_overwrites_all_eight_slots() {
    let Some(fixture) = ShaderFixture::new() else {
        return;
    };
    let center = [0.5, 0.5, 0.0, 1.0 / 32.0];
    let valid = feedback_row(0x70, 0.0, 32.0);
    let four = expected_lane(&[(0, 0, 3, 3), (1, 0, 4, 3), (2, 0, 3, 4), (3, 0, 4, 4)]);
    let mut policies = vec![MaterialSamplerPolicy::DEFAULT];
    for anisotropy in 1..=16 {
        policies.push(MaterialSamplerPolicy::new(
            0x70,
            0.0_f32.to_bits(),
            32.0_f32.to_bits(),
            anisotropy,
        ));
    }
    for border in 0..=3 {
        policies.push(MaterialSamplerPolicy::new(
            0x70 | border << 7,
            0.0_f32.to_bits(),
            32.0_f32.to_bits(),
            1,
        ));
    }
    for bit in 9..32 {
        policies.push(MaterialSamplerPolicy::new(
            0x70 | 1 << bit,
            0.0_f32.to_bits(),
            32.0_f32.to_bits(),
            1,
        ));
    }
    for value in [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0] {
        policies.push(MaterialSamplerPolicy::new(
            0x70,
            value.to_bits(),
            32.0_f32.to_bits(),
            1,
        ));
        policies.push(MaterialSamplerPolicy::new(
            0x70,
            0.0_f32.to_bits(),
            value.to_bits(),
            1,
        ));
    }
    policies.push(MaterialSamplerPolicy::new(
        0x70,
        2.0_f32.to_bits(),
        1.0_f32.to_bits(),
        1,
    ));
    for anisotropy in [0, 17, u32::MAX] {
        policies.push(MaterialSamplerPolicy::new(
            0x70,
            0.0_f32.to_bits(),
            32.0_f32.to_bits(),
            anisotropy,
        ));
    }
    for missing_filter in [0x10, 0x20, 0x40] {
        policies.push(MaterialSamplerPolicy::new(
            0x70 ^ missing_filter,
            0.0_f32.to_bits(),
            32.0_f32.to_bits(),
            2,
        ));
    }
    for policy in policies {
        // Seed real requests first, so rejection cannot pass with stale slots.
        assert_eq!(fixture.sample(valid, center).as_slice(), four);
        let row = valid.with_sampler_policy(policy);
        let expected = if !policy.is_valid() {
            EMPTY_LANE
        } else if policy.flags & 0x10 != 0 {
            four
        } else {
            expected_lane(&[(0, 0, 4, 4)])
        };
        assert_eq!(
            fixture.sample(row, center).as_slice(),
            expected,
            "{policy:?}"
        );
    }
    for data in [
        [f32::NAN, 0.5, 0.0, 1.0 / 32.0],
        [f32::INFINITY, 0.5, 0.0, 1.0 / 32.0],
        [0.5, f32::NAN, 0.0, 1.0 / 32.0],
        [0.5, 0.5, 0.0, f32::NAN],
        [0.5, 0.5, 0.0, f32::INFINITY],
        [0.5, 0.5, 0.0, -1.0],
    ] {
        assert_eq!(fixture.sample(valid, data).as_slice(), EMPTY_LANE);
    }
}

fn batch_fixture() -> (
    Arc<NullDevice>,
    MaterialParameterBuffers,
    RenderTarget,
    Arc<Batch<NullDevice>>,
) {
    let runtime =
        RenderRuntime::headless(NullInstance::new(), rhi::Extent3d::new_2d(8, 8)).unwrap();
    let device = runtime.device_handle();
    let buffers =
        MaterialParameterBuffers::new_owned(device.clone(), 4, 8, 8, rhi::BufferUsages::NONE);
    let snapshot = buffers.snapshot().unwrap();
    let target = RenderTarget::new(&*device, rhi::Extent3d::new_2d(8, 8));
    let sampling = plan_samples(&[[8, 8]], 2, 1);
    let key = BatchKey::new(&snapshot, &[target], &sampling);
    let pipeline = Arc::new(Pipeline::new(device.clone(), 0));
    let batch = Arc::new(Batch::new(
        pipeline,
        snapshot,
        key,
        &[target],
        &sampling,
        sampling[0].slots as usize,
    ));
    (device, buffers, target, batch)
}

#[test]
fn cache_key_ignores_row_and_sample_phases_but_tracks_allocations_and_sampling_shape() {
    let (device, buffers, target, batch) = batch_fixture();
    let snapshot = buffers.snapshot().unwrap();
    let a = plan_samples(&[[8, 8]], 2, 1);
    let b = plan_samples(&[[8, 8]], 2, 18);
    assert_ne!(a[0].row_phase, b[0].row_phase);
    assert_ne!(a[0].sample_phase, b[0].sample_phase);
    assert_eq!(batch.records, a[0].slots as usize);
    assert_eq!(
        BatchKey::new(&snapshot, &[target], &a),
        BatchKey::new(&snapshot, &[target], &b)
    );
    let c = plan_samples(&[[8, 8]], 3, 19);
    assert_ne!(
        BatchKey::new(&snapshot, &[target], &a),
        BatchKey::new(&snapshot, &[target], &c)
    );
    let other =
        MaterialParameterBuffers::new_owned(device.clone(), 4, 8, 8, rhi::BufferUsages::NONE);
    assert_ne!(
        BatchKey::new(&snapshot, &[target], &a),
        BatchKey::new(&other.snapshot().unwrap(), &[target], &a)
    );
    drop(batch);
    target.destroy(&*device);
}

#[test]
fn quiet_frames_rotate_rows_and_reuse_the_same_eight_slot_batch() {
    let (device, buffers, target, batch) = batch_fixture();
    let snapshot = buffers.snapshot().unwrap();
    let cache = vec![batch];
    let queue = NullQueue::new();
    let mut pixels = BTreeSet::new();
    for frame in 0..64 {
        let sampling = plan_samples(&[[8, 8]], 2, frame);
        assert_eq!(sampling[0].sample_phase, frame as u32);
        assert_eq!(sampling[0].row_phase, (frame % 2) as u32);
        let key = BatchKey::new(&snapshot, &[target], &sampling);
        assert_eq!(batch_slot(&cache, &key), BatchSlot::Reuse(0));
        assert_eq!(cache[0].records, sampling[0].slots as usize);
        assert_eq!(
            sampling[0].slots,
            sampling[0].samples * sampling[0].lanes * RECORDS_PER_LANE as u32
        );
        cache[0].write_uniforms(&[target], &sampling, &queue);
        for sample in 0..sampling[0].samples {
            pixels.insert(pixel_index(
                sample,
                64,
                sampling[0].samples,
                sampling[0].sample_phase,
            ));
        }
    }
    assert_eq!(
        pixels.len(),
        64,
        "reuse must retain full rotating pixel coverage"
    );
    drop(cache);
    drop(snapshot);
    drop(buffers);
    target.destroy(&*device);
    assert_eq!(device.live_resource_count(), 0);
}

#[test]
fn two_slot_cache_reuses_only_idle_owners_and_applies_backpressure() {
    let (device, buffers, target, batch) = batch_fixture();
    let key = batch.key.clone();
    let queue = DelayedCompletion::default();
    let mut cache = vec![batch];
    assert_eq!(batch_slot(&cache, &key), BatchSlot::Reuse(0));
    retain_through_completion(&queue, cache[0].clone());
    assert_eq!(batch_slot(&cache, &key), BatchSlot::Allocate);
    let sampling = plan_samples(&[[8, 8]], 2, 1);
    let snapshot = buffers.snapshot().unwrap();
    let second = Arc::new(Batch::new(
        cache[0].pipeline.clone(),
        snapshot,
        key.clone(),
        &[target],
        &sampling,
        sampling[0].slots as usize,
    ));
    cache.push(second);
    assert_eq!(batch_slot(&cache, &key), BatchSlot::Reuse(1));
    let pending_owner = cache[1].clone();
    assert_eq!(batch_slot(&cache, &key), BatchSlot::Busy);
    // A different material allocation cannot steal an in-flight slot either.
    let other =
        MaterialParameterBuffers::new_owned(device.clone(), 4, 8, 8, rhi::BufferUsages::NONE);
    let new_key = BatchKey::new(&other.snapshot().unwrap(), &[target], &sampling);
    assert_eq!(batch_slot(&cache, &new_key), BatchSlot::Busy);
    drop(pending_owner);
    assert_eq!(batch_slot(&cache, &new_key), BatchSlot::Replace(1));
    for callback in core::mem::take(&mut *queue.0.lock().unwrap()) {
        callback();
    }
    assert_eq!(batch_slot(&cache, &key), BatchSlot::Reuse(0));
    drop(cache);
    drop(buffers);
    drop(other);
    target.destroy(&*device);
    assert_eq!(device.live_resource_count(), 0);
}

#[derive(Default)]
struct DelayedCompletion(Mutex<Vec<Box<dyn FnOnce() + Send>>>);
impl FrameSync for DelayedCompletion {
    fn submit_tracked(&self, _: &[rhi::CommandBuffer]) -> rhi::CompletionToken {
        panic!("no implicit submission")
    }
    fn wait_for(&self, _: &(dyn core::any::Any + Send + Sync)) -> bool {
        panic!("feedback must never wait")
    }
    fn wait_idle(&self) -> bool {
        panic!("feedback must never wait_idle")
    }
    fn on_submitted_work_done(&self, callback: Box<dyn FnOnce() + Send + 'static>) {
        self.0.lock().unwrap().push(callback);
    }
}

#[test]
fn completion_and_graph_leases_pin_batch_and_metadata_after_cache_drop() {
    let (device, buffers, target, batch) = batch_fixture();
    let queue = DelayedCompletion::default();
    let sampling = plan_samples(&[[8, 8]], 2, 1);
    let graph = batch.graph(&[target], &sampling);
    let weak = Arc::downgrade(&batch);
    let original_count = device.live_resource_count();
    retain_through_completion(&queue, batch.clone());
    assert_eq!(
        Arc::strong_count(&batch),
        3,
        "local + graph + completion prevent idle reuse"
    );
    drop(buffers);
    drop(batch);
    assert!(weak.upgrade().is_some());
    assert_eq!(
        device.live_resource_count(),
        original_count,
        "canonical metadata must remain allocated"
    );
    drop(graph);
    assert!(
        weak.upgrade().is_some(),
        "queue callback pins resources after graph/cache drop"
    );
    for callback in core::mem::take(&mut *queue.0.lock().unwrap()) {
        callback();
    }
    assert!(weak.upgrade().is_none());
    target.destroy(&*device);
    assert_eq!(device.live_resource_count(), 0);
}

#[test]
fn null_actual_async_unsupported_is_an_explicit_failure_never_a_completion() {
    let (device, buffers, target, batch) = batch_fixture();
    let queue = NullQueue::new();
    let result = queue.request_buffer_readback(
        &[rhi::BufferReadbackRange {
            buffer: batch.output.unwrap(),
            offset: 0,
            size: (batch.records * RECORD_BYTES) as u64,
        }],
        (MAX_NATIVE_VT_FEEDBACK * RECORD_BYTES) as u64,
    );
    let error = match result {
        Err(error) => error,
        Ok(_) => panic!("Null cannot deliver GPU feedback"),
    };
    assert_eq!(error, rhi::BufferReadbackError::Unsupported);
    let mut state = NativeVtFeedbackState::<NullDevice>::default();
    let mut status = NativeVtFeedbackStatus::default();
    retain_through_completion(&queue, batch.clone());
    readback_failure(&mut state, &mut status, device.clone(), 0, error);
    assert_eq!(status.supported, Some(false));
    assert_eq!(status.errors, 1);
    assert_eq!(status.completed, 0);
    assert_eq!(status.requests, 0);
    assert_eq!(status.pending, 0);
    assert!(status
        .last_error
        .as_deref()
        .unwrap()
        .contains("Unsupported"));
    assert!(state.unsupported.is_some());
    drop(batch);
    drop(buffers);
    target.destroy(&*device);
}
