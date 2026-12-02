//! Material-facing virtual page lookup: residency, mip-tail fallback and demand.
//!
//! LOD selection alone is not a virtual-texture sample. This module consumes
//! the two pages emitted by [`VirtualTexture::residency`] against the shared
//! streaming page table and produces physical references that a fetch backend
//! can use, while preserving every original demand for feedback. Missing pages
//! never fabricate a slot: they carry `None` and remain in `feedback`.

use alloc::vec::Vec;

use prism_render_architecture::texture_streaming::{GpuPageTable, PageResolution, TexturePageKey};

use super::{PageRequest, VirtualTexture};

/// One requested virtual page and its resident physical-page resolution.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MaterialPageReference {
    /// Original finest page requested by the material sample.
    ///
    /// `None` means that the request cannot be represented by the packed
    /// streaming key ABI. Such a request is rejected and is never saturated
    /// into a fabricated key.
    pub requested: Option<TexturePageKey>,
    /// Resident page that backs the lookup, including a coarse mip fallback.
    pub resolved: Option<PageResolution>,
}

/// Material sample lookup result with explicit missing-page feedback.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MaterialPageLookup {
    /// Fine then coarse trilinear references. Duplicate top-mip requests remain
    /// duplicated to preserve the sample's exact blend pair.
    pub pages: [MaterialPageReference; 2],
    /// Original page demands requiring streamer attention. A coarse fallback is
    /// still reported so the streamer can refine quality; a total miss is also
    /// reported and must use the caller's non-VT fallback texel.
    pub feedback: Vec<TexturePageKey>,
}

impl VirtualTexture {
    /// Resolves a sample's trilinear page pair through the live streaming
    /// indirection table, retaining demands when a finer page is not resident.
    ///
    /// `mip_tail_floor` is the coarsest fallback mip pinned by the streamer. If
    /// absent, only exact pages are accepted. Fallback is bounded by this
    /// texture's maximum mip, and each candidate page is recomputed from `uv`
    /// so NPOT mip dimensions are respected. Page indices outside the packed
    /// streaming key range are rejected rather than truncated or resolved.
    #[must_use]
    pub fn lookup_pages(
        self,
        texture: u32,
        layer: u16,
        uv: [f32; 2],
        lod: f32,
        page_table: &GpuPageTable,
        mip_tail_floor: Option<u8>,
    ) -> MaterialPageLookup {
        let requested = self.residency(uv, lod);
        let pages = requested.map(|page| {
            let requested = packed_page_key(texture, layer, page);
            let resolved = requested.and_then(|requested| {
                let coarsest_mip = mip_tail_floor
                    .map_or(page.mip, u32::from)
                    .min(self.max_mip())
                    .max(page.mip);
                (page.mip..=coarsest_mip).find_map(|mip| {
                    // NPOT dimensions round down independently at each mip;
                    // shifting the requested page can select a neighbor.
                    let key = packed_page_key(texture, layer, self.page_at(uv, mip))?;
                    let slot = page_table.lookup(key)?;
                    Some(PageResolution {
                        key,
                        slot,
                        mip_bias: key.mip - requested.mip,
                    })
                })
            });
            MaterialPageReference {
                requested,
                resolved,
            }
        });
        let mut feedback = Vec::with_capacity(2);
        for reference in pages {
            if let Some(requested) = reference.requested
                && reference
                    .resolved
                    .is_none_or(|resolved| resolved.mip_bias != 0)
                && !feedback.contains(&requested)
            {
                feedback.push(requested);
            }
        }
        MaterialPageLookup { pages, feedback }
    }
}

fn packed_page_key(texture: u32, layer: u16, page: PageRequest) -> Option<TexturePageKey> {
    Some(TexturePageKey {
        texture,
        mip: u8::try_from(page.mip).ok()?,
        layer,
        x: u16::try_from(page.page_x).ok()?,
        y: u16::try_from(page.page_y).ok()?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_render_architecture::texture_streaming::GpuPageTable;

    fn key(mip: u8, x: u16, y: u16) -> TexturePageKey {
        TexturePageKey {
            texture: 7,
            mip,
            layer: 2,
            x,
            y,
        }
    }

    #[test]
    fn material_lookup_resolves_fine_pages_and_emits_no_feedback() {
        let table = GpuPageTable::from_bindings(&[(key(0, 1, 1), 13), (key(1, 0, 0), 21)]);
        let vt = VirtualTexture::new(256, 256, 128);
        let result = vt.lookup_pages(7, 2, [0.5, 0.5], 0.25, &table, Some(1));
        assert_eq!(result.pages[0].resolved.unwrap().slot, 13);
        assert_eq!(result.pages[1].resolved.unwrap().slot, 21);
        assert!(result.feedback.is_empty());
    }

    #[test]
    fn material_lookup_uses_tail_and_keeps_fine_demand_for_feedback() {
        let table = GpuPageTable::from_bindings(&[(key(1, 0, 0), 21)]);
        let vt = VirtualTexture::new(256, 256, 128);
        let result = vt.lookup_pages(7, 2, [0.5, 0.5], 0.25, &table, Some(1));
        assert_eq!(result.pages[0].resolved.unwrap().mip_bias, 1);
        assert_eq!(result.pages[0].resolved.unwrap().slot, 21);
        assert_eq!(result.feedback, vec![key(0, 1, 1)]);
    }

    #[test]
    fn npot_fallback_uses_uv_instead_of_a_resident_shifted_neighbor() {
        let vt = VirtualTexture::new(513, 1025, 128);
        let uv = [0.4995, 0.4997];
        let fine = key(0, 2, 4);
        let coarse = key(1, 0, 1);
        let shifted = key(1, fine.x >> 1, fine.y >> 1);
        assert_eq!(packed_page_key(7, 2, vt.page_at(uv, 0)), Some(fine));
        assert_eq!(packed_page_key(7, 2, vt.page_at(uv, 1)), Some(coarse));
        assert_ne!(shifted, coarse);
        let table = GpuPageTable::from_bindings(&[(shifted, 99), (coarse, 21)]);
        // The old bitshift walk picks a resident page for different texels.
        assert_eq!(table.resolve(fine, 1).unwrap().key, shifted);

        let result = vt.lookup_pages(7, 2, uv, 0.25, &table, Some(1));
        assert_eq!(result.pages[0].requested, Some(fine));
        assert_eq!(result.pages[1].requested, Some(coarse));
        for (reference, mip_bias) in result.pages.iter().zip([1, 0]) {
            assert_eq!(
                reference.resolved,
                Some(PageResolution {
                    key: coarse,
                    slot: 21,
                    mip_bias,
                })
            );
        }
        assert_eq!(result.feedback, vec![fine]);
    }

    #[test]
    fn npot_fallback_finds_a_coarser_page_missed_by_bitshift() {
        let vt = VirtualTexture::new(513, 1025, 128);
        let uv = [0.4995, 0.4997];
        let fine = key(0, 2, 4);
        let coarse = key(1, 0, 1);
        let tail = key(2, 0, 0);
        assert_eq!(packed_page_key(7, 2, vt.page_at(uv, 2)), Some(tail));
        assert_ne!(key(2, fine.x >> 2, fine.y >> 2), tail);
        let table = GpuPageTable::from_bindings(&[(tail, 34)]);
        // Even with the covering page resident, the old fine lookup misses it.
        assert!(table.resolve(fine, 2).is_none());

        let result = vt.lookup_pages(7, 2, uv, 0.25, &table, Some(2));
        assert_eq!(result.pages[0].requested, Some(fine));
        assert_eq!(result.pages[1].requested, Some(coarse));
        for (reference, mip_bias) in result.pages.iter().zip([2, 1]) {
            assert_eq!(
                reference.resolved,
                Some(PageResolution {
                    key: tail,
                    slot: 34,
                    mip_bias,
                })
            );
        }
        assert_eq!(result.feedback, vec![fine, coarse]);
    }

    #[test]
    fn npot_shifted_neighbor_does_not_hide_a_missing_covering_page() {
        let vt = VirtualTexture::new(513, 1025, 128);
        let table = GpuPageTable::from_bindings(&[(key(1, 1, 2), 99)]);
        let result = vt.lookup_pages(7, 2, [0.4995, 0.4997], 0.25, &table, Some(1));
        assert!(result.pages.iter().all(|page| page.resolved.is_none()));
        assert_eq!(result.feedback, vec![key(0, 2, 4), key(1, 0, 1)]);
    }

    #[test]
    fn absent_or_finer_tail_floor_still_probes_only_the_exact_request() {
        let vt = VirtualTexture::new(256, 256, 128);
        let table = GpuPageTable::from_bindings(&[(key(1, 0, 0), 21)]);
        for floor in [None, Some(0)] {
            let result = vt.lookup_pages(7, 2, [0.5, 0.5], 0.25, &table, floor);
            assert_eq!(result.pages[0].requested, Some(key(0, 1, 1)));
            assert!(result.pages[0].resolved.is_none());
            assert_eq!(
                result.pages[1].resolved,
                Some(PageResolution {
                    key: key(1, 0, 0),
                    slot: 21,
                    mip_bias: 0,
                })
            );
            assert_eq!(result.feedback, vec![key(0, 1, 1)]);
        }
    }

    #[test]
    fn fallback_is_bounded_by_the_texture_maximum_mip() {
        let vt = VirtualTexture::new(256, 256, 128);
        let outside = key(9, 0, 0);
        let table = GpuPageTable::from_bindings(&[(outside, 99)]);
        let missing = vt.lookup_pages(7, 2, [0.5, 0.5], 0.25, &table, Some(u8::MAX));
        assert!(missing.pages.iter().all(|page| page.resolved.is_none()));
        assert_eq!(missing.feedback, vec![key(0, 1, 1), key(1, 0, 0)]);

        let tail = key(8, 0, 0);
        assert_eq!(u32::from(tail.mip), vt.max_mip());
        let table = GpuPageTable::from_bindings(&[(tail, 31), (outside, 99)]);
        let result = vt.lookup_pages(7, 2, [0.5, 0.5], 0.25, &table, Some(u8::MAX));
        for (reference, mip_bias) in result.pages.iter().zip([8, 7]) {
            assert_eq!(
                reference.resolved,
                Some(PageResolution {
                    key: tail,
                    slot: 31,
                    mip_bias,
                })
            );
        }
        assert_eq!(result.feedback, missing.feedback);
    }

    #[test]
    fn top_mip_keeps_duplicate_references_but_deduplicates_feedback() {
        let vt = VirtualTexture::new(256, 256, 128);
        let top = key(8, 0, 0);
        let missing = vt.lookup_pages(7, 2, [1.0, 1.0], 99.0, &GpuPageTable::new(), None);
        assert_eq!(missing.pages[0], missing.pages[1]);
        assert_eq!(missing.pages[0].requested, Some(top));
        assert!(missing.pages[0].resolved.is_none());
        assert_eq!(missing.feedback, vec![top]);

        let table = GpuPageTable::from_bindings(&[(top, 21)]);
        let resident = vt.lookup_pages(7, 2, [1.0, 1.0], 99.0, &table, Some(0));
        assert_eq!(resident.pages[0], resident.pages[1]);
        assert_eq!(resident.pages[0].requested, Some(top));
        assert_eq!(
            resident.pages[0].resolved,
            Some(PageResolution {
                key: top,
                slot: 21,
                mip_bias: 0,
            })
        );
        assert!(resident.feedback.is_empty());
    }

    #[test]
    fn pot_lookup_matches_bitshift_resolution_across_mips_and_uv_edges() {
        let vt = VirtualTexture::new(512, 1024, 128);
        let table = GpuPageTable::from_bindings(&[
            (key(0, 1, 4), 13),
            (key(2, 0, 1), 21),
            (key(3, 0, 0), 34),
            (key(10, 0, 0), 55),
        ]);
        for uv in [
            [0.0, 0.0],
            [0.25, 0.5],
            [0.75, 0.75],
            [1.0, 1.0],
            [-0.5, 1.5],
        ] {
            for lod in [0.25, 2.75, 10.0] {
                for floor in [None, Some(0), Some(2), Some(10), Some(u8::MAX)] {
                    let result = vt.lookup_pages(7, 2, uv, lod, &table, floor);
                    let mut feedback = Vec::new();
                    for (reference, page) in result.pages.iter().zip(vt.residency(uv, lod)) {
                        let requested = packed_page_key(7, 2, page).unwrap();
                        let coarsest =
                            u32::from(floor.unwrap_or(requested.mip)).min(vt.max_mip()) as u8;
                        let resolved = table.resolve(requested, coarsest);
                        assert_eq!(reference.requested, Some(requested));
                        assert_eq!(reference.resolved, resolved);
                        if resolved.is_none_or(|page| page.mip_bias != 0)
                            && !feedback.contains(&requested)
                        {
                            feedback.push(requested);
                        }
                    }
                    assert_eq!(result.feedback, feedback);
                }
            }
        }
    }

    #[test]
    fn absent_tail_is_a_real_miss_not_a_fabricated_slot() {
        let table = GpuPageTable::new();
        let vt = VirtualTexture::new(256, 256, 128);
        let result = vt.lookup_pages(7, 2, [0.5, 0.5], 0.25, &table, Some(1));
        assert!(result.pages.iter().all(|page| page.resolved.is_none()));
        assert_eq!(result.feedback, vec![key(0, 1, 1), key(1, 0, 0)]);
    }

    #[test]
    fn texture_and_layer_identity_are_preserved_during_fallback() {
        let table = GpuPageTable::from_bindings(&[(key(1, 0, 0), 21)]);
        let vt = VirtualTexture::new(256, 256, 128);
        for (texture, layer) in [(7, 3), (8, 2)] {
            let result = vt.lookup_pages(texture, layer, [0.5, 0.5], 0.25, &table, Some(1));
            assert!(result.pages.iter().all(|page| page.resolved.is_none()));
            assert_eq!(
                result.feedback,
                vec![
                    TexturePageKey {
                        texture,
                        layer,
                        ..key(0, 1, 1)
                    },
                    TexturePageKey {
                        texture,
                        layer,
                        ..key(1, 0, 0)
                    },
                ]
            );
        }
    }

    #[test]
    fn unrepresentable_page_indices_are_rejected_without_saturation() {
        let max_valid = packed_page_key(
            7,
            2,
            PageRequest {
                mip: u32::from(u8::MAX),
                page_x: u32::from(u16::MAX),
                page_y: u32::from(u16::MAX),
            },
        );
        assert_eq!(max_valid, Some(key(u8::MAX, u16::MAX, u16::MAX)));

        let requests = [
            PageRequest {
                mip: u32::from(u8::MAX) + 1,
                page_x: 0,
                page_y: 0,
            },
            PageRequest {
                mip: 0,
                page_x: u32::from(u16::MAX) + 1,
                page_y: 0,
            },
            PageRequest {
                mip: 0,
                page_x: 0,
                page_y: u32::from(u16::MAX) + 1,
            },
        ];

        for request in requests {
            assert_eq!(packed_page_key(7, 2, request), None);
        }
    }

    #[test]
    fn maximum_packed_xy_request_resolves_exactly() {
        let vt = VirtualTexture::new(u32::from(u16::MAX) + 1, u32::from(u16::MAX) + 1, 1);
        let requested = key(0, u16::MAX, u16::MAX);
        let table = GpuPageTable::from_bindings(&[(requested, 99)]);
        let result = vt.lookup_pages(7, 2, [1.0, 1.0], 0.0, &table, None);
        assert_eq!(result.pages[0].requested, Some(requested));
        assert_eq!(
            result.pages[0].resolved,
            Some(PageResolution {
                key: requested,
                slot: 99,
                mip_bias: 0
            })
        );
        assert_eq!(result.feedback, vec![key(1, u16::MAX / 2, u16::MAX / 2)]);
    }

    #[test]
    fn unrepresentable_xy_requests_do_not_enter_feedback() {
        let table = GpuPageTable::from_bindings(&[
            (key(0, u16::MAX, u16::MAX), 91),
            (key(0, u16::MAX - 1, u16::MAX - 1), 92),
            (key(1, u16::MAX, u16::MAX), 93),
            (key(1, u16::MAX - 1, u16::MAX - 1), 94),
            (key(31, 0, 0), 99),
        ]);
        let vt = VirtualTexture::new(u32::MAX, u32::MAX, 1);
        let result = vt.lookup_pages(7, 2, [1.0, 1.0], 0.0, &table, Some(u8::MAX));

        assert!(result
            .pages
            .iter()
            .all(|page| { page.requested.is_none() && page.resolved.is_none() }));
        assert!(result.feedback.is_empty());
    }
}
