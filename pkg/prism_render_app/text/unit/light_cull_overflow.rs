//! Contract for reading the cull pass's tile-fallback counter back to the host.
//!
//! The counter is GPU-written and read one frame late; nothing here touches a
//! device. What these tests pin down is the part that can be wrong silently: how
//! many ranges one frame asks for, what a short delivery does, and that a
//! multi-view frame reports the sum rather than the last view's reading.

use crate::lighting_gpu::{light_cull_overflow_ranges, sum_light_cull_overflow, LIGHT_CULL_OVERFLOW_BYTES};
use prism_render_driver::BufferId;

fn counter(index: u32) -> BufferId {
    BufferId::from_parts(index, 0)
}

fn words(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

#[test]
fn a_frame_asks_for_one_four_byte_range_per_lit_view() {
    let ranges = light_cull_overflow_ranges(&[counter(3), counter(1)]);
    assert_eq!(ranges.len(), 2);
    assert_eq!(ranges[0].buffer, counter(3));
    assert_eq!(ranges[1].buffer, counter(1));
    for range in &ranges {
        assert_eq!(range.offset, 0);
        assert_eq!(range.size, LIGHT_CULL_OVERFLOW_BYTES);
        assert_eq!(range.size, 4);
    }
    assert!(light_cull_overflow_ranges(&[]).is_empty());
}

#[test]
fn the_reading_is_the_sum_over_views() {
    let reading = vec![words(&[7]), words(&[5])];
    assert_eq!(sum_light_cull_overflow(&reading), 12);
    assert_eq!(sum_light_cull_overflow(&[]), 0);
    assert_eq!(sum_light_cull_overflow(&[vec![]]), 0);
}

#[test]
fn a_short_delivery_is_skipped_rather_than_read_out_of_bounds() {
    // A backend that hands back three bytes must not be read as a signed or
    // partially shifted word: the counter is either fully there or ignored.
    let reading = vec![vec![0xff, 0xff, 0xff], words(&[2])];
    assert_eq!(sum_light_cull_overflow(&reading), 2);
    assert_eq!(sum_light_cull_overflow(&[vec![0u8; 3]]), 0);
}

#[test]
fn a_pathological_count_saturates_instead_of_wrapping() {
    // Two views each reporting u32::MAX must not fold to 0xffff_fffe or 0: a
    // wrapped counter would report a perfectly healthy frame.
    let reading = vec![words(&[u32::MAX]), words(&[u32::MAX])];
    assert_eq!(sum_light_cull_overflow(&reading), u32::MAX);
}

#[test]
fn a_clean_frame_reports_zero_rather_than_unknown() {
    // `None` means "no reading yet", `Some(0)` means "the pass ran and no tile
    // fell back". Conflating them hides a working frame behind an unknown one.
    let reading = vec![words(&[0]), words(&[0])];
    assert_eq!(sum_light_cull_overflow(&reading), 0);
}
