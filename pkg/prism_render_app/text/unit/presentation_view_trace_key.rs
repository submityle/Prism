use super::*;

use crate::lighting_trace_gpu::GiViewKey;
use prism_ecs::prelude::Entity;

fn camera(index: u64) -> Entity {
    Entity::from_bits((1u64 << 32) | index).unwrap()
}

/// A window surface is rebuilt from the swapchain every frame, so the trace
/// slot's radiance revision may move while the camera stays. The lookup must
/// follow the camera, otherwise every present drops its recorder and the view
/// composites unlit forever.
#[test]
fn the_owning_camera_selects_its_trace_whatever_the_revision() {
    let a = camera(1);
    let b = camera(2);
    let keys = [GiViewKey::new(a, 7), GiViewKey::new(b, 7)];
    assert_eq!(view_trace_key(keys, a), Some(GiViewKey::new(a, 7)));
    assert_eq!(view_trace_key(keys, b), Some(GiViewKey::new(b, 7)));
    assert_eq!(
        view_trace_key([GiViewKey::new(a, 41)], a),
        Some(GiViewKey::new(a, 41)),
        "a moved revision still belongs to its camera"
    );
}

/// The lookup never falls back to another view's trace: a camera without a
/// recorder this frame composites unlit instead of borrowing someone else's GI.
#[test]
fn a_camera_without_a_trace_never_borrows_one() {
    let a = camera(1);
    let b = camera(2);
    assert_eq!(view_trace_key([GiViewKey::new(a, 3)], b), None);
    assert_eq!(view_trace_key([GiViewKey::IMPLICIT], a), None);
    assert_eq!(view_trace_key(std::iter::empty(), a), None);
}
