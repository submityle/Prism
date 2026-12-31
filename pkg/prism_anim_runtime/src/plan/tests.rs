use super::*;
use crate::blend_space::{BlendSpace2D, BlendSpace2DSample};
use prism_math::Vec2;

fn node(raw: u32) -> NodeId {
    NodeId::new(raw)
}

#[test]
fn builder_rejects_zero_joints() {
    assert!(PlanBuilder::new(0).is_err());
    assert!(PlanBuilder::new(MAX_JOINTS + 1).is_err());
    assert!(PlanBuilder::new(1).is_ok());
}

#[test]
fn finish_requires_output() {
    let mut builder = PlanBuilder::new(4).expect("builder");
    builder.sample_clip(node(1), ClipRef::new(0)).expect("clip");
    assert!(builder.finish().is_err());
}

#[test]
fn finish_requires_output_last() {
    let mut builder = PlanBuilder::new(4).expect("builder");
    let first = builder.sample_clip(node(1), ClipRef::new(0)).expect("clip");
    builder.output(node(2), first).expect("output");
    builder
        .pass_through(node(3), TypeId::new(99), Some(first))
        .expect("pass");
    assert!(builder.finish().is_err());
}

#[test]
fn finish_rejects_duplicate_node() {
    let mut builder = PlanBuilder::new(4).expect("builder");
    let first = builder.sample_clip(node(1), ClipRef::new(0)).expect("clip");
    let error = builder
        .pass_through(node(1), TypeId::new(99), Some(first))
        .expect_err("duplicate node");
    assert!(matches!(error, AnimError::Malformed { .. }));
    builder.output(node(2), first).expect("output");
    assert!(builder.finish().is_ok());
}

#[test]
fn slot_coloring_reuses_dead_slots() {
    let mut builder = PlanBuilder::new(8).expect("builder");
    let a = builder.sample_clip(node(1), ClipRef::new(0)).expect("a");
    let b = builder.sample_clip(node(2), ClipRef::new(1)).expect("b");
    let weights = builder.alloc_patch_values(2).expect("weights");
    let mixed = builder.blend(node(3), &[a, b], weights).expect("blend");
    builder.output(node(4), mixed).expect("output");
    let plan = builder.finish().expect("plan");
    assert!(plan.slot_count() <= 3, "slot_count = {}", plan.slot_count());
    assert_eq!(plan.joint_count(), 8);
    assert_eq!(plan.patch_value_count(), 2);
    assert_eq!(plan.len(), 4);
}

#[test]
fn output_slot_is_physical_and_dense() {
    let mut builder = PlanBuilder::new(2).expect("builder");
    let a = builder.sample_clip(node(1), ClipRef::new(0)).expect("a");
    builder.output(node(2), a).expect("output");
    let plan = builder.finish().expect("plan");
    let output = plan.instr(1).copied().expect("output");
    match output {
        Instr::Output { src, .. } => assert_eq!(src, PoseSlot::new(0)),
        other => panic!("expected Output, got {other:?}"),
    }
    assert_eq!(plan.instr_index_of(node(2)), Some(1));
}

#[test]
fn unknown_types_are_recorded_sorted() {
    let mut builder = PlanBuilder::new(2).expect("builder");
    let a = builder.sample_clip(node(1), ClipRef::new(0)).expect("a");
    let unknown = builder
        .pass_through(node(2), TypeId::new(77), Some(a))
        .expect("pass");
    builder
        .pass_through(node(3), TypeId::new(42), Some(a))
        .expect("pass");
    builder.output(node(4), unknown).expect("output");
    let plan = builder.finish().expect("plan");
    assert_eq!(
        plan.unknown_type_ids(),
        &[TypeId::new(42), TypeId::new(77)]
    );
}

#[test]
fn patch_round_trips() {
    let mut builder = PlanBuilder::new(2).expect("builder");
    let a = builder.sample_clip(node(1), ClipRef::new(0)).expect("a");
    let weight = builder.alloc_patch_value().expect("patch");
    let mixed = builder
        .additive_apply(
            node(2),
            a,
            a,
            a,
            weight,
            MaskRef::SENTINEL,
        )
        .expect("additive");
    let section = builder.alloc_index_value().expect("index");
    builder
        .slot_jump(
            node(3),
            SlotIndex::new(0),
            &[RationalPhase::ZERO],
            section,
        )
        .expect("jump");
    builder.output(node(4), mixed).expect("output");
    let plan = builder.finish().expect("plan");

    let mut patch = PlanPatch::new(&plan);
    assert_eq!(patch.value_count(), 1);
    assert_eq!(patch.index_count(), 1);
    assert!(patch.set_for_node(&plan, node(2), 0.25));
    assert_eq!(patch.get_for_node(&plan, node(2)), Some(0.25));
    assert!(patch.set_section_for_node(&plan, node(3), 7));
    assert_eq!(patch.get_index(section), Some(7));
    patch.reset();
    assert_eq!(patch.get(weight), Some(0.0));
    assert_eq!(patch.get_index(section), Some(0));
    assert!(!patch.set(PatchSlot::new(9), 1.0));
}

fn square_mesh() -> BlendSpace2D {
    let points = [
        Vec2::new(0.0, 0.0),
        Vec2::new(1.0, 0.0),
        Vec2::new(0.0, 1.0),
        Vec2::new(1.0, 1.0),
    ];
    let samples: Vec<BlendSpace2DSample> = points
        .iter()
        .enumerate()
        .map(|(index, point)| {
            BlendSpace2DSample::new(*point, u16::try_from(index).expect("index"), 1.0)
        })
        .collect();
    BlendSpace2D::new(&samples).expect("mesh")
}

#[test]
fn blend_space_2d_rejects_a_mismatched_mesh() {
    let mut builder = PlanBuilder::new(4).expect("builder");
    let a = builder.sample_clip(node(1), ClipRef::new(0)).expect("a");
    let b = builder.sample_clip(node(2), ClipRef::new(1)).expect("b");
    let parameter = builder.alloc_patch_value().expect("patch x");
    let parameter_y = builder.alloc_patch_value().expect("patch y");
    let one =
        BlendSpace2D::new(&[BlendSpace2DSample::new(Vec2::ZERO, 0, 1.0)]).expect("single mesh");
    let error = builder
        .blend_space_2d(
            node(3),
            &[(Vec2::ZERO, a), (Vec2::X, b)],
            parameter,
            parameter_y,
            &one,
        )
        .expect_err("sample count");
    assert!(
        matches!(error, AnimError::Malformed { .. }),
        "got {error:?}"
    );
}

#[test]
fn blend_space_2d_rejects_a_shifted_mesh() {
    let mut builder = PlanBuilder::new(4).expect("builder");
    let a = builder.sample_clip(node(1), ClipRef::new(0)).expect("a");
    let b = builder.sample_clip(node(2), ClipRef::new(1)).expect("b");
    let c = builder.sample_clip(node(3), ClipRef::new(2)).expect("c");
    let d = builder.sample_clip(node(4), ClipRef::new(3)).expect("d");
    let parameter = builder.alloc_patch_value().expect("patch x");
    let parameter_y = builder.alloc_patch_value().expect("patch y");
    let mesh = square_mesh();
    let placed = [
        (Vec2::ZERO, a),
        (Vec2::new(3.0, 0.0), b),
        (Vec2::new(0.0, 1.0), c),
        (Vec2::new(1.0, 1.0), d),
    ];
    let error = builder
        .blend_space_2d(node(5), &placed, parameter, parameter_y, &mesh)
        .expect_err("position mismatch");
    assert!(
        matches!(error, AnimError::Malformed { .. }),
        "got {error:?}"
    );
}

#[test]
fn blend_space_2d_rejects_non_finite_positions() {
    let mut builder = PlanBuilder::new(4).expect("builder");
    let a = builder.sample_clip(node(1), ClipRef::new(0)).expect("a");
    let mesh =
        BlendSpace2D::new(&[BlendSpace2DSample::new(Vec2::ZERO, 0, 1.0)]).expect("single mesh");
    let parameter = builder.alloc_patch_value().expect("patch x");
    let parameter_y = builder.alloc_patch_value().expect("patch y");
    let error = builder
        .blend_space_2d(
            node(2),
            &[(Vec2::new(f32::NAN, 0.0), a)],
            parameter,
            parameter_y,
            &mesh,
        )
        .expect_err("not finite");
    assert!(
        matches!(error, AnimError::Malformed { .. }),
        "got {error:?}"
    );
}

#[test]
fn blend_space_2d_serialises_the_mesh_and_parameter() {
    let mut builder = PlanBuilder::new(4).expect("builder");
    let a = builder.sample_clip(node(1), ClipRef::new(0)).expect("a");
    let b = builder.sample_clip(node(2), ClipRef::new(1)).expect("b");
    let c = builder.sample_clip(node(3), ClipRef::new(2)).expect("c");
    let mesh = BlendSpace2D::new(&[
        BlendSpace2DSample::new(Vec2::ZERO, 0, 1.0),
        BlendSpace2DSample::new(Vec2::X, 1, 1.0),
        BlendSpace2DSample::new(Vec2::Y, 2, 1.0),
    ])
    .expect("mesh");
    let parameter = builder.alloc_patch_value().expect("patch x");
    let parameter_y = builder.alloc_patch_value().expect("patch y");
    assert!(builder.set_patch_default(parameter, 0.5));
    assert!(builder.set_patch_default(parameter_y, 0.25));
    let out = builder
        .blend_space_2d(
            node(4),
            &[(Vec2::ZERO, a), (Vec2::X, b), (Vec2::Y, c)],
            parameter,
            parameter_y,
            &mesh,
        )
        .expect("space");
    builder.output(node(5), out).expect("output");
    let plan = builder.finish().expect("plan");
    let instr = plan
        .instrs()
        .iter()
        .find(|instr| matches!(instr, Instr::BlendSpace2D { .. }))
        .copied()
        .expect("2D instruction");
    match instr {
        Instr::BlendSpace2D {
            positions,
            triangles,
            hull,
            parameter,
            parameter_y,
            ..
        } => {
            assert_eq!(
                plan.scalar_slice(positions),
                &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
            );
            assert_eq!(plan.scalar_slice(triangles).len(), 3);
            assert_eq!(plan.scalar_slice(hull).len(), 3);
            let patch = PlanPatch::new(&plan);
            assert_eq!(patch.get(parameter), Some(0.5));
            assert_eq!(patch.get(parameter_y), Some(0.25));
        }
        _ => panic!("expected a 2D blend space instruction"),
    }
    let operands = plan
        .instrs()
        .iter()
        .find_map(Instr::operand_range)
        .expect("operands");
    assert_eq!(plan.operand_slice(operands).len(), 3);
}
