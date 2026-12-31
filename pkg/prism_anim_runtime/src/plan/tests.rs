use super::*;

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
