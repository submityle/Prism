//! Ordinary bodies keep their authoring identity while sharing a core proxy.
use std::collections::{BTreeMap, BTreeSet};

use prism_physics_core::collider::compound::{CompoundLeafPolicy, MAX_COMPOUND_CHILDREN};
use prism_physics_core::math::transform::Isometry;

use super::*;
use crate::*;

#[derive(Clone)]
struct Member {
    entity: Entity,
    original: BodyHandle,
    local: Isometry,
    collider: Option<Collider>,
    removed_rigid: bool,
    removed_velocity: bool,
}

#[derive(Clone)]
struct Assembly {
    proxy: BodyHandle,
    members: Vec<Member>,
    // Only joints that were non-breakable at merge time. A policy registered
    // later must release the proxy before its first solver boundary; policies
    // already owned by core merge use automatic split reports instead.
    joints: Vec<prism_physics_core::JointHandle>,
    release_pending: bool,
}

#[derive(Resource, Default)]
pub(super) struct RigidAssemblies {
    by_proxy: BTreeMap<(u32, u32), Assembly>,
    // Full Entity keys retain generation identity, including while a despawned
    // member's split is pending. Indices follow core's original-handle order.
    by_member: BTreeMap<Entity, ((u32, u32), usize)>,
}

impl RigidAssemblies {
    fn insert(&mut self, assembly: Assembly) {
        let key = body_key(assembly.proxy);
        self.remove(&key);
        for (index, member) in assembly.members.iter().enumerate() {
            let previous = self.by_member.insert(member.entity, (key, index));
            debug_assert!(previous.is_none(), "member already owned by an assembly");
        }
        self.by_proxy.insert(key, assembly);
    }

    fn remove(&mut self, key: &(u32, u32)) -> Option<Assembly> {
        let assembly = self.by_proxy.remove(key)?;
        for member in &assembly.members {
            self.by_member.remove(&member.entity);
        }
        Some(assembly)
    }

    fn member(&self, entity: Entity) -> Option<(&Assembly, &Member)> {
        let (key, index) = self.by_member.get(&entity)?;
        let assembly = self.by_proxy.get(key)?;
        let member = assembly.members.get(*index)?;
        debug_assert_eq!(member.entity, entity);
        Some((assembly, member))
    }
}

pub(crate) fn contains(world: &World, entity: Entity) -> bool {
    world
        .get_resource::<RigidAssemblies>()
        .is_some_and(|assemblies| assemblies.by_member.contains_key(&entity))
}

fn member(world: &World, entity: Entity) -> Option<(&Assembly, &Member)> {
    world.get_resource::<RigidAssemblies>()?.member(entity)
}

/// Member COM/principal frame to proxy COM/principal frame, or `None` if unmanaged.
pub(crate) fn local_frame(world: &World, entity: Entity) -> Option<Isometry> {
    Some(member(world, entity)?.1.local)
}

pub(crate) fn offset(world: &World, entity: Entity) -> Option<Vec3> {
    Some(local_frame(world, entity)?.translation)
}

pub(crate) fn blocks_writeback(world: &World, entity: Entity) -> bool {
    member(world, entity).is_some_and(|(assembly, _)| assembly.release_pending)
}

pub(crate) fn output(
    world: &World,
    physics: &PhysicsWorldResource,
    entity: Entity,
) -> Option<(Transform, Velocity)> {
    let (assembly, member) = member(world, entity)?;
    let q = physics.bodies.orientation(assembly.proxy)?;
    let radius = q * member.local.translation;
    let p = physics.bodies.position(assembly.proxy)? + radius;
    let q = (q * member.local.rotation).normalize();
    let angular = physics.bodies.angular_velocity(assembly.proxy)?;
    Some((
        Transform {
            translation: prism_math::Vec3::new(p.x, p.y, p.z),
            rotation: prism_math::Quat::from_xyzw(q.x, q.y, q.z, q.w),
            scale: prism_math::Vec3::ONE,
        },
        Velocity {
            linear: physics.bodies.linear_velocity(assembly.proxy)? + angular.cross(radius),
            angular,
        },
    ))
}

// These owners use body-local frames or keep private generational body records.
// Releasing before their Sync allows their unchanged consumers to bind normally.
fn conflicting_entities(world: &mut World) -> BTreeSet<Entity> {
    let mut result = BTreeSet::new();
    let query = world.query::<(
        Entity,
        Option<&RigidBodyAero>,
        Option<&AeroFunctionalComponents>,
    )>();
    for (entity, aero, functional) in query.iter(world) {
        if aero.is_some() || functional.is_some() {
            result.insert(entity);
        }
    }
    let query = world.query::<&AeroSurfaceComponent>();
    result.extend(query.iter(world).map(|source| source.target));
    let query = world.query::<&AeroThrusterComponent>();
    result.extend(query.iter(world).map(|source| source.target));
    let query = world.query::<&AeroBuoyancyComponent>();
    result.extend(query.iter(world).map(|source| source.target));
    let query = world.query::<&EcsRagdoll>();
    for ragdoll in query.iter(world) {
        result.extend(ragdoll.parts.iter().map(|(_, entity)| *entity));
    }
    let query = world.query::<(Entity, &articulation::ArticulationBinding)>();
    if let Some(bindings) = world.get_resource::<articulation::ArticulationBindings>() {
        for (owner, _) in query.iter(world) {
            if let Some(handoff) = bindings.handoff(owner) {
                result.extend(handoff.bodies.iter().map(|body| body.entity));
            }
        }
    }
    result
}

pub(super) fn joint_policy(
    physics: &PhysicsWorldResource,
    handles: &[BodyHandle],
) -> Option<AssemblyIssue> {
    for connection in physics.assemblies.connections() {
        if handles.contains(&connection.a) || handles.contains(&connection.b) {
            // A graph-only break limit has no solver identity for boundary
            // loads. Joint-backed policies can consume core break reports;
            // this admission does not measure stress on disabled internal
            // joints or infer it from the merged proxy's net wrench.
            if connection.joint.is_none() && connection.break_limit.is_some() {
                return Some(AssemblyIssue::BreakableJointUnsupported);
            }
        }
    }
    // Raw active constraints outside the graph cannot be remapped by core merge.
    for (joint, desc) in physics.joints.active_entries() {
        if (handles.contains(&desc.anchor_a.body) || handles.contains(&desc.anchor_b.body))
            && !physics
                .assemblies
                .connections()
                .any(|edge| edge.joint == Some(joint))
        {
            return Some(AssemblyIssue::OwnershipConflict);
        }
    }
    None
}

/// Release authoring changes before the ordinary synchronizer can retire a proxy.
pub(crate) fn prepare(world: &mut World) {
    world.init_resource::<RigidAssemblies>();
    world.resource_mut::<AssemblyDiagnostics>().issues.clear();
    // Retry after clearing this tick's diagnostics, before reconcile can see a
    // retired proxy. Also used at Writeback for reports produced during Step.
    consume_break_reports(world);
    let conflicts = conflicting_entities(world);
    let mut physics = world.remove_resource::<PhysicsWorldResource>().unwrap();
    let mut bindings = world.remove_resource::<PhysicsBindings>().unwrap();
    let mut assemblies = world.remove_resource::<RigidAssemblies>().unwrap();
    let mut diagnostics = world.remove_resource::<AssemblyDiagnostics>().unwrap();
    let signals = world.resource::<RemovalSignals>();
    for assembly in assemblies.by_proxy.values_mut() {
        for member in &mut assembly.members {
            member.removed_rigid |= signals.rigid.contains(&member.entity);
            member.removed_velocity |= signals.velocity.contains(&member.entity);
        }
    }
    let release: Vec<_> = assemblies
        .by_proxy
        .values()
        .filter(|assembly| {
            if pending_split(world, assembly.proxy) {
                return false;
            }
            let handles = [assembly.proxy];
            assembly.release_pending
                || joint_policy(&physics, &handles).is_some()
                || assembly
                    .joints
                    .iter()
                    .any(|joint| physics.breakable_joints.contains(*joint))
                || assembly.members.iter().any(|member| {
                    let Some(binding) = bindings.bodies.get(&member.entity) else {
                        return true;
                    };
                    signals.rigid.contains(&member.entity)
                        || signals.velocity.contains(&member.entity)
                        || !binding.active
                        || conflicts.contains(&member.entity)
                        || world.get::<AssemblyBody>(member.entity).is_some()
                        || world.get::<RigidBody>(member.entity) != Some(&binding.authored)
                        || sync::validated_pose(world, member.entity).ok() != Some(binding.pose)
                        || world.get::<Velocity>(member.entity).copied() != binding.velocity
                        || world.get::<Collider>(member.entity).copied() != member.collider
                })
        })
        .map(|assembly| assembly.proxy)
        .collect();
    for proxy in release {
        if let Err(error) =
            release_assembly(world, &mut physics, &mut bindings, &mut assemblies, proxy)
        {
            assemblies
                .by_proxy
                .get_mut(&body_key(proxy))
                .unwrap()
                .release_pending = true;
            issue(
                &mut diagnostics,
                None,
                AssemblyIssue::MemberLostSplitRejected(error),
            );
        }
    }
    for assembly in assemblies.by_proxy.values() {
        if !physics.bodies.contains(assembly.proxy) && !pending_split(world, assembly.proxy) {
            // Do not guess identities from recycled slots or spawn duplicates.
            issue(&mut diagnostics, None, AssemblyIssue::OwnershipLost);
        }
    }
    world.insert_resource(physics);
    world.insert_resource(bindings);
    world.insert_resource(assemblies);
    world.insert_resource(diagnostics);
}

pub(super) fn merge(
    world: &mut World,
    physics: &mut PhysicsWorldResource,
    bindings: &mut PhysicsBindings,
    diagnostics: &mut AssemblyDiagnostics,
    entities: &[Entity],
) {
    // Diagnose ambiguous ownership before walking a mixed-mode request. In
    // particular, never borrow a core alias to bypass ordinary ownership.
    if let Some(&entity) = entities.iter().find(|&&entity| {
        world.get::<AssemblyBody>(entity).is_some() && world.get::<RigidBody>(entity).is_some()
    }) {
        issue(diagnostics, Some(entity), AssemblyIssue::RigidBodyOwned);
        return;
    }
    let conflicts = conflicting_entities(world);
    let mut members = Vec::new();
    for &entity in entities {
        let failure = if world.get::<AssemblyBody>(entity).is_some() {
            Some(AssemblyIssue::RigidBodyOwned)
        } else if contains(world, entity) {
            Some(AssemblyIssue::AlreadyManaged)
        } else if conflicts.contains(&entity) {
            Some(AssemblyIssue::OwnershipConflict)
        } else if world
            .get::<Collider>(entity)
            .is_some_and(|collider| collider.sensor)
        {
            Some(AssemblyIssue::SensorUnsupported)
        } else if world.get::<RigidBody>(entity).is_none()
            || bindings
                .bodies
                .get(&entity)
                .is_none_or(|binding| !binding.active || !physics.bodies.contains(binding.handle))
        {
            Some(AssemblyIssue::InvalidMembers)
        } else {
            None
        };
        if let Some(failure) = failure {
            issue(diagnostics, Some(entity), failure);
            return;
        }
        let handle = bindings.bodies[&entity].handle;
        if bindings
            .assembly_bodies
            .values()
            .any(|alias| *alias == handle)
            || physics.aero_body(handle).is_some()
            || physics.bodies.is_sensor(handle) == Some(true)
        {
            issue(diagnostics, Some(entity), AssemblyIssue::OwnershipConflict);
            return;
        }
        members.push(Member {
            entity,
            original: handle,
            local: Isometry::new(
                physics.bodies.position(handle).unwrap(),
                physics.bodies.orientation(handle).unwrap(),
            ),
            collider: world.get::<Collider>(entity).copied(),
            removed_rigid: false,
            removed_velocity: false,
        });
    }
    members.sort_by_key(|member| body_key(member.original));
    let handles: Vec<_> = members.iter().map(|member| member.original).collect();
    if let Some(failure) = joint_policy(physics, &handles) {
        issue(diagnostics, None, failure);
        return;
    }
    let joints = physics
        .assemblies
        .connections()
        .filter(|edge| handles.contains(&edge.a) || handles.contains(&edge.b))
        .filter_map(|edge| edge.joint)
        .filter(|joint| !physics.breakable_joints.contains(*joint))
        .collect();

    // Resolve inheritance against each original member, not the proxy's first
    // material. Core validates these policies and final geometry in one atomic
    // transaction; no world clone or second compound registration is needed.
    let mut policies = Vec::new();
    for member in &members {
        let Some(collider) = physics.bodies.collider(member.original) else {
            continue;
        };
        let material = physics.bodies.material(member.original).unwrap();
        if let Some(ColliderShape::Compound { compound, .. }) = physics.shapes.get(collider) {
            let Some(data) = physics.shapes.compound(*compound) else {
                issue(
                    diagnostics,
                    None,
                    AssemblyIssue::MergeRejected(AssemblyWorldError::UnsupportedCollider),
                );
                return;
            };
            for policy in data.policies() {
                policies.push(CompoundLeafPolicy {
                    material: Some(policy.material.unwrap_or(material)),
                    self_collision: policy.self_collision,
                });
            }
        } else {
            policies.push(CompoundLeafPolicy {
                material: Some(material),
                self_collision: None,
            });
        }
        if policies.len() > MAX_COMPOUND_CHILDREN {
            issue(
                diagnostics,
                None,
                AssemblyIssue::MergeRejected(AssemblyWorldError::UnsupportedCollider),
            );
            return;
        }
    }
    let proxy = match physics.merge_assembly_with_leaf_policies(&handles, &policies) {
        Ok(proxy) => proxy,
        Err(error) => {
            issue(diagnostics, None, AssemblyIssue::MergeRejected(error));
            return;
        }
    };
    let inverse = Isometry::new(
        physics.bodies.position(proxy).unwrap(),
        physics.bodies.orientation(proxy).unwrap(),
    )
    .inverse();
    for member in &mut members {
        member.local = inverse.mul(&member.local);
    }
    let canonical = *entities.iter().min().unwrap();
    for member in &members {
        bindings.entities.remove(&body_key(member.original));
        bindings
            .retired
            .insert(body_key(member.original), member.entity);
        bindings.bodies.get_mut(&member.entity).unwrap().handle = proxy;
    }
    bindings.entities.insert(body_key(proxy), canonical);
    world.resource_mut::<RigidAssemblies>().insert(Assembly {
        proxy,
        members,
        joints,
        release_pending: false,
    });
}

fn release_assembly(
    world: &mut World,
    physics: &mut PhysicsWorldResource,
    bindings: &mut PhysicsBindings,
    assemblies: &mut RigidAssemblies,
    proxy: BodyHandle,
) -> Result<(), AssemblyWorldError> {
    let assembly = assemblies
        .by_proxy
        .get(&body_key(proxy))
        .ok_or(AssemblyWorldError::NotMerged)?;
    // Core returns bodies in original handle order, not Entity order.
    // Graph restoration is fallible too. Keep both ownership and the live
    // world unchanged if a caller's low-level graph mutation rejects a split.
    let originals: Vec<_> = assembly
        .members
        .iter()
        .map(|member| member.original)
        .collect();
    let handles = physics.split_assembly_checked(proxy, &originals)?;
    let canonical = assembly
        .members
        .iter()
        .map(|member| member.entity)
        .min()
        .unwrap();
    bindings.entities.remove(&body_key(proxy));
    bindings.retired.insert(body_key(proxy), canonical);
    for (member, handle) in assembly.members.iter().zip(handles) {
        let binding = bindings
            .bodies
            .get_mut(&member.entity)
            .expect("owned member binding");
        binding.handle = handle;
        bindings.entities.insert(body_key(handle), member.entity);
        let signals = world.resource_mut::<RemovalSignals>();
        if member.removed_rigid {
            signals.rigid.insert(member.entity);
        }
        if member.removed_velocity {
            signals.velocity.insert(member.entity);
        }
        // Keep last-output caches: unchanged authoring must not replay the old
        // pose or twist over the live rigid motion reconstructed by core split.
    }
    assemblies.remove(&body_key(proxy));
    Ok(())
}

/// Applies a core-generated automatic split without calling split again.
/// No binding changes are committed until the entire report is validated.
pub(super) fn apply_break_report(
    world: &mut World,
    physics: &PhysicsWorldResource,
    bindings: &mut PhysicsBindings,
    assemblies: &mut RigidAssemblies,
    report: &prism_physics_core::AssemblySplitReport,
    diagnostics: &mut AssemblyDiagnostics,
) -> BreakReportOutcome {
    let key = body_key(report.proxy);
    let Some(assembly) = assemblies.by_proxy.get(&key).cloned() else {
        return BreakReportOutcome::Unowned;
    };
    let valid = assembly.proxy == report.proxy
        && !physics.bodies.contains(report.proxy)
        && assembly.members.len() == report.members.len()
        && assembly
            .members
            .iter()
            .zip(&report.members)
            .all(|(member, remap)| member.original == remap.original)
        && report
            .members
            .iter()
            .all(|remap| physics.bodies.contains(remap.current))
        && report
            .members
            .iter()
            .map(|remap| body_key(remap.current))
            .collect::<BTreeSet<_>>()
            .len()
            == report.members.len()
        && assembly.members.iter().all(|member| {
            bindings
                .bodies
                .get(&member.entity)
                .is_some_and(|binding| binding.handle == report.proxy)
                && !bindings.assembly_bodies.contains_key(&member.entity)
        })
        && remap_targets_available(
            bindings,
            report,
            &assembly
                .members
                .iter()
                .map(|member| member.entity)
                .collect::<Vec<_>>(),
        );
    if !valid {
        issue(diagnostics, None, AssemblyIssue::OwnershipLost);
        assemblies.by_proxy.get_mut(&key).unwrap().release_pending = true;
        return BreakReportOutcome::Retry;
    }

    let canonical = assembly
        .members
        .iter()
        .map(|member| member.entity)
        .min()
        .expect("managed assembly has at least one member");
    bindings.entities.remove(&key);
    bindings.retired.insert(key, canonical);
    for (member, remap) in assembly.members.iter().zip(&report.members) {
        let binding = bindings
            .bodies
            .get_mut(&member.entity)
            .expect("preflighted member binding");
        binding.handle = remap.current;
        bindings
            .entities
            .insert(body_key(remap.current), member.entity);
        let signals = world.resource_mut::<RemovalSignals>();
        if member.removed_rigid {
            signals.rigid.insert(member.entity);
        }
        if member.removed_velocity {
            signals.velocity.insert(member.entity);
        }
    }
    assemblies.remove(&key);
    BreakReportOutcome::Applied
}

pub(super) fn split(
    world: &mut World,
    physics: &mut PhysicsWorldResource,
    bindings: &mut PhysicsBindings,
    diagnostics: &mut AssemblyDiagnostics,
    entity: Entity,
) {
    let proxy = bindings.bodies[&entity].handle;
    let mut assemblies = world.remove_resource::<RigidAssemblies>().unwrap();
    if let Err(error) = release_assembly(world, physics, bindings, &mut assemblies, proxy) {
        if let Some(assembly) = assemblies.by_proxy.get_mut(&body_key(proxy)) {
            assembly.release_pending = true;
        }
        issue(
            diagnostics,
            Some(entity),
            AssemblyIssue::SplitRejected(error),
        );
    }
    world.insert_resource(assemblies);
}

#[cfg(test)]
mod reverse_index_tests {
    use super::*;
    use prism_physics_core::BodyDesc;

    fn entity(slot: u32, generation: u32) -> Entity {
        Entity::from_bits((u64::from(generation) << 32) | u64::from(slot)).unwrap()
    }

    fn assembly(proxy: BodyHandle, members: &[(Entity, Isometry)]) -> Assembly {
        Assembly {
            proxy,
            members: members
                .iter()
                .map(|&(entity, local)| Member {
                    entity,
                    original: BodyHandle::INVALID,
                    local,
                    collider: None,
                    removed_rigid: false,
                    removed_velocity: false,
                })
                .collect(),
            joints: Vec::new(),
            release_pending: false,
        }
    }

    #[test]
    fn lookup_uses_member_order_and_full_entity_generation() {
        let mut physics = PhysicsWorldResource::default();
        let first = physics.spawn(BodyDesc::dynamic_at(Vec3::ZERO));
        let second = physics.spawn(BodyDesc::dynamic_at(Vec3::X));
        let old = entity(3, 1);
        let recycled = entity(3, 2);
        let earlier = entity(1, 1);
        let frame = Isometry::new(Vec3::new(2.0, -1.0, 4.0), Quat::from_rotation_z(0.7));
        let mut assemblies = RigidAssemblies::default();
        assemblies.insert(assembly(
            first,
            &[(old, frame), (earlier, Isometry::IDENTITY)],
        ));
        assemblies.insert(assembly(second, &[(recycled, Isometry::IDENTITY)]));

        assert_eq!(assemblies.by_member[&old], (body_key(first), 0));
        assert_eq!(assemblies.by_member[&earlier], (body_key(first), 1));
        assert_eq!(assemblies.member(old).unwrap().1.local, frame);
        assert_eq!(assemblies.member(recycled).unwrap().0.proxy, second);
        assert!(assemblies.member(entity(3, 3)).is_none());

        assemblies.remove(&body_key(first)).unwrap();
        assert!(assemblies.member(old).is_none());
        assert!(assemblies.member(earlier).is_none());
        assert_eq!(assemblies.member(recycled).unwrap().0.proxy, second);
        assert_eq!(assemblies.by_member.len(), 1);
    }

    #[test]
    fn local_frame_preserves_rotation_and_pending_member_identity() {
        let mut world = World::new();
        let member_entity = entity(8, 1);
        assert!(!contains(&world, member_entity));
        assert!(local_frame(&world, member_entity).is_none());
        let mut physics = PhysicsWorldResource::default();
        let proxy = physics.spawn(BodyDesc::dynamic_at(Vec3::ZERO));
        let frame = Isometry::new(Vec3::new(1.0, 2.0, -3.0), Quat::from_rotation_y(0.9));
        let mut pending = assembly(proxy, &[(member_entity, frame)]);
        pending.release_pending = true;
        pending.members[0].removed_rigid = true;
        pending.members[0].removed_velocity = true;
        let mut assemblies = RigidAssemblies::default();
        assemblies.insert(pending);
        world.insert_resource(assemblies);

        // Ownership survives ECS removal until a successful split, without
        // claiming a new entity that happens to reuse the same slot.
        assert!(contains(&world, member_entity));
        assert!(blocks_writeback(&world, member_entity));
        assert_eq!(local_frame(&world, member_entity), Some(frame));
        assert_eq!(offset(&world, member_entity), Some(frame.translation));
        assert!(!contains(&world, entity(8, 2)));
        assert!(local_frame(&world, entity(8, 2)).is_none());
    }

    #[test]
    fn rejected_release_keeps_reverse_index_and_removal_signals_for_retry() {
        let mut world = World::new();
        let mut physics = PhysicsWorldResource::default();
        // An externally changed/non-merged proxy rejects the staged split.
        let proxy = physics.spawn(BodyDesc::dynamic_at(Vec3::ZERO));
        let owned = entity(4, 1);
        let mut pending = assembly(proxy, &[(owned, Isometry::IDENTITY)]);
        pending.release_pending = true;
        pending.members[0].removed_rigid = true;
        pending.members[0].removed_velocity = true;
        let mut assemblies = RigidAssemblies::default();
        assemblies.insert(pending);
        let mut bindings = PhysicsBindings::default();

        for _ in 0..2 {
            assert!(release_assembly(
                &mut world,
                &mut physics,
                &mut bindings,
                &mut assemblies,
                proxy,
            )
            .is_err());
            let (assembly, member) = assemblies.member(owned).unwrap();
            assert!(assembly.release_pending);
            assert!(member.removed_rigid && member.removed_velocity);
            assert_eq!(assemblies.by_member[&owned], (body_key(proxy), 0));
            assert!(physics.bodies.contains(proxy));
        }
    }

    #[test]
    fn replacing_proxy_record_rebuilds_indices_without_stale_members() {
        let mut physics = PhysicsWorldResource::default();
        let proxy = physics.spawn(BodyDesc::dynamic_at(Vec3::ZERO));
        let first = entity(1, 1);
        let second = entity(2, 1);
        let mut assemblies = RigidAssemblies::default();
        assemblies.insert(assembly(proxy, &[(first, Isometry::IDENTITY)]));
        assemblies.insert(assembly(proxy, &[(second, Isometry::IDENTITY)]));
        assert!(assemblies.member(first).is_none());
        assert_eq!(assemblies.by_member[&second], (body_key(proxy), 0));
        assemblies.remove(&body_key(proxy)).unwrap();
        assert!(assemblies.by_member.is_empty());
        assert!(assemblies.by_proxy.is_empty());
        assert!(assemblies.remove(&body_key(proxy)).is_none());
    }

    fn pending_report_fixture() -> (World, [Entity; 2], prism_physics_core::AssemblySplitReport) {
        let mut world = World::new();
        world.init_resource::<RemovalSignals>();
        let entities = [world.spawn(()), world.spawn(())];
        let mut physics = PhysicsWorldResource::default();
        let originals = [
            physics.spawn(BodyDesc::dynamic_at(-Vec3::X)),
            physics.spawn(BodyDesc::dynamic_at(Vec3::X)),
        ];
        physics
            .connect_assembly(
                originals[0],
                originals[1],
                None,
                prism_physics_core::JointKind::Distance(prism_physics_core::DistanceJoint::rigid(
                    2.0,
                )),
                None,
            )
            .unwrap();
        let proxy = physics.merge_assembly(&originals).unwrap();
        let mut owned = assembly(proxy, &entities.map(|entity| (entity, Isometry::IDENTITY)));
        for (member, original) in owned.members.iter_mut().zip(originals) {
            member.original = original;
        }
        owned.members[0].removed_velocity = true;
        let mut assemblies = RigidAssemblies::default();
        assemblies.insert(owned);
        let mut bindings = PhysicsBindings::default();
        for entity in entities {
            bindings.bodies.insert(
                entity,
                BodyBinding {
                    handle: proxy,
                    authored: RigidBody::dynamic(),
                    pose: Transform::from_xyz(4.0, 5.0, 6.0),
                    velocity: Some(Velocity::default()),
                    active: true,
                },
            );
        }
        bindings.entities.insert(body_key(proxy), entities[0]);
        let currents = physics.split_assembly(proxy).unwrap();
        let report = prism_physics_core::AssemblySplitReport {
            proxy,
            members: originals
                .into_iter()
                .zip(currents)
                .map(
                    |(original, current)| prism_physics_core::AssemblyMemberRemap {
                        original,
                        current,
                    },
                )
                .collect(),
        };
        world.insert_resource(PendingAssemblySplits(BTreeMap::from([(
            body_key(proxy),
            report.clone(),
        )])));
        world.insert_resource(physics);
        world.insert_resource(bindings);
        world.insert_resource(assemblies);
        (world, entities, report)
    }

    #[test]
    fn missing_later_binding_keeps_all_maps_and_report_until_atomic_retry() {
        let (mut world, entities, report) = pending_report_fixture();
        let missing = world
            .resource_mut::<PhysicsBindings>()
            .bodies
            .remove(&entities[1])
            .unwrap();
        for _ in 0..2 {
            consume_break_reports(&mut world);
            let bindings = world.resource::<PhysicsBindings>();
            assert_eq!(bindings.bodies[&entities[0]].handle, report.proxy);
            assert_eq!(
                bindings.entities,
                BTreeMap::from([(body_key(report.proxy), entities[0])])
            );
            assert!(bindings.retired.is_empty());
            assert!(world
                .resource::<RigidAssemblies>()
                .by_member
                .contains_key(&entities[0]));
            assert_eq!(world.resource::<PendingAssemblySplits>().0.len(), 1);
            assert!(blocks_writeback(&world, entities[0]));
            assert!(!world
                .resource::<RemovalSignals>()
                .velocity
                .contains(&entities[0]));
        }
        world
            .resource_mut::<PhysicsBindings>()
            .bodies
            .insert(entities[1], missing);
        consume_break_reports(&mut world);
        assert!(world.resource::<PendingAssemblySplits>().0.is_empty());
        assert!(world.resource::<RigidAssemblies>().by_member.is_empty());
        let bindings = world.resource::<PhysicsBindings>();
        for (entity, remap) in entities.into_iter().zip(&report.members) {
            assert_eq!(bindings.body(entity), Some(remap.current));
            assert_eq!(bindings.entity(remap.current), Some(entity));
            assert_eq!(
                bindings.bodies[&entity].pose,
                Transform::from_xyz(4.0, 5.0, 6.0)
            );
            assert_eq!(bindings.bodies[&entity].velocity, Some(Velocity::default()));
        }
        assert!(world
            .resource::<RemovalSignals>()
            .velocity
            .contains(&entities[0]));
        consume_break_reports(&mut world);
        assert!(world.resource::<PendingAssemblySplits>().0.is_empty());
    }

    #[test]
    fn wrong_generation_duplicate_targets_and_foreign_ownership_are_not_partially_applied() {
        for fault in 0..3 {
            let (mut world, entities, report) = pending_report_fixture();
            let foreign = world.spawn(());
            match fault {
                0 => {
                    world
                        .resource_mut::<PendingAssemblySplits>()
                        .0
                        .get_mut(&body_key(report.proxy))
                        .unwrap()
                        .members[1]
                        .original = BodyHandle::INVALID
                }
                1 => {
                    world
                        .resource_mut::<PendingAssemblySplits>()
                        .0
                        .get_mut(&body_key(report.proxy))
                        .unwrap()
                        .members[1]
                        .current = report.members[0].current
                }
                _ => {
                    world
                        .resource_mut::<PhysicsBindings>()
                        .assembly_bodies
                        .insert(foreign, report.members[1].current);
                }
            }
            consume_break_reports(&mut world);
            assert_eq!(
                entities.map(|entity| world.resource::<PhysicsBindings>().body(entity).unwrap()),
                [report.proxy; 2]
            );
            assert!(world.resource::<PhysicsBindings>().retired.is_empty());
            assert_eq!(world.resource::<PendingAssemblySplits>().0.len(), 1);
            // Repair only the conflicting data. The retained ownership record
            // is sufficient to complete the original report, without a split.
            world
                .resource_mut::<PendingAssemblySplits>()
                .0
                .insert(body_key(report.proxy), report.clone());
            world
                .resource_mut::<PhysicsBindings>()
                .assembly_bodies
                .remove(&foreign);
            consume_break_reports(&mut world);
            assert!(world.resource::<PendingAssemblySplits>().0.is_empty());
            for (entity, remap) in entities.into_iter().zip(&report.members) {
                assert_eq!(
                    world.resource::<PhysicsBindings>().body(entity),
                    Some(remap.current)
                );
            }
        }
    }
}
