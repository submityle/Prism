use prism_app::EngineClocks;
use prism_physics_core::{PhysicsEvent, Solver};

use crate::*;

/// Retained staging for persistent wrenches and transactional GPU field steps.
#[derive(Resource, Default)]
pub(crate) struct StepScratch {
    forces: Vec<(BodyHandle, ExternalForce, Vec3)>,
    pending_forces: prism_physics_core::dynamics::force::ForceAccumulator,
    sleep_states: Vec<(usize, bool, f32)>,
}

impl StepScratch {
    fn checkpoint(
        &mut self,
        physics: &PhysicsWorldResource,
        targets: impl Iterator<Item = BodyHandle>,
    ) {
        self.pending_forces.clone_from(&physics.external_forces);
        self.sleep_states.clear();
        self.sleep_states.extend(
            self.forces
                .iter()
                .map(|(handle, _, _)| *handle)
                .chain(targets)
                .filter_map(|handle| {
                    Some((
                        handle.index() as usize,
                        physics.bodies.is_sleeping(handle)?,
                        physics.bodies.sleep_timer(handle)?,
                    ))
                }),
        );
    }

    fn restore(&self, physics: &mut PhysicsWorldResource) {
        physics.external_forces.clone_from(&self.pending_forces);
        let view = physics.bodies.solver_view_mut();
        for &(slot, sleeping, timer) in &self.sleep_states {
            view.sleeping[slot] = sleeping;
            view.sleep_timers[slot] = timer;
        }
    }
}

#[cfg(test)]
mod scratch_tests {
    use super::*;

    #[test]
    fn retained_checkpoint_restores_queued_wrench_and_sleep_without_reallocation() {
        let mut physics = PhysicsWorldResource::default();
        let bodies: Vec<_> = (0..32)
            .map(|_| physics.spawn(BodyDesc::dynamic_at(Vec3::ZERO)))
            .collect();
        let mut scratch = StepScratch::default();
        for &body in &bodies {
            scratch
                .forces
                .push((body, ExternalForce::default(), Vec3::ZERO));
            physics.apply_force(body, Vec3::X, Vec3::ZERO);
        }
        scratch.checkpoint(&physics, std::iter::empty());
        let force_pointer = scratch.forces.as_ptr();
        let sleep_pointer = scratch.sleep_states.as_ptr();
        let force_capacity = scratch.forces.capacity();
        let sleep_capacity = scratch.sleep_states.capacity();

        for count in [8, 0, 16, 1] {
            scratch.forces.clear();
            physics.external_forces.clear();
            for &body in bodies.iter().take(count) {
                scratch
                    .forces
                    .push((body, ExternalForce::default(), Vec3::ZERO));
                physics.apply_force(body, Vec3::Y, Vec3::ZERO);
                let view = physics.bodies.solver_view_mut();
                view.sleeping[body.index() as usize] = true;
                view.sleep_timers[body.index() as usize] = 0.875;
            }
            let queued = physics.external_forces.clone();
            // Include a grab-only target and a duplicate target: both must
            // preserve the pre-attempt state without depending on source order.
            let grab = bodies[31];
            {
                let view = physics.bodies.solver_view_mut();
                view.sleeping[grab.index() as usize] = true;
                view.sleep_timers[grab.index() as usize] = 0.625;
            }
            scratch.checkpoint(&physics, [grab, bodies[0]].into_iter());
            for &body in bodies.iter().take(count).chain(std::iter::once(&grab)) {
                physics.apply_force(body, Vec3::Z, Vec3::ZERO);
            }
            scratch.restore(&mut physics);
            assert_eq!(physics.external_forces, queued);
            assert_eq!(physics.bodies.is_sleeping(grab), Some(true));
            assert_eq!(physics.bodies.sleep_timer(grab), Some(0.625));
            for &body in bodies.iter().take(count) {
                assert_eq!(physics.bodies.is_sleeping(body), Some(true));
                assert_eq!(physics.bodies.sleep_timer(body), Some(0.875));
            }
            assert_eq!(scratch.forces.as_ptr(), force_pointer);
            assert_eq!(scratch.sleep_states.as_ptr(), sleep_pointer);
            assert_eq!(scratch.forces.capacity(), force_capacity);
            assert_eq!(scratch.sleep_states.capacity(), sleep_capacity);
        }
    }
}

fn issue(diagnostics: &mut PhysicsDiagnostics, entity: Option<Entity>, issue: PhysicsIssue) {
    diagnostics.issues.push(PhysicsDiagnostic { entity, issue });
}

fn physics_vec(v: prism_math::Vec3) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

fn native_vec(v: Vec3) -> prism_math::Vec3 {
    prism_math::Vec3::new(v.x, v.y, v.z)
}

fn physics_quat(q: prism_math::Quat) -> Quat {
    Quat::from_array(q.to_array())
}

fn valid_body(body: RigidBody) -> bool {
    body.mass.inv_mass.is_finite()
        && body.mass.inv_mass >= 0.0
        && body.mass.inv_inertia.is_finite()
        && body.mass.inv_inertia.min_element() >= 0.0
        && body.linear_damping.is_finite()
        && body.linear_damping >= 0.0
        && body.angular_damping.is_finite()
        && body.angular_damping >= 0.0
}

fn valid_velocity(velocity: Velocity) -> bool {
    velocity.linear.is_finite() && velocity.angular.is_finite()
}

pub(crate) fn validated_pose(world: &World, entity: Entity) -> Result<Transform, PhysicsIssue> {
    let pose = *world
        .get::<Transform>(entity)
        .ok_or(PhysicsIssue::MissingTransform)?;
    if !world.relation_targets::<ChildOf>(entity).is_empty() {
        return Err(PhysicsIssue::ParentedBody);
    }
    if pose.scale != prism_math::Vec3::ONE {
        return Err(PhysicsIssue::NonUnitScale);
    }
    if !physics_vec(pose.translation).is_finite()
        || !pose.rotation.is_finite()
        || (pose.rotation.length_squared() - 1.0).abs() > 1e-4
    {
        return Err(PhysicsIssue::InvalidAuthoring);
    }
    Ok(pose)
}

fn resolve_collider(
    physics: &mut PhysicsWorld,
    collider: Option<Collider>,
) -> Result<Option<ColliderHandle>, PhysicsIssue> {
    let Some(collider) = collider else {
        return Ok(None);
    };
    let material = collider.material;
    if !material.friction.is_finite()
        || material.friction < 0.0
        || !material.restitution.is_finite()
        || !(0.0..=1.0).contains(&material.restitution)
    {
        return Err(PhysicsIssue::InvalidAuthoring);
    }
    let shape = match collider.shape {
        CollisionShape::Registered(handle) => {
            return physics
                .shapes
                .get(handle)
                .map(|_| Some(handle))
                .ok_or(PhysicsIssue::MissingShape);
        }
        CollisionShape::PublishedMesh { handle, .. } => {
            return physics
                .shapes
                .get(handle)
                .map(|_| Some(handle))
                .ok_or(PhysicsIssue::MissingShape);
        }
        CollisionShape::Analytic(shape) => shape,
    };
    let valid = match shape {
        ColliderShape::Sphere { radius } => radius.is_finite() && radius > 0.0,
        ColliderShape::Cuboid { half_extents } => {
            half_extents.is_finite() && half_extents.min_element() > 0.0
        }
        ColliderShape::Capsule {
            radius,
            half_height,
        } => radius.is_finite() && radius > 0.0 && half_height.is_finite() && half_height >= 0.0,
        ColliderShape::Plane { normal, offset } => {
            normal.is_finite()
                && offset.is_finite()
                && (normal.length_squared() - 1.0).abs() <= 1e-4
        }
        _ => return Err(PhysicsIssue::UnsupportedShape),
    };
    if !valid {
        return Err(PhysicsIssue::InvalidAuthoring);
    }
    // The core registry is append-only. Deduplicate analytic authoring across
    // edits/rebindings rather than leaking one shape allocation per fixed tick.
    for index in 0..physics.shapes.len() {
        let handle = ColliderHandle(index as u32);
        if physics.shapes.get(handle) == Some(&shape) {
            return Ok(Some(handle));
        }
    }
    Ok(Some(physics.shapes.insert(shape)))
}

fn retire_body(
    physics: &mut PhysicsWorld,
    bindings: &mut PhysicsBindings,
    diagnostics: &mut PhysicsDiagnostics,
    entity: Entity,
) -> bool {
    let Some(binding) = bindings.bodies.get_mut(&entity) else {
        return true;
    };
    let handle = binding.handle;
    if !detach_core_body(physics, handle) {
        binding.active = false;
        issue(diagnostics, Some(entity), PhysicsIssue::RemovalRefused);
        return false;
    }
    bindings.bodies.remove(&entity);
    let key = (handle.index(), handle.generation());
    bindings.entities.remove(&key);
    bindings.retired.insert(key, entity);
    true
}

/// Removes one core body and every core graph edge that names it.
///
/// Returns `false` when the core refuses the removal (a body participating in a
/// merged assembly proxy), leaving the world untouched so the caller can record
/// a typed refusal. Shared with [`crate::destruction`], which removes the
/// original body only after a fracture has been fully validated.
pub(crate) fn detach_core_body(physics: &mut PhysicsWorld, handle: BodyHandle) -> bool {
    // Capture graph edges before core removal erases them. These include
    // disabled joints created through PhysicsWorld::spawn_joint.
    let mut joints: Vec<_> = physics
        .assemblies
        .connections()
        .filter(|c| c.a == handle || c.b == handle)
        .filter_map(|c| c.joint)
        .collect();
    if physics.bodies.contains(handle) && !physics.remove_body(handle) {
        return false;
    }
    // Also cover enabled joints inserted directly into joint storage. Disabled
    // raw-storage joints have no public complete iterator and remain caller-owned.
    joints.extend(
        physics
            .joints
            .active_entries()
            .filter(|(_, j)| j.anchor_a.body == handle || j.anchor_b.body == handle)
            .map(|(h, _)| h),
    );
    joints.sort_by_key(|h| (h.index(), h.generation()));
    joints.dedup();
    for joint in joints {
        physics.breakable_joints.unregister(joint);
        physics.joints.remove(joint);
    }
    true
}

fn retire_soft(physics: &mut PhysicsWorld, bindings: &mut PhysicsBindings, entity: Entity) {
    if let Some(binding) = bindings.soft.remove(&entity) {
        physics.remove_soft_body(binding.handle);
        bindings
            .soft_entities
            .remove(&(binding.handle.index(), binding.handle.generation()));
    }
}

pub(crate) fn reconcile(world: &mut World) {
    let mut physics = world.remove_resource::<PhysicsWorldResource>().unwrap();
    let mut bindings = world.remove_resource::<PhysicsBindings>().unwrap();
    let mut diagnostics = world.remove_resource::<PhysicsDiagnostics>().unwrap();
    let signals = std::mem::take(world.resource_mut::<RemovalSignals>());
    diagnostics.tick = diagnostics.tick.wrapping_add(1);
    diagnostics.simulated_dt = 0.0;
    diagnostics.issues.clear();

    let old_entities: Vec<_> = bindings.bodies.keys().copied().collect();
    // Always retry a previously refused removal, even if authoring was repaired.
    for entity in old_entities {
        if assembly::rigid::contains(world, entity) {
            continue;
        }
        if signals.rigid.contains(&entity)
            || world.get::<RigidBody>(entity).is_none()
            || !bindings.bodies[&entity].active
        {
            retire_body(&mut physics, &mut bindings, &mut diagnostics, entity);
        }
    }

    let query = world.query::<(Entity, &RigidBody)>();
    let mut authored: Vec<_> = query.iter(world).map(|(e, b)| (e, *b)).collect();
    authored.sort_by_key(|(e, _)| *e);
    for (entity, body) in authored {
        if assembly::rigid::contains(world, entity) {
            continue;
        }
        // Do not overwrite the retained entry after core refused removal.
        if bindings.bodies.get(&entity).is_some_and(|b| !b.active) {
            continue;
        }
        let inputs = (|| {
            let pose = validated_pose(world, entity)?;
            let velocity = world.get::<Velocity>(entity).copied();
            if !valid_body(body) || velocity.is_some_and(|v| !valid_velocity(v)) {
                return Err(PhysicsIssue::InvalidAuthoring);
            }
            let collider = world.get::<Collider>(entity).copied();
            let shape = resolve_collider(&mut physics, collider)?;
            Ok((pose, velocity, collider, shape))
        })();
        let (pose, velocity, collider, shape) = match inputs {
            Ok(inputs) => inputs,
            Err(error) => {
                issue(&mut diagnostics, Some(entity), error);
                retire_body(&mut physics, &mut bindings, &mut diagnostics, entity);
                continue;
            }
        };

        let mut spawn_velocity = velocity.unwrap_or_default();
        let mut spawn_pose = pose;
        if let Some(old) = bindings.bodies.get(&entity).cloned() {
            let stale = !physics.bodies.contains(old.handle);
            if stale || body != old.authored {
                if stale {
                    issue(&mut diagnostics, Some(entity), PhysicsIssue::StaleBody);
                } else {
                    // Preserve live resource-side edits when rebuilding immutable
                    // mass/kind/damping fields, unless ECS authored an override.
                    if pose == old.pose {
                        spawn_pose.translation =
                            native_vec(physics.bodies.position(old.handle).unwrap());
                        let q = physics.bodies.orientation(old.handle).unwrap();
                        spawn_pose.rotation = prism_math::Quat::from_xyzw(q.x, q.y, q.z, q.w);
                    }
                    if velocity == old.velocity && !signals.velocity.contains(&entity) {
                        spawn_velocity = Velocity {
                            linear: physics.bodies.linear_velocity(old.handle).unwrap(),
                            angular: physics.bodies.angular_velocity(old.handle).unwrap(),
                        };
                    }
                }
                if !retire_body(&mut physics, &mut bindings, &mut diagnostics, entity) {
                    continue;
                }
            }
        }

        if !bindings.bodies.contains_key(&entity) {
            let state = BodyDesc {
                kind: body.kind,
                position: physics_vec(spawn_pose.translation),
                orientation: physics_quat(spawn_pose.rotation),
                linear_velocity: spawn_velocity.linear,
                angular_velocity: spawn_velocity.angular,
                mass_properties: body.mass,
                linear_damping: body.linear_damping,
                angular_damping: body.angular_damping,
                ccd: body.ccd,
                collider: shape,
                material: collider.map_or(PhysicsMaterial::default(), |c| c.material),
                is_sensor: collider.is_some_and(|c| c.sensor),
            };
            let handle = physics.spawn(state);
            bindings
                .entities
                .insert((handle.index(), handle.generation()), entity);
            bindings.bodies.insert(
                entity,
                BodyBinding {
                    handle,
                    authored: body,
                    pose,
                    velocity,
                    active: true,
                },
            );
        } else {
            let binding = bindings.bodies.get_mut(&entity).unwrap();
            let handle = binding.handle;
            if pose != binding.pose {
                let position = physics_vec(pose.translation);
                let orientation = physics_quat(pose.rotation);
                physics.bodies.set_position(handle, position);
                physics.bodies.set_prev_position(handle, position);
                physics.bodies.set_orientation(handle, orientation);
                physics.bodies.set_prev_orientation(handle, orientation);
                physics.bodies.wake(handle);
            }
            if velocity != binding.velocity || signals.velocity.contains(&entity) {
                let velocity = velocity.unwrap_or_default();
                physics.bodies.set_linear_velocity(handle, velocity.linear);
                physics
                    .bodies
                    .set_angular_velocity(handle, velocity.angular);
                physics.bodies.wake(handle);
            }
            let material = collider.map_or(PhysicsMaterial::default(), |c| c.material);
            let sensor = collider.is_some_and(|c| c.sensor);
            if physics.bodies.collider(handle) != shape
                || physics.bodies.material(handle) != Some(material)
                || physics.bodies.is_sensor(handle) != Some(sensor)
            {
                physics.bodies.set_collider(handle, shape);
                physics.bodies.set_material(handle, material);
                physics.bodies.set_sensor(handle, sensor);
                physics.bodies.wake(handle);
            }
            binding.pose = pose;
            binding.velocity = velocity;
        }
    }

    let old_soft: Vec<_> = bindings.soft.keys().copied().collect();
    for entity in old_soft {
        if world.get::<SoftBodyBinding>(entity).is_none() || signals.soft.contains(&entity) {
            retire_soft(&mut physics, &mut bindings, entity);
        }
    }
    let query = world.query::<(Entity, &SoftBodyBinding)>();
    let mut soft: Vec<_> = query.iter(world).map(|(e, b)| (e, b.0.clone())).collect();
    soft.sort_by_key(|(e, _)| *e);
    for (entity, authored) in soft {
        let particles = &authored.particles;
        if !authored.config.gravity.is_finite()
            || !authored.config.damping.is_finite()
            || authored.config.damping < 0.0
            || particles
                .positions()
                .iter()
                .chain(particles.prev_positions())
                .chain(particles.velocities())
                .any(|p| !p.is_finite())
            || particles
                .inverse_masses()
                .iter()
                .any(|m| !m.is_finite() || *m < 0.0)
        {
            issue(
                &mut diagnostics,
                Some(entity),
                PhysicsIssue::InvalidAuthoring,
            );
            retire_soft(&mut physics, &mut bindings, entity);
            continue;
        }
        let replace = bindings
            .soft
            .get(&entity)
            .is_none_or(|b| b.authored != authored || !physics.soft_bodies.contains(b.handle));
        if replace {
            if bindings
                .soft
                .get(&entity)
                .is_some_and(|b| !physics.soft_bodies.contains(b.handle))
            {
                issue(&mut diagnostics, Some(entity), PhysicsIssue::StaleSoftBody);
            }
            retire_soft(&mut physics, &mut bindings, entity);
            let handle = physics.spawn_soft_body(authored.clone());
            bindings
                .soft_entities
                .insert((handle.index(), handle.generation()), entity);
            bindings
                .soft
                .insert(entity, SoftBinding { handle, authored });
        }
    }

    // Keep rigid-body aero registrations aligned with generational ECS body
    // bindings. Reconcile in entity order so force reduction is deterministic.
    let aero_query = world.query::<(Entity, &RigidBodyAero)>();
    let mut authored_aero: Vec<_> = aero_query
        .iter(world)
        .map(|(entity, aero)| (entity, aero.0.clone()))
        .collect();
    authored_aero.sort_by_key(|(entity, _)| *entity);
    let desired: BTreeMap<_, _> = authored_aero.into_iter().collect();
    // A welded member's proxy carries the aggregate model core registered in
    // the merge transaction. Re-registering the member's own model on that
    // handle would silently replace the aggregate, so both the stale sweep and
    // the authoring sweep skip welded entities.
    let welded: BTreeSet<Entity> = bindings
        .aero
        .keys()
        .chain(desired.keys())
        .copied()
        .filter(|&entity| assembly::rigid::contains(world, entity))
        .collect();
    let stale: Vec<_> = bindings
        .aero
        .iter()
        .filter_map(|(&entity, (registered_body, _))| {
            let current_body = bindings
                .bodies
                .get(&entity)
                .filter(|binding| binding.active);
            (!welded.contains(&entity)
                && (!desired.contains_key(&entity)
                    || current_body.is_none_or(|binding| {
                        binding.handle != *registered_body
                            || !physics.bodies.contains(binding.handle)
                    })))
            .then_some(entity)
        })
        .collect();
    for entity in stale {
        if let Some((registered_body, _)) = bindings.aero.remove(&entity) {
            physics.unregister_aero_body(registered_body);
        }
    }
    for (entity, config) in desired {
        if welded.contains(&entity) {
            // Drop the stale ECS record without unregistering: the member
            // handle no longer exists and the proxy is core-owned here.
            bindings.aero.remove(&entity);
            continue;
        }
        let Some(body) = bindings
            .bodies
            .get(&entity)
            .filter(|binding| binding.active)
        else {
            continue;
        };
        if bindings.aero.get(&entity) == Some(&(body.handle, config.clone()))
            && physics.aero_body(body.handle) == Some(&config)
        {
            continue;
        }
        if let Some((registered_body, _)) = bindings.aero.remove(&entity) {
            physics.unregister_aero_body(registered_body);
        }
        if physics
            .register_aero_body(body.handle, config.clone())
            .is_err()
        {
            issue(&mut diagnostics, Some(entity), PhysicsIssue::StaleBody);
            continue;
        }
        bindings.aero.insert(entity, (body.handle, config));
    }
    world.insert_resource(physics);
    world.insert_resource(bindings);
    world.insert_resource(diagnostics);
}

fn contact_key(a: BodyHandle, b: BodyHandle) -> (u64, u64) {
    let key = |h: BodyHandle| (u64::from(h.index()) << 32) | u64::from(h.generation());
    let (a, b) = (key(a), key(b));
    (a.min(b), a.max(b))
}

fn contacts(
    physics: &mut PhysicsWorld,
    bindings: &mut PhysicsBindings,
    tick: u64,
) -> Vec<PhysicsContactEvent> {
    let mut raw = physics.drain_contact_events();
    for event in &raw {
        match *event {
            PhysicsEvent::TriggerEntered { sensor, other } => {
                bindings
                    .trigger_roles
                    .insert(contact_key(sensor, other), (sensor, other));
            }
            PhysicsEvent::TriggerExited { sensor, other } => {
                bindings.trigger_roles.remove(&contact_key(sensor, other));
            }
            _ => {}
        }
    }
    // Core tracks overlap by unordered pair, not sensor role. Supply role
    // transitions so downstream consumers can balance enter/exit per endpoint.
    for roles in bindings.trigger_roles.values_mut() {
        let (a, b) = *roles;
        let a_sensor = physics.bodies.is_sensor(a) == Some(true);
        let b_sensor = physics.bodies.is_sensor(b) == Some(true);
        let next = if a_sensor && b_sensor {
            if (a.index(), a.generation()) < (b.index(), b.generation()) {
                (a, b)
            } else {
                (b, a)
            }
        } else if a_sensor {
            (a, b)
        } else {
            (b, a)
        };
        if next != *roles {
            raw.push(PhysicsEvent::TriggerExited {
                sensor: a,
                other: b,
            });
            raw.push(PhysicsEvent::TriggerEntered {
                sensor: next.0,
                other: next.1,
            });
            *roles = next;
        }
    }
    let endpoint = |body: BodyHandle| ContactEndpoint {
        body,
        entity: bindings.entity(body).or_else(|| {
            bindings
                .retired
                .get(&(body.index(), body.generation()))
                .copied()
        }),
    };
    let mut events: Vec<_> = raw
        .into_iter()
        .map(|event| {
            let (kind, a, b) = match event {
                PhysicsEvent::CollisionStarted(pair) => (
                    ContactEventKind::CollisionStarted,
                    pair.first(),
                    pair.second(),
                ),
                PhysicsEvent::CollisionEnded(pair) => (
                    ContactEventKind::CollisionEnded,
                    pair.first(),
                    pair.second(),
                ),
                PhysicsEvent::TriggerEntered { sensor, other } => {
                    (ContactEventKind::TriggerEntered, sensor, other)
                }
                PhysicsEvent::TriggerExited { sensor, other } => {
                    (ContactEventKind::TriggerExited, sensor, other)
                }
            };
            PhysicsContactEvent {
                tick,
                kind,
                first: endpoint(a),
                second: endpoint(b),
            }
        })
        .collect();
    // Preserve transition families (ends before starts) and stable handle order.
    events.sort_by_key(|e| {
        let rank = match e.kind {
            ContactEventKind::CollisionEnded => 0,
            ContactEventKind::TriggerExited => 1,
            ContactEventKind::CollisionStarted => 2,
            ContactEventKind::TriggerEntered => 3,
        };
        (
            rank,
            e.first.body.index(),
            e.first.body.generation(),
            e.second.body.index(),
            e.second.body.generation(),
        )
    });
    events
}

/// Refuses a tick whose aero composition belongs to a different fixed tick.
///
/// Called before [`step`] takes ownership of any resource, so the refusal is
/// limited to diagnostics: the world keeps every bit it had, [`AeroBatchResource`]
/// keeps its sampler and wakes, and the next tick runs normally.
fn refuse_stale_composition(world: &mut World, tick: u64, stale: AeroBatchIssue) {
    {
        let mut diagnostics = world.resource_mut::<PhysicsDiagnostics>();
        diagnostics.simulated_dt = 0.0;
        issue(&mut diagnostics, None, PhysicsIssue::AeroCompositionMismatch);
    }
    let sampler = world.resource::<AeroBatchResource>().label();
    let aero = world.resource_mut::<AeroBatchDiagnostics>();
    *aero = AeroBatchDiagnostics {
        tick,
        active: true,
        sampler: Some(sampler),
        error: Some(AeroBatchFailure {
            completed_substeps: 0,
            issue: stale,
        }),
        ..Default::default()
    };
}

pub(crate) fn step(world: &mut World) {
    // The batch samples models that `field::reconcile` published in
    // `SyncStage::Composition` for this tick. Validate before taking ownership
    // of anything: a reordered schedule must refuse the whole tick with the
    // sampler and its wakes still installed, never lose them, and never sample
    // models that belong to another tick.
    if world.contains_resource::<AeroBatchResource>() {
        let published = world
            .get_resource::<field::AeroComposeEpoch>()
            .map(|epoch| epoch.0);
        let tick = world
            .get_resource::<PhysicsDiagnostics>()
            .map_or(0, |diagnostics| diagnostics.tick);
        if let Some(stale) = aero_batch::stale_composition(published, tick) {
            refuse_stale_composition(world, tick, stale);
            return;
        }
    }
    let dt = world.resource::<EngineClocks>().fixed().delta_secs();
    let mut physics = world.remove_resource::<PhysicsWorldResource>().unwrap();
    let mut solver = world.remove_resource::<PhysicsSolver>().unwrap();
    let mut diagnostics = world.remove_resource::<PhysicsDiagnostics>().unwrap();
    let mut bindings = world.remove_resource::<PhysicsBindings>().unwrap();
    let mut field_runtime = world.remove_resource::<FieldRuntimeResource>();
    let mut aero_batch = world.remove_resource::<AeroBatchResource>();
    let mut scratch = world.remove_resource::<StepScratch>().unwrap();
    let mut grabs = world.remove_resource::<grab::GrabRuntime>().unwrap();
    let mut grab_diagnostics = world.remove_resource::<GrabDiagnostics>().unwrap();
    grab_diagnostics.tick = diagnostics.tick;
    grab_diagnostics.issues.clear();
    let n = physics.config.default_substeps;
    let h = dt / n.max(1) as f32;
    // Batched aero authority for this tick. Reset every tick so the counters
    // never describe an authority that is no longer installed.
    let mut aero_diagnostics = AeroBatchDiagnostics {
        tick: diagnostics.tick,
        active: aero_batch.is_some(),
        sampler: aero_batch.as_ref().map(AeroBatchResource::label),
        requested_substeps: n,
        ..Default::default()
    };
    if aero_batch.is_none() {
        // Removing the resource hands the aero pass back to the core scalar
        // path. Re-stating the default is idempotent and keeps a world that
        // once ran batched from silently suppressing the scalar pass.
        physics.set_aero_pass_authority(prism_physics_core::aero::AeroPassAuthority::Scalar);
    }
    let mut field_diagnostics = FieldRuntimeDiagnostics {
        tick: diagnostics.tick,
        gpu_authority: field_runtime.is_some(),
        requested_substeps: n,
        ..Default::default()
    };
    diagnostics.simulated_dt = 0.0;
    let config = solver.0.config;
    let valid = dt.is_finite()
        && dt > 0.0
        && h.is_finite()
        && h > 0.0
        && (1..=8).contains(&n)
        && physics.config.gravity.is_finite()
        && config.position_iterations > 0
        && config.contact_compliance.is_finite()
        && config.contact_compliance >= 0.0
        && config.restitution_threshold.is_finite()
        && config.restitution_threshold >= 0.0;
    scratch.forces.clear();
    let mut events = contacts(&mut physics, &mut bindings, diagnostics.tick);
    if valid {
        for _ in 0..n {
            // A retained boundary precedes *all* effort and checkpoints. The
            // core solver also retries, but doing so only there is too late:
            // ECS would already have queued another wrench and woken bodies.
            if let Err(source) = physics.retry_joint_boundary() {
                field_diagnostics.error = Some(field_runtime::FieldStepError::JointBoundary {
                    completed_substeps: field_diagnostics.completed_substeps,
                    source,
                });
                issue(&mut diagnostics, None, PhysicsIssue::JointBoundaryFailed);
                break;
            }
            // A successful retry, or the preceding accepted substep, can
            // retire a proxy. Publish that ownership handoff before resolving
            // persistent effort, grab frames, or rollback slots against it.
            let retired_before = bindings.retired.len();
            world.insert_resource(physics);
            world.insert_resource(bindings);
            assembly::consume_break_reports(world);
            physics = world.remove_resource::<PhysicsWorldResource>().unwrap();
            bindings = world.remove_resource::<PhysicsBindings>().unwrap();
            if field_diagnostics.completed_substeps == 0 || bindings.retired.len() != retired_before
            {
                scratch.forces.clear();
                for (&entity, binding) in &bindings.bodies {
                    if !binding.active {
                        continue;
                    }
                    if let Some(force) = world.get::<ExternalForce>(entity).copied() {
                        if force.force.is_finite() && force.torque.is_finite() {
                            scratch.forces.push((
                                binding.handle,
                                force,
                                assembly::rigid::offset(world, entity).unwrap_or(Vec3::ZERO),
                            ));
                        } else if !diagnostics.issues.iter().any(|diagnostic| {
                            diagnostic.entity == Some(entity)
                                && diagnostic.issue == PhysicsIssue::InvalidAuthoring
                        }) {
                            issue(
                                &mut diagnostics,
                                Some(entity),
                                PhysicsIssue::InvalidAuthoring,
                            );
                        }
                    }
                }
                // Rebinding must not erase a drive rejection from an already
                // integrated prefix. Initial resolution happens only after the
                // retry, so a retired proxy cannot produce a false rejection.
                let previous_issues = if field_diagnostics.completed_substeps == 0 {
                    Vec::new()
                } else {
                    std::mem::take(&mut grab_diagnostics.issues)
                };
                grab::prepare(
                    world,
                    &physics,
                    &bindings,
                    &mut grabs,
                    &mut grab_diagnostics,
                    diagnostics.tick,
                );
                for diagnostic in previous_issues {
                    if !grab_diagnostics.issues.contains(&diagnostic) {
                        grab_diagnostics.issues.push(diagnostic);
                    }
                }
            }
            // The GPU/core contract rejects a field batch before advancing
            // this substep. Preserve caller-queued forces but roll back this
            // attempt's persistent ECS wrench and its wake side effects. Take
            // the checkpoint per substep so an earlier committed prefix stays
            // intact. The CPU path does not take a checkpoint; the GPU path
            // retains capacities between substeps and fixed ticks.
            if field_runtime.is_some() || aero_batch.is_some() {
                scratch.checkpoint(&physics, grabs.targets());
            }
            for &(handle, force, offset) in &scratch.forces {
                if let Some(position) = physics.bodies.position(handle) {
                    let position = position + physics.bodies.orientation(handle).unwrap() * offset;
                    if force.force != Vec3::ZERO {
                        physics.apply_force(handle, force.force, position);
                    }
                    if force.torque != Vec3::ZERO {
                        physics.apply_torque(handle, force.torque);
                    }
                }
            }
            grabs.apply(&mut physics, &mut grab_diagnostics, h);
            // Batched aero authority: one sample pass over the whole world per
            // substep, queued into the same force accumulator the scalar pass
            // uses. The core stepper marks the authority `Batched`, so the
            // solver's `prepare_external_substep` will sample no per-body aero
            // and will consume these loads exactly once. Running here (after
            // persistent ECS/grab effort, before the solver) keeps the pending
            // added-mass term identical to the scalar path and makes a refusal
            // fully atomic: the substep is rolled back before consume.
            if let Some(batch) = &mut aero_batch {
                let (wakes, sampler) = batch.parts_mut();
                match prism_physics_core::aero::step_aero_batch(&mut physics, h, wakes, sampler) {
                    Ok(report) => {
                        // An empty registration set is never dispatched: the
                        // core stepper still owns the authority and advances
                        // `aero_time`, but no sampler pass happened.
                        if report.bodies > 0 {
                            aero_diagnostics.batches += 1;
                        }
                        aero_diagnostics.bodies += report.bodies as u64;
                        aero_diagnostics.probes += report.probes as u64;
                        aero_diagnostics.host_syncs += report.host_syncs;
                        aero_diagnostics.dispatches += report.dispatches;
                    }
                    Err(error) => {
                        // `step_aero_batch` validates before queuing anything,
                        // so only this substep's persistent ECS wrench, grab
                        // effort and wake side effects need rolling back. Never
                        // retry this substep on the scalar path: the typed
                        // refusal is the outcome of the tick.
                        scratch.restore(&mut physics);
                        aero_diagnostics.error = Some(AeroBatchFailure {
                            completed_substeps: field_diagnostics.completed_substeps,
                            issue: AeroBatchIssue::from_batch_error(error),
                        });
                        issue(&mut diagnostics, None, PhysicsIssue::AeroSamplingFailed);
                        break;
                    }
                }
            }
            if let Some(runtime) = &mut field_runtime {
                if let Err(error) =
                    solver
                        .0
                        .step_with_field_sampler(&mut physics, h, 1, &mut runtime.0)
                {
                    // Sampling rejects before integration, but a joint
                    // boundary can reject *after* this substep integrated.
                    // Never restore consumed forces or wake state over that
                    // committed motion. Core retains the rejected loads.
                    let (error, completed, diagnostic) = match error {
                        field_runtime::FieldStepError::Sampling {
                            completed_substeps,
                            source,
                        } => (
                            field_runtime::FieldStepError::Sampling {
                                completed_substeps: field_diagnostics.completed_substeps
                                    + completed_substeps,
                                source,
                            },
                            completed_substeps,
                            PhysicsIssue::FieldSamplingFailed,
                        ),
                        field_runtime::FieldStepError::JointBoundary {
                            completed_substeps,
                            source,
                        } => (
                            field_runtime::FieldStepError::JointBoundary {
                                completed_substeps: field_diagnostics.completed_substeps
                                    + completed_substeps,
                                source,
                            },
                            completed_substeps,
                            PhysicsIssue::JointBoundaryFailed,
                        ),
                        field_runtime::FieldStepError::InvalidTimeStep => (
                            field_runtime::FieldStepError::InvalidTimeStep,
                            0,
                            PhysicsIssue::InvalidConfiguration,
                        ),
                    };
                    if completed == 0 {
                        scratch.restore(&mut physics);
                    } else {
                        field_diagnostics.completed_substeps += completed;
                        events.extend(contacts(&mut physics, &mut bindings, diagnostics.tick));
                    }
                    field_diagnostics.error = Some(error);
                    issue(&mut diagnostics, None, diagnostic);
                    break;
                }
            } else {
                solver.0.step(&mut physics, h, 1);
            }
            field_diagnostics.completed_substeps += 1;
            events.extend(contacts(&mut physics, &mut bindings, diagnostics.tick));
            if let Some(failure) = physics.joint_boundary_failure() {
                // CPU Solver::step has no Result. A new pending boundary here
                // follows one integrated h, unlike a rejected preflight retry.
                field_diagnostics.error = Some(field_runtime::FieldStepError::JointBoundary {
                    completed_substeps: field_diagnostics.completed_substeps,
                    source: failure.error,
                });
                issue(&mut diagnostics, None, PhysicsIssue::JointBoundaryFailed);
                break;
            }
        }
        diagnostics.simulated_dt = if field_diagnostics.completed_substeps == n {
            dt
        } else {
            h * field_diagnostics.completed_substeps as f32
        };
    } else {
        // Preserve authoring diagnostics on deliberately paused/invalid ticks;
        // no grab effort or checkpoint is evaluated on this path.
        grab::prepare(
            world,
            &physics,
            &bindings,
            &mut grabs,
            &mut grab_diagnostics,
            diagnostics.tick,
        );
        issue(&mut diagnostics, None, PhysicsIssue::InvalidConfiguration);
    }
    aero_diagnostics.completed_substeps = field_diagnostics.completed_substeps;
    aero_diagnostics.batched_authority =
        physics.aero_pass_authority() == prism_physics_core::aero::AeroPassAuthority::Batched;
    if let Some(batch) = &aero_batch {
        aero_diagnostics.cumulative_host_syncs = batch.host_syncs();
        aero_diagnostics.cumulative_dispatches = batch.dispatches();
    }
    world.insert_resource(physics);
    world.insert_resource(solver);
    world.insert_resource(diagnostics);
    world.insert_resource(field_diagnostics);
    world.insert_resource(aero_diagnostics);
    if let Some(batch) = aero_batch {
        world.insert_resource(batch);
    }
    grab::finish(&mut grab_diagnostics);
    world.insert_resource(grab_diagnostics);
    world.insert_resource(grabs);
    world.insert_resource(scratch);
    if let Some(runtime) = field_runtime {
        world.insert_resource(runtime);
    }
    world
        .resource_mut::<Events<PhysicsContactEvent>>()
        .send_batch(events);
    bindings.retired.clear();
    world.insert_resource(bindings);
}

pub(crate) fn writeback(world: &mut World) {
    // Include reports emitted by the last Step (or a system between Step and
    // Writeback), even when there is no next substep to consume them.
    assembly::consume_break_reports(world);
    // Snapshot output before ECS mutation: all public resources remain present
    // while user Transform observers run.
    let physics = world.resource::<PhysicsWorldResource>();
    let bindings = world.resource::<PhysicsBindings>();
    let output: Vec<_> = bindings
        .bodies
        .iter()
        .filter_map(|(&entity, binding)| {
            if !binding.active
                || assembly::rigid::blocks_writeback(world, entity)
                || validated_pose(world, entity).is_err()
            {
                return None;
            }
            let handle = binding.handle;
            if let Some(output) = assembly::rigid::output(world, &physics, entity) {
                return Some((entity, output.0, output.1));
            }
            let q = physics.bodies.orientation(handle)?;
            Some((
                entity,
                Transform {
                    translation: native_vec(physics.bodies.position(handle)?),
                    rotation: prism_math::Quat::from_xyzw(q.x, q.y, q.z, q.w),
                    scale: prism_math::Vec3::ONE,
                },
                Velocity {
                    linear: physics.bodies.linear_velocity(handle)?,
                    angular: physics.bodies.angular_velocity(handle)?,
                },
            ))
        })
        .collect();
    for (entity, pose, velocity) in output {
        if let Some(mut current) = world.get_mut::<Transform>(entity) {
            *current = pose;
        }
        let has_velocity = world.has::<Velocity>(entity);
        if let Some(mut current) = world.get_mut::<Velocity>(entity) {
            *current = velocity;
        }
        if let Some(binding) = world
            .resource_mut::<PhysicsBindings>()
            .bodies
            .get_mut(&entity)
        {
            binding.pose = pose;
            binding.velocity = has_velocity.then_some(velocity);
        }
    }
    world.flush_changed_observers();
    if prism_transform::ecs::propagate_transforms(world).is_err() {
        issue(
            world.resource_mut::<PhysicsDiagnostics>(),
            None,
            PhysicsIssue::TransformPropagation,
        );
    }
    world.flush_changed_observers();
}
