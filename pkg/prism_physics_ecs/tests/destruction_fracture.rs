//! Integration tests for the ECS destruction pass: an impact turns one authored
//! body into convex fragments that keep the parent's mass and momentum.
//!
//! Every scenario is deterministic: the pattern is seeded from the request, so
//! re-running the same world produces the same core fingerprint.

use std::time::Duration;

use glam::Vec3;
use prism_app::{App, TimeUpdateStrategy};
use prism_ecs::prelude::*;
use prism_physics_ecs::core::snapshot::world_hash::{WorldHash, hash_world};
use prism_physics_ecs::core::{ColliderShape, PhysicsMaterial};
use prism_physics_ecs::*;
use prism_transform::Transform;

const WALL_HALF: Vec3 = Vec3::new(0.05, 0.5, 0.5);

fn app() -> App {
    let mut app = App::new();
    app.set_time_update_strategy(TimeUpdateStrategy::ManualDelta(Duration::from_millis(10)))
        .set_fixed_timestep(Duration::from_millis(10))
        .add_plugins(PrismPhysicsPlugin);
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .config
        .gravity = Vec3::ZERO;
    app
}

fn pose(translation: Vec3) -> Transform {
    Transform {
        translation: prism_math::Vec3::new(translation.x, translation.y, translation.z),
        rotation: prism_math::Quat::IDENTITY,
        scale: prism_math::Vec3::ONE,
    }
}

fn collider(shape: ColliderShape) -> Collider {
    Collider {
        shape: CollisionShape::Analytic(shape),
        material: PhysicsMaterial::default(),
        sensor: false,
    }
}

/// A static breakable wall centred on the origin, spanning [`WALL_HALF`].
fn breakable_wall(app: &mut App, breakable: Breakable) -> Entity {
    app.world_mut().spawn((
        pose(Vec3::ZERO),
        RigidBody::fixed(),
        collider(ColliderShape::Cuboid {
            half_extents: WALL_HALF,
        }),
        breakable,
    ))
}

fn concrete_wall(app: &mut App, fragments: usize) -> Entity {
    breakable_wall(
        app,
        Breakable::new(FractureMaterial::Concrete)
            .with_threshold(1.0)
            .with_fragments(fragments)
            .with_density(700.0),
    )
}

fn impact() -> Impact {
    Impact::new(
        Vec3::new(0.05, 0.2, 0.1),
        Vec3::new(-1.0, 0.0, 0.0),
        300.0,
    )
}

fn hash(app: &App) -> WorldHash {
    hash_world(app.world().resource::<PhysicsWorldResource>()).expect("hashable world")
}

fn outcomes(app: &App) -> Vec<FractureOutcome> {
    app.world()
        .resource::<DestructionDiagnostics>()
        .outcomes()
        .to_vec()
}

fn fragment_entities(app: &mut App) -> Vec<Entity> {
    let world = app.world_mut();
    let query = world.query::<(Entity, &FracturedFrom)>();
    let mut found: Vec<Entity> = query.iter(world).map(|(entity, _)| entity).collect();
    found.sort_by_key(|e| e.to_bits());
    found
}

fn body_mass(app: &App, entity: Entity) -> f32 {
    app.world()
        .resource::<PhysicsWorldResource>()
        .bodies
        .mass_properties(
            app.world()
                .resource::<PhysicsBindings>()
                .body(entity)
                .expect("bound body"),
        )
        .expect("live body")
        .mass()
}

fn body_velocity(app: &App, entity: Entity) -> Vec3 {
    app.world()
        .resource::<PhysicsWorldResource>()
        .bodies
        .linear_velocity(
            app.world()
                .resource::<PhysicsBindings>()
                .body(entity)
                .expect("bound body"),
        )
        .expect("live body")
}

fn request(app: &mut App, target: Entity, impact: Impact) {
    app.world_mut()
        .resource_mut::<FractureRequestQueue>()
        .push(FractureRequest::new(target, impact));
}

#[test]
fn impact_fractures_a_wall_and_conserves_mass_and_momentum() {
    let mut app = app();
    let wall = concrete_wall(&mut app, 8);
    let parent_mass = 700.0 * (WALL_HALF.x * 2.0 * WALL_HALF.y * 2.0 * WALL_HALF.z * 2.0);
    app.update();
    // A static parent's authored mass is zero; the fracture fills it in from the
    // authored density, so the reference mass is the same product.
    assert_eq!(body_mass(&app, wall), 0.0);

    request(&mut app, wall, impact());
    app.update();

    let outcomes = outcomes(&app);
    assert_eq!(outcomes.len(), 1);
    let FractureOutcome::Fragmented(report) = &outcomes[0] else {
        panic!("expected a fracture, got {:?}", outcomes[0]);
    };
    assert_eq!(report.parent, wall);
    assert_eq!(report.fragment_count(), 8, "every concrete cell survives");
    assert!(
        report.mass_sum_error <= 1.0e-2,
        "mass error {} kg",
        report.mass_sum_error
    );
    assert!(
        report.momentum_error.length() <= 1.0e-2,
        "momentum error {} kg*m/s",
        report.momentum_error
    );

    // The parent is gone from the world and from the core.
    assert!(app.world().get::<Breakable>(wall).is_none());
    let fragments = fragment_entities(&mut app);
    assert_eq!(fragments.len(), 8);

    // Fragment authoring is live simulation state, not inert data.
    let total_mass: f32 = fragments.iter().map(|e| body_mass(&app, *e)).sum();
    assert!(
        (total_mass - parent_mass).abs() <= 1.0e-2,
        "fragment masses sum to {total_mass}, parent was {parent_mass}"
    );
    let total_momentum: Vec3 = fragments
        .iter()
        .map(|e| body_velocity(&app, *e) * body_mass(&app, *e))
        .sum();
    let expected = Vec3::new(-300.0, 0.0, 0.0);
    // The plan is exact; the measured value additionally includes one solver step
    // of contact impulses between the touching cells, so it is compared at 1%.
    assert!(
        (total_momentum - expected).length() <= 3.0,
        "momentum {total_momentum} vs {expected}"
    );
    assert!(
        report.momentum_error.length() <= 1.0e-2,
        "planned momentum error {}",
        report.momentum_error
    );

    // Fragments are dynamic bodies that actually simulate.
    let diagnostics = app.world().resource::<DestructionDiagnostics>();
    assert_eq!(diagnostics.fragments_created, 8);
    assert_eq!(diagnostics.requests_refused, 0);
}

#[test]
fn fragments_fall_and_settle_with_bounded_velocity() {
    let mut app = app();
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .config
        .gravity = Vec3::new(0.0, -9.81, 0.0);
    // An infinite static plane: the fragments land, slide and come to rest on it.
    app.world_mut().spawn((
        pose(Vec3::new(0.0, -2.0, 0.0)),
        RigidBody::fixed(),
        collider(ColliderShape::Plane {
            normal: Vec3::Y,
            offset: 0.0,
        }),
    ));
    let wall = concrete_wall(&mut app, 8);
    request(&mut app, wall, impact());
    app.update();
    let fragments = fragment_entities(&mut app);
    assert_eq!(fragments.len(), 8);

    for _ in 0..300 {
        app.update();
    }

    let mut fastest = 0.0f32;
    for entity in &fragments {
        assert!(app.world().get::<Transform>(*entity).is_some());
        let velocity = body_velocity(&app, *entity);
        assert!(
            velocity.is_finite(),
            "fragment velocity became non-finite: {velocity}"
        );
        let speed = velocity.length();
        assert!(
            speed < 3.0,
            "fragment still moving at {speed} m/s after settling"
        );
        fastest = fastest.max(speed);
        let position = body_pose(&app, *entity);
        assert!(
            position.y > -3.0,
            "fragment fell through the floor at {position}"
        );
    }
    assert!(fastest.is_finite());
}

fn body_pose(app: &App, entity: Entity) -> Vec3 {
    app.world()
        .resource::<PhysicsWorldResource>()
        .bodies
        .position(
            app.world()
                .resource::<PhysicsBindings>()
                .body(entity)
                .expect("bound body"),
        )
        .expect("live body")
}

#[test]
fn the_same_scenario_replays_to_a_bit_identical_world() {
    fn scenario() -> WorldHash {
        let mut app = app();
        let wall = concrete_wall(&mut app, 8);
        request(&mut app, wall, impact());
        app.update();
        assert_eq!(fragment_entities(&mut app).len(), 8);
        for _ in 0..20 {
            app.update();
        }
        hash(&app)
    }

    assert_eq!(scenario(), scenario());
}

#[test]
fn below_threshold_impact_changes_nothing() {
    let mut impacted = app();
    let mut control = app();
    let wall = concrete_wall(&mut impacted, 8);
    let control_wall = concrete_wall(&mut control, 8);
    assert_eq!(wall, control_wall);
    impacted.update();
    control.update();

    request(
        &mut impacted,
        wall,
        Impact::new(Vec3::new(0.05, 0.2, 0.1), Vec3::NEG_X, 0.5),
    );
    impacted.update();
    control.update();

    assert_eq!(outcomes(&impacted).len(), 1);
    assert_eq!(
        outcomes(&impacted)[0].refusal(),
        Some(FractureRefusal::BelowThreshold {
            impulse: 0.5,
            threshold: 1.0
        })
    );
    assert_eq!(
        hash(&impacted),
        hash(&control),
        "a swallowed impact must not move frozen state"
    );
    assert!(impacted.world().get::<Breakable>(wall).is_some());
    assert_eq!(fragment_entities(&mut impacted).len(), 0);
}

#[test]
fn every_rejection_leaves_the_world_byte_identical() {
    enum Expect {
        Refusal(FractureRefusal),
        BodyCap,
        ShapeCap,
    }

    struct Case {
        name: &'static str,
        setup: fn(&mut App) -> Entity,
        impact: Impact,
        pattern: Option<FracturePattern>,
        tighten: Option<fn(&mut App)>,
        expected: Expect,
    }

    fn plain_body(app: &mut App) -> Entity {
        app.world_mut().spawn((
            pose(Vec3::ZERO),
            RigidBody::fixed(),
            collider(ColliderShape::Cuboid {
                half_extents: WALL_HALF,
            }),
        ))
    }

    fn wall_without_breakable(app: &mut App) -> Entity {
        plain_body(app)
    }

    fn sphere_wall(app: &mut App) -> Entity {
        app.world_mut().spawn((
            pose(Vec3::ZERO),
            RigidBody::fixed(),
            collider(ColliderShape::Sphere { radius: 0.5 }),
            Breakable::new(FractureMaterial::Glass),
        ))
    }

    fn no_collider(app: &mut App) -> Entity {
        app.world_mut().spawn((
            pose(Vec3::ZERO),
            RigidBody::fixed(),
            Breakable::new(FractureMaterial::Concrete),
        ))
    }

    fn cap_bodies(app: &mut App) {
        let live = app.world().resource::<PhysicsWorldResource>().bodies.len();
        app.world_mut().resource_mut::<DestructionBudget>().max_bodies = live;
    }

    fn cap_shapes(app: &mut App) {
        let live = app.world().resource::<PhysicsWorldResource>().shapes.len();
        app.world_mut()
            .resource_mut::<DestructionBudget>()
            .max_collider_shapes = live;
    }

    fn cap_step(app: &mut App) {
        app.world_mut()
            .resource_mut::<DestructionBudget>()
            .max_fragments_per_step = 4;
    }

    let cases = [
        Case {
            name: "not breakable",
            setup: wall_without_breakable,
            impact: impact(),
            pattern: None,
            tighten: None,
            expected: Expect::Refusal(FractureRefusal::NotBreakable),
        },
        Case {
            name: "no collider",
            setup: no_collider,
            impact: impact(),
            pattern: None,
            tighten: None,
            expected: Expect::Refusal(FractureRefusal::MissingCollider),
        },
        Case {
            name: "unsupported shape",
            setup: sphere_wall,
            impact: impact(),
            pattern: None,
            tighten: None,
            expected: Expect::Refusal(FractureRefusal::UnsupportedShape),
        },
        Case {
            name: "invalid impact",
            setup: |app| concrete_wall(app, 8),
            impact: Impact::new(Vec3::ZERO, Vec3::ZERO, 300.0),
            pattern: None,
            tighten: None,
            expected: Expect::Refusal(FractureRefusal::InvalidImpact),
        },
        Case {
            name: "zero pattern",
            setup: |app| concrete_wall(app, 8),
            impact: impact(),
            pattern: Some(FracturePattern::new(FractureMaterial::Concrete, 0)),
            tighten: None,
            expected: Expect::Refusal(FractureRefusal::NoPattern),
        },
        Case {
            name: "per-body cap",
            setup: |app| concrete_wall(app, 8),
            impact: impact(),
            pattern: Some(FracturePattern::new(FractureMaterial::Concrete, 64)),
            tighten: None,
            expected: Expect::Refusal(FractureRefusal::FragmentBudgetPerBody {
                seed_count: 64,
                limit: DestructionBudget::DEFAULT_FRAGMENTS_PER_BODY,
            }),
        },
        Case {
            name: "per-step cap",
            setup: |app| concrete_wall(app, 8),
            impact: impact(),
            pattern: None,
            tighten: Some(cap_step),
            expected: Expect::Refusal(FractureRefusal::FragmentBudgetPerStep {
                requested: 8,
                limit: 4,
            }),
        },
        Case {
            name: "body cap",
            setup: |app| concrete_wall(app, 8),
            impact: impact(),
            pattern: None,
            tighten: Some(cap_bodies),
            expected: Expect::BodyCap,
        },
        Case {
            name: "collider cap",
            setup: |app| concrete_wall(app, 8),
            impact: impact(),
            pattern: None,
            tighten: Some(cap_shapes),
            expected: Expect::ShapeCap,
        },
    ];

    for case in cases {
        // A paired control world runs the identical scenario without a request,
        // so a fingerprint match proves the refused request changed nothing (the
        // fingerprint covers contact history and island bookkeeping, which move
        // on their own every tick).
        let mut subject = app();
        let mut control = app();
        let target = (case.setup)(&mut subject);
        let control_target = (case.setup)(&mut control);
        assert_eq!(target, control_target);
        subject.update();
        control.update();
        if let Some(tighten) = case.tighten {
            tighten(&mut subject);
            tighten(&mut control);
        }
        assert_eq!(
            hash(&subject),
            hash(&control),
            "{}: the two setups drifted before the request",
            case.name
        );
        let live_bodies = subject
            .world()
            .resource::<PhysicsWorldResource>()
            .bodies
            .len();
        let live_shapes = subject
            .world()
            .resource::<PhysicsWorldResource>()
            .shapes
            .len();

        let mut request_value = FractureRequest::new(target, case.impact);
        request_value.pattern = case.pattern;
        subject
            .world_mut()
            .resource_mut::<FractureRequestQueue>()
            .push(request_value);
        subject.update();
        control.update();

        let refusal = outcomes(&subject)
            .first()
            .and_then(FractureOutcome::refusal)
            .unwrap_or_else(|| panic!("{}: expected a refusal", case.name));
        match case.expected {
            Expect::Refusal(expected) => assert_eq!(refusal, expected, "{}", case.name),
            Expect::BodyCap => match refusal {
                FractureRefusal::BodyBudget { current, limit } => {
                    assert_eq!(current, live_bodies + 8, "{}", case.name);
                    assert_eq!(limit, live_bodies, "{}", case.name);
                }
                other => panic!("{}: expected a body budget refusal, got {other:?}", case.name),
            },
            Expect::ShapeCap => match refusal {
                FractureRefusal::ColliderBudget { current, limit } => {
                    assert_eq!(current, live_shapes + 8, "{}", case.name);
                    assert_eq!(limit, live_shapes, "{}", case.name);
                }
                other => panic!("{}: expected a collider budget refusal, got {other:?}", case.name),
            },
        }
        assert_eq!(
            hash(&subject),
            hash(&control),
            "{}: the refused request changed the world",
            case.name
        );
        assert!(
            subject.world().get::<Transform>(target).is_some(),
            "{}: target vanished",
            case.name
        );
        assert_eq!(fragment_entities(&mut subject).len(), 0, "{}", case.name);
    }
}

#[test]
fn a_request_for_a_removed_entity_is_refused_as_missing() {
    let mut subject = app();
    let mut control = app();
    // A `Breakable` with no `RigidBody` never reaches the core, so the request is
    // refused for the missing binding rather than for a missing breakable.
    let ghost = subject
        .world_mut()
        .spawn((pose(Vec3::ZERO), Breakable::new(FractureMaterial::Concrete)));
    let control_ghost = control
        .world_mut()
        .spawn((pose(Vec3::ZERO), Breakable::new(FractureMaterial::Concrete)));
    assert_eq!(ghost, control_ghost);
    subject.update();
    control.update();

    request(&mut subject, ghost, impact());
    subject.update();
    control.update();

    assert_eq!(
        outcomes(&subject)[0].refusal(),
        Some(FractureRefusal::MissingTarget),
        "an entity the physics never bound cannot be fractured"
    );
    assert_eq!(
        hash(&subject),
        hash(&control),
        "a request for an unbound entity changed the world"
    );
}

#[test]
fn a_second_request_for_the_same_body_in_one_step_is_refused() {
    let mut app = app();
    let wall = concrete_wall(&mut app, 8);
    request(&mut app, wall, impact());
    request(&mut app, wall, impact());
    app.update();

    let outcomes = outcomes(&app);
    assert_eq!(outcomes.len(), 2);
    assert!(outcomes[0].report().is_some());
    assert_eq!(
        outcomes[1].refusal(),
        Some(FractureRefusal::AlreadyConsumedThisStep)
    );
    assert_eq!(fragment_entities(&mut app).len(), 8);
}

#[test]
fn a_fragment_can_break_again_but_within_the_per_step_cap() {
    let mut subject = app();
    let mut control = app();
    let wall = concrete_wall(&mut subject, 8);
    let control_wall = concrete_wall(&mut control, 8);
    assert_eq!(wall, control_wall);
    request(&mut subject, wall, impact());
    request(&mut control, control_wall, impact());
    subject.update();
    control.update();
    let fragments = fragment_entities(&mut subject);
    assert_eq!(fragments.len(), 8);
    let target = fragments[0];

    // The per-step cap counts the whole step, not one request.
    for world in [&mut subject, &mut control] {
        world
            .world_mut()
            .resource_mut::<DestructionBudget>()
            .max_fragments_per_step = 2;
    }
    request(&mut subject, target, impact());
    subject.update();
    control.update();
    assert_eq!(
        outcomes(&subject)[0].refusal(),
        Some(FractureRefusal::FragmentBudgetPerStep {
            requested: 4,
            limit: 2
        })
    );
    assert_eq!(
        hash(&subject),
        hash(&control),
        "a capped sub-fracture must change nothing"
    );
    assert!(subject.world().get::<Breakable>(target).is_some());

    for world in [&mut subject, &mut control] {
        world
            .world_mut()
            .resource_mut::<DestructionBudget>()
            .max_fragments_per_step = 8;
    }
    request(&mut subject, target, impact());
    subject.update();
    control.update();
    let outcome = outcomes(&subject)[0].clone();
    let report = outcome
        .report()
        .expect("fragment of a fragment is allowed");
    assert_eq!(report.parent, target);
    assert_eq!(report.fragment_count(), 4, "the child seed count halves");
    assert!(report.mass_sum_error <= 1.0e-3);
    assert_eq!(fragment_entities(&mut subject).len(), 7 + 4);
}

#[test]
fn diagnostics_report_outcomes_and_recent_events() {
    let mut app = app();
    let wall = concrete_wall(&mut app, 8);
    request(&mut app, wall, impact());
    app.update();

    {
        let diagnostics = app.world().resource::<DestructionDiagnostics>();
        assert_eq!(diagnostics.fragments_created, 8);
        assert_eq!(diagnostics.fragments_this_tick(), 8);
        let events: Vec<_> = diagnostics.recent_events().copied().collect();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].target, wall);
        assert_eq!(
            events[0].kind,
            DestructionEventKind::Fragmented { fragments: 8 }
        );
    }

    let fragments = fragment_entities(&mut app);
    request(
        &mut app,
        fragments[0],
        Impact::new(Vec3::ZERO, Vec3::NEG_X, 0.01),
    );
    app.update();
    let diagnostics = app.world().resource::<DestructionDiagnostics>();
    assert_eq!(diagnostics.requests_refused, 1);
    assert_eq!(diagnostics.fragments_this_tick(), 0);
    let events: Vec<_> = diagnostics.recent_events().copied().collect();
    assert_eq!(events.len(), 2, "the ring keeps history across ticks");
    assert!(matches!(
        events[1].kind,
        DestructionEventKind::Refused { .. }
    ));
}


