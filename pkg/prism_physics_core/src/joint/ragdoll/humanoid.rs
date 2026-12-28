//! The conventional 16-bone humanoid, expressed as a [`RagdollAsset`].
//!
//! This table is the only humanoid-specific data in the crate. It is authored
//! on the general bone path in [`super::skeleton`], so the preset inherits the
//! same validation, joint derivation, and spawning code as any imported
//! character; [`super::HumanoidPreset`] is a thin constructor over it.
//!
//! # Layout
//!
//! A metre-scale adult in a relaxed A-pose: +Y up, +Z forward, the character's
//! left side on +X, and the pelvis centre at the rig origin. Every bone frame
//! origin sits at the bone's collider centre, every bone extends along its
//! local +Y axis, and every rest rotation is the identity, so a child's
//! `head_offset` points back at the parent's distal end and the parent-child
//! pivot lands on the authored joint centre.
//!
//! Nearest-neighbour mass and principal-inertia ratios stay well inside the
//! default [`super::MassRatioPolicy`] thresholds of 100 (the worst pair is the
//! chest and upper arm at 5.6 mass, 36 inertia), so the preset builds without
//! conditioning warnings; the `skeleton` tests pin that.

use glam::Vec3;

use crate::joint::{AngularFriction, JointFriction};
use crate::math::transform::Isometry;

use super::skeleton::{BoneShape, RagdollAsset, RagdollBone};

/// Swing friction shared by every humanoid joint.
const SWING_FRICTION: AngularFriction = AngularFriction {
    viscous: 0.08,
    coulomb: 0.025,
    static_speed: 0.08,
};

/// Twist friction shared by every humanoid joint.
const TWIST_FRICTION: AngularFriction = AngularFriction {
    viscous: 0.06,
    coulomb: 0.02,
    static_speed: 0.08,
};

/// Whole-joint friction shared by every humanoid joint.
const FRICTION: JointFriction = JointFriction {
    swing: SWING_FRICTION,
    twist: TWIST_FRICTION,
};

// Half length (cylinder half-height plus cap radius) of each bone.
const PELVIS_HALF: f32 = 0.19;
const SPINE_HALF: f32 = 0.19;
const CHEST_HALF: f32 = 0.22;
const HEAD_RADIUS: f32 = 0.11;
const UPPER_ARM_HALF: f32 = 0.15;
const LOWER_ARM_HALF: f32 = 0.14;
const HAND_HALF: f32 = 0.10;
const UPPER_LEG_HALF: f32 = 0.235;
const LOWER_LEG_HALF: f32 = 0.205;

// Joint heights and lateral offsets in the rig frame, in metres.
const PELVIS_TOP: f32 = PELVIS_HALF;
const PELVIS_BOTTOM: f32 = -PELVIS_HALF;
const SPINE_CENTRE: f32 = PELVIS_TOP + SPINE_HALF;
const CHEST_CENTRE: f32 = SPINE_CENTRE + SPINE_HALF + CHEST_HALF;
const HEAD_CENTRE: f32 = CHEST_CENTRE + CHEST_HALF + HEAD_RADIUS;
const SHOULDER_HEIGHT: f32 = CHEST_CENTRE + CHEST_HALF - 0.06;
const SHOULDER_OFFSET: f32 = 0.19;
const UPPER_ARM_CENTRE: f32 = SHOULDER_HEIGHT - UPPER_ARM_HALF;
const LOWER_ARM_CENTRE: f32 = UPPER_ARM_CENTRE - UPPER_ARM_HALF - LOWER_ARM_HALF;
const HAND_CENTRE: f32 = LOWER_ARM_CENTRE - LOWER_ARM_HALF - HAND_HALF;
const HIP_OFFSET: f32 = 0.09;
const UPPER_LEG_CENTRE: f32 = PELVIS_BOTTOM - UPPER_LEG_HALF;
const LOWER_LEG_CENTRE: f32 = UPPER_LEG_CENTRE - UPPER_LEG_HALF - LOWER_LEG_HALF;
const ANKLE_HEIGHT: f32 = LOWER_LEG_CENTRE - LOWER_LEG_HALF;
const FOOT_CENTRE: f32 = ANKLE_HEIGHT - 0.04;
const FOOT_FORWARD: f32 = 0.06;

/// One humanoid bone authored in the rig frame.
struct Bone {
    parent: Option<u16>,
    /// Bone centre in the rig frame.
    centre: Vec3,
    /// Shared joint head in the bone frame.
    head: Vec3,
    shape: BoneShape,
    mass: f32,
    swing_1: f32,
    swing_2: f32,
    twist_min: f32,
    twist_max: f32,
    /// Active torque budget in newton-metres; zero for the root.
    effort: f32,
}

/// Returns the preset humanoid asset.
///
/// The bone index of each entry is the [`super::HumanoidPart`] numeric id.
#[must_use]
pub fn asset() -> RagdollAsset {
    let specs = specs();
    let mut bones = Vec::with_capacity(specs.len());
    for spec in &specs {
        // Every rest rotation is the identity, so the parent frame origin is
        // the parent's rig-frame centre and its axes are the rig axes.
        let rest = match spec.parent {
            None => Isometry::from_translation(spec.centre),
            Some(parent) => {
                let parent_centre = specs[usize::from(parent)].centre;
                Isometry::from_translation(spec.centre - parent_centre)
            }
        };
        let (linear_damping, angular_damping) = damping_for(bones.len());
        bones.push(RagdollBone {
            parent: spec.parent,
            rest,
            head_offset: spec.head,
            shape: spec.shape,
            scale: Vec3::ONE,
            mass: spec.mass,
            swing_1: spec.swing_1,
            swing_2: spec.swing_2,
            twist_min: spec.twist_min,
            twist_max: spec.twist_max,
            friction: FRICTION,
            effort: spec.effort,
            linear_damping,
            angular_damping,
        });
    }
    RagdollAsset { bones }
}

/// Velocity damping per part, in part-id order, in 1/s.
///
/// A limb hanging from a joint is a physical pendulum: with no damping it swings
/// forever. Real tissue and air provide that drag, and it is what stops a
/// settled ragdoll from chattering. Distal parts are damped hardest, because
/// they carry the least inertia and therefore the largest angular excursion
/// for the same impulse.
fn damping_for(index: usize) -> (f32, f32) {
    match index {
        // Pelvis, spine, chest.
        0 | 1 | 2 => (0.2, 0.6),
        // Head.
        3 => (0.3, 1.0),
        // Upper arms.
        4 | 7 => (0.35, 1.2),
        // Lower arms.
        5 | 8 => (0.45, 1.8),
        // Hands.
        6 | 9 => (0.6, 2.5),
        // Thighs.
        10 | 13 => (0.3, 1.0),
        // Shins.
        11 | 14 => (0.35, 1.2),
        // Feet.
        _ => (0.5, 2.0),
    }
}

/// The bone table, in `HumanoidPart` id order.
///
/// Side-specific bones are duplicated rather than generated so the table reads
/// as authored data; `side` is +1 for the character's left and -1 for its right.
fn specs() -> Vec<Bone> {
    let torso_capsule = |half_height: f32, radius: f32| BoneShape::Capsule {
        half_height,
        radius,
    };
    let mut specs = Vec::with_capacity(16);
    // 0 Pelvis: a short, heavy capsule at the rig origin.
    specs.push(Bone {
        parent: None,
        centre: Vec3::ZERO,
        head: Vec3::ZERO,
        shape: torso_capsule(0.06, 0.13),
        mass: 12.0,
        swing_1: 0.5,
        swing_2: 0.5,
        twist_min: -0.35,
        twist_max: 0.35,
        effort: 0.0,
    });
    // 1 Spine.
    specs.push(Bone {
        parent: Some(0),
        centre: Vec3::new(0.0, SPINE_CENTRE, 0.0),
        head: Vec3::new(0.0, -SPINE_HALF, 0.0),
        shape: torso_capsule(0.08, 0.10),
        mass: 8.0,
        swing_1: 0.35,
        swing_2: 0.28,
        twist_min: -0.35,
        twist_max: 0.35,
        effort: 60.0,
    });
    // 2 Chest.
    specs.push(Bone {
        parent: Some(1),
        centre: Vec3::new(0.0, CHEST_CENTRE, 0.0),
        head: Vec3::new(0.0, -CHEST_HALF, 0.0),
        shape: torso_capsule(0.09, 0.12),
        mass: 14.0,
        swing_1: 0.32,
        swing_2: 0.25,
        twist_min: -0.3,
        twist_max: 0.3,
        effort: 80.0,
    });
    // 3 Head.
    specs.push(Bone {
        parent: Some(2),
        centre: Vec3::new(0.0, HEAD_CENTRE, 0.0),
        head: Vec3::new(0.0, -HEAD_RADIUS, 0.0),
        shape: BoneShape::Sphere {
            radius: HEAD_RADIUS,
        },
        mass: 5.0,
        swing_1: 0.42,
        swing_2: 0.32,
        twist_min: -0.65,
        twist_max: 0.65,
        effort: 30.0,
    });
    // 4..=9 Arms: left upper, lower, hand then right.
    let arm = |side: f32, parent: u16| Bone {
        parent: Some(parent),
        centre: Vec3::new(
            side * SHOULDER_OFFSET,
            UPPER_ARM_CENTRE,
            0.0,
        ),
        head: Vec3::new(0.0, UPPER_ARM_HALF, 0.0),
        shape: BoneShape::Capsule {
            half_height: 0.10,
            radius: 0.05,
        },
        mass: 2.5,
        swing_1: 1.05,
        swing_2: 0.82,
        twist_min: -0.9,
        twist_max: 0.9,
        effort: 40.0,
    };
    let fore_arm = |side: f32, parent: u16| Bone {
        parent: Some(parent),
        centre: Vec3::new(
            side * SHOULDER_OFFSET,
            LOWER_ARM_CENTRE,
            0.0,
        ),
        head: Vec3::new(0.0, LOWER_ARM_HALF, 0.0),
        shape: BoneShape::Capsule {
            half_height: 0.10,
            radius: 0.04,
        },
        mass: 1.5,
        swing_1: 0.12,
        swing_2: 0.12,
        twist_min: -0.12,
        twist_max: 2.35,
        effort: 25.0,
    };
    let hand = |side: f32, parent: u16| Bone {
        parent: Some(parent),
        centre: Vec3::new(side * SHOULDER_OFFSET, HAND_CENTRE, 0.0),
        head: Vec3::new(0.0, HAND_HALF, 0.0),
        shape: BoneShape::Capsule {
            half_height: 0.05,
            radius: 0.05,
        },
        mass: 0.9,
        swing_1: 0.38,
        swing_2: 0.30,
        twist_min: -0.45,
        twist_max: 0.45,
        effort: 8.0,
    };
    specs.push(arm(1.0, 2));
    specs.push(fore_arm(1.0, 4));
    specs.push(hand(1.0, 5));
    specs.push(arm(-1.0, 2));
    specs.push(fore_arm(-1.0, 7));
    specs.push(hand(-1.0, 8));
    // 10..=15 Legs: left thigh, shin, foot then right.
    let thigh = |side: f32, parent: u16| Bone {
        parent: Some(parent),
        centre: Vec3::new(side * HIP_OFFSET, UPPER_LEG_CENTRE, 0.0),
        head: Vec3::new(0.0, UPPER_LEG_HALF, 0.0),
        shape: BoneShape::Capsule {
            half_height: 0.16,
            radius: 0.075,
        },
        mass: 8.0,
        swing_1: 0.78,
        swing_2: 0.58,
        twist_min: -0.52,
        twist_max: 0.52,
        effort: 120.0,
    };
    let shin = |side: f32, parent: u16| Bone {
        parent: Some(parent),
        centre: Vec3::new(side * HIP_OFFSET, LOWER_LEG_CENTRE, 0.0),
        head: Vec3::new(0.0, LOWER_LEG_HALF, 0.0),
        shape: BoneShape::Capsule {
            half_height: 0.15,
            radius: 0.055,
        },
        mass: 3.5,
        swing_1: 0.10,
        swing_2: 0.10,
        twist_min: -0.08,
        twist_max: 2.45,
        effort: 70.0,
    };
    let foot = |side: f32, parent: u16| Bone {
        parent: Some(parent),
        centre: Vec3::new(side * HIP_OFFSET, FOOT_CENTRE, FOOT_FORWARD),
        head: Vec3::new(0.0, 0.04, -0.11),
        shape: BoneShape::Cuboid {
            half_extents: Vec3::new(0.05, 0.04, 0.11),
        },
        mass: 1.1,
        swing_1: 0.34,
        swing_2: 0.26,
        twist_min: -0.42,
        twist_max: 0.42,
        effort: 20.0,
    };
    specs.push(thigh(1.0, 0));
    specs.push(shin(1.0, 10));
    specs.push(foot(1.0, 11));
    specs.push(thigh(-1.0, 0));
    specs.push(shin(-1.0, 13));
    specs.push(foot(-1.0, 14));
    specs
}
