//! Collision LOD morph and representation-switch state carried by collision cells.
//!
//! A `PTCC` v2 payload says which collision *side* it is: the representation
//! family ([`CollisionRepresentationKind`]) and the morph ladder node
//! ([`MorphWeight`]) the side was baked at. A payload also says whether its cell
//! is in a representation-switch window, in which case it names the target side
//! it replaces and the outgoing side that stays resident until the window closes.
//!
//! Both axes are borrowed from `prism_world_terrain` rather than restated here:
//! [`MorphWeight`] is the crate's own ladder node, and its `local_q32` word is the
//! crate's own `Q0.32` image of an in-segment step. A frame carries the pair *and*
//! its image, and [`CollisionSide::from_wire`] rejects the frame when the two
//! disagree, which is the same redundancy posture the header's `header_bytes`
//! word uses. Because `delta <= 8` the image always has at least 24 zero low
//! bits, so every single-bit flip of that word is a refusal rather than a
//! silently different weight.
//!
//! # Boundaries
//!
//! The weight is carried, validated, matched against a demand, and folded into
//! the cell fingerprint. It is *not* re-applied to the geometry: rebuilding a
//! morphed lattice is `prism_world_terrain`'s
//! [`CollisionLodRepresentation`](prism_world_terrain::CollisionLodRepresentation)
//! contract, and a collision cell deliberately stores the surface the terrain
//! crate already decided to build. What this module adds is the bookkeeping that
//! makes the residency and streaming layers *refuse* to publish a side that does
//! not match the requested window.

use core::fmt;

use prism_world_terrain::{CollisionRepresentationKind, MorphWeight};

use crate::checksum::Fnv1a64;

/// Wire tag of a heightfield collision side.
pub const COLLISION_SIDE_TAG_HEIGHTFIELD: u8 = 1;

/// Wire tag of a dual-contoured collision side.
pub const COLLISION_SIDE_TAG_DUAL_CONTOURING: u8 = 2;

/// Wire tag of a cell that is not in a switch window.
pub const COLLISION_PHASE_TAG_STABLE: u8 = 0;

/// Wire tag of a cell whose collision state spans a switch window.
pub const COLLISION_PHASE_TAG_TRANSITIONING: u8 = 1;

/// FNV tag of a side, so the two fingerprint axes cannot alias.
const SIDE_TAG: u64 = 0x63_6f_6c_5f_73_69_64_65;

/// FNV tag of a phase, so the two fingerprint axes cannot alias.
const PHASE_TAG: u64 = 0x63_6f_6c_5f_70_68_73_65;

/// Why a [`CollisionSide`] or a [`CellCollisionPhase`] was refused.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CellCollisionPhaseError {
    /// The representation tag names no known collision family.
    UnknownRepresentation {
        /// Tag that was found.
        tag: u8,
    },
    /// The phase tag names no known switch state.
    UnknownPhase {
        /// Tag that was found.
        tag: u8,
    },
    /// The morph ladder node is not a valid `(level, delta)` pair.
    MorphLevel {
        /// Declared ladder level.
        level: u32,
        /// Declared LOD difference.
        delta: u32,
    },
    /// The declared `Q0.32` word is not the image of the declared ladder node.
    LocalWeightMismatch {
        /// Declared ladder level.
        level: u32,
        /// Declared LOD difference.
        delta: u32,
        /// Word the frame declared.
        declared: u32,
        /// Word the ladder node implies.
        expected: u32,
    },
    /// A reserved header word is not zero.
    ReservedNotZero {
        /// Field that was not zero.
        field: &'static str,
    },
    /// A stable cell declared an outgoing side.
    StableWithOutgoing,
    /// A transitioning cell declared no outgoing side.
    TransitioningWithoutOutgoing,
    /// The incoming and the outgoing side are the same collision state.
    DegenerateTransition,
    /// The representation family and the payload format disagree.
    ///
    /// A heightfield side is a lattice and therefore a patch payload; a
    /// dual-contoured side is a triangle pool and therefore a soup payload. A
    /// frame that claims otherwise is refused rather than guessed at.
    RepresentationFormatMismatch {
        /// Representation family the phase declared.
        kind: CollisionRepresentationKind,
        /// Whether the payload carried a patch lattice.
        patch: bool,
    },
}

impl fmt::Display for CellCollisionPhaseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownRepresentation { tag } => {
                write!(f, "collision side representation tag {tag} is unknown")
            }
            Self::UnknownPhase { tag } => write!(f, "collision phase tag {tag} is unknown"),
            Self::MorphLevel { level, delta } => {
                write!(f, "collision morph level {level} of delta {delta} is out of contract")
            }
            Self::LocalWeightMismatch {
                level,
                delta,
                declared,
                expected,
            } => write!(
                f,
                "collision morph level {level} of delta {delta} implies local q32 {expected}, not {declared}"
            ),
            Self::ReservedNotZero { field } => {
                write!(f, "collision phase {field} is not zero")
            }
            Self::StableWithOutgoing => {
                f.write_str("a stable collision cell declared an outgoing side")
            }
            Self::TransitioningWithoutOutgoing => {
                f.write_str("a transitioning collision cell declared no outgoing side")
            }
            Self::DegenerateTransition => {
                f.write_str("a switch window named the same incoming and outgoing side")
            }
            Self::RepresentationFormatMismatch { kind, patch } => write!(
                f,
                "collision side is {} but the payload {} a patch lattice",
                kind.label(),
                if *patch { "carries" } else { "lacks" }
            ),
        }
    }
}

impl std::error::Error for CellCollisionPhaseError {}

/// One side of a cell's collision state: a family and a morph ladder node.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CollisionSide {
    kind: CollisionRepresentationKind,
    weight: MorphWeight,
    local_q32: u32,
}

impl CollisionSide {
    /// Creates a side from a family and a ladder node.
    ///
    /// # Errors
    ///
    /// [`CellCollisionPhaseError::MorphLevel`] when the node cannot produce its
    /// `Q0.32` image, which no valid [`MorphWeight`] can trigger; the error exists
    /// because the image is produced by a fallible terrain call.
    pub fn new(
        kind: CollisionRepresentationKind,
        weight: MorphWeight,
    ) -> Result<Self, CellCollisionPhaseError> {
        let local_q32 =
            weight
                .local_q32(weight.level())
                .map_err(|_| CellCollisionPhaseError::MorphLevel {
                    level: weight.level(),
                    delta: weight.delta(),
                })?;
        Ok(Self {
            kind,
            weight,
            local_q32,
        })
    }

    /// Creates a heightfield side.
    ///
    /// # Errors
    ///
    /// As [`Self::new`].
    pub fn heightfield(weight: MorphWeight) -> Result<Self, CellCollisionPhaseError> {
        Self::new(CollisionRepresentationKind::Heightfield, weight)
    }

    /// Creates a dual-contoured side.
    ///
    /// # Errors
    ///
    /// As [`Self::new`].
    pub fn dual_contouring(weight: MorphWeight) -> Result<Self, CellCollisionPhaseError> {
        Self::new(CollisionRepresentationKind::DualContouring, weight)
    }

    /// Rebuilds a side from its wire fields, validating all of them.
    ///
    /// # Errors
    ///
    /// [`CellCollisionPhaseError::UnknownRepresentation`],
    /// [`CellCollisionPhaseError::MorphLevel`] or
    /// [`CellCollisionPhaseError::LocalWeightMismatch`].
    pub fn from_wire(
        tag: u8,
        level: u32,
        delta: u32,
        local_q32: u32,
    ) -> Result<Self, CellCollisionPhaseError> {
        let kind = kind_from_tag(tag)?;
        let weight = MorphWeight::new(level, delta)
            .map_err(|_| CellCollisionPhaseError::MorphLevel { level, delta })?;
        let expected = weight
            .local_q32(level)
            .map_err(|_| CellCollisionPhaseError::MorphLevel { level, delta })?;
        if expected != local_q32 {
            return Err(CellCollisionPhaseError::LocalWeightMismatch {
                level,
                delta,
                declared: local_q32,
                expected,
            });
        }
        Ok(Self {
            kind,
            weight,
            local_q32,
        })
    }

    /// Returns the representation family.
    #[must_use]
    pub const fn kind(self) -> CollisionRepresentationKind {
        self.kind
    }

    /// Returns the morph ladder node.
    #[must_use]
    pub const fn weight(self) -> MorphWeight {
        self.weight
    }

    /// Returns the ladder level.
    #[must_use]
    pub const fn level(self) -> u32 {
        self.weight.level()
    }

    /// Returns the LOD difference.
    #[must_use]
    pub const fn delta(self) -> u32 {
        self.weight.delta()
    }

    /// Returns the `Q0.32` image of the ladder node.
    #[must_use]
    pub const fn local_q32(self) -> u32 {
        self.local_q32
    }

    /// Returns the wire tag of the representation family.
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self.kind {
            CollisionRepresentationKind::Heightfield => COLLISION_SIDE_TAG_HEIGHTFIELD,
            CollisionRepresentationKind::DualContouring => COLLISION_SIDE_TAG_DUAL_CONTOURING,
        }
    }

    /// Returns a stable name, used by reports.
    #[must_use]
    pub const fn label(self) -> &'static str {
        self.kind.label()
    }

    /// Whether the side's geometry is a heightfield lattice.
    ///
    /// Only a lattice side is governed by morph samples: the dual-contoured pool
    /// is adopted verbatim and its deviation bound is exactly `0.0`, so it owns no
    /// morph sample.
    #[must_use]
    pub const fn governs_lattice(self) -> bool {
        matches!(self.kind, CollisionRepresentationKind::Heightfield)
    }

    /// Returns the canonical fingerprint of the side.
    #[must_use]
    pub fn fingerprint(self) -> u64 {
        let mut hash = Fnv1a64::new();
        hash.write(&SIDE_TAG.to_le_bytes());
        hash.write(&self.wire_bytes());
        hash.finish()
    }

    fn wire_bytes(self) -> [u8; 13] {
        let mut bytes = [0_u8; 13];
        bytes[0] = self.tag();
        bytes[1..5].copy_from_slice(&self.level().to_le_bytes());
        bytes[5..9].copy_from_slice(&self.delta().to_le_bytes());
        bytes[9..13].copy_from_slice(&self.local_q32.to_le_bytes());
        bytes
    }
}

impl fmt::Display for CollisionSide {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} {}/{}",
            self.kind.label(),
            self.weight.level(),
            self.weight.delta()
        )
    }
}

/// Maps a wire tag onto a representation family.
fn kind_from_tag(tag: u8) -> Result<CollisionRepresentationKind, CellCollisionPhaseError> {
    match tag {
        COLLISION_SIDE_TAG_HEIGHTFIELD => Ok(CollisionRepresentationKind::Heightfield),
        COLLISION_SIDE_TAG_DUAL_CONTOURING => Ok(CollisionRepresentationKind::DualContouring),
        _ => Err(CellCollisionPhaseError::UnknownRepresentation { tag }),
    }
}

/// The collision phase of one cell: stable, or spanning a switch window.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CellCollisionPhase {
    /// The cell answers from one side only.
    Stable(CollisionSide),
    /// The cell answers from both sides until the window is closed.
    ///
    /// Mirrors `prism_world_terrain::CollisionSwitchState`: the target side is the
    /// one being installed, the outgoing side is the one that stays resident
    /// until [`TerrainCollisionCellHost::settle`](crate::TerrainCollisionCellHost)
    /// closes the window.
    Transitioning {
        /// Side being installed.
        target: CollisionSide,
        /// Side that keeps answering while the target lands.
        outgoing: CollisionSide,
    },
}

impl CellCollisionPhase {
    /// Creates a stable phase.
    #[must_use]
    pub const fn stable(side: CollisionSide) -> Self {
        Self::Stable(side)
    }

    /// Creates a switch window over two distinct sides.
    ///
    /// # Errors
    ///
    /// [`CellCollisionPhaseError::DegenerateTransition`] when both sides are the
    /// same collision state, which would make the window meaningless.
    pub fn transitioning(
        target: CollisionSide,
        outgoing: CollisionSide,
    ) -> Result<Self, CellCollisionPhaseError> {
        if target == outgoing {
            return Err(CellCollisionPhaseError::DegenerateTransition);
        }
        Ok(Self::Transitioning { target, outgoing })
    }

    /// Rebuilds a phase from its wire fields, validating their consistency.
    ///
    /// # Errors
    ///
    /// [`CellCollisionPhaseError::UnknownPhase`] for an unknown tag,
    /// [`CellCollisionPhaseError::StableWithOutgoing`] when a stable frame
    /// declared an outgoing side,
    /// [`CellCollisionPhaseError::TransitioningWithoutOutgoing`] when a
    /// transitioning frame declared none, and every
    /// [`Self::transitioning`] refusal.
    pub fn from_wire(
        tag: u8,
        target: CollisionSide,
        outgoing: Option<CollisionSide>,
    ) -> Result<Self, CellCollisionPhaseError> {
        match (tag, outgoing) {
            (COLLISION_PHASE_TAG_STABLE, None) => Ok(Self::Stable(target)),
            (COLLISION_PHASE_TAG_STABLE, Some(_)) => {
                Err(CellCollisionPhaseError::StableWithOutgoing)
            }
            (COLLISION_PHASE_TAG_TRANSITIONING, None) => {
                Err(CellCollisionPhaseError::TransitioningWithoutOutgoing)
            }
            (COLLISION_PHASE_TAG_TRANSITIONING, Some(outgoing)) => {
                Self::transitioning(target, outgoing)
            }
            (tag, _) => Err(CellCollisionPhaseError::UnknownPhase { tag }),
        }
    }

    /// Returns the side being installed, which is the side the payload carries.
    #[must_use]
    pub const fn target(self) -> CollisionSide {
        match self {
            Self::Stable(side) => side,
            Self::Transitioning { target, .. } => target,
        }
    }

    /// Returns the side that stays resident while the target lands.
    #[must_use]
    pub const fn outgoing(self) -> Option<CollisionSide> {
        match self {
            Self::Stable(_) => None,
            Self::Transitioning { outgoing, .. } => Some(outgoing),
        }
    }

    /// Whether the cell spans a switch window.
    #[must_use]
    pub const fn is_transitioning(self) -> bool {
        matches!(self, Self::Transitioning { .. })
    }

    /// Returns the wire tag of the phase.
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::Stable(_) => COLLISION_PHASE_TAG_STABLE,
            Self::Transitioning { .. } => COLLISION_PHASE_TAG_TRANSITIONING,
        }
    }

    /// Returns how many sides the phase answers from.
    #[must_use]
    pub const fn side_count(self) -> usize {
        match self {
            Self::Stable(_) => 1,
            Self::Transitioning { .. } => 2,
        }
    }

    /// Returns side `index`, counting the target as `0`.
    #[must_use]
    pub const fn side(self, index: usize) -> Option<CollisionSide> {
        match (self, index) {
            (Self::Stable(side), 0) => Some(side),
            (Self::Transitioning { target, .. }, 0) => Some(target),
            (Self::Transitioning { outgoing, .. }, 1) => Some(outgoing),
            _ => None,
        }
    }

    /// Whether `side` is one of the phase's sides.
    #[must_use]
    pub fn contains(self, side: CollisionSide) -> bool {
        let mut index = 0;
        while let Some(own) = self.side(index) {
            if own == side {
                return true;
            }
            index += 1;
        }
        false
    }

    /// Returns the canonical fingerprint of the phase.
    #[must_use]
    pub fn fingerprint(self) -> u64 {
        let mut hash = Fnv1a64::new();
        hash.write(&PHASE_TAG.to_le_bytes());
        hash.write(&[self.tag()]);
        let mut index = 0;
        while let Some(side) = self.side(index) {
            hash.write(&side.wire_bytes());
            index += 1;
        }
        hash.finish()
    }
}

impl fmt::Display for CellCollisionPhase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Stable(side) => write!(f, "stable {side}"),
            Self::Transitioning { target, outgoing } => {
                write!(f, "transitioning {target} from {outgoing}")
            }
        }
    }
}
