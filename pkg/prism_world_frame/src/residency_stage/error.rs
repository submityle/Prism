//! Why a residency frame was refused or failed, and what the host should do.
//!
//! The stage answers two questions separately, because the driver answers them
//! for the whole frame and cannot answer them for the stage alone. Its rollback
//! is derived from the frame's substep accounting — a residency refusal at the
//! tail of a frame is a [`crate::WorldFrameRollback::SubStepsRetracted`] even
//! when the residency stage itself published nothing. So the stage classifies its
//! own failure: [`ResidencyStageError::rollback`] says whether *residency* state
//! survived, and [`ResidencyStageError::recovery`] says who clears the failure.
//! `docs/residency_stage_design_zh.md` records the full mapping table.

use core::fmt;

use crate::error::{WorldFrameRecovery, WorldFrameRollback};
use crate::residency_stage::types::{ResidencyDimension, ResidencyHandle};
use crate::stage::WorldFrameStage;
use crate::traits::{WorldFramePublished, WorldFrameStageError};

/// The phase of a residency frame that failed.
///
/// The phases are the frame's transaction: it derives the whole plan, it acquires
/// what the plan adds, it publishes the display set, and only then does it release
/// what the plan drops. The publish sits between the two mutating phases on
/// purpose — that ordering is what lets a refused frame restore the resident set
/// exactly, because at the moment a load can fail nothing has been unloaded yet.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum ResidencyPhase {
    /// Sorting and validating the demand; nothing has been touched.
    Derive,
    /// Acquiring what the demand adds; the new display set is not published yet.
    Acquire,
    /// Releasing what the frame drops, after the display set changed.
    Release,
}

impl ResidencyPhase {
    /// Stable, machine-readable label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Derive => "derive",
            Self::Acquire => "acquire",
            Self::Release => "release",
        }
    }

    /// Whether the frame's display set had been published when this phase ran.
    ///
    /// This is the one bit the rollback classification turns on: a phase that
    /// runs after the publish must report the published residency as retained.
    pub const fn is_after_publish(self) -> bool {
        matches!(self, Self::Release)
    }
}

/// Why a residency frame did not complete.
///
/// Every variant is a refusal or a failure of the whole frame — the stage has no
/// partial outcome, which is what makes the resident set comparable before and
/// after: either the frame's plan was executed completely, or the set is what it
/// was.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ResidencyStageError<E> {
    /// The demand released a handle the ledger does not hold.
    UnknownHandle {
        /// The handle the demand released.
        handle: ResidencyHandle,
    },
    /// Two display requests named the same cluster.
    ///
    /// The demand is a set, not a sequence: a host that names a cluster twice has
    /// not decided what the cluster should display, so the frame refuses instead
    /// of picking one.
    DuplicateCluster {
        /// The cluster named twice.
        cluster: u64,
    },
    /// The demand released a payload the frame still displays or retains.
    ReleaseInUse {
        /// The handle the demand released.
        handle: ResidencyHandle,
    },
    /// The projection exceeds one of the four ceilings.
    ///
    /// Nothing was touched: the projection is computed from the demand and the
    /// ledger before the first backend call.
    Budget {
        /// The dimension that is over its ceiling.
        dimension: ResidencyDimension,
        /// What the frame would have spent.
        projected: u64,
        /// The ceiling it had to fit.
        limit: u64,
    },
    /// The backend failed during a phase.
    Backend {
        /// The phase the failure happened in.
        phase: ResidencyPhase,
        /// The backend's own error.
        cause: E,
        /// Resident payloads the backend still holds.
        published: u32,
    },
    /// The frame spent more than it projected on a dimension.
    ///
    /// The plan was admitted and executed, so the extra spend is resident and the
    /// frame reports it instead of pretending the projection held.
    Overspend {
        /// The dimension that overran.
        dimension: ResidencyDimension,
        /// What the frame projected before running.
        declared: u64,
        /// What the frame and the backend actually spent.
        actual: u64,
        /// Resident payloads the backend holds.
        published: u32,
    },
    /// A display slot ended the frame without a resident handle.
    ///
    /// The invariant the stage exists to keep is broken, so the frame reports it
    /// as a failure rather than sealing a frame that would paint a hole.
    Gap {
        /// The cluster whose display slot has no payload.
        cluster: u64,
        /// Resident payloads the backend holds.
        published: u32,
    },
}

impl<E: WorldFrameStageError> ResidencyStageError<E> {
    /// The phase the failure happened in, when the failure is phase-located.
    ///
    /// Derivation refusals report `None`: they happen before a phase runs, which
    /// is why they cannot have published anything.
    pub fn phase(&self) -> Option<ResidencyPhase> {
        match self {
            Self::Backend { phase, .. } => Some(*phase),
            Self::UnknownHandle { .. }
            | Self::DuplicateCluster { .. }
            | Self::ReleaseInUse { .. }
            | Self::Budget { .. }
            | Self::Overspend { .. }
            | Self::Gap { .. } => None,
        }
    }

    /// The backend's own error, when the backend is what failed.
    pub fn cause(&self) -> Option<&E> {
        match self {
            Self::Backend { cause, .. } => Some(cause),
            _ => None,
        }
    }

    /// What residency state survived the failure.
    ///
    /// A failure before the frame's display set is published leaves the set as it
    /// was, so nothing of this frame is retained and the rollback is
    /// [`WorldFrameRollback::NothingPublished`]. A failure after the publish — a
    /// post-publish release that broke, an overrun, a gap — retains the payloads
    /// the backend holds, because rolling them back would be a second publish.
    pub fn rollback(&self) -> WorldFrameRollback {
        match self {
            Self::Backend { phase, .. } if !phase.is_after_publish() => {
                WorldFrameRollback::NothingPublished
            }
            Self::Backend { published, .. }
            | Self::Overspend { published, .. }
            | Self::Gap { published, .. } => Self::retained(*published),
            Self::UnknownHandle { .. }
            | Self::DuplicateCluster { .. }
            | Self::ReleaseInUse { .. }
            | Self::Budget { .. } => WorldFrameRollback::NothingPublished,
        }
    }

    /// Who clears the failure before the next frame can succeed.
    ///
    /// The demand-shaped refusals are the host's to fix — the next frame succeeds
    /// unchanged only if the host re-derives its demand — while a backend that
    /// failed a load is expected to recover on its own, which is
    /// [`WorldFrameRecovery::NextFrame`].
    pub fn recovery(&self) -> WorldFrameRecovery {
        match self {
            Self::Overspend { .. } | Self::Gap { .. } => WorldFrameRecovery::HostRepair {
                stage: WorldFrameStage::Residency,
            },
            _ => WorldFrameRecovery::NextFrame,
        }
    }

    /// This frame's residency survived and must not be rolled back.
    ///
    /// A retained count of zero is still a publish — the display set may have
    /// changed without a single payload surviving it — but with nothing resident
    /// there is nothing to retain, so the honest answer is that nothing published.
    fn retained(published: u32) -> WorldFrameRollback {
        if published == 0 {
            WorldFrameRollback::NothingPublished
        } else {
            WorldFrameRollback::PublishedRetained {
                cells: 0,
                trees: published,
            }
        }
    }
}

impl<E: WorldFrameStageError> WorldFrameStageError for ResidencyStageError<E> {
    fn code(&self) -> &'static str {
        match self {
            Self::UnknownHandle { .. } => "residency_unknown_handle",
            Self::DuplicateCluster { .. } => "residency_duplicate_cluster",
            Self::ReleaseInUse { .. } => "residency_release_in_use",
            Self::Budget { .. } => "residency_budget",
            Self::Backend { .. } => "residency_backend",
            Self::Overspend { .. } => "residency_overspend",
            Self::Gap { .. } => "residency_gap",
        }
    }

    fn published(&self) -> Option<WorldFramePublished> {
        let retained = match self {
            Self::Backend {
                phase, published, ..
            } if !phase.is_after_publish() => {
                return Self::published_of(*published);
            }
            Self::Backend { published, .. }
            | Self::Overspend { published, .. }
            | Self::Gap { published, .. } => *published,
            Self::UnknownHandle { .. }
            | Self::DuplicateCluster { .. }
            | Self::ReleaseInUse { .. }
            | Self::Budget { .. } => return None,
        };
        Self::published_of(retained)
    }
}

impl<E: WorldFrameStageError> ResidencyStageError<E> {
    /// Publishes retained residency payloads as retained trees.
    ///
    /// Residency publishes scene payloads, never world cells: a load makes a tree
    /// resident and moves no cell, so the cell count is always zero for a
    /// residency failure.
    fn published_of(retained: u32) -> Option<WorldFramePublished> {
        if retained == 0 {
            None
        } else {
            Some(WorldFramePublished {
                cells: 0,
                trees: retained,
            })
        }
    }
}

impl<E: fmt::Display> fmt::Display for ResidencyStageError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownHandle { handle } => {
                write!(
                    formatter,
                    "residency released an unknown handle {}",
                    handle.raw()
                )
            }
            Self::DuplicateCluster { cluster } => {
                write!(formatter, "residency demand names cluster {cluster} twice")
            }
            Self::ReleaseInUse { handle } => write!(
                formatter,
                "residency release of handle {} touches a displayed or retained payload",
                handle.raw()
            ),
            Self::Budget {
                dimension,
                projected,
                limit,
            } => write!(
                formatter,
                "residency {} projection {projected} exceeds its ceiling {limit}",
                dimension.label()
            ),
            Self::Backend {
                phase,
                cause,
                published,
            } => write!(
                formatter,
                "residency backend failed in {} with {published} payloads resident: {cause}",
                phase.label()
            ),
            Self::Overspend {
                dimension,
                declared,
                actual,
                ..
            } => write!(
                formatter,
                "residency spent {actual} {} where it projected {declared}",
                dimension.label()
            ),
            Self::Gap { cluster, .. } => {
                write!(
                    formatter,
                    "residency display of cluster {cluster} has no handle"
                )
            }
        }
    }
}

impl<E: fmt::Debug + fmt::Display> core::error::Error for ResidencyStageError<E> {}
