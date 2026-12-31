//! End-to-end session replication driver.
//!
//! The driver is the host loop the rest of the crate only describes: it owns the
//! authoritative scene and residency state, one server-side
//! [`ConnectionReplication`] per observer, one client-side replica, and a
//! deterministic link between them. One [`SessionDriver::tick`] performs the
//! whole chain
//!
//! ```text
//! authority state
//!   -> AOI filter (interest preview)
//!   -> bandwidth selection (per-tick byte budget, priority, deferral)
//!   -> chunk encoding (PWT1 / PWR1)
//!   -> impairment simulation (loss, reordering, duplication, delay)
//!   -> client decode and assembly
//!   -> apply
//!   -> convergence
//! ```
//!
//! and the client replica is comparable byte for byte with the server's published
//! baseline afterwards. See [`SessionDriver::converged`].
//!
//! # Two channels
//!
//! Retractions carry no payload of their own, so a lost retraction would leave a
//! phantom subject on the client and make the next re-entry fail as a duplicate
//! add. The driver therefore splits the downlink:
//!
//! * the *data* channel carries encoded delta chunks and is the one the
//!   impairment simulation attacks;
//! * the *control* channel carries retraction batches and is lossless and
//!   ordered.
//!
//! Retractions never advance a generation, so delivering them reliably does not
//! reorder the version stream: the client can drop a subject before or after the
//! delta of the same tick and land on the same state.

use alloc::boxed::Box;
use alloc::collections::BTreeSet;
use alloc::vec::Vec;

use prism_world_persist::{LocalInstanceId, SceneTreeKey, TemplateId};

use crate::aoi::{AoiObserver, AoiSubject};
use crate::bandwidth::{
    retract_residency, retract_scene, AoiReplicationHub, AoiRetraction, AoiTick,
    ConnectionReplication, ReplicationBudget, ReplicationBudgetKind, ReplicationError,
};
use crate::residency_delta::{
    decode_frame as decode_residency_frame, ResidencyApplyOutcome, ResidencyAssembly,
    ResidencyBudget, ResidencyChunkAssembler, ResidencyDelta, ResidencyError, ResidencyFrame,
    ResidencyState, ResidencyVersion,
};
use crate::scene_tree_delta::{
    decode_frame as decode_scene_frame, SceneTreeApplyOutcome, SceneTreeAssembly, SceneTreeBudget,
    SceneTreeChunkAssembler, SceneTreeDelta, SceneTreeError, SceneTreeFrame, SceneTreeState,
    SceneTreeVersion, MAX_SCENE_TREE_CHUNKS,
};
use crate::session::SessionId;
use crate::transport_sim::{ImpairmentProfile, PacketSimulator, TransportSimError};

/// Datagram tag of one encoded scene tree chunk.
pub const FRAME_TAG_SCENE_TREE: u8 = 1;

/// Datagram tag of one encoded residency chunk.
pub const FRAME_TAG_RESIDENCY: u8 = 2;

/// Datagram tag of one encoded retraction batch.
pub const FRAME_TAG_RETRACTION: u8 = 3;

/// Ticks a replica may stay behind its baseline before the driver forces a resync.
///
/// A single lost delta is repaired by the redelivery of the following tick, so one
/// tick of lag is normal. Two consecutive ticks of lag mean the client missed a
/// generation it can never recover incrementally.
pub const STALL_TICKS: u32 = 2;

/// Magic prefix of an encoded retraction batch.
const RETRACTION_MAGIC: [u8; 4] = *b"PWR0";

/// One fail-closed dimension of a [`DriverBudget`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum DriverBudgetKind {
    /// Number of connections the hub may hold.
    Connections,
    /// Bytes one connection may spend per tick.
    TickBytes,
    /// Encoded chunks one send may leave in flight.
    InFlightChunks,
    /// Chunks the client may hold while a message is incomplete.
    PendingChunks,
}

impl DriverBudgetKind {
    /// Returns the stable name of this dimension.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Connections => "connections",
            Self::TickBytes => "tick_bytes",
            Self::InFlightChunks => "in_flight_chunks",
            Self::PendingChunks => "pending_chunks",
        }
    }
}

/// Fail-closed error of the driver.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DriverError {
    /// The replication planner rejected the tick.
    Replication(ReplicationError),
    /// The scene tree codec or state machine rejected a delta.
    SceneTree(SceneTreeError),
    /// The residency codec or state machine rejected a delta.
    Residency(ResidencyError),
    /// The impairment profile is not a probability.
    Transport(TransportSimError),
    /// One driver budget rejected the work.
    Budget {
        /// Dimension that rejected the work.
        kind: DriverBudgetKind,
        /// Configured limit.
        limit: usize,
        /// Amount the work asked for.
        requested: usize,
    },
    /// A downlink datagram did not decode as anything the driver sends.
    Malformed {
        /// Stable name of the rejected structure.
        what: &'static str,
    },
    /// The driver has no online replica for this session.
    NotConnected {
        /// Session the caller addressed.
        session: SessionId,
    },
}

impl From<ReplicationError> for DriverError {
    fn from(error: ReplicationError) -> Self {
        Self::Replication(error)
    }
}

impl From<SceneTreeError> for DriverError {
    fn from(error: SceneTreeError) -> Self {
        Self::SceneTree(error)
    }
}

impl From<ResidencyError> for DriverError {
    fn from(error: ResidencyError) -> Self {
        Self::Residency(error)
    }
}

impl From<TransportSimError> for DriverError {
    fn from(error: TransportSimError) -> Self {
        Self::Transport(error)
    }
}

/// The four fail-closed limits of one driver.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DriverBudget {
    replication: ReplicationBudget,
    max_in_flight_chunks: usize,
    max_pending_chunks: usize,
}

impl DriverBudget {
    /// The budget the convergence evidence runs with.
    pub const DEFAULT: Self = Self::new(ReplicationBudget::DEFAULT, 64, 64);

    /// Creates a budget from a replication budget and the two chunk caps.
    ///
    /// A cap of zero is legal and means the dimension always rejects; the driver
    /// never treats zero as "unlimited".
    pub const fn new(
        replication: ReplicationBudget,
        max_in_flight_chunks: usize,
        max_pending_chunks: usize,
    ) -> Self {
        Self {
            replication,
            max_in_flight_chunks,
            max_pending_chunks,
        }
    }

    /// Returns the connection, interest, byte, and deferral budget.
    pub const fn replication(&self) -> ReplicationBudget {
        self.replication
    }

    /// Returns the in-flight chunk cap.
    pub const fn max_in_flight_chunks(&self) -> usize {
        self.max_in_flight_chunks
    }

    /// Returns the pending chunk cap.
    pub const fn max_pending_chunks(&self) -> usize {
        self.max_pending_chunks
    }

    /// Returns the same budget with a different replication budget.
    pub const fn with_replication(self, replication: ReplicationBudget) -> Self {
        Self {
            replication,
            ..self
        }
    }

    /// Returns the same budget with a different in-flight chunk cap.
    pub const fn with_max_in_flight_chunks(self, max_in_flight_chunks: usize) -> Self {
        Self {
            max_in_flight_chunks,
            ..self
        }
    }

    /// Returns the same budget with a different pending chunk cap.
    pub const fn with_max_pending_chunks(self, max_pending_chunks: usize) -> Self {
        Self {
            max_pending_chunks,
            ..self
        }
    }

    /// Validates the replication budget.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError::Replication`] for an invalid replication budget.
    pub fn validate(&self) -> Result<(), DriverError> {
        match self.replication.validate() {
            Ok(()) => Ok(()),
            Err(error) => Err(DriverError::Replication(error)),
        }
    }

    /// Returns the scene tree protocol budget the encoder and decoder share.
    ///
    /// The chunk payload capacity is the per-tick byte budget, exactly like the
    /// planner's own encoder, so at most one chunk is produced per stream and
    /// tick while the delta fits.
    pub const fn scene_protocol(&self) -> SceneTreeBudget {
        SceneTreeBudget::new(
            self.replication.max_tick_bytes(),
            u16::MAX as usize,
            u16::MAX as usize,
            MAX_SCENE_TREE_CHUNKS as usize,
        )
    }

    /// Returns the residency protocol budget the encoder and decoder share.
    pub const fn residency_protocol(&self) -> ResidencyBudget {
        ResidencyBudget::new(
            self.replication.max_tick_bytes(),
            u16::MAX as usize,
            u16::MAX as usize,
            u16::MAX as usize,
            u16::MAX as usize,
        )
    }
}

/// One generation transition a replica applied.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VersionTransition {
    base: u64,
    target: u64,
}

impl VersionTransition {
    /// Returns the generation the delta was encoded against.
    pub const fn base(&self) -> u64 {
        self.base
    }

    /// Returns the generation the delta produced.
    pub const fn target(&self) -> u64 {
        self.target
    }

    /// Returns whether this transition was a base-zero full snapshot.
    pub const fn is_full_snapshot(&self) -> bool {
        self.base == 0
    }
}

/// A reliable order to forget subjects that left the interest band.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct RetractionBatch {
    entries: Vec<AoiRetraction>,
}

impl RetractionBatch {
    /// Copies one planner retraction set into a batch.
    pub fn from_set(set: &BTreeSet<AoiRetraction>) -> Self {
        Self {
            entries: set.iter().copied().collect(),
        }
    }

    /// Returns the retracted subjects in canonical order.
    pub fn entries(&self) -> &[AoiRetraction] {
        &self.entries
    }

    /// Returns whether the batch asks for nothing.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns how many subjects the batch retracts.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Encodes the batch into a stable little-endian datagram body.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + self.entries.len() * 25);
        out.extend_from_slice(&RETRACTION_MAGIC);
        let count = u32::try_from(self.entries.len()).unwrap_or(u32::MAX);
        out.extend_from_slice(&count.to_le_bytes());
        for entry in &self.entries {
            match entry {
                AoiRetraction::Instance {
                    tree,
                    local: local_id,
                } => {
                    out.push(0);
                    out.extend_from_slice(&tree.template.0.to_le_bytes());
                    out.extend_from_slice(&tree.id.to_le_bytes());
                    out.extend_from_slice(&local_id.0.to_le_bytes());
                }
                AoiRetraction::Tree(tree) => {
                    out.push(1);
                    out.extend_from_slice(&tree.template.0.to_le_bytes());
                    out.extend_from_slice(&tree.id.to_le_bytes());
                }
            }
        }
        out
    }

    /// Decodes a batch produced by [`Self::encode`].
    ///
    /// # Errors
    ///
    /// Returns [`DriverError::Malformed`] when the magic, the count, or an entry
    /// is truncated or unknown.
    pub fn decode(bytes: &[u8]) -> Result<Self, DriverError> {
        let mut reader = Reader::new(bytes);
        if reader.take(4)? != RETRACTION_MAGIC {
            return Err(DriverError::Malformed {
                what: "retraction magic",
            });
        }
        let count = reader.u32()?;
        let mut entries = Vec::new();
        for _ in 0..count {
            match reader.u8()? {
                0 => {
                    let template = reader.u128()?;
                    let id = reader.u64()?;
                    let local_id = reader.u64()?;
                    entries.push(AoiRetraction::Instance {
                        tree: SceneTreeKey::new(TemplateId(template), id),
                        local: LocalInstanceId(local_id),
                    });
                }
                1 => {
                    let template = reader.u128()?;
                    let id = reader.u64()?;
                    entries.push(AoiRetraction::Tree(SceneTreeKey::new(
                        TemplateId(template),
                        id,
                    )));
                }
                _ => {
                    return Err(DriverError::Malformed {
                        what: "retraction entry tag",
                    });
                }
            }
        }
        Ok(Self { entries })
    }
}

/// One bounded byte cursor with no panicking paths.
struct Reader<'a> {
    bytes: &'a [u8],
    cursor: usize,
}

impl<'a> Reader<'a> {
    /// Wraps the whole datagram.
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, cursor: 0 }
    }

    /// Takes `count` bytes or reports truncation.
    fn take(&mut self, count: usize) -> Result<&'a [u8], DriverError> {
        let end = self
            .cursor
            .checked_add(count)
            .ok_or(DriverError::Malformed {
                what: "retraction length",
            })?;
        let slice = self
            .bytes
            .get(self.cursor..end)
            .ok_or(DriverError::Malformed {
                what: "retraction truncated",
            })?;
        self.cursor = end;
        Ok(slice)
    }

    /// Reads one byte.
    fn u8(&mut self) -> Result<u8, DriverError> {
        let slice = self.take(1)?;
        slice.first().copied().ok_or(DriverError::Malformed {
            what: "retraction byte",
        })
    }

    /// Reads one little-endian `u32`.
    fn u32(&mut self) -> Result<u32, DriverError> {
        let slice = self.take(4)?;
        let mut raw = [0u8; 4];
        raw.copy_from_slice(slice);
        Ok(u32::from_le_bytes(raw))
    }

    /// Reads one little-endian `u64`.
    fn u64(&mut self) -> Result<u64, DriverError> {
        let slice = self.take(8)?;
        let mut raw = [0u8; 8];
        raw.copy_from_slice(slice);
        Ok(u64::from_le_bytes(raw))
    }

    /// Reads one little-endian `u128`.
    fn u128(&mut self) -> Result<u128, DriverError> {
        let slice = self.take(16)?;
        let mut raw = [0u8; 16];
        raw.copy_from_slice(slice);
        Ok(u128::from_le_bytes(raw))
    }
}

/// What one delivered chunk did to the replica.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChunkOutcome {
    /// The chunk completed a delta and the replica advanced.
    Applied,
    /// The chunk was already held byte for byte.
    Duplicate,
    /// The message needs more chunks before it can be applied.
    Pending,
    /// The datagram retracted subjects without advancing any generation.
    Retracted,
}

/// Result of consuming one downlink datagram.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReceiveReport {
    outcome: ChunkOutcome,
    pending_chunks: usize,
    version: u64,
}

impl ReceiveReport {
    /// Returns what the datagram did.
    pub const fn outcome(&self) -> ChunkOutcome {
        self.outcome
    }

    /// Returns the chunks still held after the datagram.
    pub const fn pending_chunks(&self) -> usize {
        self.pending_chunks
    }

    /// Returns the replica generation touched by the outcome.
    pub const fn version(&self) -> u64 {
        self.version
    }
}

/// The receiving half of one session.
///
/// The replica only ever advances through [`SceneTreeState::apply`] and
/// [`ResidencyState::apply`], so a delta whose base is not the held generation is
/// refused by the state machine instead of being patched in.
pub struct ClientReplica {
    session: SessionId,
    scene_protocol: SceneTreeBudget,
    residency_protocol: ResidencyBudget,
    scene: SceneTreeState,
    residency: ResidencyState,
    scene_assembler: SceneTreeChunkAssembler,
    residency_assembler: ResidencyChunkAssembler,
    scene_transitions: Vec<VersionTransition>,
    residency_transitions: Vec<VersionTransition>,
    needs_resync: bool,
}

impl ClientReplica {
    /// Creates an empty replica for `session`.
    pub fn new(session: SessionId, budget: DriverBudget) -> Self {
        Self {
            session,
            scene_protocol: budget.scene_protocol(),
            residency_protocol: budget.residency_protocol(),
            scene: SceneTreeState::empty(SceneTreeVersion::EMPTY),
            residency: ResidencyState::empty(ResidencyVersion::EMPTY),
            scene_assembler: SceneTreeChunkAssembler::new(budget.scene_protocol()),
            residency_assembler: ResidencyChunkAssembler::new(budget.residency_protocol()),
            scene_transitions: Vec::new(),
            residency_transitions: Vec::new(),
            needs_resync: false,
        }
    }

    /// Returns the session this replica belongs to.
    pub const fn session(&self) -> SessionId {
        self.session
    }

    /// Returns the replicated scene tree state.
    pub const fn scene(&self) -> &SceneTreeState {
        &self.scene
    }

    /// Returns the replicated residency state.
    pub const fn residency(&self) -> &ResidencyState {
        &self.residency
    }

    /// Returns the scene tree generation the replica holds.
    pub const fn scene_version(&self) -> u64 {
        self.scene.version().get()
    }

    /// Returns the residency generation the replica holds.
    pub const fn residency_version(&self) -> u64 {
        self.residency.version().get()
    }

    /// Returns the scene tree transitions applied so far.
    pub fn scene_transitions(&self) -> &[VersionTransition] {
        &self.scene_transitions
    }

    /// Returns the residency transitions applied so far.
    pub fn residency_transitions(&self) -> &[VersionTransition] {
        &self.residency_transitions
    }

    /// Returns whether the replica refused a delta it cannot apply.
    pub const fn needs_resync(&self) -> bool {
        self.needs_resync
    }

    /// Returns and clears the resync request.
    pub fn take_resync_request(&mut self) -> bool {
        let requested = self.needs_resync;
        self.needs_resync = false;
        requested
    }

    /// Returns the chunks held by both assemblers.
    pub fn pending_chunks(&self) -> usize {
        self.scene_assembler
            .received()
            .saturating_add(self.residency_assembler.received())
    }

    /// Drops every partial assembly and asks for a resync.
    ///
    /// Used when the link or the session restarts: a chunk of a message whose
    /// tail went into a dead socket must never be stitched onto a later one.
    pub fn resume(&mut self) {
        self.scene_assembler = SceneTreeChunkAssembler::new(self.scene_protocol);
        self.residency_assembler = ResidencyChunkAssembler::new(self.residency_protocol);
        self.needs_resync = true;
    }

    /// Replaces the protocol budgets and drops every partial assembly.
    pub fn rebind(&mut self, budget: DriverBudget) {
        self.scene_protocol = budget.scene_protocol();
        self.residency_protocol = budget.residency_protocol();
        self.scene_assembler = SceneTreeChunkAssembler::new(self.scene_protocol);
        self.residency_assembler = ResidencyChunkAssembler::new(self.residency_protocol);
    }

    /// Applies one decoded scene tree delta.
    fn apply_scene(&mut self, delta: &SceneTreeDelta) -> Result<(), DriverError> {
        let base = delta.base().get();
        match self.scene.apply(delta)? {
            SceneTreeApplyOutcome::Applied { to, .. } => {
                self.scene_transitions.push(VersionTransition {
                    base,
                    target: to.get(),
                });
            }
            SceneTreeApplyOutcome::ResyncRequired { .. } => self.needs_resync = true,
            SceneTreeApplyOutcome::AlreadyCurrent { .. } | SceneTreeApplyOutcome::Stale { .. } => {}
        }
        Ok(())
    }

    /// Applies one decoded residency delta.
    fn apply_residency(&mut self, delta: &ResidencyDelta) -> Result<(), DriverError> {
        let base = delta.base().get();
        match self.residency.apply(delta)? {
            ResidencyApplyOutcome::Applied { to, .. } => {
                self.residency_transitions.push(VersionTransition {
                    base,
                    target: to.get(),
                });
            }
            ResidencyApplyOutcome::ResyncRequired { .. } => self.needs_resync = true,
            ResidencyApplyOutcome::AlreadyCurrent { .. } | ResidencyApplyOutcome::Stale { .. } => {}
        }
        Ok(())
    }

    /// Drops every retracted subject without touching a generation.
    fn forget(&mut self, batch: &RetractionBatch) -> Result<(), DriverError> {
        if batch.is_empty() {
            return Ok(());
        }
        let set: BTreeSet<AoiRetraction> = batch.entries().iter().copied().collect();
        self.scene = retract_scene(&self.scene, &set)?;
        self.residency = retract_residency(&self.residency, &set)?;
        Ok(())
    }
}

/// How one tick ended.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TickOutcome {
    /// The session was offline; the tick only advanced world time.
    Offline,
    /// The tick produced nothing to send.
    Idle,
    /// The tick sent incremental deltas.
    Planned,
    /// The tick answered a resync requirement with full snapshots.
    Resynced,
}

/// What one driver tick did.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TickReport {
    tick: u64,
    outcome: TickOutcome,
    frames_sent: usize,
    retractions_sent: usize,
    bytes_sent: usize,
    packets_delivered: usize,
    client_scene_version: u64,
    client_residency_version: u64,
    baseline_scene_version: u64,
    baseline_residency_version: u64,
    converged: bool,
}

impl TickReport {
    /// Returns the world tick.
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    /// Returns how the tick ended.
    pub const fn outcome(&self) -> TickOutcome {
        self.outcome
    }

    /// Returns how many encoded chunks were handed to the data channel.
    pub const fn frames_sent(&self) -> usize {
        self.frames_sent
    }

    /// Returns how many retraction batches were handed to the control channel.
    pub const fn retractions_sent(&self) -> usize {
        self.retractions_sent
    }

    /// Returns the encoded datagram bytes handed to both channels.
    pub const fn bytes_sent(&self) -> usize {
        self.bytes_sent
    }

    /// Returns how many datagrams the replica consumed this tick.
    pub const fn packets_delivered(&self) -> usize {
        self.packets_delivered
    }

    /// Returns the scene tree generation the replica holds after the tick.
    pub const fn client_scene_version(&self) -> u64 {
        self.client_scene_version
    }

    /// Returns the residency generation the replica holds after the tick.
    pub const fn client_residency_version(&self) -> u64 {
        self.client_residency_version
    }

    /// Returns the scene tree generation the server published after the tick.
    pub const fn baseline_scene_version(&self) -> u64 {
        self.baseline_scene_version
    }

    /// Returns the residency generation the server published after the tick.
    pub const fn baseline_residency_version(&self) -> u64 {
        self.baseline_residency_version
    }

    /// Returns whether the replica equals the published baseline after the tick.
    pub const fn converged(&self) -> bool {
        self.converged
    }
}

/// One authoritative host together with one replicated client.
pub struct SessionDriver {
    budget: DriverBudget,
    hub: AoiReplicationHub,
    client: ClientReplica,
    data: PacketSimulator,
    control: PacketSimulator,
    authority_scene: SceneTreeState,
    authority_residency: ResidencyState,
    subjects: Vec<AoiSubject>,
    tick: u64,
    stall: u32,
    resyncs: u64,
    reconnects: u64,
    online: bool,
    transcript: Vec<u8>,
}

impl SessionDriver {
    /// Creates a driver whose data channel misbehaves as `profile` describes.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError::Replication`] for an invalid budget and
    /// [`DriverError::Transport`] when the profile is not a probability.
    pub fn new(
        seed: u64,
        budget: DriverBudget,
        profile: ImpairmentProfile,
    ) -> Result<Self, DriverError> {
        budget.validate()?;
        profile.validate()?;
        Ok(Self {
            budget,
            hub: AoiReplicationHub::new(),
            client: ClientReplica::new(SessionId(0), budget),
            data: PacketSimulator::new(seed, profile),
            control: PacketSimulator::new(
                seed ^ 0xA5A5_A5A5_A5A5_A5A5,
                ImpairmentProfile::LOSSLESS,
            ),
            authority_scene: SceneTreeState::empty(SceneTreeVersion::EMPTY),
            authority_residency: ResidencyState::empty(ResidencyVersion::EMPTY),
            subjects: Vec::new(),
            tick: 0,
            stall: 0,
            resyncs: 0,
            reconnects: 0,
            online: false,
            transcript: Vec::new(),
        })
    }

    /// Returns the configured budget.
    pub const fn budget(&self) -> DriverBudget {
        self.budget
    }

    /// Replaces the budget and rebinds the replica.
    ///
    /// Rebinding drops every partial assembly, so a host must only shrink the
    /// budget between ticks.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError::Replication`] for an invalid replication budget.
    pub fn set_budget(&mut self, budget: DriverBudget) -> Result<(), DriverError> {
        budget.validate()?;
        self.budget = budget;
        self.client.rebind(budget);
        Ok(())
    }

    /// Registers the primary client and resets its replica.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError::Budget`] with
    /// [`DriverBudgetKind::Connections`] when the hub is full.
    pub fn connect(
        &mut self,
        session: SessionId,
        observer: AoiObserver,
    ) -> Result<(), DriverError> {
        let connection = ConnectionReplication::new(observer);
        self.hub
            .register(session, connection, &self.budget.replication())
            .map_err(classify)?;
        self.client = ClientReplica::new(session, self.budget);
        self.online = true;
        self.stall = 0;
        Ok(())
    }

    /// Registers an observer that consumes a connection slot but has no replica.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError::Budget`] with
    /// [`DriverBudgetKind::Connections`] when the hub is full.
    pub fn register_observer(
        &mut self,
        session: SessionId,
        observer: AoiObserver,
    ) -> Result<(), DriverError> {
        let connection = ConnectionReplication::new(observer);
        self.hub
            .register(session, connection, &self.budget.replication())
            .map_err(classify)
    }

    /// Drops the connection; the replica keeps its last state.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError::NotConnected`] when `session` is not the online one.
    pub fn disconnect(&mut self, session: SessionId) -> Result<(), DriverError> {
        if !self.online || self.client.session() != session {
            return Err(DriverError::NotConnected { session });
        }
        self.hub.remove(session);
        self.data.discard();
        self.control.discard();
        self.client.resume();
        self.online = false;
        self.stall = 0;
        Ok(())
    }

    /// Re-registers `session` with an unknown client view.
    ///
    /// The replica keeps the state it had when the link died, so the first tick
    /// after the reconnect must answer [`AoiTick::ResyncRequired`] and rebuild it
    /// from a base-zero snapshot.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError::Budget`] with
    /// [`DriverBudgetKind::Connections`] when the hub is full.
    pub fn reconnect(
        &mut self,
        session: SessionId,
        observer: AoiObserver,
    ) -> Result<(), DriverError> {
        let connection = ConnectionReplication::new(observer);
        self.hub
            .register(session, connection, &self.budget.replication())
            .map_err(classify)?;
        self.client.resume();
        self.reconnects = self.reconnects.saturating_add(1);
        self.online = true;
        self.stall = 0;
        Ok(())
    }

    /// Returns whether the link is up.
    pub const fn online(&self) -> bool {
        self.online
    }

    /// Replaces the authoritative scene tree state.
    pub fn set_authority_scene(&mut self, scene: SceneTreeState) {
        self.authority_scene = scene;
    }

    /// Replaces the authoritative residency state.
    pub fn set_authority_residency(&mut self, residency: ResidencyState) {
        self.authority_residency = residency;
    }

    /// Replaces both authoritative states at once.
    pub fn set_authority(&mut self, scene: SceneTreeState, residency: ResidencyState) {
        self.authority_scene = scene;
        self.authority_residency = residency;
    }

    /// Replaces the subject list the AOI filter evaluates.
    pub fn set_subjects(&mut self, subjects: Vec<AoiSubject>) {
        self.subjects = subjects;
    }

    /// Returns the authoritative scene tree state.
    pub const fn authority_scene(&self) -> &SceneTreeState {
        &self.authority_scene
    }

    /// Returns the authoritative residency state.
    pub const fn authority_residency(&self) -> &ResidencyState {
        &self.authority_residency
    }

    /// Returns the client replica.
    pub const fn client(&self) -> &ClientReplica {
        &self.client
    }

    /// Returns the server-side connection of the primary session, when online.
    pub fn connection(&self) -> Option<&ConnectionReplication> {
        self.hub.connection(self.client.session())
    }

    /// Returns how many connections the hub holds.
    pub fn connection_count(&self) -> usize {
        self.hub.len()
    }

    /// Returns the world tick.
    pub const fn tick_index(&self) -> u64 {
        self.tick
    }

    /// Returns how many resyncs the driver performed.
    pub const fn resync_count(&self) -> u64 {
        self.resyncs
    }

    /// Returns how many reconnects the driver performed.
    pub const fn reconnect_count(&self) -> u64 {
        self.reconnects
    }

    /// Returns the data channel counters.
    pub const fn data_counters(&self) -> crate::transport_sim::SimCounters {
        self.data.counters()
    }

    /// Returns the control channel counters.
    pub const fn control_counters(&self) -> crate::transport_sim::SimCounters {
        self.control.counters()
    }

    /// Returns the replay transcript of every datagram in world order.
    pub fn transcript(&self) -> &[u8] {
        &self.transcript
    }

    /// Returns whether the replica equals the published baseline.
    pub fn converged(&self) -> bool {
        if !self.online {
            return false;
        }
        match self.hub.connection(self.client.session()) {
            Some(connection) => {
                self.client.scene() == connection.scene()
                    && self.client.residency() == connection.residency()
            }
            None => false,
        }
    }

    /// Runs one tick of the whole chain.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError::Budget`] when the in-flight or pending cap rejects
    /// the work, and the planner or codec errors of the tick otherwise. On an
    /// error the tick sends nothing and neither side advances.
    pub fn tick(&mut self) -> Result<TickReport, DriverError> {
        self.tick = self.tick.saturating_add(1);
        let tick = self.tick;
        self.trace(b'k', &tick.to_le_bytes());
        if !self.online {
            return Ok(self.report(tick, TickOutcome::Offline, 0, 0, 0, 0));
        }
        let session = self.client.session();
        let mut force = self.client.take_resync_request();
        let client_scene = self.client.scene_version();
        let client_residency = self.client.residency_version();
        let connection = self
            .hub
            .connection(session)
            .ok_or(DriverError::NotConnected { session })?;
        let behind = client_scene < connection.scene().version().get()
            || client_residency < connection.residency().version().get();
        if behind {
            self.stall = self.stall.saturating_add(1);
        } else {
            self.stall = 0;
        }
        if self.stall >= STALL_TICKS {
            force = true;
        }
        let mut candidate = connection.clone();
        if force {
            candidate.mark_unknown();
        }
        let planned = candidate
            .plan(
                &self.budget.replication(),
                tick,
                &self.authority_scene,
                &self.authority_residency,
                // This driver models subject replication only; terrain edits
                // reach a connection through its own authority feed.
                &[],
                &self.subjects,
            )
            .map_err(classify)?;
        let (plan, outcome) = match planned {
            AoiTick::Plan(plan) => (plan, TickOutcome::Planned),
            AoiTick::ResyncRequired(_) => {
                let plan = candidate
                    .resync(
                        &self.budget.replication(),
                        tick,
                        &self.authority_scene,
                        &self.authority_residency,
                        &[],
                        &self.subjects,
                    )
                    .map_err(classify)?;
                self.resyncs = self.resyncs.saturating_add(1);
                (Box::new(plan), TickOutcome::Resynced)
            }
        };
        let frames = plan
            .scene_frames()
            .len()
            .saturating_add(plan.residency_frames().len())
            .saturating_add(plan.terrain_frames().len());
        let in_flight = self.data.in_flight();
        let requested = in_flight.saturating_add(frames);
        if requested > self.budget.max_in_flight_chunks() {
            return Err(DriverError::Budget {
                kind: DriverBudgetKind::InFlightChunks,
                limit: self.budget.max_in_flight_chunks(),
                requested,
            });
        }
        let retractions = RetractionBatch::from_set(plan.retractions());
        match self.hub.connection_mut(session) {
            Some(slot) => *slot = candidate,
            None => return Err(DriverError::NotConnected { session }),
        }
        let mut bytes_sent = 0usize;
        if !retractions.is_empty() {
            let payload = retractions.encode();
            bytes_sent = bytes_sent.saturating_add(self.send_control(tick, &payload));
        }
        for frame in plan.scene_frames() {
            bytes_sent =
                bytes_sent.saturating_add(self.send_data(tick, FRAME_TAG_SCENE_TREE, frame));
        }
        for frame in plan.residency_frames() {
            bytes_sent =
                bytes_sent.saturating_add(self.send_data(tick, FRAME_TAG_RESIDENCY, frame));
        }
        let retractions_sent = usize::from(!retractions.is_empty());
        let mut delivered = 0usize;
        let data_packets = self.data.deliver(tick);
        for packet in data_packets {
            delivered = delivered.saturating_add(1);
            self.receive(packet.bytes())?;
        }
        let control_packets = self.control.deliver(tick);
        for packet in control_packets {
            delivered = delivered.saturating_add(1);
            self.receive(packet.bytes())?;
        }
        let outcome = if outcome == TickOutcome::Planned && frames == 0 && retractions.is_empty() {
            TickOutcome::Idle
        } else {
            outcome
        };
        Ok(self.report(
            tick,
            outcome,
            frames,
            retractions_sent,
            bytes_sent,
            delivered,
        ))
    }

    /// Consumes one downlink datagram into the replica.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError::Budget`] with [`DriverBudgetKind::PendingChunks`]
    /// when the chunk would exceed the pending cap, and the decoder errors of the
    /// stream otherwise. A rejected chunk never reaches the state machine.
    pub fn receive(&mut self, datagram: &[u8]) -> Result<ReceiveReport, DriverError> {
        self.trace(b'r', datagram);
        let (&tag, body) = datagram.split_first().ok_or(DriverError::Malformed {
            what: "empty datagram",
        })?;
        match tag {
            FRAME_TAG_SCENE_TREE => self.receive_scene(body),
            FRAME_TAG_RESIDENCY => self.receive_residency(body),
            FRAME_TAG_RETRACTION => self.receive_retraction(body),
            _ => Err(DriverError::Malformed {
                what: "datagram tag",
            }),
        }
    }

    /// Decodes and assembles one scene tree chunk.
    fn receive_scene(&mut self, body: &[u8]) -> Result<ReceiveReport, DriverError> {
        let frame = decode_scene_frame(body, &self.budget.scene_protocol())?;
        let SceneTreeFrame::DeltaChunk(chunk) = frame else {
            return Err(DriverError::Malformed {
                what: "scene resync request on the downlink",
            });
        };
        let pending = self.client.pending_chunks();
        let requested = pending.saturating_add(1);
        if requested > self.budget.max_pending_chunks() {
            return Err(DriverError::Budget {
                kind: DriverBudgetKind::PendingChunks,
                limit: self.budget.max_pending_chunks(),
                requested,
            });
        }
        let assembly = self.client.scene_assembler.push(chunk)?;
        let (outcome, pending) = match assembly {
            SceneTreeAssembly::NeedMore { .. } => {
                (ChunkOutcome::Pending, self.client.pending_chunks())
            }
            SceneTreeAssembly::Duplicate { .. } => {
                (ChunkOutcome::Duplicate, self.client.pending_chunks())
            }
            SceneTreeAssembly::Complete(delta) => {
                self.client.apply_scene(&delta)?;
                (ChunkOutcome::Applied, self.client.pending_chunks())
            }
        };
        Ok(ReceiveReport {
            outcome,
            pending_chunks: pending,
            version: self.client.scene_version(),
        })
    }

    /// Decodes and assembles one residency chunk.
    fn receive_residency(&mut self, body: &[u8]) -> Result<ReceiveReport, DriverError> {
        let frame = decode_residency_frame(body, &self.budget.residency_protocol())?;
        let ResidencyFrame::DeltaChunk(chunk) = frame else {
            return Err(DriverError::Malformed {
                what: "residency resync request on the downlink",
            });
        };
        let pending = self.client.pending_chunks();
        let requested = pending.saturating_add(1);
        if requested > self.budget.max_pending_chunks() {
            return Err(DriverError::Budget {
                kind: DriverBudgetKind::PendingChunks,
                limit: self.budget.max_pending_chunks(),
                requested,
            });
        }
        let assembly = self.client.residency_assembler.push(chunk)?;
        let (outcome, pending) = match assembly {
            ResidencyAssembly::NeedMore { .. } => {
                (ChunkOutcome::Pending, self.client.pending_chunks())
            }
            ResidencyAssembly::Duplicate { .. } => {
                (ChunkOutcome::Duplicate, self.client.pending_chunks())
            }
            ResidencyAssembly::Complete(delta) => {
                self.client.apply_residency(&delta)?;
                (ChunkOutcome::Applied, self.client.pending_chunks())
            }
        };
        Ok(ReceiveReport {
            outcome,
            pending_chunks: pending,
            version: self.client.residency_version(),
        })
    }

    /// Applies one retraction batch to the replica.
    fn receive_retraction(&mut self, body: &[u8]) -> Result<ReceiveReport, DriverError> {
        let batch = RetractionBatch::decode(body)?;
        self.client.forget(&batch)?;
        Ok(ReceiveReport {
            outcome: ChunkOutcome::Retracted,
            pending_chunks: self.client.pending_chunks(),
            version: self.client.scene_version(),
        })
    }

    /// Offers one tagged chunk to the data channel.
    fn send_data(&mut self, tick: u64, tag: u8, frame: &[u8]) -> usize {
        let mut datagram = Vec::with_capacity(frame.len().saturating_add(1));
        datagram.push(tag);
        datagram.extend_from_slice(frame);
        self.trace(b's', &datagram);
        self.data.send(tick, &datagram);
        datagram.len()
    }

    /// Offers one retraction batch to the reliable control channel.
    fn send_control(&mut self, tick: u64, payload: &[u8]) -> usize {
        let mut datagram = Vec::with_capacity(payload.len().saturating_add(1));
        datagram.push(FRAME_TAG_RETRACTION);
        datagram.extend_from_slice(payload);
        self.trace(b'c', &datagram);
        self.control.send(tick, &datagram);
        datagram.len()
    }

    /// Appends one datagram to the replay transcript.
    fn trace(&mut self, kind: u8, bytes: &[u8]) {
        self.transcript.push(kind);
        let len = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
        self.transcript.extend_from_slice(&len.to_le_bytes());
        self.transcript.extend_from_slice(bytes);
    }

    /// Builds the report of one tick.
    fn report(
        &self,
        tick: u64,
        outcome: TickOutcome,
        frames_sent: usize,
        retractions_sent: usize,
        bytes_sent: usize,
        packets_delivered: usize,
    ) -> TickReport {
        let (baseline_scene, baseline_residency) = match self.hub.connection(self.client.session())
        {
            Some(connection) => (
                connection.scene().version().get(),
                connection.residency().version().get(),
            ),
            None => (0, 0),
        };
        TickReport {
            tick,
            outcome,
            frames_sent,
            retractions_sent,
            bytes_sent,
            packets_delivered,
            client_scene_version: self.client.scene_version(),
            client_residency_version: self.client.residency_version(),
            baseline_scene_version: baseline_scene,
            baseline_residency_version: baseline_residency,
            converged: self.converged(),
        }
    }
}

/// Maps a planner budget rejection onto the driver dimension that owns it.
fn classify(error: ReplicationError) -> DriverError {
    match error {
        ReplicationError::BudgetExceeded {
            kind: ReplicationBudgetKind::Connections,
            limit,
            requested,
        } => DriverError::Budget {
            kind: DriverBudgetKind::Connections,
            limit,
            requested,
        },
        ReplicationError::BudgetExceeded {
            kind: ReplicationBudgetKind::TickBytes,
            limit,
            requested,
        } => DriverError::Budget {
            kind: DriverBudgetKind::TickBytes,
            limit,
            requested,
        },
        other => DriverError::Replication(other),
    }
}

#[cfg(test)]
#[path = "../text/unit/session_driver_tests.rs"]
mod session_driver_tests;
