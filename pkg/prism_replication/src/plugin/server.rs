//! The authority half of the app seam: apply inbound commands, broadcast deltas.

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::vec::Vec;
use std::sync::Mutex;

use prism_app::{App, First, Plugin};
use prism_ecs::resource::Resource;
use prism_ecs::system::ResMut;

use crate::delta::{Record, Schema};
use crate::event_log::{EventLogBackend, ReplayEventLog};
use crate::multiplex::{
    negotiate_protocol, ChannelMux, MuxSendError, MuxStats, NegotiatedProtocol, NetChannel,
    ProtocolError, QueueOutcome,
};
use crate::session::{ServerSession, SessionError};
use crate::transport::Transport;

use super::durable::{self, AuthorityJournal, PreparedCommit, RestoredAuthority};
use super::DurableRecoveryError;
use super::{
    decode_event, decode_rpc, decode_state, encode_accept, encode_delivery, encode_event,
    encode_reject, encode_rpc, encode_snapshot, encode_state, ConnectionState, EventEnvelope,
    ReplicationConfig, RpcEnvelope,
};

/// How the authority turns an inbound command into an authoritative change.
pub trait ServerStrategy: Send + Sync + 'static {
    /// The command type decoded from one inbound payload.
    type Command: Send + Sync + 'static;
    /// Decode one command from the bytes a client sent — the reliable channel has
    /// already reassembled the message, so this is the command's own wire format.
    /// Return `None` for an unknown or malformed command, which the authority
    /// ignores rather than applies.
    fn decode(&self, bytes: &[u8]) -> Option<Self::Command>;
    /// Apply a decoded command to the authoritative record.
    fn apply(&self, record: &mut Record, command: Self::Command);
}

/// Why a peer cannot switch from its record authority to external command
/// consumption.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExternalCommandModeError {
    /// Record journal durability does not cover an external ECS world/outbox.
    DurableJournalInstalled,
    /// The record authority has already advanced and cannot be handed off
    /// atomically to another state owner.
    RecordAuthorityAlreadyAdvanced,
}

/// The app-facing authority resource: a [`ServerSession`] plus its channel.
pub struct ServerReplication<S: ServerStrategy> {
    session: ServerSession,
    strategy: S,
    mux: ChannelMux<Box<dyn Transport>>,
    config: ReplicationConfig,
    connection: ConnectionState,
    next_rpc_id: Option<u64>,
    pending_commands: VecDeque<QueuedInboundCommand>,
    inbound_delivery_acks: VecDeque<(u64, u64)>,
    delivery_generation: Option<u64>,
    highest_delivery_sequence: u64,
    acknowledged_delivery_sequence: u64,
    next_inbound_command_id: Option<u64>,
    leased_inbound_command: Option<u64>,
    external_command_consumer: bool,
    journal: Option<Box<dyn AuthorityJournal>>,
    next_journal_sequence: u64,
    prepared: Option<PreparedCommit>,
    last_durable_error: Option<DurableRecoveryError>,
    #[cfg(feature = "determinism")]
    audit: super::FrameHashAudit,
    #[cfg(feature = "determinism")]
    last_audit_error: Option<super::FrameHashAuditError>,
    inbound_events: VecDeque<Vec<u8>>,
    inbound_inputs: VecDeque<Vec<u8>>,
    inbound_bulk: VecDeque<Vec<u8>>,
    newest_state: Option<Vec<u8>>,
    /// The first error from the most recent [`pump`](Self::pump), readable by the
    /// app; a rejected command must not panic the frame loop.
    last_error: Option<SessionError>,
    applied: u64,
    /// Commands that arrived but could not be decoded (a protocol/version
    /// mismatch). Counted so a silently dropped input is observable.
    rejected: u64,
    last_protocol_error: Option<ProtocolError>,
    last_send_error: Option<MuxSendError>,
}

struct QueuedInboundCommand {
    id: u64,
    payload: Vec<u8>,
}

impl<S: ServerStrategy> Resource for ServerReplication<S> {}

impl<S: ServerStrategy> ServerReplication<S> {
    /// Build authority from a full snapshot payload, a strategy, and a transport.
    ///
    /// # Errors
    /// [`SessionError`] for a malformed seed snapshot.
    pub fn new(
        schema: Schema,
        capacity: usize,
        snapshot: &[u8],
        strategy: S,
        transport: Box<dyn Transport>,
    ) -> Result<Self, SessionError> {
        Self::new_with_config(
            schema,
            capacity,
            snapshot,
            strategy,
            transport,
            ReplicationConfig::for_capacity(capacity),
        )
    }

    /// Build authority with explicit multiplexing and handshake limits.
    ///
    /// # Errors
    /// [`SessionError`] for a malformed seed snapshot, or
    /// [`SessionError::Transport`] if the MTU cannot fit the handshake.
    pub fn new_with_config(
        schema: Schema,
        capacity: usize,
        snapshot: &[u8],
        strategy: S,
        transport: Box<dyn Transport>,
        config: ReplicationConfig,
    ) -> Result<Self, SessionError> {
        super::require_secure_transport(transport.as_ref())?;
        let config = config.for_session(capacity);
        let mut mux = ChannelMux::new(transport, config.mux);
        // Accept is the largest fixed-size handshake envelope (seven bytes).
        mux.check_send(NetChannel::RpcReliable, 7)
            .map_err(SessionError::Transport)?;
        let connection = if config.protocol.rollback_window == 0 {
            ConnectionState::Rejected(ProtocolError::InvalidRollbackWindow { offered: 0 })
        } else {
            ConnectionState::Handshaking
        };
        if let ConnectionState::Rejected(error) = connection {
            mux.send(NetChannel::RpcReliable, &encode_reject(error))
                .map_err(SessionError::Transport)?;
        }
        Ok(Self {
            session: ServerSession::new(schema, capacity, snapshot)?,
            strategy,
            mux,
            config,
            connection,
            next_rpc_id: Some(0),
            pending_commands: VecDeque::new(),
            inbound_delivery_acks: VecDeque::new(),
            delivery_generation: None,
            highest_delivery_sequence: 0,
            acknowledged_delivery_sequence: 0,
            next_inbound_command_id: Some(0),
            leased_inbound_command: None,
            external_command_consumer: false,
            journal: None,
            next_journal_sequence: 1,
            prepared: None,
            last_durable_error: None,
            #[cfg(feature = "determinism")]
            audit: super::FrameHashAudit::new(capacity),
            #[cfg(feature = "determinism")]
            last_audit_error: None,
            inbound_events: VecDeque::new(),
            inbound_inputs: VecDeque::new(),
            inbound_bulk: VecDeque::new(),
            newest_state: None,
            last_error: None,
            applied: 0,
            rejected: 0,
            last_protocol_error: match connection {
                ConnectionState::Rejected(error) => Some(error),
                ConnectionState::Handshaking | ConnectionState::Established(_) => None,
            },
            last_send_error: None,
        })
    }

    /// Open an exclusive authority journal, replay it, and resume from its last
    /// durable revision. An empty journal receives the exact schema and seed.
    ///
    /// The backend must have one writer for its entire lifetime. Stable-storage
    /// guarantees are those of its `sync` implementation (memory providers are
    /// useful for testing but do not survive a process exit). A reconnecting
    /// client must be reseeded with [`Self::seed`] before submitting new input;
    /// transport queues and client command identities are not persisted.
    /// Exactly-once applies to retained journal sequences and local candidate
    /// retries, not resubmission of the same business command after reconnect.
    /// Strategy side effects outside the candidate record are not transactional.
    ///
    /// # Errors
    /// Invalid transport, seed/schema mismatch, corrupt or gapped journal, or a
    /// provider failure. No recovered authority is exposed before a sync barrier.
    pub fn new_durable<B>(
        schema: Schema,
        capacity: usize,
        snapshot: &[u8],
        strategy: S,
        transport: Box<dyn Transport>,
        log: ReplayEventLog<B>,
    ) -> Result<Self, DurableRecoveryError>
    where
        B: EventLogBackend + Send + Sync + 'static,
        B::Error: core::fmt::Debug,
    {
        Self::new_durable_with_config(
            schema,
            capacity,
            snapshot,
            strategy,
            transport,
            ReplicationConfig::for_capacity(capacity),
            log,
        )
    }

    /// [`Self::new_durable`] with explicit transport and handshake limits.
    /// Transport/seed validation precedes any journal writes.
    pub fn new_durable_with_config<B>(
        schema: Schema,
        capacity: usize,
        snapshot: &[u8],
        strategy: S,
        transport: Box<dyn Transport>,
        config: ReplicationConfig,
        log: ReplayEventLog<B>,
    ) -> Result<Self, DurableRecoveryError>
    where
        B: EventLogBackend + Send + Sync + 'static,
        B::Error: core::fmt::Debug,
    {
        let mut server = Self::new_with_config(
            schema.clone(),
            capacity,
            snapshot,
            strategy,
            transport,
            config,
        )?;
        server.install_journal(durable::restore(&schema, capacity, snapshot, log)?);
        Ok(server)
    }

    fn install_journal(&mut self, restored: RestoredAuthority) {
        self.session = restored.session;
        self.journal = Some(restored.journal);
        self.next_journal_sequence = restored.next_sequence;
    }

    /// In record-authority mode, tick the channel, decode + apply inbound commands,
    /// and broadcast framed deltas. Returns how many commands advanced authority
    /// this frame. After [`poll_inbound_commands`](Self::poll_inbound_commands)
    /// selects external mode, this only services transport and auxiliary lanes and
    /// returns zero. A rejected record-mode command is stored for
    /// [`take_last_error`](Self::take_last_error) and stops the drain rather than
    /// unwinding the frame loop.
    ///
    /// Authority is only advanced when its delta can actually be retained for
    /// delivery: if the outbound window is full the loop stops and leaves the rest
    /// of the commands queued in the channel (the peer's own send window applies
    /// backpressure), so a full window can never advance a revision the client is
    /// never told about. With a journal, the candidate is appended and synced
    /// before enqueue/publication; ambiguous I/O failures retain that exact
    /// candidate for idempotent retry, without re-running the strategy. A crash
    /// after sync but before enqueue recovers the candidate and requires client
    /// reseeding. A command that fails [`ServerStrategy::decode`] is counted
    /// in [`rejected`](Self::rejected) rather than applied.
    pub fn pump(&mut self) -> usize {
        self.last_error = None;
        if !self.poll_network() {
            return 0;
        }
        if self.external_command_consumer {
            #[cfg(feature = "determinism")]
            self.flush_frame_hashes();
            return 0;
        }

        let mut advanced = 0;
        while let Some(queued) = self.pending_commands.front() {
            let bytes = &queued.payload;
            if self.mux.is_backpressured(NetChannel::EventsReliable) {
                self.last_send_error =
                    Some(MuxSendError::Backpressured(NetChannel::EventsReliable));
                break;
            }
            if self.prepared.is_none() {
                let Some(command) = self.strategy.decode(bytes) else {
                    self.pending_commands.pop_front();
                    self.rejected = self.rejected.saturating_add(1);
                    continue;
                };
                let mut candidate = self.session.clone();
                let mut wire = Vec::new();
                let revision = match candidate
                    .advance(|record| self.strategy.apply(record, command), &mut wire)
                {
                    Ok(revision) => revision,
                    Err(error) => {
                        self.last_error = Some(error);
                        break;
                    }
                };
                self.prepared = Some(PreparedCommit {
                    session: candidate,
                    record: durable::delta_record(self.next_journal_sequence, revision, &wire),
                    journal_attempted: false,
                    synced: false,
                });
            }
            let prepared = self.prepared.as_mut().expect("prepared above");
            // Reject unrepresentable deltas before making them durable. Never
            // discard a transaction that may already have reached stable storage.
            if let Err(error) = self
                .mux
                .check_send(NetChannel::EventsReliable, prepared.record.payload.len())
            {
                self.last_send_error = Some(error);
                if matches!(error, MuxSendError::TooLarge { .. }) && !prepared.journal_attempted {
                    self.prepared = None;
                    self.pending_commands.pop_front();
                    self.rejected = self.rejected.saturating_add(1);
                    continue;
                }
                break;
            }
            if let Some(journal) = self.journal.as_mut()
                && !prepared.synced
            {
                prepared.journal_attempted = true;
                if let Err(error) = journal.commit(&prepared.record, &self.session) {
                    self.last_durable_error = Some(error);
                    break;
                }
                prepared.synced = true;
            }
            match self
                .mux
                .send(NetChannel::EventsReliable, &prepared.record.payload)
            {
                Ok(_) => {
                    let prepared = self.prepared.take().expect("queued prepared commit");
                    self.session = prepared.session;
                    self.next_journal_sequence += 1;
                    self.pending_commands.pop_front();
                    self.applied = self.applied.saturating_add(1);
                    advanced += 1;
                }
                Err(error) => {
                    self.last_send_error = Some(error);
                    break;
                }
            }
        }
        #[cfg(feature = "determinism")]
        self.flush_frame_hashes();
        advanced
    }

    /// Poll this connection and move it into externally managed command mode.
    /// Commands remain queued until their lease is acknowledged; a released
    /// lease becomes available again without changing FIFO order.
    /// `pump` continues servicing transport and auxiliary lanes but never applies
    /// these commands to the per-peer `Record`. This mode is one-way for the
    /// lifetime of the connection so an application cannot accidentally split
    /// authority between the ECS world and the record strategy.
    pub fn poll_inbound_commands(&mut self) -> Result<usize, ExternalCommandModeError> {
        self.validate_external_command_mode()?;
        self.select_external_command_mode()?;
        Ok(self.poll_external_commands())
    }

    pub(crate) fn select_external_command_mode(&mut self) -> Result<(), ExternalCommandModeError> {
        self.validate_external_command_mode()?;
        self.external_command_consumer = true;
        Ok(())
    }

    pub(crate) fn poll_external_commands(&mut self) -> usize {
        self.last_error = None;
        if self.poll_network() {
            self.pending_commands.len()
        } else {
            0
        }
    }

    pub(crate) fn validate_external_command_mode(&self) -> Result<(), ExternalCommandModeError> {
        if self.journal.is_some() {
            return Err(ExternalCommandModeError::DurableJournalInstalled);
        }
        if !self.external_command_consumer && (self.applied != 0 || self.prepared.is_some()) {
            return Err(ExternalCommandModeError::RecordAuthorityAlreadyAdvanced);
        }
        Ok(())
    }

    /// Lease the oldest decoded RPC payload without removing it from the
    /// reliable command queue. At most one command per connection may be
    /// leased; the next command remains blocked until the lease is acknowledged
    /// or released.
    pub fn lease_inbound_command(&mut self) -> Option<(u64, Vec<u8>)> {
        if !self.external_command_consumer || self.leased_inbound_command.is_some() {
            return None;
        }
        let command = self.pending_commands.front()?;
        self.leased_inbound_command = Some(command.id);
        Some((command.id, command.payload.clone()))
    }

    /// Remove a previously leased head command after its consumer commits it.
    pub fn acknowledge_inbound_command(&mut self, command_id: u64) -> bool {
        if self.leased_inbound_command != Some(command_id)
            || self.pending_commands.front().map(|command| command.id) != Some(command_id)
        {
            return false;
        }
        self.pending_commands.pop_front();
        self.leased_inbound_command = None;
        true
    }

    /// Return a lease to the queue without consuming its reliable command.
    pub fn release_inbound_command(&mut self, command_id: u64) -> bool {
        if self.leased_inbound_command != Some(command_id)
            || self.pending_commands.front().map(|command| command.id) != Some(command_id)
        {
            return false;
        }
        self.leased_inbound_command = None;
        true
    }

    fn poll_network(&mut self) -> bool {
        self.mux.tick();
        if self.mux.security_state() == crate::transport::TransportSecurity::Rejected
            || self.mux.take_security_error().is_some()
        {
            self.reject(ProtocolError::SecurityFailure, false);
            return false;
        }
        if matches!(self.connection, ConnectionState::Rejected(_)) {
            return false;
        }
        self.drain_control();
        if !matches!(self.connection, ConnectionState::Established(_)) {
            return false;
        }
        self.drain_auxiliary_channels();
        if !matches!(self.connection, ConnectionState::Established(_)) {
            return false;
        }
        true
    }

    fn drain_control(&mut self) {
        while self.pending_commands.len() + self.inbound_delivery_acks.len()
            < self.config.mux.reliable_queue.max(1)
        {
            let Some(bytes) = self.mux.recv(NetChannel::RpcReliable) else {
                break;
            };
            let envelope = match decode_rpc(&bytes) {
                Ok(envelope) => envelope,
                Err(error) => {
                    self.reject(error, true);
                    break;
                }
            };
            match envelope {
                RpcEnvelope::Hello(remote) => {
                    if !matches!(self.connection, ConnectionState::Handshaking) {
                        self.reject(ProtocolError::UnexpectedHandshake, true);
                        break;
                    }
                    match negotiate_protocol(self.config.protocol, remote) {
                        Ok(negotiated) => {
                            let accept = encode_accept(negotiated);
                            match self.mux.send(NetChannel::RpcReliable, &accept) {
                                Ok(_) => {
                                    self.connection = ConnectionState::Established(negotiated);
                                }
                                Err(error) => {
                                    self.last_send_error = Some(error);
                                    break;
                                }
                            }
                        }
                        Err(error) => {
                            self.reject(error, true);
                            break;
                        }
                    }
                }
                RpcEnvelope::Payload(payload) => {
                    if !matches!(self.connection, ConnectionState::Established(_)) {
                        self.reject(
                            ProtocolError::TrafficBeforeHandshake {
                                channel: NetChannel::RpcReliable,
                            },
                            true,
                        );
                        break;
                    }
                    let Some(id) = self.next_inbound_command_id else {
                        self.reject(ProtocolError::CommandIdentityExhausted, true);
                        break;
                    };
                    self.next_inbound_command_id = id.checked_add(1);
                    self.pending_commands.push_back(QueuedInboundCommand {
                        id,
                        payload: payload.to_vec(),
                    });
                }
                RpcEnvelope::DeliveryAck {
                    generation,
                    sequence,
                } => {
                    if !matches!(self.connection, ConnectionState::Established(_)) {
                        self.reject(
                            ProtocolError::TrafficBeforeHandshake {
                                channel: NetChannel::RpcReliable,
                            },
                            true,
                        );
                        break;
                    }
                    if self.delivery_generation != Some(generation)
                        || sequence > self.highest_delivery_sequence
                        || sequence < self.acknowledged_delivery_sequence
                    {
                        self.reject(
                            ProtocolError::MalformedMessage {
                                channel: NetChannel::RpcReliable,
                            },
                            true,
                        );
                        break;
                    }
                    self.acknowledged_delivery_sequence = sequence;
                    self.inbound_delivery_acks.push_back((generation, sequence));
                }
                RpcEnvelope::Accept(_) | RpcEnvelope::Reject(_) => {
                    self.reject(ProtocolError::UnexpectedHandshake, true);
                    break;
                }
            }
        }
    }

    fn drain_auxiliary_channels(&mut self) {
        while self.inbound_events.len() < self.config.mux.reliable_queue.max(1) {
            let Some(bytes) = self.mux.recv(NetChannel::EventsReliable) else {
                break;
            };
            match decode_event(&bytes) {
                Ok(EventEnvelope::Payload(event)) => {
                    self.inbound_events.push_back(event.to_vec());
                }
                #[cfg(feature = "determinism")]
                Ok(EventEnvelope::FrameHash(update)) => {
                    if let Err(error) = self.audit.receive(update) {
                        self.last_audit_error.get_or_insert(error);
                    }
                }
                Ok(
                    EventEnvelope::Delta(_)
                    | EventEnvelope::Snapshot(_)
                    | EventEnvelope::Delivery { .. },
                ) => {
                    self.reject(
                        ProtocolError::MalformedMessage {
                            channel: NetChannel::EventsReliable,
                        },
                        true,
                    );
                    break;
                }
                Err(error) => {
                    self.reject(error, true);
                    break;
                }
            }
        }
        if !matches!(self.connection, ConnectionState::Established(_)) {
            return;
        }
        while let Some(bytes) = self.mux.recv(NetChannel::StateUnreliable) {
            match decode_state(&bytes) {
                Ok(state) => self.newest_state = Some(state.to_vec()),
                Err(error) => {
                    self.reject(error, true);
                    break;
                }
            }
        }
        while self.inbound_inputs.len() < self.config.mux.input_queue.max(1) {
            let Some(input) = self.mux.recv(NetChannel::InputUnreliable) else {
                break;
            };
            self.inbound_inputs.push_back(input);
        }
        while self.inbound_bulk.len() < self.config.mux.reliable_queue.max(1) {
            let Some(bulk) = self.mux.recv(NetChannel::BulkReliable) else {
                break;
            };
            self.inbound_bulk.push_back(bulk);
        }
    }

    fn reject(&mut self, error: ProtocolError, notify_peer: bool) {
        if notify_peer {
            let rejection = encode_reject(error);
            if let Err(send_error) = self.mux.send(NetChannel::RpcReliable, &rejection) {
                self.last_send_error = Some(send_error);
            }
        }
        self.connection = ConnectionState::Rejected(error);
        self.last_protocol_error = Some(error);
    }

    /// Send the framed full snapshot to the peer — the seed a joining or
    /// resyncing client applies before any delta. Returns the seeded revision, or
    /// `Ok(None)` on backpressure, MTU overflow or connection rejection; use
    /// [`take_send_error`](Self::take_send_error) to distinguish these cases.
    /// Snapshots share the event lane with deltas to preserve their order.
    ///
    /// The frame is a full **snapshot**, not a delta, so the client must apply it
    /// with [`ClientSession::reseed`](crate::session::ClientSession::reseed) rather
    /// than [`receive`](crate::session::ClientSession::receive).
    ///
    /// # Errors
    /// [`SessionError::NoBaseline`] before any authority exists, or a store error.
    pub fn seed(&mut self) -> Result<Option<u32>, SessionError> {
        if matches!(self.connection, ConnectionState::Rejected(_)) {
            self.last_send_error = Some(MuxSendError::ConnectionNotEstablished);
            return Ok(None);
        }
        let mut wire = Vec::new();
        let revision = self.session.snapshot_frame(&mut wire)?;
        let snapshot = encode_snapshot(&wire);
        match self.mux.send(NetChannel::EventsReliable, &snapshot) {
            Ok(_) => Ok(Some(revision)),
            Err(error) => {
                self.last_send_error = Some(error);
                Ok(None)
            }
        }
    }

    /// Take the error the last [`pump`](Self::pump) stopped on, clearing it.
    pub fn take_last_error(&mut self) -> Option<SessionError> {
        self.last_error.take()
    }

    /// Take the most recent append/replay/sync failure. The pending command and
    /// candidate remain intact; a later pump retries the identical journal key.
    pub fn take_durable_error(&mut self) -> Option<DurableRecoveryError> {
        self.last_durable_error.take()
    }

    /// Next sequence after the last published authority journal record. `None`
    /// means this server has no journal. A failed in-flight transaction may have
    /// appended this sequence but is not published until sync and enqueue succeed.
    #[must_use]
    pub fn journal_cursor(&self) -> Option<crate::event_log::EventLogCursor> {
        self.journal
            .as_ref()
            .map(|_| crate::event_log::EventLogCursor::new(self.next_journal_sequence))
    }

    /// Take the most recent handshake or envelope failure.
    pub fn take_protocol_error(&mut self) -> Option<ProtocolError> {
        self.last_protocol_error.take()
    }

    /// Take the most recent explicit send refusal.
    pub fn take_send_error(&mut self) -> Option<MuxSendError> {
        self.last_send_error.take()
    }

    /// Queue a reliable authoritative event independently of RPC traffic.
    pub fn send_event(&mut self, bytes: &[u8]) -> Result<QueueOutcome, MuxSendError> {
        self.require_established()?;
        let event = encode_event(bytes);
        let result = self.mux.send(NetChannel::EventsReliable, &event);
        self.record_send(result)
    }

    /// Queue one reliable application-delivery event. The receiving
    /// application must acknowledge only after applying the payload.
    pub fn send_delivery(
        &mut self,
        generation: u64,
        sequence: u64,
        bytes: &[u8],
    ) -> Result<QueueOutcome, MuxSendError> {
        self.require_established()?;
        if generation == 0 || sequence == 0 {
            return Err(MuxSendError::InvalidDeliveryIdentity);
        }
        if self
            .delivery_generation
            .is_some_and(|current| current != generation)
            || self
                .highest_delivery_sequence
                .checked_add(1)
                .is_none_or(|expected| expected != sequence)
        {
            return Err(MuxSendError::InvalidDeliveryIdentity);
        }
        let event = encode_delivery(generation, sequence, bytes);
        let result = self.mux.send(NetChannel::EventsReliable, &event);
        let outcome = self.record_send(result)?;
        self.delivery_generation = Some(generation);
        self.highest_delivery_sequence = sequence;
        Ok(outcome)
    }

    /// Restore the application-delivery cursor for a resumed durable peer
    /// before sending or pumping application traffic. The authority must
    /// restore its matching outbox and generation from the same checkpoint.
    pub fn restore_delivery_cursor(&mut self, generation: u64, acknowledged_sequence: u64) -> bool {
        if generation == 0
            || self.delivery_generation.is_some()
            || self.highest_delivery_sequence != 0
            || !self.inbound_delivery_acks.is_empty()
        {
            return false;
        }
        self.delivery_generation = Some(generation);
        self.highest_delivery_sequence = acknowledged_sequence;
        self.acknowledged_delivery_sequence = acknowledged_sequence;
        true
    }

    /// Take the next client application-level cumulative delivery ACK.
    pub fn recv_delivery_ack(&mut self) -> Option<(u64, u64)> {
        self.inbound_delivery_acks.pop_front()
    }

    /// Retained ECS hashes received from this client. A record-only server has
    /// no ECS World to hash: supply its actual history via `sync_frame_hashes`.
    #[cfg(feature = "determinism")]
    #[must_use]
    pub fn frame_hash_audit(&self) -> &super::FrameHashAudit {
        &self.audit
    }

    /// Publish authoritative ECS pre-input snapshot hashes, never a hash of the
    /// record proxy. Call after capture/replay; `pump` retries queued sends.
    /// Hash coverage requires registered semantic glue on both peers.
    #[cfg(feature = "determinism")]
    pub fn sync_frame_hashes(
        &mut self,
        history: &prism_app::SnapshotHistory,
        from: u64,
    ) -> Result<(), super::FrameHashAuditError> {
        self.audit.sync_history(history, from)
    }

    /// First unconsumed expired/outside-window/conflicting audit packet error.
    #[cfg(feature = "determinism")]
    pub fn take_audit_error(&mut self) -> Option<super::FrameHashAuditError> {
        self.last_audit_error.take()
    }

    /// Queue an explicit connection-sequenced hash envelope. Prefer
    /// `sync_frame_hashes` for the retained/coalesced capture path.
    /// Do not mix caller-assigned sequences with `sync_frame_hashes` on the same
    /// connection: the automatic audit owns its own sequence namespace.
    #[cfg(feature = "determinism")]
    pub fn send_frame_hash(
        &mut self,
        update: super::FrameHashUpdate,
    ) -> Result<QueueOutcome, MuxSendError> {
        self.require_established()?;
        let bytes = super::encode_frame_hash(update);
        let result = self.mux.send(NetChannel::EventsReliable, &bytes);
        self.record_send(result)
    }

    /// Retry retained hashes without losing updates to transport backpressure.
    #[cfg(feature = "determinism")]
    pub fn flush_frame_hashes(&mut self) {
        if self.negotiated().is_none() {
            return;
        }
        while let Some(update) = self.audit.next_pending() {
            match self.send_frame_hash(update) {
                Ok(_) => self.audit.sent(update),
                Err(_) => break,
            }
        }
    }

    /// Queue a reliable RPC response/control payload.
    pub fn send_rpc(&mut self, bytes: &[u8]) -> Result<u64, MuxSendError> {
        self.require_established()?;
        let Some(id) = self.next_rpc_id else {
            self.last_send_error = Some(MuxSendError::RpcIdentityExhausted);
            return Err(MuxSendError::RpcIdentityExhausted);
        };
        let rpc = encode_rpc(bytes);
        let result = self.mux.send(NetChannel::RpcReliable, &rpc);
        self.record_send(result)?;
        self.next_rpc_id = id.checked_add(1);
        Ok(id)
    }

    /// Queue newest-wins transient state for the client.
    pub fn send_state(&mut self, bytes: &[u8]) -> Result<QueueOutcome, MuxSendError> {
        self.require_established()?;
        let state = encode_state(bytes);
        let result = self.mux.send(NetChannel::StateUnreliable, &state);
        self.record_send(result)
    }

    /// Queue one latency-sensitive input on the bounded unreliable input lane.
    /// Older unsent inputs may be discarded when the lane is full. Requires an
    /// established connection.
    pub fn send_input(&mut self, bytes: &[u8]) -> Result<QueueOutcome, MuxSendError> {
        self.require_established()?;
        let result = self.mux.send(NetChannel::InputUnreliable, bytes);
        self.record_send(result)
    }

    /// Queue one reliable, ordered bulk payload. The bounded reliable queue
    /// applies explicit backpressure and retransmits until acknowledged.
    /// Requires an established connection.
    pub fn send_bulk(&mut self, bytes: &[u8]) -> Result<QueueOutcome, MuxSendError> {
        self.require_established()?;
        let result = self.mux.send(NetChannel::BulkReliable, bytes);
        self.record_send(result)
    }

    /// Take one client event/proposal.
    pub fn recv_event(&mut self) -> Option<Vec<u8>> {
        self.inbound_events.pop_front()
    }

    /// Take the newest client state/input-side payload.
    pub fn recv_state(&mut self) -> Option<Vec<u8>> {
        self.newest_state.take()
    }

    /// Take the oldest received input still retained by the bounded input lane.
    pub fn recv_input(&mut self) -> Option<Vec<u8>> {
        self.inbound_inputs.pop_front()
    }

    /// Take the next received reliable bulk payload.
    pub fn recv_bulk(&mut self) -> Option<Vec<u8>> {
        self.inbound_bulk.pop_front()
    }

    /// The current authoritative revision.
    #[must_use]
    pub fn revision(&self) -> Option<u32> {
        self.session.revision()
    }

    /// The current authoritative record.
    #[must_use]
    pub fn record(&self) -> Option<&Record> {
        self.session.record()
    }

    /// How many commands have advanced authority since construction.
    #[must_use]
    pub fn applied(&self) -> u64 {
        self.applied
    }

    /// How many inbound commands could not be decoded (a protocol mismatch).
    #[must_use]
    pub fn rejected(&self) -> u64 {
        self.rejected
    }

    /// Whether the outbound send window is full.
    #[must_use]
    pub fn is_full(&self) -> bool {
        matches!(self.connection, ConnectionState::Rejected(_))
            || self.mux.is_backpressured(NetChannel::EventsReliable)
    }

    /// How many event-lane messages (snapshots, deltas and application events)
    /// are pending or unacknowledged.
    #[must_use]
    pub fn unacked(&self) -> usize {
        self.mux.queued(NetChannel::EventsReliable)
    }

    /// Current handshake state.
    #[must_use]
    pub fn connection_state(&self) -> ConnectionState {
        self.connection
    }

    /// Agreed protocol and rollback window, once connected.
    #[must_use]
    pub fn negotiated(&self) -> Option<NegotiatedProtocol> {
        self.connection.negotiated()
    }

    /// Per-connection multiplexing and congestion counters.
    #[must_use]
    pub fn transport_stats(&self) -> MuxStats {
        self.mux.stats()
    }

    fn require_established(&mut self) -> Result<(), MuxSendError> {
        if self.negotiated().is_some() {
            Ok(())
        } else {
            self.last_send_error = Some(MuxSendError::ConnectionNotEstablished);
            Err(MuxSendError::ConnectionNotEstablished)
        }
    }

    fn record_send<T>(&mut self, result: Result<T, MuxSendError>) -> Result<T, MuxSendError> {
        if let Err(error) = &result {
            self.last_send_error = Some(*error);
        }
        result
    }
}

/// A `prism_app` plugin that installs a [`ServerReplication`] resource and pumps
/// it every frame.
pub struct ReplicationServerPlugin<S: ServerStrategy> {
    schema: Schema,
    capacity: usize,
    snapshot: Vec<u8>,
    /// Taken by [`Plugin::build`]; `Plugin::is_unique` guarantees one build.
    strategy: Mutex<Option<S>>,
    transport: Mutex<Option<Box<dyn Transport>>>,
    config: ReplicationConfig,
    restored: Mutex<Option<RestoredAuthority>>,
}

impl<S: ServerStrategy> ReplicationServerPlugin<S> {
    /// A plugin that seeds authority from `snapshot` and drives it over
    /// `transport` (the caller keeps the peer endpoint).
    #[must_use]
    pub fn new(
        schema: Schema,
        capacity: usize,
        snapshot: Vec<u8>,
        strategy: S,
        transport: Box<dyn Transport>,
    ) -> Self {
        Self {
            schema,
            capacity,
            snapshot,
            strategy: Mutex::new(Some(strategy)),
            transport: Mutex::new(Some(transport)),
            config: ReplicationConfig::for_capacity(capacity),
            restored: Mutex::new(None),
        }
    }

    /// Override multiplexing and handshake limits.
    #[must_use]
    pub fn with_config(mut self, config: ReplicationConfig) -> Self {
        self.config = config;
        self
    }

    /// Recover an exclusive journal before installing the plugin. Errors are
    /// returned to the caller, not deferred to the app's infallible build hook.
    /// Uses the same durability and reconnect contract as
    /// [`ServerReplication::new_durable`]. Configure a journal only once.
    pub fn with_event_log<B>(self, log: ReplayEventLog<B>) -> Result<Self, DurableRecoveryError>
    where
        B: EventLogBackend + Send + Sync + 'static,
        B::Error: core::fmt::Debug,
    {
        let mut restored = self
            .restored
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if restored.is_some() {
            return Err(DurableRecoveryError::InvalidJournal(
                "journal already configured",
            ));
        }
        *restored = Some(durable::restore(
            &self.schema,
            self.capacity,
            &self.snapshot,
            log,
        )?);
        drop(restored);
        Ok(self)
    }
}

impl<S: ServerStrategy> Plugin for ReplicationServerPlugin<S> {
    fn build(&self, app: &mut App) {
        let strategy = self
            .strategy
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
            .expect("ReplicationServerPlugin::build ran twice");
        let transport = self
            .transport
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
            .expect("ReplicationServerPlugin::build ran twice");
        let mut server = ServerReplication::<S>::new_with_config(
            self.schema.clone(),
            self.capacity,
            &self.snapshot,
            strategy,
            transport,
            self.config,
        )
        .expect("authority seed snapshot is malformed");
        if let Some(restored) = self
            .restored
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        {
            server.install_journal(restored);
        }
        app.insert_resource(server);
        app.add_systems(First, pump_server::<S>);
    }
}

/// The per-frame system: apply inbound commands and broadcast authority's deltas.
fn pump_server<S: ServerStrategy>(mut server: ResMut<ServerReplication<S>>) {
    server.pump();
}

#[cfg(test)]
#[path = "durable_tests.rs"]
mod durable_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::delta::{encode_snapshot, FieldKind, FieldValue};
    use crate::plugin::{Replication, ReplicationPlugin, ReplicationStrategy};
    use crate::transport::memory::InMemoryTransport;
    use alloc::vec;

    fn schema() -> Schema {
        Schema::new(vec![FieldKind::Int { bits: 12 }])
    }

    fn snapshot_at(revision: u32, value: i64) -> Vec<u8> {
        let mut bytes = Vec::new();
        encode_snapshot(
            &schema(),
            revision,
            &Record::new(vec![FieldValue::Int(value)]),
            &mut bytes,
        )
        .unwrap();
        bytes
    }

    pub(crate) fn int(record: &Record) -> i64 {
        let FieldValue::Int(value) = record.value(0).expect("one field") else {
            panic!("field 0 is an int");
        };
        value
    }

    /// Authority's command wire format is one little-endian `i64` addend.
    struct AddAuthority;
    impl ServerStrategy for AddAuthority {
        type Command = i64;
        fn decode(&self, bytes: &[u8]) -> Option<i64> {
            <[u8; 8]>::try_from(bytes).ok().map(i64::from_le_bytes)
        }
        fn apply(&self, record: &mut Record, command: i64) {
            record.set(0, FieldValue::Int(int(record).saturating_add(command)));
        }
    }

    /// The client's prediction mirrors the authority's apply.
    struct AddClient;
    impl ReplicationStrategy for AddClient {
        type Input = i64;
        fn simulate(&self, record: &mut Record, input: &i64) {
            record.set(0, FieldValue::Int(int(record).saturating_add(*input)));
        }
        fn encode(&self, input: &i64) -> Vec<u8> {
            input.to_le_bytes().to_vec()
        }
    }

    fn drive(client: &mut Replication<AddClient>, server: &mut ServerReplication<AddAuthority>) {
        for _ in 0..8 {
            client.pump();
            server.pump();
        }
    }

    fn memory_pair(
        client_config: ReplicationConfig,
        server_config: ReplicationConfig,
    ) -> (Replication<AddClient>, ServerReplication<AddAuthority>) {
        let (a, b) = InMemoryTransport::pair_secure();
        (
            Replication::new_with_config(
                schema(),
                8,
                &snapshot_at(0, 0),
                AddClient,
                Box::new(a),
                client_config,
            )
            .unwrap(),
            ServerReplication::new_with_config(
                schema(),
                8,
                &snapshot_at(0, 0),
                AddAuthority,
                Box::new(b),
                server_config,
            )
            .unwrap(),
        )
    }

    #[test]
    fn external_command_mode_refuses_handoff_after_record_authority_advances() {
        let (mut client, mut server) = memory_pair(
            ReplicationConfig::for_capacity(8),
            ReplicationConfig::for_capacity(8),
        );
        drive(&mut client, &mut server);
        client.try_send_rpc(&5i64.to_le_bytes()).unwrap();
        for _ in 0..8 {
            client.pump();
            server.pump();
        }
        assert_eq!(server.applied(), 1);
        assert_eq!(
            server.poll_inbound_commands(),
            Err(ExternalCommandModeError::RecordAuthorityAlreadyAdvanced)
        );
    }

    #[test]
    fn external_commands_require_lease_ack_or_release() {
        let (mut client, mut server) = memory_pair(
            ReplicationConfig::for_capacity(8),
            ReplicationConfig::for_capacity(8),
        );
        drive(&mut client, &mut server);
        assert_eq!(server.poll_inbound_commands(), Ok(0));
        client.try_send_rpc(b"first").unwrap();
        client.try_send_rpc(b"second").unwrap();

        let mut first = None;
        for _ in 0..16 {
            client.pump();
            server.poll_inbound_commands().unwrap();
            first = server.lease_inbound_command();
            if first.is_some() {
                break;
            }
        }
        let (first_id, first_payload) = first.expect("first command should arrive");
        assert_eq!(first_payload, b"first");
        assert!(server.lease_inbound_command().is_none());
        assert!(server.release_inbound_command(first_id));
        let (retry_id, retry_payload) = server.lease_inbound_command().unwrap();
        assert_eq!(retry_id, first_id);
        assert_eq!(retry_payload, b"first");
        assert!(server.acknowledge_inbound_command(retry_id));

        let (second_id, second_payload) = server.lease_inbound_command().unwrap();
        assert_eq!(second_payload, b"second");
        assert!(server.acknowledge_inbound_command(second_id));
        assert!(server.lease_inbound_command().is_none());
    }

    #[test]
    fn server_rpc_identity_exhaustion_does_not_queue_response() {
        let (mut client, mut server) = memory_pair(
            ReplicationConfig::for_capacity(8),
            ReplicationConfig::for_capacity(8),
        );
        drive(&mut client, &mut server);
        server.next_rpc_id = None;
        let queued_before = server.mux.queued(NetChannel::RpcReliable);
        assert_eq!(
            server.send_rpc(b"no id"),
            Err(MuxSendError::RpcIdentityExhausted)
        );
        assert_eq!(server.mux.queued(NetChannel::RpcReliable), queued_before);
    }

    #[test]
    fn inbound_command_identity_exhaustion_rejects_instead_of_reusing_ids() {
        let (mut client, mut server) = memory_pair(
            ReplicationConfig::for_capacity(8),
            ReplicationConfig::for_capacity(8),
        );
        drive(&mut client, &mut server);
        assert_eq!(server.poll_inbound_commands(), Ok(0));
        server.next_inbound_command_id = Some(u64::MAX);
        client.try_send_rpc(b"last unique id").unwrap();
        for _ in 0..16 {
            client.pump();
            server.poll_inbound_commands().unwrap();
            if server.last_protocol_error == Some(ProtocolError::CommandIdentityExhausted) {
                break;
            }
        }
        assert_eq!(server.pending_commands.len(), 1);
        assert_eq!(server.pending_commands.front().unwrap().id, u64::MAX);
        assert_eq!(server.next_inbound_command_id, None);
        client.try_send_rpc(b"must not alias").unwrap();
        for _ in 0..16 {
            client.pump();
            server.poll_inbound_commands().unwrap();
        }
        assert_eq!(server.pending_commands.len(), 1);
        assert_eq!(server.pending_commands.front().unwrap().id, u64::MAX);
        assert!(matches!(
            server.connection,
            ConnectionState::Rejected(ProtocolError::CommandIdentityExhausted)
        ));
    }

    /// Exercise the actual app scheduling seam, with the same assertions for
    /// memory and real sockets. Polls are bounded even if delivery fails.
    fn exercise_plugins(
        client_end: Box<dyn Transport>,
        server_end: Box<dyn Transport>,
        wait: bool,
    ) {
        let mut client_app = App::new();
        client_app.add_plugins(ReplicationPlugin::new(
            schema(),
            8,
            snapshot_at(0, 0),
            AddClient,
            client_end,
        ));
        let mut server_app = App::new();
        server_app.add_plugins(ReplicationServerPlugin::new(
            schema(),
            8,
            snapshot_at(0, 0),
            AddAuthority,
            server_end,
        ));
        for _ in 0..1_000 {
            client_app.update();
            server_app.update();
            if client_app
                .world()
                .resource::<Replication<AddClient>>()
                .negotiated()
                .is_some()
            {
                break;
            }
            if wait {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        assert_eq!(
            client_app
                .world()
                .resource::<Replication<AddClient>>()
                .negotiated(),
            server_app
                .world()
                .resource::<ServerReplication<AddAuthority>>()
                .negotiated()
        );
        assert!(client_app
            .world()
            .resource::<Replication<AddClient>>()
            .negotiated()
            .is_some());
        {
            let client = client_app
                .world_mut()
                .resource_mut::<Replication<AddClient>>();
            assert_eq!(client.predict_and_send(3).unwrap(), Some(0));
            client.send_event(b"client event").unwrap();
            client.send_state(b"client old").unwrap();
            assert_eq!(
                client.send_state(b"client state"),
                Ok(QueueOutcome::ReplacedOlder)
            );
        }
        {
            let server = server_app
                .world_mut()
                .resource_mut::<ServerReplication<AddAuthority>>();
            server.send_rpc(b"server rpc").unwrap();
            server.send_event(b"server event").unwrap();
            server.send_state(b"server old").unwrap();
            assert_eq!(
                server.send_state(b"server state"),
                Ok(QueueOutcome::ReplacedOlder)
            );
        }
        let (mut ce, mut cr, mut cs, mut se, mut ss) = (None, None, None, None, None);
        for _ in 0..1_000 {
            client_app.update();
            server_app.update();
            let client = client_app
                .world_mut()
                .resource_mut::<Replication<AddClient>>();
            ce = ce.or_else(|| client.recv_event());
            cr = cr.or_else(|| client.recv_rpc());
            cs = cs.or_else(|| client.recv_state());
            let acked = client.acked();
            assert_eq!(client.take_last_error(), None);
            assert_eq!(client.take_protocol_error(), None);
            let server = server_app
                .world_mut()
                .resource_mut::<ServerReplication<AddAuthority>>();
            se = se.or_else(|| server.recv_event());
            ss = ss.or_else(|| server.recv_state());
            assert_eq!(server.take_last_error(), None);
            assert_eq!(server.take_protocol_error(), None);
            if acked == 1
                && ce.is_some()
                && cr.is_some()
                && cs.is_some()
                && se.is_some()
                && ss.is_some()
            {
                break;
            }
            if wait {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        assert_eq!(ce, Some(b"server event".to_vec()));
        assert_eq!(cr, Some(b"server rpc".to_vec()));
        assert_eq!(cs, Some(b"server state".to_vec()));
        assert_eq!(se, Some(b"client event".to_vec()));
        assert_eq!(ss, Some(b"client state".to_vec()));
        let client = client_app.world().resource::<Replication<AddClient>>();
        let server = server_app
            .world()
            .resource::<ServerReplication<AddAuthority>>();
        assert_eq!(client.acked(), 1);
        assert_eq!(client.predicted(), 1);
        assert_eq!(int(client.state().unwrap()), 3);
        assert_eq!(server.applied(), 1);
        assert_eq!(server.revision(), Some(1));
    }

    #[test]
    fn memory_plugins_exchange_events_rpcs_state_and_prediction() {
        let (a, b) = InMemoryTransport::pair_secure();
        exercise_plugins(Box::new(a), Box::new(b), false);
    }

    #[test]
    fn plugins_deliver_input_and_bulk_channels_without_protocol_rejection() {
        let (mut client, mut server) = memory_pair(
            ReplicationConfig::for_capacity(8),
            ReplicationConfig::for_capacity(8),
        );
        drive(&mut client, &mut server);

        assert_eq!(client.send_input(b"client input"), Ok(QueueOutcome::Queued));
        assert_eq!(client.send_bulk(b"client bulk"), Ok(QueueOutcome::Queued));
        assert_eq!(server.send_input(b"server input"), Ok(QueueOutcome::Queued));
        assert_eq!(server.send_bulk(b"server bulk"), Ok(QueueOutcome::Queued));

        for _ in 0..16 {
            client.pump();
            server.pump();
        }

        assert_eq!(server.recv_input(), Some(b"client input".to_vec()));
        assert_eq!(server.recv_bulk(), Some(b"client bulk".to_vec()));
        assert_eq!(client.recv_input(), Some(b"server input".to_vec()));
        assert_eq!(client.recv_bulk(), Some(b"server bulk".to_vec()));
        assert_eq!(client.take_protocol_error(), None);
        assert_eq!(server.take_protocol_error(), None);
    }

    #[test]
    fn loopback_udp_plugins_exchange_events_rpcs_state_and_prediction() {
        fn bind() -> Option<crate::udp::UdpTransport> {
            match crate::udp::UdpTransport::bind("127.0.0.1:0") {
                Ok(socket) => Some(socket),
                Err(error) => {
                    assert!(
                        std::env::var_os("PRISM_REQUIRE_NET").is_none(),
                        "required UDP bind failed: {error}"
                    );
                    None
                }
            }
        }
        let Some(mut a) = bind() else {
            return;
        };
        let Some(mut b) = bind() else {
            return;
        };
        a.connect_to(b.local_addr().unwrap()).unwrap();
        b.connect_to(a.local_addr().unwrap()).unwrap();
        let a = crate::security::SecureTransport::new_client(
            a,
            crate::security::test_support::Provider::new(0x31, 1),
        )
        .unwrap();
        let b = crate::security::SecureTransport::new_server(
            b,
            crate::security::test_support::Provider::new(0x31, 9),
        );
        exercise_plugins(Box::new(a), Box::new(b), true);
    }

    #[test]
    fn incompatible_versions_are_rejected_on_both_endpoints() {
        let mut client_config = ReplicationConfig::for_capacity(8);
        client_config.protocol.version += 1;
        let server_config = ReplicationConfig::for_capacity(8);
        let (mut client, mut server) = memory_pair(client_config, server_config);
        client.send(&3i64.to_le_bytes()).unwrap();
        drive(&mut client, &mut server);
        assert_eq!(
            client.connection_state(),
            ConnectionState::Rejected(ProtocolError::VersionMismatch {
                local: client_config.protocol.version,
                remote: server_config.protocol.version
            })
        );
        assert_eq!(
            server.connection_state(),
            ConnectionState::Rejected(ProtocolError::VersionMismatch {
                local: server_config.protocol.version,
                remote: client_config.protocol.version
            })
        );
        assert_eq!(server.applied(), 0);
        assert_eq!(
            client.try_send_rpc(b"x"),
            Err(MuxSendError::ConnectionNotEstablished)
        );
        assert_eq!(
            client.send_event(b"x"),
            Err(MuxSendError::ConnectionNotEstablished)
        );
        assert_eq!(
            server.send_state(b"x"),
            Err(MuxSendError::ConnectionNotEstablished)
        );
    }

    #[test]
    fn zero_rollback_offer_is_rejected_and_never_applies_commands() {
        let (a, b) = InMemoryTransport::pair_secure();
        let config = ReplicationConfig::for_capacity(8);
        let mut peer = ChannelMux::new(a, config.mux);
        let mut server = ServerReplication::new_with_config(
            schema(),
            8,
            &snapshot_at(0, 0),
            AddAuthority,
            Box::new(b),
            config,
        )
        .unwrap();
        peer.send(
            NetChannel::RpcReliable,
            &super::super::encode_hello(crate::multiplex::ProtocolOffer::current(0)),
        )
        .unwrap();
        peer.send(NetChannel::RpcReliable, &encode_rpc(&3i64.to_le_bytes()))
            .unwrap();
        for _ in 0..8 {
            peer.tick();
            server.pump();
        }
        assert_eq!(
            server.connection_state(),
            ConnectionState::Rejected(ProtocolError::InvalidRollbackWindow { offered: 0 })
        );
        assert_eq!(server.applied(), 0);
        let reply = peer.recv(NetChannel::RpcReliable).unwrap();
        assert!(matches!(
            decode_rpc(&reply),
            Ok(RpcEnvelope::Reject(ProtocolError::InvalidRollbackWindow {
                offered: 0
            }))
        ));
    }

    #[test]
    fn rollback_window_preserves_the_acked_baseline_and_reopens_after_reconciliation() {
        let mut config = ReplicationConfig::for_capacity(8);
        config.protocol.rollback_window = 3;
        let (mut client, mut server) = memory_pair(config, ReplicationConfig::for_capacity(8));
        drive(&mut client, &mut server);
        assert_eq!(client.negotiated().unwrap().rollback_window, 3);
        assert_eq!(client.predict_and_send(1).unwrap(), Some(0));
        assert_eq!(client.predict_and_send(2).unwrap(), Some(1));
        assert_eq!(
            client.predict_and_send(4),
            Err(SessionError::RollbackWindowFull {
                pending: 2,
                window: 3
            })
        );
        assert_eq!(client.predicted(), 2);
        drive(&mut client, &mut server);
        assert_eq!(client.acked(), 2);
        assert_eq!(int(client.state().unwrap()), 3);
        assert_eq!(client.predict_and_send(4).unwrap(), Some(2));
    }

    #[test]
    fn reliable_event_backpressure_does_not_advance_authority() {
        let (a, b) = InMemoryTransport::pair_secure();
        let mut config = ReplicationConfig::for_capacity(8);
        config.mux.reliable_queue = 1;
        config.mux.reliable_window = 1;
        let mut peer = ChannelMux::new(a, config.mux);
        let mut server = ServerReplication::new_with_config(
            schema(),
            8,
            &snapshot_at(0, 0),
            AddAuthority,
            Box::new(b),
            config,
        )
        .unwrap();
        peer.send(
            NetChannel::RpcReliable,
            &super::super::encode_hello(config.protocol),
        )
        .unwrap();
        for _ in 0..8 {
            peer.tick();
            server.pump();
        }
        assert!(server.negotiated().is_some());
        peer.recv(NetChannel::RpcReliable).unwrap();
        peer.send(NetChannel::RpcReliable, &encode_rpc(&3i64.to_le_bytes()))
            .unwrap();
        peer.tick();
        server.send_event(b"in flight").unwrap();
        // Tick only the mux: receive the command and send the event without
        // allowing the peer to acknowledge it or applying the command yet.
        server.mux.tick();
        server.send_event(b"queued").unwrap();
        assert_eq!(server.pump(), 0);
        assert_eq!(server.revision(), Some(0));
        assert_eq!(server.pending_commands.len(), 1);
        assert_eq!(
            server.take_send_error(),
            Some(MuxSendError::Backpressured(NetChannel::EventsReliable))
        );
        for _ in 0..12 {
            peer.tick();
            while peer.recv(NetChannel::EventsReliable).is_some() {}
            server.pump();
        }
        assert_eq!(server.applied(), 1);
        assert_eq!(server.revision(), Some(1));
        assert_eq!(int(server.record().unwrap()), 3);
    }

    #[test]
    fn malformed_event_rejects_before_queued_commands_can_mutate_authority() {
        let (a, b) = InMemoryTransport::pair_secure();
        let config = ReplicationConfig::for_capacity(8);
        let mut peer = ChannelMux::new(a, config.mux);
        let mut server =
            ServerReplication::new(schema(), 8, &snapshot_at(0, 0), AddAuthority, Box::new(b))
                .unwrap();
        peer.send(
            NetChannel::RpcReliable,
            &super::super::encode_hello(config.protocol),
        )
        .unwrap();
        for _ in 0..8 {
            peer.tick();
            server.pump();
        }
        peer.send(NetChannel::RpcReliable, &encode_rpc(&3i64.to_le_bytes()))
            .unwrap();
        peer.send(NetChannel::EventsReliable, &[255]).unwrap();
        peer.tick();
        assert_eq!(server.pump(), 0);
        assert_eq!(server.revision(), Some(0));
        assert_eq!(
            server.connection_state(),
            ConnectionState::Rejected(ProtocolError::MalformedMessage {
                channel: NetChannel::EventsReliable
            })
        );
    }

    /// The full loop, both halves as real `prism_app` plugins over the mux:
    /// a client's command reaches authority, authority advances and
    /// broadcasts the delta, and the client's prediction reconciles to it — all
    /// driven by the two frame loops, no manual pumping.
    #[test]
    fn a_client_command_reaches_authority_and_its_delta_reconciles_the_client() {
        let (client_end, server_end) = InMemoryTransport::pair_secure();

        let mut client_app = App::new();
        client_app.add_plugins(ReplicationPlugin::new(
            schema(),
            8,
            snapshot_at(0, 0),
            AddClient,
            Box::new(client_end),
        ));

        let mut server_app = App::new();
        server_app.add_plugins(ReplicationServerPlugin::new(
            schema(),
            8,
            snapshot_at(0, 0),
            AddAuthority,
            Box::new(server_end),
        ));

        // The client issues one command (no local prediction this time).
        assert!(client_app
            .world_mut()
            .resource_mut::<Replication<AddClient>>()
            .send(&3i64.to_le_bytes())
            .is_some());

        // Alternate the two frame loops. The first client frame puts the command
        // on the wire; the server frame applies it and replies with the delta; the
        // next client frame reconciles.
        for _ in 0..8 {
            client_app.update();
            server_app.update();
        }

        let server = server_app
            .world()
            .resource::<ServerReplication<AddAuthority>>();
        assert_eq!(
            server.revision(),
            Some(1),
            "authority advanced exactly once"
        );
        assert_eq!(server.applied(), 1);
        assert_eq!(int(server.record().unwrap()), 3);

        let replication = client_app.world().resource::<Replication<AddClient>>();
        assert_eq!(replication.acked(), 1, "client reconciled to authority");
        assert_eq!(int(replication.state().unwrap()), 3);
    }

    /// A command whose wire format is nonsense is ignored, not applied — the
    /// authority's revision does not move.
    #[test]
    fn a_malformed_command_does_not_advance_authority() {
        let (client_end, server_end) = InMemoryTransport::pair_secure();
        let mut client_app = App::new();
        client_app.add_plugins(ReplicationPlugin::new(
            schema(),
            8,
            snapshot_at(0, 0),
            AddClient,
            Box::new(client_end),
        ));
        let mut server_app = App::new();
        server_app.add_plugins(ReplicationServerPlugin::new(
            schema(),
            8,
            snapshot_at(0, 0),
            AddAuthority,
            Box::new(server_end),
        ));

        assert!(client_app
            .world_mut()
            .resource_mut::<Replication<AddClient>>()
            .send(b"not eight bytes")
            .is_some());
        for _ in 0..4 {
            client_app.update();
            server_app.update();
        }
        let server = server_app
            .world()
            .resource::<ServerReplication<AddAuthority>>();
        assert_eq!(server.revision(), Some(0), "the command was ignored");
        assert_eq!(server.applied(), 0);
        assert_eq!(server.rejected(), 1, "the undecodable command is counted");
    }

    /// `seed()` produces a full-snapshot frame a client applies with `reseed` — the
    /// resync path `receive` (which only understands deltas) cannot serve.
    #[test]
    fn a_seed_frame_reseeds_a_client_to_the_authoritative_revision() {
        let (client_end, server_end) = InMemoryTransport::pair_secure();
        let mut server = ServerReplication::new(
            schema(),
            8,
            &snapshot_at(5, 50),
            AddAuthority,
            Box::new(server_end),
        )
        .unwrap();

        let mut client = Replication::new(
            schema(),
            8,
            &snapshot_at(0, 0),
            AddClient,
            Box::new(client_end),
        )
        .unwrap();

        assert_eq!(server.seed().unwrap(), Some(5));
        for _ in 0..8 {
            client.pump();
            server.pump();
        }
        assert_eq!(client.acked(), 5);
        assert_eq!(int(client.state().unwrap()), 50);

        // A later delta must follow the snapshot on the same ordered lane.
        client.send(&2i64.to_le_bytes()).unwrap();
        for _ in 0..8 {
            client.pump();
            server.pump();
        }
        assert_eq!(client.acked(), 6);
        assert_eq!(int(client.state().unwrap()), 52);
        assert_eq!(client.take_last_error(), None);
    }

    /// A **predicted** command whose simulation matches authority is confirmed, not
    /// rolled back: the client predicts +3, authority applies +3, and after
    /// reconciliation the client is still at the predicted value with nothing
    /// pending.
    #[test]
    fn a_predicted_command_that_matches_authority_is_not_rolled_back() {
        let (client_end, server_end) = InMemoryTransport::pair_secure();
        let mut client_app = App::new();
        client_app.add_plugins(ReplicationPlugin::new(
            schema(),
            8,
            snapshot_at(0, 0),
            AddClient,
            Box::new(client_end),
        ));
        let mut server_app = App::new();
        server_app.add_plugins(ReplicationServerPlugin::new(
            schema(),
            8,
            snapshot_at(0, 0),
            AddAuthority,
            Box::new(server_end),
        ));

        // The client predicts and sends in one call.
        let replication = client_app
            .world_mut()
            .resource_mut::<Replication<AddClient>>();
        assert_eq!(replication.predict_and_send(3).unwrap(), Some(0));
        assert_eq!(replication.predicted(), 1);
        assert_eq!(int(replication.state().unwrap()), 3);

        for _ in 0..8 {
            client_app.update();
            server_app.update();
        }

        let replication = client_app.world().resource::<Replication<AddClient>>();
        assert_eq!(replication.acked(), 1, "authority confirmed the prediction");
        assert_eq!(replication.predicted(), 1, "no replay left pending");
        assert_eq!(int(replication.state().unwrap()), 3, "not rolled back");
    }
}
