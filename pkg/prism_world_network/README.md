# prism_world_network

`prism_world_network` is the M8 world-to-network seam. It is a `no_std +
alloc` crate with no socket, serializer, ECS, scene, or filesystem dependency.
It includes a small reliable session seam, a deterministic in-memory transport
for host integration tests, and the bounded M7 server-mesh authority-handoff
contract.

## Single-source-of-truth boundary

- `prism_world_stream` owns spatial identity and world-space bounds. This crate
  reuses its `SectorId`, `GlobalPos`, and `AabbI64` types rather than defining
  network copies.
- `prism_world_persist` owns durable object identity, field deltas, transaction
  ordering, and field-level LWW arbitration. This crate reuses its
  `PersistentId`, `Transaction`, and CRDT types rather than creating a second
  persistence model.
- This crate owns the boundary policy: inclusive AOI selection, deterministic
  delta envelopes, publish permissions, sector handoff records, an
  object-indexed merge facade, and the transport-independent session contract.
- Merge duplicate detection is indexed by `TransactionId`, so replaying a
  large batch does not scan every object bucket linearly.
- The session integration regression encodes a canonical `AppendOnlyLog` with
  the persistence wire codec, decodes it, sends its transaction as a sector
  `DeltaEnvelope`, validates authority at both session edges, merges the
  delivered transaction through the persistence CRDT facade, and completes the
  cumulative-ACK lifecycle. This is codec/session/merge integration coverage;
  it is not a disk-journal, socket, or encrypted transport test.
- `encode_packet`/`decode_packet` provide the stable `PWN1` little-endian byte
  frame for host transports. Delta payloads reuse the versioned persist
  transaction codec and retain the full `SectorId`; subscriptions retain signed
  inclusive AOI bounds. Header version, packet sequence, message kind, payload
  length, and all integer fields are checked before publication, with a fixed
  16 MiB payload cap. ACK frames are represented explicitly. This is a
  serialization boundary, not encryption, key exchange, socket I/O, or packet
  retry; the `Session` state machine remains responsible for the latter.
- `ByteTransport` plus `Session::flush_bytes`/`receive_bytes` now connect that
  codec to the reliable state machine without an enum-only host shim. A send
  marks a pending packet only after the complete frame is accepted by the host;
  codec failure, byte backpressure, malformed input, and session ordering
  errors remain explicit. `MemoryByteTransport` is a bounded reference adapter
  for tests; production code must provide framed socket/QUIC I/O.
- `ByteFrameDecoder` supplies the bounded framing step for stream-oriented
  socket/QUIC adapters. It accepts arbitrary fragments, validates magic,
  version, declared payload length, per-frame size, and cumulative retained
  bytes before mutating its buffer; one chunk may contain multiple frames and a
  frame may span multiple chunks. Callers drain `next_frame()` before feeding
  beyond the configured retained-byte budget, then pass each returned frame to
  `decode_packet`. It is framing only: it does not authenticate, decrypt,
  retry, or interpret application messages.
- `Session::receive_stream_chunk` composes that decoder with session admission
  while consuming at most one frame per call. Hosts drain additional frames by
  calling it with an empty chunk, so application delivery remains bounded and
  backpressure can be applied between messages. Framing, codec, and session
  errors remain separate; no socket or QUIC implementation is hidden here.
- With the opt-in `std` feature, `UdpByteTransport` wraps a connected
  non-blocking `UdpSocket` as a complete-frame `ByteTransport`. Its fixed receive
  buffer is `max_frame_bytes + 1`, allowing oversized datagrams to be detected
  and discarded rather than accepted after truncation. Send and receive never
  wait; the Session retry/ACK machinery handles datagram loss and duplicates.
  UDP does not provide confidentiality, authentication, congestion control, or
  fragmentation; production peers must use a secure authenticated channel and
  respect the configured MTU-sized frame ceiling. Add the opt-in `crypto`
  feature for AES-GCM protection when sending over untrusted networks; the
  default build remains `no_std`.
- With the opt-in `crypto` feature, `Aes256GcmTransport` wraps UDP datagrams in
  AES-256-GCM envelopes using independent directional keys, session-bound AAD,
  never-reused monotonic send nonces, and a fixed 128-datagram replay window.
  Authentication is verified before replay state advances. The host must
  establish and rotate keys, guarantee nonce-prefix uniqueness for each key,
  and authenticate peers; this is not a key-exchange protocol.
- `ClientHandshake` / `ServerHandshake` provide a mutually
  authenticated PSK exchange: fresh 256-bit nonces, transcript-bound HMAC-SHA256
  proofs, session-id binding, and domain-separated directional AES keys and
  nonce prefixes. The resulting role-specific `SecureSessionConfig` consumes
  directly into `Aes256GcmTransport`. PSK distribution, secure storage, peer
  identity-to-PSK mapping, rotation/revocation and rate limiting remain the
  deployment control plane's responsibility. A `ServerHandshake` verifier is
  consumed by one `accept` call; this is not a replay cache. The host must
  enforce session-id uniqueness/replay admission when required by its session
  policy.
- `ServerMesh` owns bounded partition-authority metadata only. It fences old
  authorities with `(authority, epoch, lease)` matching, reserves target
  capacity during prepare, and rechecks the source fence during commit.
- `HandoffTransactionId` is retained for the configured transaction bound, so
  exact command replay stays idempotent for the lifetime of that mesh state;
  conflicting reuse of one id is rejected.

The world remains authoritative for spatial placement and persistence remains
authoritative for object state. An envelope carries a validated persistence
transaction plus its world sector; it does not become a second source of scene
truth. A handoff changes the placement/authority ledger only after the current
authority accepts it. A merge state delegates field conflict resolution to
`prism_world_persist::CrdtState` and indexes the resulting transactions by
`PersistentId`.

AOI bounds use inclusive integer coordinates on all three axes. Therefore both
the minimum and maximum corners are inside the subscription.

## Session and transport seam

`Session` is an authenticated, bounded, ordered delivery state machine. The
host supplies a non-blocking `Transport` implementation; no network library is
required. A host must authenticate the opaque `AuthToken` before data can be
queued or accepted. The token type is deliberately only a comparison seam, so
cryptographic verification remains the responsibility of the host control
plane.

- `SessionConfig::outbound_capacity` bounds unacknowledged data packets;
  `inbound_capacity` bounds retained out-of-order packets. The receiver also
  rejects future sequences farther than this distance from its next expected
  sequence before they consume reorder storage, preventing a forged far-future
  packet from pinning the receive cursor.
- `Session::send` assigns sequence numbers starting at one and validates
  outgoing `DeltaEnvelope` and `AoiSubscription` against `AuthorityPolicy` and
  the local actor.
- `Session::flush` emits cumulative acknowledgements and data packets without
  blocking. Transport backpressure does not consume a retry attempt.
- `retry_after_ticks` and `max_attempts` bound retransmission. Exhaustion
  moves the session to `SessionState::Failed`.
- `Session::receive` buffers out-of-order packets, delivers contiguous packets
  in sequence order, cumulatively acknowledges them, and suppresses duplicates.
  Reorder state is bounded by both packet count and sequence distance.
- `MemoryTransport::pair` is a bounded no-std adapter used by integration
  tests and deterministic host harnesses; production hosts can implement
  `Transport` over their own authenticated channel.

The transport packet carries a `SessionId`, while token verification is a
session-establishment contract rather than a wire encryption scheme. Hosts
that need confidentiality or tamper resistance must bind this seam to an
authenticated/encrypted transport.

## Server mesh and authority handoff seam

`ServerMesh` maps the existing `prism_world_stream::SectorId` partition identity
to an `AuthorityLease`. A lease has an opaque lease id, a monotonically
increasing `AuthorityEpoch`, and an exclusive logical expiry tick. The mesh
does not choose a clock or a server-discovery policy; the host supplies both
the tick and the authority identities.

Handoffs use a bounded prepare/commit/abort transaction:

- `prepare_handoff` validates the current source authority, requires the target
  epoch to be exactly the next epoch, and reserves the target authority's
  partition slot and the configured in-flight window.
- `commit_handoff` revalidates the source fence before changing the partition
  record. A command prepared by an authority that has since lost the partition
  is rejected, even if its transaction was previously admitted.
- Exact command and commit replays are idempotent. A transaction id reused with
  different command contents is rejected. `prepare_batch` sorts commands before
  admission, so arrival order does not select a different winner.
- `max_transactions` is a bounded idempotency history. It deliberately does
  not evict old receipts; once full, new transaction ids are rejected while
  exact replays remain safe.

This is a control-plane contract, not a deployment implementation. It does not
provide cross-machine sockets, QUIC/TCP framing, encryption, authentication,
failure detection, leader election, clock synchronization, durable journal or
provider recovery, state transfer, object streaming, or network partitions/
reconciliation. A host must bind the values to its own authenticated channel,
durable provider, failure detector, and world-state transfer protocol.

## Adversarial hardening

Five bounded constraints sit around the existing replication path. They are
policy layers: they do not re-implement chunking, delta encoding, or the
version-gated assembly that `delta_common.rs` already provides.

- **Handshake replay** (`psk_handshake.rs`). The hello carries an explicit
  `epoch` (v2 wire format, 93 bytes) and the server keeps a nonce memory keyed
  on the nonce itself, so a replay at a different epoch is still detected.
  Freshness is an inclusive window of +/-300 epochs around the acceptor's own
  epoch; anything outside it is `ReplayTooOld`/`ReplayTooNew`, anything inside
  and already seen is `ReplayDetected`. `HANDSHAKE_NONCE_WINDOW_EPOCHS = 3600`
  makes every capture from the last hour a rejection: a fresh one as a
  duplicate, a stale one as too old. The cache is pruned only once a hello
  carrying that epoch can no longer be fresh, which keeps the "still fresh
  implies still remembered" invariant true near epoch zero.
  `ServerHandshake` is retained for hosts that terminate the handshake once;
  networked servers must use `HandshakeAcceptor`.
- **Response amplification** (`amplification.rs`). `Resync` is capped at 32:1,
  `ChunkRetransmit` at 8:1, and `AoiFullSnapshot` at 16:1, each with its own
  burst and per-tick byte ceiling. Request credit is booked **per class**, so
  one request cannot fund all three classes. Over-limit responses are refused
  as a whole rather than truncated, because a delta body is verified as a unit.
- **Rate limiting and fairness** (`rate_limit.rs`). `TickQuota` bounds bytes,
  frames, and chunks per tick, per connection and globally. A connection's
  allowance is `min(per_connection, global / registered)`; the static even
  split means one saturated stream cannot starve another (measured: 20/20
  ticks of progress for the honest stream while the greedy one was dropped).
  Over-limit work is dropped, not queued (`OVER_LIMIT_ACTION`): replication is
  recomputed from the published baseline every tick, so a queued frame would
  already be stale and would turn the byte ceiling into unbounded memory. A
  drop should be followed by `mark_unknown()` and a refunded resync.
- **Parse hardening** (`wire.rs`). Every length and count is read through a
  checked reader before allocation; truncation is its own error
  (`TruncatedHeader`); a rejected frame leaves `buffered_len()` untouched.
- **Connection budgets** (`admission.rs`). Connection count, in-flight chunks
  per connection, assembly bytes per connection, and global assembly bytes are
  all enforced before any allocation, in that order, fail-closed.

`ReplicationFirewall` (`firewall.rs`) composes the three per-connection layers
in a fixed order: a non-consuming feasibility check first, then the rate
decision, then the amplification commit, so a rate drop does not consume
amplification credit and an amplification refusal does not consume quota.
Every refusal is counted by reason in `ReplayStats`, `AmplificationStats`,
`RateLimitStats`, `AdmissionStats`, and `FirewallStats`.

See `docs/prism_world_network_hardening_zh.md` for the window constants, the
rejection matrix, and the measured numbers.
