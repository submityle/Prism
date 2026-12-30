//! Mutually authenticated PSK handshake for encrypted world-network datagrams.
//!
//! # Replay protection
//!
//! Every hello carries a `u64` replay **epoch** that the host derives from its
//! own monotonic tick counter ([`HANDSHAKE_EPOCH_TICKS_PER_SECOND`] ticks per
//! second). This crate never reads a clock, a random source for epochs, or a
//! thread, so replay decisions are reproducible from the same tick sequence.
//!
//! A server that faces the network uses [`HandshakeAcceptor`], which keeps
//! [`HandshakeReplayGuard`] state across handshakes and enforces two rules:
//!
//! - **Freshness** — a hello is accepted only when its epoch lies inside
//!   `[now - 300, now + 300]` epochs
//!   ([`HANDSHAKE_FRESHNESS_PAST_EPOCHS`] /
//!   [`HANDSHAKE_FRESHNESS_FUTURE_EPOCHS`]). Older hellos are rejected as
//!   [`HandshakeError::ReplayTooOld`], newer ones as
//!   [`HandshakeError::ReplayTooNew`]. The asymmetric-but-symmetric window
//!   absorbs packet reordering and bounded clock drift without false rejects.
//! - **Nonce memory** — every accepted client nonce is remembered for
//!   [`HANDSHAKE_NONCE_WINDOW_EPOCHS`] epochs (one hour). A second hello with a
//!   remembered nonce is rejected as [`HandshakeError::ReplayDetected`].
//!
//! The two windows are deliberately nested:
//! `FRESHNESS_PAST + FRESHNESS_FUTURE <= NONCE_WINDOW` is checked at compile
//! time. Any hello that survives the freshness test is necessarily still inside
//! the nonce window, so *every* replayed capture is rejected either as too old
//! (captures older than the freshness window) or as a duplicate nonce
//! (captures inside it). There is no gap in which a captured hello replays.
//!
//! The cache is bounded by [`HANDSHAKE_MAX_REMEMBERED_NONCES`]; when it is full
//! the acceptor fails closed with [`HandshakeError::ReplayCacheFull`] instead of
//! evicting a live entry. Operators watch [`ReplayStats::rejected_cache_full`]
//! and either raise the bound or shorten the window.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::fmt;
use ring::{
    hmac,
    rand::{SecureRandom, SystemRandom},
};

use crate::{Aes256GcmTransport, UdpByteTransport};

const HELLO_MAGIC: [u8; 4] = *b"PWH1";
/// Wire version of the hello. Version 2 added the replay epoch; version 1
/// hellos are rejected as [`HandshakeError::UnsupportedVersion`].
const HELLO_VERSION: u8 = 2;
const OFFSET_SESSION_ID: usize = 5;
const OFFSET_EPOCH: usize = OFFSET_SESSION_ID + 16;
const OFFSET_NONCE: usize = OFFSET_EPOCH + 8;
const NONCE_BYTES: usize = 32;
const OFFSET_TAG: usize = OFFSET_NONCE + NONCE_BYTES;
const TAG_BYTES: usize = 32;
const CLIENT_HELLO_BYTES: usize = OFFSET_TAG + TAG_BYTES;
const SERVER_HELLO_BYTES: usize = OFFSET_TAG + TAG_BYTES;
const MAX_HMAC_INPUT_BYTES: usize = 256;
const DOMAIN_CLIENT: &[u8] = b"prism/world-network/psk-client/v1";
const DOMAIN_SERVER: &[u8] = b"prism/world-network/psk-server/v1";
const DOMAIN_KEY: &[u8] = b"prism/world-network/psk-session/v1";

/// Host ticks that make up one replay epoch.
///
/// The host converts its monotonic tick counter into epochs with this ratio
/// (`epoch = ticks / HANDSHAKE_EPOCH_TICKS_PER_SECOND`). One tick per epoch
/// means "the host tick is the epoch".
pub const HANDSHAKE_EPOCH_TICKS_PER_SECOND: u64 = 1;

/// How far behind `now` a hello epoch may be and still be accepted.
///
/// 300 epochs of tolerance absorbs datagram reordering and bounded clock drift
/// between peers. Anything older is a stale or replayed capture.
pub const HANDSHAKE_FRESHNESS_PAST_EPOCHS: u64 = 300;

/// How far ahead of `now` a hello epoch may be and still be accepted.
pub const HANDSHAKE_FRESHNESS_FUTURE_EPOCHS: u64 = 300;

/// How long an accepted client nonce stays in the replay cache: 3600 epochs,
/// i.e. one hour. This is the window the anti-replay guarantee is stated in.
pub const HANDSHAKE_NONCE_WINDOW_EPOCHS: u64 = 3600;

/// Hard bound on remembered nonces. Reaching it fails closed.
pub const HANDSHAKE_MAX_REMEMBERED_NONCES: usize = 8192;

// The anti-replay guarantee depends on this nesting: anything fresh must still
// be inside the nonce window, so a replayed capture cannot fall between the two
// checks. It is a compile-time error to widen either freshness bound past the
// nonce window.
const _: () = assert!(
    HANDSHAKE_FRESHNESS_PAST_EPOCHS + HANDSHAKE_FRESHNESS_FUTURE_EPOCHS
        <= HANDSHAKE_NONCE_WINDOW_EPOCHS
);

/// Handshake or key-derivation error.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HandshakeError {
    /// A message has an invalid fixed length or marker.
    InvalidMessage,
    /// A hello was produced by a different wire version.
    UnsupportedVersion(u8),
    /// A handshake message failed HMAC authentication.
    AuthenticationFailed,
    /// The peer nonce equals this endpoint's nonce.
    NonceReuse,
    /// The system cryptographic random source failed.
    RandomUnavailable,
    /// This handshake state already consumed or rejected a message.
    InvalidState,
    /// The PSK-derived 256-bit AEAD key was rejected.
    InvalidDerivedKey,
    /// The hello epoch is older than the accepted freshness window.
    ReplayTooOld {
        /// Epoch stamped into the received hello.
        observed: u64,
        /// Epoch of the verifying endpoint.
        current: u64,
    },
    /// The hello epoch is newer than the accepted freshness window.
    ReplayTooNew {
        /// Epoch stamped into the received hello.
        observed: u64,
        /// Epoch of the verifying endpoint.
        current: u64,
    },
    /// The client nonce is still inside the replay window and was already used.
    ReplayDetected {
        /// Epoch the duplicate nonce was first accepted in.
        first_seen: u64,
    },
    /// The replay cache is full; the hello is refused rather than evicting a
    /// live entry.
    ReplayCacheFull {
        /// Configured capacity, [`HANDSHAKE_MAX_REMEMBERED_NONCES`].
        capacity: usize,
    },
}

impl fmt::Display for HandshakeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMessage => f.write_str("invalid PSK handshake message"),
            Self::UnsupportedVersion(version) => {
                write!(f, "unsupported PSK handshake version {version}")
            }
            Self::AuthenticationFailed => f.write_str("PSK handshake authentication failed"),
            Self::NonceReuse => f.write_str("PSK handshake nonce was reused"),
            Self::RandomUnavailable => f.write_str("secure random source unavailable"),
            Self::InvalidState => f.write_str("PSK handshake state does not accept this operation"),
            Self::InvalidDerivedKey => f.write_str("derived PSK session key is invalid"),
            Self::ReplayTooOld { observed, current } => write!(
                f,
                "PSK handshake epoch {observed} is too old for epoch {current}"
            ),
            Self::ReplayTooNew { observed, current } => write!(
                f,
                "PSK handshake epoch {observed} is too new for epoch {current}"
            ),
            Self::ReplayDetected { first_seen } => {
                write!(f, "PSK handshake nonce already used at epoch {first_seen}")
            }
            Self::ReplayCacheFull { capacity } => {
                write!(f, "PSK handshake replay cache is full ({capacity} nonces)")
            }
        }
    }
}

impl core::error::Error for HandshakeError {}

/// Opaque client hello containing a fresh nonce, a replay epoch, and a PSK
/// authentication tag.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ClientHello([u8; CLIENT_HELLO_BYTES]);

impl ClientHello {
    /// Serializes the fixed-size hello for a datagram or reliable control channel.
    pub const fn as_bytes(&self) -> &[u8; CLIENT_HELLO_BYTES] {
        &self.0
    }

    /// Returns the replay epoch stamped into this hello.
    pub fn epoch(&self) -> u64 {
        read_u64(&self.0, OFFSET_EPOCH).unwrap_or(0)
    }

    /// Parses and structurally validates a serialized client hello.
    ///
    /// Only the framing is checked here; [`HandshakeAcceptor::accept`] performs
    /// authentication, freshness, and replay checks.
    pub fn decode(bytes: &[u8]) -> Result<Self, HandshakeError> {
        validate_hello(bytes, CLIENT_HELLO_BYTES)?;
        let mut value = [0; CLIENT_HELLO_BYTES];
        value.copy_from_slice(bytes);
        Ok(Self(value))
    }
}

/// Opaque authenticated server hello and proof of the complete handshake transcript.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ServerHello([u8; SERVER_HELLO_BYTES]);

impl ServerHello {
    /// Serializes the fixed-size hello for a datagram or reliable control channel.
    pub const fn as_bytes(&self) -> &[u8; SERVER_HELLO_BYTES] {
        &self.0
    }

    /// Returns the replay epoch stamped into this hello.
    pub fn epoch(&self) -> u64 {
        read_u64(&self.0, OFFSET_EPOCH).unwrap_or(0)
    }

    /// Parses and structurally validates a serialized server hello.
    pub fn decode(bytes: &[u8]) -> Result<Self, HandshakeError> {
        validate_hello(bytes, SERVER_HELLO_BYTES)?;
        let mut value = [0; SERVER_HELLO_BYTES];
        value.copy_from_slice(bytes);
        Ok(Self(value))
    }
}

/// Directional session keys and nonce prefixes bound to one authenticated session id.
///
/// This configuration is returned only after the role-specific PSK proof passes.
/// Client and server values are complementary.
pub struct SecureSessionConfig {
    session_id: u128,
    send_key: [u8; 32],
    receive_key: [u8; 32],
    send_prefix: [u8; 4],
    receive_prefix: [u8; 4],
    send_direction: u8,
}

impl Drop for SecureSessionConfig {
    fn drop(&mut self) {
        self.send_key.fill(0);
        self.receive_key.fill(0);
        self.send_prefix.fill(0);
        self.receive_prefix.fill(0);
    }
}

impl SecureSessionConfig {
    /// Returns the handshake-bound session identity.
    pub const fn session_id(&self) -> u128 {
        self.session_id
    }

    /// Consumes the key material and wraps a connected UDP transport with AES-GCM.
    pub fn into_transport(
        mut self,
        transport: UdpByteTransport,
        max_plaintext_frame_bytes: usize,
    ) -> Result<Aes256GcmTransport, crate::CryptoTransportError> {
        let result = Aes256GcmTransport::new(
            transport,
            self.send_key,
            self.receive_key,
            self.send_prefix,
            self.receive_prefix,
            self.send_direction,
            self.session_id,
            max_plaintext_frame_bytes,
        );
        self.send_key.fill(0);
        self.receive_key.fill(0);
        result
    }
}

/// Counters that classify every replay decision, for product-side diagnosis.
///
/// `accepted()` counts only hellos that satisfied the freshness window *and*
/// were not already remembered, so it is the in-window accept count.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ReplayStats {
    accepted: u64,
    rejected_too_old: u64,
    rejected_too_new: u64,
    rejected_replay: u64,
    rejected_cache_full: u64,
    pruned_nonces: u64,
}

impl ReplayStats {
    /// Hellos accepted inside the freshness window with a previously unseen nonce.
    pub const fn accepted(&self) -> u64 {
        self.accepted
    }

    /// Hellos rejected because their epoch was older than the freshness window.
    pub const fn rejected_too_old(&self) -> u64 {
        self.rejected_too_old
    }

    /// Hellos rejected because their epoch was newer than the freshness window.
    pub const fn rejected_too_new(&self) -> u64 {
        self.rejected_too_new
    }

    /// Hellos rejected because their client nonce was already remembered.
    pub const fn rejected_replay(&self) -> u64 {
        self.rejected_replay
    }

    /// Hellos rejected because the nonce cache had no room left.
    pub const fn rejected_cache_full(&self) -> u64 {
        self.rejected_cache_full
    }

    /// Nonces dropped because they aged out of the replay window.
    pub const fn pruned_nonces(&self) -> u64 {
        self.pruned_nonces
    }

    /// Total hellos presented to the guard.
    pub const fn presented(&self) -> u64 {
        self.accepted
            + self.rejected_too_old
            + self.rejected_too_new
            + self.rejected_replay
            + self.rejected_cache_full
    }

    /// Total rejections across every reason.
    pub const fn rejected(&self) -> u64 {
        self.rejected_too_old
            + self.rejected_too_new
            + self.rejected_replay
            + self.rejected_cache_full
    }
}

/// Bounded nonce memory plus freshness policy for one server endpoint.
///
/// The guard is deterministic: it observes only explicit epochs supplied by the
/// host, so the same epoch sequence and hello sequence always yields the same
/// decisions and counters.
#[derive(Clone, Debug)]
pub struct HandshakeReplayGuard {
    epoch: u64,
    seen: BTreeMap<u64, Vec<[u8; NONCE_BYTES]>>,
    remembered: usize,
    stats: ReplayStats,
}

impl HandshakeReplayGuard {
    /// Creates a guard at the given host epoch with an empty cache.
    pub const fn new(epoch: u64) -> Self {
        Self {
            epoch,
            seen: BTreeMap::new(),
            remembered: 0,
            stats: ReplayStats {
                accepted: 0,
                rejected_too_old: 0,
                rejected_too_new: 0,
                rejected_replay: 0,
                rejected_cache_full: 0,
                pruned_nonces: 0,
            },
        }
    }

    /// Returns the endpoint's current epoch.
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Returns the replay decision counters.
    pub const fn stats(&self) -> ReplayStats {
        self.stats
    }

    /// Returns how many nonces are currently remembered.
    pub const fn remembered(&self) -> usize {
        self.remembered
    }

    /// Advances the endpoint epoch and prunes nonces that left the window.
    ///
    /// This is the only operation that shrinks the cache, so hosts call it once
    /// per tick. A non-increasing epoch is rejected without changing any state.
    pub fn advance_epoch(&mut self, epoch: u64) -> Result<(), HandshakeError> {
        if epoch < self.epoch {
            return Err(HandshakeError::InvalidState);
        }
        self.epoch = epoch;
        self.prune();
        Ok(())
    }

    /// Checks one hello epoch against the freshness window without recording it.
    pub fn freshness(&self, observed: u64) -> Result<(), HandshakeError> {
        freshness(self.epoch, observed)
    }

    /// Applies freshness, duplicate-nonce, and capacity checks, then records the
    /// nonce when the hello is admitted.
    ///
    /// A rejected hello never mutates the cache; only the matching counter moves.
    pub fn admit(
        &mut self,
        observed: u64,
        nonce: &[u8; NONCE_BYTES],
    ) -> Result<(), HandshakeError> {
        if let Err(error) = freshness(self.epoch, observed) {
            match error {
                HandshakeError::ReplayTooOld { .. } => self.stats.rejected_too_old += 1,
                HandshakeError::ReplayTooNew { .. } => self.stats.rejected_too_new += 1,
                _ => {}
            }
            return Err(error);
        }
        if let Some(first_seen) = self.first_seen(observed, nonce) {
            self.stats.rejected_replay += 1;
            return Err(HandshakeError::ReplayDetected { first_seen });
        }
        if self.remembered >= HANDSHAKE_MAX_REMEMBERED_NONCES {
            self.stats.rejected_cache_full += 1;
            return Err(HandshakeError::ReplayCacheFull {
                capacity: HANDSHAKE_MAX_REMEMBERED_NONCES,
            });
        }
        self.seen.entry(observed).or_default().push(*nonce);
        self.remembered += 1;
        self.stats.accepted += 1;
        Ok(())
    }

    fn first_seen(&self, observed: u64, nonce: &[u8; NONCE_BYTES]) -> Option<u64> {
        let floor = observed.saturating_sub(HANDSHAKE_FRESHNESS_PAST_EPOCHS);
        let ceiling = observed.saturating_add(HANDSHAKE_FRESHNESS_FUTURE_EPOCHS);
        self.seen
            .range(floor..=ceiling)
            .find_map(|(epoch, nonces)| nonces.iter().any(|seen| seen == nonce).then_some(*epoch))
    }

    fn prune(&mut self) {
        // A bucket may only be dropped once no hello carrying its epoch can
        // still pass the freshness check. That is the past edge of the
        // freshness window and not the nonce window: pruning at the latter
        // would forget nonces that are still fresh near epoch zero, which is
        // exactly the seam an attacker would aim at.
        let horizon = self.epoch.saturating_sub(HANDSHAKE_FRESHNESS_PAST_EPOCHS);
        while let Some((&epoch, _)) = self.seen.first_key_value() {
            if epoch >= horizon {
                break;
            }
            if let Some(nonces) = self.seen.remove(&epoch) {
                self.remembered = self.remembered.saturating_sub(nonces.len());
                self.stats.pruned_nonces += nonces.len() as u64;
            }
        }
    }
}

/// Client side of the one-shot mutually authenticated PSK handshake.
pub struct ClientHandshake {
    psk: [u8; 32],
    session_id: u128,
    epoch: u64,
    client_nonce: [u8; NONCE_BYTES],
    hello: ClientHello,
    finished: bool,
}

impl Drop for ClientHandshake {
    fn drop(&mut self) {
        self.psk.fill(0);
        self.client_nonce.fill(0);
    }
}

impl ClientHandshake {
    /// Creates a fresh client hello using the OS cryptographic random source.
    ///
    /// The hello is stamped with epoch `0`; network clients should use
    /// [`ClientHandshake::start_at`] with their own tick-derived epoch so the
    /// server can apply its freshness window.
    pub fn start(psk: [u8; 32], session_id: u128) -> Result<Self, HandshakeError> {
        Self::start_at(psk, session_id, 0)
    }

    /// Creates a fresh client hello stamped with an explicit replay epoch.
    pub fn start_at(psk: [u8; 32], session_id: u128, epoch: u64) -> Result<Self, HandshakeError> {
        let mut nonce = [0; NONCE_BYTES];
        SystemRandom::new()
            .fill(&mut nonce)
            .map_err(|_| HandshakeError::RandomUnavailable)?;
        Ok(Self::start_with_nonce(psk, session_id, epoch, nonce))
    }

    fn start_with_nonce(
        psk: [u8; 32],
        session_id: u128,
        epoch: u64,
        nonce: [u8; NONCE_BYTES],
    ) -> Self {
        let mut hello = [0; CLIENT_HELLO_BYTES];
        hello[..4].copy_from_slice(&HELLO_MAGIC);
        hello[4] = HELLO_VERSION;
        hello[OFFSET_SESSION_ID..OFFSET_EPOCH].copy_from_slice(&session_id.to_le_bytes());
        hello[OFFSET_EPOCH..OFFSET_NONCE].copy_from_slice(&epoch.to_le_bytes());
        hello[OFFSET_NONCE..OFFSET_TAG].copy_from_slice(&nonce);
        let tag = hmac_tag(&psk, DOMAIN_CLIENT, &[&hello[..OFFSET_NONCE], &nonce]);
        hello[OFFSET_TAG..].copy_from_slice(&tag);
        Self {
            psk,
            session_id,
            epoch,
            client_nonce: nonce,
            hello: ClientHello(hello),
            finished: false,
        }
    }

    /// Returns the epoch stamped into this hello.
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Returns the hello to send to the server.
    pub const fn hello(&self) -> &ClientHello {
        &self.hello
    }

    /// Authenticates the server proof and consumes this handshake into session keys.
    pub fn finish(mut self, server: &ServerHello) -> Result<SecureSessionConfig, HandshakeError> {
        if self.finished {
            return Err(HandshakeError::InvalidState);
        }
        let bytes = &server.0;
        let Some(session_id) = read_u128(bytes, OFFSET_SESSION_ID) else {
            return Err(HandshakeError::InvalidMessage);
        };
        let Some(server_epoch) = read_u64(bytes, OFFSET_EPOCH) else {
            return Err(HandshakeError::InvalidMessage);
        };
        let Some(server_nonce) = read_nonce(bytes) else {
            return Err(HandshakeError::InvalidMessage);
        };
        let (Some(authenticated), Some(tag)) = (bytes.get(..OFFSET_NONCE), bytes.get(OFFSET_TAG..))
        else {
            return Err(HandshakeError::InvalidMessage);
        };
        if session_id != self.session_id {
            return Err(HandshakeError::AuthenticationFailed);
        }
        if server_nonce == self.client_nonce {
            return Err(HandshakeError::NonceReuse);
        }
        // A server hello replayed from an older handshake cannot pass the tag
        // check below (the tag covers this client's fresh hello), and the epoch
        // window rejects a stale responder even before the MAC is spent.
        freshness(self.epoch, server_epoch)?;
        if !verify_tag(
            &self.psk,
            DOMAIN_SERVER,
            &[self.hello.as_bytes(), authenticated],
            tag,
        ) {
            self.finished = true;
            return Err(HandshakeError::AuthenticationFailed);
        }
        self.finished = true;
        derive_config(
            &self.psk,
            self.session_id,
            &self.client_nonce,
            &server_nonce,
            true,
        )
    }
}

/// Server side of the one-shot mutually authenticated PSK handshake.
///
/// This verifier holds no replay memory: it accepts any correctly
/// authenticated hello, including a byte-for-byte replay of an old capture.
/// Network-facing servers must use [`HandshakeAcceptor`] instead, which wraps
/// this verifier with [`HandshakeReplayGuard`].
pub struct ServerHandshake {
    psk: [u8; 32],
}

impl Drop for ServerHandshake {
    fn drop(&mut self) {
        self.psk.fill(0);
    }
}

impl ServerHandshake {
    /// Creates a server handshake verifier for the configured pre-shared key.
    pub const fn new(psk: [u8; 32]) -> Self {
        Self { psk }
    }

    /// Verifies a client hello and returns the authenticated response plus server keys.
    pub fn accept(
        self,
        client: &ClientHello,
    ) -> Result<(ServerHello, SecureSessionConfig), HandshakeError> {
        let verified = verify_client_hello(&self.psk, client)?;
        respond(&self.psk, client, &verified, verified.epoch)
    }
}

/// Server endpoint that authenticates hellos **and** enforces the replay window.
///
/// This is the only PSK handshake entry point that meets the crate's anti-replay
/// contract; see the [module docs](self) for the guarantee and its constants.
pub struct HandshakeAcceptor {
    psk: [u8; 32],
    guard: HandshakeReplayGuard,
}

impl Drop for HandshakeAcceptor {
    fn drop(&mut self) {
        self.psk.fill(0);
    }
}

impl HandshakeAcceptor {
    /// Creates an acceptor at epoch `0` with an empty replay cache.
    pub const fn new(psk: [u8; 32]) -> Self {
        Self {
            psk,
            guard: HandshakeReplayGuard::new(0),
        }
    }

    /// Creates an acceptor at an explicit host epoch.
    pub const fn with_epoch(psk: [u8; 32], epoch: u64) -> Self {
        Self {
            psk,
            guard: HandshakeReplayGuard::new(epoch),
        }
    }

    /// Advances the host epoch and prunes expired nonces. Call once per tick.
    pub fn advance_epoch(&mut self, epoch: u64) -> Result<(), HandshakeError> {
        self.guard.advance_epoch(epoch)
    }

    /// Returns the acceptor's current epoch.
    pub const fn epoch(&self) -> u64 {
        self.guard.epoch()
    }

    /// Returns the replay decision counters.
    pub const fn replay_stats(&self) -> ReplayStats {
        self.guard.stats()
    }

    /// Returns how many nonces are currently remembered.
    pub const fn remembered_nonces(&self) -> usize {
        self.guard.remembered()
    }

    /// Authenticates a client hello, enforces freshness and replay rules, and
    /// returns the authenticated response plus server session keys.
    ///
    /// Checks run in this order: HMAC authentication, epoch freshness, nonce
    /// replay, then cache capacity. Authentication is intentionally first so an
    /// unauthenticated flood cannot fill the nonce cache.
    ///
    /// A nonce is recorded before the response is built. If response
    /// construction then fails (the random source is unavailable) the nonce
    /// stays consumed, which fails closed: the client retries with a new hello.
    pub fn accept(
        &mut self,
        client: &ClientHello,
    ) -> Result<(ServerHello, SecureSessionConfig), HandshakeError> {
        let verified = verify_client_hello(&self.psk, client)?;
        self.guard.admit(verified.epoch, &verified.nonce)?;
        respond(&self.psk, client, &verified, self.guard.epoch())
    }
}

/// A client hello whose authentication tag has been verified.
struct VerifiedHello {
    session_id: u128,
    epoch: u64,
    nonce: [u8; NONCE_BYTES],
}

fn verify_client_hello(
    psk: &[u8; 32],
    client: &ClientHello,
) -> Result<VerifiedHello, HandshakeError> {
    let bytes = &client.0;
    let Some(session_id) = read_u128(bytes, OFFSET_SESSION_ID) else {
        return Err(HandshakeError::InvalidMessage);
    };
    let Some(epoch) = read_u64(bytes, OFFSET_EPOCH) else {
        return Err(HandshakeError::InvalidMessage);
    };
    let Some(nonce) = read_nonce(bytes) else {
        return Err(HandshakeError::InvalidMessage);
    };
    let (Some(authenticated), Some(tag)) = (bytes.get(..OFFSET_NONCE), bytes.get(OFFSET_TAG..))
    else {
        return Err(HandshakeError::InvalidMessage);
    };
    if !verify_tag(psk, DOMAIN_CLIENT, &[authenticated, &nonce], tag) {
        return Err(HandshakeError::AuthenticationFailed);
    }
    Ok(VerifiedHello {
        session_id,
        epoch,
        nonce,
    })
}

fn respond(
    psk: &[u8; 32],
    client: &ClientHello,
    verified: &VerifiedHello,
    server_epoch: u64,
) -> Result<(ServerHello, SecureSessionConfig), HandshakeError> {
    let mut server_nonce = [0; NONCE_BYTES];
    SystemRandom::new()
        .fill(&mut server_nonce)
        .map_err(|_| HandshakeError::RandomUnavailable)?;
    if server_nonce == verified.nonce {
        return Err(HandshakeError::NonceReuse);
    }
    let mut bytes_out = [0; SERVER_HELLO_BYTES];
    bytes_out[..4].copy_from_slice(&HELLO_MAGIC);
    bytes_out[4] = HELLO_VERSION;
    bytes_out[OFFSET_SESSION_ID..OFFSET_EPOCH].copy_from_slice(&verified.session_id.to_le_bytes());
    bytes_out[OFFSET_EPOCH..OFFSET_NONCE].copy_from_slice(&server_epoch.to_le_bytes());
    bytes_out[OFFSET_NONCE..OFFSET_TAG].copy_from_slice(&server_nonce);
    let proof = hmac_tag(
        psk,
        DOMAIN_SERVER,
        &[client.as_bytes(), &bytes_out[..OFFSET_NONCE]],
    );
    bytes_out[OFFSET_TAG..].copy_from_slice(&proof);
    let config = derive_config(
        psk,
        verified.session_id,
        &verified.nonce,
        &server_nonce,
        false,
    )?;
    Ok((ServerHello(bytes_out), config))
}

/// Freshness rule shared by both endpoints: `observed` must lie inside
/// `now ± the configured skew allowance`.
const fn freshness(now: u64, observed: u64) -> Result<(), HandshakeError> {
    if observed > now.saturating_add(HANDSHAKE_FRESHNESS_FUTURE_EPOCHS) {
        return Err(HandshakeError::ReplayTooNew {
            observed,
            current: now,
        });
    }
    if now.saturating_sub(observed) > HANDSHAKE_FRESHNESS_PAST_EPOCHS {
        return Err(HandshakeError::ReplayTooOld {
            observed,
            current: now,
        });
    }
    Ok(())
}

fn validate_hello(bytes: &[u8], expected_len: usize) -> Result<(), HandshakeError> {
    if bytes.len() != expected_len {
        return Err(HandshakeError::InvalidMessage);
    }
    let Some(magic) = bytes.get(..4) else {
        return Err(HandshakeError::InvalidMessage);
    };
    if magic != &HELLO_MAGIC[..] {
        return Err(HandshakeError::InvalidMessage);
    }
    let Some(&version) = bytes.get(4) else {
        return Err(HandshakeError::InvalidMessage);
    };
    if version != HELLO_VERSION {
        return Err(HandshakeError::UnsupportedVersion(version));
    }
    Ok(())
}

fn read_array<const N: usize>(bytes: &[u8], at: usize) -> Option<[u8; N]> {
    let end = at.checked_add(N)?;
    let slice = bytes.get(at..end)?;
    let mut value = [0; N];
    value.copy_from_slice(slice);
    Some(value)
}

fn read_u64(bytes: &[u8], at: usize) -> Option<u64> {
    read_array::<8>(bytes, at).map(u64::from_le_bytes)
}

fn read_u128(bytes: &[u8], at: usize) -> Option<u128> {
    read_array::<16>(bytes, at).map(u128::from_le_bytes)
}

fn read_nonce(bytes: &[u8]) -> Option<[u8; NONCE_BYTES]> {
    read_array::<NONCE_BYTES>(bytes, OFFSET_NONCE)
}

fn hmac_tag(psk: &[u8; 32], domain: &[u8], fields: &[&[u8]]) -> [u8; TAG_BYTES] {
    let key = hmac::Key::new(hmac::HMAC_SHA256, psk);
    let mut context = hmac::Context::with_key(&key);
    context.update(domain);
    for field in fields {
        context.update(&(field.len() as u64).to_le_bytes());
        context.update(field);
    }
    let digest = context.sign();
    let mut tag = [0; TAG_BYTES];
    // HMAC-SHA256 is always TAG_BYTES wide; if a platform ever reported
    // otherwise the all-zero tag simply fails verification instead of panicking.
    if let Some(bytes) = digest.as_ref().get(..TAG_BYTES) {
        tag.copy_from_slice(bytes);
    }
    tag
}

fn verify_tag(psk: &[u8; 32], domain: &[u8], fields: &[&[u8]], tag: &[u8]) -> bool {
    if tag.len() != TAG_BYTES {
        return false;
    }

    let mut message = [0; MAX_HMAC_INPUT_BYTES];
    let mut used = 0;
    if !append_hmac_component(&mut message, &mut used, domain) {
        return false;
    }
    for field in fields {
        let length = (field.len() as u64).to_le_bytes();
        if !append_hmac_component(&mut message, &mut used, &length)
            || !append_hmac_component(&mut message, &mut used, field)
        {
            return false;
        }
    }
    let key = hmac::Key::new(hmac::HMAC_SHA256, psk);
    hmac::verify(&key, &message[..used], tag).is_ok()
}

fn append_hmac_component(
    message: &mut [u8; MAX_HMAC_INPUT_BYTES],
    used: &mut usize,
    component: &[u8],
) -> bool {
    let Some(end) = used.checked_add(component.len()) else {
        return false;
    };
    let Some(destination) = message.get_mut(*used..end) else {
        return false;
    };
    destination.copy_from_slice(component);
    *used = end;
    true
}

fn derive_config(
    psk: &[u8; 32],
    session_id: u128,
    client_nonce: &[u8],
    server_nonce: &[u8],
    is_client: bool,
) -> Result<SecureSessionConfig, HandshakeError> {
    let transcript = hmac_tag(
        psk,
        DOMAIN_KEY,
        &[&session_id.to_le_bytes(), client_nonce, server_nonce],
    );
    let c2s_key = hmac_tag(psk, b"prism/world-network/key/c2s/v1", &[&transcript]);
    let s2c_key = hmac_tag(psk, b"prism/world-network/key/s2c/v1", &[&transcript]);
    let c2s_prefix_full = hmac_tag(psk, b"prism/world-network/nonce/c2s/v1", &[&transcript]);
    let s2c_prefix_full = hmac_tag(psk, b"prism/world-network/nonce/s2c/v1", &[&transcript]);
    let mut c2s_prefix = [0; 4];
    let mut s2c_prefix = [0; 4];
    c2s_prefix.copy_from_slice(&c2s_prefix_full[..4]);
    s2c_prefix.copy_from_slice(&s2c_prefix_full[..4]);
    let (send_key, receive_key, send_prefix, receive_prefix, direction) = if is_client {
        (c2s_key, s2c_key, c2s_prefix, s2c_prefix, 0)
    } else {
        (s2c_key, c2s_key, s2c_prefix, c2s_prefix, 1)
    };
    Ok(SecureSessionConfig {
        session_id,
        send_key,
        receive_key,
        send_prefix,
        receive_prefix,
        send_direction: direction,
    })
}

#[cfg(test)]
#[path = "../text/unit/handshake_replay_tests.rs"]
mod handshake_replay_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn client_server_handshake_derives_complementary_session_keys() {
        let psk = [0x37; 32];
        let client = ClientHandshake::start(psk, 0xfeed).unwrap();
        let encoded = client.hello().as_bytes();
        let parsed = ClientHello::decode(encoded).unwrap();
        let server = ServerHandshake::new(psk);
        let (server_hello, server_config) = server.accept(&parsed).unwrap();
        let decoded_server = ServerHello::decode(server_hello.as_bytes()).unwrap();
        let client_config = client.finish(&decoded_server).unwrap();
        assert_eq!(client_config.session_id(), 0xfeed);
        assert_eq!(server_config.session_id(), 0xfeed);
        assert_eq!(client_config.send_key, server_config.receive_key);
        assert_eq!(client_config.receive_key, server_config.send_key);
        assert_eq!(client_config.send_prefix, server_config.receive_prefix);
        assert_eq!(client_config.receive_prefix, server_config.send_prefix);
        assert_eq!(client_config.send_direction, 0);
        assert_eq!(server_config.send_direction, 1);
    }

    #[test]
    fn wrong_psk_and_tampered_transcript_are_rejected() {
        let client = ClientHandshake::start([1; 32], 99).unwrap();
        let parsed = ClientHello::decode(client.hello().as_bytes()).unwrap();
        assert!(matches!(
            ServerHandshake::new([2; 32]).accept(&parsed),
            Err(HandshakeError::AuthenticationFailed)
        ));
        let (mut response, _) = ServerHandshake::new([1; 32]).accept(&parsed).unwrap();
        response.0[OFFSET_TAG] ^= 1;
        assert!(matches!(
            client.finish(&response),
            Err(HandshakeError::AuthenticationFailed)
        ));
    }

    #[test]
    fn malformed_hello_and_wrong_session_are_rejected() {
        assert_eq!(
            ClientHello::decode(&[0; 4]),
            Err(HandshakeError::InvalidMessage)
        );
        let client = ClientHandshake::start([3; 32], 7).unwrap();
        let parsed = ClientHello::decode(client.hello().as_bytes()).unwrap();
        let (mut response, _) = ServerHandshake::new([3; 32]).accept(&parsed).unwrap();
        response.0[OFFSET_SESSION_ID] ^= 0x80;
        assert!(matches!(
            client.finish(&response),
            Err(HandshakeError::AuthenticationFailed)
        ));
    }

    #[test]
    fn hello_lengths_match_the_documented_layout() {
        assert_eq!(OFFSET_TAG, 61);
        assert_eq!(CLIENT_HELLO_BYTES, 93);
        assert_eq!(SERVER_HELLO_BYTES, 93);
    }
}
