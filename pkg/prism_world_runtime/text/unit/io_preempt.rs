//! Unit tests for [`crate::PreemptiveCellIo`], the preemptive admission facade.
//!
//! Invariants under test:
//! * lane selection is a stable total order over `(lane, static score, arrival)`
//!   with request identity as the final tie-break, so identical input produces
//!   an identical admission trace;
//! * a higher lane yields a running leg only through [`CellIo::cancel`], which
//!   the backend observes at a provider chunk boundary, and the abandoned
//!   request is queued again with its caller-visible identity unchanged;
//! * a cancelled request still counts against capacity until its terminal is
//!   consumed, and a late payload after cancellation is suppressed into
//!   `Cancelled` instead of being committed;
//! * the per-request policy record stays inside its 16-byte budget.

use crate::{
    CellIo, CellReadRequest, IoCompletion, PreemptLimits, PreemptPolicy, PreemptiveCellIo,
    RequestId, SubmitError,
};
use alloc::collections::{BTreeMap, VecDeque};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroU64;
use core::task::{Context, Poll, Waker};
use prism_world_stream::{AabbI64, CellManifest, DataLayerMask, GlobalPos, SectorId};

/// First backend leg identity; deliberately far from facade identities so a
/// forged or aliased cancel target would be visible in the trace.
const LEG_BASE: u64 = 1_000;

/// Builds a request tagged with `tag` (carried in `derived_hash`) that asks for
/// `io_bytes` bytes; the provider answers with `io_bytes` copies of the tag.
pub(crate) fn request(tag: u64, priority: u32, io_bytes: u64) -> CellReadRequest {
    CellReadRequest::new(
        CellManifest {
            sector: SectorId::new(0, tag as i64, 0, 0),
            // Documented precondition: a unit AABB is always valid.
            bounds: AabbI64::new(GlobalPos::new(0, 0, 0), GlobalPos::new(1, 1, 1))
                .expect("unit bounds are valid"),
            scene_key: 7,
            content_version: 3,
            derived_hash: tag as u128,
            io_bytes,
            data_layers: DataLayerMask::EMPTY,
        },
        priority,
    )
    .with_byte_offset(tag)
}

/// Test tag of one request, as seen by the provider.
pub(crate) fn tag_of(request: CellReadRequest) -> u64 {
    request.manifest().derived_hash as u64
}

/// One recorded backend interaction, in production order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum Trace {
    /// A leg started for the tagged request.
    Start {
        /// Backend leg identity.
        leg: u64,
        /// Test tag.
        tag: u64,
        /// Priority value carried by the leg.
        priority: u32,
    },
    /// The facade cancelled a leg.
    Cancel {
        /// Backend leg identity.
        leg: u64,
    },
    /// A leg produced a terminal.
    Finish {
        /// Backend leg identity.
        leg: u64,
        /// Test tag.
        tag: u64,
        /// Whether the terminal was a cancellation.
        cancelled: bool,
    },
}

/// One running leg of the mock provider.
struct Leg {
    tag: u64,
    request: CellReadRequest,
    remaining: u32,
    cancelled: bool,
}

/// Deterministic in-memory backend.
///
/// One `poll_completion` call advances the oldest leg by exactly one provider
/// chunk, which models "a cancellation is only observable at a chunk boundary":
/// a cancelled leg never emits a payload, and a leg that reaches its last chunk
/// emits exactly `io_bytes` tag bytes. Backend leg identities start at
/// [`LEG_BASE`], so they can never alias a facade identity.
pub(crate) struct MockIo {
    next_leg: u64,
    chunks: u32,
    legs: BTreeMap<u64, Leg>,
    order: VecDeque<u64>,
    trace: Vec<Trace>,
    payloads: BTreeMap<u64, Vec<u8>>,
    honour_cancel: bool,
    reject_next: bool,
    waker: Option<Waker>,
}

impl MockIo {
    /// Creates a backend whose legs need `chunks` polls each.
    pub(crate) fn new(chunks: u32) -> Self {
        Self {
            next_leg: LEG_BASE,
            chunks: chunks.max(1),
            legs: BTreeMap::new(),
            order: VecDeque::new(),
            trace: Vec::new(),
            payloads: BTreeMap::new(),
            honour_cancel: true,
            reject_next: false,
            waker: None,
        }
    }

    /// Makes the provider finish a leg even after the facade cancelled it.
    pub(crate) fn ignoring_cancel(mut self) -> Self {
        self.honour_cancel = false;
        self
    }

    /// Returns the recorded trace.
    pub(crate) fn trace(&self) -> &[Trace] {
        &self.trace
    }

    /// Returns how many legs started.
    pub(crate) fn starts(&self) -> usize {
        self.trace
            .iter()
            .filter(|entry| matches!(entry, Trace::Start { .. }))
            .count()
    }

    /// Returns how many legs retired with a payload.
    pub(crate) fn completions(&self) -> usize {
        self.trace
            .iter()
            .filter(|entry| {
                matches!(
                    entry,
                    Trace::Finish {
                        cancelled: false,
                        ..
                    }
                )
            })
            .count()
    }

    /// Returns how many legs retired through cancellation.
    pub(crate) fn cancellations(&self) -> usize {
        self.trace
            .iter()
            .filter(|entry| {
                matches!(
                    entry,
                    Trace::Finish {
                        cancelled: true,
                        ..
                    }
                )
            })
            .count()
    }

    /// Returns how many legs the facade cancelled.
    pub(crate) fn cancel_calls(&self) -> usize {
        self.trace
            .iter()
            .filter(|entry| matches!(entry, Trace::Cancel { .. }))
            .count()
    }

    /// Returns the start order as tags.
    pub(crate) fn start_order(&self) -> Vec<u64> {
        self.trace
            .iter()
            .filter_map(|entry| match entry {
                Trace::Start { tag, .. } => Some(*tag),
                _ => None,
            })
            .collect()
    }

    /// Returns the start order as carried priority values.
    pub(crate) fn start_priorities(&self) -> Vec<u32> {
        self.trace
            .iter()
            .filter_map(|entry| match entry {
                Trace::Start { priority, .. } => Some(*priority),
                _ => None,
            })
            .collect()
    }

    /// Returns how many legs started before the first leg of `tag`.
    pub(crate) fn starts_before(&self, tag: u64) -> Option<usize> {
        let mut count = 0;
        for entry in &self.trace {
            match entry {
                Trace::Start { tag: current, .. } if *current == tag => return Some(count),
                Trace::Start { .. } => count += 1,
                _ => {}
            }
        }
        None
    }

    /// Returns how many cancellations the request tagged `tag` suffered.
    pub(crate) fn cancellations_of(&self, tag: u64) -> usize {
        let mut legs = Vec::new();
        for entry in &self.trace {
            if let Trace::Start {
                leg, tag: current, ..
            } = entry
                && *current == tag
            {
                legs.push(*leg);
            }
        }
        self.trace
            .iter()
            .filter(|entry| match entry {
                Trace::Cancel { leg } => legs.contains(leg),
                _ => false,
            })
            .count()
    }

    /// Returns the payload the provider delivered for `tag`, if any.
    pub(crate) fn payload(&self, tag: u64) -> Option<&Vec<u8>> {
        self.payloads.get(&tag)
    }
}

impl CellIo for MockIo {
    type Error = &'static str;

    fn submit(&mut self, request: CellReadRequest) -> Result<RequestId, SubmitError> {
        if self.reject_next {
            self.reject_next = false;
            return Err(SubmitError::Provider {
                message: String::from("mock rejection"),
            });
        }
        let Some(raw) = NonZeroU64::new(self.next_leg) else {
            return Err(SubmitError::RequestIdExhausted);
        };
        let leg = raw.get();
        self.next_leg = self.next_leg.saturating_add(1);
        self.trace.push(Trace::Start {
            leg,
            tag: tag_of(request),
            priority: request.priority(),
        });
        self.order.push_back(leg);
        self.legs.insert(
            leg,
            Leg {
                tag: tag_of(request),
                request,
                remaining: self.chunks,
                cancelled: false,
            },
        );
        Ok(RequestId::new(raw))
    }

    fn cancel(&mut self, id: RequestId) -> bool {
        let Some(leg) = self.legs.get_mut(&id.get()) else {
            return false;
        };
        if self.honour_cancel {
            leg.cancelled = true;
        }
        self.trace.push(Trace::Cancel { leg: id.get() });
        if let Some(waker) = self.waker.take() {
            waker.wake();
        }
        true
    }

    fn in_flight(&self) -> usize {
        self.legs.len()
    }

    fn poll_completion(
        &mut self,
        cx: &mut Context<'_>,
    ) -> Poll<Result<IoCompletion<Self::Error>, Self::Error>> {
        self.waker = Some(cx.waker().clone());
        let Some(&leg) = self.order.front() else {
            return Poll::Pending;
        };
        let Some(entry) = self.legs.get_mut(&leg) else {
            self.order.pop_front();
            return Poll::Pending;
        };
        if entry.cancelled {
            let Some(entry) = self.legs.remove(&leg) else {
                return Poll::Pending;
            };
            self.order.pop_front();
            self.trace.push(Trace::Finish {
                leg,
                tag: entry.tag,
                cancelled: true,
            });
            let Some(id) = NonZeroU64::new(leg).map(RequestId::new) else {
                return Poll::Pending;
            };
            return Poll::Ready(Ok(IoCompletion::Cancelled {
                request_id: id,
                request: entry.request,
            }));
        }
        if entry.remaining > 1 {
            entry.remaining -= 1;
            return Poll::Pending;
        }
        let Some(entry) = self.legs.remove(&leg) else {
            return Poll::Pending;
        };
        self.order.pop_front();
        self.trace.push(Trace::Finish {
            leg,
            tag: entry.tag,
            cancelled: false,
        });
        let bytes = vec![entry.tag as u8; entry.request.manifest().io_bytes as usize];
        self.payloads.insert(entry.tag, bytes.clone());
        let Some(id) = NonZeroU64::new(leg).map(RequestId::new) else {
            return Poll::Pending;
        };
        Poll::Ready(Ok(IoCompletion::Completed {
            request_id: id,
            request: entry.request,
            bytes,
        }))
    }
}

/// Polls `facade` up to `steps` times and collects every delivered terminal.
pub(crate) fn drain(
    facade: &mut PreemptiveCellIo<MockIo>,
    steps: usize,
) -> Vec<IoCompletion<&'static str>> {
    let waker = Waker::noop().clone();
    let mut context = Context::from_waker(&waker);
    let mut events = Vec::new();
    for _ in 0..steps {
        match facade.poll_completion(&mut context) {
            Poll::Ready(Ok(completion)) => events.push(completion),
            Poll::Ready(Err(_)) => break,
            // `Pending` only means "poll again": the driver keeps polling so a
            // provider that needs several chunks still reaches its terminal.
            Poll::Pending => {}
        }
    }
    events
}

/// Polls `facade` until `done` reports true or `steps` polls were spent, and
/// collects every terminal delivered meanwhile.
pub(crate) fn drain_until(
    facade: &mut PreemptiveCellIo<MockIo>,
    steps: usize,
    done: impl Fn(&PreemptiveCellIo<MockIo>) -> bool,
) -> Vec<IoCompletion<&'static str>> {
    let waker = Waker::noop().clone();
    let mut context = Context::from_waker(&waker);
    let mut events = Vec::new();
    for _ in 0..steps {
        if done(facade) {
            break;
        }
        match facade.poll_completion(&mut context) {
            Poll::Ready(Ok(completion)) => events.push(completion),
            Poll::Ready(Err(_)) => break,
            Poll::Pending => {}
        }
    }
    events
}

/// Polls `facade` once.
pub(crate) fn poll_once(
    facade: &mut PreemptiveCellIo<MockIo>,
) -> Poll<Result<IoCompletion<&'static str>, &'static str>> {
    let waker = Waker::noop().clone();
    let mut context = Context::from_waker(&waker);
    facade.poll_completion(&mut context)
}

#[test]
fn slot_policy_state_is_sixteen_bytes() {
    // The admission policy must add at most 16 bytes per outstanding request.
    assert_eq!(core::mem::size_of::<crate::io_preempt::Slot>(), 16);
}

#[test]
fn lane_ladder_orders_waiting_requests() {
    // A single-window facade keeps every later request waiting, so the recorded
    // start order is exactly the admission order: lane first, then static score,
    // then arrival. The running request is the most urgent one, which keeps this
    // assertion free of preemption side effects.
    let mut facade = PreemptiveCellIo::new(MockIo::new(1), PreemptLimits::new(8, 1));
    for (tag, priority) in [(1_u64, 200_u32), (2, 0), (3, 40), (4, 0), (5, 100), (6, 40)] {
        assert!(facade.submit(request(tag, priority, 4)).is_ok());
    }
    assert_eq!(facade.waiting_len(), 5);
    let events = drain(&mut facade, 16);
    assert_eq!(events.len(), 6);
    let io = facade.into_inner();
    assert_eq!(io.start_order(), vec![1, 5, 3, 6, 2, 4]);
    assert_eq!(io.start_priorities(), vec![200, 100, 40, 40, 0, 0]);
    assert_eq!(io.cancel_calls(), 0);
}

#[test]
fn chunk_boundary_preemption_restarts_the_low_lane_request() {
    // The low lane leg needs three chunks, so a preemption cannot complete it:
    // the provider reports a cancellation at the next chunk boundary, the facade
    // queues the same logical request again, and the restarted read returns the
    // complete cell. The preemption itself never reaches the caller.
    let mut facade = PreemptiveCellIo::new(MockIo::new(3), PreemptLimits::new(8, 1));
    let Ok(low) = facade.submit(request(1, 0, 6)) else {
        return;
    };
    assert!(matches!(poll_once(&mut facade), Poll::Pending));
    let Ok(high) = facade.submit(request(2, 200, 6)) else {
        return;
    };
    assert_eq!(facade.stats().preemptions, 1);
    let events = drain(&mut facade, 16);
    assert_eq!(events.len(), 2);
    assert_eq!(
        events
            .iter()
            .filter(|event| event.request_id() == low)
            .count(),
        1
    );
    assert!(events.iter().any(|event| event.request_id() == low
        && matches!(event, IoCompletion::Completed { bytes, .. } if bytes.len() == 6)));
    assert!(events.iter().any(|event| event.request_id() == high));
    let io = facade.into_inner();
    assert_eq!(io.cancellations(), 1);
    assert_eq!(io.completions(), 2);
    assert_eq!(io.cancellations_of(1), 1);
    assert_eq!(io.starts(), 3);
    assert_eq!(io.payload(1).map(Vec::len), Some(6));
    assert!(io
        .trace()
        .iter()
        .any(|entry| matches!(entry, Trace::Cancel { leg } if *leg == LEG_BASE)));
}

#[test]
fn late_payload_after_cancel_is_suppressed() {
    // A provider may finish a leg it was asked to cancel. The facade must not
    // commit that payload: the caller sees `Cancelled` and capacity is released.
    let mut facade =
        PreemptiveCellIo::new(MockIo::new(1).ignoring_cancel(), PreemptLimits::new(4, 2));
    let Ok(id) = facade.submit(request(7, 0, 3)) else {
        return;
    };
    assert_eq!(facade.len(), 1);
    assert!(facade.cancel(id));
    assert_eq!(facade.in_flight(), 1);
    let events = drain(&mut facade, 4);
    assert_eq!(events.len(), 1);
    assert!(matches!(
        events.first(),
        Some(IoCompletion::Cancelled { request_id, .. }) if *request_id == id
    ));
    assert_eq!(facade.in_flight(), 0);
    let io = facade.into_inner();
    assert_eq!(io.completions(), 1);
    assert_eq!(io.cancellations(), 0);
}

#[test]
fn cancelled_waiting_request_holds_capacity_until_consumed() {
    // Terminal-before-consume accounting: a cancelled request still occupies a
    // capacity slot until its terminal is polled, and refusing a submission is
    // reported as bounded backpressure rather than a silent drop.
    let mut facade = PreemptiveCellIo::new(MockIo::new(2), PreemptLimits::new(2, 1));
    let Ok(first) = facade.submit(request(1, 0, 2)) else {
        return;
    };
    let Ok(second) = facade.submit(request(2, 0, 2)) else {
        return;
    };
    assert_eq!(facade.in_flight(), 2);
    assert_eq!(
        facade.submit(request(3, 0, 2)).err(),
        Some(SubmitError::Backpressure { capacity: 2 })
    );
    assert!(facade.cancel(second));
    assert_eq!(facade.in_flight(), 2);
    let Poll::Ready(Ok(completion)) = poll_once(&mut facade) else {
        return;
    };
    assert_eq!(completion.request_id(), second);
    assert!(matches!(completion, IoCompletion::Cancelled { .. }));
    assert_eq!(facade.in_flight(), 1);
    assert!(facade.submit(request(3, 0, 2)).is_ok());
    assert_eq!(facade.in_flight(), 2);
    assert!(facade.cancel(first));
    assert_eq!(facade.in_flight(), 2);
}

#[test]
fn preemption_never_targets_a_more_urgent_leg() {
    // A low lane arrival must not disturb a critical read: the victim search
    // compares effective lanes, so no cancel is issued at all.
    let mut facade = PreemptiveCellIo::new(MockIo::new(2), PreemptLimits::new(8, 1));
    for tag in 1..3 {
        assert!(facade
            .submit(request(tag, if tag == 1 { 200 } else { 0 }, 4))
            .is_ok());
    }
    assert_eq!(facade.stats().preemptions, 0);
    let events = drain(&mut facade, 8);
    assert_eq!(events.len(), 2);
    let io = facade.into_inner();
    assert_eq!(io.cancel_calls(), 0);
    assert_eq!(io.completions(), 2);
}

#[test]
fn credit_ceiling_stops_repeated_preemption() {
    // Credits are promotion steps: after `max_credits` preemptions the low lane
    // request is as urgent as Critical and can no longer be a victim, so a
    // continuous flood cannot restart it forever.
    let credits = 2_u8;
    let policy = PreemptPolicy::new(crate::LaneThresholds::default(), 8, credits);
    let mut facade =
        PreemptiveCellIo::new(MockIo::new(2), PreemptLimits::new(8, 1)).with_policy(policy);
    let Ok(low) = facade.submit(request(1, 0, 2)) else {
        return;
    };
    let mut events = Vec::new();

    // Let the low leg reach its second chunk so a preemption loses real work.
    assert!(matches!(poll_once(&mut facade), Poll::Pending));

    // First flood: preemption one, then the low request waits behind the flood
    // until the flood retires and it is admitted again with one credit.
    assert!(facade.submit(request(2, 200, 2)).is_ok());
    events.extend(drain_until(&mut facade, 32, |facade| {
        facade.stats().preemptions == 1 && facade.stats().restarts == 1
    }));
    assert_eq!(facade.stats().preemptions, 1);
    assert_eq!(facade.stats().restarts, 1);
    events.extend(drain_until(&mut facade, 32, |facade| {
        facade.waiting_len() == 0 && facade.len() == 1
    }));
    assert_eq!(facade.effective_lane_of(low), Some(crate::IoLane::Urgent));

    // Second flood: the promoted request is still the least urgent active leg,
    // so it is preempted once more and reaches the credit ceiling.
    assert!(facade.submit(request(3, 200, 2)).is_ok());
    events.extend(drain_until(&mut facade, 32, |facade| {
        facade.stats().preemptions == 2 && facade.stats().restarts == 2
    }));
    events.extend(drain_until(&mut facade, 32, |facade| {
        facade.waiting_len() == 0 && facade.len() == 1
    }));
    assert_eq!(facade.effective_lane_of(low), Some(crate::IoLane::Critical));

    // Third flood: the ceiling makes the request immune, so the flood waits
    // instead of preempting, and the bound holds no matter how long it lasts.
    for tag in 4..9 {
        assert!(facade.submit(request(tag, 200, 2)).is_ok());
    }
    events.extend(drain(&mut facade, 48));
    assert_eq!(facade.stats().preemptions, u64::from(credits));
    assert_eq!(facade.stats().restarts, credits.into());
    assert!(events.iter().any(|event| event.request_id() == low));
    let io = facade.into_inner();
    assert_eq!(io.cancellations_of(1), usize::from(credits));
    assert_eq!(io.completions(), 8);
    assert_eq!(io.payload(1).map(Vec::len), Some(2));
}

#[test]
fn identical_input_repeats_the_same_trace() {
    // Determinism: no hash-ordered container and no identity tie-break outside
    // the packed key, so two runs over the same submissions and cancellations
    // must produce identical traces, counters and delivered identities.
    fn run() -> (Vec<Trace>, Snapshot) {
        let mut facade = PreemptiveCellIo::new(MockIo::new(2), PreemptLimits::new(6, 2));
        let mut ids = Vec::new();
        for (tag, priority) in [(1_u64, 0_u32), (2, 200), (3, 40), (4, 0), (5, 200), (6, 40)] {
            if let Ok(id) = facade.submit(request(tag, priority, 2)) {
                ids.push((tag, id));
            }
        }
        let _ = drain(&mut facade, 1);
        if let Some((_, id)) = ids.iter().find(|(tag, _)| *tag == 4) {
            let _ = facade.cancel(*id);
        }
        let events = drain(&mut facade, 12);
        let stats = facade.stats();
        let snapshot = Snapshot {
            admissions: stats.admissions,
            preemptions: stats.preemptions,
            restarts: stats.restarts,
            reservations: stats.reservations,
            events: events
                .iter()
                .map(|event| event.request_id().get())
                .collect(),
        };
        (facade.into_inner().trace().to_vec(), snapshot)
    }
    let first = run();
    let second = run();
    assert_eq!(first.0, second.0);
    assert_eq!(first.1, second.1);
    assert!(!first.0.is_empty());
    assert!(first.1.preemptions > 0);
}

/// Comparable snapshot of the facade counters plus the delivered identities.
#[derive(Debug, Eq, PartialEq)]
struct Snapshot {
    admissions: u64,
    preemptions: u64,
    restarts: u64,
    reservations: u64,
    events: Vec<u64>,
}

#[test]
fn backend_rejection_keeps_the_request_queued() {
    // A rejected leg must not lose the request: it stays in its lane, the
    // rejection is counted, and the next admission attempt starts it again.
    let mut backend = MockIo::new(1);
    backend.reject_next = true;
    let mut facade = PreemptiveCellIo::new(backend, PreemptLimits::new(4, 1));
    let Ok(id) = facade.submit(request(1, 0, 2)) else {
        return;
    };
    assert_eq!(facade.stats().rejected_legs, 1);
    assert_eq!(facade.waiting_len(), 1);
    let events = drain(&mut facade, 4);
    assert_eq!(events.len(), 1);
    assert_eq!(events.first().map(IoCompletion::request_id), Some(id));
    assert_eq!(facade.stats().admissions, 1);
}

#[test]
fn cancelling_an_unknown_identity_is_a_no_op() {
    // The facade owns the identity space: an id it never issued cannot cancel a
    // leg, which is what stops one provider or caller from forging another
    // request's cancellation.
    let mut facade = PreemptiveCellIo::new(MockIo::new(2), PreemptLimits::new(4, 2));
    let Ok(id) = facade.submit(request(1, 0, 2)) else {
        return;
    };
    let Some(other) = NonZeroU64::new(id.get().saturating_add(100)) else {
        return;
    };
    assert!(!facade.cancel(RequestId::new(other)));
    assert_eq!(facade.in_flight(), 1);
    let events = drain(&mut facade, 4);
    assert_eq!(events.len(), 1);
    let io = facade.into_inner();
    assert_eq!(io.cancel_calls(), 0);
    assert!(io.trace().iter().all(|entry| match entry {
        Trace::Start { leg, .. } | Trace::Cancel { leg } => *leg >= LEG_BASE,
        Trace::Finish { leg, .. } => *leg >= LEG_BASE,
    }));
}

#[cfg(feature = "tasks")]
mod shared {
    use super::{drain, request, MockIo, Trace};
    use crate::{
        CellIo, CellReadRequest, PreemptLimits, PreemptPolicy, PreemptiveCellIo, PriorityCellIo,
        RequestId, SubmitError,
    };
    use prism_tasks::{Priority, PriorityCell};
    use std::sync::Arc;

    impl PriorityCellIo for MockIo {
        fn submit_with_priority(
            &mut self,
            request: CellReadRequest,
            priority: Arc<PriorityCell>,
        ) -> Result<RequestId, SubmitError> {
            let id = self.submit(request)?;
            // Record the live priority the facade forwarded this leg with.
            if let Some(Trace::Start {
                priority: recorded, ..
            }) = self.trace.last_mut()
            {
                *recorded = priority.get() as u32;
            }
            Ok(id)
        }
    }

    #[test]
    fn shared_priority_boost_reorders_a_waiting_request() {
        // The live cell is sampled when a request is admitted, so a boost after
        // submission still moves the request ahead of a critical flood, and the
        // retained Arc is forwarded on the restart after a preemption.
        let limits = PreemptLimits::new(8, 1);
        let mut facade = PreemptiveCellIo::with_shared_priority(MockIo::new(1), limits)
            .with_policy(PreemptPolicy::new(crate::LaneThresholds::default(), 64, 2));
        assert!(facade.retains_priority());
        let cell = Arc::new(PriorityCell::new(Priority::Normal));
        let Ok(low) = facade.submit_with_priority(request(1, 0, 2), Arc::clone(&cell)) else {
            return;
        };
        for tag in 2..6 {
            let other = Arc::new(PriorityCell::new(Priority::Critical));
            assert!(facade
                .submit_with_priority(request(tag, 0, 2), other)
                .is_ok());
        }
        assert_eq!(facade.stats().preemptions, 1);
        cell.boost_to(Priority::Critical);
        assert_eq!(facade.effective_lane_of(low), Some(crate::IoLane::Critical));
        let events = drain(&mut facade, 16);
        assert_eq!(events.len(), 5);
        let io = facade.into_inner();
        assert!(io.start_priorities().contains(&(Priority::Critical as u32)));
    }

    #[test]
    fn plain_submission_on_a_shared_facade_still_works() {
        // A shared facade must also carry requests submitted without a cell: the
        // backend leg is started through the plain path and never loses the
        // request.
        let limits = PreemptLimits::new(4, 2);
        let mut facade = PreemptiveCellIo::with_shared_priority(MockIo::new(1), limits);
        let Ok(id) = facade.submit(request(1, 0, 2)) else {
            return;
        };
        let events = drain(&mut facade, 4);
        assert_eq!(events.len(), 1);
        assert_eq!(
            events.first().map(crate::IoCompletion::request_id),
            Some(id)
        );
    }

    #[test]
    fn shared_submission_requires_retention() {
        // A facade built for plain backends must refuse a shared submission
        // instead of silently dropping the retained cell.
        let mut facade = PreemptiveCellIo::new(MockIo::new(1), PreemptLimits::new(4, 1));
        let cell = Arc::new(PriorityCell::new(Priority::High));
        assert!(matches!(
            facade.submit_with_priority(request(1, 0, 2), cell),
            Err(SubmitError::Provider { .. })
        ));
        assert!(facade.is_empty());
    }
}
