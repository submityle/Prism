//! Four-dimensional exchange budget and backpressure.
//!
//! The dimensions answer four different questions, and mixing any two of them
//! lets one kind of overrun hide behind another:
//!
//! | field | question | unit |
//! |---|---|---|
//! | `max_in_flight` | how many exchanges may be outstanding at once | exchanges |
//! | `max_bytes` | how large may one exchange be, in either direction | bytes |
//! | `max_requests` | how many exchanges may a session spend | exchanges |
//! | `max_total_bytes` | how many bytes may a session move | bytes |
//!
//! Every check happens before the exchange it guards, so a refusal is observable
//! without having performed any I/O. A zero bound is a misconfiguration, not
//! "unlimited", following the same convention as
//! [`ExecutionBounds`](crate::resources::ExecutionBounds): a caller that forgot
//! to set a limit should be told, not silently given an unbounded session.

use core::fmt;

/// The four limits of a remote-cache session.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RemoteCacheBudget {
    /// Maximum exchanges outstanding at one time.
    pub max_in_flight: usize,
    /// Maximum bytes in either direction for a single exchange.
    pub max_bytes: u64,
    /// Maximum exchanges a session may perform.
    pub max_requests: u64,
    /// Maximum bytes a session may move, both directions together.
    pub max_total_bytes: u64,
}

impl RemoteCacheBudget {
    /// A budget that never refuses. Usable only as an explicit opt-out; every
    /// limit is still finite so accounting cannot overflow.
    pub const UNLIMITED: Self = Self {
        max_in_flight: usize::MAX,
        max_bytes: u64::MAX,
        max_requests: u64::MAX,
        max_total_bytes: u64::MAX,
    };

    /// Rejects a zeroed bound, naming the first offending field in declaration
    /// order so the reported reason does not depend on hash order.
    pub fn checked(self) -> Result<Self, RemoteCacheConfigError> {
        if self.max_in_flight == 0 {
            return Err(RemoteCacheConfigError::ZeroInFlight);
        }
        if self.max_bytes == 0 {
            return Err(RemoteCacheConfigError::ZeroExchangeBytes);
        }
        if self.max_requests == 0 {
            return Err(RemoteCacheConfigError::ZeroRequests);
        }
        if self.max_total_bytes == 0 {
            return Err(RemoteCacheConfigError::ZeroTotalBytes);
        }
        Ok(self)
    }
}

impl Default for RemoteCacheBudget {
    fn default() -> Self {
        Self::UNLIMITED
    }
}

/// Why a budget was rejected as configuration rather than as a request.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RemoteCacheConfigError {
    /// `max_in_flight` was zero.
    ZeroInFlight,
    /// `max_bytes` was zero.
    ZeroExchangeBytes,
    /// `max_requests` was zero.
    ZeroRequests,
    /// `max_total_bytes` was zero.
    ZeroTotalBytes,
}

impl fmt::Display for RemoteCacheConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroInFlight => f.write_str("remote cache budget has max_in_flight = 0"),
            Self::ZeroExchangeBytes => f.write_str("remote cache budget has max_bytes = 0"),
            Self::ZeroRequests => f.write_str("remote cache budget has max_requests = 0"),
            Self::ZeroTotalBytes => f.write_str("remote cache budget has max_total_bytes = 0"),
        }
    }
}

impl std::error::Error for RemoteCacheConfigError {}

/// Bytes one exchange is expected to move in each direction.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ExchangeCost {
    /// Bytes the client sends.
    pub request_bytes: u64,
    /// Bytes the client expects the peer to send.
    pub response_bytes: u64,
}

impl ExchangeCost {
    /// Builds a cost from the two directions.
    #[must_use]
    pub const fn new(request_bytes: u64, response_bytes: u64) -> Self {
        Self {
            request_bytes,
            response_bytes,
        }
    }

    /// Total bytes moved by this exchange.
    #[must_use]
    pub const fn wire_bytes(self) -> u64 {
        self.request_bytes.saturating_add(self.response_bytes)
    }

    /// Largest single direction, which is what [`RemoteCacheBudget::max_bytes`]
    /// bounds.
    #[must_use]
    pub const fn peak_bytes(self) -> u64 {
        if self.request_bytes > self.response_bytes {
            self.request_bytes
        } else {
            self.response_bytes
        }
    }
}

/// Which dimension a request would have exceeded.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BudgetError {
    /// More exchanges were planned than may be outstanding at once.
    ExceedsInFlight {
        /// Exchanges the batch wanted to perform.
        planned: usize,
        /// Limit.
        limit: usize,
    },
    /// One exchange is larger than a single exchange may be.
    ExceedsExchangeBytes {
        /// Peak bytes of the offending exchange.
        exchange: u64,
        /// Limit.
        limit: u64,
    },
    /// The session would exceed its exchange allowance.
    ExceedsRequests {
        /// Requests asked for, including those already spent.
        requested: u64,
        /// Limit.
        limit: u64,
    },
    /// The session would exceed its byte allowance.
    ExceedsTotalBytes {
        /// Bytes asked for, including those already moved.
        requested: u64,
        /// Limit.
        limit: u64,
    },
}

impl fmt::Display for BudgetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ExceedsInFlight { planned, limit } => write!(
                f,
                "remote cache batch wants {planned} exchanges in flight, limit is {limit}"
            ),
            Self::ExceedsExchangeBytes { exchange, limit } => write!(
                f,
                "remote cache exchange moves {exchange} bytes in one direction, limit is {limit}"
            ),
            Self::ExceedsRequests { requested, limit } => write!(
                f,
                "remote cache session would perform {requested} exchanges, limit is {limit}"
            ),
            Self::ExceedsTotalBytes { requested, limit } => write!(
                f,
                "remote cache session would move {requested} bytes, limit is {limit}"
            ),
        }
    }
}

impl std::error::Error for BudgetError {}

/// What a session has spent so far.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct BudgetUsage {
    /// Exchanges performed.
    pub requests: u64,
    /// Bytes moved, both directions together.
    pub bytes: u64,
}

/// A budget plus the running totals it is checked against.
///
/// The ledger only ever grows on [`Self::charge`], and `charge` validates before
/// it mutates, so a refused charge leaves `usage` exactly as it was.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BudgetLedger {
    budget: RemoteCacheBudget,
    usage: BudgetUsage,
}

impl BudgetLedger {
    /// Validates and adopts a budget.
    pub fn new(budget: RemoteCacheBudget) -> Result<Self, RemoteCacheConfigError> {
        Ok(Self {
            budget: budget.checked()?,
            usage: BudgetUsage::default(),
        })
    }

    /// The adopted budget.
    #[must_use]
    pub const fn budget(self) -> RemoteCacheBudget {
        self.budget
    }

    /// Totals spent so far.
    #[must_use]
    pub const fn usage(self) -> BudgetUsage {
        self.usage
    }

    /// Whether a batch of this size may be performed at all.
    ///
    /// All four dimensions are checked against the cost of the whole batch, and
    /// every check runs before the caller performs any exchange. `in_flight` is
    /// treated as "exchanges this batch performs", because a session performs a
    /// planned batch sequentially and never overlaps two of its own steps.
    pub fn admit_batch(&self, costs: &[ExchangeCost]) -> Result<(), BudgetError> {
        if costs.len() > self.budget.max_in_flight {
            return Err(BudgetError::ExceedsInFlight {
                planned: costs.len(),
                limit: self.budget.max_in_flight,
            });
        }
        for cost in costs {
            if cost.peak_bytes() > self.budget.max_bytes {
                return Err(BudgetError::ExceedsExchangeBytes {
                    exchange: cost.peak_bytes(),
                    limit: self.budget.max_bytes,
                });
            }
        }
        let requests = u64::try_from(costs.len())
            .unwrap_or(u64::MAX)
            .saturating_add(self.usage.requests);
        if requests > self.budget.max_requests {
            return Err(BudgetError::ExceedsRequests {
                requested: requests,
                limit: self.budget.max_requests,
            });
        }
        let mut bytes = self.usage.bytes;
        for cost in costs {
            bytes = bytes.saturating_add(cost.wire_bytes());
        }
        if bytes > self.budget.max_total_bytes {
            return Err(BudgetError::ExceedsTotalBytes {
                requested: bytes,
                limit: self.budget.max_total_bytes,
            });
        }
        Ok(())
    }

    /// Charges one exchange, refusing before the totals move.
    ///
    /// A caller that admitted the whole batch up front cannot normally reach the
    /// refusal; it exists so that an unplanned exchange is still bounded.
    pub fn charge(&mut self, cost: ExchangeCost) -> Result<(), BudgetError> {
        self.admit_batch(std::slice::from_ref(&cost))?;
        self.usage.requests = self.usage.requests.saturating_add(1);
        self.usage.bytes = self.usage.bytes.saturating_add(cost.wire_bytes());
        Ok(())
    }
}
