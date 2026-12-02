//! Retirement of externally imported trace objects follows graph ownership.
//!
//! The mutable producer may disappear before declaration, recording or queue
//! completion. Its final resource batch transfers here, while graph pins keep
//! the batch alive. This is a lifetime owner, not proof that upload bytes are
//! immutable or that GPU completion has happened.

use std::sync::Mutex;

type Cleanup = Box<dyn FnOnce() + Send>;

#[derive(Default)]
pub(super) struct TraceResourceLifetime {
    cleanup: Mutex<Option<Cleanup>>,
}

impl TraceResourceLifetime {
    // Only producer teardown takes this lock; graph declaration/preparation
    // merely clone an Arc and never lock the resource batch.
    pub fn retire(&self, cleanup: Cleanup) {
        *self
            .cleanup
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(cleanup);
    }
}

impl Drop for TraceResourceLifetime {
    fn drop(&mut self) {
        if let Some(cleanup) = self
            .cleanup
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        {
            cleanup();
        }
    }
}
