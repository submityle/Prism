//! Deterministic, thread-local test faults at real publication I/O boundaries.
//! Compiled only into unit tests; no production switches or global fault state.

use std::cell::RefCell;
use std::io;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::rc::Rc;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Point {
    ImmutableWrite,
    ImmutableSync,
    ImmutableReplace,
    PointerWrite,
    PointerSync,
    PointerReplace,
    DirectorySync,
    JournalWrite,
    JournalPartialWrite,
    JournalSync,
}

struct Failure {
    path: PathBuf,
    point: Point,
    skip: usize,
    triggered: bool,
}

struct Session {
    failure: Option<Failure>,
    events: Vec<(PathBuf, Point)>,
}

thread_local! {
    static SESSION: RefCell<Option<Session>> = const { RefCell::new(None) };
}

/// Cannot cross threads: the guard owns only the current thread's fault scope.
pub(crate) struct FaultGuard(PhantomData<Rc<()>>);

impl FaultGuard {
    pub(crate) fn trace() -> Self {
        SESSION.with_borrow_mut(|slot| {
            assert!(slot.is_none(), "publication fault scopes must not nest");
            *slot = Some(Session {
                failure: None,
                events: Vec::new(),
            });
        });
        Self(PhantomData)
    }

    pub(crate) fn fail(path: impl Into<PathBuf>, point: Point, skip: usize) -> Self {
        let guard = Self::trace();
        SESSION.with_borrow_mut(|slot| {
            slot.as_mut().unwrap().failure = Some(Failure {
                path: path.into(),
                point,
                skip,
                triggered: false,
            });
        });
        guard
    }

    pub(crate) fn events(&self) -> Vec<(PathBuf, Point)> {
        SESSION.with_borrow(|slot| slot.as_ref().unwrap().events.clone())
    }

    pub(crate) fn assert_triggered(&self) {
        SESSION.with_borrow(|slot| {
            assert!(
                slot.as_ref().unwrap().failure.as_ref().unwrap().triggered,
                "configured publication I/O fault was not exercised"
            );
        });
    }
}

impl Drop for FaultGuard {
    fn drop(&mut self) {
        SESSION.with_borrow_mut(|slot| {
            slot.take();
        });
    }
}

pub(crate) fn check(path: &Path, point: Point) -> io::Result<()> {
    SESSION.with_borrow_mut(|slot| {
        let Some(session) = slot else {
            return Ok(());
        };
        session.events.push((path.to_path_buf(), point));
        let Some(failure) = session.failure.as_mut() else {
            return Ok(());
        };
        if failure.triggered || failure.path != path || failure.point != point {
            return Ok(());
        }
        if failure.skip != 0 {
            failure.skip -= 1;
            return Ok(());
        }
        failure.triggered = true;
        Err(io::Error::other(format!(
            "injected publication I/O failure: {point:?}"
        )))
    })
}
