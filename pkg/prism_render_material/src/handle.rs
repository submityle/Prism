use prism_render_architecture::{
    abi::GenerationalHandle,
    gpu_scene::{GpuCompletionValue, SceneHandleAllocator, SceneHandleError},
};

pub type MaterialHandleError = SceneHandleError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MaterialCapacityError {
    pub max_materials: u32,
}

pub struct MaterialHandleAllocator {
    inner: SceneHandleAllocator,
}

impl MaterialHandleAllocator {
    pub fn new(max_materials: u32) -> Self {
        Self {
            // Scene slot zero is reserved; material capacity counts only live
            // materials and therefore excludes that placeholder slot.
            inner: SceneHandleAllocator::new(
                max_materials
                    .checked_add(1)
                    .expect("material capacity exceeds scene handle slot space"),
            ),
        }
    }

    pub fn allocate(&mut self) -> Result<GenerationalHandle, MaterialCapacityError> {
        self.inner
            .allocate()
            .map_err(|error| MaterialCapacityError {
                max_materials: error.max_slots.saturating_sub(1),
            })
    }

    pub fn adopt(&mut self, handle: GenerationalHandle) -> Result<(), MaterialHandleError> {
        self.inner.adopt(handle)
    }

    pub fn retire(
        &mut self,
        handle: GenerationalHandle,
        completion: GpuCompletionValue,
    ) -> Result<(), MaterialHandleError> {
        self.inner.retire(handle, completion)
    }

    pub fn cancel(&mut self, handle: GenerationalHandle) -> Result<(), MaterialHandleError> {
        self.inner.cancel_allocation(handle)
    }

    pub fn reclaim_completed(&mut self, completed: GpuCompletionValue) -> u32 {
        self.inner.reclaim_completed(completed)
    }

    // Reclamation can consume a generation-exhausted retirement while returning
    // zero reusable slots. Registry receipts must observe that mutation too.
    pub(crate) fn retirement_count(&self) -> u32 {
        self.inner.stats().retiring
    }

    pub fn validate(&self, handle: GenerationalHandle) -> bool {
        self.inner.validate(handle)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocated_handles_validate() {
        let mut allocator = MaterialHandleAllocator::new(8);
        let handle = allocator.allocate().unwrap();
        assert!(handle.is_valid());
        assert!(allocator.validate(handle));
    }

    #[test]
    fn allocation_stops_at_capacity_and_reports_limit() {
        let mut allocator = MaterialHandleAllocator::new(1);
        let first = allocator.allocate().unwrap();
        assert!(allocator.validate(first));
        let overflow = allocator.allocate();
        assert_eq!(overflow, Err(MaterialCapacityError { max_materials: 1 }));
    }

    #[test]
    fn zero_capacity_keeps_only_the_reserved_slot() {
        let mut allocator = MaterialHandleAllocator::new(0);
        assert_eq!(
            allocator.allocate(),
            Err(MaterialCapacityError { max_materials: 0 })
        );
    }

    #[test]
    fn validate_rejects_stale_generation() {
        let mut allocator = MaterialHandleAllocator::new(8);
        let handle = allocator.allocate().unwrap();
        let stale = GenerationalHandle {
            index: handle.index,
            generation: handle.generation.wrapping_add(1),
        };
        assert!(!allocator.validate(stale));
    }

    #[test]
    fn retire_then_reclaim_frees_the_slot() {
        let mut allocator = MaterialHandleAllocator::new(8);
        let handle = allocator.allocate().unwrap();
        allocator.retire(handle, GpuCompletionValue(10)).unwrap();
        // The GPU has not yet passed the retirement fence.
        assert_eq!(allocator.reclaim_completed(GpuCompletionValue(9)), 0);
        // Once the fence is reached the slot is reclaimed exactly once.
        assert_eq!(allocator.reclaim_completed(GpuCompletionValue(10)), 1);
        assert!(!allocator.validate(handle));
    }

    #[test]
    fn cancel_returns_a_pending_allocation() {
        let mut allocator = MaterialHandleAllocator::new(8);
        let handle = allocator.allocate().unwrap();
        allocator.cancel(handle).unwrap();
        assert!(!allocator.validate(handle));
    }
}
