//! Host encoding receipts, not claims of GPU completion. Prepare never advances
//! these counters: only a finished command buffer handed to RenderContext does.

#[derive(Default)]
pub(super) struct CloudExecution {
    pub(super) next_sequence: u32,
    encoded_frame: Option<u64>,
    composited_frame: Option<u64>,
}

impl CloudExecution {
    pub(super) fn history_valid(&self, frame: u64) -> bool {
        self.encoded_frame.is_some() && self.encoded_frame == frame.checked_sub(1)
    }

    pub(super) fn can_encode(&self, frame: u64, sequence: u32) -> bool {
        sequence == self.next_sequence && self.encoded_frame != Some(frame)
    }

    pub(super) fn record_encoded(&mut self, frame: u64, sequence: u32) {
        assert!(self.can_encode(frame, sequence));
        self.next_sequence = self.next_sequence.wrapping_add(1);
        self.encoded_frame = Some(frame);
    }

    pub(super) fn can_composite(&self, frame: u64, sequence: u32) -> bool {
        self.encoded_frame == Some(frame)
            && self.next_sequence == sequence.wrapping_add(1)
            && self.composited_frame != Some(frame)
    }

    pub(super) fn record_composited(&mut self, frame: u64, sequence: u32) {
        assert!(self.can_composite(frame, sequence));
        self.composited_frame = Some(frame);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepare_and_pipeline_wait_do_not_advance_cloud_parity() {
        let mut state = CloudExecution::default();
        assert!(!state.history_valid(0));
        assert!(!state.history_valid(1));
        for frame in 0..4 {
            assert!(state.can_encode(frame, 0));
            assert!(!state.can_composite(frame, 0));
            assert_eq!(state.next_sequence, 0);
        }
        state.record_encoded(4, 0);
        assert_eq!(state.next_sequence, 1);
        assert!(!state.can_encode(4, 1));
        assert!(state.history_valid(5));
        assert!(state.can_composite(4, 0));
        assert!(!state.can_composite(4, 1));
        state.record_composited(4, 0);
        assert!(!state.can_composite(4, 0));
    }

    #[test]
    fn skipped_frames_and_new_views_do_not_import_uninitialized_history() {
        let mut a = CloudExecution::default();
        a.record_encoded(7, 0);
        assert!(a.history_valid(8));
        assert!(!a.history_valid(9));
        assert!(!a.can_composite(8, 0));
        let b = CloudExecution::default();
        assert!(!b.history_valid(8));
        assert_eq!(b.next_sequence, 0);
        a.record_encoded(10, 1);
        assert!(a.history_valid(11));
        assert_eq!(a.next_sequence, 2);
    }

    #[test]
    fn failed_readiness_keeps_last_encoded_output_and_allows_same_sequence_retry() {
        let mut state = CloudExecution::default();
        state.record_encoded(7, 0);
        // A failed/absent pass never calls record_encoded or record_composited.
        assert!(state.can_encode(8, 1));
        assert!(state.can_encode(9, 1));
        assert_eq!(state.next_sequence, 1);
        assert!(!state.history_valid(9));
        assert!(!state.can_composite(9, 1));
        state.record_encoded(9, 1);
        assert_eq!(state.next_sequence, 2);
        assert!(state.can_composite(9, 1));
        assert!(state.history_valid(10));
    }

    #[test]
    fn sequence_wrap_keeps_exact_output_parity_and_frame_receipt() {
        let mut state = CloudExecution {
            next_sequence: u32::MAX,
            ..Default::default()
        };
        state.record_encoded(9, u32::MAX);
        assert_eq!(state.next_sequence, 0);
        assert!(state.can_composite(9, u32::MAX));
        assert!(!state.can_composite(10, u32::MAX));
        assert!(!state.can_encode(10, u32::MAX));
        assert!(state.can_encode(10, 0));
    }
}
