//! Host reference for the merged frame draw plan.
//!
//! This module is an *independent* reimplementation of
//! `src/shaders/frame_draw_plan.wgsl`. It reads nothing but the device words the
//! packer produced — the merged uniform rows, both candidate arrays, the group
//! table and the occluder pyramid — and rebuilds the five buffers the kernel
//! owns: the record buffer, the counter header, both slot planes and the group
//! scratch.
//!
//! Independence is the point. Everything here is written against the WGSL text,
//! not against `crate::frame_draw_plan`, so agreement between the two is
//! evidence rather than construction. Because the kernel performs no floating
//! point arithmetic and holds no atomics, "agreement" is byte equality.
//!
//! The two classes share one rule set (`rule_culls`), one frustum, one pyramid
//! and one frame serial. They differ only in where their words sit and in the
//! fact that a terrain tile always tests its occlusion rectangle while a scatter
//! instance tests it only when its flag bit says it has one.
#![allow(dead_code)]

/// Rows of the merged uniform.
pub const UNIFORM_ROWS: usize = 10;
/// `vec4` rows one candidate occupies.
pub const CANDIDATE_ROWS: usize = 4;
/// Words one candidate occupies.
pub const CANDIDATE_WORDS: usize = 16;
/// Words one group entry occupies.
pub const GROUP_WORDS: usize = 4;
/// Words one indirect record occupies.
pub const RECORD_WORDS: usize = 5;
/// Words the counter header occupies.
pub const COUNT_WORDS: usize = 8;
/// Planes the shared slot buffer holds: verdicts, then compacted runs.
pub const SLOT_PLANES: usize = 2;
/// Frustum planes the camera uploads.
pub const PLANE_COUNT: usize = 6;
/// Depth a pyramid cell reports when nothing was written there.
pub const DEPTH_FAR: u32 = u32::MAX;
/// Candidate flag saying the candidate carries an occlusion rectangle.
pub const FLAG_OCCLUDER_RECT: i32 = 1;

const I32_MAX: i32 = i32::MAX;
const I32_MIN: i32 = i32::MIN;

/// One frame's packed device words, as the twin consumes them.
#[derive(Clone, Copy, Debug)]
pub struct TwinInput<'a> {
    /// The merged uniform, `UNIFORM_ROWS * 4` words.
    pub rows: &'a [i32],
    /// The tile segment candidates, `CANDIDATE_WORDS` words each.
    pub tiles: &'a [i32],
    /// The scatter instance candidates, `CANDIDATE_WORDS` words each.
    pub instances: &'a [i32],
    /// The group table, `GROUP_WORDS` words each.
    pub groups: &'a [u32],
    /// The depth pyramid, shared by both classes.
    pub occluders: &'a [u32],
}

/// The five device buffers after one frame.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TwinState {
    /// The record buffer: tile segment then scatter segment.
    pub records: Vec<u32>,
    /// The counter header.
    pub counts: Vec<u32>,
    /// The verdict plane followed by the compacted instance runs.
    pub slots: Vec<u32>,
    /// The group scratch, four words per group.
    pub group_state: Vec<u32>,
}

impl TwinState {
    /// Concatenated bytes, in the order the stage reads them back.
    #[must_use]
    pub fn bytes(&self) -> Vec<u8> {
        let mut words = self.records.clone();
        words.extend_from_slice(&self.counts);
        words.extend_from_slice(&self.slots);
        words.extend_from_slice(&self.group_state);
        bytes_of_words(&words)
    }
}

fn bytes_of_words(words: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len().saturating_mul(4));
    for word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes
}

impl TwinInput<'_> {
    /// Column `column` of uniform row `row`.
    #[must_use]
    pub fn uniform_word(&self, row: usize, column: usize) -> i32 {
        self.rows
            .get(row.saturating_mul(4).saturating_add(column))
            .copied()
            .unwrap_or_default()
    }

    fn candidate_word(words: &[i32], index: u32, word: u32) -> i32 {
        let slot = index
            .saturating_mul(CANDIDATE_WORDS as u32)
            .saturating_add(word);
        usize::try_from(slot)
            .ok()
            .and_then(|slot| words.get(slot))
            .copied()
            .unwrap_or_default()
    }

    /// Word `word` of tile `index`.
    #[must_use]
    pub fn tile_word(&self, index: u32, word: u32) -> i32 {
        Self::candidate_word(self.tiles, index, word)
    }

    /// Word `word` of instance `index`.
    #[must_use]
    pub fn instance_word(&self, index: u32, word: u32) -> i32 {
        Self::candidate_word(self.instances, index, word)
    }

    /// Tiles this frame culls.
    #[must_use]
    pub fn tile_count(&self) -> u32 {
        self.uniform_word(6, 0) as u32
    }

    /// Scatter instances this frame culls.
    #[must_use]
    pub fn instance_count(&self) -> u32 {
        self.uniform_word(7, 2) as u32
    }

    /// Groups the frame's scatter segment holds.
    #[must_use]
    pub fn group_count(&self) -> u32 {
        self.uniform_word(7, 3) as u32
    }

    /// First word of the tile segment.
    #[must_use]
    pub fn tile_base(&self) -> u32 {
        self.uniform_word(8, 0) as u32
    }

    /// First word of the scatter segment.
    #[must_use]
    pub fn scatter_base(&self) -> u32 {
        self.uniform_word(8, 1) as u32
    }

    /// Tile record slots the segment reserves.
    #[must_use]
    pub fn tile_capacity(&self) -> u32 {
        self.uniform_word(8, 2) as u32
    }

    /// Scatter record slots the segment reserves.
    #[must_use]
    pub fn group_capacity(&self) -> u32 {
        self.uniform_word(8, 3) as u32
    }

    /// Instance slots the two planes reserve.
    #[must_use]
    pub fn instance_capacity(&self) -> u32 {
        self.uniform_word(9, 2) as u32
    }

    /// Words the record buffer holds.
    #[must_use]
    pub fn record_words(&self) -> u32 {
        self.uniform_word(9, 3) as u32
    }
}

fn abs_u32(value: i32) -> u32 {
    if value < 0 {
        0_u32.wrapping_sub(value as u32)
    } else {
        value as u32
    }
}

fn sat_add(a: i32, b: i32) -> i32 {
    let sum = a.wrapping_add(b);
    if a > 0 && b > 0 && sum < 0 {
        return I32_MAX;
    }
    // A signed sum cannot fall below `I32_MIN`, so the shader's `sum < I32_MIN`
    // arm only ever fires through the wrap check above.
    if a < 0 && b < 0 && sum >= 0 {
        return I32_MIN;
    }
    sum
}

fn sat_sub(a: i32, b: i32) -> i32 {
    if b == I32_MIN {
        return I32_MAX;
    }
    sat_add(a, -b)
}

fn mul_q16(a: i32, b: i32) -> i32 {
    let negative = (a < 0) != (b < 0);
    let product = u64::from(abs_u32(a)) * u64::from(abs_u32(b));
    let rounded = (product + 0x8000) >> 16;
    if rounded >= 0x8000_0000 {
        return if negative { I32_MIN } else { I32_MAX };
    }
    let magnitude = rounded as i32;
    if negative {
        -magnitude
    } else {
        magnitude
    }
}

fn isqrt(value: u64) -> u64 {
    if value < 2 {
        return value;
    }
    let bits = 64 - value.leading_zeros();
    let mut root = 1_u64 << bits.div_ceil(2);
    loop {
        let next = (root + value / root) / 2;
        if next >= root {
            return root;
        }
        root = next;
    }
}

fn length3_q16(x: i32, y: i32, z: i32) -> i32 {
    let x = u64::from(abs_u32(x));
    let y = u64::from(abs_u32(y));
    let z = u64::from(abs_u32(z));
    let root = isqrt(x * x + y * y + z * z);
    if root >= 0x8000_0000 {
        return I32_MAX;
    }
    root as i32
}

fn signed_distance_q16(normal: [i32; 3], center: [i32; 3], distance: i32) -> i32 {
    let x = mul_q16(normal[0], center[0]);
    let y = mul_q16(normal[1], center[1]);
    let z = mul_q16(normal[2], center[2]);
    sat_add(sat_add(sat_add(x, y), z), distance)
}

/// `rect_occluded` from the shader.
fn rect_occluded(input: &TwinInput<'_>, min: [u32; 2], max: [u32; 2], near_depth: u32) -> bool {
    let cells_x = input.uniform_word(7, 0) as u32;
    let cells_y = input.uniform_word(7, 1) as u32;
    if cells_x == 0 || cells_y == 0 {
        return false;
    }
    if min[0] > max[0] || min[1] > max[1] {
        return false;
    }
    if max[0] >= cells_x || max[1] >= cells_y {
        return false;
    }
    let mut worst = 0_u32;
    let mut y = min[1];
    while y <= max[1] {
        let row = y.saturating_mul(cells_x);
        let mut x = min[0];
        while x <= max[0] {
            let cell = row
                .checked_add(x)
                .and_then(|cell| input.occluders.get(cell as usize))
                .copied()
                .unwrap_or(DEPTH_FAR);
            if cell > worst {
                worst = cell;
            }
            x = x.saturating_add(1);
        }
        y = y.saturating_add(1);
    }
    if worst == DEPTH_FAR {
        return false;
    }
    worst < near_depth
}

/// `rule_culls` from the shader: the four host rules, in shader order.
fn rule_culls(
    input: &TwinInput<'_>,
    center: [i32; 3],
    radius: i32,
    max_distance: i32,
    screen_error: i32,
    lod: i32,
    rect: Option<([u32; 2], [u32; 2], u32)>,
) -> bool {
    for plane in 0..PLANE_COUNT {
        let normal = [
            input.uniform_word(plane, 0),
            input.uniform_word(plane, 1),
            input.uniform_word(plane, 2),
        ];
        let distance = signed_distance_q16(normal, center, input.uniform_word(plane, 3));
        if sat_add(distance, radius) < 0 {
            return true;
        }
    }

    if sat_sub(length3_q16(center[0], center[1], center[2]), radius) > max_distance {
        return true;
    }

    if lod > input.uniform_word(6, 1) {
        return true;
    }
    if screen_error > input.uniform_word(6, 2) {
        return true;
    }

    if input.uniform_word(6, 3) != 0
        && let Some((min, max, near_depth)) = rect
        && rect_occluded(input, min, max, near_depth)
    {
        return true;
    }
    false
}

/// `tile_culls` from the shader.
#[must_use]
pub fn twin_tile_rejects(input: &TwinInput<'_>, index: u32) -> bool {
    let word = |word: u32| input.tile_word(index, word);
    let rect = (
        [word(10) as u32, word(11) as u32],
        [word(12) as u32, word(13) as u32],
        word(14) as u32,
    );
    rule_culls(
        input,
        [word(4), word(5), word(6)],
        word(7),
        word(8),
        word(9),
        word(3),
        Some(rect),
    )
}

/// `scatter_culls` from the shader.
#[must_use]
pub fn twin_instance_rejects(input: &TwinInput<'_>, index: u32) -> bool {
    let word = |word: u32| input.instance_word(index, word);
    let rect = (word(2) & FLAG_OCCLUDER_RECT != 0).then(|| {
        (
            [word(10) as u32, word(11) as u32],
            [word(12) as u32, word(13) as u32],
            word(14) as u32,
        )
    });
    rule_culls(
        input,
        [word(4), word(5), word(6)],
        word(7),
        word(8),
        word(9),
        word(1),
        rect,
    )
}

/// Runs every entry point over `input`, in the dispatch order the stage uses.
#[must_use]
pub fn twin_state(input: &TwinInput<'_>) -> TwinState {
    let record_words = input.record_words();
    let instance_capacity = input.instance_capacity();
    let group_capacity = input.group_capacity();
    let tile_capacity = input.tile_capacity();

    let mut state = TwinState {
        records: vec![0_u32; record_words as usize],
        counts: vec![0_u32; COUNT_WORDS],
        slots: vec![0_u32; (instance_capacity as usize).saturating_mul(SLOT_PLANES)],
        group_state: vec![0_u32; (group_capacity as usize).saturating_mul(4)],
    };

    // Clear echoes the frame serial into the header.
    state.counts[3] = input.uniform_word(9, 0) as u32;
    state.counts[4] = input.uniform_word(9, 1) as u32;

    // Tiles: one candidate per record slot, zeros where the tile was culled.
    let tile_base = input.tile_base() as usize;
    let tile_count = input.tile_count();
    for index in 0..tile_count {
        if twin_tile_rejects(input, index) {
            continue;
        }
        let base = tile_base.saturating_add((index as usize).saturating_mul(RECORD_WORDS));
        let mut record = [0_u32; RECORD_WORDS];
        record[0] = input.tile_word(index, 0) as u32;
        record[1] = 1;
        record[2] = input.tile_word(index, 1) as u32;
        record[3] = input.tile_word(index, 2) as u32;
        record[4] = index;
        if let Some(slot) = state
            .records
            .get_mut(base..base.saturating_add(RECORD_WORDS))
        {
            slot.copy_from_slice(&record);
        }
    }

    let mut write = 0_u32;
    for read in 0..tile_count {
        let base = tile_base
            .saturating_add((read as usize).saturating_mul(RECORD_WORDS))
            .saturating_add(1);
        if state.records.get(base).copied().unwrap_or_default() == 0 {
            continue;
        }
        let source = base.saturating_sub(1);
        let target = tile_base.saturating_add((write as usize).saturating_mul(RECORD_WORDS));
        let many = state
            .records
            .get(source..source.saturating_add(RECORD_WORDS))
            .map(<[u32]>::to_vec)
            .unwrap_or_default();
        if let Some(slot) = state
            .records
            .get_mut(target..target.saturating_add(RECORD_WORDS))
        {
            slot.copy_from_slice(&many);
        }
        write = write.saturating_add(1);
    }
    let zero_from = tile_base
        .saturating_add((write as usize).saturating_mul(RECORD_WORDS))
        .min(state.records.len());
    let zero_to = tile_base
        .saturating_add((tile_capacity as usize).saturating_mul(RECORD_WORDS))
        .min(state.records.len())
        .max(zero_from);
    if let Some(words) = state.records.get_mut(zero_from..zero_to) {
        for word in words.iter_mut() {
            *word = 0;
        }
    }
    state.counts[0] = write;

    // Instances: one verdict per slot.
    let instance_count = input.instance_count();
    for index in 0..instance_count {
        let verdict = u32::from(!twin_instance_rejects(input, index));
        if let Some(slot) = state.slots.get_mut(index as usize) {
            *slot = verdict;
        }
    }

    // Single-pass compaction, phase for phase.
    for word in state.group_state.iter_mut() {
        *word = 0;
    }
    for index in instance_count..input.instance_capacity() {
        if let Some(slot) = state.slots.get_mut(index as usize) {
            *slot = 0;
        }
    }

    let plane_base = input.instance_capacity();
    for index in 0..instance_count {
        if state.slots.get(index as usize).copied().unwrap_or_default() == 0 {
            continue;
        }
        let group = input.instance_word(index, 0) as u32;
        if group >= group_capacity {
            continue;
        }
        let base = (group as usize).saturating_mul(4);
        if let Some(state_words) = state.group_state.get_mut(base..base.saturating_add(4)) {
            state_words[0] = state_words[0].saturating_add(1);
        }
    }

    let mut offset = 0_u32;
    let group_count = input.group_count();
    for group in 0..group_capacity {
        let base = (group as usize).saturating_mul(4);
        let count = state.group_state.get(base).copied().unwrap_or_default();
        if let Some(state_words) = state.group_state.get_mut(base..base.saturating_add(4)) {
            state_words[0] = offset;
            state_words[1] = offset;
            state_words[2] = count;
            state_words[3] = 0;
        }
        offset = offset.saturating_add(count);
    }
    let visible = offset;

    for index in 0..instance_count {
        if state.slots.get(index as usize).copied().unwrap_or_default() == 0 {
            continue;
        }
        let group = input.instance_word(index, 0) as u32;
        if group >= group_capacity {
            continue;
        }
        let base = (group as usize).saturating_mul(4);
        let cursor = state.group_state.get(base).copied().unwrap_or_default();
        if let Some(slot) = state
            .slots
            .get_mut((plane_base as usize).saturating_add(cursor as usize))
        {
            *slot = index;
        }
        if let Some(state_words) = state.group_state.get_mut(base..base.saturating_add(4)) {
            state_words[0] = cursor.saturating_add(1);
        }
    }

    for index in visible..input.instance_capacity() {
        if let Some(slot) = state
            .slots
            .get_mut((plane_base as usize).saturating_add(index as usize))
        {
            *slot = 0;
        }
    }

    let scatter_base = input.scatter_base() as usize;
    for group in 0..group_count {
        let entry = (group as usize).saturating_mul(GROUP_WORDS);
        let word = |offset: usize| {
            input
                .groups
                .get(entry.saturating_add(offset))
                .copied()
                .unwrap_or_default()
        };
        let base = (group as usize).saturating_mul(4);
        let count = state
            .group_state
            .get(base.saturating_add(2))
            .copied()
            .unwrap_or_default();
        let run = state
            .group_state
            .get(base.saturating_add(1))
            .copied()
            .unwrap_or_default();
        let target = scatter_base.saturating_add((group as usize).saturating_mul(RECORD_WORDS));
        let record = [word(0), count, word(1), word(2), run];
        if let Some(slot) = state
            .records
            .get_mut(target..target.saturating_add(RECORD_WORDS))
        {
            slot.copy_from_slice(&record);
        }
    }
    let zero_from = scatter_base
        .saturating_add((group_count as usize).saturating_mul(RECORD_WORDS))
        .min(state.records.len());
    let zero_to = scatter_base
        .saturating_add((group_capacity as usize).saturating_mul(RECORD_WORDS))
        .min(state.records.len())
        .max(zero_from);
    if let Some(words) = state.records.get_mut(zero_from..zero_to) {
        for word in words.iter_mut() {
            *word = 0;
        }
    }
    state.counts[1] = group_count;
    state.counts[2] = visible;

    state
}
