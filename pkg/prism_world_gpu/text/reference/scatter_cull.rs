//! Golden twin for `scatter_cull.wgsl`.
//!
//! This is the CPU mirror of both kernel passes. Per `docs/CODE_RULES.md`
//! §8.1/§8.2 it exists only for parity checks, determinism tests and
//! quantisation-error measurement; the GPU kernel stays the production path and
//! nothing in `src/` depends on this file outside `cfg(test)`.
//!
//! The twin reads nothing but the device words — a uniform block, a packed
//! instance array, a group table and an occluder pyramid — so it shares no type
//! with the packer and cannot accidentally agree with it by construction. It
//! repeats the shader step by step with the shader's integer primitives, and
//! because the kernel contains no float and no atomic, the comparison is
//! **exact**: the twin's bytes must equal the device's bytes, not approximate
//! them.
//!
//! The two-plane layout is what makes the mirror simple: the verdict pass writes
//! plane 0, the compaction pass only ever writes plane 1 from plane 0, and the
//! run order is group major then ascending slot, so the twin needs no ordering
//! argument either — it just does what the single compaction invocation does.

// Each test target uses a different subset of the twin.
#![allow(dead_code)]

/// Rows of `vec4<i32>` in the uniform block; identical to the WGSL constant.
pub const UNIFORM_ROWS: usize = 9;

/// Words of `vec4<i32>` in one packed instance; identical to the WGSL constant.
pub const CANDIDATE_ROWS: usize = 4;

/// Words in one packed instance.
pub const CANDIDATE_WORDS: usize = 16;

/// Words in one group-table entry.
pub const GROUP_WORDS: usize = 4;

/// Words in one indirect record.
pub const RECORD_WORDS: usize = 5;

/// Planes in the frustum rows; identical to the WGSL constant.
pub const PLANE_COUNT: usize = 6;

/// A pyramid cell that holds no occluder; identical to the WGSL constant.
pub const DEPTH_FAR: u32 = u32::MAX;

/// Candidate `flags` bit 0; identical to the WGSL constant.
pub const FLAG_OCCLUDER_RECT: i32 = 1;

const I32_MAX: i32 = 2_147_483_647;
const I32_MIN: i32 = -2_147_483_647;

/// The device words one batch consists of, borrowed from the test fixture.
pub struct TwinInput<'a> {
    /// `UNIFORM_ROWS * 4` row-major words.
    pub uniform: &'a [i32],
    /// `CANDIDATE_WORDS * instances` row-major words.
    pub candidates: &'a [i32],
    /// `GROUP_WORDS * groups` words.
    pub groups: &'a [u32],
    /// `cells_x * cells_y` depth words.
    pub occluders: &'a [u32],
}

impl TwinInput<'_> {
    /// The uniform word at `row`/`column`, exactly as `uniforms[i]` indexes it.
    fn uniform_word(&self, row: usize, column: usize) -> i32 {
        self.uniform
            .get(row * 4 + column)
            .copied()
            .unwrap_or_default()
    }

    /// The instance word `word` of `index`, exactly as `candidates[i]` indexes it.
    fn candidate_word(&self, index: u32, word: u32) -> i32 {
        let base = (index as usize).saturating_mul(CANDIDATE_WORDS);
        self.candidates
            .get(base + word as usize)
            .copied()
            .unwrap_or_default()
    }

    /// Number of instances, from the uniform row the packer fills.
    pub fn instance_count(&self) -> u32 {
        self.uniform_word(6, 0) as u32
    }

    /// Number of groups, from the uniform row the packer fills.
    pub fn group_count(&self) -> u32 {
        self.uniform_word(7, 2) as u32
    }
}

/// One compacted batch: the two slot planes, the records and the total.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TwinState {
    /// Plane 0: one verdict word per instance, `1` surviving.
    pub verdicts: Vec<u32>,
    /// Plane 1: compacted source slots, zero padded to one word per instance.
    pub plane: Vec<u32>,
    /// One record per group, positionally.
    pub records: Vec<[u32; RECORD_WORDS]>,
    /// Total surviving instances.
    pub visible: u32,
}

impl TwinState {
    /// The whole device state, in the layout the readback produces.
    #[must_use]
    pub fn state_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(
            (self.verdicts.len() * 2 + self.records.len() * RECORD_WORDS + 1) * 4,
        );
        for word in self.verdicts.iter().chain(self.plane.iter()) {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        for record in &self.records {
            for word in record {
                bytes.extend_from_slice(&word.to_le_bytes());
            }
        }
        bytes.extend_from_slice(&self.visible.to_le_bytes());
        bytes
    }

    /// The source slot of instance `k` of record `record`, or `None`.
    #[must_use]
    pub fn instance_at(&self, record: usize, k: u32) -> Option<u32> {
        let entry = self.records.get(record)?;
        if k >= entry[1] {
            return None;
        }
        self.plane.get(entry[4].checked_add(k)? as usize).copied()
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
    if (a < 0 && b < 0 && sum >= 0) || sum < I32_MIN {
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

/// `fully_occluded` from the shader: a rectangle covered by strictly nearer cells.
fn fully_occluded(input: &TwinInput<'_>, index: u32) -> bool {
    let cells_x = input.uniform_word(7, 0) as u32;
    let cells_y = input.uniform_word(7, 1) as u32;
    if cells_x == 0 || cells_y == 0 {
        return false;
    }
    if input.candidate_word(index, 2) & FLAG_OCCLUDER_RECT == 0 {
        return false;
    }
    let min_x = input.candidate_word(index, 10) as u32;
    let min_y = input.candidate_word(index, 11) as u32;
    let max_x = input.candidate_word(index, 12) as u32;
    let max_y = input.candidate_word(index, 13) as u32;
    if min_x > max_x || min_y > max_y {
        return false;
    }
    if max_x >= cells_x || max_y >= cells_y {
        return false;
    }
    let near_depth = input.candidate_word(index, 14) as u32;
    let mut worst = 0_u32;
    let mut y = min_y;
    while y <= max_y {
        let mut x = min_x;
        while x <= max_x {
            let cell = input
                .occluders
                .get((y * cells_x + x) as usize)
                .copied()
                .unwrap_or(DEPTH_FAR);
            if cell > worst {
                worst = cell;
            }
            x += 1;
        }
        y += 1;
    }
    if worst == DEPTH_FAR {
        return false;
    }
    worst < near_depth
}

/// `scatter_culls` from the shader: `true` when the instance is rejected.
///
/// The order is frustum, distance, LOD, screen error, occlusion — the shader's
/// order, so a fixture that trips two rules reports the earlier one.
pub fn twin_rejects(input: &TwinInput<'_>, index: u32) -> bool {
    let center = [
        input.candidate_word(index, 4),
        input.candidate_word(index, 5),
        input.candidate_word(index, 6),
    ];
    let radius = input.candidate_word(index, 7);
    let max_distance = input.candidate_word(index, 8);
    let screen_error = input.candidate_word(index, 9);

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

    if input.candidate_word(index, 1) > input.uniform_word(6, 1) {
        return true;
    }
    if screen_error > input.uniform_word(6, 2) {
        return true;
    }

    if input.uniform_word(6, 3) != 0 && fully_occluded(input, index) {
        return true;
    }
    false
}

/// Runs both passes over `input`, exactly as the kernel does.
#[must_use]
pub fn twin_state(input: &TwinInput<'_>) -> TwinState {
    let count = input.instance_count();
    let groups = input.group_count();

    // Pass one: one verdict word at the instance's own slot.
    let mut verdicts = Vec::with_capacity(count as usize);
    for index in 0..count {
        verdicts.push(u32::from(!twin_rejects(input, index)));
    }

    // Pass two, stage one and two: per-group counts.
    let mut counts = vec![0_u32; groups as usize];
    for (index, verdict) in verdicts.iter().enumerate() {
        if *verdict == 0 {
            continue;
        }
        let group = input.candidate_word(index as u32, 0);
        if let Some(slot) = counts.get_mut(group as usize) {
            *slot = slot.saturating_add(1);
        }
    }

    // Pass two, stage three: the exclusive prefix sum that is both the run offset
    // and the record's `first_instance`.
    let mut offsets = vec![0_u32; groups as usize];
    let mut visible = 0_u32;
    for (group, count) in counts.iter().enumerate() {
        offsets[group] = visible;
        visible = visible.saturating_add(*count);
    }

    // Pass two, stage four: group major, ascending slot within a group.
    let mut plane = vec![0_u32; count as usize];
    let mut cursors = offsets.clone();
    for (index, verdict) in verdicts.iter().enumerate() {
        if *verdict == 0 {
            continue;
        }
        let group = input.candidate_word(index as u32, 0);
        let Some(cursor) = cursors.get_mut(group as usize) else {
            continue;
        };
        if let Some(word) = plane.get_mut(*cursor as usize) {
            *word = index as u32;
        }
        *cursor = cursor.saturating_add(1);
    }
    // Stage five leaves the tail zero, which `vec![0; n]` already did.

    // Pass two, stage six: one record per group, positionally.
    let mut records = Vec::with_capacity(groups as usize);
    for group in 0..groups as usize {
        let base = group * GROUP_WORDS;
        let index_count = input.groups.get(base).copied().unwrap_or_default();
        let first_index = input.groups.get(base + 1).copied().unwrap_or_default();
        let base_vertex = input.groups.get(base + 2).copied().unwrap_or_default();
        records.push([
            index_count,
            counts.get(group).copied().unwrap_or_default(),
            first_index,
            base_vertex,
            offsets.get(group).copied().unwrap_or_default(),
        ]);
    }

    TwinState {
        verdicts,
        plane,
        records,
        visible,
    }
}
