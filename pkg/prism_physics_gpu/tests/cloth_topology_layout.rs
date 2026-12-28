//! Layout and ABI pins for the resident cloth topology records.
//!
//! A device struct and its host mirror that disagree about a field order, a
//! stride, or a padding word do not fail loudly: the kernel simply reads a
//! float where the host meant a counter and the rebuild publishes nonsense. The
//! tests here are deliberately boring — sizes, alignments, field orders, and
//! constant codes — because that is exactly the class of mistake that survives
//! every behavioural test.
//!
//! Two of them are cross-language: the shader sources are parsed with
//! [`include_str!`] so the WGSL declarations are checked against the Rust ones at
//! test time rather than by a comment nobody re-reads after an edit.

use core::mem::{align_of, size_of};

use prism_physics_gpu::{
    split_endpoint, split_ordinal, RejectReason, TopologyAppend, TopologyCounts, TopologyEdge,
    TopologySplit, TopologyVertex, EPS_REST, SPLIT_BASE, TOPOLOGY_COUNT_SLOTS,
};

/// The resident topology shader, compiled into the test binary so the declared
/// structs can be compared against the host records.
const TOPOLOGY_SHADER: &str = include_str!("../src/shaders/cloth_topology.wgsl");
/// The tear-flag shader, which must agree on the constraint record it reads.
const TEARING_SHADER: &str = include_str!("../src/shaders/cloth_tearing.wgsl");

/// Extracts the field names of one `struct` declaration, in declaration order.
///
/// Line comments are stripped first, so a commented-out field cannot be counted
/// as part of the layout, and the body is split on `,` so a field with a nested
/// template argument (`array<u32, 3>`) still contributes exactly one name.
#[expect(
    clippy::panic,
    reason = "a missing struct in the shader source is a broken fixture, not a runtime condition"
)]
fn wgsl_fields(source: &str, name: &str) -> Vec<String> {
    let stripped = source
        .lines()
        .map(|line| line.split("//").next().unwrap_or_default())
        .collect::<Vec<_>>()
        .join("\n");
    let header = format!("struct {name} {{");
    let start = stripped
        .find(&header)
        .unwrap_or_else(|| panic!("shader declares no `{header}`"));
    let rest = &stripped[start + header.len()..];
    let end = rest
        .find('}')
        .unwrap_or_else(|| panic!("`struct {name}` is never closed"));
    // Split on top-level commas only: `array<u32, 3>` contains one too, and
    // counting it as a field separator would invent a bogus `3>` member.
    let mut fields = Vec::new();
    let mut depth = 0usize;
    let mut current = String::new();
    for ch in rest[..end].chars() {
        match ch {
            '<' => {
                depth += 1;
                current.push(ch);
            }
            '>' => {
                depth = depth.saturating_sub(1);
                current.push(ch);
            }
            ',' if depth == 0 => {
                fields.push(core::mem::take(&mut current));
            }
            _ => current.push(ch),
        }
    }
    fields.push(current);
    fields
        .iter()
        .filter_map(|field| field.split(':').next())
        .map(str::trim)
        .filter(|field| !field.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

/// Reads one `const NAME: u32 = VALUE;` declaration from a shader source.
#[expect(
    clippy::panic,
    reason = "a missing shader constant is a broken fixture, not a runtime condition"
)]
fn wgsl_u32_const(source: &str, name: &str) -> u32 {
    let prefix = format!("const {name}: u32 = ");
    for line in source.lines() {
        let line = line.split("//").next().unwrap_or_default().trim();
        if let Some(rest) = line.strip_prefix(&prefix) {
            let literal = rest.trim_end_matches(';').trim();
            let literal = literal.strip_suffix('u').unwrap_or(literal);
            if let Some(hex) = literal.strip_prefix("0x").or_else(|| literal.strip_prefix("0X")) {
                return u32::from_str_radix(&hex.replace('_', ""), 16)
                    .unwrap_or_else(|_| panic!("`{name}` is not a hex u32 literal"));
            }
            return literal
                .replace('_', "")
                .parse()
                .unwrap_or_else(|_| panic!("`{name}` is not a u32 literal"));
        }
    }
    panic!("shader declares no `const {name}: u32`");
}

#[test]
fn host_records_have_the_declared_size_and_alignment() {
    assert_eq!(size_of::<TopologyVertex>(), 48);
    assert_eq!(align_of::<TopologyVertex>(), 4);
    assert_eq!(TopologyVertex::STRIDE, 48);

    assert_eq!(size_of::<TopologyEdge>(), 20);
    assert_eq!(align_of::<TopologyEdge>(), 4);
    assert_eq!(TopologyEdge::STRIDE, 20);

    assert_eq!(size_of::<TopologySplit>(), 16);
    assert_eq!(align_of::<TopologySplit>(), 4);
    assert_eq!(TopologySplit::STRIDE, 16);

    assert_eq!(size_of::<TopologyAppend>(), 16);
    assert_eq!(TopologyAppend::STRIDE, 16);

    // The counter block is uploaded as `[u32; TOPOLOGY_COUNT_SLOTS]`, so its
    // stride is the array length, not the sum of the named fields.
    assert_eq!(TOPOLOGY_COUNT_SLOTS, 8);
    assert_eq!(size_of::<[u32; TOPOLOGY_COUNT_SLOTS]>(), 32);
    assert_eq!(
        size_of::<TopologyCounts>(),
        size_of::<[u32; TOPOLOGY_COUNT_SLOTS]>(),
        "the counter block must be exactly its device word block"
    );
}

#[test]
fn shader_structs_declare_the_host_field_order() {
    // Field order, not just size: a swap of two `u32`s is invisible to
    // `size_of` and catastrophic on the device.
    assert_eq!(
        wgsl_fields(TOPOLOGY_SHADER, "Vertex"),
        ["position", "inverse_mass", "velocity", "damage", "root", "_pad"],
    );
    assert_eq!(
        wgsl_fields(TOPOLOGY_SHADER, "Edge"),
        ["a", "b", "rest_length", "compliance", "damage"],
    );
    assert_eq!(
        wgsl_fields(TOPOLOGY_SHADER, "Split"),
        ["source", "root", "_pad0", "_pad1"],
    );
    assert_eq!(
        wgsl_fields(TOPOLOGY_SHADER, "Append"),
        ["a", "b", "rest_length", "compliance"],
    );
    assert_eq!(
        wgsl_fields(TOPOLOGY_SHADER, "Params"),
        [
            "vertex_table_capacity",
            "edge_table_capacity",
            "split_count",
            "append_count",
            "tear_flag_capacity",
            "_pad0",
            "_pad1",
            "_pad2",
        ],
    );
    // The tear kernel reads the resident constraint record, so it must agree on
    // that record exactly — there is no repack between the two shaders.
    assert_eq!(
        wgsl_fields(TEARING_SHADER, "Edge"),
        wgsl_fields(TOPOLOGY_SHADER, "Edge"),
        "both shaders must read the same constraint layout"
    );
    assert_eq!(
        wgsl_fields(TEARING_SHADER, "Params"),
        ["particle_count", "edge_count", "break_strain", "_pad0"],
    );
}

#[test]
fn shader_constants_match_the_host_constants() {
    assert_eq!(wgsl_u32_const(TOPOLOGY_SHADER, "SPLIT_BASE"), SPLIT_BASE);
    assert_eq!(wgsl_u32_const(TOPOLOGY_SHADER, "DEAD"), u32::MAX);
    assert_eq!(wgsl_u32_const(TOPOLOGY_SHADER, "SPLIT_BASE"), split_endpoint(0));
    assert_eq!(split_ordinal(SPLIT_BASE), Some(0));
    assert_eq!(split_ordinal(split_endpoint(7)), Some(7));
    assert_eq!(split_ordinal(SPLIT_BASE - 1), None);

    // Count slot indices are positional: they are the offsets the host reads
    // back, so each one is pinned by name.
    for (name, slot) in [
        ("COUNT_LIVE_VERTICES", 0),
        ("COUNT_LIVE_EDGES", 1),
        ("COUNT_DROPPED_EDGES", 2),
        ("COUNT_SPLITS", 3),
        ("COUNT_APPENDS", 4),
        ("COUNT_VERSION", 5),
        ("COUNT_REJECT_REASON", 6),
        ("COUNT_REJECT_DETAIL", 7),
    ] {
        assert_eq!(wgsl_u32_const(TOPOLOGY_SHADER, name), slot, "{name}");
    }
    assert_eq!(
        wgsl_u32_const(TOPOLOGY_SHADER, "COUNT_REJECT_DETAIL") as usize,
        TOPOLOGY_COUNT_SLOTS - 1,
        "the counter block has no unused tail slot"
    );

    // Rejection codes travel as integers and are decoded on the host, so the two
    // sides must agree on every code — and on there being no code `0`.
    for reason in [
        RejectReason::SplitSourceDead,
        RejectReason::AppendEndpointDead,
        RejectReason::VertexCapacity,
        RejectReason::EdgeCapacity,
        RejectReason::TearFlagsTooShort,
    ] {
        assert_ne!(reason.code(), 0, "{reason:?} may not share the accept code");
        assert_eq!(RejectReason::from_code(reason.code()), Some(reason));
    }
    assert_eq!(wgsl_u32_const(TOPOLOGY_SHADER, "REJECT_SPLIT_SOURCE_DEAD"), RejectReason::SplitSourceDead.code());
    assert_eq!(
        wgsl_u32_const(TOPOLOGY_SHADER, "REJECT_APPEND_ENDPOINT_DEAD"),
        RejectReason::AppendEndpointDead.code()
    );
    assert_eq!(
        wgsl_u32_const(TOPOLOGY_SHADER, "REJECT_VERTEX_CAPACITY"),
        RejectReason::VertexCapacity.code()
    );
    assert_eq!(
        wgsl_u32_const(TOPOLOGY_SHADER, "REJECT_EDGE_CAPACITY"),
        RejectReason::EdgeCapacity.code()
    );
    assert_eq!(
        wgsl_u32_const(TOPOLOGY_SHADER, "REJECT_TEAR_FLAGS_TOO_SHORT"),
        RejectReason::TearFlagsTooShort.code()
    );
    assert_eq!(RejectReason::from_code(0), None);
    assert_eq!(RejectReason::from_code(6), None);
}

#[test]
fn counter_block_round_trips_through_its_device_words() {
    let counts = TopologyCounts {
        live_vertices: 9,
        live_edges: 16,
        dropped_edges: 0,
        splits: 1,
        appends: 3,
        version: 7,
        reject_reason: 0,
        reject_detail: 0,
    };
    assert_eq!(TopologyCounts::from_words(&counts.as_words()), counts);
    assert!(counts.is_exact(), "an accepted rebuild that dropped nothing");
    assert_eq!(counts.rejection(), None);

    // A dropped constraint is a defect a consumer must not treat as exact, even
    // though nothing was refused wholesale.
    let lossy = TopologyCounts {
        dropped_edges: 2,
        ..counts
    };
    assert!(!lossy.is_exact());
    assert_eq!(lossy.rejection(), None);

    let rejected = TopologyCounts {
        dropped_edges: 0,
        reject_reason: RejectReason::VertexCapacity.code(),
        reject_detail: 4,
        ..counts
    };
    assert!(!rejected.is_exact(), "a rejection is never exact");
    let rejection = rejected.rejection().expect("a code must decode");
    assert_eq!(rejection.reason, RejectReason::VertexCapacity);
    assert_eq!(rejection.record, 4);
}

#[test]
fn the_numerical_floor_is_shared_with_the_shader() {
    // `EPS_REST` is compared against a rest length on both sides, so a mismatch
    // would make an edge survive on the host and vanish on the device.
    let shader = TOPOLOGY_SHADER;
    let line = shader
        .lines()
        .find(|line| line.trim_start().starts_with("const EPS_REST: f32 = "))
        .expect("topology shader declares EPS_REST");
    let literal = line
        .split('=')
        .nth(1)
        .expect("EPS_REST has a value")
        .trim()
        .trim_end_matches(';')
        .trim();
    let parsed: f32 = literal.parse().expect("EPS_REST is an f32 literal");
    assert_eq!(parsed, EPS_REST, "EPS_REST mismatch: shader {literal}");
}
