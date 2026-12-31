//! Device-free shader parsing/validation gate.

#[cfg(feature = "terrain_scatter")]
#[test]
fn placement_reset_uses_two_read_write_storage_bindings_and_core_u32_atomics() {
    use wgpu::naga::{AddressSpace, ScalarKind, StorageAccess, TypeInner};

    let source = include_str!("../../src/shaders/heightfield_placement_reset.wgsl");
    let module = wgpu::naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|error| panic!("placement reset: {}", error.emit_to_string(source)));
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap_or_else(|error| panic!("placement reset: {error}"));

    let [entry] = module.entry_points.as_slice() else {
        panic!("placement reset must expose exactly one entry point");
    };
    assert_eq!(entry.name, "reset_main");
    assert_eq!(entry.workgroup_size, [1, 1, 1]);

    let mut bindings = std::collections::BTreeMap::new();
    for (_, variable) in module.global_variables.iter() {
        if let Some(binding) = variable.binding {
            assert_eq!(binding.group, 0);
            assert!(bindings.insert(binding.binding, variable).is_none());
        }
        assert_ne!(variable.space, AddressSpace::Uniform);
    }
    assert_eq!(bindings.len(), 2);
    for binding in 0..=1 {
        assert_eq!(
            bindings[&binding].space,
            AddressSpace::Storage {
                access: StorageAccess::LOAD | StorageAccess::STORE,
            }
        );
    }
    for (_, ty) in module.types.iter() {
        match ty.inner {
            TypeInner::Scalar(scalar)
            | TypeInner::Atomic(scalar)
            | TypeInner::Vector { scalar, .. } => {
                assert_ne!(scalar.kind, ScalarKind::Float);
                assert!(scalar.width <= 4);
            }
            _ => {}
        }
    }
}

#[cfg(feature = "terrain_scatter")]
#[test]
fn placement_shaders_match_core_integer_binding_and_record_abi() {
    use wgpu::naga::{AddressSpace, ScalarKind, StorageAccess, TypeInner};
    let load = StorageAccess::LOAD;
    let store = load | StorageAccess::STORE;
    for (name, source, uniform_size, accesses, entries) in [
        (
            "placement source",
            include_str!("../../src/shaders/heightfield_placement_source.wgsl"),
            192,
            vec![store],
            vec!["placement_main"],
        ),
        (
            "placement projection",
            include_str!("../../src/shaders/heightfield_placement_project.wgsl"),
            128,
            vec![store, load, store, store, store, store],
            vec!["project_main", "finalize_main"],
        ),
    ] {
        let module = wgpu::naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|error| panic!("{name}: {}", error.emit_to_string(source)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(module.entry_points.len(), entries.len(), "{name}");
        for (entry, expected) in module.entry_points.iter().zip(entries) {
            assert_eq!(entry.name, expected, "{name}");
            assert_eq!(entry.workgroup_size, [64, 1, 1], "{name}");
        }
        let mut bindings = std::collections::BTreeMap::new();
        for (_, variable) in module.global_variables.iter() {
            if let Some(binding) = variable.binding {
                assert_eq!(binding.group, 0, "{name}");
                assert!(bindings.insert(binding.binding, variable).is_none());
            }
        }
        assert_eq!(bindings.len(), accesses.len() + 1, "{name}");
        assert_eq!(bindings[&0].space, AddressSpace::Uniform, "{name}");
        match module.types[bindings[&0].ty].inner {
            TypeInner::Struct { span, .. } => assert_eq!(span, uniform_size, "{name}"),
            _ => panic!("{name}: uniform must be a struct"),
        }
        for (index, access) in accesses.into_iter().enumerate() {
            assert_eq!(
                bindings[&(index as u32 + 1)].space,
                AddressSpace::Storage { access },
                "{name}"
            );
        }
        match module.types[bindings[&1].ty].inner {
            TypeInner::Array { stride, .. } => assert_eq!(stride, 64, "{name} record stride"),
            _ => panic!("{name}: records must be an array"),
        }
        if name == "placement projection" {
            match module.types[bindings[&3].ty].inner {
                TypeInner::Array { stride, .. } => assert_eq!(stride, 64, "sample stride"),
                _ => panic!("samples must be an array"),
            }
        }
        for (_, ty) in module.types.iter() {
            match ty.inner {
                TypeInner::Scalar(scalar)
                | TypeInner::Atomic(scalar)
                | TypeInner::Vector { scalar, .. } => {
                    assert_ne!(scalar.kind, ScalarKind::Float, "{name}");
                    assert!(scalar.width <= 4, "{name}");
                }
                _ => {}
            }
        }
    }
}

#[cfg(feature = "gpu")]
#[test]
fn field_brush_hierarchy_uses_core_integer_types_and_the_existing_binding_abi() {
    let source = include_str!("../../src/shaders/scatter_field.wgsl");
    let module = wgpu::naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|error| panic!("field parse: {}", error.emit_to_string(source)));
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .expect("indexed field requires no optional capabilities");
    assert_eq!(module.entry_points.len(), 1);
    assert_eq!(module.entry_points[0].workgroup_size, [64, 1, 1]);
    let mut bindings = std::collections::BTreeMap::new();
    for (_, var) in module.global_variables.iter() {
        if let Some(binding) = var.binding {
            assert_eq!(binding.group, 0);
            assert!(bindings.insert(binding.binding, var.space).is_none());
        }
    }
    assert_eq!(bindings.len(), 6);
    assert_eq!(bindings[&0], wgpu::naga::AddressSpace::Uniform);
    for binding in 1..=5 {
        let mut access = wgpu::naga::StorageAccess::LOAD;
        if binding >= 3 {
            access |= wgpu::naga::StorageAccess::STORE;
        }
        assert_eq!(
            bindings[&binding],
            wgpu::naga::AddressSpace::Storage { access }
        );
    }
    for (_, ty) in module.types.iter() {
        match ty.inner {
            wgpu::naga::TypeInner::Scalar(scalar)
            | wgpu::naga::TypeInner::Atomic(scalar)
            | wgpu::naga::TypeInner::Vector { scalar, .. } => {
                assert_ne!(scalar.kind, wgpu::naga::ScalarKind::Float);
                assert!(scalar.width <= 4);
            }
            _ => {}
        }
    }
}

#[cfg(feature = "gpu")]
#[test]
fn deletion_scatter_uses_core_integer_features_and_exact_binding_access() {
    let source = include_str!("../../src/shaders/scatter_deletion.wgsl");
    let module = wgpu::naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|error| panic!("deletion parse: {}", error.emit_to_string(source)));
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .expect("deletion shader requires no optional capabilities");
    assert_eq!(module.entry_points.len(), 1);
    assert_eq!(module.entry_points[0].workgroup_size, [64, 1, 1]);
    let load = wgpu::naga::StorageAccess::LOAD;
    let store = load | wgpu::naga::StorageAccess::STORE;
    let mut bindings = std::collections::BTreeMap::new();
    for (_, var) in module.global_variables.iter() {
        if let Some(binding) = var.binding {
            assert_eq!(binding.group, 0);
            assert!(bindings.insert(binding.binding, var.space).is_none());
        }
    }
    assert_eq!(bindings.len(), 7);
    assert_eq!(bindings[&0], wgpu::naga::AddressSpace::Uniform);
    for binding in 1..=6 {
        assert_eq!(
            bindings[&binding],
            wgpu::naga::AddressSpace::Storage {
                access: if binding <= 4 { load } else { store },
            }
        );
    }
    for (_, ty) in module.types.iter() {
        match ty.inner {
            wgpu::naga::TypeInner::Scalar(scalar)
            | wgpu::naga::TypeInner::Atomic(scalar)
            | wgpu::naga::TypeInner::Vector { scalar, .. } => {
                assert_ne!(scalar.kind, wgpu::naga::ScalarKind::Float);
                assert!(scalar.width <= 4);
            }
            _ => {}
        }
    }
}

#[cfg(feature = "gpu")]
#[test]
fn sdf_lookup_uses_sorted_integer_key_and_packed_sample_abi() {
    let source = include_str!("../../src/shaders/sdf_lookup.wgsl");
    let module = wgpu::naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|error| panic!("SDF lookup parse: {}", error.emit_to_string(source)));
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap_or_else(|error| panic!("SDF lookup validation: {error}"));
    assert_eq!(module.entry_points.len(), 1);
    assert_eq!(module.entry_points[0].name, "main");
    assert_eq!(module.entry_points[0].workgroup_size, [64, 1, 1]);
    let load = wgpu::naga::StorageAccess::LOAD;
    let store = load | wgpu::naga::StorageAccess::STORE;
    let mut bindings = std::collections::BTreeMap::new();
    for (_, variable) in module.global_variables.iter() {
        if let Some(binding) = variable.binding {
            assert_eq!(binding.group, 0);
            assert!(bindings.insert(binding.binding, variable).is_none());
        }
    }
    assert_eq!(bindings.len(), 6);
    assert_eq!(bindings[&0].space, wgpu::naga::AddressSpace::Uniform);
    for binding in 1..=5 {
        assert_eq!(
            bindings[&binding].space,
            wgpu::naga::AddressSpace::Storage {
                access: if binding == 5 { store } else { load },
            }
        );
    }
    match module.types[bindings[&0].ty].inner {
        wgpu::naga::TypeInner::Struct { span, .. } => assert_eq!(span, 16),
        _ => panic!("SDF lookup params must be a 16-byte uniform struct"),
    }
    for binding in 1..=2 {
        match module.types[bindings[&binding].ty].inner {
            wgpu::naga::TypeInner::Array { stride, .. } => assert_eq!(stride, 16),
            _ => panic!("SDF key/meta bindings must use 16-byte records"),
        }
    }
    for (_, ty) in module.types.iter() {
        match ty.inner {
            wgpu::naga::TypeInner::Scalar(scalar)
            | wgpu::naga::TypeInner::Atomic(scalar)
            | wgpu::naga::TypeInner::Vector { scalar, .. } => {
                assert_ne!(scalar.kind, wgpu::naga::ScalarKind::Float);
                assert!(scalar.width <= 4);
            }
            _ => {}
        }
    }
}

#[cfg(feature = "gpu")]
#[test]
fn sdf_toroidal_lookup_uses_direct_integer_slots_and_packed_sample_abi() {
    let source = include_str!("../../src/shaders/sdf_toroidal_lookup.wgsl");
    let module = wgpu::naga::front::wgsl::parse_str(source).unwrap_or_else(|error| {
        panic!(
            "SDF toroidal lookup parse: {}",
            error.emit_to_string(source)
        )
    });
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap_or_else(|error| panic!("SDF toroidal lookup validation: {error}"));
    assert_eq!(module.entry_points.len(), 1);
    assert_eq!(module.entry_points[0].name, "main");
    assert_eq!(module.entry_points[0].workgroup_size, [64, 1, 1]);

    let load = wgpu::naga::StorageAccess::LOAD;
    let store = load | wgpu::naga::StorageAccess::STORE;
    let mut bindings = std::collections::BTreeMap::new();
    for (_, variable) in module.global_variables.iter() {
        if let Some(binding) = variable.binding {
            assert_eq!(binding.group, 0);
            assert!(bindings.insert(binding.binding, variable).is_none());
        }
    }
    assert_eq!(bindings.len(), 6);
    assert_eq!(bindings[&0].space, wgpu::naga::AddressSpace::Uniform);
    for binding in 1..=5 {
        assert_eq!(
            bindings[&binding].space,
            wgpu::naga::AddressSpace::Storage {
                access: if binding == 5 { store } else { load },
            }
        );
    }
    match module.types[bindings[&0].ty].inner {
        wgpu::naga::TypeInner::Struct { span, .. } => assert_eq!(span, 16),
        _ => panic!("SDF toroidal params must be a 16-byte uniform struct"),
    }
    for binding in 1..=2 {
        match module.types[bindings[&binding].ty].inner {
            wgpu::naga::TypeInner::Array { stride, .. } => assert_eq!(stride, 16),
            _ => panic!("SDF toroidal key/meta bindings must use 16-byte records"),
        }
    }
}

#[cfg(feature = "terrain_scatter")]
#[test]
fn placement_deletion_uses_the_independent_56_byte_key_abi() {
    let source = include_str!("../../src/shaders/heightfield_placement_deletion.wgsl");
    let module = wgpu::naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|error| panic!("placement deletion parse: {error}"));
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .expect("placement deletion requires no optional capabilities");
    assert_eq!(module.entry_points.len(), 1);
    assert_eq!(module.entry_points[0].workgroup_size, [64, 1, 1]);
    let mut bindings = std::collections::BTreeMap::new();
    for (_, variable) in module.global_variables.iter() {
        if let Some(binding) = variable.binding {
            assert_eq!(binding.group, 0);
            assert!(bindings.insert(binding.binding, variable).is_none());
        }
    }
    assert_eq!(bindings.len(), 7);
    assert_eq!(bindings[&0].space, wgpu::naga::AddressSpace::Uniform);
    let load = wgpu::naga::StorageAccess::LOAD;
    let store = load | wgpu::naga::StorageAccess::STORE;
    for binding in 1..=6 {
        assert_eq!(
            bindings[&binding].space,
            wgpu::naga::AddressSpace::Storage {
                access: if binding <= 4 { load } else { store },
            }
        );
    }
    match module.types[bindings[&4].ty].inner {
        wgpu::naga::TypeInner::Array { stride, .. } => assert_eq!(stride, 56),
        _ => panic!("placement deletion keys must have a 56-byte stride"),
    }
    for (_, ty) in module.types.iter() {
        match ty.inner {
            wgpu::naga::TypeInner::Scalar(scalar)
            | wgpu::naga::TypeInner::Atomic(scalar)
            | wgpu::naga::TypeInner::Vector { scalar, .. } => {
                assert_ne!(scalar.kind, wgpu::naga::ScalarKind::Float);
                assert!(scalar.width <= 4);
            }
            _ => {}
        }
    }
}

#[cfg(feature = "terrain_scatter")]
#[test]
fn heightfield_scatter_uses_only_core_integer_features_and_six_storage_bindings() {
    let source = include_str!("../../src/shaders/scatter_heightfield.wgsl");
    let module = wgpu::naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|error| panic!("heightfield parse: {}", error.emit_to_string(source)));
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .expect("heightfield shader requires no optional capabilities");
    assert_eq!(module.entry_points.len(), 1);
    assert_eq!(module.entry_points[0].workgroup_size, [64, 1, 1]);
    for (space, expected) in [
        (wgpu::naga::AddressSpace::Uniform, 1),
        (
            wgpu::naga::AddressSpace::Storage {
                access: wgpu::naga::StorageAccess::LOAD,
            },
            3,
        ),
        (
            wgpu::naga::AddressSpace::Storage {
                access: wgpu::naga::StorageAccess::LOAD | wgpu::naga::StorageAccess::STORE,
            },
            3,
        ),
    ] {
        assert_eq!(
            module
                .global_variables
                .iter()
                .filter(|(_, var)| var.space == space)
                .count(),
            expected
        );
    }
    for (_, ty) in module.types.iter() {
        match ty.inner {
            wgpu::naga::TypeInner::Scalar(scalar)
            | wgpu::naga::TypeInner::Vector { scalar, .. } => {
                assert_ne!(scalar.kind, wgpu::naga::ScalarKind::Float);
                assert!(scalar.width <= 4);
            }
            _ => {}
        }
    }
}

#[cfg(feature = "gpu")]
#[test]
fn proxy_visibility_shader_parses_and_validates() {
    let source = include_str!("../../src/shaders/proxy_visibility.wgsl");
    let module =
        wgpu::naga::front::wgsl::parse_str(source).expect("world visibility WGSL must parse");
    let mut validator = wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::empty(),
    );
    validator
        .validate(&module)
        .expect("world visibility WGSL must validate");
}

#[cfg(feature = "gpu")]
#[test]
fn placement_indirect_count_reset_shader_parses_and_matches_abi() {
    use wgpu::naga::{AddressSpace, StorageAccess};

    let source = prism_world_gpu::PLACEMENT_INDIRECT_COUNT_RESET_WGSL;
    let module = wgpu::naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|error| panic!("placement indirect reset parse: {error}"));
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap_or_else(|error| panic!("placement indirect reset validation: {error}"));

    let [entry] = module.entry_points.as_slice() else {
        panic!("placement indirect reset must expose exactly one entry point");
    };
    assert_eq!(entry.name, "placement_indirect_count_reset_main");
    assert_eq!(entry.workgroup_size, [1, 1, 1]);

    let resources: Vec<_> = module.global_variables.iter().collect();
    let [(_, indirect)] = resources.as_slice() else {
        panic!("placement indirect reset must expose exactly one resource");
    };
    assert_eq!(indirect.binding.unwrap().group, 0);
    assert_eq!(indirect.binding.unwrap().binding, 0);
    assert_eq!(
        indirect.space,
        AddressSpace::Storage {
            access: StorageAccess::LOAD | StorageAccess::STORE,
        }
    );
}

#[cfg(feature = "gpu")]
#[test]
fn world_shaders_validate_and_match_declared_binding_counts() {
    for (name, source, storage, uniform) in [
        (
            "density",
            include_str!("../../src/shaders/proxy_density.wgsl"),
            4,
            2,
        ),
        (
            "density compact",
            include_str!("../../src/shaders/proxy_compact_density.wgsl"),
            4,
            1,
        ),
        ("dither", prism_world_gpu::DENSITY_DITHER_WGSL, 0, 0),
        (
            "integer scatter",
            include_str!("../../src/shaders/scatter.wgsl"),
            3,
            1,
        ),
        (
            "integer scatter author field",
            include_str!("../../src/shaders/scatter_field.wgsl"),
            5,
            1,
        ),
        (
            "full-key scatter deletions",
            include_str!("../../src/shaders/scatter_deletion.wgsl"),
            6,
            1,
        ),
    ] {
        let module = wgpu::naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|error| panic!("{name} parse: {error}"));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("{name} validation: {error}"));
        let count = |predicate: fn(wgpu::naga::AddressSpace) -> bool| {
            module
                .global_variables
                .iter()
                .filter(|(_, variable)| predicate(variable.space))
                .count()
        };
        assert_eq!(
            count(|space| matches!(space, wgpu::naga::AddressSpace::Storage { .. })),
            storage,
            "{name} storage ABI"
        );
        assert_eq!(
            count(|space| space == wgpu::naga::AddressSpace::Uniform),
            uniform,
            "{name} uniform ABI"
        );
    }
}

/// The terrain cull kernel must be pure integer arithmetic: no float, no atomic,
/// and exactly the binding set its Rust staging code declares.
#[cfg(feature = "planet_terrain_rhi")]
#[test]
fn terrain_cull_uses_only_integer_arithmetic_and_the_declared_binding_abi() {
    use prism_world_gpu::terrain_cull::{
        TERRAIN_CULL_CANDIDATE_BYTES, TERRAIN_CULL_CANDIDATE_ENTRY, TERRAIN_CULL_COMPACT_ENTRY,
        TERRAIN_CULL_COMPACT_WORKGROUP, TERRAIN_CULL_HZB_ENTRY, TERRAIN_CULL_UNIFORM_BYTES,
        TERRAIN_CULL_WGSL, TERRAIN_CULL_WORKGROUP,
    };
    use wgpu::naga::{AddressSpace, StorageAccess};

    let source = TERRAIN_CULL_WGSL;
    let module = wgpu::naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|error| panic!("terrain cull parse: {}", error.emit_to_string(source)));
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .expect("the terrain cull kernel must need no optional capabilities");

    // Three entries sharing one bind set: the per-candidate pass, the
    // hierarchical-Z per-candidate pass, and the single thread that compacts the
    // survivors into ascending indirect records. The two candidate entries differ
    // only in the occlusion rule they apply, so they share the whole prefix.
    assert_eq!(module.entry_points.len(), 3);
    let candidates = module
        .entry_points
        .iter()
        .find(|entry| entry.name == TERRAIN_CULL_CANDIDATE_ENTRY)
        .expect("the per-candidate entry point");
    assert_eq!(
        candidates.workgroup_size,
        [TERRAIN_CULL_WORKGROUP, 1, 1],
        "one thread per candidate, {TERRAIN_CULL_WORKGROUP} per workgroup"
    );
    let hzb = module
        .entry_points
        .iter()
        .find(|entry| entry.name == TERRAIN_CULL_HZB_ENTRY)
        .expect("the hierarchical-Z per-candidate entry point");
    assert_eq!(
        hzb.workgroup_size,
        [TERRAIN_CULL_WORKGROUP, 1, 1],
        "the hierarchy pass walks one candidate per thread"
    );
    let compact = module
        .entry_points
        .iter()
        .find(|entry| entry.name == TERRAIN_CULL_COMPACT_ENTRY)
        .expect("the compaction entry point");
    assert_eq!(
        compact.workgroup_size,
        [TERRAIN_CULL_COMPACT_WORKGROUP, 1, 1],
        "compaction must be a serial walk so tile order is deterministic"
    );

    // Zero float, zero atomic: a compute kernel that picked up either would
    // make the records device dependent.
    for (_, ty) in module.types.iter() {
        match ty.inner {
            wgpu::naga::TypeInner::Scalar(scalar)
            | wgpu::naga::TypeInner::Vector { scalar, .. } => {
                assert_ne!(scalar.kind, wgpu::naga::ScalarKind::Float);
                assert!(scalar.width <= 4);
            }
            wgpu::naga::TypeInner::Atomic(_) => {
                panic!("the terrain cull kernel must not declare an atomic type")
            }
            _ => {}
        }
    }

    let mut seen = [false; 6];
    for (_, variable) in module.global_variables.iter() {
        let binding = variable.binding.expect("every resource is bound");
        assert_eq!(binding.group, 0);
        let slot = binding.binding as usize;
        assert!(slot < seen.len(), "unexpected binding {slot}");
        assert!(!seen[slot], "binding {slot} is declared twice");
        seen[slot] = true;
        let expected = match slot {
            0 => AddressSpace::Uniform,
            1 | 3 | 5 => AddressSpace::Storage {
                access: StorageAccess::LOAD,
            },
            2 | 4 => AddressSpace::Storage {
                access: StorageAccess::LOAD | StorageAccess::STORE,
            },
            _ => unreachable!(),
        };
        assert_eq!(variable.space, expected, "binding {slot} access");
    }
    assert!(seen.iter().all(|slot| *slot), "all six bindings are used");

    // The uniform is nine vec4<i32> rows and the candidate block is four, which
    // is what the Rust side packs and what the size asserts claim.
    let uniform = module
        .global_variables
        .iter()
        .find(|(_, variable)| match variable.binding {
            Some(binding) => binding.binding == 0,
            None => false,
        })
        .map(|(handle, _)| handle)
        .expect("the uniform binding");
    let uniform = &module.types[module.global_variables[uniform].ty];
    let wgpu::naga::TypeInner::Array {
        base,
        size: wgpu::naga::ArraySize::Constant(rows),
        stride,
    } = uniform.inner
    else {
        panic!("the uniform must be a fixed-size array");
    };
    assert_eq!(rows.get(), 9, "nine vec4 rows");
    assert_eq!(stride, 16, "vec4<i32> stride");
    assert_eq!(
        u64::from(rows.get()) * u64::from(stride),
        TERRAIN_CULL_UNIFORM_BYTES
    );
    let wgpu::naga::TypeInner::Vector { size, scalar } = module.types[base].inner else {
        panic!("the uniform element must be a vector");
    };
    assert_eq!(size, wgpu::naga::VectorSize::Quad);
    assert_eq!(scalar.kind, wgpu::naga::ScalarKind::Sint);
    assert_eq!(scalar.width, 4);
    assert_eq!(
        4 * 16,
        TERRAIN_CULL_CANDIDATE_BYTES,
        "the candidate block is four vec4 rows"
    );
}

/// The scatter cull kernel must be pure integer arithmetic with the exact eight
/// binding set its Rust staging code declares: no float, no atomic, and a
/// uniform that is nine `vec4<i32>` rows.
#[cfg(feature = "gpu")]
#[test]
fn scatter_cull_uses_only_integer_arithmetic_and_the_declared_binding_abi() {
    use prism_world_gpu::scatter_cull::{
        SCATTER_CULL_CANDIDATE_BYTES, SCATTER_CULL_CANDIDATE_ENTRY, SCATTER_CULL_COMPACT_ENTRY,
        SCATTER_CULL_COMPACT_WORKGROUP, SCATTER_CULL_UNIFORM_BYTES, SCATTER_CULL_WGSL,
        SCATTER_CULL_WORKGROUP,
    };
    use wgpu::naga::{AddressSpace, StorageAccess};

    let source = SCATTER_CULL_WGSL;
    let module = wgpu::naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|error| panic!("scatter cull parse: {}", error.emit_to_string(source)));
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .expect("the scatter cull kernel must need no optional capabilities");

    // Two entries sharing one bind set: the per-instance candidate pass, and the
    // single thread that compacts survivors into group-major indirect records.
    assert_eq!(module.entry_points.len(), 2);
    let candidates = module
        .entry_points
        .iter()
        .find(|entry| entry.name == SCATTER_CULL_CANDIDATE_ENTRY)
        .expect("the per-instance entry point");
    assert_eq!(
        candidates.workgroup_size,
        [SCATTER_CULL_WORKGROUP, 1, 1],
        "one thread per instance, {SCATTER_CULL_WORKGROUP} per workgroup"
    );
    let compact = module
        .entry_points
        .iter()
        .find(|entry| entry.name == SCATTER_CULL_COMPACT_ENTRY)
        .expect("the compaction entry point");
    assert_eq!(
        compact.workgroup_size,
        [SCATTER_CULL_COMPACT_WORKGROUP, 1, 1],
        "compaction must be a serial walk so the group order is deterministic"
    );

    // Zero float, zero atomic: either would make the records device dependent
    // and the byte-for-byte comparison with the host twin meaningless.
    for (_, ty) in module.types.iter() {
        match ty.inner {
            wgpu::naga::TypeInner::Scalar(scalar)
            | wgpu::naga::TypeInner::Vector { scalar, .. } => {
                assert_ne!(scalar.kind, wgpu::naga::ScalarKind::Float);
                assert!(scalar.width <= 4);
            }
            wgpu::naga::TypeInner::Atomic(_) => {
                panic!("the scatter cull kernel must not declare an atomic type")
            }
            _ => {}
        }
    }

    let mut seen = [false; 8];
    for (_, variable) in module.global_variables.iter() {
        let binding = variable.binding.expect("every resource is bound");
        assert_eq!(binding.group, 0);
        let slot = binding.binding as usize;
        assert!(slot < seen.len(), "unexpected binding {slot}");
        assert!(!seen[slot], "binding {slot} is declared twice");
        seen[slot] = true;
        let load = AddressSpace::Storage {
            access: StorageAccess::LOAD,
        };
        let load_store = AddressSpace::Storage {
            access: StorageAccess::LOAD | StorageAccess::STORE,
        };
        let expected = match slot {
            0 => AddressSpace::Uniform,
            1..=3 => load,
            4..=7 => load_store,
            _ => unreachable!(),
        };
        assert_eq!(variable.space, expected, "binding {slot} access");
    }
    assert!(seen.iter().all(|slot| *slot), "all eight bindings are used");

    // The uniform is nine vec4<i32> rows and the candidate block is four.
    let uniform = module
        .global_variables
        .iter()
        .find(|(_, variable)| match variable.binding {
            Some(binding) => binding.binding == 0,
            None => false,
        })
        .map(|(handle, _)| handle)
        .expect("the uniform binding");
    let uniform = &module.types[module.global_variables[uniform].ty];
    let wgpu::naga::TypeInner::Array {
        base,
        size: wgpu::naga::ArraySize::Constant(rows),
        stride,
    } = uniform.inner
    else {
        panic!("the uniform must be a fixed-size array");
    };
    assert_eq!(rows.get(), 9, "nine vec4 rows");
    assert_eq!(stride, 16, "vec4<i32> stride");
    assert_eq!(
        u64::from(rows.get()) * u64::from(stride),
        SCATTER_CULL_UNIFORM_BYTES
    );
    let wgpu::naga::TypeInner::Vector { size, scalar } = module.types[base].inner else {
        panic!("the uniform element must be a vector");
    };
    assert_eq!(size, wgpu::naga::VectorSize::Quad);
    assert_eq!(scalar.kind, wgpu::naga::ScalarKind::Sint);
    assert_eq!(scalar.width, 4);
    assert_eq!(
        4 * 16,
        SCATTER_CULL_CANDIDATE_BYTES,
        "the candidate block is four vec4 rows"
    );
}

/// The water shading kernel is gated on nothing but `gpu`, and it lives in a
/// `#[path]`-free module, so it can be validated without a device.
#[test]
fn water_shading_kernel_parses_validates_and_binds_one_record_per_cell() {
    use wgpu::naga::{AddressSpace, ScalarKind, StorageAccess, TypeInner};

    let source = include_str!("../../src/shaders/water_shading.wgsl");
    let module = wgpu::naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|error| panic!("water shading: {}", error.emit_to_string(source)));
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap_or_else(|error| panic!("water shading: {error}"));

    let [entry] = module.entry_points.as_slice() else {
        panic!("water shading must expose exactly one entry point");
    };
    assert_eq!(entry.name, "water_shading_main");
    assert_eq!(entry.workgroup_size, [64, 1, 1]);

    let mut bindings = std::collections::BTreeMap::new();
    for (_, variable) in module.global_variables.iter() {
        if let Some(binding) = variable.binding {
            assert_eq!(binding.group, 0);
            assert!(bindings.insert(binding.binding, variable).is_none());
        }
    }
    assert_eq!(bindings.len(), 3);
    assert_eq!(bindings[&0].space, AddressSpace::Uniform);
    assert_eq!(
        bindings[&1].space,
        AddressSpace::Storage {
            access: StorageAccess::LOAD
        }
    );
    assert_eq!(
        bindings[&2].space,
        AddressSpace::Storage {
            access: StorageAccess::LOAD | StorageAccess::STORE,
        }
    );

    // The kernel is integer-only on purpose: a float anywhere would make the
    // device and the host twin diverge in the last bits.
    for (_, ty) in module.types.iter() {
        if let TypeInner::Scalar(scalar) | TypeInner::Vector { scalar, .. } = ty.inner {
            assert_ne!(scalar.kind, ScalarKind::Float);
        }
    }
}

/// The composite pass is the consumer of the shading records, so it is parsed and
/// validated here as well: a shader that never reached a device used to be able to
/// carry a parse error for a whole slice. This test is deliberately below the
/// `gpu` feature gate — it needs naga, not an adapter.
#[test]
fn water_shading_pass_composites_two_entries_over_three_bindings() {
    use wgpu::naga::{AddressSpace, ScalarKind, ShaderStage, StorageAccess, TypeInner};

    let source = include_str!("../../src/shaders/water_shading_pass.wgsl");
    let module = wgpu::naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|error| panic!("water shading pass: {}", error.emit_to_string(source)));
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap_or_else(|error| panic!("water shading pass: {error}"));

    // A raster pass is a vertex/fragment pair; both entries must exist under the
    // names the Rust side pins as ABI constants.
    let mut stages = std::collections::BTreeMap::new();
    for entry in &module.entry_points {
        assert!(
            stages.insert(entry.name.clone(), entry.stage).is_none(),
            "duplicate entry point {}",
            entry.name
        );
    }
    assert_eq!(
        stages.len(),
        2,
        "a raster pass has exactly two entry points"
    );
    assert_eq!(
        stages.get("water_shading_pass_vs"),
        Some(&ShaderStage::Vertex)
    );
    assert_eq!(
        stages.get("water_shading_pass_fs"),
        Some(&ShaderStage::Fragment)
    );

    // One 128-byte uniform, one read-only record buffer and one read-only grid
    // buffer: the pass never writes storage, so it cannot race the kernel.
    let mut bindings = std::collections::BTreeMap::new();
    for (_, variable) in module.global_variables.iter() {
        if let Some(binding) = variable.binding {
            assert_eq!(binding.group, 0);
            assert!(bindings.insert(binding.binding, variable).is_none());
        }
    }
    assert_eq!(bindings.len(), 3);
    assert_eq!(bindings[&0].space, AddressSpace::Uniform);
    assert_eq!(
        bindings[&1].space,
        AddressSpace::Storage {
            access: StorageAccess::LOAD
        }
    );
    assert_eq!(
        bindings[&2].space,
        AddressSpace::Storage {
            access: StorageAccess::LOAD
        }
    );

    // The shading arithmetic is integer Q16.16: floats are allowed only because
    // the clip-space transform and the final unorm conversion need them, so no
    // half or double precision may appear anywhere.
    for (_, ty) in module.types.iter() {
        if let TypeInner::Scalar(scalar) | TypeInner::Vector { scalar, .. } = ty.inner {
            if scalar.kind == ScalarKind::Float {
                assert_eq!(
                    scalar.width, 4,
                    "only f32 may appear: half or double would diverge from the twin"
                );
            }
        }
    }

    // No atomics anywhere: one shading record is read by exactly one fragment and
    // nothing is accumulated, so an atomic would be a design error. Both storage
    // bindings are declared read-only above, so a write would already fail
    // validation; the source check pins the intent as well.
    let code: String = source
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !code.contains("atomic"),
        "the composite pass must not use atomics"
    );
}
