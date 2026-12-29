#!/usr/bin/env python3
"""Controlled-machine ECS regression gate (Python stdlib only).

Run from any directory; --target-dir must name the shared build directory.
An operator must reserve an idle/exclusive runner before acknowledging it:

  python3 tools/ecs-perf/gate.py measure --controlled-machine \
    --machine-id ecs-perf-01 --cpu-set 2-5 \
    --target-dir /private/tmp/prism-ecs-completion-target \
    --policy tools/ecs-perf/controlled-policy.json \
    --output /tmp/ecs-measurement.json
  python3 tools/ecs-perf/gate.py record-baseline \
    --measurement /tmp/ecs-measurement.json --baseline /persistent/ecs-baseline.json
  python3 tools/ecs-perf/gate.py compare --baseline /persistent/ecs-baseline.json \
    --measurement /tmp/ecs-measurement.json \
    --policy tools/ecs-perf/controlled-policy.json

record-baseline never silently updates a baseline; replacement requires --replace.
compare returns 1 on a regression, 2 on invalid/incompatible input, 0 on success.
Schema 3 retains five serial fresh test-process runs (101 samples per metric
per process). The repository policy gates the worst process P50/P95/P99
independently, never pooled samples. Diagnostic dry-runs use
separate commands and artifacts and are never acceptance-eligible.
Source revisions may differ; machine, toolchain/build configuration, benchmark
source, metric set and sample counts must match. No local timing is a hardware
claim, and a machine fingerprint cannot itself prove runner exclusivity.
"""

import argparse
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import re
import stat
import statistics
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
PREFIX = "PRISM_ECS_PERF_V2 "
PRODUCER_PREFIX = "PRISM_ECS_PERF_CONTRACT_V1 "
PORTABLE_COMPLEXITY_PREFIX = "PRISM_ECS_COMPLEXITY_V1 "
PORTABLE_TIMING_PREFIX = "PRISM_ECS_TIMING_V1 "
SCHEMA = 3
SAMPLES = 101
WARMUPS = 5
PROCESS_RUNS = 5
DEFAULT_POLICY = ROOT / "tools/ecs-perf/controlled-policy.json"
PERCENTILES = {"p50": 0.50, "p95": 0.95, "p99": 0.99}
PORTABLE_SAMPLES = 9
ENTITIES = 1_000_000
DIRTY_WRITES = 10_000
DIRTY_WINDOW_WRITES = 5_000
DIRTY_QUERIES = 2
COLUMN_CHANGE_LOG_CAPACITY = 8192
DIRTY_ROWS_PER_CHUNK = 32
METRICS = {
    "spawn_batch": ENTITIES,
    "serial_propagate": ENTITIES,
    "parallel_propagate_1": ENTITIES,
    "parallel_propagate_4": ENTITIES,
    "query_cache_idle": 1024,
    "dirty_idle": 10_000,
    "dirty_clustered": DIRTY_QUERIES,
    "dirty_scattered": DIRTY_QUERIES,
    "dirty_gap_fallback": 1,
    "changed_scan": ENTITIES,
    "simd_add": ENTITIES,
}
METRIC_UNIT_NAMES = {
    name: ("query_calls" if name.startswith(("query_cache", "dirty_"))
           else "f32_elements" if name == "simd_add" else "entities")
    for name in METRICS
}
FEATURES = "multi_thread,simd"
TEST = "perf_gate::controlled_samples"
PORTABLE_TEST = "perf_gate::portable_complexity_samples"
MAX_SAMPLE_NS = 2**64 - 1
PORTABLE_COMPLEXITY_METRICS = {
    "query_match_cold_calls": 1,
    "query_match_warm_calls": 1,
    "query_match_new_archetype_calls": 1,
    "dirty_chunks_output": 2,
    "changed_scan_rows": 2,
    "dirty_journal_records_scanned": 1,
    "dirty_candidate_chunk_marks": 1,
    "dirty_candidate_archetype_checks": 1,
    "dirty_index_summaries_tested": 1,
    "dirty_merged_candidates": 1,
    "dirty_reported_chunks": 1,
}
PORTABLE_COMPLEXITY_POINTS = {
    ("query_match_cold_calls", 3),
    ("query_match_warm_calls", 3),
    ("query_match_new_archetype_calls", 4),
    ("dirty_chunks_output", 256),
    ("dirty_chunks_output", 16384),
    ("changed_scan_rows", 256),
    ("changed_scan_rows", 16384),
    ("dirty_journal_records_scanned", 131072),
    ("dirty_candidate_chunk_marks", 131072),
    ("dirty_candidate_archetype_checks", 131072),
    ("dirty_index_summaries_tested", 131072),
    ("dirty_merged_candidates", 131072),
    ("dirty_reported_chunks", 131072),
}
# Workload sizes and result cardinalities are correctness, not cost budgets.
# A missing result must never pass as an optimization.
PORTABLE_CHANGED_UNITS = {
    point: (0 if point[0] in ("query_match_cold_calls", "query_match_warm_calls")
            else 1 if point[0] == "query_match_new_archetype_calls"
            else 3 if point[1] in (256, 16384) else 4096)
    for point in PORTABLE_COMPLEXITY_POINTS
}
PORTABLE_EXACT_METRICS = {
    "dirty_chunks_output", "changed_scan_rows", "dirty_merged_candidates", "dirty_reported_chunks",
}
PORTABLE_TIMING_METRICS = {
    "dirty_chunks_256": 256,
    "changed_scan_256": 256,
    "dirty_chunks_16384": 16384,
    "changed_scan_16384": 16384,
}
# Conservative workspace-wide superset of the local Rust execution closure,
# including proc macros, path dependencies and native build-script sources.
# Do not read arbitrary untracked files (credentials, reports, large assets).
SOURCE_SUFFIXES = {".rs", ".c", ".h", ".cc", ".cpp", ".hpp", ".s", ".S",
                   ".sh", ".py", ".cmake", ".bat", ".ps1"}
SOURCE_NAMES = {"Cargo.toml", "Cargo.lock", "rust-toolchain", "rust-toolchain.toml",
                "Makefile", "CMakeLists.txt"}
SOURCE_SKIP_DIRS = {".git", "target", "node_modules", "__pycache__", "venv", ".venv",
                    ".aws", ".ssh", ".codex", ".agents"}


def is_source_input(path):
    return (path.suffix in SOURCE_SUFFIXES or path.name in SOURCE_NAMES
            or (path.parent.name == ".cargo" and path.name in {"config", "config.toml"}))


class GateError(ValueError):
    """Invalid measurement, configuration or incompatible baseline."""


def parse_cpu_set(value):
    cpus = set()
    for item in value.split(","):
        item = item.strip()
        if not item:
            raise GateError("CPU set contains an empty item")
        if "-" in item:
            start_text, end_text = item.split("-", 1)
            try:
                start, end = int(start_text), int(end_text)
            except ValueError as error:
                raise GateError(f"invalid CPU range: {item!r}") from error
            if start < 0 or end < start:
                raise GateError(f"invalid CPU range: {item!r}")
            cpus.update(range(start, end + 1))
        else:
            try:
                cpu = int(item)
            except ValueError as error:
                raise GateError(f"invalid CPU id: {item!r}") from error
            if cpu < 0:
                raise GateError(f"invalid CPU id: {item!r}")
            cpus.add(cpu)
    if len(cpus) < 4:
        raise GateError("controlled ECS measurements require at least four pinned logical CPUs")
    return sorted(cpus)


def pin_cpu_set(value):
    if not sys.platform.startswith("linux") or not hasattr(os, "sched_setaffinity"):
        raise GateError("controlled CPU pinning requires Linux sched_setaffinity")
    requested = parse_cpu_set(value)
    available = set(os.sched_getaffinity(0))
    unavailable = sorted(set(requested) - available)
    if unavailable:
        raise GateError(f"requested CPUs are outside the process affinity mask: {unavailable}")
    os.sched_setaffinity(0, requested)
    if sorted(os.sched_getaffinity(0)) != requested:
        raise GateError("kernel did not retain the requested CPU affinity")
    return requested


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def read_optional(path):
    try:
        return Path(path).read_text().strip()
    except FileNotFoundError:
        return None


def command_output(args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def optional_command_output(args):
    try:
        return command_output(args)
    except (OSError, subprocess.CalledProcessError):
        return None


# Stable configuration only: never usage counters, PSI, current memory or PIDs.
# Missing optional kernel/controller files are explicit, not confused with an
# unreadable file. Keep every ancestor: a leaf's "max" does not remove a parent
# quota, and cpu weights/memory.high matter even without a hard leaf limit.
CGROUP_V2_FILES = (
    "cgroup.controllers", "cgroup.subtree_control", "cgroup.type",
    "cpu.max", "cpu.max.burst", "cpu.weight", "cpu.weight.nice",
    "cpu.uclamp.min", "cpu.uclamp.max", "cpu.idle",
    "cpuset.cpus", "cpuset.cpus.effective", "cpuset.mems", "cpuset.mems.effective",
    "cpuset.cpus.partition", "memory.max", "memory.high", "memory.low", "memory.min",
    "memory.swap.max", "memory.swap.high", "memory.zswap.max", "memory.zswap.writeback",
    "memory.oom.group", "pids.max", "io.max", "io.weight",
)
CGROUP_V1_FILES = {
    "cpu": ("cpu.cfs_quota_us", "cpu.cfs_period_us", "cpu.cfs_burst_us", "cpu.shares",
            "cpu.rt_runtime_us", "cpu.rt_period_us"),
    "cpuset": ("cpuset.cpus", "cpuset.effective_cpus", "cpuset.mems", "cpuset.effective_mems",
               "cpuset.cpu_exclusive", "cpuset.mem_exclusive", "cpuset.sched_load_balance"),
    "memory": ("memory.limit_in_bytes", "memory.soft_limit_in_bytes", "memory.memsw.limit_in_bytes",
               "memory.kmem.limit_in_bytes", "memory.use_hierarchy", "memory.swappiness"),
    "pids": ("pids.max",),
    "blkio": ("blkio.weight", "blkio.weight_device", "blkio.throttle.read_bps_device",
              "blkio.throttle.write_bps_device", "blkio.throttle.read_iops_device",
              "blkio.throttle.write_iops_device"),
}


def cgroup_path(value):
    if (not isinstance(value, str) or not value.startswith("/") or "\x00" in value
            or (value != "/" and any(part in ("", ".", "..") for part in value[1:].split("/")))):
        raise GateError("unsafe/noncanonical cgroup path")
    return PurePosixPath(value)


def mountinfo_path(value):
    # mountinfo escapes spaces, tabs, newlines and backslashes, not arbitrary
    # octal bytes. Decode exactly once (a literal '\\040' must stay literal).
    if re.search(r"\\(?!040|011|012|134)", value):
        raise GateError("invalid mountinfo path escape")
    decoded = re.sub(r"\\(040|011|012|134)", lambda match: chr(int(match[1], 8)), value)
    return str(cgroup_path(decoded))


def cgroup_files(version, controllers):
    if version == 2:
        return set(CGROUP_V2_FILES)
    return {name for controller in controllers for name in CGROUP_V1_FILES.get(controller, ())}


def cgroup_ancestor_paths(process_path, mount_root):
    process, root = cgroup_path(process_path), cgroup_path(mount_root)
    if not process.is_relative_to(root):
        raise GateError("cgroup membership is outside the mounted hierarchy root")
    ancestors = []
    while True:
        ancestors.append(str(process))
        if process == root:
            return ancestors
        process = process.parent


def read_cgroup_directory(directory, names):
    # Use dirfds/O_NOFOLLOW at every component, including the mount point.
    # resolve()+read_text() alone would follow a swapped symlink outside sysfs.
    parts = cgroup_path(str(directory)).parts
    descriptor = None
    try:
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        descriptor = os.open("/", flags)
        for part in parts[1:]:
            next_descriptor = os.open(part, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = next_descriptor
        result = {}
        for name in sorted(names):
            try:
                file_descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                                          dir_fd=descriptor)
            except FileNotFoundError:
                result[name] = {"state": "missing"}
                continue
            with os.fdopen(file_descriptor, "r", encoding="utf-8") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise GateError("cgroup control is not a regular file")
                value = stream.read(1024 * 1024 + 1)
                if len(value) > 1024 * 1024:
                    raise GateError("cgroup control exceeds fingerprint size limit")
            result[name] = {"state": "read", "value": value.strip()}
        return result
    except (OSError, UnicodeError) as error:
        raise GateError(f"cannot safely read cgroup directory {directory}: {error}") from error
    finally:
        if descriptor is not None:
            os.close(descriptor)


def linux_cgroup_fingerprint(proc_root=Path("/proc")):
    try:
        membership_text = (proc_root / "self/cgroup").read_text()
        mount_text = (proc_root / "self/mountinfo").read_text()
    except (OSError, UnicodeError) as error:
        raise GateError(f"cannot read process cgroup membership/mountinfo: {error}") from error
    memberships = []
    seen_ids, seen_controllers = set(), set()
    for line in membership_text.splitlines():
        fields = line.split(":", 2)
        if len(fields) != 3 or not re.fullmatch(r"0|[1-9][0-9]*", fields[0]):
            raise GateError("invalid /proc/self/cgroup record")
        hierarchy, controller_text, path = fields
        controllers = sorted(controller_text.split(",")) if controller_text else []
        if ((hierarchy == "0") != (not controllers) or hierarchy in seen_ids
                or len(set(controllers)) != len(controllers)
                or any(not re.fullmatch(r"[a-zA-Z0-9_=.-]+", item) for item in controllers)
                or seen_controllers.intersection(controllers)):
            raise GateError("ambiguous /proc/self/cgroup hierarchy/controllers")
        cgroup_path(path)
        memberships.append({"hierarchy": int(hierarchy), "controllers": controllers, "path": path})
        seen_ids.add(hierarchy)
        seen_controllers.update(controllers)
    if not memberships:
        raise GateError("empty /proc/self/cgroup membership")
    mounts = []
    for line in mount_text.splitlines():
        fields = line.split()
        if "-" not in fields:
            raise GateError("invalid /proc/self/mountinfo record")
        separator = fields.index("-")
        if separator < 6 or len(fields) != separator + 4:
            raise GateError("invalid /proc/self/mountinfo fields")
        filesystem = fields[separator + 1]
        if filesystem in ("cgroup", "cgroup2"):
            mounts.append({"version": 2 if filesystem == "cgroup2" else 1,
                           "root": mountinfo_path(fields[3]), "point": mountinfo_path(fields[4]),
                           "options": set(fields[separator + 3].split(","))})
    hierarchies = []
    for membership in sorted(memberships, key=lambda item: item["hierarchy"]):
        controllers, process_path = membership["controllers"], membership["path"]
        version = 1 if controllers else 2
        if not cgroup_files(version, controllers):
            continue  # e.g. v1 cpuacct or name=systemd: no resource controls.
        candidates = [mount for mount in mounts if mount["version"] == version
                      and (version == 2 or set(controllers) <= mount["options"])
                      and cgroup_path(process_path).is_relative_to(cgroup_path(mount["root"]))]
        if not candidates:
            raise GateError("no visible cgroup mount covers the process resource hierarchy")
        # A broader mount exposes more ancestors than a subtree bind mount.
        mount = min(candidates, key=lambda item: (len(cgroup_path(item["root"]).parts), item["point"]))
        ancestors = []
        for path in cgroup_ancestor_paths(process_path, mount["root"]):
            directory = Path(mount["point"]) / cgroup_path(path).relative_to(cgroup_path(mount["root"]))
            ancestors.append({"path": path, "limits": read_cgroup_directory(
                directory, cgroup_files(version, controllers))})
        hierarchies.append({"version": version, "controllers": controllers,
                            "mount_root": mount["root"], "mount_point": mount["point"],
                            "process_path": process_path, "hidden_ancestors": mount["root"] != "/",
                            "ancestors": ancestors})
    if not hierarchies:
        raise GateError("no visible process resource cgroup hierarchy")
    # A cgroup namespace can conceal host ancestors even when mount root is '/'.
    # This records visible constraints, NOT proof of host-root visibility or
    # exclusive reservation; the operator must provide a host-level runner.
    try:
        if ((proc_root / "self/cgroup").read_text() != membership_text
                or (proc_root / "self/mountinfo").read_text() != mount_text):
            raise GateError("process cgroup membership/mounts changed while fingerprinting")
    except (OSError, UnicodeError) as error:
        raise GateError(f"cannot recheck process cgroup membership/mountinfo: {error}") from error
    result = {"schema": 1, "visibility": "visible-mount-ancestors-only",
              "memberships": sorted(memberships, key=lambda item: item["hierarchy"]),
              "hierarchies": hierarchies}
    validate_cgroup_fingerprint(result, controlled=False)
    return result


def machine_fingerprint(machine_id):
    if not machine_id.strip():
        raise GateError("--machine-id must identify the managed physical runner")
    info = {
        "managed_id": machine_id,
        "hostname": platform.node(),
        "system": platform.system(),
        "release": platform.release(),
        "architecture": platform.machine(),
        "logical_cpus": os.cpu_count(),
    }
    if sys.platform.startswith("linux"):
        # Do not hash transient MHz, load averages, available RAM or process ids.
        fields = {"model name", "vendor_id", "cpu family", "model", "stepping", "microcode", "flags"}
        cpu = {}
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            key, sep, value = line.partition(":")
            if sep and key.strip() in fields:
                cpu.setdefault(key.strip(), set()).add(value.strip())
        if not cpu.get("model name"):
            raise GateError("cannot identify CPU model on this Linux host")
        info["cpu"] = {key: sorted(values) for key, values in cpu.items()}
        info["affinity"] = sorted(os.sched_getaffinity(0))
        info["memory_total"] = next(
            line for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemTotal:")
        )
        info["governors"] = {
            path.parent.name: path.read_text().strip()
            for path in sorted(Path("/sys/devices/system/cpu/cpufreq").glob("policy*/scaling_governor"))
        }
        info["boost"] = {
            path: read_optional(path)
            for path in [
                "/sys/devices/system/cpu/cpufreq/boost",
                "/sys/devices/system/cpu/intel_pstate/no_turbo",
            ]
        }
        info["cgroup_limits"] = linux_cgroup_fingerprint()
    elif sys.platform == "darwin":
        info["hardware"] = {
            key: optional_command_output(["sysctl", "-n", key])
            for key in ["machdep.cpu.brand_string", "hw.model", "hw.memsize", "hw.physicalcpu", "hw.logicalcpu"]
        }
    else:
        raise GateError("controlled measurements currently support Linux and macOS only")
    return info


def build_fingerprint():
    # Record all inherited Cargo/Rust build overrides, excluding cache locations,
    # presentation flags and job count (which affect build time, not sample time).
    excluded = {"CARGO_HOME", "CARGO_TARGET_DIR", "CARGO_TERM_COLOR", "CARGO_TERM_PROGRESS_WHEN", "CARGO_BUILD_JOBS"}
    env = {
        key: value for key, value in sorted(os.environ.items())
        if key not in excluded and (key.startswith(("CARGO_PROFILE_", "CARGO_TARGET_", "CARGO_BUILD_"))
                                   or key in {"RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RUSTC", "RUSTUP_TOOLCHAIN", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER", "CARGO_INCREMENTAL", "LD_PRELOAD", "LD_LIBRARY_PATH", "DYLD_INSERT_LIBRARIES", "DYLD_LIBRARY_PATH", "MALLOC_CONF", "GLIBC_TUNABLES"})
    }
    # Cargo configuration can change code generation without an env override.
    configs = {}
    directories = list(ROOT.parents) + [ROOT]
    directories.append(Path(os.environ.get("CARGO_HOME", str(Path.home() / ".cargo"))))
    for index, directory in enumerate(directories):
        cargo_dir = directory if index == len(directories) - 1 else directory / ".cargo"
        for name in ["config", "config.toml"]:
            path = cargo_dir / name
            if path.is_file():
                configs[f"{index}/{name}"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "rustc": command_output([os.environ.get("RUSTC", "rustc"), "-Vv"]),
        "cargo": command_output(["cargo", "-V"]),
        "features": FEATURES,
        "profile": "release",
        "environment": env,
        "cargo_configs": configs,
        "workspace_manifest_sha256": hashlib.sha256((ROOT / "Cargo.toml").read_bytes()).hexdigest(),
    }


def strict_json(text):
    """Use the same fail-closed JSON rules for wire records and saved evidence."""
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise GateError(f"duplicate JSON field: {key}")
            result[key] = value
        return result

    def reject_constant(value):
        raise GateError(f"non-finite JSON number: {value}")

    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            reject_constant(value)
        return number

    return json.loads(text, object_pairs_hook=unique_object, parse_constant=reject_constant,
                      parse_float=finite_float)


def protocol_record(line, prefix, fields):
    try:
        record = strict_json(line.split(prefix, 1)[1])
    except (json.JSONDecodeError, IndexError) as error:
        raise GateError(f"invalid protocol record: {line}") from error
    if not isinstance(record, dict) or set(record) != set(fields):
        raise GateError(f"invalid protocol record fields: {line}")
    return record


def producer_config():
    return {
        "protocol": PREFIX.strip(), "samples": SAMPLES, "warmups": WARMUPS,
        "dirty_writes_per_sample": DIRTY_WRITES,
        "dirty_writes_per_window": DIRTY_WINDOW_WRITES,
        "dirty_queries_per_sample": DIRTY_QUERIES,
        "dirty_rows_per_chunk": DIRTY_ROWS_PER_CHUNK,
        "column_change_log_capacity": COLUMN_CHANGE_LOG_CAPACITY,
        "dirty_gap_writes_per_window": DIRTY_WRITES,
        "dirty_gap_queries_per_sample": 1,
    }


def parse_samples(output):
    collected = {name: {} for name in METRICS}
    declared = False
    for line in output.splitlines():
        if PRODUCER_PREFIX in line:
            if declared:
                raise GateError("duplicate producer contract")
            record = protocol_record(line, PRODUCER_PREFIX, producer_config())
            if digest(record) != digest(producer_config()):
                raise GateError("producer sampling contract mismatch")
            declared = True
            continue
        if PREFIX not in line:
            if "PRISM_ECS_PERF_" in line:
                raise GateError("unsupported controlled producer protocol")
            continue
        if not declared:
            raise GateError("missing producer contract before samples")
        record = protocol_record(line, PREFIX, ("metric", "sample", "ns", "units"))
        metric, index, ns, units = (record[key] for key in ["metric", "sample", "ns", "units"])
        if not isinstance(metric, str) or metric not in METRICS:
            raise GateError(f"unknown metric: {metric!r}")
        if type(index) is not int or not 0 <= index < SAMPLES:
            raise GateError("invalid sample index")
        if type(ns) is not int or not 0 < ns <= MAX_SAMPLE_NS:
            raise GateError("sample duration must be a positive integer number of ns")
        if type(units) is not int or units != METRICS[metric]:
            raise GateError(f"workload units changed for {metric}")
        if index in collected[metric]:
            raise GateError(f"duplicate sample {metric}/{index}")
        collected[metric][index] = ns
    if not declared or any(len(values) != SAMPLES for values in collected.values()):
        raise GateError("missing samples (test may have been filtered out or lacked required features)")
    return {
        name: {"units": METRICS[name], "samples_ns": [values[i] for i in range(SAMPLES)]}
        for name, values in collected.items()
    }


def parse_portable_samples(output):
    complexity = {}
    timing = {name: {} for name in PORTABLE_TIMING_METRICS}
    for line in output.splitlines():
        if PORTABLE_COMPLEXITY_PREFIX in line:
            record = protocol_record(line, PORTABLE_COMPLEXITY_PREFIX,
                                     ("metric", "world_units", "changed_units", "value"))
            metric, world_units, changed_units, value = (
                record[key] for key in ["metric", "world_units", "changed_units", "value"]
            )
            if not isinstance(metric, str) or metric not in PORTABLE_COMPLEXITY_METRICS:
                raise GateError(f"unknown portable complexity metric: {metric!r}")
            if (type(world_units) is not int or world_units <= 0 or
                    type(changed_units) is not int or changed_units < 0 or
                    type(value) is not int or value < 0):
                raise GateError("portable complexity fields must be nonnegative integers")
            key = (metric, world_units)
            if key in complexity:
                raise GateError(f"duplicate portable complexity record: {key}")
            complexity[key] = {
                "metric": metric,
                "world_units": world_units,
                "changed_units": changed_units,
                "value": value,
            }
        elif PORTABLE_TIMING_PREFIX in line:
            record = protocol_record(line, PORTABLE_TIMING_PREFIX, ("metric", "sample", "ns", "units"))
            metric, sample, ns, units = (
                record[key] for key in ["metric", "sample", "ns", "units"]
            )
            if not isinstance(metric, str) or metric not in PORTABLE_TIMING_METRICS:
                raise GateError(f"unknown portable timing metric: {metric!r}")
            if (type(sample) is not int or not 0 <= sample < PORTABLE_SAMPLES or
                    type(ns) is not int or not 0 < ns <= MAX_SAMPLE_NS or
                    type(units) is not int or units != PORTABLE_TIMING_METRICS[metric]):
                raise GateError(f"invalid portable timing record for {metric}")
            if sample in timing[metric]:
                raise GateError(f"duplicate portable timing sample: {metric}/{sample}")
            timing[metric][sample] = ns
        elif "PRISM_ECS_COMPLEXITY_" in line or "PRISM_ECS_TIMING_" in line:
            raise GateError("unsupported portable producer protocol")
    if set(complexity) != PORTABLE_COMPLEXITY_POINTS:
        raise GateError("portable complexity point set differs from the gate contract")
    if any(len(values) != PORTABLE_SAMPLES for values in timing.values()):
        raise GateError("missing portable timing samples")
    for key, record in complexity.items():
        if record["changed_units"] != PORTABLE_CHANGED_UNITS[key]:
            raise GateError(f"changed workload differs for {key}")
    return {
        "complexity": sorted(complexity.values(), key=lambda item: (item["metric"], item["world_units"])),
        "timing": {
            metric: [values[index] for index in range(PORTABLE_SAMPLES)]
            for metric, values in timing.items()
        },
    }


def portable_contract():
    benchmark = ROOT / "pkg/prism_ecs/tests/scale.rs"
    return {
        "protocol": PORTABLE_COMPLEXITY_PREFIX.strip(),
        "timing_protocol": PORTABLE_TIMING_PREFIX.strip(),
        "test": PORTABLE_TEST,
        "samples": PORTABLE_SAMPLES,
        "complexity_metrics": PORTABLE_COMPLEXITY_METRICS,
        "timing_metrics": PORTABLE_TIMING_METRICS,
        "complexity_points": [
            {"metric": metric, "world_units": world, "changed_units": PORTABLE_CHANGED_UNITS[(metric, world)],
             "comparison": "exact" if metric in PORTABLE_EXACT_METRICS else "upper_bound"}
            for metric, world in sorted(PORTABLE_COMPLEXITY_POINTS)
        ],
        "benchmark_sha256": hashlib.sha256(benchmark.read_bytes()).hexdigest(),
        "collector_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def portable_command(target, manifest):
    return [
        "cargo", "test", "--locked", "--offline", "--release", "--target-dir", str(target),
        "--manifest-path", str(manifest), "-p", "prism_ecs",
        "--features", FEATURES, "--test", "scale", PORTABLE_TEST,
        "--", "--exact", "--nocapture", "--test-threads=1",
    ]


def validate_portable_origin(source, command, created_at):
    # Reuse the source schema, but portable diagnostics may use a dirty checkout.
    validate_source_fingerprint(source, controlled=False)
    fingerprint_text(created_at, "portable measurement timestamp")
    # Python < 3.11 needs the ISO UTC suffix normalized explicitly.
    timestamp_text = created_at[:-1] + "+00:00" if created_at.endswith("Z") else created_at
    try:
        timestamp = datetime.fromisoformat(timestamp_text)
    except ValueError as error:
        raise GateError("invalid portable measurement timestamp") from error
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise GateError("portable measurement timestamp requires a timezone")
    expected = portable_command("/target", "/workspace/pkg/prism_ecs/Cargo.toml")
    if not isinstance(command, list) or len(command) != len(expected):
        raise GateError("invalid portable measurement command")
    for argument in command:
        fingerprint_text(argument, "portable command argument")
    # Absolute checkout/target paths may differ across machines and revisions.
    for flag in ("--target-dir", "--manifest-path"):
        index = expected.index(flag) + 1
        path = Path(command[index])
        if not path.is_absolute():
            raise GateError(f"portable command requires an absolute {flag} path")
        if flag == "--manifest-path" and path.parts[-3:] != ("pkg", "prism_ecs", "Cargo.toml"):
            raise GateError("portable command requires the prism_ecs manifest")
        expected[index] = command[index]
    if command != expected:
        raise GateError("portable measurement command differs from the workload contract")


def validate_portable(data, kind):
    if (kind not in ("portable-measurement", "portable-baseline")
            or not isinstance(data, dict) or type(data.get("schema")) is not int
            or data["schema"] != 1 or data.get("kind") != kind):
        raise GateError("unsupported portable measurement schema")
    contract = data.get("contract")
    if not isinstance(contract, dict) or digest(contract) != digest(portable_contract()):
        raise GateError("incompatible portable workload contract")
    if data.get("contract_sha256") != digest(contract):
        raise GateError("portable contract checksum mismatch")
    if data.get("acceptance_eligible") is not False:
        raise GateError("portable evidence is never controlled acceptance eligible")
    if kind == "portable-measurement":
        validate_portable_origin(data.get("source"), data.get("command"), data.get("created_at"))
    else:
        provenance = data.get("provenance")
        fingerprint_fields(provenance, {
            "kind", "measurement_contract_sha256", "measurement_sha256", "measurement_created_at",
            "command", "source", "timing_source_benchmark_sha256", "acceptance_eligible",
        }, "portable baseline provenance")
        if (provenance["kind"] != "recorded-portable-measurement"
                or provenance["acceptance_eligible"] is not False):
            raise GateError("invalid portable baseline provenance kind/eligibility")
        fingerprint_sha256(provenance["measurement_sha256"], "portable measurement")
        if (provenance["measurement_contract_sha256"] != data["contract_sha256"]
                or provenance["timing_source_benchmark_sha256"] != contract["benchmark_sha256"]):
            raise GateError("portable baseline provenance contract mismatch")
        # The retained digest is an audit reference, not a signature or proof of sampling.
        validate_portable_origin(provenance["source"], provenance["command"],
                                 provenance["measurement_created_at"])
    complexity = data.get("complexity")
    if not isinstance(complexity, list):
        raise GateError("missing portable complexity records")
    parsed_complexity = {}
    for record in complexity:
        fields = {"metric", "world_units", "changed_units", "value"}
        if kind == "portable-baseline":
            fields.add("tolerance_abs")
        if not isinstance(record, dict) or set(record) != fields:
            raise GateError("invalid portable complexity record")
        metric, world_units = record["metric"], record["world_units"]
        if (not isinstance(metric, str) or metric not in PORTABLE_COMPLEXITY_METRICS
                or type(world_units) is not int or world_units <= 0):
            raise GateError("invalid portable complexity point")
        key = (metric, world_units)
        if key in parsed_complexity:
            raise GateError(f"duplicate portable complexity record: {key}")
        if (type(record.get("changed_units")) is not int or record["changed_units"] < 0 or
                type(record.get("value")) is not int or record["value"] < 0):
            raise GateError("invalid portable complexity fields")
        if kind == "portable-baseline" and (
                type(record.get("tolerance_abs")) is not int or record["tolerance_abs"] < 0):
            raise GateError("invalid portable complexity tolerance")
        if record["changed_units"] != PORTABLE_CHANGED_UNITS.get(key):
            raise GateError(f"changed workload differs for {key}")
        if (kind == "portable-baseline" and metric in PORTABLE_EXACT_METRICS
                and record["tolerance_abs"] != 0):
            raise GateError("result cardinality requires zero tolerance")
        parsed_complexity[key] = record
    if set(parsed_complexity) != PORTABLE_COMPLEXITY_POINTS:
        raise GateError("portable complexity point set differs from the gate contract")
    timing = data.get("timing")
    if not isinstance(timing, dict) or set(timing) != set(PORTABLE_TIMING_METRICS):
        raise GateError("portable timing metric set differs from the gate contract")
    for metric, values in timing.items():
        if (not isinstance(values, list) or len(values) != PORTABLE_SAMPLES or
                any(type(value) is not int or not 0 < value <= MAX_SAMPLE_NS for value in values)):
            raise GateError(f"invalid portable timing samples for {metric}")
    return data


def load_portable(path):
    data = strict_json(Path(path).read_text())
    return validate_portable(data, data.get("kind") if isinstance(data, dict) else None)


def percentile(values, fraction):
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def timing_stats(values):
    median = statistics.median(values)
    return {
        "samples": len(values),
        "min_ns": min(values),
        "p50_ns": percentile(values, 0.50),
        "p95_ns": percentile(values, 0.95),
        "p99_ns": percentile(values, 0.99),
        "max_ns": max(values),
        "mean_ns": statistics.fmean(values),
        "mad_ns": statistics.median(abs(value - median) for value in values),
    }


def compare_portable(baseline, measurement):
    validate_portable(baseline, "portable-baseline")
    validate_portable(measurement, "portable-measurement")
    base = {(record["metric"], record["world_units"]): record for record in baseline["complexity"]}
    candidate = {(record["metric"], record["world_units"]): record for record in measurement["complexity"]}
    if set(base) != set(candidate):
        raise GateError("portable complexity points differ from the baseline")
    rows = []
    for key in sorted(base):
        expected = base[key]
        observed = candidate[key]
        if expected["changed_units"] != observed["changed_units"]:
            raise GateError(f"changed workload differs for {key}")
        tolerance = int(expected.get("tolerance_abs", 0))
        if tolerance < 0:
            raise GateError(f"negative complexity tolerance for {key}")
        allowed = expected["value"] + tolerance
        exact = key[0] in PORTABLE_EXACT_METRICS
        passed = observed["value"] == expected["value"] if exact else observed["value"] <= allowed
        rows.append({
            "metric": key[0], "world_units": key[1],
            "baseline_value": expected["value"], "candidate_value": observed["value"],
            "tolerance_abs": tolerance, "allowed_value": allowed, "passed": passed,
            "comparison": "exact" if exact else "upper_bound",
        })
    return {
        "passed": all(row["passed"] for row in rows),
        "complexity": rows,
        "timing": {
            metric: timing_stats(values)
            for metric, values in measurement["timing"].items()
        },
        "timing_policy": "diagnostic_only_on_shared_or_offline_runners",
        "acceptance_eligible": False,
    }


def measure_portable(args):
    target = Path(args.target_dir)
    if not target.is_absolute():
        raise GateError("--target-dir must be an explicit absolute shared target directory")
    if Path(args.output).exists():
        raise GateError("output exists; choose a new measurement path")
    contract = portable_contract()
    source = source_fingerprint(target)
    validate_source_fingerprint(source, controlled=False)
    command = portable_command(target, ROOT / "pkg/prism_ecs/Cargo.toml")
    print("Running:", " ".join(command), flush=True)
    result = subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=None, check=True)
    print(result.stdout, end="")
    parsed = parse_portable_samples(result.stdout)
    if digest(portable_contract()) != digest(contract):
        raise GateError("portable benchmark/collector contract changed during measurement")
    if source_fingerprint(target) != source:
        raise GateError("source content/revision/cleanliness/lockfile changed during portable measurement")
    data = {
        "schema": 1, "kind": "portable-measurement",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "acceptance_eligible": False,
        "contract": contract,
        "complexity": parsed["complexity"],
        "timing": parsed["timing"],
        "command": command,
    }
    data["contract_sha256"] = digest(contract)
    write_json(args.output, validate_portable(data, "portable-measurement"))


def record_portable_baseline(measurement, path, replace=False):
    validate_portable(measurement, "portable-measurement")
    baseline = {
        "schema": 1,
        "kind": "portable-baseline",
        "acceptance_eligible": False,
        "contract": measurement["contract"],
        "contract_sha256": measurement["contract_sha256"],
        "complexity": [dict(record, tolerance_abs=0) for record in measurement["complexity"]],
        "timing": measurement["timing"],
        "provenance": {
            "kind": "recorded-portable-measurement",
            "measurement_contract_sha256": measurement["contract_sha256"],
            "measurement_sha256": digest(measurement),
            "measurement_created_at": measurement["created_at"],
            "command": measurement["command"],
            "source": measurement["source"],
            "timing_source_benchmark_sha256": measurement["contract"]["benchmark_sha256"],
            "acceptance_eligible": False,
        },
    }
    write_json(path, validate_portable(baseline, "portable-baseline"), replace=replace)


def sampling_config():
    # Fixed, reviewed configuration, not CLI knobs. Changing any field requires
    # a matching policy and an explicitly accepted new baseline.
    return {
        "process_runs": PROCESS_RUNS,
        "samples_per_process": SAMPLES,
        "warmups_per_process": WARMUPS,
        "process_execution": "serial_fresh_cargo_test",
        "percentile_method": "nearest_rank",
        "aggregation": "max_per_process_percentile",
    }


def controlled_contract():
    benchmark = ROOT / "pkg/prism_ecs/tests/scale.rs"
    return {
        "protocol": PREFIX.strip(),
        "test": TEST,
        "sampling": sampling_config(),
        "producer": dict(producer_config(), declaration_protocol=PRODUCER_PREFIX.strip()),
        "percentiles": PERCENTILES,
        "metrics": METRICS,
        "duration_unit": "ns_per_sample_total",
        "metric_unit_names": METRIC_UNIT_NAMES,
        # ns is a sample total, never ns/query or ns/write. Each forward sample
        # advances two windows; fallback is a separate, deliberately gapped read.
        "dirty_layout": {
            "component": "DirtyCell", "row_bytes": 512,
            "rows_per_chunk": DIRTY_ROWS_PER_CHUNK, "world_rows": ENTITIES,
            "minimum_distinct_chunks_per_window": 9,
            "clustered_stride": 1, "scattered_stride": 100, "gap_stride": 100,
        },
        "dirty_timing": {
            "dirty_idle": {
                "window": "same_idle_window",
                "queries_per_sample": 10_000,
                "report_drop_in_timed_region": True,
                "correctness_assertions_in_timed_region": False,
            },
            **{
                metric: {
                    "window": "fresh_forward_windows",
                    "queries_per_sample": DIRTY_QUERIES,
                    "writes_per_sample": DIRTY_WRITES,
                    "writes_per_window": DIRTY_WINDOW_WRITES,
                    "duration": "sum_of_query_intervals_ns",
                    "expected_journal_gap": False,
                    "expected_journal_records_per_window": DIRTY_WINDOW_WRITES,
                    "expected_candidate_marks_per_window": DIRTY_WINDOW_WRITES,
                    "expected_summaries_tested_per_window": 0,
                    "expected_archetype_index_entries_scanned_per_window": 0,
                    "writes_in_timed_region": False,
                    "expected_set_construction_in_timed_region": False,
                    "report_drop_in_timed_region": False,
                    "correctness_assertions_in_timed_region": False,
                }
                for metric in ("dirty_clustered", "dirty_scattered")
            },
            "dirty_gap_fallback": {
                "window": "fresh_single_window_overflow",
                "queries_per_sample": 1,
                "writes_per_sample": DIRTY_WRITES,
                "writes_per_window": DIRTY_WRITES,
                "duration": "single_query_interval_ns",
                "expected_journal_gap": True,
                "expected_journal_records_per_window": 0,
                "minimum_summaries_tested_per_window": 1,
                "minimum_archetype_index_entries_scanned_per_window": 1,
                "writes_in_timed_region": False,
                "expected_set_construction_in_timed_region": False,
                "report_drop_in_timed_region": False,
                "correctness_assertions_in_timed_region": False,
            },
        },
        "benchmark_sha256": hashlib.sha256(benchmark.read_bytes()).hexdigest(),
        "collector_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def fingerprint_fields(value, fields, label):
    if not isinstance(value, dict) or set(value) != set(fields):
        raise GateError(f"{label} fingerprint has unknown or missing fields")


def fingerprint_text(value, label):
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise GateError(f"invalid {label} fingerprint text")


def fingerprint_sha256(value, label):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise GateError(f"invalid {label} SHA256 fingerprint")


def validate_cgroup_fingerprint(value, controlled):
    fingerprint_fields(value, {"schema", "visibility", "memberships", "hierarchies"}, "cgroup")
    if (type(value["schema"]) is not int or value["schema"] != 1
            or value["visibility"] != "visible-mount-ancestors-only"):
        raise GateError("unsupported cgroup fingerprint schema/visibility")
    memberships, hierarchies = value["memberships"], value["hierarchies"]
    if not isinstance(memberships, list) or not memberships or not isinstance(hierarchies, list) or not hierarchies:
        raise GateError("missing cgroup membership/hierarchy fingerprint")
    expected, ids, all_controllers = [], [], set()
    for membership in memberships:
        fingerprint_fields(membership, {"hierarchy", "controllers", "path"}, "cgroup membership")
        hierarchy, controllers = membership["hierarchy"], membership["controllers"]
        if (type(hierarchy) is not int or hierarchy < 0 or not isinstance(controllers, list)
                or any(not isinstance(item, str) or not re.fullmatch(r"[a-zA-Z0-9_=.-]+", item)
                       for item in controllers)
                or controllers != sorted(set(controllers))
                or (hierarchy == 0) != (not controllers) or all_controllers.intersection(controllers)):
            raise GateError("invalid cgroup hierarchy/controllers fingerprint")
        ids.append(hierarchy)
        all_controllers.update(controllers)
        cgroup_path(membership["path"])
        version = 1 if controllers else 2
        if cgroup_files(version, controllers):
            expected.append((version, controllers, membership["path"]))
    if ids != sorted(set(ids)) or len(expected) != len(hierarchies):
        raise GateError("missing/duplicate cgroup resource hierarchy fingerprint")
    for hierarchy, (version, controllers, path) in zip(hierarchies, expected):
        fingerprint_fields(hierarchy, {"version", "controllers", "mount_root", "mount_point", "process_path",
                                       "hidden_ancestors", "ancestors"}, "cgroup resource hierarchy")
        if (type(hierarchy["version"]) is not int or hierarchy["version"] != version
                or hierarchy["controllers"] != controllers or hierarchy["process_path"] != path):
            raise GateError("cgroup hierarchy does not match process membership")
        root = hierarchy["mount_root"]
        cgroup_path(hierarchy["mount_point"])
        paths = cgroup_ancestor_paths(path, root)
        hidden = root != "/"
        if type(hierarchy["hidden_ancestors"]) is not bool or hierarchy["hidden_ancestors"] != hidden:
            raise GateError("invalid cgroup ancestor visibility fingerprint")
        if controlled and hidden:
            raise GateError("controlled cgroup mount hides ancestor constraints; use a host-level runner")
        ancestors = hierarchy["ancestors"]
        if not isinstance(ancestors, list) or len(ancestors) != len(paths):
            raise GateError("missing cgroup ancestor limits fingerprint")
        for ancestor, ancestor_path in zip(ancestors, paths):
            fingerprint_fields(ancestor, {"path", "limits"}, "cgroup ancestor")
            if ancestor["path"] != ancestor_path:
                raise GateError("cgroup ancestors must reach mount root in order")
            limits = ancestor["limits"]
            fingerprint_fields(limits, cgroup_files(version, controllers), "cgroup controls")
            for name, record in limits.items():
                if not isinstance(record, dict):
                    raise GateError("invalid cgroup control state")
                state = record.get("state")
                if state == "missing":
                    fingerprint_fields(record, {"state"}, "missing cgroup control")
                elif state == "read":
                    fingerprint_fields(record, {"state", "value"}, "read cgroup control")
                    if not isinstance(record["value"], str) or "\x00" in record["value"]:
                        raise GateError("invalid cgroup control value")
                else:
                    raise GateError("unreadable/unknown cgroup control state")
            # cgroup.controllers exists even when no v2 resource controller is
            # enabled. Its absence is not evidence that the group is unlimited.
            required = {"cgroup.controllers"} if version == 2 else set()
            if version == 1:
                for controller, name in (("cpu", "cpu.shares"), ("memory", "memory.limit_in_bytes"),
                                         ("cpuset", "cpuset.cpus"), ("cpuset", "cpuset.mems")):
                    if controller in controllers:
                        required.add(name)
            if any(limits[name]["state"] != "read" for name in required):
                raise GateError("missing required cgroup controller interface")


def validate_machine_fingerprint(machine, controlled):
    common = {"managed_id", "hostname", "system", "release", "architecture", "logical_cpus"}
    system = machine.get("system") if isinstance(machine, dict) else None
    if system == "Linux":
        fingerprint_fields(machine, common | {"cpu", "affinity", "memory_total", "governors", "boost",
                                               "cgroup_limits"}, "machine")
    elif system == "Darwin":
        fingerprint_fields(machine, common | {"hardware"}, "machine")
    else:
        raise GateError("unsupported/missing machine system fingerprint")
    for name in common - {"logical_cpus"}:
        fingerprint_text(machine[name], f"machine {name}")
    if type(machine["logical_cpus"]) is not int or machine["logical_cpus"] <= 0:
        raise GateError("invalid machine logical CPU count")
    if system == "Linux":
        cpu, affinity = machine["cpu"], machine["affinity"]
        if (not isinstance(cpu, dict) or not cpu.get("model name")
                or any(not isinstance(key, str) or not isinstance(values, list) or not values
                       or any(not isinstance(item, str) or not item.strip() for item in values)
                       or values != sorted(set(values)) for key, values in cpu.items())):
            raise GateError("invalid machine CPU model fingerprint")
        if (not isinstance(affinity, list) or any(type(item) is not int or item < 0 for item in affinity)
                or affinity != sorted(set(affinity)) or len(affinity) < (4 if controlled else 1)):
            raise GateError("invalid machine affinity fingerprint")
        if (not isinstance(machine["memory_total"], str)
                or not re.fullmatch(r"MemTotal:\s+[1-9][0-9]* kB", machine["memory_total"])):
            raise GateError("invalid machine memory inventory fingerprint")
        if not isinstance(machine["governors"], dict):
            raise GateError("invalid machine governors fingerprint")
        for key, value in machine["governors"].items():
            fingerprint_text(key, "governor policy")
            fingerprint_text(value, "governor")
        boost = machine["boost"]
        fingerprint_fields(boost, {"/sys/devices/system/cpu/cpufreq/boost",
                                   "/sys/devices/system/cpu/intel_pstate/no_turbo"}, "machine boost")
        for value in boost.values():
            if value is not None:
                fingerprint_text(value, "boost")
        validate_cgroup_fingerprint(machine["cgroup_limits"], controlled)
    else:
        hardware = machine["hardware"]
        fingerprint_fields(hardware, {"machdep.cpu.brand_string", "hw.model", "hw.memsize",
                                      "hw.physicalcpu", "hw.logicalcpu"}, "machine hardware")
        for key, value in hardware.items():
            fingerprint_text(value, key)
            if key.startswith("hw.") and key != "hw.model" and not re.fullmatch(r"[1-9][0-9]*", value):
                raise GateError(f"invalid numeric machine hardware {key}")


def validate_build_fingerprint(build):
    fingerprint_fields(build, {"rustc", "cargo", "features", "profile", "environment", "cargo_configs",
                               "workspace_manifest_sha256"}, "build")
    for name in ("rustc", "cargo"):
        fingerprint_text(build[name], f"build {name}")
    if build["features"] != FEATURES or build["profile"] != "release":
        raise GateError("build fingerprint requires the controlled release/features configuration")
    for name in ("environment", "cargo_configs"):
        if not isinstance(build[name], dict):
            raise GateError(f"invalid build {name} fingerprint")
        for key, value in build[name].items():
            fingerprint_text(key, f"build {name} key")
            if not isinstance(value, str) or "\x00" in value:
                raise GateError(f"invalid build {name} value")
            if name == "cargo_configs":
                fingerprint_sha256(value, "Cargo config")
    fingerprint_sha256(build["workspace_manifest_sha256"], "workspace manifest")


def validate_source_fingerprint(source, controlled):
    fingerprint_fields(source, {"revision", "dirty", "cargo_lock_sha256", "workspace_content"}, "source")
    if type(source["dirty"]) is not bool:
        raise GateError("missing source cleanliness state")
    if controlled and source["dirty"]:
        raise GateError("controlled acceptance requires a clean source checkout")
    if not isinstance(source["revision"], str) or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", source["revision"]):
        raise GateError("invalid source revision fingerprint")
    fingerprint_sha256(source["cargo_lock_sha256"], "Cargo lockfile")
    content = source["workspace_content"]
    fingerprint_fields(content, {"schema", "algorithm", "files", "sha256"}, "workspace source content")
    if (type(content["schema"]) is not int or content["schema"] != 1
            or content["algorithm"] != "sha256-workspace-source-v1"
            or type(content["files"]) is not int or content["files"] <= 0):
        raise GateError("invalid workspace source content fingerprint")
    fingerprint_sha256(content["sha256"], "workspace source content")


def validate(data):
    if not isinstance(data, dict) or type(data.get("schema")) is not int or data["schema"] != SCHEMA:
        raise GateError("unsupported measurement schema")
    kind = data.get("kind")
    if kind not in ("measurement", "baseline", "diagnostic-measurement", "diagnostic-baseline"):
        raise GateError("unsupported measurement kind")
    controlled = kind in ("measurement", "baseline")
    if data.get("controlled_machine") is not controlled or data.get("acceptance_eligible") is not controlled:
        raise GateError("measurement acceptance eligibility is inconsistent with its kind")
    for key in ["machine", "build", "contract", "policy"]:
        if not isinstance(data.get(key), dict) or not data[key]:
            raise GateError(f"missing {key} fingerprint")
        if data.get(f"{key}_sha256") != digest(data[key]):
            raise GateError(f"{key} fingerprint checksum mismatch")
    contract = data["contract"]
    if digest(contract) != digest(controlled_contract()):
        raise GateError("contract mismatch: incompatible workload contract")
    validate_policy(data["policy"])
    validate_machine_fingerprint(data["machine"], controlled)
    validate_build_fingerprint(data["build"])
    validate_source_fingerprint(data.get("source"), controlled)
    # Never infer independent runs by splitting/duplicating an old pooled array.
    if "metrics" in data:
        raise GateError("schema 3 requires per-process runs, not top-level pooled metrics")
    runs = data.get("runs")
    if not isinstance(runs, list) or len(runs) != PROCESS_RUNS:
        raise GateError(f"expected exactly {PROCESS_RUNS} independent process runs")
    for index, run in enumerate(runs):
        if not isinstance(run, dict) or set(run) != {"run_index", "launcher_pid", "metrics"}:
            raise GateError("invalid process run fields")
        if type(run["run_index"]) is not int or run["run_index"] != index:
            raise GateError("process run indices must be unique, ordered and contiguous from zero")
        if type(run["launcher_pid"]) is not int or run["launcher_pid"] <= 0:
            raise GateError("invalid process launcher PID")
        validate_metrics(run["metrics"])
    return data


def validate_metrics(metrics):
    if not isinstance(metrics, dict) or set(metrics) != set(METRICS):
        raise GateError("metric set differs from the gate contract")
    for name, units in METRICS.items():
        entry = metrics[name]
        if (not isinstance(entry, dict) or set(entry) != {"units", "samples_ns"}
                or type(entry.get("units")) is not int or entry["units"] != units):
            raise GateError(f"wrong workload units for {name}")
        values = entry.get("samples_ns")
        if not isinstance(values, list) or len(values) != SAMPLES:
            raise GateError(f"wrong sample count for {name}")
        if any(type(value) is not int or not 0 < value <= MAX_SAMPLE_NS for value in values):
            raise GateError(f"nonpositive/noninteger duration for {name}")


def load(path):
    data = strict_json(Path(path).read_text())
    return validate(data)


def write_json(path, data, replace=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic publication, including no-clobber baseline creation. A crash must
    # not leave a half-written baseline that looks like a valid previous run.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def record_baseline(measurement, path, replace=False, policy=DEFAULT_POLICY):
    validate(measurement)
    require_policy(measurement, resolve_policy(policy))
    if measurement["kind"] != "measurement" or not measurement["acceptance_eligible"]:
        raise GateError("record-baseline requires an acceptance-eligible measurement")
    baseline = dict(measurement, kind="baseline", recorded_at=datetime.now(timezone.utc).isoformat())
    write_json(path, baseline, replace=replace)


def record_diagnostic_baseline(measurement, path, replace=False, policy=DEFAULT_POLICY):
    validate(measurement)
    require_policy(measurement, resolve_policy(policy))
    if measurement["kind"] != "diagnostic-measurement":
        raise GateError("record-diagnostic-baseline requires a diagnostic measurement")
    baseline = dict(measurement, kind="diagnostic-baseline", recorded_at=datetime.now(timezone.utc).isoformat())
    write_json(path, baseline, replace=replace)


def load_policy(path):
    return validate_policy(strict_json(Path(path).read_text()))


def resolve_policy(policy):
    return load_policy(policy) if isinstance(policy, (str, Path)) else validate_policy(policy)


def validate_policy(policy):
    if (not isinstance(policy, dict) or type(policy.get("schema")) is not int
            or policy["schema"] != 2 or policy.get("kind") != "ecs-controlled-performance-policy"):
        raise GateError("unsupported controlled performance policy")
    if set(policy) != {"schema", "kind", "sampling", "percentiles"}:
        raise GateError("controlled performance policy has unknown or missing fields")
    # JSON digests also distinguish bools/floats from the required integers.
    if digest(policy["sampling"]) != digest(sampling_config()):
        raise GateError("policy sampling configuration differs from the fixed gate contract")
    percentiles = policy.get("percentiles")
    if not isinstance(percentiles, dict) or set(percentiles) != set(PERCENTILES):
        raise GateError("policy percentile set differs from the gate contract")
    for name in PERCENTILES:
        entry = percentiles[name]
        if not isinstance(entry, dict) or set(entry) != {"max_regression_percent"}:
            raise GateError(f"invalid policy entry for {name}")
        threshold = entry["max_regression_percent"]
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or threshold < 0:
            raise GateError(f"invalid regression threshold for {name}")
    return policy


def require_policy(data, policy):
    if data["policy_sha256"] != digest(policy):
        raise GateError("policy mismatch; explicitly accept a new baseline for a reviewed policy change")


def process_statistics(data, metric):
    runs = [
        {"run_index": run["run_index"], "launcher_pid": run["launcher_pid"],
         "statistics": timing_stats(run["metrics"][metric]["samples_ns"])}
        for run in data["runs"]
    ]
    across = {}
    for name in PERCENTILES:
        values = [run["statistics"][f"{name}_ns"] for run in runs]
        median = statistics.median(values)
        across[name] = {
            "values_ns": values, "min_ns": min(values), "max_ns": max(values),
            "median_ns": median, "mean_ns": statistics.mean(values),
            "mad_ns": statistics.median(abs(value - median) for value in values),
            "range_ns": max(values) - min(values),
            "range_percent_of_median": (max(values) - min(values)) / median * 100,
            "worst_run_indices": [index for index, value in enumerate(values) if value == max(values)],
        }
    return {"runs": runs, "across_runs": across,
            "gate_ns": {name: across[name]["max_ns"] for name in PERCENTILES}}


def compare_measurements(baseline, measurement, policy, diagnostic=False):
    validate(baseline)
    validate(measurement)
    expected_baseline_kind = "diagnostic-baseline" if diagnostic else "baseline"
    expected_measurement_kind = "diagnostic-measurement" if diagnostic else "measurement"
    if baseline["kind"] != expected_baseline_kind or measurement["kind"] != expected_measurement_kind:
        raise GateError("baseline and measurement kinds are not valid for this comparison")
    policy = resolve_policy(policy)
    policy_digest = digest(policy)
    require_policy(baseline, policy)
    require_policy(measurement, policy)
    for key in ["machine", "build", "contract"]:
        if baseline[f"{key}_sha256"] != measurement[f"{key}_sha256"]:
            raise GateError(f"{key} mismatch; use the original runner/configuration or explicitly record a new baseline")
    rows = {}
    failed = False
    for name in METRICS:
        old_stats = process_statistics(baseline, name)
        new_stats = process_statistics(measurement, name)
        percentile_rows = {}
        for percentile_name in PERCENTILES:
            old = old_stats["gate_ns"][percentile_name]
            new = new_stats["gate_ns"][percentile_name]
            threshold = policy["percentiles"][percentile_name]["max_regression_percent"]
            # Decide the inclusive boundary in decimal, not binary float:
            # 100 * 1.15 may otherwise round below the allowed 115 ns.
            allowed_exact = Decimal(old) * (1 + Decimal(str(threshold)) / 100)
            allowed = float(allowed_exact)
            regression = (new / old - 1.0) * 100.0
            passed = Decimal(new) <= allowed_exact
            failed |= not passed
            percentile_rows[percentile_name] = {
                "baseline_ns": old, "candidate_ns": new,
                "allowed_ns": allowed, "regression_percent": regression,
                "threshold_percent": threshold, "passed": passed,
            }
        rows[name] = {
            "units": METRICS[name], "unit_name": METRIC_UNIT_NAMES[name],
            "duration_unit": "ns_per_sample_total",
            "baseline": old_stats, "candidate": new_stats,
            "percentiles": percentile_rows, "passed": all(row["passed"] for row in percentile_rows.values()),
        }
    return {
        "schema": SCHEMA, "kind": "diagnostic-report" if diagnostic else "controlled-report",
        "verdict": "passed" if not failed else "failed", "passed": not failed,
        "acceptance_eligible": not diagnostic,
        "baseline_source": baseline["source"], "candidate_source": measurement["source"],
        "machine_sha256": baseline["machine_sha256"], "build_sha256": baseline["build_sha256"],
        "contract_sha256": baseline["contract_sha256"], "policy_sha256": policy_digest,
        "statistics": dict(sampling_config(), total_samples_per_metric=PROCESS_RUNS * SAMPLES),
        "metrics": rows,
    }


def compare(baseline, measurement, policy):
    return compare_measurements(baseline, measurement, policy, diagnostic=False)


def compare_diagnostic(baseline, measurement, policy):
    return compare_measurements(baseline, measurement, policy, diagnostic=True)


def measure_common(args, controlled):
    if controlled and not args.controlled_machine:
        raise GateError("reserve an idle/exclusive machine and pass --controlled-machine")
    target = Path(args.target_dir)
    if not target.is_absolute():
        raise GateError("--target-dir must be an explicit absolute shared target directory")
    if Path(args.output).exists():
        raise GateError("output exists; choose a new measurement path")
    policy = load_policy(args.policy)
    if controlled:
        pin_cpu_set(args.cpu_set)
    machine = machine_fingerprint(args.machine_id)
    build = build_fingerprint()
    contract = controlled_contract()
    source = source_fingerprint(target)
    # Reject incomplete/unreadable provenance before launching an expensive run,
    # not only when publishing it. Revisions/content need not match a baseline.
    validate_machine_fingerprint(machine, controlled)
    validate_build_fingerprint(build)
    validate_source_fingerprint(source, controlled)
    command = [
        "cargo", "test", "--locked", "--release", "--target-dir", str(target),
        "--manifest-path", str(ROOT / "pkg/prism_ecs/Cargo.toml"), "-p", "prism_ecs",
        "--features", FEATURES, "--test", "scale", TEST,
        "--", "--exact", "--ignored", "--nocapture", "--test-threads=1",
    ]
    runs = []
    for index in range(PROCESS_RUNS):
        # Each invocation starts a new Cargo process and a fresh test process;
        # only the compilation cache is shared. Never retry/select successful
        # runs or pool observations into a fictitious 505-sample process.
        if source_fingerprint(target) != source:
            raise GateError("source content changed before measurement process")
        print(f"Running process {index + 1}/{PROCESS_RUNS}:", " ".join(command), flush=True)
        with subprocess.Popen(command, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=None) as child:
            output, _ = child.communicate()
            print(output, end="")
            if child.returncode != 0:
                raise subprocess.CalledProcessError(child.returncode, command, output=output)
            runs.append({"run_index": index, "launcher_pid": child.pid, "metrics": parse_samples(output)})
        if machine_fingerprint(args.machine_id) != machine or build_fingerprint() != build:
            raise GateError("runner/build configuration changed during measurement")
        if digest(controlled_contract()) != digest(contract):
            raise GateError("benchmark/collector source changed during measurement")
        if source_fingerprint(target) != source:
            raise GateError("source content/revision/cleanliness/lockfile changed during measurement")
        if digest(load_policy(args.policy)) != digest(policy):
            raise GateError("policy changed during measurement")
    data = {
        "schema": SCHEMA, "kind": "measurement" if controlled else "diagnostic-measurement",
        "controlled_machine": controlled, "acceptance_eligible": controlled,
        "created_at": datetime.now(timezone.utc).isoformat(), "source": source,
        "machine": machine, "build": build, "contract": contract, "policy": policy, "runs": runs,
        "command": command,
    }
    for key in ["machine", "build", "contract", "policy"]:
        data[f"{key}_sha256"] = digest(data[key])
    write_json(args.output, validate(data))


def workspace_source_content(target_dir=None):
    """Hash bytes and membership, never mtime as a substitute for content.

    Scan independently of Git ignore rules: a new/ignored Rust module or build
    script can execute too. Hash a conservative superset, not an approximation
    from Rust import syntax (macros/cfg and proc macros can change that graph).
    Only aggregate hashes/counts leave this function; no file contents or
    per-file names/hashes are published. Cargo caches/generated outputs and
    credential directories are not source roots. External source symlinks are
    unsupported and fail closed, rather than reading files outside the checkout.
    """
    root = ROOT.resolve()
    target = Path(target_dir).resolve() if target_dir is not None else None
    if target is not None and (target == root or target in root.parents):
        raise GateError("target directory must not contain the source checkout")
    tracked = {os.fsdecode(path) for path in subprocess.check_output(
        ["git", "ls-files", "--cached", "-z"], cwd=ROOT).split(b"\0") if path}
    # A target exclusion must not hide versioned source, even with a misleading
    # --target-dir pointing into src/. Normal external/shared targets need no IO.
    for name in tracked:
        path = root / name
        if is_source_input(path) and (
                any(part in SOURCE_SKIP_DIRS for part in Path(name).parts[:-1])
                or (target is not None and (path == target or target in path.parents))):
            raise GateError("generated/target directory overlaps tracked source inputs")
    records = []
    untracked_source = False

    def walk_error(error):
        raise GateError("cannot enumerate workspace source inputs") from error

    for directory, directories, files in os.walk(root, followlinks=False, onerror=walk_error):
        parent = Path(directory)
        kept = []
        for name in sorted(directories):
            path = parent / name
            if name in SOURCE_SKIP_DIRS or path == target:
                continue
            if path.is_symlink():
                resolved = path.resolve()
                if (root not in resolved.parents
                        or any(part in SOURCE_SKIP_DIRS for part in resolved.relative_to(root).parts)
                        or (target is not None and (resolved == target or target in resolved.parents))):
                    raise GateError("source directory symlink escapes the workspace source scope")
                # The canonical in-workspace directory is scanned elsewhere.
                # Bind the link itself without traversing duplicates/cycles.
                relative = path.relative_to(root).as_posix()
                records.append((relative, "directory-link", os.readlink(path), None))
                untracked_source |= relative not in tracked
                continue
            kept.append(name)
        directories[:] = kept
        for name in sorted(files):
            path = parent / name
            if not is_source_input(path):
                continue
            relative = path.relative_to(root).as_posix()
            resolved = path.resolve()
            if (root not in resolved.parents
                    or any(part in SOURCE_SKIP_DIRS for part in resolved.relative_to(root).parts)
                    or not is_source_input(resolved)
                    or (target is not None and (resolved == target or target in resolved.parents))):
                raise GateError("source file symlink escapes the workspace source scope")
            before = path.stat()
            if not stat.S_ISREG(before.st_mode):
                raise GateError("workspace source input is not a regular file")
            file_hash = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    file_hash.update(block)
            after = path.stat()
            attributes = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns", "st_mode")
            if any(getattr(before, key) != getattr(after, key) for key in attributes):
                raise GateError("workspace source input changed while hashing")
            link = os.readlink(path) if path.is_symlink() else None
            records.append((relative, stat.S_IMODE(after.st_mode), link, file_hash.hexdigest()))
            untracked_source |= relative not in tracked
    if not records:
        raise GateError("empty workspace source content fingerprint")
    return ({"schema": 1, "algorithm": "sha256-workspace-source-v1",
             "files": len(records), "sha256": digest(sorted(records))}, untracked_source)


def source_fingerprint(target_dir=None):
    content, untracked_source = workspace_source_content(target_dir)
    return {
        "revision": command_output(["git", "rev-parse", "HEAD"]),
        # Untracked reports/measurement outputs must not change cleanliness.
        # All tracked modifications still count, as do ignored/untracked inputs.
        "dirty": untracked_source or bool(command_output(
            ["git", "status", "--porcelain", "--untracked-files=no"])),
        "cargo_lock_sha256": hashlib.sha256((ROOT / "Cargo.lock").read_bytes()).hexdigest(),
        "workspace_content": content,
    }


def measure(args):
    return measure_common(args, controlled=True)


def diagnostic_measure(args):
    return measure_common(args, controlled=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    collect = sub.add_parser("measure", help="build and collect real controlled-runner samples")
    collect.add_argument("--controlled-machine", action="store_true")
    collect.add_argument("--machine-id", required=True)
    collect.add_argument("--cpu-set", required=True)
    collect.add_argument("--target-dir", required=True)
    collect.add_argument("--output", required=True)
    collect.add_argument("--policy", default=str(DEFAULT_POLICY))
    portable = sub.add_parser(
        "portable",
        help="run the offline portable complexity gate and report timing percentiles",
    )
    portable.add_argument("--baseline", required=True)
    portable.add_argument("--target-dir", required=True)
    portable.add_argument("--output", required=True)
    portable.add_argument("--report", required=True)
    portable_measure = sub.add_parser(
        "portable-measure",
        help="run the offline portable benchmark and persist its measurement",
    )
    portable_measure.add_argument("--target-dir", required=True)
    portable_measure.add_argument("--output", required=True)
    diagnostic = sub.add_parser("diagnostic-measure", help="run the same protocol locally without acceptance eligibility")
    diagnostic.add_argument("--machine-id", required=True)
    diagnostic.add_argument("--target-dir", required=True)
    diagnostic.add_argument("--output", required=True)
    diagnostic.add_argument("--policy", default=str(DEFAULT_POLICY))
    record_portable = sub.add_parser(
        "record-portable-baseline",
        help="explicitly persist a portable measurement as a complexity baseline",
    )
    record_portable.add_argument("--measurement", required=True)
    record_portable.add_argument("--baseline", required=True)
    record_portable.add_argument("--replace", action="store_true")
    record = sub.add_parser("record-baseline", help="explicitly persist an accepted measurement")
    record.add_argument("--measurement", required=True)
    record.add_argument("--baseline", required=True)
    record.add_argument("--replace", action="store_true")
    record.add_argument("--policy", default=str(DEFAULT_POLICY))
    diagnostic_record = sub.add_parser("record-diagnostic-baseline", help="persist a non-acceptance diagnostic baseline")
    diagnostic_record.add_argument("--measurement", required=True)
    diagnostic_record.add_argument("--baseline", required=True)
    diagnostic_record.add_argument("--replace", action="store_true")
    diagnostic_record.add_argument("--policy", default=str(DEFAULT_POLICY))
    check = sub.add_parser("compare", help="reject incompatible controlled inputs or percentile regressions")
    check.add_argument("--measurement", required=True)
    check.add_argument("--baseline", required=True)
    check.add_argument("--policy", required=True)
    check.add_argument("--report")
    diagnostic_check = sub.add_parser("diagnostic-compare", help="compare local diagnostic inputs without acceptance status")
    diagnostic_check.add_argument("--measurement", required=True)
    diagnostic_check.add_argument("--baseline", required=True)
    diagnostic_check.add_argument("--policy", required=True)
    diagnostic_check.add_argument("--report")
    cpu_check = sub.add_parser("validate-cpu-set", help="validate a reviewed controlled-runner CPU set")
    cpu_check.add_argument("--cpu-set", required=True)
    wire_check = sub.add_parser("validate-controlled-output", help="validate producer stdout without granting measurement eligibility")
    wire_check.add_argument("--input", required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == "measure":
            measure(args)
        elif args.action == "portable":
            if Path(args.output).resolve() == Path(args.baseline).resolve() or Path(args.report).resolve() in {
                Path(args.output).resolve(), Path(args.baseline).resolve()
            }:
                raise GateError("portable output, report and baseline must be different files")
            # Snapshot/preflight the baseline before any costly Cargo launch.
            portable_baseline = load_portable(args.baseline)
            validate_portable(portable_baseline, "portable-baseline")
            if Path(args.report).exists():
                raise GateError("report exists; choose a new report path")
            measure_portable(args)
            report = compare_portable(portable_baseline, load_portable(args.output))
            write_json(args.report, report)
            print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
            return 0 if report["passed"] else 1
        elif args.action == "portable-measure":
            measure_portable(args)
        elif args.action == "diagnostic-measure":
            diagnostic_measure(args)
        elif args.action == "record-portable-baseline":
            if Path(args.measurement).resolve() == Path(args.baseline).resolve():
                raise GateError("baseline and measurement must be different files")
            record_portable_baseline(load_portable(args.measurement), args.baseline, args.replace)
            print(f"Recorded portable baseline: {args.baseline}")
        elif args.action == "record-baseline":
            if Path(args.measurement).resolve() == Path(args.baseline).resolve():
                raise GateError("baseline and measurement must be different files")
            record_baseline(load(args.measurement), args.baseline, args.replace, policy=args.policy)
            print(f"Recorded baseline: {args.baseline}")
        elif args.action == "record-diagnostic-baseline":
            if Path(args.measurement).resolve() == Path(args.baseline).resolve():
                raise GateError("baseline and measurement must be different files")
            record_diagnostic_baseline(load(args.measurement), args.baseline, args.replace, policy=args.policy)
            print(f"Recorded diagnostic baseline: {args.baseline}")
        elif args.action == "validate-cpu-set":
            print(",".join(map(str, parse_cpu_set(args.cpu_set))))
        elif args.action == "validate-controlled-output":
            metrics = parse_samples(Path(args.input).read_text())
            print(json.dumps({"kind": "protocol-validation", "acceptance_eligible": False,
                              "metrics": len(metrics), "samples_per_metric": SAMPLES}, sort_keys=True))
        else:
            protected = {Path(args.measurement).resolve(), Path(args.baseline).resolve()}
            if args.report and Path(args.report).resolve() in protected:
                raise GateError("report must not overwrite the baseline or measurement")
            if args.action == "compare":
                report = compare(load(args.baseline), load(args.measurement), args.policy)
            else:
                report = compare_diagnostic(load(args.baseline), load(args.measurement), args.policy)
            print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
            if args.report:
                write_json(args.report, report)
            return 0 if report["passed"] else 1
    except (GateError, OSError, ValueError, subprocess.SubprocessError, StopIteration) as error:
        print(f"ECS performance gate error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
