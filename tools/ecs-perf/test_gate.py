"""Synthetic protocol and comparator tests; no test claims hardware performance."""

import importlib.util
from contextlib import ExitStack
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import MagicMock, patch

REAL_POPEN = subprocess.Popen
SCRIPT = Path(__file__).with_name("gate.py")
SPEC = importlib.util.spec_from_file_location("ecs_perf_gate", SCRIPT)
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)

# Independent fixture, deliberately not generated from collector constants.
# CI also feeds the actual Rust emitter's stdout to validate-controlled-output.
PRODUCER_DECLARATION = {
    "protocol": "PRISM_ECS_PERF_V2", "samples": 101, "warmups": 5,
    "dirty_writes_per_sample": 10000, "dirty_writes_per_window": 5000,
    "dirty_queries_per_sample": 2, "dirty_rows_per_chunk": 32,
    "column_change_log_capacity": 8192,
    "dirty_gap_writes_per_window": 10000, "dirty_gap_queries_per_sample": 1,
}
PRODUCER_METRICS = {
    "spawn_batch": 1000000, "serial_propagate": 1000000,
    "parallel_propagate_1": 1000000, "parallel_propagate_4": 1000000,
    "query_cache_idle": 1024, "dirty_idle": 10000,
    "dirty_clustered": 2, "dirty_scattered": 2, "dirty_gap_fallback": 1,
    "changed_scan": 1000000, "simd_add": 1000000,
}
PORTABLE_PRODUCER_POINTS = [
    ("query_match_cold_calls", 3, 0, 3),
    ("query_match_warm_calls", 3, 0, 0),
    ("query_match_new_archetype_calls", 4, 1, 1),
    ("dirty_chunks_output", 256, 3, 1), ("dirty_chunks_output", 16384, 3, 3),
    ("changed_scan_rows", 256, 3, 3), ("changed_scan_rows", 16384, 3, 3),
    ("dirty_journal_records_scanned", 131072, 4096, 4096),
    ("dirty_candidate_chunk_marks", 131072, 4096, 4096),
    ("dirty_candidate_archetype_checks", 131072, 4096, 1),
    ("dirty_index_summaries_tested", 131072, 4096, 0),
    ("dirty_merged_candidates", 131072, 4096, 1024),
    ("dirty_reported_chunks", 131072, 4096, 1024),
]


def machine_fixture():
    # Complete, explicitly synthetic macOS provenance; no hardware acceptance.
    return {"managed_id": "SYNTHETIC-TEST-HOST", "hostname": "synthetic",
            "system": "Darwin", "release": "synthetic", "architecture": "arm64",
            "logical_cpus": 8,
            "hardware": {"machdep.cpu.brand_string": "synthetic CPU", "hw.model": "synthetic",
                         "hw.memsize": "17179869184", "hw.physicalcpu": "4", "hw.logicalcpu": "8"}}


def build_fixture():
    return {"rustc": "SYNTHETIC-TEST-TOOLCHAIN", "cargo": "SYNTHETIC-TEST-CARGO",
            "features": "multi_thread,simd", "profile": "release", "environment": {}, "cargo_configs": {},
            "workspace_manifest_sha256": "a" * 64}


def source_fixture(dirty=False):
    return {"revision": "a" * 40, "dirty": dirty, "cargo_lock_sha256": "b" * 64,
            "workspace_content": {"schema": 1, "algorithm": "sha256-workspace-source-v1",
                                  "files": 17, "sha256": "c" * 64}}


def fixture(kind="measurement", dirty=False):
    controlled = kind in ("measurement", "baseline")
    data = {
        "schema": gate.SCHEMA, "kind": kind,
        "controlled_machine": controlled, "acceptance_eligible": controlled,
        "machine": machine_fixture(),
        "build": build_fixture(),
        "contract": gate.controlled_contract(),
        "source": source_fixture(dirty),
        "policy": policy(),
        "runs": [
            {"run_index": index, "launcher_pid": 1000 + index,
             "metrics": {name: {"units": units, "samples_ns": [100] * gate.SAMPLES}
                         for name, units in gate.METRICS.items()}}
            for index in range(gate.PROCESS_RUNS)
        ],
    }
    for key in ["machine", "build", "contract", "policy"]:
        data[f"{key}_sha256"] = gate.digest(data[key])
    return data


def baseline(data=None):
    return dict(data or fixture(), kind="baseline", controlled_machine=True, acceptance_eligible=True)


def policy():
    return {
        "schema": 2, "kind": "ecs-controlled-performance-policy",
        "sampling": gate.sampling_config(),
        "percentiles": {
            "p50": {"max_regression_percent": 10.0},
            "p95": {"max_regression_percent": 15.0},
            "p99": {"max_regression_percent": 20.0},
        },
    }


def protocol():
    return gate.PRODUCER_PREFIX + json.dumps(PRODUCER_DECLARATION) + "\n" + "\n".join(
        gate.PREFIX + json.dumps({"metric": name, "sample": index, "ns": 100 + index, "units": units})
        for name, units in PRODUCER_METRICS.items() for index in range(101)
    )


def portable_fixture(kind="portable-measurement"):
    complexity = []
    for metric, world_units, changed_units, value in sorted(PORTABLE_PRODUCER_POINTS):
        complexity.append({
            "metric": metric,
            "world_units": world_units,
            "changed_units": changed_units,
            "value": value,
        })
    data = {
        "schema": 1,
        "kind": "portable-measurement",
        "acceptance_eligible": False,
        "contract": gate.portable_contract(),
        "complexity": complexity,
        "timing": {metric: [100 + index for index in range(gate.PORTABLE_SAMPLES)]
                    for metric in gate.PORTABLE_TIMING_METRICS},
        "contract_sha256": gate.digest(gate.portable_contract()),
        "source": source_fixture(dirty=True),
        "created_at": "2026-10-22T10:00:00+00:00",
        "command": [
            "cargo", "test", "--locked", "--offline", "--release", "--target-dir", "/synthetic/target",
            "--manifest-path", "/synthetic/workspace/pkg/prism_ecs/Cargo.toml", "-p", "prism_ecs",
            "--features", "multi_thread,simd", "--test", "scale", "perf_gate::portable_complexity_samples",
            "--", "--exact", "--nocapture", "--test-threads=1",
        ],
    }
    if kind == "portable-baseline":
        provenance = {
            "kind": "recorded-portable-measurement",
            "measurement_contract_sha256": data["contract_sha256"],
            "measurement_sha256": gate.digest(data),
            "measurement_created_at": data.pop("created_at"),
            "command": data.pop("command"),
            "source": data.pop("source"),
            "timing_source_benchmark_sha256": data["contract"]["benchmark_sha256"],
            "acceptance_eligible": False,
        }
        data["provenance"] = provenance
        for record in complexity:
            record["tolerance_abs"] = 0
    data["kind"] = kind
    return data


def portable_protocol():
    data = portable_fixture()
    return "\n".join(
        [gate.PORTABLE_COMPLEXITY_PREFIX + json.dumps(record) for record in data["complexity"]]
        + [gate.PORTABLE_TIMING_PREFIX + json.dumps({
            "metric": metric, "sample": index, "ns": ns,
            "units": gate.PORTABLE_TIMING_METRICS[metric],
        }) for metric, values in data["timing"].items() for index, ns in enumerate(values)]
    )


class CpuAndPolicyTests(unittest.TestCase):
    def test_cpu_set_normalizes_and_requires_four_cpus(self):
        self.assertEqual(gate.parse_cpu_set("2-5,1,3-4"), [1, 2, 3, 4, 5])
        for value in ["2-4", "4-2", "x", "1,,4-6", "-1,2-5"]:
            with self.subTest(value=value), self.assertRaises(gate.GateError):
                gate.parse_cpu_set(value)

    def test_policy_is_versioned_and_rejects_invalid_values(self):
        policy_path = gate.ROOT / "tools/ecs-perf/controlled-policy.json"
        self.assertEqual(gate.load_policy(policy_path), policy())
        for value in [dict(policy(), schema=1), dict(policy(), minimum_samples=9), dict(policy(), extra=True),
                      dict(policy(), percentiles={"p50": {"max_regression_percent": -1}, "p95": {}, "p99": {}})]:
            with tempfile.TemporaryDirectory(prefix="ecs-policy-") as directory:
                path = Path(directory) / "policy.json"
                path.write_text(json.dumps(value))
                with self.assertRaises(gate.GateError):
                    gate.load_policy(path)


class ComparisonTests(unittest.TestCase):
    def test_nearest_rank_and_report_shape(self):
        stats = gate.timing_stats(list(range(1, gate.SAMPLES + 1)))
        self.assertEqual((stats["p50_ns"], stats["p95_ns"], stats["p99_ns"]), (51, 96, 100))
        report = gate.compare(baseline(), fixture(), policy())
        self.assertTrue(report["passed"])
        self.assertEqual(report["statistics"]["samples_per_process"], 101)
        self.assertEqual(report["statistics"]["process_runs"], 5)
        self.assertEqual(report["statistics"]["total_samples_per_metric"], 505)
        self.assertEqual(report["statistics"]["percentile_method"], "nearest_rank")
        row = report["metrics"]["spawn_batch"]
        self.assertIn("p99", row["percentiles"])
        self.assertIn("baseline", row)
        self.assertIn("candidate", row)

    def test_p50_p95_p99_are_independent_blockers(self):
        for count, label in [(51, "p50"), (6, "p95"), (2, "p99")]:
            candidate = fixture()
            candidate["runs"][0]["metrics"]["spawn_batch"]["samples_ns"][-count:] = [121] * count
            report = gate.compare(baseline(), candidate, policy())
            self.assertFalse(report["passed"], label)
            self.assertFalse(report["metrics"]["spawn_batch"]["percentiles"][label]["passed"], label)

    def test_threshold_boundary(self):
        for count, limit, label in [(101, 110, "p50"), (6, 115, "p95"), (2, 120, "p99")]:
            with self.subTest(percentile=label):
                candidate = fixture()
                values = candidate["runs"][0]["metrics"]["spawn_batch"]["samples_ns"]
                values[-count:] = [limit] * count
                self.assertTrue(gate.compare(baseline(), candidate, policy())["passed"])
                values[-count:] = [limit + 1] * count
                report = gate.compare(baseline(), candidate, policy())
                self.assertFalse(report["passed"])
                self.assertFalse(report["metrics"]["spawn_batch"]["percentiles"][label]["passed"])

    def test_fingerprints_and_dirty_state_fail_closed(self):
        for section, field in [("machine", "managed_id"), ("build", "rustc"), ("contract", "benchmark_sha256")]:
            candidate = fixture()
            candidate[section][field] = "changed"
            candidate[f"{section}_sha256"] = gate.digest(candidate[section])
            with self.subTest(section=section), self.assertRaisesRegex(gate.GateError, f"{section} mismatch"):
                gate.compare(baseline(), candidate, policy())
        with self.assertRaisesRegex(gate.GateError, "clean source"):
            gate.validate(fixture(dirty=True))

        tampered = fixture()
        tampered["machine_sha256"] = "tampered"
        with self.assertRaisesRegex(gate.GateError, "machine fingerprint checksum"):
            gate.validate(tampered)

    def test_invalid_measurement_shapes_fail_closed(self):
        cases = []
        invalid_schema = fixture()
        invalid_schema["schema"] = gate.SCHEMA + 1
        cases.append(invalid_schema)
        invalid_duration = fixture()
        invalid_duration["runs"][0]["metrics"]["spawn_batch"]["samples_ns"][0] = 0
        cases.append(invalid_duration)
        invalid_type = fixture()
        invalid_type["runs"][0]["metrics"]["spawn_batch"]["samples_ns"][0] = True
        cases.append(invalid_type)
        missing_metric = fixture()
        del missing_metric["runs"][0]["metrics"]["simd_add"]
        cases.append(missing_metric)
        for candidate in cases:
            with self.subTest(candidate=candidate):
                with self.assertRaises(gate.GateError):
                    gate.validate(candidate)

    def test_diagnostic_cannot_enter_controlled_gate(self):
        diagnostic = fixture("diagnostic-measurement")
        diagnostic_base = dict(diagnostic, kind="diagnostic-baseline")
        with self.assertRaises(gate.GateError):
            gate.record_baseline(diagnostic, Path(tempfile.mktemp()))
        with self.assertRaises(gate.GateError):
            gate.compare(diagnostic_base, diagnostic, policy())
        self.assertFalse(gate.compare_diagnostic(diagnostic_base, diagnostic, policy())["acceptance_eligible"])


class ProvenanceValidationTests(unittest.TestCase):
    def assert_invalid_pair(self, candidate):
        # Rehash BOTH sides: matching self-checksums are not field validation.
        for name in ("machine", "build", "contract", "policy"):
            candidate[f"{name}_sha256"] = gate.digest(candidate[name])
        with self.assertRaises(gate.GateError):
            gate.compare(baseline(deepcopy(candidate)), candidate, policy())

    def test_each_required_machine_build_source_field_is_mandatory(self):
        for section in ("machine", "build", "source"):
            for name in fixture()[section]:
                candidate = fixture()
                del candidate[section][name]
                with self.subTest(section=section, missing=name):
                    self.assert_invalid_pair(candidate)
        for section, value in (("machine", {"managed_id": "same"}),
                               ("build", {"rustc": "same"}), ("source", {"dirty": False})):
            candidate = fixture()
            candidate[section] = value
            with self.subTest(section=section):
                self.assert_invalid_pair(candidate)

    def test_nested_fields_and_strict_types_cannot_be_self_signed_away(self):
        cases = [
            ("machine", "logical_cpus", True), ("machine", "logical_cpus", 0),
            ("machine", "system", "Unknown"), ("machine", "hostname", " "),
            ("machine", "hardware", {"hw.model": "same"}),
            ("build", "profile", "debug"), ("build", "features", ""),
            ("build", "rustc", None), ("build", "cargo", ""),
            ("build", "environment", []), ("build", "environment", {"RUSTFLAGS": True}),
            ("build", "cargo_configs", {"0/config": "not-a-hash"}),
            ("build", "workspace_manifest_sha256", "A" * 64),
            ("source", "revision", "abbreviated"), ("source", "dirty", 0),
            ("source", "cargo_lock_sha256", ""), ("source", "workspace_content", {}),
        ]
        for section, field, value in cases:
            candidate = fixture()
            candidate[section][field] = value
            with self.subTest(section=section, field=field, value=value):
                self.assert_invalid_pair(candidate)
        for key in source_fixture()["workspace_content"]:
            candidate = fixture()
            del candidate["source"]["workspace_content"][key]
            with self.subTest(missing=key):
                self.assert_invalid_pair(candidate)
        for field, value in (("schema", True), ("schema", 2), ("algorithm", "other"),
                             ("files", True), ("files", 0), ("sha256", "x" * 64)):
            candidate = fixture()
            candidate["source"]["workspace_content"][field] = value
            with self.subTest(content_field=field, value=value):
                self.assert_invalid_pair(candidate)
        for field in fixture()["machine"]["hardware"]:
            candidate = fixture()
            candidate["machine"]["hardware"][field] = None
            with self.subTest(hardware=field):
                self.assert_invalid_pair(candidate)

    def test_valid_candidate_source_revision_lock_and_content_may_differ(self):
        candidate = fixture()
        candidate["source"]["revision"] = "d" * 40
        candidate["source"]["cargo_lock_sha256"] = "e" * 64
        candidate["source"]["workspace_content"].update(files=19, sha256="f" * 64)
        self.assertTrue(gate.compare(baseline(), candidate, policy())["passed"])
        candidate["source"]["revision"] = "d" * 64  # Git SHA256 repositories.
        self.assertTrue(gate.compare(baseline(), candidate, policy())["passed"])

    def test_invalid_provenance_cannot_create_or_replace_baseline(self):
        with tempfile.TemporaryDirectory(prefix="ecs-invalid-provenance-") as directory:
            path = Path(directory) / "baseline.json"
            invalid = fixture()
            invalid["source"] = {"dirty": False}
            with self.assertRaises(gate.GateError):
                gate.record_baseline(invalid, path)
            self.assertFalse(path.exists())
            gate.record_baseline(fixture(), path)
            before = path.read_bytes()
            with self.assertRaises(gate.GateError):
                gate.record_baseline(invalid, path, replace=True)
            self.assertEqual(path.read_bytes(), before)


class CgroupFingerprintTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="ecs-cgroup-fixture-")
        self.addCleanup(temporary.cleanup)
        # macOS /var is a symlink; fixture mountpoints must themselves be safe.
        self.root = Path(temporary.name).resolve()
        self.proc = self.root / "proc"
        (self.proc / "self").mkdir(parents=True)
        self.mount_lines = []

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)

    def membership(self, value):
        self.write(self.proc / "self/cgroup", value)

    def mount(self, point, root="/", filesystem="cgroup2", options="rw", optional=""):
        def escaped(value):
            return str(value).replace("\\", r"\134").replace(" ", r"\040").replace("\t", r"\011").replace("\n", r"\012")
        point.mkdir(parents=True, exist_ok=True)
        self.mount_lines.append(
            f"{40 + len(self.mount_lines)} 20 0:30 {escaped(root)} {escaped(point)} rw {optional}"
            f"- {filesystem} cgroup {options}")
        self.write(self.proc / "self/mountinfo", "\n".join(self.mount_lines) + "\n")

    def v2(self, path="/pool/worker", mount_root="/", point=None):
        point = point or self.root / "unified"
        self.membership(f"0::{path}\n")
        self.mount(point, root=mount_root, optional="shared:9 master:2 ")
        # Independent fixture layout, not generated by cgroup_ancestor_paths().
        directories = [point]
        relative = path[len(mount_root):] if mount_root != "/" else path[1:]
        current = point
        for part in relative.strip("/").split("/"):
            if part:
                current = current / part
                directories.append(current)
        for directory in directories:
            self.write(directory / "cgroup.controllers", "cpu cpuset memory io pids\n")
            self.write(directory / "cgroup.subtree_control", "cpu cpuset memory\n")
        self.write(directories[-1] / "cpu.max", "max 100000\n")
        self.write(directories[-1] / "cpuset.cpus.effective", "2-5\n")
        self.write(directories[-1] / "cpuset.mems.effective", "0\n")
        if len(directories) > 1:
            self.write(directories[-2] / "cpu.max", "200000 100000\n")
            self.write(directories[-2] / "memory.max", "8589934592\n")
            self.write(directories[-2] / "memory.high", "4294967296\n")
            self.write(directories[-2] / "cpu.weight", "250\n")
        return point

    def collect(self):
        return gate.linux_cgroup_fingerprint(self.proc)

    def linux_machine(self, cgroup):
        return {"managed_id": "SYNTHETIC-LINUX", "hostname": "synthetic", "system": "Linux",
                "release": "synthetic", "architecture": "x86_64", "logical_cpus": 8,
                "cpu": {"model name": ["synthetic CPU"]}, "affinity": [2, 3, 4, 5],
                "memory_total": "MemTotal:       16777216 kB", "governors": {"policy0": "performance"},
                "boost": {"/sys/devices/system/cpu/cpufreq/boost": None,
                          "/sys/devices/system/cpu/intel_pstate/no_turbo": "0"},
                "cgroup_limits": cgroup}

    def test_v2_process_group_parent_and_root_limits_are_not_leaf_only(self):
        self.v2()
        collected = self.collect()
        group = collected["hierarchies"][0]
        self.assertEqual(collected["memberships"], [{"hierarchy": 0, "controllers": [], "path": "/pool/worker"}])
        self.assertEqual([row["path"] for row in group["ancestors"]], ["/pool/worker", "/pool", "/"])
        leaf, parent, root = [row["limits"] for row in group["ancestors"]]
        self.assertEqual(leaf["cpu.max"], {"state": "read", "value": "max 100000"})
        self.assertEqual(parent["cpu.max"], {"state": "read", "value": "200000 100000"})
        self.assertEqual(parent["memory.high"]["value"], "4294967296")
        self.assertEqual(parent["cpu.weight"]["value"], "250")
        self.assertEqual(leaf["cpuset.cpus.effective"]["value"], "2-5")
        self.assertEqual(leaf["cpuset.mems.effective"]["value"], "0")
        self.assertEqual(root["cpu.max"], {"state": "missing"})
        gate.validate_machine_fingerprint(self.linux_machine(collected), controlled=True)

    def test_parent_quota_memory_and_effective_cpuset_changes_block_comparison(self):
        point = self.v2()
        before = self.collect()
        for relative, changed in (("pool/cpu.max", "100000 100000\n"),
                                  ("pool/memory.max", "4294967296\n"),
                                  ("pool/memory.high", "2147483648\n"),
                                  ("pool/cpu.weight", "100\n"),
                                  ("pool/worker/cpuset.cpus.effective", "0-3\n")):
            path = point / relative
            original = path.read_text()
            self.write(path, changed)
            old, candidate = baseline(), fixture()
            old["machine"] = self.linux_machine(before)
            candidate["machine"] = self.linux_machine(self.collect())
            for data in (old, candidate):
                data["machine_sha256"] = gate.digest(data["machine"])
            with self.subTest(relative=relative), self.assertRaisesRegex(gate.GateError, "machine mismatch"):
                gate.compare(old, candidate, policy())
            self.write(path, original)

    def test_v1_combined_controllers_and_hybrid_v2_use_actual_mounts(self):
        self.v2(path="/unified-job")
        with (self.proc / "self/cgroup").open("a") as stream:
            stream.write("7:cpu,cpuacct:/tenant/job\n3:memory:/tenant/job\n9:cpuset:/tenant/job\n11:name=systemd:/user.slice\n")
        for controllers, name, files in (
                ("cpu,cpuacct", "cpu,cpuacct", {"cpu.shares": "1024", "cpu.cfs_quota_us": "-1", "cpu.cfs_period_us": "100000"}),
                ("memory", "memory", {"memory.limit_in_bytes": "9223372036854771712", "memory.use_hierarchy": "1"}),
                ("cpuset", "cpuset", {"cpuset.cpus": "", "cpuset.mems": "", "cpuset.effective_cpus": "4-7"})):
            point = self.root / name
            self.mount(point, filesystem="cgroup", options=f"rw,{controllers}")
            for directory in (point, point / "tenant", point / "tenant/job"):
                for file, value in files.items():
                    self.write(directory / file, value + "\n")
            if controllers == "cpu,cpuacct":
                self.write(point / "tenant/cpu.cfs_quota_us", "150000\n")
            if controllers == "memory":
                self.write(point / "tenant/memory.limit_in_bytes", "1073741824\n")
        data = self.collect()
        self.assertEqual([row["hierarchy"] for row in data["memberships"]], [0, 3, 7, 9, 11])
        self.assertEqual([row["controllers"] for row in data["hierarchies"]], [[], ["memory"], ["cpu", "cpuacct"], ["cpuset"]])
        memory, cpu, cpuset = data["hierarchies"][1:]
        self.assertEqual(cpu["ancestors"][1]["limits"]["cpu.cfs_quota_us"]["value"], "150000")
        self.assertEqual(memory["ancestors"][1]["limits"]["memory.limit_in_bytes"]["value"], "1073741824")
        self.assertEqual(cpuset["ancestors"][0]["limits"]["cpuset.effective_cpus"]["value"], "4-7")
        gate.validate_machine_fingerprint(self.linux_machine(data), controlled=True)

    def test_v1_only_cpu_mount_maps_subtree_root_and_keeps_all_visible_quotas(self):
        point = self.root / "cpu subtree"
        self.membership("4:cpuacct,cpu:/tenant/worker\n")
        self.mount(point, root="/tenant", filesystem="cgroup", options="rw,cpu,cpuacct")
        for directory, quota in ((point, "100000"), (point / "worker", "-1")):
            self.write(directory / "cpu.shares", "1024\n")
            self.write(directory / "cpu.cfs_quota_us", quota + "\n")
            self.write(directory / "cpu.cfs_period_us", "100000\n")
        self.write(point / "worker/cpuacct.usage", "9999\n")
        data = self.collect()
        group = data["hierarchies"][0]
        self.assertEqual(group["version"], 1)
        self.assertEqual(group["controllers"], ["cpu", "cpuacct"])
        self.assertEqual([row["path"] for row in group["ancestors"]], ["/tenant/worker", "/tenant"])
        self.assertEqual([row["limits"]["cpu.cfs_quota_us"]["value"] for row in group["ancestors"]], ["-1", "100000"])
        self.write(point / "worker/cpuacct.usage", "12345\n")
        self.assertEqual(data, self.collect())  # Usage is NOT a stable constraint.
        with self.assertRaisesRegex(gate.GateError, "hides ancestor"):
            gate.validate_cgroup_fingerprint(data, controlled=True)

    def test_v1_pids_and_blkio_limits_include_parent_constraints(self):
        self.membership("2:pids:/job\n5:blkio:/job\n")
        for controller, filename, value in (("pids", "pids.max", "256"),
                                             ("blkio", "blkio.throttle.read_bps_device", "8:0 1048576")):
            point = self.root / controller
            self.mount(point, filesystem="cgroup", options=f"rw,{controller}")
            (point / "job").mkdir()
            self.write(point / filename, value + "\n")
        data = self.collect()
        pids, blkio = data["hierarchies"]
        self.assertEqual(pids["ancestors"][1]["limits"]["pids.max"]["value"], "256")
        self.assertEqual(pids["ancestors"][0]["limits"]["pids.max"], {"state": "missing"})
        self.assertEqual(blkio["ancestors"][1]["limits"]["blkio.throttle.read_bps_device"]["value"], "8:0 1048576")

    def test_subtree_mount_root_and_mountinfo_escapes_map_without_double_decode(self):
        point = self.root / "mount space\tline\nslash\\040"
        self.v2(path="/tenant space/job:one", mount_root="/tenant space", point=point)
        data = self.collect()
        group = data["hierarchies"][0]
        self.assertEqual(group["mount_point"], str(point))
        self.assertEqual(group["mount_root"], "/tenant space")
        self.assertEqual([row["path"] for row in group["ancestors"]], ["/tenant space/job:one", "/tenant space"])
        self.assertTrue(group["hidden_ancestors"])
        gate.validate_cgroup_fingerprint(data, controlled=False)
        with self.assertRaisesRegex(gate.GateError, "hides ancestor"):
            gate.validate_machine_fingerprint(self.linux_machine(data), controlled=True)

    def test_full_root_mount_is_preferred_over_subtree_bind(self):
        self.v2()
        self.mount(self.root / "bind", root="/pool")
        self.assertEqual(self.collect()["hierarchies"][0]["mount_root"], "/")

    def test_missing_optional_files_are_explicit_but_unreadable_files_reject(self):
        self.v2()
        self.assertEqual(self.collect()["hierarchies"][0]["ancestors"][0]["limits"]["memory.swap.max"], {"state": "missing"})
        real_open = os.open

        def denied(path, *args, **kwargs):
            if path == "cpu.max":
                raise PermissionError("synthetic EACCES")
            return real_open(path, *args, **kwargs)

        with patch.object(gate.os, "open", side_effect=denied), self.assertRaisesRegex(gate.GateError, "cannot safely read"):
            self.collect()

    def test_proc_unreadable_missing_and_concurrent_migration_reject(self):
        self.v2()
        real_read = Path.read_text
        for file in ("cgroup", "mountinfo"):
            path = self.proc / "self" / file

            def denied(current, *args, **kwargs):
                if current == path:
                    raise PermissionError("synthetic EACCES")
                return real_read(current, *args, **kwargs)

            with self.subTest(file=file), patch.object(Path, "read_text", denied), self.assertRaises(gate.GateError):
                self.collect()
        path = self.proc / "self/cgroup"
        calls = 0

        def migrated(current, *args, **kwargs):
            nonlocal calls
            if current == path:
                calls += 1
                return "0::/pool/worker\n" if calls == 1 else "0::/other\n"
            return real_read(current, *args, **kwargs)

        with patch.object(Path, "read_text", migrated), self.assertRaisesRegex(gate.GateError, "changed while fingerprinting"):
            self.collect()
        path.unlink()
        with self.assertRaises(gate.GateError):
            self.collect()

    def test_concurrent_mount_change_and_unreadable_ancestor_reject(self):
        point = self.v2()
        real_read, real_open = Path.read_text, os.open
        path = self.proc / "self/mountinfo"
        calls = 0

        def remounted(current, *args, **kwargs):
            nonlocal calls
            value = real_read(current, *args, **kwargs)
            if current == path:
                calls += 1
                return value if calls == 1 else value.replace("shared:9", "shared:10")
            return value

        with patch.object(Path, "read_text", remounted), self.assertRaisesRegex(gate.GateError, "changed while fingerprinting"):
            self.collect()

        def denied(current, *args, **kwargs):
            if current == "pool":
                raise PermissionError("synthetic ancestor EACCES")
            return real_open(current, *args, **kwargs)

        with patch.object(gate.os, "open", side_effect=denied), self.assertRaisesRegex(gate.GateError, "cannot safely read"):
            self.collect()
        (point / "pool").rename(point / "moved-pool")
        with self.assertRaises(gate.GateError):
            self.collect()

    def test_unsafe_memberships_and_unmapped_or_ambiguous_groups_reject(self):
        self.v2()
        for value in ("", "bad\n", "0::relative\n", "0::/../escape\n", "0::/pool/./worker\n",
                      "0::/pool//worker\n", "0::/pool/worker/\n", "0::/pool/worker\x00\n",
                      "0::/pool/worker\n0::/other\n", "1:cpu,cpu:/pool\n",
                      "1:cpu:/pool\n2:cpu:/other\n", "1::/pool\n", "0:cpu:/pool\n",
                      "1:cpu:/pool\n", "1:memory:/pool\n"):
            self.membership(value)
            with self.subTest(value=value), self.assertRaises(gate.GateError):
                self.collect()
        self.membership("0::/pool2/worker\n")
        self.mount_lines = []
        self.mount(self.root / "subtree", root="/pool")
        with self.assertRaisesRegex(gate.GateError, "no visible cgroup mount"):
            self.collect()

    def test_mountinfo_malformed_escapes_and_unsafe_paths_reject(self):
        self.v2()
        for line in ("malformed", "1 2 0:1 / /x - cgroup2 cgroup rw",
                     r"1 2 0:1 / /bad\057path rw - cgroup2 cgroup rw",
                     r"1 2 0:1 / /bad\134/../escape rw - cgroup2 cgroup rw",
                     "1 2 0:1 /../x /safe rw - cgroup2 cgroup rw"):
            self.write(self.proc / "self/mountinfo", line + "\n")
            with self.subTest(line=line), self.assertRaises(gate.GateError):
                self.collect()

    def test_symlink_file_or_directory_cannot_escape_visible_mount(self):
        point = self.v2()
        outside = self.root / "outside"
        self.write(outside / "cpu.max", "max 100000\n")
        leaf_file = point / "pool/worker/cpu.max"
        leaf_file.unlink()
        leaf_file.symlink_to(outside / "cpu.max")
        with self.assertRaisesRegex(gate.GateError, "cannot safely read"):
            self.collect()
        leaf_file.unlink()
        self.write(leaf_file, "max 100000\n")
        (point / "pool").rename(point / "original-pool")
        (point / "pool").symlink_to(point / "original-pool", target_is_directory=True)
        with self.assertRaisesRegex(gate.GateError, "cannot safely read"):
            self.collect()

    def test_nonregular_oversized_non_utf8_and_missing_required_controls_reject(self):
        point = self.v2()
        path = point / "pool/worker/cpu.max"
        path.unlink()
        os.mkfifo(path)
        with self.assertRaisesRegex(gate.GateError, "regular file"):
            self.collect()
        path.unlink()
        path.write_bytes(b"\xff")
        with self.assertRaises(gate.GateError):
            self.collect()
        self.write(path, "x" * (1024 * 1024 + 1))
        with self.assertRaisesRegex(gate.GateError, "size limit"):
            self.collect()
        self.write(path, "max 100000\n")
        (point / "cgroup.controllers").unlink()
        with self.assertRaisesRegex(gate.GateError, "required cgroup controller"):
            self.collect()

    def test_saved_cgroup_artifact_cannot_omit_ancestors_controls_or_read_states(self):
        self.v2()
        original = self.collect()
        for mutation in (
                lambda data: data["hierarchies"].clear(),
                lambda data: data["hierarchies"][0]["ancestors"].pop(),
                lambda data: data["hierarchies"][0]["ancestors"][0]["limits"].pop("cpu.max"),
                lambda data: data["hierarchies"][0]["ancestors"][0]["limits"].update({"cpu.max": {"state": "unreadable"}}),
                lambda data: data["hierarchies"][0].update(hidden_ancestors=True),
                lambda data: data["hierarchies"][0].update(process_path="/wrong"),
                lambda data: data["memberships"].append(data["memberships"][0])):
            data = deepcopy(original)
            mutation(data)
            candidate = fixture()
            candidate["machine"] = self.linux_machine(data)
            candidate["machine_sha256"] = gate.digest(candidate["machine"])
            with self.assertRaises(gate.GateError):
                gate.compare(baseline(deepcopy(candidate)), candidate, policy())

    def test_linux_machine_requires_affinity_inventory_and_cgroup_details(self):
        self.v2()
        machine = self.linux_machine(self.collect())
        for field in machine:
            candidate = deepcopy(machine)
            del candidate[field]
            with self.subTest(missing=field), self.assertRaises(gate.GateError):
                gate.validate_machine_fingerprint(candidate, controlled=True)
        for field, value in (("affinity", [0, 1, 2]), ("affinity", [0, 1, 2, True]),
                             ("affinity", [0, 1, 2, 2]), ("cpu", {}), ("memory_total", "unknown"),
                             ("boost", {}), ("cgroup_limits", {}), ("governors", {"policy0": None})):
            candidate = dict(machine, **{field: value})
            with self.subTest(field=field, value=value), self.assertRaises(gate.GateError):
                gate.validate_machine_fingerprint(candidate, controlled=True)


class IndependentProcessContractTests(unittest.TestCase):
    def test_dirty_timed_regions_are_explicit_and_fail_closed(self):
        timing = gate.controlled_contract()["dirty_timing"]
        self.assertEqual(timing["dirty_idle"], {
            "window": "same_idle_window",
            "queries_per_sample": 10_000,
            "report_drop_in_timed_region": True,
            "correctness_assertions_in_timed_region": False,
        })
        for metric in ("dirty_clustered", "dirty_scattered"):
            self.assertEqual(timing[metric], {
                "window": "fresh_forward_windows",
                "queries_per_sample": 2,
                "writes_per_sample": 10000,
                "writes_per_window": 5000,
                "duration": "sum_of_query_intervals_ns",
                "expected_journal_gap": False,
                "expected_journal_records_per_window": 5000,
                "expected_candidate_marks_per_window": 5000,
                "expected_summaries_tested_per_window": 0,
                "expected_archetype_index_entries_scanned_per_window": 0,
                "writes_in_timed_region": False,
                "expected_set_construction_in_timed_region": False,
                "report_drop_in_timed_region": False,
                "correctness_assertions_in_timed_region": False,
            })
        self.assertEqual(timing["dirty_gap_fallback"], {
            "window": "fresh_single_window_overflow", "queries_per_sample": 1,
            "writes_per_sample": 10000, "writes_per_window": 10000,
            "duration": "single_query_interval_ns", "expected_journal_gap": True,
            "expected_journal_records_per_window": 0,
            "minimum_summaries_tested_per_window": 1,
            "minimum_archetype_index_entries_scanned_per_window": 1,
            "writes_in_timed_region": False,
            "expected_set_construction_in_timed_region": False,
            "report_drop_in_timed_region": False,
            "correctness_assertions_in_timed_region": False,
        })
        for metric, fields in timing.items():
            for field, value in fields.items():
                data = fixture()
                data["contract"]["dirty_timing"][metric][field] = (
                    not value if type(value) is bool else "different"
                )
                data["contract_sha256"] = gate.digest(data["contract"])
                with self.subTest(metric=metric, field=field), self.assertRaisesRegex(
                        gate.GateError, "contract mismatch"):
                    gate.validate(data)
        data = fixture()
        del data["contract"]["dirty_timing"]
        data["contract_sha256"] = gate.digest(data["contract"])
        with self.assertRaisesRegex(gate.GateError, "contract mismatch"):
            gate.validate(data)

    def test_indexed_layout_and_raw_units_cannot_be_relabelled(self):
        contract = gate.controlled_contract()
        self.assertEqual(contract["dirty_layout"], {
            "component": "DirtyCell", "row_bytes": 512, "rows_per_chunk": 32,
            "world_rows": 1000000, "minimum_distinct_chunks_per_window": 9,
            "clustered_stride": 1, "scattered_stride": 100, "gap_stride": 100,
        })
        self.assertEqual(contract["duration_unit"], "ns_per_sample_total")
        for field in contract["dirty_layout"]:
            data = fixture()
            data["contract"]["dirty_layout"][field] = "different"
            data["contract_sha256"] = gate.digest(data["contract"])
            with self.subTest(field=field), self.assertRaises(gate.GateError):
                gate.validate(data)
        for section, value in [("duration_unit", "ns_per_query"),
                               ("metric_unit_names", {}), ("dirty_layout", {})]:
            data = fixture()
            data["contract"][section] = value
            data["contract_sha256"] = gate.digest(data["contract"])
            with self.subTest(section=section), self.assertRaises(gate.GateError):
                gate.validate(data)

    def test_forward_and_gap_regressions_are_independent_blockers(self):
        for metric in ("dirty_clustered", "dirty_scattered", "dirty_gap_fallback"):
            candidate = fixture()
            for run in candidate["runs"]:
                for name in ("dirty_clustered", "dirty_scattered", "dirty_gap_fallback"):
                    run["metrics"][name]["samples_ns"] = [1] * gate.SAMPLES
            candidate["runs"][0]["metrics"][metric]["samples_ns"] = [121] * gate.SAMPLES
            report = gate.compare(baseline(), candidate, policy())
            with self.subTest(metric=metric):
                self.assertFalse(report["passed"])
                self.assertEqual([name for name, row in report["metrics"].items()
                                  if not row["passed"]], [metric])

    def test_collector_and_comparator_preserve_sample_total_not_ns_per_query(self):
        parsed = gate.parse_samples(protocol())
        for metric in ("dirty_clustered", "dirty_scattered", "dirty_gap_fallback"):
            self.assertEqual(parsed[metric]["samples_ns"], list(range(100, 201)))
        report = gate.compare(baseline(), fixture(), policy())
        for metric, units in [("dirty_clustered", 2), ("dirty_scattered", 2),
                              ("dirty_gap_fallback", 1), ("dirty_idle", 10000)]:
            row = report["metrics"][metric]
            self.assertEqual(row["units"], units)
            self.assertEqual(row["unit_name"], "query_calls")
            self.assertEqual(row["duration_unit"], "ns_per_sample_total")
            self.assertEqual(row["percentiles"]["p50"]["candidate_ns"], 100)

    def test_per_process_distributions_and_cross_run_variation(self):
        candidate = fixture()
        for run, value in zip(candidate["runs"], [100, 110, 90, 120, 100]):
            run["metrics"]["spawn_batch"]["samples_ns"] = [value] * gate.SAMPLES
        report = gate.compare(baseline(), candidate, policy())
        row = report["metrics"]["spawn_batch"]
        self.assertFalse(row["passed"])
        stats = row["candidate"]
        self.assertEqual(len(stats["runs"]), gate.PROCESS_RUNS)
        self.assertEqual(stats["runs"][3]["run_index"], 3)
        self.assertEqual(stats["runs"][3]["launcher_pid"], 1003)
        self.assertEqual(stats["runs"][3]["statistics"]["p95_ns"], 120)
        self.assertEqual(stats["runs"][3]["statistics"]["samples"], 101)
        spread = stats["across_runs"]["p50"]
        self.assertEqual(spread["values_ns"], [100, 110, 90, 120, 100])
        self.assertEqual((spread["min_ns"], spread["median_ns"], spread["max_ns"]), (90, 100, 120))
        self.assertEqual((spread["mean_ns"], spread["mad_ns"], spread["range_ns"]), (104, 10, 30))
        self.assertEqual(spread["range_percent_of_median"], 30)
        self.assertEqual(spread["worst_run_indices"], [3])
        self.assertEqual(stats["gate_ns"], {"p50": 120, "p95": 120, "p99": 120})
        self.assertEqual(row["percentiles"]["p50"]["candidate_ns"], 120)
        self.assertEqual(report["statistics"]["aggregation"], "max_per_process_percentile")

    def test_one_slow_process_is_not_hidden_by_pooling_or_median(self):
        candidate = fixture()
        # Two tail observations in one process vanish below pooled P99 (505
        # observations), but must still trip that process's P99 budget.
        candidate["runs"][-1]["metrics"]["spawn_batch"]["samples_ns"][-2:] = [121, 121]
        report = gate.compare(baseline(), candidate, policy())
        row = report["metrics"]["spawn_batch"]
        self.assertFalse(report["passed"])
        self.assertTrue(row["percentiles"]["p50"]["passed"])
        self.assertTrue(row["percentiles"]["p95"]["passed"])
        self.assertFalse(row["percentiles"]["p99"]["passed"])
        self.assertEqual(row["candidate"]["across_runs"]["p99"]["median_ns"], 100)
        self.assertEqual(row["candidate"]["across_runs"]["p99"]["worst_run_indices"], [4])

    def test_both_sides_use_the_same_worst_process_aggregation(self):
        old = fixture()
        old["runs"][1]["metrics"]["spawn_batch"]["samples_ns"] = [200] * gate.SAMPLES
        new = fixture()
        new["runs"][4]["metrics"]["spawn_batch"]["samples_ns"] = [220] * gate.SAMPLES
        report = gate.compare(baseline(old), new, policy())
        self.assertTrue(report["passed"])
        row = report["metrics"]["spawn_batch"]
        self.assertEqual(row["baseline"]["across_runs"]["p50"]["worst_run_indices"], [1])
        self.assertEqual(row["candidate"]["across_runs"]["p50"]["worst_run_indices"], [4])
        self.assertEqual(row["percentiles"]["p50"]["allowed_ns"], 220)

    def test_run_count_indices_and_metadata_fail_closed(self):
        mutations = [
            lambda d: d.pop("runs"),
            lambda d: d.update(runs=[]),
            lambda d: d["runs"].pop(),
            lambda d: d["runs"].append(deepcopy(d["runs"][0])),
            lambda d: d["runs"].reverse(),
            lambda d: d["runs"][1].update(run_index=0),
            lambda d: d["runs"][0].update(run_index=False),
            lambda d: d["runs"][0].update(run_index=0.0),
            lambda d: d["runs"][0].update(launcher_pid=0),
            lambda d: d["runs"][0].update(launcher_pid=True),
            lambda d: d["runs"][0].update(launcher_pid="123"),
            lambda d: d["runs"][0].update(unreviewed="extra"),
            lambda d: d.update(metrics=d["runs"][0]["metrics"]),
        ]
        for index, mutate in enumerate(mutations):
            data = fixture()
            mutate(data)
            with self.subTest(case=index), self.assertRaises(gate.GateError):
                gate.validate(data)

    def test_every_process_must_have_exact_samples_and_metrics(self):
        mutations = [
            lambda m: m.pop("simd_add"),
            lambda m: m.update(unknown={"units": 1, "samples_ns": [1] * gate.SAMPLES}),
            lambda m: m["simd_add"].update(units=True),
            lambda m: m["simd_add"].update(units=1),
            lambda m: m["simd_add"].update(samples_ns=[100] * (gate.SAMPLES - 1)),
            lambda m: m["simd_add"].update(samples_ns=[100] * (gate.SAMPLES + 1)),
            lambda m: m["simd_add"].update(samples_ns=None),
            lambda m: m["simd_add"].update(filtered_samples=[]),
        ]
        for run_index in range(gate.PROCESS_RUNS):
            for index, mutate in enumerate(mutations):
                data = fixture()
                mutate(data["runs"][run_index]["metrics"])
                with self.subTest(run=run_index, case=index), self.assertRaises(gate.GateError):
                    gate.validate(data)
            for value in [0, -1, True, 1.5, "100", gate.MAX_SAMPLE_NS + 1]:
                data = fixture()
                data["runs"][run_index]["metrics"]["simd_add"]["samples_ns"][0] = value
                with self.subTest(run=run_index, duration=value), self.assertRaises(gate.GateError):
                    gate.validate(data)

    def test_policy_and_rehashed_contract_reject_any_sampling_change(self):
        changes = {
            "process_runs": [1, 4, 6, 5.0, True],
            "samples_per_process": [9, 100, 102, 101.0, True],
            "warmups_per_process": [0, 4, 6, 5.0, True],
            "process_execution": ["parallel", "single_process"],
            "percentile_method": ["linear_interpolation"],
            "aggregation": ["pooled", "median_per_process_percentile"],
        }
        for field, values in changes.items():
            for value in values:
                invalid_policy = policy()
                invalid_policy["sampling"][field] = value
                invalid_data = fixture()
                invalid_data["contract"]["sampling"][field] = value
                invalid_data["contract_sha256"] = gate.digest(invalid_data["contract"])
                with self.subTest(field=field, value=value):
                    with self.assertRaises(gate.GateError):
                        gate.validate_policy(invalid_policy)
                    with self.assertRaises(gate.GateError):
                        gate.compare(baseline(), fixture(), invalid_policy)
                    with self.assertRaises(gate.GateError):
                        gate.validate(invalid_data)
        for sampling in [None, {}, dict(gate.sampling_config(), extra=1)]:
            with self.subTest(sampling=sampling), self.assertRaises(gate.GateError):
                gate.validate_policy(dict(policy(), sampling=sampling))

    def test_policy_dicts_are_validated_not_just_policy_files(self):
        for value in [float("nan"), float("inf"), -1, True, "10", None]:
            invalid = policy()
            invalid["percentiles"]["p50"]["max_regression_percent"] = value
            with self.subTest(threshold=value), self.assertRaises(gate.GateError):
                gate.compare(baseline(), fixture(), invalid)
        for invalid in [None, [], dict(policy(), schema=2.0), dict(policy(), extra=1),
                        dict(policy(), percentiles={"p50": {"max_regression_percent": 10}})]:
            with self.subTest(policy=invalid), self.assertRaises(gate.GateError):
                gate.compare(baseline(), fixture(), invalid)

    def test_policy_is_bound_to_measurement_baseline_and_recording(self):
        changed = policy()
        changed["percentiles"]["p99"]["max_regression_percent"] = 30
        with self.assertRaisesRegex(gate.GateError, "policy mismatch"):
            gate.compare(baseline(), fixture(), changed)
        candidate = fixture()
        candidate["policy"] = changed
        candidate["policy_sha256"] = gate.digest(changed)
        for old, new in [(baseline(), candidate), (baseline(candidate), fixture())]:
            with self.assertRaisesRegex(gate.GateError, "policy mismatch"):
                gate.compare(old, new, policy())
        with tempfile.TemporaryDirectory(prefix="ecs-policy-record-") as directory:
            path = Path(directory) / "baseline.json"
            with self.assertRaisesRegex(gate.GateError, "policy mismatch"):
                gate.record_baseline(candidate, path)
            self.assertFalse(path.exists())
            gate.record_baseline(candidate, path, policy=changed)
            self.assertTrue(gate.compare(gate.load(path), candidate, changed)["passed"])
        candidate["policy_sha256"] = "tampered"
        with self.assertRaisesRegex(gate.GateError, "policy fingerprint checksum"):
            gate.validate(candidate)

    def test_legacy_schema_cannot_be_relabelled_as_independent_runs(self):
        legacy = fixture()
        legacy["schema"] = 2
        legacy["metrics"] = legacy.pop("runs")[0]["metrics"]
        for schema in [2, gate.SCHEMA, float(gate.SCHEMA)]:
            legacy["schema"] = schema
            with self.subTest(schema=schema), self.assertRaises(gate.GateError):
                gate.validate(legacy)


class WorkspaceSourceFingerprintTests(unittest.TestCase):
    """Real file-byte mutations with synthetic Git/producer metadata; no Cargo."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="ecs-source-content-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.inputs = {
            "Cargo.toml": "[workspace]\n",
            "Cargo.lock": "# synthetic lockfile\n",
            "pkg/prism_ecs/Cargo.toml": '[package]\nname = "synthetic"\n',
            "pkg/prism_ecs/src/archetype.rs": "pub const VALUE: u32 = 1;\n",
            "pkg/prism_ecs/build.rs": "fn main() {}\n",
            "pkg/prism_ecs_macros/src/lib.rs": "// synthetic proc macro\n",
            "pkg/prism_tasks/src/lib.rs": "// synthetic path dependency\n",
            "pkg/prism_platform/native/shim.c": "/* native build input */\n",
            ".cargo/config.toml": "[build]\n",
        }
        for name, content in self.inputs.items():
            self.write(name, content)
        self.tracked = set(self.inputs)
        # Snapshot these contracts before substituting the tiny test workspace.
        self.portable_contract = gate.portable_contract()
        self.controlled_contract = gate.controlled_contract()
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(gate, "ROOT", self.root))
        self.git = stack.enter_context(patch.object(gate, "command_output", side_effect=self.git_output))
        stack.enter_context(patch.object(gate.subprocess, "check_output", side_effect=self.git_files))
        stack.enter_context(patch.object(gate, "portable_contract", return_value=self.portable_contract))
        stack.enter_context(patch.object(gate, "controlled_contract", return_value=self.controlled_contract))
        stack.enter_context(patch("sys.stdout", new_callable=io.StringIO))
        stack.enter_context(patch("sys.stderr", new_callable=io.StringIO))
        self.dirty = True
        self.target = self.root / "target"
        self.output = self.root / "perf-results" / "measurement.json"

    def write(self, name, content):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        return path

    def git_output(self, command):
        if command == ["git", "rev-parse", "HEAD"]:
            return "e" * 40
        if command == ["git", "status", "--porcelain", "--untracked-files=no"]:
            return " M pkg/prism_ecs/src/archetype.rs" if self.dirty else ""
        raise AssertionError(f"unexpected command: {command!r}")

    def git_files(self, command, **kwargs):
        self.assertEqual(command, ["git", "ls-files", "--cached", "-z"])
        self.assertEqual(kwargs["cwd"], self.root)
        return b"\0".join(os.fsencode(name) for name in sorted(self.tracked)) + b"\0"

    def fingerprint(self):
        return gate.source_fingerprint(self.target)

    def test_dirty_to_dirty_same_size_and_mtime_core_change_is_detected(self):
        before = self.fingerprint()
        path = self.root / "pkg/prism_ecs/src/archetype.rs"
        metadata = path.stat()
        path.write_text(self.inputs["pkg/prism_ecs/src/archetype.rs"].replace("= 1", "= 2"))
        os.utime(path, ns=(metadata.st_atime_ns, metadata.st_mtime_ns))
        after = self.fingerprint()
        for field in ("dirty", "revision", "cargo_lock_sha256"):
            self.assertEqual(before[field], after[field])
        self.assertTrue(after["dirty"])
        self.assertNotEqual(before["workspace_content"], after["workspace_content"])

    def test_manifest_build_script_macro_and_path_dependency_bytes_are_bound(self):
        for name in self.inputs:
            before = self.fingerprint()
            self.write(name, self.inputs[name] + "\n# changed\n")
            with self.subTest(name=name):
                self.assertNotEqual(before["workspace_content"], self.fingerprint()["workspace_content"])
            self.write(name, self.inputs[name])

    def test_ignored_and_untracked_implementation_membership_and_bytes_are_bound(self):
        self.dirty = False
        self.write(".gitignore", "pkg/prism_ecs/src/new.rs\n")
        before = self.fingerprint()
        path = self.write("pkg/prism_ecs/src/new.rs", "// untracked ignored Rust\n")
        added = self.fingerprint()
        self.assertTrue(added["dirty"])
        self.assertNotEqual(before["workspace_content"], added["workspace_content"])
        path.write_text("// changed untracked ignored Rust\n")
        self.assertNotEqual(added["workspace_content"], self.fingerprint()["workspace_content"])
        path.rename(path.with_name("renamed.rs"))
        self.assertNotEqual(added["workspace_content"], self.fingerprint()["workspace_content"])
        path.with_name("renamed.rs").unlink()
        self.assertEqual(before, self.fingerprint())

    def test_outputs_targets_credentials_and_mtime_only_changes_do_not_drift(self):
        self.dirty = False
        before = self.fingerprint()
        for name in ("target/debug/build/generated.rs", "target/nested/Cargo.toml",
                     "perf-results/measurement.json", "tools/ecs-perf/report.json",
                     ".aws/credentials", ".ssh/id_rsa", ".cargo/credentials.toml", ".env"):
            self.write(name, "SYNTHETIC-SECRET-OR-OUTPUT")
        path = self.root / "pkg/prism_ecs/src/archetype.rs"
        metadata = path.stat()
        os.utime(path, ns=(metadata.st_atime_ns, metadata.st_mtime_ns + 1000000))
        self.assertEqual(before, self.fingerprint())
        self.assertNotIn("SYNTHETIC-SECRET", json.dumps(self.fingerprint()))

    def test_explicit_nonstandard_target_is_excluded_but_cannot_hide_tracked_source(self):
        self.target = self.root / "shared-build-cache"
        before = self.fingerprint()
        self.write("shared-build-cache/debug/build/generated.rs", "// generated\n")
        self.assertEqual(before, self.fingerprint())
        for target in (self.root, self.root.parent, self.root / "pkg/prism_ecs/src"):
            with self.subTest(target=target), self.assertRaises(gate.GateError):
                gate.source_fingerprint(target)

    def test_source_symlink_outside_workspace_is_rejected_without_reading_target(self):
        with tempfile.TemporaryDirectory(prefix="ecs-external-source-") as directory:
            external = Path(directory) / "private.rs"
            external.write_text("SYNTHETIC-SECRET")
            (self.root / "pkg/prism_ecs/src/external.rs").symlink_to(external)
            original_open = Path.open

            def guarded_open(path, *args, **kwargs):
                self.assertNotEqual(path.resolve(), external)
                return original_open(path, *args, **kwargs)

            with patch.object(Path, "open", guarded_open), self.assertRaisesRegex(gate.GateError, "escapes"):
                self.fingerprint()

    def test_internal_directory_link_is_bound_and_external_directory_link_rejected(self):
        link = self.root / "local-source-alias"
        link.symlink_to("pkg/prism_ecs/src", target_is_directory=True)
        before = self.fingerprint()
        self.assertEqual(before, self.fingerprint())
        self.write("pkg/prism_ecs/src/archetype.rs", "// linked content changed\n")
        self.assertNotEqual(before["workspace_content"], self.fingerprint()["workspace_content"])
        link.unlink()
        link.symlink_to("pkg/prism_tasks/src", target_is_directory=True)
        self.assertNotEqual(before["workspace_content"], self.fingerprint()["workspace_content"])
        link.unlink()
        with tempfile.TemporaryDirectory(prefix="ecs-external-directory-") as directory:
            link.symlink_to(directory, target_is_directory=True)
            with self.assertRaisesRegex(gate.GateError, "escapes"):
                self.fingerprint()

    def test_source_alias_cannot_read_credentials_or_generated_inputs(self):
        link = self.root / "pkg/prism_ecs/src/aliased.rs"
        for name in (".aws/private.rs", ".cargo/credentials.toml", "target/generated.rs"):
            private = self.write(name, "SYNTHETIC-SECRET")
            link.symlink_to(private)
            original_open = Path.open

            def guarded_open(path, *args, **kwargs):
                self.assertNotEqual(path.resolve(), private)
                return original_open(path, *args, **kwargs)

            with self.subTest(name=name), patch.object(Path, "open", guarded_open), \
                    self.assertRaisesRegex(gate.GateError, "escapes"):
                self.fingerprint()
            link.unlink()

    def test_portable_dirty_to_dirty_core_drift_never_publishes(self):
        def producer(*args, **kwargs):
            self.write("pkg/prism_ecs/src/archetype.rs", "// changed during producer\n")
            return subprocess.CompletedProcess(args[0], 0, stdout=portable_protocol())

        with patch.object(gate.subprocess, "run", side_effect=producer) as runner:
            result = gate.main(["portable-measure", "--target-dir", str(self.target),
                                "--output", str(self.output)])
        self.assertEqual(result, 2)
        self.assertEqual(runner.call_count, 1)
        self.assertFalse(self.output.exists())

    def test_portable_legal_generated_files_and_measurement_output_do_not_drift(self):
        self.dirty = False
        before = self.fingerprint()

        def producer(*args, **kwargs):
            self.write("target/debug/build/generated.rs", "// generated\n")
            self.write("perf-results/producer-log.json", "{}\n")
            return subprocess.CompletedProcess(args[0], 0, stdout=portable_protocol())

        with patch.object(gate.subprocess, "run", side_effect=producer):
            result = gate.main(["portable-measure", "--target-dir", str(self.target),
                                "--output", str(self.output)])
        self.assertEqual(result, 0)
        self.assertTrue(self.output.is_file())
        self.assertEqual(before, self.fingerprint())
        self.assertEqual(gate.load_portable(self.output)["source"], before)

    def test_every_controlled_and_diagnostic_process_end_rejects_core_content_drift(self):
        for controlled in (True, False):
            for failed_index in range(gate.PROCESS_RUNS):
                # Controlled starts clean; diagnostic demonstrates dirty->dirty.
                self.dirty = not controlled
                self.write("pkg/prism_ecs/src/archetype.rs", self.inputs["pkg/prism_ecs/src/archetype.rs"])
                children = []
                for index in range(gate.PROCESS_RUNS):
                    child = MagicMock()
                    child.__enter__.return_value = child
                    child.pid, child.returncode = 3000 + index, 0

                    def communicate(index=index):
                        if index == failed_index:
                            self.write("pkg/prism_ecs/src/archetype.rs", "// drift during process\n")
                        return protocol(), None

                    child.communicate.side_effect = communicate
                    children.append(child)
                with patch.object(gate, "pin_cpu_set"), \
                        patch.object(gate, "machine_fingerprint", return_value=machine_fixture()), \
                        patch.object(gate, "build_fingerprint", return_value=build_fixture()), \
                        patch.object(gate.subprocess, "Popen", side_effect=children) as runner:
                    arguments = ["measure" if controlled else "diagnostic-measure", "--machine-id", "synthetic",
                                 "--target-dir", str(self.target), "--output", str(self.output)]
                    if controlled:
                        arguments.extend(["--controlled-machine", "--cpu-set", "1-4"])
                    with self.subTest(controlled=controlled, failed_index=failed_index):
                        self.assertEqual(gate.main(arguments), 2)
                        self.assertEqual(runner.call_count, failed_index + 1)
                        self.assertFalse(self.output.exists())


class ProcessSamplingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ecs-process-sampling-")
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.output = self.directory / "measurement.json"
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.pin = self.stack.enter_context(patch.object(gate, "pin_cpu_set"))
        self.machine = self.stack.enter_context(patch.object(gate, "machine_fingerprint", return_value=machine_fixture()))
        self.build = self.stack.enter_context(patch.object(gate, "build_fingerprint", return_value=build_fixture()))
        self.source = self.stack.enter_context(patch.object(gate, "source_fingerprint", return_value=source_fixture()))
        self.stack.enter_context(patch("sys.stdout", new_callable=io.StringIO))
        self.stack.enter_context(patch("sys.stderr", new_callable=io.StringIO))
        output = protocol()
        self.children = []
        for index in range(gate.PROCESS_RUNS):
            child = MagicMock()
            child.__enter__.return_value = child
            child.communicate.return_value = (output, None)
            child.pid, child.returncode = 2000 + index, 0
            self.children.append(child)
        self.popen = self.stack.enter_context(patch.object(gate.subprocess, "Popen", side_effect=self.children))

    def invoke(self, diagnostic=False, *extra):
        args = ["diagnostic-measure" if diagnostic else "measure", "--machine-id", "synthetic",
                "--target-dir", str(self.directory), "--output", str(self.output)]
        if not diagnostic:
            args.extend(["--controlled-machine", "--cpu-set", "1-4"])
        return gate.main([*args, *extra])

    def test_exactly_five_serial_processes_with_separate_raw_samples(self):
        self.assertEqual(self.invoke(), 0)
        data = gate.load(self.output)
        self.assertNotIn("metrics", data)
        self.assertEqual(self.popen.call_count, gate.PROCESS_RUNS)
        self.assertEqual([r["launcher_pid"] for r in data["runs"]], list(range(2000, 2005)))
        for index, run in enumerate(data["runs"]):
            self.assertEqual(run["run_index"], index)
            self.assertEqual(run["metrics"]["spawn_batch"]["samples_ns"], list(range(100, 201)))
            self.children[index].communicate.assert_called_once_with()
            self.children[index].__exit__.assert_called_once()
        for call in self.popen.call_args_list:
            command = call.args[0]
            self.assertEqual(command, data["command"])
            self.assertEqual(command[:4], ["cargo", "test", "--locked", "--release"])
            self.assertEqual(command[-5:], ["--", "--exact", "--ignored", "--nocapture", "--test-threads=1"])
        self.assertEqual(self.machine.call_count, gate.PROCESS_RUNS + 1)
        self.assertEqual(self.build.call_count, gate.PROCESS_RUNS + 1)
        self.assertEqual(self.source.call_count, 2 * gate.PROCESS_RUNS + 1)

    def test_processes_are_communicated_and_reaped_before_next_launch(self):
        previous = None
        index = 0

        def launch(*args, **kwargs):
            nonlocal previous, index
            if previous is not None:
                previous.communicate.assert_called_once_with()
                previous.__exit__.assert_called_once()
            previous = self.children[index]
            index += 1
            return previous

        self.popen.side_effect = launch
        self.assertEqual(self.invoke(), 0)
        self.assertEqual(index, gate.PROCESS_RUNS)

    def test_existing_output_is_never_overwritten_or_resampled(self):
        self.output.write_text("preserve existing result")
        self.assertEqual(self.invoke(), 2)
        self.popen.assert_not_called()
        self.assertEqual(self.output.read_text(), "preserve existing result")

    def test_real_synthetic_child_processes_not_a_hardware_benchmark(self):
        # Exercise the actual pipe/context/wait path with small Python producers;
        # no Cargo, compilation, ECS timings or hardware claims are involved.
        launches = []

        def launch(command, **kwargs):
            launches.append(command)
            child_source = (
                "import json\n"
                f"print({gate.PRODUCER_PREFIX!r} + json.dumps({gate.producer_config()!r}))\n"
                f"for metric, units in {gate.METRICS!r}.items():\n"
                f" for sample in range({gate.SAMPLES}):\n"
                f"  print({gate.PREFIX!r} + json.dumps(dict(metric=metric, units=units, sample=sample, ns={100 + len(launches)})))\n"
            )
            return REAL_POPEN([sys.executable, "-c", child_source], **kwargs)

        self.popen.side_effect = launch
        self.assertEqual(self.invoke(), 0)
        data = gate.load(self.output)
        self.assertEqual(len(launches), gate.PROCESS_RUNS)
        self.assertEqual(len({r["launcher_pid"] for r in data["runs"]}), gate.PROCESS_RUNS)
        self.assertEqual([r["metrics"]["spawn_batch"]["samples_ns"][0] for r in data["runs"]], [101, 102, 103, 104, 105])

    def test_failed_process_even_after_complete_output_aborts_without_retry(self):
        for failed_index in [0, 2, gate.PROCESS_RUNS - 1]:
            self.popen.reset_mock()
            for child in self.children:
                child.returncode = 0
            self.children[failed_index].returncode = 101
            self.popen.side_effect = self.children
            with self.subTest(index=failed_index):
                self.assertEqual(self.invoke(), 2)
                self.assertEqual(self.popen.call_count, failed_index + 1)
                self.assertEqual(list(self.directory.iterdir()), [])

    def test_malformed_or_incomplete_process_aborts_without_publication(self):
        outputs = [protocol().rsplit("\n", 1)[0], protocol() + "\n" + protocol().splitlines()[0],
                   gate.PREFIX + "{not-json}", "test passed but no samples",
                   protocol().split("\n", 1)[1],
                   protocol().replace('"warmups": 5', '"warmups": 4')]
        for output in outputs:
            self.popen.reset_mock()
            self.popen.side_effect = self.children
            self.children[2].communicate.return_value = (output, None)
            with self.subTest(output=output[:60]):
                self.assertEqual(self.invoke(), 2)
                self.assertEqual(self.popen.call_count, 3)
                self.assertEqual(list(self.directory.iterdir()), [])

    def test_mid_run_launch_failure_never_publishes(self):
        self.popen.side_effect = [self.children[0], OSError("launch failed")]
        self.assertEqual(self.invoke(), 2)
        self.assertEqual(self.popen.call_count, 2)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_each_process_boundary_rejects_runner_build_source_drift(self):
        for mock, changed in [(self.machine, {"id": "different"}), (self.build, {"rustc": "different"}),
                              (self.source, {"revision": "changed", "dirty": False}),
                              (self.source, {"revision": "test", "dirty": True})]:
            self.popen.reset_mock()
            self.popen.side_effect = self.children
            # Source is checked both before and after each process; other
            # fingerprints are checked after each process.
            mock.side_effect = ([mock.return_value] * (4 if mock is self.source else 2)
                                + [changed])
            with self.subTest(changed=changed):
                self.assertEqual(self.invoke(), 2)
                self.assertEqual(self.popen.call_count, 2)
                self.assertFalse(self.output.exists())
            mock.side_effect = None

    def test_collector_or_benchmark_change_between_processes_rejects(self):
        for field in ["benchmark_sha256", "collector_sha256"]:
            original = gate.controlled_contract()
            changed = dict(original, **{field: "modified"})
            self.popen.reset_mock()
            self.popen.side_effect = self.children
            with self.subTest(field=field), patch.object(gate, "controlled_contract", side_effect=[original, original, changed]):
                self.assertEqual(self.invoke(), 2)
                self.assertEqual(self.popen.call_count, 2)
                self.assertFalse(self.output.exists())

    def test_source_content_drift_before_next_process_prevents_launch(self):
        original = source_fixture()
        changed = deepcopy(original)
        changed["workspace_content"]["sha256"] = "d" * 64
        self.source.side_effect = [original, original, original, changed]
        self.assertEqual(self.invoke(), 2)
        self.assertEqual(self.popen.call_count, 1)
        self.assertFalse(self.output.exists())

    def test_policy_change_between_processes_rejects(self):
        changed = policy()
        changed["percentiles"]["p50"]["max_regression_percent"] = 11
        with patch.object(gate, "load_policy", side_effect=[policy(), policy(), changed]):
            self.assertEqual(self.invoke(), 2)
        self.assertEqual(self.popen.call_count, 2)
        self.assertFalse(self.output.exists())

    def test_invalid_policy_is_rejected_before_any_process_or_affinity_change(self):
        invalid = policy()
        invalid["sampling"]["process_runs"] = 1
        path = self.directory / "invalid-policy.json"
        gate.write_json(path, invalid)
        self.assertEqual(self.invoke(False, "--policy", str(path)), 2)
        self.popen.assert_not_called()
        self.pin.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_incomplete_machine_build_source_are_rejected_before_launch(self):
        for mock, value in ((self.machine, {"managed_id": "same"}),
                            (self.build, {"rustc": "same"}), (self.source, {"dirty": False})):
            original = mock.return_value
            mock.return_value = value
            with self.subTest(value=value):
                self.assertEqual(self.invoke(), 2)
                self.popen.assert_not_called()
                self.assertFalse(self.output.exists())
            mock.return_value = original

    def test_dirty_controlled_checkout_never_launches(self):
        self.source.return_value = source_fixture(dirty=True)
        self.assertEqual(self.invoke(), 2)
        self.popen.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_diagnostic_also_repeats_but_cannot_gain_acceptance(self):
        self.source.return_value = source_fixture(dirty=True)
        self.assertEqual(self.invoke(True), 0)
        data = gate.load(self.output)
        self.assertEqual(len(data["runs"]), gate.PROCESS_RUNS)
        self.assertFalse(data["acceptance_eligible"])
        self.pin.assert_not_called()
        with self.assertRaises(gate.GateError):
            gate.record_baseline(data, self.directory / "baseline.json")


class ProtocolTests(unittest.TestCase):
    def test_every_dirty_producer_parameter_is_required_and_type_exact(self):
        _, samples = protocol().split("\n", 1)
        for field in PRODUCER_DECLARATION:
            if not field.startswith(("dirty_", "column_")):
                continue
            value = PRODUCER_DECLARATION[field]
            for replacement in [None, True, float(value), value + 1, str(value), "missing"]:
                header = dict(PRODUCER_DECLARATION)
                if replacement == "missing":
                    del header[field]
                else:
                    header[field] = replacement
                with self.subTest(field=field, replacement=replacement), self.assertRaises(gate.GateError):
                    gate.parse_samples(gate.PRODUCER_PREFIX + json.dumps(header) + "\n" + samples)
        historical = dict(PRODUCER_DECLARATION, dirty_queries_per_sample=1,
                          dirty_writes_per_window=10000)
        with self.assertRaisesRegex(gate.GateError, "producer sampling contract mismatch"):
            gate.parse_samples(gate.PRODUCER_PREFIX + json.dumps(historical) + "\n" + samples)

    def test_gap_metric_cannot_be_omitted_or_replaced_by_forward_samples(self):
        lines = protocol().splitlines()
        forward_only = [line for line in lines if '"dirty_gap_fallback"' not in line]
        for output in ["\n".join(forward_only),
                       protocol().replace('"dirty_gap_fallback"', '"dirty_scattered"')]:
            with self.subTest(output_length=len(output)), self.assertRaises(gate.GateError):
                gate.parse_samples(output)
        for metric, old, new in [("dirty_clustered", 2, 1), ("dirty_scattered", 2, 10000),
                                 ("dirty_gap_fallback", 1, 2)]:
            bad = [line.replace(f'"units": {old}', f'"units": {new}')
                   if f'"{metric}"' in line else line for line in lines]
            with self.subTest(metric=metric), self.assertRaises(gate.GateError):
                gate.parse_samples("\n".join(bad))

    def test_saved_json_and_wire_reject_duplicates_and_all_nonfinite_forms(self):
        with tempfile.TemporaryDirectory(prefix="ecs-json-validation-") as directory:
            path = Path(directory) / "invalid.json"
            loaders = [gate.load, gate.load_portable, gate.load_policy]
            for value in ["NaN", "Infinity", "-Infinity", "1e999", "-1e999"]:
                for loader in loaders:
                    path.write_text('{"nested": {"number": ' + value + '}}')
                    with self.subTest(loader=loader.__name__, number=value), self.assertRaisesRegex(
                            gate.GateError, "non-finite JSON number"):
                        loader(path)
                with self.subTest(wire=value), self.assertRaisesRegex(gate.GateError, "non-finite"):
                    gate.protocol_record('WIRE {"value": ' + value + '}', "WIRE ", ("value",))
            path.write_text('{"nested": {"duplicate": 1, "duplicate": 2}}')
            for loader in loaders:
                with self.subTest(loader=loader.__name__), self.assertRaisesRegex(gate.GateError, "duplicate JSON"):
                    loader(path)

    def test_portable_changed_workload_cannot_be_rebased_or_hidden_on_wire(self):
        for index in range(len(PORTABLE_PRODUCER_POINTS)):
            for kind in ("portable-measurement", "portable-baseline"):
                data = portable_fixture(kind)
                data["complexity"][index]["changed_units"] += 1
                with self.subTest(index=index, kind=kind), self.assertRaisesRegex(
                        gate.GateError, "changed workload differs"):
                    gate.validate_portable(data, kind)
        wire = portable_protocol().replace('"changed_units": 4096', '"changed_units": 0')
        with self.assertRaisesRegex(gate.GateError, "changed workload differs"):
            gate.parse_portable_samples(wire)

    def test_v2_parser_requires_all_samples(self):
        parsed = gate.parse_samples("running 1 test\n" + protocol())
        self.assertEqual(parsed["spawn_batch"]["samples_ns"][-1], 200)
        with self.assertRaises(gate.GateError):
            gate.parse_samples(protocol().rsplit("\n", 1)[0])

    def test_v2_parser_rejects_unknown_duplicate_and_corrupt_records(self):
        records = protocol().splitlines()
        unknown = records[1].replace('"metric": "spawn_batch"', '"metric": "unknown"')
        with self.assertRaises(gate.GateError):
            gate.parse_samples("\n".join([records[0], unknown, *records[2:]]))
        with self.assertRaisesRegex(gate.GateError, "duplicate sample"):
            gate.parse_samples("\n".join([*records, records[1]]))
        corrupt = records[1].replace('"ns": 100', '"ns": 0')
        with self.assertRaises(gate.GateError):
            gate.parse_samples("\n".join([records[0], corrupt, *records[2:]]))

    def test_producer_declaration_is_required_exact_and_unique(self):
        header, samples = protocol().split("\n", 1)
        invalid = [samples, header + "\n" + protocol(), samples + "\n" + header,
                   header.replace("CONTRACT_V1", "CONTRACT_V2") + "\n" + samples]
        for field, values in {"samples": [9, 100, 102, True, 101.0],
                              "warmups": [0, 4, 6, True, 5.0],
                              "protocol": ["PRISM_ECS_PERF_V1", None]}.items():
            for value in values:
                declaration = dict(gate.producer_config(), **{field: value})
                invalid.append(gate.PRODUCER_PREFIX + json.dumps(declaration) + "\n" + samples)
        for declaration in [{}, dict(gate.producer_config(), extra=1), None, []]:
            invalid.append(gate.PRODUCER_PREFIX + json.dumps(declaration) + "\n" + samples)
        for index, output in enumerate(invalid):
            with self.subTest(case=index), self.assertRaises(gate.GateError):
                gate.parse_samples(output)

    def test_protocol_records_reject_extra_duplicate_and_unhashable_fields(self):
        header, samples = protocol().split("\n", 1)
        first, rest = samples.split("\n", 1)
        record = json.loads(first.split(gate.PREFIX)[1])
        for bad in [None, [], dict(record, metric=[]), dict(record, metric={}),
                    dict(record, extra=1), dict(record, ns=True)]:
            with self.subTest(record=bad), self.assertRaises(gate.GateError):
                gate.parse_samples(header + "\n" + gate.PREFIX + json.dumps(bad) + "\n" + rest)
        duplicate = first[:-1] + ', "ns": 100}'
        with self.assertRaisesRegex(gate.GateError, "duplicate JSON field"):
            gate.parse_samples(header + "\n" + duplicate + "\n" + rest)
        with self.assertRaisesRegex(gate.GateError, "unsupported"):
            gate.parse_samples(protocol() + "\nPRISM_ECS_PERF_V3 {}")

    def test_portable_schema_and_kind_fail_closed(self):
        for schema in [True, 1.0, None, 2]:
            data = dict(portable_fixture(), schema=schema)
            with self.subTest(schema=schema), self.assertRaises(gate.GateError):
                gate.validate_portable(data, "portable-measurement")
        for kind in ["unknown", "measurement", None]:
            with self.subTest(kind=kind), self.assertRaises(gate.GateError):
                gate.validate_portable(dict(portable_fixture(), kind=kind), kind)
        for value in [None, True, 0, "false"]:
            with self.subTest(acceptance_eligible=value), self.assertRaisesRegex(gate.GateError, "never controlled"):
                gate.validate_portable(dict(portable_fixture(), acceptance_eligible=value), "portable-measurement")
        with tempfile.TemporaryDirectory(prefix="ecs-portable-invalid-") as directory:
            path = Path(directory) / "invalid.json"
            for data in [None, [], 1, "input"]:
                path.write_text(json.dumps(data))
                with self.subTest(data=data), self.assertRaises(gate.GateError):
                    gate.load_portable(path)

    def test_portable_contract_and_points_reject_type_confusion(self):
        for value in [9.0, True]:
            data = portable_fixture()
            data["contract"]["samples"] = value
            data["contract_sha256"] = gate.digest(data["contract"])
            with self.subTest(samples=value), self.assertRaises(gate.GateError):
                gate.validate_portable(data, "portable-measurement")
        for field, value in [("metric", []), ("metric", {}), ("world_units", []),
                             ("world_units", True), ("value", True), ("extra", 1)]:
            data = portable_fixture()
            data["complexity"][0][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(gate.GateError):
                gate.validate_portable(data, "portable-measurement")

    def test_portable_protocol_rejects_malformed_records_and_versions(self):
        for prefix, record in [
            (gate.PORTABLE_COMPLEXITY_PREFIX, {"metric": [], "world_units": 256, "changed_units": 3, "value": 1}),
            (gate.PORTABLE_TIMING_PREFIX, {"metric": {}, "sample": 0, "ns": 1, "units": 256}),
            (gate.PORTABLE_COMPLEXITY_PREFIX, []),
            (gate.PORTABLE_TIMING_PREFIX, {"metric": "dirty_chunks_256", "sample": 0, "ns": 1, "units": 256, "extra": 1}),
        ]:
            with self.subTest(prefix=prefix, record=record), self.assertRaises(gate.GateError):
                gate.parse_portable_samples(prefix + json.dumps(record))
        for prefix in ["PRISM_ECS_COMPLEXITY_V2 ", "PRISM_ECS_TIMING_V2 "]:
            with self.subTest(prefix=prefix), self.assertRaisesRegex(gate.GateError, "unsupported"):
                gate.parse_portable_samples(prefix + "{}")

    def test_portable_parser_and_baseline_tolerance_are_strict(self):
        measurement = portable_fixture()
        self.assertEqual(
            set(gate.parse_portable_samples(
                "\n".join(
                    gate.PORTABLE_COMPLEXITY_PREFIX + json.dumps(record)
                    for record in measurement["complexity"]
                )
                + "\n"
                + "\n".join(
                    gate.PORTABLE_TIMING_PREFIX + json.dumps({
                        "metric": metric, "sample": index, "ns": values[index],
                        "units": gate.PORTABLE_TIMING_METRICS[metric],
                    })
                    for metric, values in measurement["timing"].items()
                    for index in range(gate.PORTABLE_SAMPLES)
                )
            )["timing"]), set(gate.PORTABLE_TIMING_METRICS))
        baseline_data = portable_fixture("portable-baseline")
        self.assertTrue(gate.compare_portable(baseline_data, measurement)["passed"])
        for tolerance in [-1, True, 1.5, "zero"]:
            invalid = portable_fixture("portable-baseline")
            invalid["complexity"][0]["tolerance_abs"] = tolerance
            with self.subTest(tolerance=tolerance), self.assertRaises(gate.GateError):
                gate.validate_portable(invalid, "portable-baseline")


class PortableProvenanceTests(unittest.TestCase):
    def assert_invalid(self, data):
        kind = data["kind"]
        with self.assertRaises(gate.GateError):
            gate.validate_portable(data, kind)
        if kind == "portable-measurement":
            # Invalid evidence must not reach either create or replacement publication.
            for replace in (False, True):
                with patch.object(gate, "write_json") as publish:
                    with self.assertRaises(gate.GateError):
                        gate.record_portable_baseline(data, "not-written.json", replace=replace)
                    publish.assert_not_called()
        else:
            with self.assertRaises(gate.GateError):
                gate.compare_portable(data, portable_fixture())

    def origin(self, data):
        return data if data["kind"] == "portable-measurement" else data["provenance"]

    def test_measurement_requires_all_origin_fields(self):
        for field in ("source", "command", "created_at"):
            for value in (None, [], {}, True, "", "missing"):
                data = portable_fixture()
                if value == "missing":
                    del data[field]
                else:
                    data[field] = value
                with self.subTest(field=field, value=value):
                    self.assert_invalid(data)

    def test_baseline_requires_complete_provenance_schema(self):
        for value in (None, [], {}, True, ""):
            data = portable_fixture("portable-baseline")
            data["provenance"] = value
            with self.subTest(provenance=value):
                self.assert_invalid(data)
        data = portable_fixture("portable-baseline")
        del data["provenance"]
        self.assert_invalid(data)
        for field in portable_fixture("portable-baseline")["provenance"]:
            for missing in (False, True):
                data = portable_fixture("portable-baseline")
                if missing:
                    del data["provenance"][field]
                else:
                    data["provenance"][field] = None
                with self.subTest(field=field, missing=missing):
                    self.assert_invalid(data)
        data = portable_fixture("portable-baseline")
        data["provenance"]["unrecognized"] = True
        self.assert_invalid(data)

    def test_measurement_and_baseline_share_source_validation(self):
        source = source_fixture()
        invalid = [dict(source, revision="not-a-revision"), dict(source, revision=True),
                   dict(source, dirty=0), dict(source, cargo_lock_sha256="bad"),
                   dict(source, workspace_content=None), dict(source, extra=1)]
        invalid += [{key: value for key, value in source.items() if key != missing}
                    for missing in source]
        for field, value in (("schema", True), ("schema", 2), ("algorithm", "other"),
                             ("files", 0), ("files", True), ("sha256", "bad")):
            invalid.append(dict(source, workspace_content=dict(source["workspace_content"], **{field: value})))
        for kind in ("portable-measurement", "portable-baseline"):
            for value in invalid:
                data = portable_fixture(kind)
                self.origin(data)["source"] = value
                with self.subTest(kind=kind, source=value):
                    self.assert_invalid(data)

    def test_origin_timestamps_require_valid_timezone_aware_datetime(self):
        for kind in ("portable-measurement", "portable-baseline"):
            field = "created_at" if kind == "portable-measurement" else "measurement_created_at"
            for value in (0, True, [], {}, " ", "not-a-date", "2026-02-30T00:00:00+00:00",
                          "2026-10-22", "2026-10-22T10:00:00", "2026-10-22T10:00:00+25:00",
                          "2026-10-22T10:00:00+00:00\x00"):
                data = portable_fixture(kind)
                self.origin(data)[field] = value
                with self.subTest(kind=kind, timestamp=value):
                    self.assert_invalid(data)
            for value in ("2026-10-22T18:00:00+08:00", "2026-10-22T10:00:00Z"):
                data = portable_fixture(kind)
                self.origin(data)[field] = value
                gate.validate_portable(data, kind)

    def test_origin_command_requires_the_portable_workload(self):
        command = portable_fixture()["command"]
        invalid = [None, [], " ".join(command), command[:-1], command + ["--ignored"]]
        for index, value in [(0, "echo"), (1, "build"), (2, "--unlocked"), (3, "--online"),
                             (4, "--debug"), (6, "relative-target"), (6, ""), (6, True),
                             (6, "/target\x00"), (8, "relative/pkg/prism_ecs/Cargo.toml"),
                             (8, "/other/Cargo.toml"), (8, {}), (10, "other-package"),
                             (12, "multi_thread"), (14, "other-test"), (15, "different_workload"),
                             (17, "--skip"), (19, "--test-threads=2")]:
            changed = list(command)
            changed[index] = value
            invalid.append(changed)
        for kind in ("portable-measurement", "portable-baseline"):
            for value in invalid:
                data = portable_fixture(kind)
                self.origin(data)["command"] = value
                with self.subTest(kind=kind, command=value):
                    self.assert_invalid(data)

    def test_provenance_rejects_invalid_identity_and_inconsistent_contract_links(self):
        for field, values in {
            "kind": (True, "portable-measurement", "other"),
            "acceptance_eligible": (True, 0, "false"),
            "measurement_sha256": (True, "bad", "A" * 64, "f" * 63),
            "measurement_contract_sha256": (True, [], "bad", "0" * 64),
            "timing_source_benchmark_sha256": (True, {}, "bad", "0" * 64),
        }.items():
            for value in values:
                data = portable_fixture("portable-baseline")
                data["provenance"][field] = value
                with self.subTest(field=field, value=value):
                    self.assert_invalid(data)

    def test_different_valid_sources_and_paths_remain_comparable(self):
        measurement = portable_fixture()
        with patch.object(gate, "write_json") as publish:
            gate.record_portable_baseline(measurement, "not-written.json")
        base = publish.call_args.args[1]
        self.assertEqual(base["provenance"]["measurement_sha256"], gate.digest(measurement))
        for dirty in (False, True):
            candidate = portable_fixture()
            candidate["source"] = {
                "revision": "d" * 40, "dirty": dirty, "cargo_lock_sha256": "e" * 64,
                "workspace_content": {"schema": 1, "algorithm": "sha256-workspace-source-v1",
                                      "files": 23, "sha256": "f" * 64},
            }
            candidate["created_at"] = "2026-10-23T10:00:00+00:00"
            candidate["command"][6] = "/different/target with spaces"
            candidate["command"][8] = "/different/workspace/pkg/prism_ecs/Cargo.toml"
            with self.subTest(dirty=dirty):
                self.assertTrue(gate.compare_portable(base, candidate)["passed"])
        # SHA-256 Git revisions are also supported by the shared source schema.
        candidate["source"]["revision"] = "d" * 64
        self.assertTrue(gate.compare_portable(base, candidate)["passed"])


class PortableComparisonTests(unittest.TestCase):
    def test_repository_baseline_binds_current_producer_and_zero_tolerances(self):
        data = gate.load_portable(gate.ROOT / "tools/ecs-perf/portable-baseline.json")
        self.assertEqual(data["kind"], "portable-baseline")
        self.assertEqual(data["contract"], gate.portable_contract())
        self.assertEqual(len(data["complexity"]), len(gate.PORTABLE_COMPLEXITY_POINTS))
        self.assertTrue(all(row["tolerance_abs"] == 0 for row in data["complexity"]))
        # Recollection must not silently accept higher work-count budgets.
        self.assertEqual(
            sorted((row["metric"], row["world_units"], row["changed_units"], row["value"])
                   for row in data["complexity"]),
            sorted(PORTABLE_PRODUCER_POINTS),
        )

    def test_stale_portable_source_hashes_reject_even_with_recomputed_checksums(self):
        for kind in ("portable-measurement", "portable-baseline"):
            for field in ("benchmark_sha256", "collector_sha256"):
                data = portable_fixture(kind)
                old_hash = data["contract"][field]
                data["contract"][field] = "0" * 64 if old_hash != "0" * 64 else "1" * 64
                data["contract_sha256"] = gate.digest(data["contract"])
                if kind == "portable-baseline":
                    data["provenance"]["measurement_contract_sha256"] = data["contract_sha256"]
                    data["provenance"]["timing_source_benchmark_sha256"] = data["contract"]["benchmark_sha256"]
                with self.subTest(kind=kind, field=field), self.assertRaisesRegex(
                        gate.GateError, "incompatible portable workload contract"):
                    gate.validate_portable(data, kind)

    def test_each_complexity_point_blocks_regression_independently(self):
        base = portable_fixture("portable-baseline")
        for index, expected in enumerate(base["complexity"]):
            candidate = portable_fixture()
            candidate["complexity"][index]["value"] = expected["value"] + 1
            report = gate.compare_portable(base, candidate)
            with self.subTest(metric=expected["metric"], world=expected["world_units"]):
                self.assertFalse(report["passed"])
                failed = [row for row in report["complexity"] if not row["passed"]]
                self.assertEqual(len(failed), 1)
                self.assertEqual(failed[0]["metric"], expected["metric"])
                self.assertEqual(failed[0]["world_units"], expected["world_units"])
                self.assertEqual(failed[0]["allowed_value"], expected["value"])

    def test_tolerance_is_inclusive_and_timing_never_masks_complexity(self):
        base = portable_fixture("portable-baseline")
        index = next(i for i, row in enumerate(base["complexity"])
                     if row["metric"] == "dirty_candidate_chunk_marks")
        base["complexity"][index]["tolerance_abs"] = 2
        candidate = portable_fixture()
        candidate["complexity"][index]["value"] += 2
        candidate["timing"] = {metric: [gate.MAX_SAMPLE_NS] * gate.PORTABLE_SAMPLES
                               for metric in gate.PORTABLE_TIMING_METRICS}
        self.assertTrue(gate.compare_portable(base, candidate)["passed"])
        candidate["complexity"][index]["value"] += 1
        candidate["timing"] = {metric: [1] * gate.PORTABLE_SAMPLES
                               for metric in gate.PORTABLE_TIMING_METRICS}
        self.assertFalse(gate.compare_portable(base, candidate)["passed"])

    def test_missing_outputs_are_failures_not_cost_improvements(self):
        base = portable_fixture("portable-baseline")
        for index, row in enumerate(base["complexity"]):
            if row["metric"] not in gate.PORTABLE_EXACT_METRICS:
                continue
            for value in [0, row["value"] - 1]:
                candidate = portable_fixture()
                candidate["complexity"][index]["value"] = value
                report = gate.compare_portable(base, candidate)
                with self.subTest(metric=row["metric"], world=row["world_units"], value=value):
                    self.assertFalse(report["passed"])
                    failed = [item for item in report["complexity"] if not item["passed"]]
                    self.assertEqual(len(failed), 1)
                    self.assertEqual(failed[0]["comparison"], "exact")
            invalid = deepcopy(base)
            invalid["complexity"][index]["tolerance_abs"] = 1
            with self.subTest(metric=row["metric"]), self.assertRaisesRegex(gate.GateError, "zero tolerance"):
                gate.validate_portable(invalid, "portable-baseline")

    def test_different_workload_and_missing_or_duplicate_points_are_invalid(self):
        base = portable_fixture("portable-baseline")
        candidate = portable_fixture()
        candidate["complexity"][0]["changed_units"] += 1
        with self.assertRaisesRegex(gate.GateError, "changed workload differs"):
            gate.compare_portable(base, candidate)
        for transform in [lambda points: points[:-1], lambda points: points + [points[0]]]:
            candidate = portable_fixture()
            candidate["complexity"] = transform(candidate["complexity"])
            with self.subTest(points=len(candidate["complexity"])), self.assertRaises(gate.GateError):
                gate.compare_portable(base, candidate)


class PortableCollectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ecs-portable-collection-")
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.output = self.directory / "measurement.json"
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.source_value = source_fixture(dirty=True)
        self.source = self.stack.enter_context(patch.object(
            gate, "source_fingerprint", return_value=self.source_value))
        self.runner = self.stack.enter_context(patch.object(
            gate.subprocess, "run", return_value=subprocess.CompletedProcess(
                ["synthetic-producer"], 0, stdout=portable_protocol())))
        self.stack.enter_context(patch("sys.stdout", new_callable=io.StringIO))
        self.stack.enter_context(patch("sys.stderr", new_callable=io.StringIO))

    def invoke(self, *extra):
        return gate.main(["portable-measure", "--target-dir", str(self.directory),
                          "--output", str(self.output), *extra])

    def test_portable_preserves_counts_and_timing_and_records_baseline_provenance(self):
        self.assertEqual(self.invoke(), 0)
        data = gate.load_portable(self.output)
        self.assertEqual(data["complexity"], portable_fixture()["complexity"])
        self.assertEqual(data["timing"], portable_fixture()["timing"])
        self.assertEqual(data["source"], self.source_value)
        self.assertFalse(data["acceptance_eligible"])
        self.assertEqual(self.runner.call_count, 1)
        command = data["command"]
        for flag in ["--locked", "--offline", "--release", "--exact", "--nocapture", "--test-threads=1"]:
            self.assertIn(flag, command)
        self.assertEqual(command[command.index("--target-dir") + 1], str(self.directory))
        base = self.directory / "baseline.json"
        gate.record_portable_baseline(data, base)
        saved = gate.load_portable(base)
        self.assertTrue(all(row["tolerance_abs"] == 0 for row in saved["complexity"]))
        self.assertEqual(saved["provenance"]["measurement_sha256"], gate.digest(data))
        self.assertEqual(saved["provenance"]["source"], self.source_value)
        self.assertEqual(saved["provenance"]["command"], command)
        self.assertEqual(saved["provenance"]["measurement_created_at"], data["created_at"])
        self.assertFalse(saved["provenance"]["acceptance_eligible"])
        previous = base.read_bytes()
        with self.assertRaises(FileExistsError):
            gate.record_portable_baseline(data, base)
        self.assertEqual(base.read_bytes(), previous)

    def test_portable_source_revision_dirty_and_lockfile_drift_never_publish(self):
        for field, value in [("revision", "other"), ("dirty", False), ("cargo_lock_sha256", "changed"),
                             ("workspace_content", {"sha256": "changed"})]:
            self.source.side_effect = [self.source_value, dict(self.source_value, **{field: value})]
            with self.subTest(field=field):
                self.assertEqual(self.invoke(), 2)
                self.assertFalse(self.output.exists())

    def test_portable_invalid_source_never_launches_or_publishes(self):
        for value in (None, {}, dict(self.source_value, revision="invalid")):
            self.source.return_value = value
            with self.subTest(source=value):
                self.assertEqual(self.invoke(), 2)
                self.assertFalse(self.output.exists())
                self.runner.assert_not_called()

    def test_portable_benchmark_and_collector_drift_never_publish(self):
        original = gate.portable_contract()
        for field in ("benchmark_sha256", "collector_sha256"):
            with patch.object(gate, "portable_contract", side_effect=[
                    original, dict(original, **{field: "changed"})]):
                with self.subTest(field=field):
                    self.assertEqual(self.invoke(), 2)
                    self.assertFalse(self.output.exists())

    def test_portable_failed_malformed_or_incomplete_producer_never_publishes(self):
        for failure in [OSError("synthetic launch failure"), subprocess.CalledProcessError(1, "synthetic")]:
            self.runner.side_effect = failure
            with self.subTest(failure=failure):
                self.assertEqual(self.invoke(), 2)
                self.assertFalse(self.output.exists())
        self.runner.side_effect = None
        for output in ["", portable_protocol().rsplit("\n", 1)[0], portable_protocol() + "\nPRISM_ECS_TIMING_V2 {}"]:
            self.runner.return_value.stdout = output
            with self.subTest(length=len(output)):
                self.assertEqual(self.invoke(), 2)
                self.assertFalse(self.output.exists())

    def test_portable_preflight_never_launches_for_invalid_inputs_or_existing_outputs(self):
        base = self.directory / "baseline.json"
        report = self.directory / "report.json"
        args = ["portable", "--baseline", str(base), "--target-dir", str(self.directory),
                "--output", str(self.output), "--report", str(report)]
        cases = [None, portable_fixture(), dict(portable_fixture("portable-baseline"), contract={})]
        for data in cases:
            base.write_text(json.dumps(data))
            self.assertEqual(gate.main(args), 2)
            self.assertFalse(self.output.exists())
        gate.write_json(base, portable_fixture("portable-baseline"), replace=True)
        report.write_text("preserve existing report")
        self.assertEqual(gate.main(args), 2)
        self.assertEqual(report.read_text(), "preserve existing report")
        self.output.write_text("preserve existing measurement")
        self.assertEqual(self.invoke(), 2)
        self.assertEqual(self.output.read_text(), "preserve existing measurement")
        self.runner.assert_not_called()

    def test_portable_compares_snapshot_not_changed_baseline_path(self):
        base = self.directory / "baseline.json"
        report = self.directory / "report.json"
        gate.write_json(base, portable_fixture("portable-baseline"))
        changed = portable_fixture()
        changed["complexity"][0]["value"] += 1

        def replace_after_preflight(args):
            replacement = portable_fixture("portable-baseline")
            replacement["complexity"][0]["value"] += 1
            gate.write_json(base, replacement, replace=True)
            gate.write_json(args.output, changed)

        with patch.object(gate, "measure_portable", side_effect=replace_after_preflight):
            code = gate.main(["portable", "--baseline", str(base), "--target-dir", str(self.directory),
                              "--output", str(self.output), "--report", str(report)])
        self.assertEqual(code, 1)
        self.assertFalse(json.loads(report.read_text())["passed"])
        self.runner.assert_not_called()

    def test_portable_invalid_baseline_provenance_never_launches_or_reports(self):
        base = self.directory / "baseline.json"
        report = self.directory / "report.json"
        for field, value in (("source", None), ("command", []), ("measurement_created_at", "invalid"),
                             ("measurement_contract_sha256", "0" * 64),
                             ("timing_source_benchmark_sha256", "0" * 64)):
            data = portable_fixture("portable-baseline")
            data["provenance"][field] = value
            base.write_text(json.dumps(data))
            with self.subTest(field=field):
                self.assertEqual(gate.main([
                    "portable", "--baseline", str(base), "--target-dir", str(self.directory),
                    "--output", str(self.output), "--report", str(report),
                ]), 2)
                self.runner.assert_not_called()
                self.assertFalse(self.output.exists())
                self.assertFalse(report.exists())


class PersistenceAndCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="prism-ecs-perf-test-")
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.base = self.directory / "baseline.json"
        self.candidate = self.directory / "candidate.json"

    def cli(self, *args):
        return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], text=True, capture_output=True,
                              env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), check=False)

    def test_protocol_validation_cli_never_grants_acceptance(self):
        path = self.directory / "producer.txt"
        path.write_text("running 1 test\n" + protocol())
        result = self.cli("validate-controlled-output", "--input", path)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), {
            "kind": "protocol-validation", "acceptance_eligible": False,
            "metrics": len(gate.METRICS), "samples_per_metric": gate.SAMPLES,
        })
        path.write_text(protocol().split("\n", 1)[1])
        result = self.cli("validate-controlled-output", "--input", path)
        self.assertEqual(result.returncode, 2)
        self.assertNotIn("Traceback", result.stderr)

    def test_portable_cli_bad_shapes_return_two_without_traceback(self):
        path = self.directory / "portable.json"
        for data in [None, [], dict(portable_fixture(), kind="unknown")]:
            path.write_text(json.dumps(data))
            result = self.cli("record-portable-baseline", "--measurement", path, "--baseline", self.base)
            with self.subTest(data=data):
                self.assertEqual(result.returncode, 2)
                self.assertNotIn("Traceback", result.stderr)
                self.assertFalse(self.base.exists())

    def test_portable_cli_invalid_origin_cannot_create_or_replace_baseline(self):
        for field, value in (("source", None), ("command", []), ("created_at", "invalid")):
            data = portable_fixture()
            data[field] = value
            self.candidate.write_text(json.dumps(data))
            for replace in (False, True):
                if replace:
                    self.base.write_text("preserve existing baseline")
                args = ["record-portable-baseline", "--measurement", self.candidate, "--baseline", self.base]
                result = self.cli(*args, *(["--replace"] if replace else []))
                with self.subTest(field=field, replace=replace):
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertNotIn("Traceback", result.stderr)
                    if replace:
                        self.assertEqual(self.base.read_text(), "preserve existing baseline")
                    else:
                        self.assertFalse(self.base.exists())
                if replace:
                    self.base.unlink()

    def test_portable_cli_publishes_failed_report_and_returns_one(self):
        gate.write_json(self.base, portable_fixture("portable-baseline"))
        candidate = portable_fixture()
        candidate["complexity"][0]["value"] += 1
        report = self.directory / "report.json"
        with patch.object(gate, "measure_portable",
                          side_effect=lambda args: gate.write_json(args.output, candidate)), \
                patch("sys.stdout", new_callable=io.StringIO):
            code = gate.main(["portable", "--baseline", str(self.base),
                              "--output", str(self.candidate), "--report", str(report),
                              "--target-dir", str(self.directory)])
        self.assertEqual(code, 1)
        self.assertFalse(json.loads(report.read_text())["passed"])
        self.assertEqual(gate.load_portable(self.candidate), candidate)

    def test_baseline_no_clobber_and_cli_policy(self):
        gate.record_baseline(fixture(), self.base)
        saved = self.base.read_bytes()
        with self.assertRaises(FileExistsError):
            gate.record_baseline(fixture(), self.base)
        self.assertEqual(saved, self.base.read_bytes())
        gate.write_json(self.candidate, fixture())
        policy_path = self.directory / "policy.json"
        policy_path.write_text(json.dumps(policy()))
        report = self.directory / "report.json"
        result = self.cli("compare", "--baseline", self.base, "--measurement", self.candidate, "--policy", policy_path, "--report", report)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(report.read_text())["policy_sha256"], gate.digest(policy()))

        before = self.candidate.read_bytes()
        result = self.cli("compare", "--baseline", self.base, "--measurement", self.candidate,
                          "--policy", policy_path, "--report", self.candidate)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(before, self.candidate.read_bytes())
        before = self.base.read_bytes()
        result = self.cli("compare", "--baseline", self.base, "--measurement", self.candidate,
                          "--policy", policy_path, "--report", self.base)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(before, self.base.read_bytes())

    def test_cli_returns_one_for_regression_and_two_for_invalid(self):
        candidate = fixture()
        candidate["runs"][0]["metrics"]["spawn_batch"]["samples_ns"] = [200] * gate.SAMPLES
        gate.write_json(self.candidate, candidate)
        gate.record_baseline(fixture(), self.base)
        policy_path = self.directory / "policy.json"
        policy_path.write_text(json.dumps(policy()))
        result = self.cli("compare", "--baseline", self.base, "--measurement", self.candidate, "--policy", policy_path)
        self.assertEqual(result.returncode, 1, result.stderr)
        result = self.cli("compare", "--baseline", self.base, "--measurement", self.candidate, "--policy", self.directory / "missing.json")
        self.assertEqual(result.returncode, 2)

    def test_no_acknowledgement_does_not_run_cargo(self):
        with patch.object(gate.subprocess, "run") as run, patch.object(gate.subprocess, "Popen") as popen:
            result = gate.main(["measure", "--machine-id", "test", "--cpu-set", "1-4", "--target-dir", str(self.directory), "--output", str(self.candidate)])
        self.assertEqual(result, 2)
        run.assert_not_called()
        popen.assert_not_called()
        result = self.cli("validate-cpu-set", "--cpu-set", "2-5")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "2,3,4,5")

    def test_failed_cargo_does_not_publish_measurement(self):
        with patch.object(gate, "pin_cpu_set", return_value=[1, 2, 3, 4]), \
                patch.object(gate, "machine_fingerprint", return_value=machine_fixture()), \
                patch.object(gate, "build_fingerprint", return_value=build_fixture()), \
                patch.object(gate, "source_fingerprint", return_value=source_fixture()), \
                patch.object(gate.subprocess, "Popen", side_effect=OSError("cannot launch cargo")), \
                patch("sys.stdout", new_callable=io.StringIO), \
                patch("sys.stderr", new_callable=io.StringIO):
            result = gate.main([
                "measure", "--controlled-machine", "--machine-id", "test", "--cpu-set", "1-4",
                "--target-dir", str(self.directory), "--output", str(self.candidate),
            ])
        self.assertEqual(result, 2)
        self.assertFalse(self.candidate.exists())

    def test_workflow_keeps_controlled_gate_manual_and_protected(self):
        workflow = (gate.ROOT / ".github/workflows/ecs-performance-controlled.yml").read_text()
        self.assertIn("workflow_dispatch:", workflow)
        self.assertIn("environment: ecs-performance", workflow)
        self.assertIn("self-hosted, linux, x64, ecs-perf-exclusive", workflow)
        self.assertIn("cancel-in-progress: false", workflow)
        self.assertIn("record-baseline", workflow)
        self.assertIn("--replace", workflow)
        self.assertIn("Collect five independent release-mode process runs", workflow)
        self.assertLess(workflow.index("perf_gate::perf_contract_controlled_protocol_smoke"),
                        workflow.index("Collect five independent release-mode process runs"))
        self.assertLess(workflow.index("validate-controlled-output"),
                        workflow.index("Collect five independent release-mode process runs"))
        self.assertIn("${{ runner.temp }}/ecs-perf-protocol-", workflow)
        self.assertEqual(workflow.count("--policy tools/ecs-perf/controlled-policy.json"), 4)
        self.assertNotIn("--process-runs", workflow)
        self.assertNotIn("pull_request:", workflow)
        self.assertNotIn("continue-on-error", workflow)
        self.assertNotIn("diagnostic-measure", workflow)
        self.assertNotIn("compare-diagnostic", workflow)

    def test_pr_workflow_validates_real_wire_format_and_labels_timings_diagnostic(self):
        workflow = (gate.ROOT / ".github/workflows/ecs-performance.yml").read_text()
        self.assertIn("pull_request:", workflow)
        self.assertIn("merge_group:", workflow)
        self.assertIn("perf_gate::perf_contract_controlled_protocol_smoke", workflow)
        self.assertIn("--exact --nocapture --test-threads=1", workflow)
        self.assertIn("validate-controlled-output", workflow)
        self.assertIn("${{ runner.temp }}/prism-ecs-protocol.txt", workflow)
        self.assertIn("diagnostic percentiles", workflow)
        self.assertNotIn("record-baseline", workflow)
        self.assertNotIn("record-portable-baseline", workflow)
        self.assertNotIn("continue-on-error", workflow)

    def test_cli_incompatible_policy_cannot_replace_an_existing_baseline(self):
        gate.record_baseline(fixture(), self.base)
        before = self.base.read_bytes()
        gate.write_json(self.candidate, fixture())
        changed = policy()
        changed["percentiles"]["p50"]["max_regression_percent"] = 20
        path = self.directory / "changed-policy.json"
        gate.write_json(path, changed)
        result = self.cli("record-baseline", "--replace", "--baseline", self.base,
                          "--measurement", self.candidate, "--policy", path)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("policy mismatch", result.stderr)
        self.assertEqual(self.base.read_bytes(), before)

    def test_cli_cannot_override_process_or_sample_counts(self):
        for option in ["--process-runs", "--samples", "--warmups"]:
            result = self.cli("diagnostic-measure", "--machine-id", "synthetic",
                              "--target-dir", self.directory, "--output", self.candidate, option, "1")
            self.assertEqual(result.returncode, 2)
            self.assertIn("unrecognized arguments", result.stderr)
            self.assertFalse(self.candidate.exists())


class ControlledWorkflowConfigurationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="ecs-workflow-config-")
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name).resolve()
        self.environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
                                ECS_PERF_MACHINE_ID="SYNTHETIC-CONFIG-ONLY",
                                ECS_PERF_CPU_SET="0-3", OPERATION="create-baseline",
                                ECS_PERF_BASELINE_PATH=str(self.directory / "accepted.json"),
                                GITHUB_WORKSPACE=str(self.directory / "checkout"),
                                RUNNER_TEMP=str(self.directory / "runner-temp"),
                                ECS_PERF_TARGET_DIR=str(self.directory / "shared-target"))
        workflow = (gate.ROOT / ".github/workflows/ecs-performance-controlled.yml").read_text()
        step = workflow.split("      - name: Require explicit runner configuration\n", 1)[1]
        self.script = textwrap.dedent(step.split("        run: |\n", 1)[1].split("      - name:", 1)[0])

    def invoke(self, **changes):
        # Execute the actual YAML preflight, not a Python copy of its checks.
        # This step validates configuration only: no Cargo, pinning or measurement.
        return subprocess.run(["bash", "-e", "-o", "pipefail", "-c", self.script],
                              cwd=gate.ROOT, env=dict(self.environment, **changes),
                              text=True, capture_output=True, check=False)

    def test_external_baseline_configuration_and_explicit_operations(self):
        for operation in ("create-baseline", "replace-baseline"):
            result = self.invoke(OPERATION=operation)
            self.assertEqual(result.returncode, 0, result.stderr)
        result = self.invoke(OPERATION="compare")
        self.assertNotEqual(result.returncode, 0)  # No fallback for a missing baseline.
        path = Path(self.environment["ECS_PERF_BASELINE_PATH"])
        path.write_text("existing acceptance input")
        result = self.invoke(OPERATION="compare")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(path.read_text(), "existing acceptance input")
        for operation in ("", "diagnostic", "COMPARE", "compare-or-record"):
            with self.subTest(operation=operation):
                result = self.invoke(OPERATION=operation)
                self.assertEqual(result.returncode, 2)
                self.assertIn("Unknown performance operation", result.stdout)

    def test_baseline_cannot_alias_ephemeral_roots_or_symlinks(self):
        for name in ("GITHUB_WORKSPACE", "RUNNER_TEMP", "ECS_PERF_TARGET_DIR"):
            root = Path(self.environment[name])
            root.mkdir()
            alias = self.directory / (name + "-alias")
            alias.symlink_to(root, target_is_directory=True)
            for path in (root, root / "accepted.json", alias / "accepted.json"):
                with self.subTest(root=name, path=path):
                    result = self.invoke(ECS_PERF_BASELINE_PATH=str(path))
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(f"Baseline must be outside {name}", result.stderr)
                    self.assertFalse((root / "accepted.json").exists())


if __name__ == "__main__":
    unittest.main()
