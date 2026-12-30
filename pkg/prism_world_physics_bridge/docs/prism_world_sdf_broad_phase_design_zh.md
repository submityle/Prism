# SDF Broad Phase（世界 SDF 物理宽相位）

- 版本：v0.1.0（`prism_world_physics_bridge` 0.1.0）
- 适用引擎：Prism workspace（Rust edition 2024，验证工具链 rustc 1.96.0 / clippy 1.96.0）
- 状态：SHIPPED（CPU 网格哈希宽相位、单测/集成测试与墙钟基准均真实通过；尚未接入窄相位内部裁剪与 ECS 自动注册）
- 日期：2026-12-30
- 关联：`docs/prism_world_system_implementation_zh.md` §M7；`pkg/prism_world_physics_bridge/src/sdf/broad_phase.rs`

## 1. 问题与边界

M7 的 SDF 物理链路此前只有 narrow phase：`SdfSphereContactBatch` 每球一次球心距离/梯度查询，缓存层
`SdfContactCache` 负责跨 tick 持久接触、摩擦暖启动与位置修正。当消费方按 resident cell 驱动查询
（例如逐 brick 检查球是否压到该 cell 的 SDF 面）时，代价是 `球数 × cell 数` 的全量笛卡尔积，随 resident
cell 数线性膨胀，且没有任何可复现的候选收缩口径。

本切片交付一个**确定性、有界、可基准**的 CPU broad phase：由调用方喂入 resident cell 的毫米 AABB 与球批，
构建均匀网格哈希，查询每球返回**按稳定顺序排序的候选 cell 列表**，把「每球 × 每 cell」降为
「每球 × 空间哈希候选」。

不在本切片范围内（`PLANNED`）：

- 不把候选直接接进某一 narrow phase 实现内部做 cell 循环裁剪；`src/sdf/contact_cache.rs` 语义零改动。
- 不实现 ECS 自动注册/自动收集 resident cell。
- 不做 GPU、后台线程、并行分桶或 SIMD 版本。
- 不给 `--release` P50/P95/P99 帧预算证据（见 §8 未覆盖项）。

## 2. 公开 API

| 类型 | 用途 |
|---|---|
| `SdfBroadPhaseCell { cell: u32, brick: BrickCoord, min_mm: [i64; 3], max_mm: [i64; 3] }` | 一条 resident cell 身份 + 闭区间毫米 AABB；`cell` 对模块不透明，只回显 |
| `SdfBroadPhaseSphere { sphere: u32, center_mm: [i64; 3], radius_mm: u32, padding_mm: u32 }` | 一次球查询；`sphere` 是调用方 narrow phase 批次里的**原始 ordinal** |
| `SdfBroadPhaseCandidate { sphere, cell, brick }` | 候选对，`Ord` = `(sphere, cell, brick)` |
| `SdfBroadPhaseConfig::new(grid_edge_mm: u32)` | 网格边长，毫米；必须是 2 的幂 |
| `SdfBroadPhaseLimits::new(max_cells, max_grid_cells, max_candidates_per_sphere, max_work, max_temp_bytes)` | 五项显式预算 |
| `SdfBroadPhaseError` | 见 §5 的 fail-closed 枚举 |
| `SdfBroadPhase` | `new(config, limits)` / `update(&[cell])` / `query(&[sphere])` / `cells()` / `grid_cells()` / `candidates()` / `candidates_for(sphere)` / `report()` / `fingerprint()` / `config()` / `limits()` |

主要签名：

```rust
pub fn new(config: SdfBroadPhaseConfig, limits: SdfBroadPhaseLimits) -> Result<Self, SdfBroadPhaseError>;
pub fn update(&mut self, cells: &[SdfBroadPhaseCell]) -> Result<(), SdfBroadPhaseError>;
pub fn query(&mut self, spheres: &[SdfBroadPhaseSphere]) -> Result<&[SdfBroadPhaseCandidate], SdfBroadPhaseError>;
pub fn candidates_for(&self, sphere: u32) -> &[SdfBroadPhaseCandidate]; // 空切片表示该球无候选
pub fn fingerprint(&self) -> u64;
```

`SdfBroadPhaseReport` 记录 `cells / grid_cells / buckets / spheres / probes / scanned / work / candidates`，
其中 `work = probes + scanned` 与 `max_work` 同一口径，可直接用于预算回归。

## 3. 网格、哈希与剔除规则

**网格边长。** 由 `SdfBroadPhaseConfig` 显式给出，单位毫米，必须是 2 的幂（0 与非 2 的幂在构造期
`InvalidConfig`）。2 的幂让网格坐标 = 毫米坐标的算术右移，即 floor 除法：负数正确（`-1 >> 10 == -1`），
不需要除法指令，也不可能溢出。没有「向上取整到 2 的幂」的隐式规则——调用方要么给合法值，要么失败。

**cell 注册（build）。** `update` 先把 cell 按 `(cell, brick)` 规范排序，重复 `cell` id 直接拒绝。对每条 cell，
把它覆盖的每个网格单元 `(low..=high)` 登记一次（`u128` checked 计数，逐轴 X 最快、Z 最慢）。登记表按
`(bucket, cell, grid)` 排序后用前缀和压成 CSR：`starts: Vec<u32>`（长度 `buckets + 1`）与
`entries: Vec<u32>`（cell 下标）。每个桶的区间连续、桶内按 cell 下标升序，因此查询是两段连续内存扫描，
无 HashMap、无指针追逐、无二次分配。

**桶数。** 由 `max_cells` 显式推导：`buckets = (2 × max_cells).checked_next_power_of_two().max(1)`。
翻倍是刻意取舍——每 cell 期望两个桶槽可以让短链更短、同时不引入无界增长；推导本身 checked，溢出即
`InvalidLimits { field: "max_cells" }`。桶函数是纯函数：

```text
h = FNV-1a(x, y, z)             // 每轴 XOR + ×FNV_PRIME + rotate_left(23)
h ^= h >> 33; h *= 0x9E37_79B9_7F4A_7C15; h ^= h >> 32;
bucket = h & (buckets - 1)
```

只依赖坐标位与桶掩码，不依赖进程随机种子、地址或插入顺序。

**查询（query）。** 每球取 `reach = radius_mm + padding_mm`（`u32` checked），盒为
`center ± reach`（`i64` checked），再右移得到网格区间；三轴升序、X 最快地枚举被盒覆盖的每个网格单元，
逐桶扫描 `entries`，用**闭区间 AABB 重叠**精确过滤（`low <= cell.max && cell.min <= high`，纯比较、无算术）。
随后每球按 `(cell, brick)` 排序去重（一条 cell 跨多个网格单元只会出现一次），全局再按
`(sphere, cell, brick)` 排序去重后一次发布。因此同一 cell 不会因跨桶重复出现在候选里。

**padding 契约（重要）。** 窄相位三线性查询读取球心两侧各一个 mip voxel 的 8 个格点，而 cell AABB 是
brick 的几何范围。球心贴近 brick 缝时，括号格点会落在**相邻** brick，仅按半径构造的盒会漏掉它。
调用方必须用 `SdfBroadPhaseSphere::padded(mip_voxel_mm)`。集成测试
`unpadded_query_misses_the_bracket_brick_at_a_seam` 把这一点做成可执行证据：同一球心，不 padding 只得
brick 0，padding 100 mm 得 brick 0 与 1；同时用「只有 brick 0 的 snapshot」证明窄相位确实返回
`Unknown`（即确实读到了 brick 1 的格点）。

## 4. 与 `SdfContactCache::generate` 的接口选择（决策点 1）

`SdfContactCache::generate` 用
`batch.spheres().binary_search_by_key(&body_order(manifold.body_b), |sphere| body_order(sphere.body))`
把 manifold 的刚体反查回**批次内球 ordinal**，再写进 `SdfContactKey.sphere`。因此任何**裁剪球批或改变球顺序**
的方案都会让 key 漂移，破坏跨 tick 的持久接触身份。

据此本切片选择「**每球候选 cell 索引集**」而不是「按候选裁剪的球批」：

1. 候选以原始 `sphere` ordinal 为键（`candidates_for(sphere)`），批次本身原样传给窄相位，ordinal 不变，
   key 逐位不变（本轮不改 `contact_cache.rs` 一行，既有的
   `contact_keys_survive_sphere_descriptor_reordering` 仍然通过）。
2. 唯一可无条件执行的收缩是**整球跳过**：候选集为空 ⇒ 该球的查询盒不与任何 resident cell 相交 ⇒
   全量路径也不会有 contact。集成测试 `culled_spheres_contribute_no_manifolds` 在真实
   snapshot/PhysicsWorld 上证明：全量批次的 manifold 集合与被裁剪后的集合**逐位相等**，且被跳过的球确实
   没有 manifold。
3. cell 级收缩留给未来 narrow phase：届时把 `candidates_for` 的 cell 列表传入，把「逐 cell 距离查询」
   限定在候选集内；由于宽相位只做保守过滤（不漏报），结果仍与全量一致。

## 5. 预算、错误与原子发布

五项预算均在构造/更新/查询的**前置**检查：

| 预算 | 失败点与错误 |
|---|---|
| `max_cells` | build 前 `CellLimitExceeded { required, limit }` |
| `max_grid_cells` | 去重后的占用网格单元数 `GridCellLimitExceeded { required, limit }` |
| `max_candidates_per_sphere` | 单球去重后 `CandidateLimitExceeded { sphere, required, limit }` |
| `max_work` | build 的登记数、query 的 `probe + scan`，`WorkLimitExceeded { required, limit }` |
| `max_temp_bytes` | 构造只需桶表（`2 × (buckets+1) × 4`），更新另需 cell/登记 scratch，`TempBytesExceeded { required, limit }` |

其余 fail-closed 分支：`InvalidConfig { grid_edge_mm }`、`InvalidLimits { max_cells | max_temp_bytes }`、
`DuplicateCellId(u32)`、`InvalidCellBounds(u32)`（任一轴 `min > max`；NaN/inf 在 `i64` 上不可表示，
因此类型层面排除）、`ZeroRadius(u32)`、`SphereBoundsOverflow(u32)`（`radius + padding` 或
`center ± reach` 溢出）、`ArithmeticOverflow`（网格 span 的 `u128` 计数溢出，例如 1 mm 网格上的
`i64::MIN..=i64::MAX` 需要 2^192 条登记）、`AllocationFailed`。

**原子发布。** `update` 全部校验与登记在 staged buffer 完成，最后 `mem::swap` 一次性发布
`cells/starts/entries`；`query` 同理发布候选与 report。任何失败路径都只清 staged buffer，不触碰已发布的
cell、候选与 report——单测 `update_rejects_duplicate_ids_and_inverted_bounds_without_publishing`、
`query_rejects_invalid_spheres_without_publishing`、`coordinate_spans_that_cannot_be_counted_fail_closed`
对 cells / candidates / fingerprint / report 逐项比对。

## 6. 确定性论证

1. **输入顺序无关。** cell 先按 `(cell, brick)` 规范排序再注册；球按调用顺序处理但发布前全局排序。
   单测用原序、逆序、左旋 3 位三种输入得到逐位相同的候选序列与相同 fingerprint。
2. **无哈希表迭代顺序。** 桶函数是纯函数，桶内顺序由 `(bucket, cell, grid)` 排序产生，扫描顺序固定为
   三轴升序 X 最快；没有 `HashMap`/`HashSet`/`RandomState`。
3. **发布序列是全序。** 候选按 `(sphere, cell, brick)` 全序排序后去重，等价输入只有唯一一种输出。
4. **fingerprint 只含语义。** FNV-1a 覆盖 `grid_edge_mm`、`report` 的 cells/grid_cells/spheres/candidates 与
   每条候选的 `sphere/cell/brick(x,y,z,mip)`；不含地址、容量、分配器状态。两套独立实例同输入同 fingerprint。
5. **整数域。** 全部几何是 `i64` 毫米，没有浮点、没有平台相关的舍入顺序；`query` 不分配浮点中间量。

## 7. 测试与基准（真实执行）

验证命令（独立 target，未做 workspace 全量构建）：

```text
CARGO_TARGET_DIR=/private/tmp/prism-t-bp CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 \
  CARGO_BUILD_JOBS=2 cargo test -p prism_world_physics_bridge --offline
cargo fmt -p prism_world_physics_bridge -- --check
cargo clippy -p prism_world_physics_bridge --all-targets --no-deps -- -D warnings
```

结果：75 个测试通过（lib 23 + `sdf_broad_phase` 12 + `sdf_broad_phase_contacts` 2 + `sdf_contact_cache` 10 +
`sdf_rebake` 18 + `sdf_sampling` 10）+ 1 个 doctest 通过，1 个基准 `#[ignore]`。其中本切片新增
`text/unit/sdf_broad_phase.rs` 12 项、`text/integration/sdf_broad_phase_contacts.rs` 2 项、
`text/integration/sdf_broad_phase_bench.rs` 1 项（ignored）。

基准（`cargo test -p prism_world_physics_bridge --offline --test sdf_broad_phase_bench -- --ignored --nocapture`，
**未优化 test profile**，best of 3，真实墙钟，非估计）：

```text
resident cells      : 1600 (20x4x20 bricks, 1024 mm edge)
spheres             : 512
grid edge / buckets : 2048 mm / 8192 (200 occupied)
exhaustive pairs    : 819200
candidate pairs     : 2366
pair reduction      : 346.2x fewer candidates
brute scan          : 17511 us
broad phase build   : 1939 us (update once over 1600 cells)
broad phase query   : 675 us (1200 probes + 6752 scans = 7952 work)
query speedup       : 25.9x over the exhaustive scan
```

两侧使用**同一**闭区间 AABB 谓词，测试断言 `candidates == brute_pairs`（2366），所以这同时是大规模
soundness 检查而非仅计时。build 只在 resident cell 变化时发生；每 tick 只付 query 的约 0.7 ms。
同一机器重复运行波动约 ±5%（前一次为 17997 / 1981 / 700 µs，25.7×），因此只承诺量级与相对关系，
不承诺固定微秒数。

## 8. 未覆盖项

- `--release` / P50/P95/P99 与真实帧预算未测；上面的数字只能作为「同 profile 下相对关系」证据。
- 未接 ECS 自动注册，也未提供 resident cell 收集器；cell AABB 仍由调用方构造。
- 未接 narrow phase 内部 cell 循环裁剪（当前只支持整球跳过）。
- 未做多线程/GPU 分桶；单实例串行。
- 未在超大 resident 集合（>10⁵ cell）上测桶长分布与尾延迟。

## 9. 多维质量评估

| 维度 | 现状 | 依据与取舍 |
|---|---|---|
| 性能 | 部分满足 | 热路径零分配（staged buffer 复用）、无锁、无 panic；同 profile 下 query 约 26× 于全量扫描，候选对 346.2× 收缩。release 与延迟分位数未测，故只算部分。 |
| 效果 | 满足 | 与穷举谓词逐位一致（2366）；端到端 manifold 集合相等；seam padding 反例证明保守性契约必要。 |
| 易用性 | 部分满足 | 全整型、显式预算、`candidates_for` 直取；但调用方必须自己算 cell AABB 与 mip voxel padding，易错点靠文档与测试兜底。 |
| 易维护性 | 满足 | 单文件、单一职责（只做候选过滤）、注释讲 why（2 的幂、双桶、padding、原子发布），无跨 crate 耦合，无 `unsafe`。 |
| 易拓展性 | 满足 | 候选以不透明 `cell` id 回显，可接任意 resident 表；无 ABI 承诺，纯 Rust 类型；后续可换桶函数或加 cell 级裁剪而不改公开签名。 |
| 易迭代性 | 满足 | 新增独立模块 + 独立 `[[test]]` 目标，不改既有 `contact_cache` 语义；本文件即增量文档。 |
| 健壮性 | 满足 | 全部 `Result`，无静默吞错；五类预算 + 非法输入 fail-closed；失败原子回滚有逐字段测试；输入顺序无关且有 fingerprint。 |
| 安全 | 满足 | `#![forbid(unsafe_code)]` 继承自 crate；无新 `unsafe`；全整型 checked 算术；无 `unwrap/expect/panic` 于 src。 |

**关键取舍。** 偏向确定性与可证伪性：用 2 的幂网格换掉任意边长（拒绝非 2 的幂而不是悄悄取整），
用「原始 ordinal 候选集」换掉「裁剪球批」（保住 `SdfContactKey` 稳定），用「双倍桶数」换更短链。
代价是调用方必须显式给 padding 并自己维护 cell AABB，这部分易用性让位给正确性。

**lint 边界。** 本切片新增/改动文件在
`cargo clippy -p prism_world_physics_bridge --all-targets --no-deps -- -D warnings` 下零告警；该 crate
既有文件在 rustc/clippy 1.96 下已有 9 条与本切片无关的告警（`std_instead_of_alloc`、
`collapsible_if`、`redundant_closure_for_method_calls`、`doc_markdown`），不在本切片写集内，未修改。

## 10. 决策点记录

1. **候选集 rather than 裁剪球批**：因为 `SdfContactCache` 用 `binary_search_by_key(body)` 反查 ordinal，
   裁剪会改变 `SdfContactKey.sphere`（见 §4）。
2. **2 的幂网格**：`>> shift` 即 floor 除法，负数语义正确、无除法、无溢出；非 2 的幂显式失败而不是取整。
3. **双倍桶数**：`2 × max_cells` 的 2 次幂，折中链长与内存，且推导 overflow 可拒绝。
4. **闭区间 AABB**：cell 边界共享毫米点时两侧都报，保守不漏报；去重把重复压掉。
5. **`fingerprint` 不覆盖 report 的 probes/scanned**：查询统计随球数变化，若纳入会让「同 cell 集不同球」
   的指纹不同；指纹只承诺「配置 + 已发布候选」。
