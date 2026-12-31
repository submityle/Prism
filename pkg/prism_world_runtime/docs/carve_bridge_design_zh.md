# 仿真侵蚀/沉积 → 地形几何：接线契约

日期：2026-12-31。版本：`prism_world_runtime` v0.1.0（`CARVE_BRIDGE_VERSION = 1`）。适用引擎：Prism 地形/世界仿真栈（`prism_world_terrain` v3 carve、`prism_world_sim` v0 tick）。状态：**SHIPPED**（`prism_world_runtime::carve_bridge`，feature `carve_bridge`，默认关闭）。30 条新测试全绿；默认基线 224 项逐项不变。

地形侧已经有两条现成通路：`river_carve` 把「毫米位置的侵蚀/沉积样本」变成 `HeightEditSampleWrite` 批，`heightfield_edit` 把批变成一次可回滚的事务。仿真侧已经算出每格的侵蚀/沉积质量，但两者之间没有路：`prism_world_sim` 整个 crate 不含任何 `mm`/`height_mm`，`river_carve` 也不认识 `CellCoord`。本片补的就是这一段，且**不改任何一方的算法**（terrain/sim 零改动，纯适配）。

## 1. 边界：谁决定什么

- 仿真侧决定**质量**：`SimulationDelta::voxel_deltas[i].removed_mass`（每格被搬走的质量）、`SedimentTransport::deposits[i].mass`（每格落下的质量）。`y` 是列内层，不是独立格点。
- 适配层决定**换算与映射**：质量 → 毫米（`CarveCellLayout::millimetres_per_mass`）、格点 → lattice index（复刻 terrain 的 round-half-up）、index → owner tile/local index（复刻 `river_carve::axis_owners`）。
- 地形侧决定**几何与事务**：clamp 到 `height_range_mm`、底高一致性、严格升序写入、undo 快照、五份失效清单。
- 本片**不做**真正的重建：清单交出去，tiles/bricks/seams/collision/nav 的重建由宿主既有管线消费（§10）。

```text
TickReport{delta, coupling} ──carves_from_tick──▶ CarveSampleBatch ──prepare_carve_bridge──▶ CarveBridgePlan
                                                                                              │
                                    CarveBridgeCommit{five lists} ◀──apply_carve_bridge────────┘
                                              │
                                              └─▶ 宿主：tiles/bricks/seams/collision/nav 重建（本片外）
```

## 2. 结构

- `CarveCellLayout`：`cell_extent_mm: [i64; 2]`、`cell_origin_mm: [i64; 2]`、`millimetres_per_mass: u32`。cell 中心 = `origin + (cell.x, cell.z) * extent`；`one_to_one()` 是「1 米格、原点 0、每单位质量 1 毫米」的恒等口径。非正边长/原点溢出/零换算一律 `LayoutInvalid`。
- `SurfaceDelta` + `SurfaceDeltaKind`：换算后的中间值，自身校验符号（`Erosion` 必负、`Deposition` 必正，零也拒），与 `CarveSample` 的符号纪律逐条一致，避免「负侵蚀」在下游才炸。
- `CarveSampleBatch`：`samples()`（可直接喂 `CarveRequest`）、`sources()`/`columns()`/`cells()`/`zero_cells()`/`saturated_deltas()` 与 `is_conserved()`。
- `CarveBridgeStats`（19 个计数器）、`CarveBridgeInvalidation`（五份清单）、`CarveBridgePlan`/`Commit`/`Revert`、`CarveBridgeError`（15 变体，手写 `Display` + `core::error::Error` + 三个 `From`）。
- 门控：`feature carve_bridge = ["dep:prism_world_terrain", "dep:prism_world_sim"]`，默认关闭；模块、`pub use`、测试模块三处同门控，未开启时 crate 的公开面与测试数与之前逐字节一致。

## 3. 格点：毫米 ↔ index ↔ owner

`lattice_sample_index(lattice, position_mm)`：`index = (offset * 2 + spacing).div_euclid(2 * spacing)`，`offset = position - origin`。这就是 terrain `river_carve::nearest_index` 的同一个式子（round-half-up，整数运算，负偏移同样成立），所以「与 terrain 内部一致」不是巧合而是同一条公式；测试 `the_cell_to_lattice_mapping_round_trips` 用 `HeightEditLattice::sample_position_mm` 对 4×4 tile × 5×5 局部 index 全量往返复核，任何漂移都会逐点失败。

`lattice_sample_owners(lattice, index)`：每个轴独立算 owner，再取笛卡尔积（x 外层、z 内层）：

| 条件 | 该轴 owner |
|---|---|
| `index == side²`（面边界） | `(side - 1, local = side)` |
| `local == 0 && tile > 0`（tile 低边界） | `(tile, 0)`、`(tile - 1, side)` |
| 其它 | `(tile, local)` |

于是面内边界样本有 2 个 owner、面角样本有 1 个、tile 四角（面内）有 4 个。写入时**每个 owner 各写一条**——与 `river_carve::build_writes` 把 final 高度插进每个 owner 的 `BTreeMap` 完全同构，这是 `a_node_aligned_batch_matches_prepare_carve` 能逐位相等的前提。`axis_owners` 的 slot 顺序是「自身 tile 在前」，测试按此断言（顺序不影响结果，但影响可读性）。

越界（`index` 任一轴不在 `0..=side²`）在 `lattice_sample_owners` 层是 `OutOfLattice { index, face_side }`；`lattice_sample_index` 本身不判界（它只算 index，判界是 owners 的事），这样「落点算得出但越界」可以被上层显式计数而不是提前 panic。

## 4. 合并、分辨率与裁剪

同一 lattice index 的 delta 先合并再加权，合并发生在**毫米空间**而非质量空间：

1. 按 `(x, z)` 列把仿真记录并成净质量（`i64`，saturating）：侵蚀记 `-total_removed`，沉积记 `+total_deposited`。跨层（同列不同 `y`）自然合并。
2. `mm = min(|net| * millimetres_per_mass, i32::MAX)`，饱和时计数 `saturated_deltas`。
3. 位置经 `lattice_sample_index` 落在 lattice index，多条样本在同一 index 上 `i64` 相加（saturating）。
4. `|net| < resolution_mm` → `skipped_below_resolution`，不写（分辨率是显式的粗化旋钮，不是四舍五入）。
5. `base + net` 先 clamp 到 lattice `height_range_mm`（计 `clamped_cells` 与被削掉的 `clamped_mm_total`），再与 base 比较：相等计 `unchanged_cells` 不写。
6. 写入表 `BTreeMap<(TileKey, z, x), i64>` → 天然严格 `(tile, z, x)` 升序，满足 `HeightEditSampleWrite` 批的前向游标要求，无需排序步骤。

顺序无关性来自两层：合并用加法（`i64` + saturating，交换律成立），写入用有序 map。`fingerprint()` 因此只折已排序的内容，`merged_deltas_are_order_independent` 断言两个排列的 stats/fingerprint/清单逐位相等，落盘净值也相同。

## 5. 一次事务，失败零改动

`prepare_carve_bridge` 的顺序是刻意的：**所有可能拒绝的事都在 store 之前做完**。

1. 样本预算（`max_samples`）；
2. 逐样本 index + 越界策略 + 合并 charge（cells / work / bytes）；
3. 逐 cell 分辨率、owner 解析、base 高度（owner 间不一致 → `BorderSampleMismatch`，永不跳过：那是地形数据坏了，静默跳过会把坏数据写一半）；
4. 逐 write charge（`max_writes`）；
5. 写预算；
6. `store.prepare_sample_writes(writes, edit_limits)` —— terrain 的定价、clamp、undo 与失效清单都在这里，runtime 不重算。

`apply_carve_bridge` 按值消费 plan（与 `apply_carve` 同签名），陈旧 plan → `HeightEditError::StalePlan`；`revert_carve_bridge` 走 store 的 undo 快照。空批次返回 `edit: None` 而**不**报 `EmptyWriteSet`：仿真经常整 tick 没有净位移，那不是错误。

注意 `state_fingerprint()` 折进了 revision，所以 revert 之后指纹**必然**与 apply 前不同；`apply_then_revert_restores_the_exact_preimage` 因此逐格比高度（2×2 块 25 个样本）而不是比指纹。

## 6. 失效清单口径

五份清单（`tiles` / `bricks` / `seams` / `collision_tiles` / `nav_tiles`）**全部**从 `HeightEditPlan::invalidation()` 复制，runtime 只做 `to_vec`，不增不减不重算：

- `tiles`：本次真正写下样本的 tile，按 tile 序。
- `bricks`：`HEIGHT_EDIT_BRICK_SAMPLES = 8` 布局下被触碰的 brick，`(tile, brick)`。
- `seams`：任一 tile 的窗口触及该 tile 的某条边（`min.x == 0`、`max.x == side`、`min.y == 0`、`max.y == side`）时，为该边与其邻接边各生成一条 `HeightEditSeamRef { tile, edge, neighbor_tile, neighbor_edge, cross_face, neighbor_in_store, shared_samples, lod }`。所以**跨 seam 的写入必然出现在 seams 里**（`a_border_write_reaches_both_tiles_and_the_seam` 断言 East + West 两条），跨 face 写入 `crosses_faces()` 为真，邻接 tile 未驻留 `has_unloaded_neighbor()` 为真。
- `collision_tiles` / `nav_tiles`：与 `tiles` 同集合（本版本两张网格都按 tile 组织），分开命名是为了将来能分叉。

`CarveBridgeStats` 的 `tiles/bricks/seams/collision_tiles/nav_tiles` 是这五份清单的长度，`the_commit_publishes_all_five_lists` 逐项对照，并断言跨 seam 写入时五份都非空。

## 7. 预算：四维、fail-closed、减一即拒

新维度 `CarveBridgeLimits { max_samples, max_writes, max_work_units, max_bytes }`（`new` 拒 0，`roomy()` 是夹具默认）：

```text
work  = samples + 4·cells + 2·writes
bytes = 512 + 40·samples + 48·cells + 32·writes
```

每次 `charge` 立即检查（work 先于 bytes），所以拒绝点在**第一个**超限项，且此时 store 一次都没被碰过。三个维度分别抓不同的爆炸模式：`samples` 抓「一 tick 几十万个 voxel delta」，`writes` 抓「一条样本跨 4 owner 放大 4 倍」，`work/bytes` 抓合并与写表的规模。terrain 的 `HeightEditLimits`（tiles/samples/work/bytes）仍在最后一道，`the_terrain_edit_limits_refuse_before_any_change` 用 `new(1, 1, 1, 1)` 验证它也能独立拒绝且零改动。

四维各自的「减一即拒 + 等量放行」都单独成测，且每次断言 `store.state_fingerprint()` 不变。

## 8. 确定性

- 输入侧：合并是加法，写入是有序 map，owner 解析是纯函数。
- 输出侧：`fingerprint()` = FNV-1a（basis `0xcbf2_9ce4_8422_2325`、prime `0x0000_0100_0000_01b3`）折 `version`、policy tag、`resolution_mm`、face index、level、spacing、origin、height range、write 数，再逐条折 `(face, level, x, y, z, x, height_mm)`。只含整数、已排序，故与输入顺序无关。
- `two_runs_are_bit_for_bit_identical` 断言两遍的 stats、fingerprint、五份清单、commit revision 与 store 指纹逐位相同——包括**没有**任何 `HashMap` 迭代顺序泄漏进结果（写入表用 `BTreeMap`，owner 用定长数组）。

## 9. 测试与实测

`pkg/prism_world_runtime/text/unit/carve_bridge.rs` 共 30 条（`--features carve_bridge` 下 254 项全绿）：

| 组 | 条数 | 代表断言 |
|---|---|---|
| 映射 | 3 | index↔毫米全量往返；面内边界双 owner；面边界 local `side` |
| 写入 | 4 | 单 tile / 同 tile 两条 / 跨 seam 双写 / 与 `prepare_carve` 逐位相等 |
| 合并 | 3 | 顺序无关；净零不写且计数；分辨率阈值 |
| 越界 | 4 | 越界拒 + `Skip` 计数；缺 tile 拒 + `Skip` 计数 |
| 预算 | 5 | 四维各减一；terrain edit limits |
| 事务 | 3 | 陈旧 plan；apply→revert 逐格还原；空批 no-op |
| 清单/确定性 | 2 | 五份清单长度与内容；两遍逐位相同 |
| 换算 | 4 | 质量→毫米与跨层合并；净零列；tick 预算；符号纪律 |
| 裁剪 | 1 | 超高度范围 clamp 并计数 |

实测（`CARGO_TARGET_DIR=/private/tmp/prism-t-carve`，`CARGO_PROFILE_DEV_DEBUG=0`、`CARGO_INCREMENTAL=0`）：默认 `224 passed`；`--features carve_bridge` `254 passed`（+30，等于新增测试数）；`cargo fmt -p prism_world_runtime -- --check` 干净；clippy 本 crate 仅剩 1 条既有 `too_many_arguments`（`lib.rs:1536`，未加本 feature 时同样存在）。

## 10. 未完成边界

- **不做重建**：清单只是「哪些 tile/brick/seam/collision/nav 脏了」，真正的 brick 重建、碰撞体刷新、导航网格重铺由宿主管线消费，本片不写。
- **不做 LOD 选择**：跨 LOD 写入在 terrain 侧有 `CARVE_CROSS_LOD_MAX_DELTA` 等纪律，本片只搬 `tile/level` 原样；跨 LOD seam 的降采样仍待专门切片。
- **不接 tick 循环**：`carves_from_tick` 是纯函数，何时调用、是否节流、失败重试策略属编排层（`nav_stream_bridge`/`world_frame_streaming` 的类似问题各自由其适配层解决）。
- **换算口径是调用方声明**：`millimetres_per_mass` 没有物理默认值（仿真质量单位与地形毫米之间没有 crate 级约定），必须由宿主显式给出；`one_to_one()` 只是夹具口径，不是推荐值。
- **`Skip` 不保证几何一致**：跳过越界/缺 tile 的样本意味着该 tick 的地形与仿真不完全一致，这是显式选择（计数会暴露规模），不是 silent fallback。

## 11. 多维质量评估（§12）

| 维度 | 取舍 | 证据 / 未覆盖项 |
|---|---|---|
| 性能 | 一次批处理、三次线性扫描（samples → cells → writes），写入表 `BTreeMap` 一次插入即有序，无二次排序；无 `unsafe`、无 panic 路径（全部 `Result`） | 定价公式把 work/bytes 显式折算成整数，拒绝发生在分配之前；未做基准测试（本片是冷路径，一 tick 一次） |
| 效果 | 与 `river_carve` 逐位一致：同批 node-aligned 样本的 store 指纹与五份清单相等 | `a_node_aligned_batch_matches_prepare_carve`；未覆盖跨 LOD 与 reach（`CarveReach`）路径 |
| 易用性 | `carves_from_tick` 一行拿到 `&[CarveSample]`；`rejecting()`/`skipping()`/`roomy()` 三个默认值覆盖常见口径；`CarveBridgeStats` 19 个计数器自带 `is_conserved()` | 30 条测试即用法示例；无 doctest（crate 未启用 doctest 约定） |
| 易维护性 | 适配层单一职责：换算 + 映射 + 事务，算法一行不抄；`axis_owners` 是唯一与 terrain 重叠的逻辑，用对照测试钉住而不是靠注释 | 与 `river_carve::axis_owners` 存在**有意**重复（terrain 侧是私有函数，不可复用）；若将来 terrain 公开它，本片可直接改为调用 |
| 易拓展性 | 新 feature 默认关闭、三处同门控；`CarveCellLayout` 让任一 cell 尺寸/换算可插；`CarveBridgePolicy` 是唯一的分支轴 | 未来若 sim 输出「每格毫米增量」，只需换 `carves_from_tick` 的入口，映射与事务层不动 |
| 易迭代性 | version 文档只追加；本片未改 terrain/sim，故无迁移成本；`CARVE_BRIDGE_VERSION` 与 `HEIGHT_EDIT_VERSION`/`RIVER_CARVE_VERSION` 解耦 | 若 terrain carve 版本升级，`axis_owners` 的复刻需同步（对照测试会失败，不会静默错） |
| 健壮性 | 四维预算 fail-closed + terrain 五维；所有拒绝都在 store 之前；`Skip` 显式计数；owner 底高不一致硬失败 | 失败零改动由 8 条测试钉（四维预算、edit limits、陈旧 plan、越界、缺 tile） |
| 安全 | 无 `unsafe`（crate `#![forbid(unsafe_code)]`）、无 panic、`i64` 全程 saturating、`usize`→`u32` 转换全部 `try_from` | 尺寸溢出走 `SizeOverflow`；越界坐标走 `OutOfLattice`/`CoordinateOverflow` |
