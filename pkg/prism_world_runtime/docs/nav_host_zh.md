# 导航宿主：跨 tile 的移动请求怎么被运行时服务

日期：2026-12-31。状态：**SHIPPED**（`prism_world_runtime::nav_host`，feature `nav_host`，默认关闭；13 条新测试全绿）。

上游 `prism_world_terrain` 的 `nav` 已经给出单 tile 的 `NavGrid` 与 `path_on_grid`（见 `pkg/prism_world_terrain/docs/nav_design_zh.md`，状态已落地）。缺的是运行时这一侧：一次移动请求的起点与终点可能落在不同 `TileKey`，而一个 `NavGrid` 只覆盖一个 tile。本页记录 `prism_world_runtime::nav_host` 如何把这件事做完，以及它为什么这么切。

## 1. 范围与三条不变量

本模块只做「把已有网格组织成跨 tile 的答案」，不做装载、不做阶段推进、不做线程。三个不变量是所有设计的约束：

1. **驻留借用**：宿主不持有 terrain、不持有 IO、不装载任何东西。网格由上层装好后 `install`，查询期间以 `&'a NavGrid` 借用（`QuerySession<'a>`），所以一次 `query` 内网格不会被替换。
2. **先规划后提交**：`query` 分成 `plan`（只在 `&NavGrid` 上读、只累加 session 内的局部计数）与 `apply`（唯一写者）。预算拒绝全部发生在 `apply` 之前，因此「拒绝后宿主状态零改动」是构造性的，而不是靠回滚；测试直接断言 `state()` 前后逐字段相等。
3. **确定性**：没有 `HashMap` 迭代序、没有时间戳、没有线程。所有容器是 `BTreeMap`/`BTreeSet`，平局规则写死（§6），两遍同脚本的答案与状态逐字段相等。

## 2. 结构

| 文件 | 行数 | 职责 |
| --- | --- | --- |
| `pkg/prism_world_runtime/src/nav_host.rs` | 2391 | 宿主与配置、五维预算 + 段数维、答案/统计/状态、单点与多路点查询与提交、需求表 |
| `pkg/prism_world_runtime/src/nav_host/seam.rs` | 317 | 缝推导：边界样本配对、落差判据、缝代价（另导出判据比较与取整工具供重采样缝复用） |
| `pkg/prism_world_runtime/src/nav_host/route.rs` | 240 | 高层图搜索（Dijkstra over `(tile, component)`）与回溯 |
| `pkg/prism_world_runtime/src/nav_host/contract.rs` | 313 | 跨 LOD / spacing 的重采样契约：声明、核对、比例解析 |
| `pkg/prism_world_runtime/src/nav_host/resample.rs` | 221 | 保守重采样缝：逐粗索引的细组全可走判定与包络检查 |
| `pkg/prism_world_runtime/src/nav_host/legs.rs` | 692 | 多路点请求/答案、平滑报告、段缓存与段预算 |
| `pkg/prism_world_runtime/src/nav_host/chain.rs` | 124 | 段拼接：端点对齐、同 tile 合并、`segments == tiles == crossings + 1` |
| `pkg/prism_world_runtime/text/unit/nav_host.rs` | 1140 | 26 条不变量测试（13 既有 + 13 本片） |

数据流：

```text
NavHostRequest ──▶ plan()（只读）
                     ├─ lookup：驻留表 → &NavGrid（命中/未命中计数）
                     ├─ 同 tile：path_on_grid
                     └─ 跨 tile：route::search ──▶ ensure_seam ──┬─ 判据相同：seam::derive_seam
                                                                └─ 判据不同：契约核对 ──▶ resample::derive_resampled_seam
                ──▶ NavHostAnswer ──▶ apply()（唯一写者：计数 + 需求表）

NavHostRouteRequest ──▶ plan_route()（只读）
                     ├─ 折叠路点 → legs ──▶ 段缓存查（命中即复用未平滑路径）
                     ├─ 每段：plan_leg（同上）
                     ├─ 每段：可选 smooth_leg（降级只记数）
                     └─ chain::join（端点对齐 / 同 tile 合并）
                ──▶ NavRouteAnswer ──▶ apply_route()（唯一写者：计数 + 需求表 + 段缓存）
```

`NavHost` 的公开面（新增，未改任何既有 API 语义）：

```text
NavHostConfig::new(max_tiles, max_high_level_nodes, max_expanded_nodes, max_bytes, max_work_units)
NavHost::new(NavHostConfig) -> Result<Self, NavHostError>
NavHost::expect(NavSource) -> Result<NavExpectReceipt, NavHostError>
NavHost::install(NavGrid) -> Result<NavHostInstallReceipt, NavHostError>
NavHost::invalidate(TileKey) -> bool
NavHost::retire(TileKey) -> bool
NavHost::query(&NavHostRequest) -> Result<NavHostAnswer, NavHostError>
NavHost::retry(&NavHostRequest, &[TileKey]) -> Result<NavHostAnswer, NavHostError>
NavHost::grid/source/expectation/resident_bytes/grid_count/demand/demands/pending_demands/stats/state
NavHostRequest::new(NavTileCell, NavTileCell, NavQueryLimits)
NavHostAnswer::{Ready(NavHostPath), NeedsTiles { tiles: Vec<NavTileNeed> }}
NavHostPath::{tiles, segments, crossings, cost, expanded, work_units, nodes, cache_hits, cache_misses, bytes, cell_count}

// 本片新增（只增不改）
NavHostConfig::with_route_legs(usize) -> Self
NavHostConfig::with_leg_cache(max_cached_legs: usize, max_leg_cache_bytes: usize) -> Self
NavHost::query_route(&NavHostRouteRequest) -> Result<NavRouteAnswer, NavHostError>
NavHost::retry_route(&NavHostRouteRequest, &[TileKey]) -> Result<NavRouteAnswer, NavHostError>
NavHost::leg_cache_stats() -> NavLegCacheStats
NavHostRouteRequest::new(NavTileCell, NavTileCell, NavQueryLimits)
NavHostRouteRequest::with_waypoint / with_waypoints / with_smoothing / with_contract / with_contracts
NavRouteAnswer::{Ready(NavRoutePath), NeedsTiles { tiles, legs, pending }}
NavRoutePath::{tiles, segments, crossings, cost, expanded, work_units, nodes, cache_hits, cache_misses,
               bytes, cell_count, legs, smoothing, cached_legs}
NavSmoothingReport::{requested, smoothed, degraded, degraded_budget, degraded_refused, degraded_invariant,
                     probes, work_units, cost_before, cost_after}
NavSeamContract::new(from, from_level, from_spacing_mm, to, to_level, to_spacing_mm, fine)
NavSeamContract::{between, with_reduction, tiles, levels, spacings, fine, reduction}
NavLegCacheStats::{hits, misses, rejected, entries, bytes, evicted, hit_rate_permille}
```

## 3. 跨 tile 边界连通性判据（本设计最关键处）

### 3.1 为什么不能直接调用 `step_traversable`

`NavGrid::step_traversable(from, to)` 先经 `self.index()` 把两格解析进**同一个** grid 的 cells 数组；跨缝的两格分属两张 grid，进入侧那格在离开侧 grid 里根本不存在（`index()` 越界即 `false`），所以它无法回答缝问题。它在本模块里的用法是「段内」：每段由 `path_on_grid` 产出的 `NavPath` 已经逐步过 `step_traversable`，宿主不再重复判定。

### 3.2 代替判据：三件事都过才算边界可通行

1. 两端格 `is_walkable`；
2. 两端格 `component_of` 都存在（分量标签由 `build_nav_grid` 的并查集给出，是整张 grid 的全局属性）；
3. 跨界落差的判据用**离开侧 grid 自己公布**的 `max_step_mm` / `max_slope_q10` / `spacing_mm` 复刻 `rise_ok`：`|Δh| <= max_step_mm` 且 `|Δh| × NAV_SLOPE_SCALE <= max_slope_q10 × spacing_mm`，缝的上下两对样本各判一次。

第 3 条是复刻而不是调用：`GridCore::rise_ok` 是私有的，而它的判据只依赖上述三个公开字段；数值语义与 `pkg/prism_world_terrain/src/nav.rs:857` 的 `rise_ok` 逐项对齐（同样用 `i64` 防溢出，同样先查步高再查坡度）。这样「缝的可通行性」与「grid 内部的可通行性」是同一套物理判据，而不是另一套猜测。

此外，两张 grid 的 `(level, spacing_mm, max_step_mm, max_slope_q10)` 必须逐项一致，否则 `SeamCriteriaMismatch { field }` 明确拒绝。跨 LOD 不重采样是上游设计禁令（`nav_design_zh.md` §1.5），静默降级会给出错的代价，所以默认选择拒绝；要连不同分辨率必须显式声明重采样契约，见 §10。

### 3.3 索引映射：为什么用 `neighbor_edge_index` 两次

`TileKey::neighbor_edge_index(edge, sample_side, index)` 在跨 cube face 时会经 `edge_transform` 反转样本下标（例如 PositiveX 的 South 边对应 NegativeY 的 East 边，`reversed = true`）。因此配对必须以**样本**为单位：

- 离开侧 cell `i` 覆盖样本 `(i, i+1)`，两次调用得到 `(j0, j1)`，取 `min` 作为进入侧 cell 下标；
- 校验两次调用返回同一个邻居 tile、同一条邻居边，且 `|j1 - j0| == 1`，否则 `SeamIndexMismatch { from, to }`；
- 于是样本配对是「`a(i) ↔ b(j0)`、`a(i+1) ↔ b(j1)`」，跨 face 的镜像天然被处理，不需要为 `reversed` 写任何分支。

边→格/样本的固定映射：`West → cell(0,i) / sample(0,j)`、`East → cell(cells-1,i) / sample(cells,j)`、`South → cell(i,0) / sample(j,0)`、`North → cell(i,cells-1) / sample(j,cells)`。

### 3.4 缝的代价

`NAV_STRAIGHT_COST × (进入格是 ROUGH ? NAV_ROUGH_MULTIPLIER : 1)`，`checked_mul` 溢出报 `SizeOverflow`。口径与 `path_on_grid` 的「进入格计价」一致（`step_cost` 收的是目标格倍数），所以 ROUGH 落地格的缝是 20 而不是 10。

## 4. 高层图与需求登记

### 4.1 节点是 `(tile, component)` 而不是裸 tile

裸 tile 节点会宣称 `component_of` 明确否认的连通性：同一 tile 里可能存在两个互不连通的分量，把它们压成一个节点等于假设「入口港到出口港走得通」。分量节点把这个假设换成了上游并查集的事实——只要两端落在同一 `(tile, component)`，同 tile 内的连通就由 `component_of` 保证，宿主不必自己证明。

### 4.2 边与搜索

边 = 共享边界上的可通行格对（§3），代价 = 端口缝代价。同一 `(邻居 tile, 目标分量)` 只保留 `(cost, port_score)` 字典序最小的那一对；`port_score` 是进入格到目标格的 octile 距离，只作偏好，不参与可采纳性论证。

搜索是 Dijkstra：`BinaryHeap<Reverse<(cost, TileKey, u32)>>`，启发式恒为 0。立方球面上没有廉价可采纳度量，宁可用 0 启发换正确性；平局靠键的全序写死（§6）。

### 4.3 缺网格 → 明确的「需要装载」

`lookup` 只查驻留表，不装载、不阻塞：

- 端点缺网格 → `NeedsTiles`（列出缺的端点 tile）；
- 搜索途中遇到「已注册但无网格」的邻居 → 记入 needs 并继续搜其他邻居；
- 遇到「未注册」tile → 视为窗口外静默跳过（loader 对它没有义务，也不计入缓存统计）。

需求按 tile 记录为 `NavTileDemand { seq, requests, satisfied }`：`seq` 首次分配，重复请求只 `requests += 1`，记录条数不变（`demands().len()` 恒为 1）；`pending_demands()` 按 `TileKey` 排序给出仍缺网格的 tile，供上层一个 streaming tick 批量装载。「缺 tile → 流式 demand」这一段由 `nav_stream_bridge` 接上：映射、优先级、收敛界与失败回传见 `pkg/prism_world_runtime/docs/nav_stream_bridge_zh.md`（feature `nav_host`，只增不改）。

重试入口 `retry(request, demanded)`：先校验 `demanded` 全部有网格（缺 → `DemandPending { missing }`，零改动；空 → `DemandEmpty`），再走一次完整 `query`；成功时把对应 demand 标 `satisfied`（幂等，不重复计数、不改 `seq`）。

### 4.4 失效策略：指纹只能经 `expect` 比较

`NavSource` 的指纹是量子化值，没有序，宿主无法判断「谁更新」。所以：

- `expect(NavSource)` 是**失效通道**：同一 tile 的期望源变化即丢弃旧网格（`invalidations += 1`，回执 `invalidated == true`）。旧网格因此在任何后续请求里都不可见，不可能被复用。
- `install(NavGrid)` 总是采纳新网格并替换旧网格——「谁后写谁生效」。这条单独用不够（先装后变源会短暂留下旧网格），所以上层的正确用法是「碰撞/来源变了先 `expect`，装好再 `install`」。
- `invalidate` / `retire` 供上层主动丢弃（例如窗口滑出），二者都不产生新需求。

## 5. 五维预算（fail-closed，差一即拒）

| 维度 | 计量 | 检查点与拒绝变体 |
| --- | --- | --- |
| `max_tiles` | 注册 tile 数（含仅 `expect`、含待装需求） | `expect`/`install`/`apply` 建需求之前 → `TileLimit { needed, limit }` |
| `max_high_level_nodes` | 本次查询发现的 `(tile, component)` 节点数 | `charge_node` 在插入前 → `HighLevelNodeLimit` |
| `max_expanded_nodes` | 高层出堆 + 各段 nav 的 `expanded` 共享同一计数 | 段内限额由 `segment_limits()` 用剩余额度下发 → nav 内先拒并提升为宿主变体，或宿主 `ExpandedLimit` |
| `max_bytes` | 驻留网格字节（`stats().bytes` 之和）+ 本次查询峰值（缝对表 `cells × NAV_HOST_SEAM_PAIR_BYTES`、节点记录 `NAV_HOST_NODE_BYTES`、段路径 `NavPath::bytes()`） | `charge_bytes` 写入前 → `ByteLimit` |
| `max_work_units` | 节点 `NAV_HOST_NODE_WORK`、缝扫描 `cells × NAV_HOST_SEAM_PORT_WORK`（重采样缝再加 `fine_cells × 4`）、段内 `NavPath::work_units()`、平滑探针工作 | `charge_work` 写入前 → `WorkLimit` |
| `max_route_legs` | 折叠后的段数（默认 64） | 任何计费与装载之前 → `RouteLegLimit { needed, limit }` |

所有比较都是 `> limit` 即拒，所以 `limit = needed - 1` 必拒（测试逐维验证）。因为拒绝发生在 `apply` 之前，`state()` 逐字段不变；提交是唯一写者，因此不存在「部分提交」。

字节维度的拒绝可能以两种形状出现：宿主自己的 `ByteLimit`（缝表/节点记录），或段内 nav 的 `PathByteLimit` / `ScratchLimit`——因为宿主把「剩余字节额度」下发成段的 `max_path_bytes`，让段在自己的 A* 里更早拒绝。这是有意的：先拒比先分配更便宜，两种形状都表示同一维度已耗尽。

段缓存（`max_cached_legs` / `max_leg_cache_bytes`，默认 8 条 / 16 KiB）是**另一本账**，不走查询预算：查询的 `bytes` 只统计本次真正分配的东西，缓存字节单独在 `leg_cache_stats().bytes` 里，容量满了按最旧淘汰而不是拒绝查询。

实测数值（level 2、4×4 格、25 样本、A→B 走廊）：单 tile 驻留 `260` 字节（100 样本 + 96 格 + 64 并查集暂存），两 tile 驻留 `520`；单次跨 tile 查询 `bytes = 200`（2 节点 × 24 + 缝表 4 × 32 + 两段路径 2 × 12）、`work = 120`（2 × 9 节点 + 4 × 12 缝扫描 + 2 × 27 段内）、`expanded = 8`、`nodes = 2`。

## 6. 确定性

- 容器全 `BTreeMap`/`BTreeSet`；`TileEdge` 没有 `Ord`，缝缓存键是 `(TileKey, u8 edge_ordinal)`（West=0/East=1/South=2/North=3）。
- Dijkstra 只在新代价**严格更优**时更新（等代价保留先到者）；堆键是 `(cost, TileKey, component)` 全序；同一目标分量的端口按 `(cost, port_score)` 取最小，`port_score` 是纯函数。
- 缓存统计也是输出的一部分：`NavHostPath::{cache_hits, cache_misses}` 与 `NavHostStats` 随答案一起提交，`apply` 只做饱和加。因此两遍同脚本的 `Vec<NavHostAnswer>` 与 `NavHostState` 逐字段相等。
- `cache_misses` 只统计「已注册但无网格」的 tile：窗口外 tile 不计入，否则这个数字会随走廊邻居数量变化，失去诊断意义。
- 不新增阶段、不引入线程、不自唤醒：所有推进都发生在显式调用内，沿用本 crate 既有约定（`hlod_tick_host` / `streaming_io_adapter` 同风格）。

## 7. 证据

隔离 target、`--offline`、`CARGO_TARGET_DIR=/private/tmp/prism-t-navml`（默认 feature 与 `--features nav_host` 各跑一次）：

| 命令 | 结果 |
| --- | --- |
| `cargo test -p prism_world_runtime --offline` | 224 passed（既有基线不变） |
| `... --features nav_host` | 250 passed（237 既有 + 13 本片新增；多路点/平滑/跨 LOD 契约各一组） |
| doc-test | 0 passed |

13 条既有测试与它们钉住的不变量：

| 测试 | 断言要点 |
| --- | --- |
| `single_tile_route_is_priced_by_the_grid` | A(0,0)→(3,3) 三个对角步，cost 42、4 格 |
| `cross_tile_route_stitches_two_legs_through_one_seam` | `tiles = [A,B]`、East 缝、端口 (3,1)→(0,1)、缝 10、总 50 = 20+10+20、两段与缝端点对齐 |
| `blocked_seam_forces_a_detour_through_two_more_tiles` | 封 A 的 x=3 列后 `tiles = [A(1,1), C(1,2), D(2,2), B(2,1)]`、3 个缝 `[North, East, South]` |
| `blocked_seam_without_a_detour_is_refused_and_changes_nothing` | 只装 A/B 且封列 → `NoRoute`，`state()` 不变 |
| `missing_grid_records_one_merged_demand` | `NeedsTiles{[B], requests: 1}`；再来一次 `requests: 2` 而 `demands().len() == 1`、`seq == 0`、`pending_demands() == [B]` |
| `retry_serves_once_the_demanded_tile_arrives` | 装载后 `Ready`、`satisfied`、`requests` 仍为 1；二次 retry 答案相等 |
| `retry_refuses_while_a_demanded_tile_is_still_missing` | `DemandPending{missing: [B]}` 且 `state()` 不变；空列表 → `DemandEmpty` |
| `source_change_drops_the_cached_grid_instead_of_reusing_it` | `expect(B, fp 8)` → `invalidated`、`grid(B) == None`、`grid_count == 1`；查询转 `NeedsTiles`；重建后路由段报 `source == fp 8` |
| `budgets_refuse_one_unit_short_and_change_nothing` | 五维各差一必拒：`HighLevelNodeLimit` / `ExpandedLimit` / `ByteLimit`（或段内 `PathByteLimit`）/ `WorkLimit` / `TileLimit{2,1}`，每次 `state()` 不变 |
| `two_identical_scripts_produce_identical_hosts` | 两遍 `answers` 与 `state` 相等；末次 `cache_hits == 2`、`cache_misses == 0` |
| `cross_face_seam_mirrors_the_sample_index` | 邻居经 `neighbor_edge_index` 解析（不写死坐标）；`from_cell.x + to_cell.z == 3` 即样本下标被镜像 |
| `rough_landing_prices_the_crossing_with_the_penalty` | ROUGH 落地格 → 缝 20 |
| `mismatched_criteria_refuse_the_seam` | spacing 不一致 → `SeamCriteriaMismatch { field: Spacing }` 且 `state()` 不变 |

本片新增的 13 条（同一个 target、`--features nav_host`，250 = 237 既有 + 13）：

| 测试 | 断言要点 |
| --- | --- |
| `waypoints_join_into_one_route_with_one_segment_per_tile` | 3 个途经点 → `tiles = [A,B,D,E]`、`segments == tiles == crossings + 1`、3 个缝共 30、`cost = Σ段 + Σ缝`、每格在同段同分量 |
| `waypoints_inside_one_tile_collapse_into_a_single_segment` | 同 tile 两段合并为 1 段（`cells.len() == 4`、cost 42）；重复途经点折叠后仍是 2 段 |
| `a_disconnected_leg_refuses_the_whole_request` | 第二段终点被墙围死 → `Leg { leg: 1, error: NoRoute }`，`state()` 不变 |
| `a_declared_contract_connects_a_finer_neighbour` | LOD2/1000 ↔ LOD3/500 声明后连通：1 缝、East、(3,0)→(0,0)、缝价 10 |
| `an_undeclared_finer_neighbour_is_still_refused` | 同一对不声明 → `SeamCriteriaMismatch { field: Level }`，`state()` 不变 |
| `conservative_reduction_refuses_a_staircase_the_endpoints_would_allow` | ratio 4 的阶梯：端点完全相等（端点读法必连）但包络拒绝 → `pairs()` 空、路由 `NoRoute`；平坦对照 4 个端口 |
| `best_case_reduction_is_refused_outright` | `BestCase` → `SeamContractUnconservative`，`state()` 不变 |
| `smoothing_thins_the_cell_chain_without_moving_endpoints_or_price` | 单 tile 带一个 STRUCTURE 格的请求：未平滑 5 格 / 代价 40 → 平滑 3 格 / 代价仍 40、首末格不动、`probes > 0`、`cost_after == route.cost()` |
| `smoothing_degrades_instead_of_failing_when_the_budget_is_spent` | 工作额度恰好吃完 → `smoothed 0`、`degraded_budget > 0`、`cost_before == cost_after`、`route.work_units()` 不变 |
| `a_cached_leg_is_not_researched` | 第二次同请求 `expanded == 0`、`work == 0`、`cached_legs == 1`、`hits 1 / misses 1`、`500‰` |
| `demands_merge_across_every_leg_of_a_request` | 两段各缺一 tile → 一条 `NeedsTiles { tiles: [B, D] }`、`pending == [0, 1]`、`legs` 只含完成的段；补装后 `retry_route` 收敛且 `satisfied_demands == 2` |
| `route_budgets_refuse_one_unit_short_and_change_nothing` | 3 段配 `with_route_legs(2)` → `RouteLegLimit { needed: 3, limit: 2 }`、`state()` 与缓存条目不变；`with_leg_cache(0, 0)` 合法且不缓存 |
| `two_identical_route_scripts_produce_identical_hosts` | 两遍脚本的 `Vec<NavRouteAnswer>` / `NavHostState` / `NavLegCacheStats` 全等；`hits 4 / misses 2`、`666‰`；命中后仍平滑（`expanded == probes`） |

卫生：`cargo fmt -p prism_world_runtime -- --check` 退出 0；`cargo clippy -p prism_world_runtime --all-targets --offline --features nav_host` 对 `nav_host.rs` 与 `nav_host/{seam,route,contract,resample,legs,chain}.rs` 零诊断（`grep -c nav_host` = 0）；crate 内既有诊断（`text/unit/decoded_scene_host_tests.rs` 的 `unusual_byte_groupings`、`src/lib.rs` 的 `too_many_arguments` 等）本次未修。

## 8. 多路点请求

`NavHostRouteRequest` 把「一串途经点」变成一次可提交的请求：

```rust
let mut request = NavHostRouteRequest::new(start, goal, limits)
    .with_waypoint(via_a)          // 可重复调用，顺序即行进顺序
    .with_smoothing(NavSmoothing::PerSegment)
    .with_contract(contract);      // 见 §10
```

**分段的定义**是 `legs() = [start → wp0, wp0 → wp1, …, wpN → goal]`，每段都是独立的点对点查询（`plan_leg`）。相邻重复的途经点与零长段在入口处折叠，因此「路点写在出生点上」不会凭空多出一段；整请求 `start == goal` 退化为一段一格、代价 0。

**拼接不变量**（`chain::join`，违反即 `ChainShapeInvalid` / `LegJoinMismatch`）：每段自身满足 `segments.len() == tiles.len() == crossings.len() + 1`；第 i 段的首格必须等于已拼链的末格，重复的那一格只保留一份；拼接后仍满足同一条不变量，且 `cost = Σ segment.cost + Σ crossing.cost` —— 缝是 mover 真实走的一步，不因为「没有 tile 拥有它」而免费。

**两类边界情况的取舍**：

| 情况 | 处理 | 理由 |
| --- | --- | --- |
| 上一段终点格 == 下一段起点格 | 合并，丢重复格 | 这是正常情形（路点落在格上），不是错误 |
| 相邻两段不连通 | **整体失败** `NavHostError::Leg { leg, error }` | mover 不能消费「前缀路由」：到不了 wp1 就走不到 goal，交出半条路只会让调用方自己再拼一次，且拼错的风险更高。已完成的段仍留在 leg 缓存里，改路点后重查能直接命中 |

**需求优先于错误**：所有段都会被尝试（只有真正的查询错误才 `break`），任一段返回 `NeedsTiles` 时，整个请求返回合并去重后的 `NeedsTiles { tiles, legs, pending }`。理由很实际——缺 tile 是调用方唯一能同时修好所有段的动作；若先报第二段的 `NoRoute`，调用方装载完第一段缺的 tile 后仍要再失败一次。`tiles[i].requests()` 是「该 tile 被多少个尚未完成的请求要过」，与单点请求共用同一张需求表。

**段缓存**（`NavLegCache`，只在 route API 生效）：键是两端 `(tile, cell)` 四元组，值是**平滑前**的段路径与它触及的 `(tile, source)` 清单。命中要求两个条件：缓存后该段经过的每个 tile 的 `NavSource` 都没变（变了说明地形重建过，旧路径作废，记 `rejected`），以及段的格数/字节数仍在本请求 `limits` 之内。命中不重复计 `expanded`/`work_units`/`bytes`——缓存的全部意义就是不重算；平滑仍在命中后执行（平滑是廉价后处理，存两份路径反而让缓存变大）。缓存容量与查询预算分离：`with_leg_cache(max_legs, max_leg_bytes)`，默认 8 条 / 16 KiB，超出按最旧淘汰（`evicted`），`(0, 0)` 表示禁用。实测：一条 18 格的段记录 104 字节（`32 + cells*4 + segments*24`）；两次同请求 → `hits 1 / misses 1`、`hit_rate_permille() == 500`；三次（两次命中）→ `hits 4 / misses 2`、`666‰`。

预算新增一维 `max_route_legs`（默认 64）：段数超限在**任何计费与装载之前**报 `RouteLegLimit { needed, limit }`，`state()` 逐字段不变。

## 9. 平滑接入

`NavSmoothing::{Off, PerSegment}`，默认 `Off`（既有语义不变）。**按 tile 段平滑**，不做整体平滑：

- `smooth_path` 只接受一个 `NavGrid`，跨 tile 的捷径本质是跨 lattice 重采样，而宿主对重采样的立场是「必须显式声明」（§10）——静默让平滑器跨格点连线会绕开这条纪律。
- 缝的进入格是 `NavSeamPair` 的依据：若平滑移动了段的首末格，拼接处与已缓存的缝就对不上了。按段平滑时首末格被上游保证保留。

每段的流程是 `NavPath::adopt(grid, cells)`（把格链还原成带代价的路径）→ `smooth_path(grid, adopted, limits)` → 四条不变量复查：格数不增、首末格不变、每格可走且同分量、`cost_after <= cost_before`。任一步不满足或返回 `NavError` 都不失败请求，而是**保留原链并计数**：

```rust
pub fn degraded(&self) -> u64            // = degraded_budget + degraded_refused + degraded_invariant
pub fn degraded_budget(&self) -> u64     // ExpandedLimit / WorkLimit：本段没有足够预算试捷径
pub fn degraded_refused(&self) -> u64    // 上游拒绝或代价反而变大
pub fn degraded_invariant(&self) -> u64  // 平滑结果违反了上面四条
```

**代价口径**（容易误读，写明）：`smooth_path` 只在「捷径代价 ≤ 原段代价」时接受捷径，所以单段代价单调不增；宿主上报的 `cost` 是**重算后**的 `Σ segment.cost + Σ crossing.cost`，既不把代价报小（缝费不退还），也不报大。因此 `smoothing().cost_after() == route.cost()` 恒成立，且 `cost_after <= cost_before`。任务书说的「平滑后代价不减」在本设计里读作「不得把仍要跨越的边界算成免费」，而不是「平滑必须让代价变大」。

预算：平滑花掉的探针数记 `expanded` 维、线测试工作记 `work_units` 维、只有**增量**字节（`new_bytes > old_bytes` 时）记 `bytes` 维。降级路径不追记已花掉的尝试（有界：至多一次剩余额度），换来「失败不改变结果、只改计数」的确定性。实测走廊（A(1,1)→B(2,1)，50 = 20+10+20）：`probes 2`、`work 8`、`cost 50 → 50`、`degraded 0`；单瓦片请求 `(0,0)→(3,1)`（`(2,1)` 一个 STRUCTURE 格）：未平滑链 5 格、代价 40，平滑后 3 格、代价仍是 40，首末格不动、`probes 2`、`work 9`。

**为什么代价通常只能持平、不会变小**：`path_on_grid` 的 A* 已经在同一套 `step_cost` 上取到最优，而 `smooth_path` 只在「捷径线代价 ≤ 被替换段代价」时才接受捷径，所以它的结果不可能比 A* 更便宜——平滑在这里的收益是**格数**（mover 要处理的转向/航点更少），不是价格。这也是任务里「代价不减」的准确读法：平滑不得让上报代价变小（变小就意味着少算了 mover 真实要付的东西）。

## 10. 跨 LOD / 跨 spacing 的显式重采样契约

未声明时**仍然拒绝**（`SeamCriteriaMismatch`，先比 `level` 再比 `spacing`）。要连接不同分辨率的邻居，调用方必须带来契约：

```rust
pub struct NavSeamContract { from, from_level, from_spacing_mm, to, to_level, to_spacing_mm,
                             fine: NavSeamSide, reduction: NavSampleReduction }
pub enum NavSampleReduction { WorstCase, BestCase }   // BestCase 显式拒绝
```

`NavSeamContract::new(7 参)` 默认 `WorstCase`；`between(&from, &to, fine)` 从两张已装 grid 反推声明；`covers(from, to)` 按「对称」匹配（声明方向与查询方向相反也算声明过）。

**校验顺序**（都在建立任何缝之前，失败则 `state()` 不变）：

1. `reduction == BestCase` → `SeamContractUnconservative`。「最好情况」重采样等于允许凭空连通，这个类型存在只是为了给调用方一个能读懂的错误，而不是被静默改写。
2. 声明的 `level`/`spacing` 必须逐项等于**实际装着的** grid（否则 `SeamContractMismatch { field: Level|Spacing }`）——声明不是许可证，是核对。
3. 两侧 `max_step_mm` / `max_slope_q10` 必须相等：判缝的通过条件只能有一套，两套就无法既保守又自洽。
4. `ratio = fine.cells / coarse.cells` 必须整除且 ≥ 2，且 `coarse.spacing_mm == fine.spacing_mm * ratio`；否则 `SeamContractRatio`。

**采样降级规则（保守方向）**：把粗侧边界每格映射到细侧的 `ratio` 格，逐「粗索引」判定端口，只有同时满足三条才连：

1. 细组 `ratio` 格**全部**可走且**同分量**（`WorstCase`）。组里夹一个 STRUCTURE 就整组不连——免得路径从粗格中间穿墙。
2. 两端重合样本（粗端点 ↔ 细组对应端点）过 `rise_ok`，且用**细侧**的 `spacing` 算斜率上界（更严）。
3. 组内被跳过的细采样本必须落在**两个粗端点的 rise 包络内**（对两端都 `rise_ok`）。这一条是「保守」的核心：粗格是平坦的，细格却在阶梯上升，端点读法看不出问题，包络能。

任一条不满足只丢该端口，不报错——边界变成「更少可走点」，而不是「换个方式连通」。**反例钉住**（`ratio = 4`，粗 1000mm 高差 4000/行，细 250mm 高差 1000/行）：粗索引 1 的两端样本完全相等（`(4,1)` ≡ `(0,4)` = 4000，`(4,2)` ≡ `(0,8)` = 8000），端点读法必然连通；中间 `(0,5..7)` = 5000/6000/7000，每步只爬 1000（细格合法），但相对粗起点已偏 2000 > 1000 → 包络拒绝，`pairs()` 为空，端到端 `query_route` 报 `Leg { error: NoRoute }`。同样的声明换成平坦地形则得 4 个端口，证明拒绝来自降级规则而非契约本身。

**代价与实测**：`ratio` 缝的端口扫描工作 = `coarse_cells * 12 + fine_cells * 4`（比同 LOD 缝多出 `fine_cells * 4` 的探针），字节预留仍是 `coarse_cells * 32`。LOD2(1000mm) ↔ LOD3(500mm) 一条直线路由：`cost 58 = 24 + 24 + 10`、`bytes 200`、`work 152`、`expanded 8`、`nodes 2`；同几何的同 LOD 路由是 `work 120`，差额 32 恰好是 `fine_cells(8) * 4`。

跨 cube face 的重采样缝暂不支持：`neighbor_edge_index` 在反转面会把索引镜像（`sample_side - 1 - index`），此时「逐索引对齐」的假设不成立，`derive_resampled_seam` 显式报 `SeamIndexMismatch` 而不是猜一种镜像规则。

## 11. feature 说明

`Cargo.toml` 新增 `nav_host = ["dep:prism_world_terrain"]`，**默认关闭**：它会为默认构建引入 terrain 依赖边，改变默认基线的依赖图与编译代价；关闭时既有 224 项测试与依赖图逐字节不变。打开后 224 → 237 → 250。

## 12. 未完成边界

- 高层启发式恒为 0（纯 Dijkstra）：窗口到数百 tile 时会明显慢于 A*。要可采纳度量，先得有跨 cube face 的距离函数，本次没做。
- 跨 LOD 缝只支持**索引恒等**的边界（同面四向、或未反转的邻居面）：跨 cube face 的重采样缝需要一套镜像后的对齐规则，`derive_resampled_seam` 目前报 `SeamIndexMismatch` 而不是猜。
- `NavSampleReduction::BestCase` 不实现：保留这个变体只为让「最乐观重采样」的调用方拿到 `SeamContractUnconservative` 而不是被静默改成最坏情况。
- 平滑只在 tile 段内：跨 tile 的整体平滑等价于跨 lattice 连捷径，与 §10「重采样必须显式声明」冲突，不做。
- 段缓存没有时间维的老化：只按容量（`max_cached_legs` / `max_leg_cache_bytes`）与最旧淘汰，`NavSource` 变化会让记录失效但记录本身仍占位置。
- 不做动态障碍与增量修补：网格是快照，碰撞改了必须 `expect` 新指纹 + 重建（上游 `NavGrid` 也不支持就地修改）。
- 预算没有跨调用摊销：一次 `query` / `query_route` 必须整段算完，不保存中间搜索状态；调用方要靠 `expanded`/`work_units` 反馈去切分请求（段缓存只能省掉整段重算）。
- 需求表没有 TTL / 老化：`retire` 能删 tile（连带删 demand 记录），但没有「多久没人要就忘掉」的策略。
- `max_path_cells` / `max_scratch_bytes` 只是透传给段，宿主不单独设维（宿主只管自己的四维 + tile 维 + 段数维）。
- 未与 `streaming_tick` 驱动接线：宿主只登记需求，装载由调用方用 `pending_demands()` 驱动。接线需要 `NavSource` 的指纹来源（碰撞表面版本）与 `NavLattice` 的供给，两者都在本 crate 之外。
