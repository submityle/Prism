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
| `pkg/prism_world_runtime/src/nav_host.rs` | 1730 | 宿主与配置、五维预算、答案/统计/状态、查询与提交、需求表 |
| `pkg/prism_world_runtime/src/nav_host/seam.rs` | 265 | 缝推导：边界样本配对、落差判据、缝代价 |
| `pkg/prism_world_runtime/src/nav_host/route.rs` | 240 | 高层图搜索（Dijkstra over `(tile, component)`）与回溯 |
| `pkg/prism_world_runtime/text/unit/nav_host.rs` | 537 | 13 条不变量测试 |

数据流：

```text
NavHostRequest ──▶ plan()（只读）
                     ├─ lookup：驻留表 → &NavGrid（命中/未命中计数）
                     ├─ 同 tile：path_on_grid
                     └─ 跨 tile：route::search ──▶ ensure_seam ──▶ seam::derive_seam
                ──▶ NavHostAnswer ──▶ apply()（唯一写者：计数 + 需求表）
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
```

## 3. 跨 tile 边界连通性判据（本设计最关键处）

### 3.1 为什么不能直接调用 `step_traversable`

`NavGrid::step_traversable(from, to)` 先经 `self.index()` 把两格解析进**同一个** grid 的 cells 数组；跨缝的两格分属两张 grid，进入侧那格在离开侧 grid 里根本不存在（`index()` 越界即 `false`），所以它无法回答缝问题。它在本模块里的用法是「段内」：每段由 `path_on_grid` 产出的 `NavPath` 已经逐步过 `step_traversable`，宿主不再重复判定。

### 3.2 代替判据：三件事都过才算边界可通行

1. 两端格 `is_walkable`；
2. 两端格 `component_of` 都存在（分量标签由 `build_nav_grid` 的并查集给出，是整张 grid 的全局属性）；
3. 跨界落差的判据用**离开侧 grid 自己公布**的 `max_step_mm` / `max_slope_q10` / `spacing_mm` 复刻 `rise_ok`：`|Δh| <= max_step_mm` 且 `|Δh| × NAV_SLOPE_SCALE <= max_slope_q10 × spacing_mm`，缝的上下两对样本各判一次。

第 3 条是复刻而不是调用：`GridCore::rise_ok` 是私有的，而它的判据只依赖上述三个公开字段；数值语义与 `pkg/prism_world_terrain/src/nav.rs:857` 的 `rise_ok` 逐项对齐（同样用 `i64` 防溢出，同样先查步高再查坡度）。这样「缝的可通行性」与「grid 内部的可通行性」是同一套物理判据，而不是另一套猜测。

此外，两张 grid 的 `(level, spacing_mm, max_step_mm, max_slope_q10)` 必须逐项一致，否则 `SeamCriteriaMismatch { field }` 明确拒绝。跨 LOD 不重采样是上游设计禁令（`nav_design_zh.md` §1.5），静默降级会给出错的代价，所以这里选择拒绝。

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

需求按 tile 记录为 `NavTileDemand { seq, requests, satisfied }`：`seq` 首次分配，重复请求只 `requests += 1`，记录条数不变（`demands().len()` 恒为 1）；`pending_demands()` 按 `TileKey` 排序给出仍缺网格的 tile，供上层一个 streaming tick 批量装载。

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
| `max_work_units` | 节点 `NAV_HOST_NODE_WORK`、缝扫描 `cells × NAV_HOST_SEAM_PORT_WORK`、段内 `NavPath::work_units()` | `charge_work` 写入前 → `WorkLimit` |

所有比较都是 `> limit` 即拒，所以 `limit = needed - 1` 必拒（测试逐维验证）。因为拒绝发生在 `apply` 之前，`state()` 逐字段不变；提交是唯一写者，因此不存在「部分提交」。

字节维度的拒绝可能以两种形状出现：宿主自己的 `ByteLimit`（缝表/节点记录），或段内 nav 的 `PathByteLimit` / `ScratchLimit`——因为宿主把「剩余字节额度」下发成段的 `max_path_bytes`，让段在自己的 A* 里更早拒绝。这是有意的：先拒比先分配更便宜，两种形状都表示同一维度已耗尽。

实测数值（level 2、4×4 格、25 样本、A→B 走廊）：单 tile 驻留 `260` 字节（100 样本 + 96 格 + 64 并查集暂存），两 tile 驻留 `520`；单次跨 tile 查询 `bytes = 200`（2 节点 × 24 + 缝表 4 × 32 + 两段路径 2 × 12）、`work = 120`（2 × 9 节点 + 4 × 12 缝扫描 + 2 × 27 段内）、`expanded = 8`、`nodes = 2`。

## 6. 确定性

- 容器全 `BTreeMap`/`BTreeSet`；`TileEdge` 没有 `Ord`，缝缓存键是 `(TileKey, u8 edge_ordinal)`（West=0/East=1/South=2/North=3）。
- Dijkstra 只在新代价**严格更优**时更新（等代价保留先到者）；堆键是 `(cost, TileKey, component)` 全序；同一目标分量的端口按 `(cost, port_score)` 取最小，`port_score` 是纯函数。
- 缓存统计也是输出的一部分：`NavHostPath::{cache_hits, cache_misses}` 与 `NavHostStats` 随答案一起提交，`apply` 只做饱和加。因此两遍同脚本的 `Vec<NavHostAnswer>` 与 `NavHostState` 逐字段相等。
- `cache_misses` 只统计「已注册但无网格」的 tile：窗口外 tile 不计入，否则这个数字会随走廊邻居数量变化，失去诊断意义。
- 不新增阶段、不引入线程、不自唤醒：所有推进都发生在显式调用内，沿用本 crate 既有约定（`hlod_tick_host` / `streaming_io_adapter` 同风格）。

## 7. 证据

隔离 target、`--offline`、`CARGO_TARGET_DIR=/private/tmp/prism-t-navrt`：

| 命令 | 结果 |
| --- | --- |
| `cargo test -p prism_world_runtime --offline` | 224 passed（既有基线不变） |
| `... --features nav_host` | 237 passed（224 既有 + 13 新增） |
| doc-test | 0 passed |

13 条新测试与它们钉住的不变量：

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

卫生：`cargo fmt -p prism_world_runtime -- --check` 退出 0；`cargo clippy -p prism_world_runtime --all-targets --offline --features nav_host` 对三个新文件零诊断；crate 内既有诊断（`text/unit/decoded_scene_host_tests.rs` 的 `unusual_byte_groupings`、`src/lib.rs` 的 `too_many_arguments` 等）本次未修。

## 8. feature 说明

`Cargo.toml` 新增 `nav_host = ["dep:prism_world_terrain"]`，**默认关闭**：它会为默认构建引入 terrain 依赖边，改变默认基线的依赖图与编译代价；关闭时既有 224 项测试与依赖图逐字节不变。打开后 224 → 237。

## 9. 未完成边界

- 高层启发式恒为 0（纯 Dijkstra）：窗口到数百 tile 时会明显慢于 A*。要可采纳度量，先得有跨 cube face 的距离函数，本次没做。
- 缝只支持「同 LOD、同 spacing、同步高/坡度」：跨 LOD 需要上游先给重采样契约（`nav_design_zh.md` §1.5 明确禁止静默重采样），当前一律 `SeamCriteriaMismatch`。
- 不做动态障碍与增量修补：网格是快照，碰撞改了必须 `expect` 新指纹 + 重建（上游 `NavGrid` 也不支持就地修改）。
- 请求只有点对点：没有多路点（waypoint 链），也没有路径平滑（`smooth_path` 未接入宿主，每段是原始 A* 格链）。
- 预算没有跨调用摊销：一次 `query` 必须整段算完，不保存中间状态；调用方要靠 `expanded`/`work_units` 反馈去切分请求。
- 需求表没有 TTL / 老化：`retire` 能删 tile（连带删 demand 记录），但没有「多久没人要就忘掉」的策略。
- `max_path_cells` / `max_scratch_bytes` 只是透传给段，宿主不单独设维（宿主只管自己拥有的四维 + tile 维）。
- 未与 `streaming_tick` 驱动接线：宿主只登记需求，装载由调用方用 `pending_demands()` 驱动。接线需要 `NavSource` 的指纹来源（碰撞表面版本）与 `NavLattice` 的供给，两者都在本 crate 之外。
