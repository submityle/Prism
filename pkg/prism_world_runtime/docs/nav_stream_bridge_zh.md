# 导航缺 tile → 流式装载：桥接契约

日期：2026-12-31。状态：**SHIPPED**（`prism_world_runtime::nav_stream_bridge`，feature `nav_host`；`+ streaming_tick` 时另有驱动适配层）。28 条新测试全绿（19 条桥接 + 9 条真实驱动接线）。

`nav_host` 的答案里已经有 `NavHostAnswer::NeedsTiles { tiles }` 与 `pending_demands()`，但它只回答「我缺哪些 tile」，装载是别人的事。本页记录这一段怎么接上：导航的缺失需求如何变成流式驱动的 demand、排在哪条车道、多久必须收敛、失败怎么回传，以及哪些事本片**没有**做（§11）。

## 1. 边界：装载与刷新是两件事

流式驱动只刷新**已驻留**的 cell。`SceneHost::stage_cell_batch` 对不在 `ownership().cells` 里的 sector 直接 `SceneEcsHostError::CellNotLoaded`（`pkg/prism_world/src/scene_host.rs:502` 起），所以「把缺 tile 的 `SectorId` 塞进 `driver.tick(demanded, …)`」在首次装载时必然失败。正确接线是两段：

```text
nav.query() ──▶ NeedsTiles / pending_demands()
                 │
                 ├─ 未驻留：NavStreamMount  ◀── 宿主先 SceneHost::load_cell（驻留）
                 │
                 └─ 已驻留：NavStreamInjection ◀── 并入 driver.tick 的 demand 切片
                                                     （驱动负责读、解码、④ 提交）
   driver.tick(...) ──▶ StreamingTickStats ──▶ nav_stream_observe(...) ──▶ 判决/提交/推迟
```

桥接**不**调用 `load_cell`、**不**碰 IO、**不**改 `pkg/prism_world/**`：它只回答「这一帧该把哪些 sector 交出去、哪些 tile 得先驻留、哪些 tile 已经判死」，把动作留给宿主。`an_unmounted_tile_is_a_mount_because_the_driver_would_reject_it` 就是这个结论的证据（把未驻留 sector 塞进切片，驱动那一帧 ④ 报错）。

## 2. 结构

| 文件 | 行数 | 职责 |
| --- | --- | --- |
| `pkg/prism_world_runtime/src/nav_stream_bridge.rs` | 1886 | 映射、优先级、装载表、注入切片、判决、收敛界、`streaming_tick` 适配 |
| `pkg/prism_world_runtime/text/unit/nav_stream_bridge.rs` | 928 | 19 条桥接测试（无驱动，纯状态机 + 预算 + 确定性） |
| `pkg/prism_world_runtime/text/unit/nav_stream_bridge_tick.rs` | 992 | 9 条真实驱动接线测试（真 `StreamingTickDriver` + 即时完成后端） |

公开面（`nav_host`）：`NavStreamBridge` / `NavStreamBridgeConfig` / `NavStreamBridgeStats` / `NavStreamBridgeState` / `NavStreamDemandSet` / `NavStreamTickInput` / `NavStreamLoad` / `NavStreamFailure` / `NavStreamFailureRecord` / `NavStreamBlock` / `NavStreamLoadState` / `NavStreamPriority` / `NavStreamWorkDimension` / `NavStreamMount` / `NavStreamInjection` / `NavStreamRefusal` / `NavStreamEvent` / `NavStreamObservation` / `NavStreamMounted` / `NavStreamConvergence` / `NavStreamBridgeError` / `nav_stream_sector` / `nav_stream_tile` / `NAV_STREAM_BRIDGE_VERSION`。

`+ streaming_tick` 另有 7 个适配函数（`nav_stream_class_of_lane`、`nav_stream_lane`、`nav_stream_dimension`、`nav_stream_block`、`nav_stream_phases_intact`、`nav_stream_events`、`nav_stream_observe`），把驱动的统计翻译成桥接的事件，桥接本身**不**依赖 `StreamingTickStats`。

最小接线：

```rust
let set = bridge.want(&nav, NavStreamTickInput::new(tick, observer, &caller_sectors, mounted));
for mount in set.mounts() { host.load_cell(mount.sector())?; }        // 首次驻留
let report = driver.tick(set.sectors(), &trees, limits, &mut hook)?;   // 既有五阶段
let observation = nav_stream_observe(&mut bridge, &report.stats);      // 判决/推迟/合并
for tile in observation.committed() { nav.install(grid_for(*tile))?; nav.retry(&req, &[*tile])?; }
```

`retry` 不能省：`install` **不**清 demand，只有 `retry` 成功才 `mark_satisfied`。这也是测试里 `drive()` 的收尾动作。

## 3. 映射：`TileKey` ⇄ `SectorId`

| 导航侧 | 流式侧 | 规则 |
| --- | --- | --- |
| `TileKey::face()` | `SectorId::z` | `z = face.index() as i64`（0..=5） |
| `TileKey::level()` | `SectorId::level` | 同名直取（默认不做 LOD 偏移） |
| `TileKey::x()` | `SectorId::x` | `i64::from(x)` |
| `TileKey::y()` | `SectorId::y` | `i64::from(y)` |

`nav_stream_sector(tile)` 是 `const fn`；反函数 `nav_stream_tile(sector)` 在 `z` 不在 0..=5、`x/y` 超 `i64` 或 level 越界时返回 `None`（外部 sector 不被吞并，记 `ignored_events`）。

为什么 face 进 z 轴：`SectorId::distance` 是三轴 Chebyshev 最大值。把 face 放进 z 后，同一 face 内的距离与 tile 内 `(x, y)` 距离**逐值相等**（`sector_mapping_keeps_the_driver_chebyshev_distance_meaningful` 断言）；若把 face 编进高位（`level * 6 + face`），任何跨面比较都会被放大成天文数字。

诚实说明其代价：不同 face 的同 in-face 坐标距离 = `|z_a - z_b|`。例如 `PositiveX(0)` 与 `NegativeZ(5)` 的距离是 5，不是 1。所以**跨面需求不会落在 Near 车道**，而是落在 `Speculative`，靠驱动既有的 starving promotion（`starvation_deadline`）提升后才被优先处理。本片不伪造「跨面相邻 = 1」的语义（那会让驱动的 `lane_for` 得到错误结论）；跨面的优先级问题留给真正的 LOD/邻接表（§11）。

## 4. 优先级：映射表与排序

`NavStreamPriority` 镜像驱动的 `StreamingLane`（`rank` 3/2/1），但值域分开放：

| 桥接优先级 | rank | score | 判定 | 语义 |
| --- | --- | --- | --- | --- |
| `Critical` | 3 | 300 | `distance == 0` | 观察者脚下的 tile |
| `Near` | 2 | 200 | `0 < distance <= near_radius` | 一步之内，mover 下一帧就要用 |
| `Speculative` | 1 | 100 | 其它 | 预取性质，可丢 |

`score = rank * NAV_STREAM_PRIORITY_STEP`（`STEP = 100`），`class_of(distance, near_radius)` 与驱动 `StreamingDemandRules::lane_for` **逐分支相同**，`the_bridge_mirrors_are_the_drivers_own_functions` 在 `streaming_tick` 下断言 `class_of == lane_for`、`class_of_lane` 双向互逆、`NavStreamWorkDimension` 与 `StreamingWorkDimension` 索引/名字一致、`NavStreamBlock` 与 `StreamingDeferralCause` 一一对应。两套枚举分开是为了让桥接在 `nav_host` 单特性下可编译（`StreamingTickStats` 只在 `streaming_tick` 下存在）。

**为什么高于纯投机预取**：投机预取失败只是浪费一次读；导航缺 tile 意味着 mover 这一帧**拿不到路**。驱动自己的 `yield_prefetch_to_demands` 已经让预取给 demand 让路，桥接把 nav 需求放进 demand 切片即继承这条让路规则，不需要额外机制。

**为什么低于 Critical**：`distance == 0` 是「脚下没有地形」——物理与碰撞直接错位，导航只是拿不到路；让导航挤掉它会让更严重的问题延后。

**为什么 nav 的 Near 与驱动的 Near 同值而不是更高**：桥接**只增不改**——注入的 sector 只被追加进调用方切片，调用方的 lane 由驱动按观察者距离重算，桥接无法、也不应该覆盖。若 nav 需求映射到比驱动更高的档，会出现「同一个 sector 在同一帧里既是 nav 200 又是调用方 300」，排序 key 里就会有两个互相矛盾的 rank。同值让「谁更急」完全由驱动按距离决定，桥接只保证「nav 的东西一定在切片里」。

**排序**：`NavStreamBridge` 内部对注入列表按 `(Reverse(priority.rank()), distance, sector)` 排序（`injected_order_is_class_then_distance_then_sector`）。这是桥接自己的「谁先进切片」顺序，不改变驱动侧的调度；驱动的 `DemandEntry::sort_key` 才是权威。`mounts` 用同一顺序，并受 `max_mounts_per_tick` 截断（被截断的记 `displaced_mounts`，下一帧最先补上）。

## 5. 不新增阶段

驱动每帧固定五阶段，`StreamingTickPhase::ORDER == [Demand, IoAdmission, Completion, Commit, Physics]`，且帧内 ④ 只有一次 `reload_cells_and_trees_with_updates_atomic`。桥接的全部作用点是**阶段 ① 的入参**：

| 桥接动作 | 实际插入点 | 是否新增阶段 |
| --- | --- | --- |
| 注入 demand | `driver.tick(demanded, …)` 的切片（阶段 ① `derive_demands` 的输入） | 否 |
| 读 mount 清单 | 驱动外，宿主 `load_cell`（下一帧的驻留前提） | 否 |
| 收割结果 | 驱动返回后读 `stats`（`submitted`/`committed`/`deferrals`/`evicted`） | 否 |
| 判决回传 | 同上，`observe` 纯函数式翻译 | 否 |

没有任何「第六阶段」，也没有在 ①–⑤ 之间插钩子。`the_phases_stay_five_and_in_order_on_every_bridged_frame` 逐帧断言 `stats.phases == StreamingTickPhase::ORDER` 且 `commit_attempted` 每帧至多一次（本夹具里恰好在第 1 帧完成，`committed.len() == 2`）。

既有内部插入点也全部复用，未改语义：`plan_frame` 的降级阶梯（帧预算不足时 `defer_demand_read` → `FrameBudget(dim)` + `retry_at = tick + 1`）、`admit_unified` 的共享池预留（`TickAdmission::Strict` 时整帧回滚）、`admit_io` 的车道份额拒绝（`LaneShare`）、`commit` 后的 `demands.remove` + `release`。桥接只是把「哪些 sector 进来」这一个入参补上，其余判断仍由驱动做。

## 6. 收敛界

记：

- `D = rules.starvation_deadline`：promotion 需要的 tick 数；
- `n` = 本帧 nav 注入的 tile 数；
- `W` = 调用方同帧提供的 sector 数（竞争窗口）；
- `a` = 每帧可受理的读上限 = `min(max_io_submissions, 池容量 / sector_read_units, 帧 io 额度)`；
- `c` = 每帧可提交的 cell 上限 = `min(max_cell_commits, 帧 cell 额度)`。

则从「`query` 报 `NeedsTiles`」到「同一请求 `retry` 成功」的最坏 tick 数：

```text
T_worst ≤ D + ceil((W + n) / a) + ceil((W + n) / c) + 2
```

推导要点：

1. **排队只受集合大小约束，不受重复次数约束**。驱动把 demand 收进 `BTreeMap<SectorId, _>`，同一 sector 无论被请求多少次都只有一条；桥接的装载表同样按 tile 去重。所以队列长度上界是 `W + n`，与请求次数无关。
2. **promote 后是先进先出**。`DemandEntry::sort_key = (Reverse(promoted), Reverse(primary), Reverse(lane.rank()), sector)`，`primary` 在 `promoted` 后取原始 `age_ticks`。晚到的 demand 更年轻，promote 之后**不能**插到已经在队首的项前面——这正是 `D +` 项可以只加一次的原因（不会出现「新需求每帧插队导致老需求永不到 D」）。
3. **受理是批量的**：`eligible()` 先按 `sort_key` 排序再 `take(limit)`，每帧最多 `a` 个 `Pending`；`ceil((W+n)/a)` 是排完所有项的最坏帧数。
4. **提交同理**：`commit` 把 plan 里的 `Ready` 按 `max_cell_commits` 分帧，最坏 `ceil((W+n)/c)`。
5. **`+2`**：一帧用于「读完成 → `Ready` → 下一帧 ④」，一帧用于「④ 提交后宿主 `install` + `retry` 才 `satisfied`」（跨 tick 的交接）。`NavStreamConvergence::SLACK_TICKS = 2` 就是这两帧。

`NavStreamConvergence::new(D, W, n, a, c)` 直接算这个式子；`a == 0` 或 `c == 0` 返回 `None`（没有容量就没有上界，桥接改为在 `deadline_ticks` 上 fail-closed）。`with_deadline_at_least(bound)` 保证配置的 deadline 不早于算出来的界，`convergence_bound_matches_the_documented_arithmetic` 逐项断言（`ceil(8/8)=1`、`ceil(8/4)=2`、`SLACK=2`、总 13 等；不整除向上取整；饱和不溢出）。

实测（`nav_stream_bridge_tick.rs`，即时完成后端，数字即断言）：

| 场景 | tile 数 | 每帧上限 | 实测帧数 | 算出的界 |
| --- | --- | --- | --- | --- |
| 三档优先级各一 | 3 | 8 读 / 4 提交 | **1** | 8 |
| 一读一提交（加压） | 5 | 1 读 / 1 提交 | **5** | 16 |
| 调用方覆盖同一 sector | 1 | 8 / 4，合并提交 | **1** | 8 |
| 帧预算 io=1 单位 + deadline 2 | 3 | 8 / 4，io 1 单位 | **第 3 帧出判决** | deadline 2 |
| 每帧阶段次序 | 2 | 8 / 4 | 每帧 `ORDER` | — |

默认 `deadline_ticks = 32` ≥ 上表任何界；`with_deadline_at_least` 供更宽的窗口上调。实测「1 帧」不是界失效：即时后端第一次 `poll` 就完成，submit → complete → commit 落在同一帧的 ②③④，桥接没有增加帧。

## 7. 失败即值：导航侧不会静默等待

失败是**值**，不是异常：`NavStreamFailure` 随 `NavStreamDemandSet::refusals()` 与 `NavStreamBridgeState::failures` 一起交给调用方，`NavHost` 的 demand 保持「未满足」，下一次 `query`/`retry` 仍是 `NeedsTiles`（导航语义不变），但宿主已经知道该 tile 死了。

| 失败 | 触发 | 携带 |
| --- | --- | --- |
| `TableFull { limit }` | 新 tile 要进装载表，表已满 `max_tiles` | 上限值 |
| `Deadline { phase, deadline_ticks, tick, last }` | `tick - first_tick >= deadline_ticks` 仍未完成 | 最后状态、最后阻塞原因、出判决的 tick |
| `Cancelled { tick }` | tile 从 `pending_demands()` 消失但从未 `Committed`（导航侧放弃） | tick |
| `IoAttempts { attempts }` | 连续 IO 失败达到 `max_attempts` | 次数 |

阻塞原因 `NavStreamBlock`（`Io` / `LaneShare` / `PayloadMismatch` / `FrameBudget(dim)` / `SharedPool` / `Commit`）与驱动的 `StreamingDeferralCause` 一一对应，`nav_stream_block` 是唯一翻译点；`labels` 与 `dimension()` 都已对齐（`NavStreamWorkDimension` 6 维与 `StreamingWorkDimension::ALL` 同序）。`a_frame_budget_refusal_reaches_navigation_as_a_named_failure` 用 `frame io = 1 单位` + `deadline 2` 逼出真拒绝，断言第 3 帧拿到 `Deadline{ last: Some(FrameBudget(Io)) }`、`failure().block() == Some(FrameBudget(Io))`，而不是一直 `pending`。

**合并与去重**（同一 tile 多次请求只装载一次）三层证据：

1. 桥接装载表按 `tile` 键（`BTreeMap<TileKey, _>`），同 tile 的第二次 `want` 只累加 `requests`（`repeated_queries_register_one_load_and_one_mount`：3 次 query → `loads == 1`、`mount_requests == 1`、`requests == 3`）。
2. 调用方已覆盖同一 sector 时**不**注入（否则驱动会把它当第二份需求），提交回来记 `merged_commits`（`a_caller_demand_covers_the_nav_sector_and_the_commit_is_merged`：`injected == 0`、`merged == 1`、`submitted == [sector]` 仅 1 次读）。
3. 驱动侧 `derive_demands` 自己的 `BTreeSet` 去重是第三层；三者叠加后「同 tile 只在最坏界内被读一次」由 `the_bridged_slice_converges_inside_the_published_bound` 断言（`submitted.len() == 3` 且每个只出现一次，`bytes == 4 × commits == 12`）。

## 8. 预算 fail-closed

桥接自身的上限全部是**先检查、后写状态**：

| 配置 | 默认 | 拒绝方式 |
| --- | --- | --- |
| `max_tiles` | 32 | `TableFull{ limit }`，不插表 |
| `max_mounts_per_tick` | 4 | 超出部分留在待办，记 `displaced_mounts` |
| `max_failures` | 32 | 失败表满不再记新失败，交付仍给 `Refusal`（不丢消息） |
| `max_attempts` | 3 | `IoAttempts` 终态 |
| `deadline_ticks` | 32 | `Deadline` 终态 |
| `near_radius` | 1 | 影响 `class_of` 分档 |

`zeroed_budget_is_rejected_and_leaves_state_untouched`：`max_tiles == 0` / `max_mounts_per_tick == 0` / `max_failures == 0` / `max_attempts == 0` / `deadline_ticks == 0` 任一为 0 都返回 `NavStreamBridgeError::BudgetInvalid`，`new()` 失败而不是造出一个「什么都装不下」的桥；`want` 加满表后再来新 tile 只产生拒绝、不改变 `state()`（逐字段相等）。

**不绕过驱动预算**：桥接只提供切片，帧预算、共享池、车道份额、提交上限**全部照旧**由驱动施加；桥接不预留、不透支、不改 `StreamingTickBudget`/`StreamingFrameBudget`/`TickAdmissionBudget`。`the_bridged_slice_converges_inside_the_published_bound` 在不改任何驱动预算的默认配置下收敛；`a_one_read_one_commit_ceiling_still_converges_inside_the_bound` 把上限压到 1/1 仍收敛（5 帧），证明桥接在紧预算下只是变慢、不越权。

## 9. 测试与实测输出

分组：

| 组 | 条数 | 覆盖 |
| --- | --- | --- |
| 映射与优先级 | 4 | 双射（6 面 × 坐标）、Chebyshev 语义、`class_of` 三档、排序 |
| 需求提升与去重 | 4 | mount vs injection、重复 query 合并、caller 覆盖合并、mount 截断 |
| 失败与终态 | 5 | 表满、deadline、IO 尝试上限、取消、零预算 |
| 收敛与确定性 | 3 | 界算术、`with_deadline_at_least`、两遍逐字段相同 |
| 驱动接线 | 9 | 五阶段恒等、镜像函数、收敛（3/5 tile 加压）、合并、帧预算拒绝、取消、未驻留拒绝、两遍确定性 |

真实运行（`CARGO_TARGET_DIR=/private/tmp/prism-t-navsb`、`CARGO_PROFILE_DEV_DEBUG=0`、`CARGO_INCREMENTAL=0`、`CARGO_BUILD_JOBS=3`、`--offline`）：

```text
cargo test -p prism_world_runtime --features nav_host
running 269 tests … result: ok. 269 passed    # 250 既有 + 19 桥接

cargo test -p prism_world_runtime                                   # 默认 feature
running 224 tests … result: ok. 224 passed

cargo test -p prism_world_runtime --features nav_host,streaming_tick
running 305 tests … result: ok. 305 passed    # 含 19 + 9 共 28 条本片测试

cargo fmt -p prism_world_runtime -- --check     # exit 0
cargo clippy -p prism_world_runtime --features nav_host,streaming_tick --lib --tests
                                                # 本片两个新文件零告警
```

本片数字：3 tile 收敛 **1 帧**（界 8）；5 tile + 1/1 上限 **5 帧**（界 16）；合并场景 **1 次读**、`merged_commits == 1`；帧预算拒绝 **第 3 帧出判决**（2 帧 deferral）；重复 query 3 次 → **1 次装载 / 1 次 mount**（去重率 3:1）；`bytes == 4 × commits`（夹具每 cell 4 字节）；每帧 `phases == ORDER`、`commit_attempted` 至多一次。

## 10. 未完成边界

1. **不接管首次装载**：`load_cell` 仍由宿主调用；本片只给出 `NavStreamMount` 清单与顺序。若宿主不驻留，`want` 会一直报同一个 mount（受 `max_mounts_per_tick` 限流），不会替它装载。
2. **跨面距离不精确**：face 进 z 轴只保证同面距离语义；跨面需求落 `Speculative`，依赖驱动 `starvation_deadline` 提升。真正的面邻接表需要 terrain 侧的 cube-sphere 邻接信息，本片不做。
3. **LOD 不加权**：`level` 直取，同 `level` 不同 source 的 tile 在优先级上不区分；跨 LOD 先粗后细的排序留给后续（`nav_host` 的重采样契约只在查询侧解决一致性，不管装载顺序）。
4. **deadline 是 tick 不是毫秒**：没有墙钟依赖（确定性要求），所以「32 tick」在不同帧率下是不同的真实时长；上界推导也全按 tick。
5. **`Cancelled` 依赖导航侧行为**：判定是「tile 从 `pending_demands()` 消失且从未 `Committed`」，即宿主自己放弃请求；桥接无法区分「放弃」与「把 demand 转给了别的答案」（例如另一条路由覆盖了同一 tile）。
6. **不改 `nav_host` 语义**：`NeedsTiles`/`pending_demands`/`retry` 逐字节不变；桥接是纯增量，未开启 `nav_host` 时零编译、零行为影响（默认 224 项逐项不变）。
7. **不做异步/线程**：`want`/`observe` 都是同步纯函数式状态转移，IO 并发仍由驱动与其后端决定；桥接不新增队列、不新增工作线程。
8. **prefetch 交互只靠驱动既有让路**：桥接不调用 `clear_prefetch`/`cancel_prefetch`；若宿主同时开了预取，预取让路由 `yield_prefetch_to_demands` 保证，桥接不参与仲裁。
9. **失败表是诊断而非重试策略**：`clear_failure`/`clear_failures` 只清账本，不重置 deadline；下一次 `want` 会重新登记（`table_full_refusal_is_reported_once_and_not_retried` 断言「同一帧不重复拒绝，清账本后表仍满则再拒一次」）。
