# 世界网络层兴趣管理（AOI）与每连接带宽预算

本文件记录 `pkg/prism_world_network/src/aoi.rs`、`pkg/prism_world_network/src/bandwidth.rs`
的判定规则、滞回参数、优先级与淘汰策略、与既有增量编码器（`residency_delta.rs` /
`scene_tree_delta.rs`）的对接方式，以及可执行证据。实现只依赖 `alloc`，不引入新
crate，不修改任何既有线上格式。

## 1. 目标与边界

既有复制路径是「按需把全量/增量打包成帧」，没有兴趣裁剪，也没有每连接带宽预算。
本次新增的是**规划层**，位于权威世界状态与既有编码器之间：

```
权威 SceneTreeState / ResidencyState
        │  restrict_*  （AOI 裁剪，保持版本号）
        ▼
   连接投影视图（view）
        │  between     （既有增量编码器）
        ▼
   原始 delta ──► filter_*  （剔除伪 Remove，改发 retraction）
        │
        ▼
   collect_*  （打优先级 + 精确成本）
        │  select   （预算内贪心多轮 + 树依赖）
        ▼
   build_*    （既有 delta 构造 + 既有 encode_frames）
        │
        ▼
   AoiPlan{ 帧, retractions, stats }
```

规划层**不重写编码器**：delta 构造、`encode_frames`、分片、校验和、帧头全部复用
`residency_delta.rs` / `scene_tree_delta.rs` 的既有实现，因此客户端仍然用
`ResidencyChunkAssembler` / `SceneTreeChunkAssembler` 原样解码。

## 2. 兴趣模型（`aoi.rs`）

### 2.1 三种目标

| 类型 | 说明 |
| --- | --- |
| `AoiTarget::Entity(u64)` | 逻辑实体，需要经驻留绑定映射到实例 |
| `AoiTarget::Tree(SceneTreeKey)` | 整棵树 |
| `AoiTarget::Instance { tree, local }` | 单个实例 |

`AoiSubject::new(target, bounds: AabbI64)` 是「本次观察者评估的候选」，`bounds` 是
世界坐标下的 AABB。判定用的是**观察点到 AABB 最近点的欧氏距离平方**（`i128` 计算，
避免溢出），不是中心点距离：

```rust
distance = Σ max(0, |p_i − clamp(p_i, min_i, max_i)|)²
inside   = distance <= radius²
```

### 2.2 观察者与滞回

`AoiObserver::new(position, enter_radius, hysteresis)`：

- `enter_radius` 必须 `> 0`（否则 `AoiError::InvalidRadius`）；
- `hysteresis`（`margin`）必须 `>= 0`（否则 `InvalidHysteresis`）；
- `leave_radius = enter_radius + hysteresis`，溢出报 `RadiusOverflow`。

成员判定按**当前是否已在集合内**二选一：

```rust
radius = if currently_inside { leave_radius } else { enter_radius };
```

即进入要在 `enter_radius` 内，已在集合内则要退出到 `leave_radius` 之外才离开。
边界往返（在 `enter_radius` 与 `leave_radius` 之间抖动）因此不产生任何进出判定。

### 2.3 视锥（可选）

`AoiCone::new(forward, enter: AoiRatio, leave: AoiRatio)`，`AoiRatio::new(num, den)`
要求两者均 `> 0`（否则 `InvalidTangent`）。判定用**主体 AABB 中心点**在前进轴上的
投影比：

```
dot = c·f ;  |c|²·|f|² 的比较用 i128，禁止浮点
inside = dot > 0 且 dot² * den² >= |c|² * |f|² * num²
```

`enter`/`leave` 是两个**正切比**（`tan θ`），且 `leave` 必须比 `enter` 更窄
（`leave.narrower_than(enter) == Some(false)`），否则 `InvertedConeHysteresis`。
这和半径滞回方向一致：进入要更严，退出更宽松对应的锥也更窄（角更小），因此
`leave < enter` 才是正确的滞回方向；`forward` 为零向量报 `ZeroForwardAxis`。

### 2.4 预取（speculative）

`with_prefetch(radius)`（必须 `> 0`），预取判定用 `leave` 半径与 `leave` 锥比，
比成员集合更大一圈。预取目标只以最低优先级（`SpeculativePrefetch`）参与预算，
放不下就丢弃，绝不推迟。

### 2.5 显式 override（pin / unpin）

`AoiFilter` 维护两个互斥集合：`pinned` 与 `unpinned`。

- `pin(target)`：`unpinned` 中已存在则 `OverrideConflict(target)`，否则插入 `pinned`；
- `unpin(target)`：`pinned` 中已存在则 `OverrideConflict(target)`，否则插入 `unpinned`；
- `clear_override(target) -> bool`：两侧都删，返回是否曾有 override。

语义优先级：**override 高于几何**。pin 强制成为成员（即使几何在半径外），unpin
强制移出（即使几何在 `leave_radius` 内）。集合用 `BTreeSet`，遍历顺序确定。

### 2.6 兴趣快照与变更集

`AoiFilter::preview(subjects) -> AoiPreview` 只计算不提交，`commit(preview)` 落后
一个 tick 提交，保证「规划失败不改变兴趣状态」与 baseline 同步：

- `AoiPreview::interest() -> &AoiInterest`
- `AoiPreview::change() -> &AoiChangeSet`：`entered()` / `left()` / `retained()` /
  `prefetched()`，全部为 `AoiTarget` 的升序 `Vec`。

`AoiInterest` 提供 `contains` / `prefetches` / `member_count` / `contains_tree` /
`contains_instance_of` / `prefetches_instance_of`。同一 `target` 重复出现在
`subjects` 中报 `DuplicateSubject`。

### 2.7 分类与裁剪

`AoiClass::{Interested, Prefetched, Outside}`；`classify_scene_instance(interest,
residency, tree, local)` 先查 `Instance` 目标，再查 `Entity`（经绑定），最后按树
级 `Tree` 目标归并；`classify_tree` 同理（树本身、其任一实例、或其预取实例）。

裁剪函数保持版本号不变，只丢弃不关心的项：

- `restrict_scene_state(scene, residency, interest, version)`：保留被关心的实例；
  树内最后一个实例被裁掉则连树一起裁掉；
- `restrict_residency_state(residency, interest, version)`：保留被关心的树登记与
  绑定；无绑定的树整棵裁掉。

**裁剪不产生 Remove**：因为过滤发生在「投影视图 → delta」阶段之后由
`filter_*` 显式识别（见 §5）。

## 3. 带宽预算（`bandwidth.rs`）

### 3.1 四项 fail-closed 预算

`ReplicationBudget { max_connections, max_interest, max_tick_bytes, max_pending }`，
`ReplicationBudgetKind::{Connections, InterestItems, TickBytes, PendingOps}`。

| 维度 | 检查点 | 失败 | 错误 |
| --- | --- | --- | --- |
| `Connections` | `AoiReplicationHub::register` / `tick` | 连接数 > 上限 | `BudgetExceeded{Connections}` |
| `InterestItems` | `plan` / `resync` 的 `preview.member_count()` | 成员数 > 上限 | `BudgetExceeded{InterestItems}` |
| `TickBytes` | 单项必需 / 单 op 必需 / 实际编码字节 | 超上限 | `BudgetExceeded{TickBytes}` |
| `PendingOps` | `select` 的 `deferred` | 推迟数 > 上限 | `BudgetExceeded{PendingOps}` |

`validate()` 的取值约束（全部 fail-closed）：

- 任一维为 `0` → `InvalidBudget{ minimum: 1 }`；
- `max_tick_bytes < MIN_TICK_BYTES` → `InvalidBudget{TickBytes, minimum: 55}`；
  `MIN_TICK_BYTES = FRAME_OVERHEAD(42) + DELTA_BODY_HEADER(12) + 1`，即至少能装下
  一个 1 字节的 op；
- `max_tick_bytes > MAX_TRANSPORT_PAYLOAD` → `BudgetExceeded{TickBytes}`。

`DEFAULT = new(256, 4096, 16 * 1024, 512)`，`TRANSPORT_CEILING` 用传输层上限。

### 3.2 单 op 精确成本

不使用估算常数：每个 op 的成本是把该 op 单独放进一个 delta、调用既有
`encode_body()` 后减去 12 字节 body 头的长度，即**编码后的真实增量字节**：

```rust
cost = SceneTreeDelta::new(v0, v1, one_op_sections)?.encode_body()?.len() - 12
```

每条流（scene tree / residency）的第一个 op 额外计 `42 + 12 = 54` 字节
（帧开销 + body 头），后续 op 只计自身成本。编码完成后还会用真实帧长复核总字节，
保证 `bytes_used <= max_tick_bytes`。

### 3.3 优先级

`TrafficPriority::{NewlyEntered, StateChanged, LeaveNotification, SpeculativePrefetch}`，
`rank()` 依次为 0/1/2/3，**数值越小越优先**。

| 优先级 | 触发条件 |
| --- | --- |
| `NewlyEntered` | 新进入兴趣集合（Add / 树登记）、树级首次注册 |
| `StateChanged` | 已在集合内且状态发生变化（组件更新、变体更新、重绑定） |
| `LeaveNotification` | 权威状态里确实消失（真的 Remove） |
| `SpeculativePrefetch` | 只落在预取环里、尚未进入成员集合 |

### 3.4 分配与淘汰规则

1. 所有候选 op 收集为 `Item{ priority, stream, section, tree, local, cost, op }`，
   排序键固定为 `(rank, stream, section, tree, local)`，因此同一输入集合的
   选择结果与连接表/实体表顺序无关。
2. `select` **贪心多轮**：一轮内按排序键顺序尝试，放得下就选中并累计字节；
   `tree` 依赖未满足或字节不够的项进入下一轮；直到某一轮没有任何进展为止。
   多轮是必要的：树的注册 op 与其上实例 op 同属最高优先级，若实例排在树前面，
   单轮会误把实例判为「依赖未就绪」而推迟。
3. 依赖规则：`InstanceAdd/InstanceRemove/ComponentUpdate/VariantUpdate` 与
   `Rebinding/Variant` 要求其树在**本次 tick 新建**时先被选中（`tree_additions` /
   `tree_registrations`）；树已存在于 baseline 时无需依赖 op。
4. 放不下时按优先级分流：
   - `SpeculativePrefetch` → **丢弃**，计 `dropped_ops`；
   - 其余（mandatory）→ **推迟**到下一 tick，计 `deferred_ops`。
5. **单项硬约束**：任一 mandatory 项 `42 + 12 + cost > max_tick_bytes` 时，直接
   返回 `BudgetExceeded{TickBytes}`（在提交任何状态之前），不做部分输出。这条
   保证「预算再小也不会切出半个 op」。
6. `deferred > max_pending` → `BudgetExceeded{PendingOps}`。
7. 推迟没有跨 tick 的显式队列：baseline 不前进，下一 tick 重新 `between` 就会
   自然重现这些 op；因此「推迟」= 该 op 本 tick 未进 baseline。
8. `AoiReplicationHub::tick` 是 **all-or-nothing**：先 `budget.validate()`、再查
   连接数，然后克隆整张连接表逐连接规划，全部成功才整体提交；任一连接失败则
   所有连接的状态与帧都不变（无半份输出）。

### 3.5 统计（可断言）

`AoiTickStats`：`offered_ops`（候选总数）、`selected_ops`、`deferred_ops`、
`dropped_ops`、`bytes_used`、`byte_budget`、`retractions`、
`selected(priority)`（按优先级的选中数）。`deferred` 与 `dropped` 互斥计数。

## 4. 与既有增量编码器的对接

`ConnectionReplication::plan(budget, tick, scene, residency, subjects)` 的顺序：

1. `budget.validate()` → `preview(subjects)` → 兴趣上限；
2. `tick <= planned` → `TickNotMonotonic{base: planned, tick}`；
3. `!known` → 返回 `AoiTick::ResyncRequired`，**不发任何帧、不提交任何状态**；
4. 用 `preview.interest()` 裁剪出 `scene_view` / `residency_view`（版本号 = `tick`）；
5. `SceneTreeDelta::between(&self.scene, &scene_view)` 与
   `ResidencyDelta::between(&self.residency, &residency_view)` —— 既有编码器；
6. `filter_scene_delta` / `filter_residency_delta` 修正 Remove（§5）；
7. `collect_*` 打优先级与精确成本 → 排序 → 单项硬约束检查 → `select` →
   `deferred` 上限检查；
8. `build_scene_delta` / `build_residency_delta` 用 `SceneTreeDelta::new` /
   `ResidencyDelta::new` 构造**只含选中 op** 的 delta，再调用既有
   `encode_frames(&budget, max_chunk_body)`；
9. 真实字节复核 → 按 retraction 修正 baseline → `apply` 选中的 delta →
   推进 `published` / `planned` → `commit(preview)`。

编码用的 protocol budget：`max_message_bytes = max_tick_bytes`，各计数维度取
`u16::MAX`，分片数取 `MAX_SCENE_TREE_CHUNKS` / `MAX_RESIDENCY_CHUNKS`。帧格式与
既有实现完全一致（`PWT1` / `PWR1`、38 字节头、CRC-32），客户端无需改动。

`resync(budget, tick, scene, residency, subjects)`：对当前投影视图取
`between(empty(0), view)` 的 `base = 0` 全量快照，成功后 baseline 直接等于视图、
`published = planned = tick`、`known = true`。这是 `AoiTick::ResyncRequired` 的
唯一出口。

## 5. 如何避免伪 Remove

`SceneTreeDelta::between` 会把「视图里少了、baseline 里有」的实例/树表达成
`instance_removals` / `tree_removals`，它无法区分两种情况：

- **AOI 裁掉**：权威状态里仍然存在，只是观察者不再关心；
- **真的消失**：权威状态里确实被销毁。

`filter_scene_delta` / `filter_residency_delta` 用权威状态逐项判定：

| 权威状态 | 处理 |
| --- | --- |
| 仍存在 | 从 delta 里**剔除**该 removal，改记 `AoiRetraction` |
| 已消失 | 保留为真正的 `Remove`（`LeaveNotification`） |

`AoiRetraction` 只有两个形态：`Instance{tree, local}` 与 `Tree(key)`，由
`AoiPlan::retractions()` 暴露给调用方（不进入既有帧格式）。同时 baseline 在提交
时**立即剔除**被 retract 的项（版本号保持不变），于是：

- 客户端丢弃该实例/树，但**不视为销毁**（没有 Remove 帧）；
- 观察者重新进入时，baseline 里已经没有它 → 表现为一次普通 `Add`，
  不会出现「先 Add 再 Remove 又 Add」的抖动；
- 真正销毁时才会出现一次 `Remove`，且只出现一次。

`AoiRetraction::Tree` 覆盖整棵树被裁掉的情况；`retract_scene` 保留空树与版本号，
`retract_residency` 只删树与其绑定。

## 6. 一致性与两个代号

- `published`：**客户端实际持有**的最后一个版本；只有真正发出 delta 时才推进。
  内容无变化的 tick 不发帧、不推进（否则客户端版本会跳到它没收到过的代号，
  下一次 delta 的 `base` 就对不上，触发无谓的 `RequiresFullResync`）。
- `planned`：**本地已规划过**的最后一个 tick；每次成功规划都推进，用于
  `TickNotMonotonic` 拒绝重复规划同一代（避免预算/推迟被重复计算）。
- `known == false`（新建或 `mark_unknown()`）时只回 `ResyncRequired`，绝不发帧；
  `resync` 用 `base = 0` 让客户端「未知状态 → 丢弃视图 → 全量重建」，因此不会
  出现引用客户端从未拥有过的状态的 delta。
- baseline（`scene` / `residency`）与客户端逐字节一致：测试里把每一帧用既有
  assembler 解码并 `apply` 到客户端状态，最后断言 `client == connection.scene()`。

## 7. 确定性

- 兴趣集合、override、retraction、连接表全部用 `BTreeSet` / `BTreeMap`；
- op 排序键含 `stream` 与 `section`，同一 tick 内 scene tree 一定先于 residency，
  节内顺序固定；
- `SceneTreeDelta::new` / `ResidencyDelta::new` 自身会规范化排序；
- 因此「连接注册顺序、`subjects` 顺序、实体表顺序」换序后，输出帧**逐字节相同**，
  两次相同运行也逐位相同。

## 8. 可执行证据

测试文件 `pkg/prism_world_network/text/unit/aoi_bandwidth_tests.rs`（8 个用例，
风格与既有 crate 一致：`-> Result<(), TestFailure>`，无 `unwrap/expect/panic!`）：

| 用例 | 断言要点 |
| --- | --- |
| `hysteresis_bounce_never_emits_frames` | 边界（`enter_radius` 内外各 1 单位）往返 20 次：`offered_ops == 0`、无 retraction、`frames == 0`，且 `published` 不被静默 tick 推进 |
| `budget_keeps_the_highest_priority_op` | 预算只够 1 条：选中的是 `NewlyEntered`，`StateChanged` 被推迟且下一 tick 补上；`selected/deferred/bytes_used` 可断言 |
| `culling_never_emits_a_phantom_remove` | 裁掉→出现 `AoiRetraction::Instance` 且无 Remove 帧、无残留 delta；重新进入只发一次 Add；真正删除时才发 Remove |
| `unknown_view_requires_resync` | 新建连接首轮 `ResyncRequired`；`resync` 发 `base = 0` 全量快照，客户端从空状态 `apply` 后可断言收敛 |
| `every_budget_dimension_fails_closed` | 四项预算各自减到 0/超限均被拒（`InvalidBudget` / `BudgetExceeded`），且失败后连接状态、帧、`published` 全不变 |
| `planning_is_deterministic` | 连接表/`subjects` 顺序换序后逐字节相同；同一 hub 重放同一 tick 逐位相同；重复规划同一代被 `TickNotMonotonic` 拒绝 |
| `pin_and_unpin_override_geometry` | pin 把远处实体拉进集合（树登记 + 实例 Add），`clear_override` 后退化为 retraction，unpin 把近处实体压出集合，pin/unpin 冲突报 `OverrideConflict` |
| `client_state_follows_every_frame` | 每帧用既有 assembler 解码并 `apply`，客户端与连接 baseline 逐字节一致；无变化的轮次不推进客户端版本 |

## 9. 参数速查

| 参数 | 取址 | 说明 |
| --- | --- | --- |
| `enter_radius` | `AoiObserver::new` | 进入半径，必须 `> 0` |
| `hysteresis` | `AoiObserver::new` | 退出余量，`>= 0`，`leave = enter + hysteresis` |
| `prefetch_radius` | `AoiObserver::with_prefetch` | 预取环半径，`> enter` 才有意义 |
| `AoiRatio` | `AoiCone::new` | 正切比 `num/den`，`leave < enter` |
| `max_connections` | `ReplicationBudget` | 默认 256 |
| `max_interest` | `ReplicationBudget` | 默认 4096 |
| `max_tick_bytes` | `ReplicationBudget` | 默认 16384，下限 55，上限 `MAX_TRANSPORT_PAYLOAD` |
| `max_pending` | `ReplicationBudget` | 默认 512（允许推迟的 mandatory op 数） |
| `FRAME_OVERHEAD` | 常量 | 42（既有 `CHUNK_FRAME_OVERHEAD`） |
| `DELTA_BODY_HEADER` | 常量 | 12（6 个 `u16` 计数） |

## 10. 已知边界

- `AoiRetraction` 是**规划层**产物，不进入既有 `PWT1`/`PWR1` 帧格式；调用方需要
  把它当成「视图裁剪通知 + resync 触发条件」自行下发，或直接以 `resync` 全量重建。
- 推迟没有显式队列：`deferred_ops` 只是本 tick 计数，跨 tick 的补齐依赖 baseline
  未前进 + 下一 tick 重新求差；因此 `max_pending` 限制的是单 tick 的推迟数量，
  不是跨 tick 的积压总量。
- 预算按「每连接每 tick」计；分片后仍会在编码完成后复核总字节，但不会为了凑满
  预算而主动增加 op。
- `AoiReplicationHub` 只负责规划与状态推进，不负责实际发送、重试或超时；传输层
  仍需自己处理帧的投递与 `ResyncRequest` 应答。
- 观察者只有一个位置与一套半径/锥，不支持多兴趣中心或层级 LOD。
