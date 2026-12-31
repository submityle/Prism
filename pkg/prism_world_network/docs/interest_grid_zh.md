# 按距离分层的更新频率（兴趣网格 / update-rate LOD）

- 版本：`prism_world_network` 0.1.0（crate 版本未变，同版本内增量）
- 适用引擎：Prism（Rust workspace，edition 2024，MSRV 1.96）
- 状态：**SHIPPED**

本文件记录 `pkg/prism_world_network/src/interest.rs` 的档位划分、滞回参数、放行
（admit）规则、待发（pending）语义，以及它与既有 `bandwidth.rs` 字节预算的关系与实测
证据。实现只依赖 `alloc`，不引入新 crate，**不修改任何线上格式**（见 §9）。

## 1. 目标与边界

既有复制路径已经有两层裁决：

1. `aoi.rs`——「谁值得复制」：按观察者半径裁出成员集（含进入/离开滞回）。
2. `bandwidth.rs`——「本 tick 能花多少字节」：按优先级贪心填满每 tick 字节预算，
   装不下的 op 延后（`deferred`），基线不前移，下个 tick 用权威状态重算。

本切片补的是第三层：**「多久看他一次」**。距离近的主体每 tick 更新，距离远的降频，
但降频**不得**破坏正确性——这正是本层的全部难点。

```
权威 SceneTreeState / ResidencyState
        │  restrict_*（AOI 裁剪）
        ▼
   连接投影视图
        │  between（既有增量编码器）
        ▼
   delta ──► filter_* ──► collect_*（打优先级 + 精确成本）
        │
        │  ◄── interest.rs：本 tick 哪些主体「有资格」进候选集
        ▼
   select（既有字节预算裁决，唯一记账方）
        │
        ▼
   build_* ──► encode_frames ──► AoiPlan{ 帧, retractions, stats }
```

边界很明确：`interest.rs` **只回答 yes/no**，不碰字节、不碰编码、不改优先级、不改
基线前移条件。字节预算仍然只由 `select` 裁决（§7 说明为什么这样不会双记账）。

## 2. 档位模型（`UpdateTier`）

| 档位 | 语义 | 是否复制 |
|---|---|---|
| `Critical` | 贴脸主体（玩家自身、近战目标） | 是，每 tick |
| `Near` | 近场（视野内的邻居） | 是，降频 |
| `Far` | 远场（视野边缘） | 是，强降频 |
| `Ignored` | AOI 成员但超出复制半径 | 否（本 tick 不复制，但仍占 AOI 名额） |

`UpdateTier::ALL` 的顺序即 `Ord` 顺序（由近到远），`rank()` 返回 0..=3，`as_str()`
给出稳定标签供日志/统计使用，`is_replicated()` 对前三档为 `true`。

`Ignored` 是刻意保留的：主体仍在 `AoiInterest` 里（`pin/unpin`、状态裁剪、伪 Remove
判定都还想知道它），只是不复制。这样「超出复制半径」与「离开 AOI」是两件事，不会
因为降频而触发一次假的「离开视野」重同步。

## 3. 档位边界与滞回（`TierBoundary`）

```rust
TierBoundary::new(enter: i64, leave: i64) -> Result<Self, InterestError>
TierBoundary::exact(enter: i64) -> Result<Self, InterestError>   // leave == enter，无滞回
```

- 距离口径**完全沿用** `aoi.rs`：点到 AABB 最近点的平方距离（i128），
  `nearest_distance_squared` 提为 `pub(crate)` 复用，不另写一份。
- 判定一律 `d_sq <= r²`（含等号），与 `aoi.rs::inside_range` 一致；`r²` 用
  `i128::checked_mul` 计算，溢出按 `None`（= 不在环内）处理，不 panic。
- `enter <= 0` → `InterestError::InvalidTierRadius { radius }`。
- `leave < enter` → `InterestError::InvertedTierHysteresis { enter, leave }`
  （与 `AoiCone::new` 的 `InvertedConeHysteresis` 同风格：反向配置直接报错，不猜意图）。

**滞回规则**：主体当前在某档内时用 `leave` 半径，不在时用 `enter` 半径。

```rust
fn within(d_sq: i128, inside: bool) -> bool  // d² <= (inside ? leave : enter)²
```

于是边界抖动被吃掉：主体在 `enter` 与 `leave` 之间来回时，档位不变，频率不会翻转。
`hysteresis()` 返回 `leave - enter`，便于测试与文档对齐。

## 4. 三档嵌套（`InterestGridConfig`）

```rust
InterestGridConfig::new(
    critical: TierBoundary,
    near: TierBoundary,
    far: TierBoundary,
    rates: TierRates,
) -> Result<Self, InterestError>
```

要求严格嵌套：`critical.leave() <= near.enter()` 且 `near.leave() <= far.enter()`，
否则 `InterestError::TierBandsOverlap { inner, outer, inner_leave, outer_enter }`。
理由：重叠会让同一主体同时满足两个环，划分就不可判定；`leave == enter` 允许（等价于
无滞回的分界）。

`classify(position, bounds, previous)` **由外向内**走，恰好三个查询：

```
far.within(d, previous <= Far)?      → Far
near.within(d, previous <= Near)?    → Near
critical.within(d, previous <= Critical)? → Critical
否则                                  → Ignored
```

由外向内而不是由内向外，是因为滞回半径可能重叠：若由内向外，一个 `previous == Far`
的主体在 `critical.leave` 半径内就会先被判成 `Critical`，跳过近场滞回，频率突变。
由外向内保证「降档也要走完自己的 leave 半径」。

`replicate_radius()` 返回 `far.leave()`，即「值得复制」的最远距离；超出即 `Ignored`。

## 5. 放行规则（`RateTier`）

```rust
RateTier::new(period: u32, phase: u32, max_silence: u32) -> Result<Self, InterestError>
RateTier::every_tick() -> Self                       // period 1, phase 0, silence 1
RateTier::admits(now: u64, last_admitted: Option<u64>, stagger: u32) -> bool
```

- `period == 0` → `InvalidPeriod { period }`。
- `phase >= period` → `PhaseOutOfRange { period, phase }`。
- `max_silence < period` → `InvalidMaxSilence { period, max_silence }`。

`admits` 的判定顺序（顺序本身是语义，不可重排）：

1. `last_admitted == None` → `true`（没见过的主体立即放行，不做冷启动惩罚）。
2. `now <= last` → `false`（时钟不前进/回退时不重复发送，也不 panic）。
3. `elapsed < period` → `false`（最小重发间隔）。
4. **`elapsed >= max_silence` → `true`**（最大静默上界，硬保证：无论相位算不算得上，
   到这个间隔一定放行。这是「降档不会永久不发」的可证明上界）。
5. 否则按相位对齐：`(now % period + stagger % period) % period == phase`。

第 4 条形如「最坏情况下每 `max_silence` tick 必发一次」，`max_silence` 是**上界**而不是
平均间隔；第 5 条把同档主体的放行时刻用 `stagger`（身份的确定性哈希）摊开，避免所有
远场主体在同一 tick 同时放行造成帧尖峰。

`TierRates::new(critical, near, far)` 额外要求：

- `critical.period == 1 && critical.phase == 0`，否则
  `CriticalTierNotImmediate { period, phase }`——「贴脸」若也降频，那它就不是 Critical。
- `near.period > critical.period`、`far.period >= near.period`，否则
  `TierRateNotIncreasing { tier, period, previous }`——更远的主体更新频率不得更高。

奇数/非整除周期被允许（`near.period = 3`、`far.period = 10` 合法），因为放行规则不依赖
整除关系，只依赖 `elapsed` 与 `now % period`。

### 5.1 抖动摊开（`stagger_of`）

```rust
pub const fn stagger_of(target: AoiTarget) -> u32
```

对身份的整数域做 SplitMix64 收尾（`^=` 右移、`wrapping_mul` 常数、xor-shift），输入是
`Entity(u64)` / `Tree{template, id}` / `Instance{tree, local}` 三者的字段重新混合
（`TemplateId.0` 的高 32 位与低 32 位先异或折叠，再与 `id` 做 `rotate_left(17)` 混合；
实例再叠 `local.0.rotate_left(41)` 与不同 salt）。性质：

- **纯整数、无浮点、无平台端序依赖**（不读字节序，只做整数位运算）。
- 同一身份永远同一相位（`const fn`，可编译期求值）。
- 相邻 id 不塌缩到同一相位（收尾函数提供雪崩）。

## 6. 待发语义（pending）：重算，不排队

**这是本切片的核心。** 状态变了但本 tick 不到放行时机时，绝对不能把「这一版」存起来
以后补发——那样客户端会先收到一帧旧状态，再收到一帧新状态，或者更糟：永远停在旧状态。

因此：

- **不排队**。`InterestPreview::deferred()` 只是「本 tick 有改动但被降频挡住」的
  **报告**，语义等价于 `bandwidth` 的 `deferred_ops`：下一个 tick 用权威状态**重算**。
- **pending 是派生量**，不是累积队列：
  `pending(t) = worked(t) - admitted(t)`。`classify_all` 每轮都把 `pending` 重置为
  `false`，再由放行结果置位。没有改动的 tick 会自动清零，不会永远挂着。
- 因为被挡住的 op 根本不会进入 `select`，连接基线（`self.scene` / `self.residency`）
  **不前移**；下个放行的 tick 用 `between(基线, 权威)` 重算，天然只可能是**最新**版本。
  旧状态无处可存，也就无从发送。

于是「远档主体连续改 5 次，只发 1 次且发的是第 5 次的值」不是靠特殊分支，而是靠
「基线不前移 + 每 tick 重算」这条既有纪律自动成立。

同时必须保证**不会因为降档而永久不发**：`max_silence` 是硬上界（§5 第 4 条），
并且 `preview_snapshot` 在重同步时把所有主体标记为「本 tick 已放行」，避免重同步后
立刻补发一帧冗余快照。

## 7. 与 `bandwidth::select` 的关系（不双记账）

`bandwidth.rs::plan` 的插入点（`src/bandwidth.rs`，`select` 之前、单 op 必发成本检查
之后）：

```
items.sort_by_key(Item::sort_key)
offered_ops = items.len()
逐个 op 的必发成本检查（超出 tick 预算 → BudgetExceeded，先于任何状态改动）
rate_preview = self.rate_gate(tick, …)          // 调 grid.preview
items = apply_rate_gate(items, …)               // 只做过滤，不排序、不计费
rate_limited_ops = offered_ops - items.len()
select(&items, …)                               // 唯一字节裁决方
…
self.filter.commit(preview)
self.commit_rate_preview(rate_preview)          // 与上面同一处，之前任何错误都不落地
```

三条硬约束：

1. **兴趣档只决定资格，不决定字节**。被放行的 op 照样要过 `select`；`select` 仍然可以
   因为预算把它 `deferred`。字节只被 `select` 记一次账。
2. **预算推迟不影响档位**。`rate_gate` 在 `select` **之前**跑，`select` 的结果不回流到
   `InterestGrid`：`commit_rate_preview` 只写放行判定（`admitted` / `last_admitted` /
   `pending`），不看 `deferred`。所以「因预算被推迟」永远不会升级或降级档位，也不会
   被算成 rate limit。测试 `budget_deferral_does_not_change_tier` 双向钉住：
   同一 tick 同一份输入下，紧预算版本 `selected_ops == 1 / deferred_ops == 1 /
   rate_limited_ops == 0`，且两个主体的档位与 `last_admitted` 与宽预算版本逐字段相同。
3. **两类 op 绕过闸门**（`rate_gated(priority)` 只对 `NewlyEntered` / `StateChanged`
   为真）：
   - `LeaveNotification`：压住「离开」会让已被摧毁的主体在客户端滞留，语义错误，
     因此永不降频。
   - `SpeculativePrefetch`：本来就是 best-effort（`select` 里预算不足直接 drop），
     降频只会拖慢预热。

`AoiTickStats` 新增 `rate_limited_ops()` 与既有的 `offered_ops` / `selected_ops` /
`deferred_ops` / `dropped_ops` 并列，严格区分三种「没发出去」：预算推迟、被降频挡住、
预算丢弃。三者互不包含（`offered = rate_limited + 进入 select 的 op 数`，
`进入 select 的 op 数 = selected + deferred + dropped`）。

### 7.1 主体解析（`aoi::replication_subject`）

一个 op 挂在哪个主体上，直接决定它受哪条环约束：

```rust
pub fn replication_subject(
    interest: &AoiInterest,
    residency: &ResidencyState,
    tree: SceneTreeKey,
    local: Option<LocalInstanceId>,
) -> AoiTarget
```

优先级：`Instance` 成员 → `Tree` 成员 → 该树的实体绑定成员 → 兜底 `Tree(tree)`。
传 `None`（树级 op）时：`Tree` 成员 → 该树最小的 `Instance` 成员 → 最小的绑定实体 →
`Tree(tree)`。「最小」= 按 id 序最小，配合 `BTreeSet` 迭代顺序，保证确定性。

若 op 解析出的主体**不在**本轮 `subjects` 里，`preview` 直接返回
`InterestError::UnclassifiedWork(target)` 而不是静默跳过：静默跳过会让这些 op 被
永久挡住，属于难查的饥饿 bug。这是 caller 违反了「op 只能来自裁剪后的视图」约定，
应当在规划阶段立刻失败。

## 8. 预算与失败（fail-closed）

```rust
InterestGridBounds::new(max_subjects: usize, max_work: usize, max_pending: usize)
InterestGridBounds::DEFAULT == new(4096, 4096, 512)
validate() -> Result<(), InterestError>   // 每项 >= 1，否则 InvalidBound { kind, requested }
```

| 界 | 含义 | 默认 | 超限错误 |
|---|---|---|---|
| `max_subjects` | 单连接被跟踪主体的上界（`BTreeMap` 项数） | 4096 | `LimitExceeded { kind: Subjects, … }` |
| `max_work` | 单 tick 有改动的主体数上界 | 4096 | `LimitExceeded { kind: Work, … }` |
| `max_pending` | 单 tick 被降频挡住的主体数上界 | 512 | `LimitExceeded { kind: Pending, … }` |

全部检查在 `preview` 内、**在构造返回值之前**完成：超限即 `Err`，`self.subjects`
一个字都不改。`commit(preview)` 只安装已经算好的 `InterestPreview`，它不做校验，也不会
失败；因此「失败 → 零副作用」是结构性保证，而不是靠调用方小心。

`preview_snapshot`（重同步用）同样过 `max_subjects` 检查，但**不**过 `max_work` /
`max_pending`：一次全量快照本来就会把每个主体都标记为已放行，没有「待发」概念。

`plan` / `resync` 中，`grid.preview` 的错误经 `ReplicationError::Interest` 冒泡，
且发生在 `self.scene` / `self.residency` / `self.filter` 任何改动之前，连接状态完全
不变，可以安全重试。

## 9. wire：零改动

**没有新增帧、没有新 kind、没有升协议版本。** 理由：档位是**服务端单方的调度决策**，
客户端看到的始终是「合法的增量帧」，它无从知道也不应知道服务端为什么这一帧少了某个
主体——既有解码器（`ResidencyChunkAssembler` / `SceneTreeChunkAssembler`）对「本 tick
没到的主体」本来就只当作「暂时没变化」，而这正是事实：客户端拿到的是最新状态，只是
更新得更晚一些。

旧版本读取路径的处置：**无需处置**。旧客户端继续按既有版本字节解码，帧格式与语义
（增量 = 自上次该连接确认的基线起的变化）完全不变；唯一的差别是变化到达得更晚，
且永远是**更晚且最新**的值，而不是旧值。

若未来要让客户端知道降频（例如做插值/预测补偿），那必须作为**新 kind 或新版本**单独
提案，且要给出旧版本读取路径的明确降级行为；本切片不做，也不预留半成品字段。

## 10. 确定性

- 距离只由整数决定：`nearest_distance_squared` 的 i128 平方距离，无浮点、无 `as` 截断。
- 档位划分只由 `(距离, previous tier)` 决定；`previous` 来自上一轮的确定性状态。
- 容器一律 `BTreeMap` / `BTreeSet`，遍历顺序 = key 序，不依赖哈希。
- `stagger_of` 是纯整数函数，不读指针、不读端序、不读时间。
- 同一输入两次跑逐字段相同：`two_identical_runs_are_field_identical` 比对两次完整
  `Trace`（每 tick 的帧数、字节数、`rate_limited_ops`、发出的变体版本序列）。

## 11. 实测证据

测试夹具：观察者 `enter = 500`（滞回 20）；环 `Critical = (60, 80)`、`Near = (200, 240)`、
`Far = (400, 470)`；频率 `Critical = every_tick()`、`Near = (period 4, phase 0,
max_silence 8)`、`Far = (period 8, phase 0, max_silence 16)`；主体是边长 10 的 AABB。

### 11.1 远档：连续改 5 次只发 1 次，且发第 5 次的值

主体在 `x = 300`（距离 295，Far）。tick 2..=6 依次把持久化变体改成 2/3/4/5/6：

- 降频开启：**1 帧**，落在 tick 9，负载 = 变体 `6`，**60 B**。
- 降频关闭：5 帧（tick 2..=6），**300 B**（每帧 60 B）。
- 节省 240 B = **80%**，帧数 5 → 1（**5×**）。
- 被挡住的 tick 数 = 7（tick 2..=8 全部计入 `rate_limited_ops`）：因为基线不前移，
  改动每 tick 都被重新提出、每 tick 都被挡回，直到放行。

### 11.2 近档：28 次改动 → 7 帧

主体在 `x = 150`（距离 145，Near），tick 2..=29 连续 28 次改动：

- 降频开启：7 帧（tick 5/9/13/17/21/25/29，间隔恰为 `period = 4`），**427 B**。
- 降频关闭：28 帧，**1708 B**。
- 节省 1281 B = **75%**，帧数 28 → 7（**4×**）。

### 11.3 Critical 不受影响

同一 28 次改动、主体在 `x = 10`（距离 5，Critical）：28 帧、**1708 B**，与关闭降频
逐字节相同（`Critical` 就是 `every_tick()`，闸门必然全放行）。

### 11.4 静默上界

- Far 主体在 tick 2..=41 持续 20 次改动：放行 tick 9（或按 stagger 至多 17），
  下一次至多 +16；两次间隔断言 `<= max_silence`，首次间隔 `<= max_silence`。
- Near 主体 28 次连续改动：每次间隔 `>= period(4)` 且 `<= max_silence(8)`。

## 12. 多维质量评估（CODE_RULES §12）

### 12.1 逐维现状

| 维度 | 现状 | 依据 |
|---|---|---|
| 性能 | **满足** | `preview` 每连接每 tick 一次 `BTreeMap` 遍历 + 三次整数比较；无堆分配（`subjects`/`worked`/`admitted` 三个 `BTreeSet`/`BTreeMap` 按需增长，规模由 `max_subjects` 封顶）；无锁；无 panic 路径；`stagger` 为 `const fn`，可编译期求值 |
| 效果 | **满足** | 降频后发出的永远是**最新**状态（基线不前移 + 重算），不是排队旧状态；`Ignored` 仍留在 AOI 内，不产生假「离开」；离开通知与 prefetch 不被降频 |
| 易用性 | **部分** | 挂载只需 `connection.set_interest_grid(InterestGrid::new(config, bounds)?)`，不挂则行为与从前逐字节相同（`grid: Option<InterestGrid> == None` 时 `rate_gate` 直接返回 `Ok(None)`）；合理默认值 `InterestGridBounds::DEFAULT`。缺口：没有「按档位一键预设」的构造器，调用方要自己拼 `TierRates` |
| 易维护性 | **满足** | 新文件单一职责（只做档位与放行判定），`aoi.rs` 只加了一个主体解析函数并把距离函数提为 `pub(crate)`，`bandwidth.rs` 只加了一个过滤点与两处 commit；错误变体按域独立成 `InterestError`，不合并不复用 |
| 易拓展性 | **部分** | 档位固定为四档（`UpdateTier` 是封闭枚举），新增档位需要同时改 `ALL`/`rank`/`is_replicated`/`classify` 与 `TierRates`。这是刻意取舍：档位数是协议级策略参数，不是扩展点 |
| 易迭代性 | **满足** | 设计文档 + `version/v0.1.0.md` 续记；wire 零改动所以无迁移成本；`set_interest_grid` / `clear_interest_grid` 可运行时开关，便于灰度对比 |
| 健壮性 | **满足** | 全链路 `Result`，无静默吞错；`InvalidTierRadius` / `InvertedTierHysteresis` / `TierBandsOverlap` / `InvalidPeriod` / `PhaseOutOfRange` / `InvalidMaxSilence` / `CriticalTierNotImmediate` / `TierRateNotIncreasing` / `InvalidBound` / `LimitExceeded` / `DuplicateSubject` / `UnclassifiedWork` 十二个变体各自携带被拒的值；超界在改状态前返回（fail-closed）；时钟回退不 panic 只是不发；17 个确定性单元测试 |
| 安全 | **满足** | 零 `unsafe`（crate 级 `#![forbid(unsafe_code)]`）；零 `unwrap/expect/panic!/todo!/println!`；所有半径平方用 `i128::checked_mul`，溢出按「不在环内」降级；除零路径（`period == 0`）在构造期就报错，`admits` 内不再需要守卫 |

### 12.2 关键取舍与理由

1. **宁可少发，不可发旧**：选择「不排队 + 基线不前移 + 每 tick 重算」，代价是闸门期间
   `offered_ops` 每 tick 重复计算同一批 op（§11.1 里那条「7 个 tick 全部 rate limited」
   就是这个代价的可见形式）。接受，因为正确的替代方案（真排队）需要额外的有界队列、
   陈旧检测与版本淘汰，复杂度远高于收益。
2. **四档封闭而非可配置档数**：牺牲易拓展性换「档位语义可被测试穷举」。四档已经覆盖
   「贴脸/近场/远场/不看」这一现实分层；真要分五档，那是一次策略变更，值得单独立项。
3. **`Ignored` 不退出 AOI**：牺牲一点内存与 AOI 名额，换「不因降频伪造离开事件」。
   AOI 与复制半径解耦后，`pin/unpin` 与伪 Remove 判定的既有语义完全不受影响。
4. **`LeaveNotification` / `SpeculativePrefetch` 绕过闸门**：牺牲一点可预期的节省，
   换「摧毁一定送达」与「预热不被拖慢」。这两类 op 在 `select` 里本来就有独立待遇，
   闸门对它们做任何事都只会引入语义 bug。
5. **`UnclassifiedWork` 报错而非跳过**：牺牲一点调用方的容错，换「饥饿 bug 立刻暴露」。
   静默跳过会让一批 op 永远发不出去，且只在线上表现为「某些东西不更新」。

### 12.3 已知未覆盖项（PLANNED）

- **按弧长/视角加权的档位**：目前只用距离。观察者 `AoiCone` 已经有锥体，把「在视锥内」
  提升一档是自然的下一步，但需要先定义「锥内降档回滞」的语义，本轮不做。
- **档位的自适应调整**：例如按客户端实际帧率或丢包率自动放大 `near.period`。需要先有
  线上观测口径，本轮只提供显式配置。
- **跨连接共享的档位缓存**：多个观察者重合时，每个连接各判一次。当前规模（`max_subjects
  = 4096`）下不是热点；若成为热点，可引入「按 (主体, 档位边界) 的记忆化」。
- **`preview` 的 `worked` 构造是 O(op 数)**：树级 op 要过一次 `replication_subject`
  （其中 `bound_entity` 会遍历该树绑定）。绑定数受场景树实例数约束，未做单独基准。

## 13. 决策记录

| 决策 | 选择 | 备选 | 理由 |
|---|---|---|---|
| 降频状态存放位置 | `ConnectionReplication.grid: Option<InterestGrid>` | 放进 `AoiFilter` / 放进 `AoiReplicationHub` | 档位是**每连接**状态（不同观察者位置不同），`AoiFilter` 只管成员集，hub 层没有连接内状态 |
| 待发语义 | 派生量 `worked - admitted` | 显式有界队列 | 队列必然引入陈旧检测与淘汰；派生量天然只有「最新」 |
| 闸门位置 | `select` 之前 | `select` 之中 / 之后 | 之前才能保证「预算推迟不回流成档位变化」，且 `select` 的贪心仍按原优先级工作 |
| 累计计数 | 新增 `rate_limited_ops` | 复用 `deferred_ops` | 两者成因完全不同（时间窗口 vs 字节预算），合并会让线上归因不可分 |
| wire | 不动 | 新增「降频通知」kind | 客户端无需知情：它拿到的始终是合法增量，只是更晚且最新 |
| 距离函数 | 复用 `aoi::nearest_distance_squared`（提为 `pub(crate)`） | 在 `interest.rs` 重写一份 | 两份距离口径迟早分叉；`aoi.rs` 的口径已经是 i128 平方距离 |
