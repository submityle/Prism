# 跨消费者驻留预算仲裁

日期：2026-12-31

## 权威与用途

`prism_world_residency::BudgetArbiter` 是本 crate 里唯一的**跨消费者**字节预算仲裁器。它不拥有任何资产、不发起 IO、不释放内存：输入是「本轮各租户请求量 + 当前持有量 + 全局容量」，输出是「每个租户本轮获批多少、需要驱逐多少」，全部为整数。

它解决的问题是多消费者各自为政。本 crate 里 HLOD 各级、地形 morph、场景树、散布都声明了一份「我要多少字节/多少个槽」的诉求，而 `hlod_streaming.rs` 的四项预算（cluster / transition / request / work）只约束**单个消费者自己**的一次 `plan` 调用。于是当多个消费者共享同一个驻留预算时，实际策略是「先到先得」：先提交的一方拿满，后到的一方只能等别人释放，且没有任何公平性保证，也无法在配置期发现「这个组合根本装不下」。仲裁器把这件事变成一个可判定的问题。

本层不替换 `hlod_streaming` 的四项预算，也不改变其语义：仲裁只负责切蛋糕，切法通过 `TenantBudget` 交给消费者自己的预算类型（见「可插拔点」）。

## 契约：四个数 + 一个权重

租户（消费者）在注册时声明（`src/budget.rs:158`）：

| 字段 | 含义 | 构造期校验 |
| --- | --- | --- |
| `key` | 稳定身份，同时是输出排序键与留数 tie-break 键 | 唯一；重复返回 `DuplicateTenant` |
| `floor` | 最小保障：每轮无条件预留，且驱逐时不越过它 | `≤ ceiling`、`≤ target` |
| `target` | 期望：达到即停止索取；保证量按它封顶 | `≥ 1`、`≤ ceiling` |
| `ceiling` | 硬上限：任何一轮都不得超过 | `≥ 1` |
| `weight_milli` | 定点权重（per-mille），`1_000` 为一份 | `≥ 1`（0 无残余分配语义，拒绝） |

两个派生量是整个设计的支点（`src/budget.rs:191`、`:200`）：

```text
reserve(t)   = max(floor, 1)                 // 零 floor 仍预留 1 单位
guarantee(t) = min(target, reserve(t))       // 无饥饿保证的实际下限
```

`reserve` 取 `max(floor, 1)` 而不是 `floor`，是「零 floor 不等于可饿死」这一条的直接编码：地板为 0 只表示「尽力而为」，不表示「本轮可以给 0」。代价是注册期的不变量比直觉更严——

```text
Σ reserve(t) ≤ capacity        // 而不是 Σ floor(t) ≤ capacity
```

因为每个零 floor 租户也占 1 单位。这条在 `BudgetArbiter::register`（`src/budget.rs:621`）里检查，超了返回 `ReserveOverCapacity { floors, reserve, capacity }`，三个值都带出来，让人能立刻看出是「地板之和超了」还是「地板没超但 1 单位兜底把它顶超了」。

## 一轮的四个阶段

`arbitrate`（`src/budget.rs:671`）是 `(&self, round, requests) -> Result<BudgetPlan, Error>`，无内部状态推进，因此可重放：

| 阶段 | 动作 | 说明 |
| --- | --- | --- |
| ① 准入与归一 | 校验轮次、work 上界、请求表；按 `key` 排序匹配 | 任何一条不满足即返回错误，**不分配任何结果** |
| ② 预留 | `grant = min(cap, guarantee)`，其中 `cap = min(request, ceiling)` | 无条件，先于任何权重计算 |
| ③ 加权水填 | 残余 `capacity - Σ预留` 按 `weight_milli` 分配，饱和者溢出到下一 sweep | 整数除法 + 最大余数；至多 `n` 次 sweep |
| ④ 驱逐建议 | `retained = max(granted, min(held, floor))`，`evicted = held - retained` | 只减不增；不把持有量压到 floor 以下 |

阶段 ① 的顺序是有意的：先查 `round < max_rounds`，再查 `arbitration_work_bound(租户数) ≤ max_work`，再匹配请求表。work 上界检查发生在**任何** `Vec` 分配之前，所以「work 不够」这一失败不会留下半份计划。

## 五条不变量与钉住它们的测试

`text/unit/budget.rs`（21 项，`cargo test` 中以 `budget_tests::` 前缀出现）：

| 不变量 | 测试 | 证据 |
| --- | --- | --- |
| a. 总批准 ≤ 全局容量 | `total_grant_never_exceeds_capacity_and_stays_inside_each_contract` | 5 种容量 × 6 种请求 × 6 种持有量全组合（180 次），每条断言 `granted ≤ capacity`、`granted == Σ allocation.granted`、`residual == capacity - granted` |
| b1. 每租户 ≤ ceiling | 同上 + `floor_is_honoured_under_unbounded_competing_requests` | 断言 `granted ≤ min(request, ceiling)`；上例中三租户实际 234 / 333 / 433，均在 450 天花板内 |
| b2. 容量允许时 ≥ floor | `floor_is_honoured_under_unbounded_competing_requests` | 地板 100/200/300 在三方满额请求下逐条满足，且 `plan.granted == 1000`、`residual == 0`（容量用满） |
| b3. 地板和超容量在配置期拒绝 | `registration_rejects_reserve_over_capacity_before_any_pass`、`reserve_counts_a_best_effort_tenant_as_one_unit` | 7 个 floor=100 的租户在 capacity=700 下通过，第 8 个返回 `ReserveOverCapacity { floors: 800, reserve: 800, capacity: 700 }`；capacity=3 时第 4 个零 floor 租户被拒（`floors: 0, reserve: 4`），证明兜底 1 单位真的计入 |
| c. 无饥饿 | `a_persistent_tenant_is_guaranteed_its_minimum_in_one_round`、`a_best_effort_tenant_still_receives_one_unit_every_round` | 见下节；连续 65 轮断言弱租户每轮 ≥ guarantee，且每轮容量仍被用满 |
| d. 残余按权重分配且不超剩余 | `residual_is_shared_by_fixed_point_weight`、`a_demand_saturated_tenant_spills_its_share_to_the_next_sweep`、`idle_tenants_never_consume_capacity` | 400 容量下 2:1:1 权重得 200/100/100（Σ=400）；饱和租户停在 50 后余量 250 全给另一方；空闲租户拿 0 |
| e. 两次仲裁逐位相同、注册顺序无关 | `arbitration_replays_bit_identically_and_ignores_registration_order` | 同输入两遍 `BudgetPlan` 与 `digest()` 相等；按 key 正序注册与按 30/10/20 乱序注册 + 乱序请求表，结果与 digest 仍相等；输出序列 `[10, 20, 30]` |
| 驱逐不越 floor | `eviction_ladder_never_pushes_holdings_below_the_floor`、`holdings_above_a_shrunk_capacity_are_fully_released` | 持有 500 / ceiling 200 / floor 100：`retained=100, evicted=400, over_ceiling=300, over_grant=100`；持有 50（低于 floor）时 `evicted=0`，驱逐从不把租户抬高 |

## 无饥饿的闭式上界：1 轮

```text
GUARANTEE_ROUNDS_UPPER_BOUND = 1
```

论证只有一句：阶段 ② 是无条件的，而 `Σ reserve ≤ capacity` 是**注册期**成立的不变量（阶段 ② 之前就已被 `register` 拒绝过任何违反它的配置），所以任何一个 `request ≥ guarantee` 的租户在**本轮**就能拿到 `min(cap, guarantee) = guarantee`，与其它租户请求多少无关，也与上一轮的持有量、记账历史无关。

这条上界不依赖轮转，是刻意选择的：轮转方案需要跨轮状态（谁上一轮被牺牲），而跨轮状态会直接打破不变量 e（同输入两遍未必逐位相同）。用 1 单位的 `reserve` 兜底换掉整套轮转，代价是每个租户每轮多占 1 单位容量——在 4 租户下是 4 单位，可忽略。

测试构造：capacity=1000，加上一个 floor=10 / target=20 / ceiling=20 / weight=1 的小租户和四个 floor=1 / target=1000 / ceiling=1000 / weight=10000 的「霸凌者」，全部请求 `u64::MAX`。小租户的权重份额是 `986 × 1 / 40001 < 1`，按权重它一分钱也拿不到；但预留阶段先给了它 10，于是连续 65 轮每轮都 ≥ 10。霸凌者拿到 248/248/247/247，容量仍然 1000 用满。

零 floor 的租户走同一条路径（`a_best_effort_tenant_still_receives_one_unit_every_round`）：capacity=64，一个 floor=0 / target=1 / ceiling=1 的小租户对两个 weight=10000 的租户，连续 64 轮每轮恰好 1 单位。

## 定点加权与整数留数

残余分配（`fill_residual`，`src/budget.rs:783`）全整数，无浮点：

```text
ideal_i   = (remaining × weight_i) / Σweight      // u128 中间量
remainder = (remaining × weight_i) % Σweight
```

乘法提升到 `u128` 再落回 `u64`，避免 `remaining × weight` 在 64 位上溢出；即使 `capacity` 取 `u64::MAX`、权重取 `u32::MAX`，乘积也在 `u128` 内。

整数除法的留数按**最大余数**分配，平手时按 `key` 升序——这是不变量 e 的第二个支点：如果平手时按 `active` 的下标（即遍历顺序）分配，输出就会随请求表的输入顺序变化。例：capacity=400，三租户 floor=0、weight=2000/1000/1000，预留各 1 单位后残余 397，`ideal` 为 198 / 99 / 99，余数 1 给 `remainder` 最大的第一家（`397×2000 % 4000 = 2000`，其余两家各 1000），得 199，最终 200 / 100 / 100。

饱和溢出：某个租户在 sweep 内拿到的量小于 `ideal` 时，本 sweep 被标记 `capped`，剩余容量进入下一 sweep 只由仍未饱和者重分。每次 sweep 要么满足所有仍饥饿者、要么至少饱和一个，因此至多 `n` 次，这一点同时给出 work 上界（下节）。测试 `a_demand_saturated_tenant_spills_its_share_to_the_next_sweep` 是两 sweep 的最短例子：capacity=300，A 停在 50，B 拿到 250。

## 驱逐阶梯

`TenantAllocation`（`src/budget.rs:318`）把「该释放多少」拆成两段，因为这两段的可协商程度完全不同：

| 字段 | 定义 | 性质 |
| --- | --- | --- |
| `retained` | `max(granted, min(held, floor))` | 本轮之后允许保留的字节 |
| `evicted` | `held - retained` | 总共要释放的字节 |
| `over_ceiling` | `min(held - ceiling, evicted)` | 超过硬上限的部分：**不可协商**，必须释放 |
| `over_grant()` | `evicted - over_ceiling` | 超过本轮获批但不超 ceiling 的部分：软请求，可延后 |

`over_ceiling` 用 `saturating_sub` 且与 `evicted` 取 `min`，所以当持有量低于 ceiling 时它恒为 0，而持有量高于 ceiling 时它不会超过实际需要释放的量。调用方可以据此排优先级：先释放 `over_ceiling`（欠账已越线），再按需释放 `over_grant`（只是本轮没批）。

两条边界被单独钉住：

- 持有量低于 floor 时 `evicted == 0`——驱逐永远只减不增，不会为了「凑够 floor」而反向要求分配。
- 容量被调小后（`holdings_above_a_shrunk_capacity_are_fully_released`），持有 10_000 / floor 10 / ceiling 100 在 capacity=100 下得 `granted=10, retained=10, evicted=9_990, over_ceiling=9_900, over_grant=90`。

## 三个维度的 fail-closed

`BudgetArbiterConfig`（`src/budget.rs:248`）是 `new(capacity, max_tenants, max_rounds, max_work)`，三个上限都**拒绝**而不是**截断**：

| 维度 | 触发点 | 错误（带被拒值） |
| --- | --- | --- |
| 租户数 | `register` 第 `max_tenants + 1` 个 | `TenantLimit { limit, registered }` |
| 轮次 | `arbitrate(round ≥ max_rounds)` | `RoundLimit { round, limit }` |
| work | `arbitration_work_bound(n) > max_work`，在分配之前 | `WorkLimit { required, limit }` |

此外请求表必须与租户集合**一一对应**：数量不符 `RequestCountMismatch { requests, tenants }`、重复键 `DuplicateRequest { key }`、未知键 `UnknownRequest { key }`。三条错误都把具体数字/键带出来，而不是笼统的 `InvalidInput`。

配置错误（`TenantConfigError`，`src/budget.rs:100`）在构造期按固定顺序拒绝，顺序本身也是契约的一部分（先 `ZeroCeiling`、`ZeroTarget`、`ZeroWeight`，再 `FloorAboveCeiling`、`TargetAboveCeiling`、`FloorAboveTarget`），这样同一份错误配置永远得到同一个错误。六个分支各有一条测试断言。

## 可插拔点：`TenantBudget`

仲裁结果要能喂给已有选择器而不改其语义，插槽是一个单方法 trait（`src/budget.rs:538`）：

```rust
pub trait TenantBudget: Sized {
    fn fit_to_grant(base: Self, granted: u64, units_per_work: u64) -> Option<Self>;
}
```

对 `HlodStreamingBudget` 的实现（`src/budget.rs:549`）只**收窄** `max_work`，其它三项预算原样保留：

- `units_per_work == 0` 或 `granted / units_per_work == 0` → `None`，即「没预算就别发请求」；
- 否则 `max_work = min(granted / units_per_work, base.max_work)`——`min` 保证插上仲裁器绝不会让消费者做比作者配置更多的活；
- 结果对 `granted` 单调不减（测试逐点验证 100→1600 五档）。

端到端证据 `narrowed_hlod_budget_defers_work_the_grant_cannot_pay`：单个 cluster、单级、`level_work = [40]`、视点在原点（`enter_distance = 0`）。授予 20 单位、`units_per_work = 1` 时 `max_work = 20 < 40`，未改动的 `HlodStreamingSelector::plan` 返回 0 条请求、`deferrals.work == 1`、该级仍无槽位；同一 selector 换成 100 单位授予后立刻产出 1 条 `Load`，账本落到 `Requested`。也就是说仲裁结果是通过既有 API 生效的，`hlod_streaming.rs` 一行未改。

## work 计数公式与实测

```text
ARBITER_BASE_WORK      = 8     // 调用建立 + 限额校验
WORK_PER_TENANT        = 24    // 归一、预留、驱逐建议，每租户
WORK_PER_SWEEP_SLOT    = 12    // 每次 sweep 的每租户槽位

arbitration_work_bound(n) = 8 + 24n + 12n²
```

`12n²` 来自上节的性质：一次 pass 至多 `n` 次 sweep、每次覆盖至多 `n` 个租户槽位。`n = 8` 时为 **968**，`n = 0` 时为 8。这个值是**前置**检查的上界，不是事后统计：`BudgetPlan.work` 报的是实际 `tenants` 与 `sweeps`，因此实际 `units() ≤ bound`，测试 `work_bound_is_closed_form_and_never_exceeded_by_a_pass` 同时断言上界公式、实际值不超界、以及 `worst_case_work()` 等于公式。

实测（**debug 口径**，`opt-level = 0` + debug assertions，`CARGO_PROFILE_DEV_DEBUG=0` 只是去掉调试信息）：

```text
arbiter: 8 tenants x 1000 rounds in 11.130041ms (11130 ns/pass, 296000 charged work units, digest 66ee9d9687aa6f00)
```

即单 pass 约 11.1 µs（8 租户、capacity=2000、全部满额请求），每 pass 实际计入 296 work 单位（8 + 192 + 1×96，只用了 1 次 sweep 就分配完整个残余）。这个数字的诚实读法：11 µs 是 8 租户的**单线程 debug** 成本，且每 pass 分配 2 个 `Vec`（`grants`/`allocations`）与 1 个 `Vec<BudgetRequest>`；release 下未实测，不宣称倍数。对「每帧一次」的调用频率而言这远低于噪声，但它是 O(n²) 的上界而非 O(n)，租户数上到几百时应当按公式核算 `max_work` 而不是按经验值。

## 复现入口

```sh
export CARGO_TARGET_DIR=/private/tmp/prism-t-arbiter CARGO_PROFILE_DEV_DEBUG=0 \
       CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2
cargo test -p prism_world_residency --offline
cargo fmt -p prism_world_residency -- --check
cargo clippy -p prism_world_residency --offline
cargo clippy -p prism_world_residency --all-targets --no-deps --offline -- -D warnings
```

当前实测：lib 单测 **209** 通过（其中本切片 `budget_tests` **21** 项）、`scatter_brush_index` 16 通过、doc-test 1 通过；`cargo fmt --check` 退出 0；clippy 在 `-D warnings` 下零告警（含 `--all-targets`）。

## 八维评估

| 维度 | 结论 | 依据 |
| --- | --- | --- |
| 性能 | 满足 | 单 pass 至多 `n` 次 sweep，work 有闭式上界 `8 + 24n + 12n²` 且前置校验；全整数、无浮点、无排序放大（输出与输入均按 `key` 有序）；8 租户 × 1000 轮 debug 实测 11.13 ms |
| 效果 | 满足 | 五条不变量逐条有测试；无饥饿上界为 1 轮且是注册期不变量而非运行时巧合；驱逐建议两段式，`over_ceiling` 可区分不可协商与软请求 |
| 易用性 | 部分 | 构造期拒绝并带出被拒值（6 个 `TenantConfigError` 分支、9 个 `BudgetArbiterError` 变体）；但调用方仍需自己提供 `units_per_work` 换算，且必须每轮为**所有**租户各交一条请求（含请求量为 0 的），漏交会被 `RequestCountMismatch` 拒绝 |
| 易维护性 | 满足 | `arbitrate` 是不推进内部状态的纯函数，算法只有一条路径，没有「快路径/慢路径」双实现；`digest()` 让回归可以只比对 `u64` |
| 易拓展性 | 满足 | `TenantBudget` 是单方法插槽，新消费者只需实现 `fit_to_grant` 并注册契约；已为 `HlodStreamingBudget` 落地并有端到端测试 |
| 易迭代性 | 部分 | 权重语义固定为 per-mille 静态值，没有「按上一轮实际使用量回馈权重」的机制；如需动态权重，必须在外部算好后重注册——注册期不变量依赖 `weight_milli ≥ 1` 的静态性，动态化会牵动不变量 b3 的证明 |
| 健壮性 | 满足 | 三维（租户数 / 轮次 / work）fail-closed，且 work 检查在任何分配之前；`u128` 中间量与 `saturating_*` 消除溢出；请求表一一对应校验消除漏交与错配 |
| 安全 | 满足 | crate 级 `#![forbid(unsafe_code)]`；`src/budget.rs` 零 `unwrap` / `expect` / `panic!` / `todo!` / `println!`（仅测试与 `Instant` 计时用到 `std`）；全部结构体 `Debug + Eq`，`Display` 只用于错误 |

关键取舍：**用每租户 1 单位的预留兜底换掉了跨轮轮转**，理由是不变量 e（逐位可重放）比「单位容量利用率」更值钱，而 1 单位的固定成本随租户数线性增长、在最坏情况（`n = capacity`）下才真正咬人；`Σ reserve ≤ capacity` 在注册期就把这种配置拒掉，所以运行期不会退化。

## 边界

- **不接线真实分配器**：输出是数字，不做 `alloc` / `free`，不持有资产句柄。真正的字节账在调用方（或未来的 arena）。
- **不含 IO 完成事件**：`held` 由调用方每轮喂入；完成回填与延迟回收仍在 `hlod_streaming` 的 `mark_ready` / `Release` 路径上。
- **不做跨轮预测**：没有趋势外推、没有折扣因子、没有预取提前量，单轮贪心 + 静态权重。理由是确定性优先，且调用方需要可枚举、可解释的每轮结果。
- **无 urgency / 优先级维度**：契约里只有 floor / target / ceiling / weight。突发高优先级请求（例如镜头瞬移导致的必装资源）不在本层表达，需要调用方自行把它折算成临时 floor 或独立预算。
- **不含 CPU / GPU 双预算**：`capacity` 是一维总量。若同一资产同时在两侧驻留，需要调用方合并成一个口径喂入，或建两个 arbiter。
- **未做 release 实测**：只在 debug 口径量过（11.13 ms / 1000 轮），release 的数字与 `Vec` 复用（`&mut` 传入 scratch）留下的优化空间都未验证。
