# 帧驻留阶段的后端适配器：把 `ResidencyBackend` 接到 HLOD 句柄表上

日期：2026-12-31。版本：`pkg/prism_world_runtime` v0.1.0（feature `frame_residency`）。适用引擎：Prism（Rust workspace，edition 2024）。
状态：**SHIPPED**（新增 `src/frame_residency_backend.rs` 855 行、`text/unit/frame_residency_backend.rs` 23 条测试全绿；默认基线 224 条不变；`prism_world_frame` 零改动）。

`prism_world_frame` 的驻留阶段（`residency_stage.rs`）把一帧的驻留计划算得很干净，但它只有 trait 没有后端：`ResidencyBackend` 的四个方法一直由调用方自己实现。运行时这边早就有一张真实句柄表（`hlod_provider.rs` 的 `HlodResidencyProvider` + `HlodDisplayLedger`），却和帧的账各记各的。本页记录这条缝怎么焊上：三个方法各自的映射、为什么顺序只能是「取句柄→装槽→释放」、投影与帧末为什么必然不同、共享句柄为什么不许失败，以及哪些事本片**没有**做（§9.2）。

## 1. 问题：两本账必然漂移

驻留阶段的契约与 HLOD provider 的契约是同一件事的两种说法：

| 阶段要的 | provider 已有的 |
|---|---|
| `declare(key) -> bytes` | `HlodProxyReader::declared_bytes(key)`，且 `begin_load` 会按它预留 |
| `acquire(key) -> handle`（幂等） | `load(key) -> HlodLoadOutcome{Loaded,Reused}`，已驻留时返回 `Reused` |
| `release(handle)` | `unload(key)` / `defer_unload(key)` / `drain_unloads()` |
| `usage() -> (handles, bytes)` | `usage() -> HlodProviderUsage` |

如果宿主自己再记一本（帧侧一个 `HashMap<key, handle>`，运行时侧一个 provider），两份记账会以三种方式漂移：帧以为释放了而 provider 仍驻留；provider 因共享引用拒绝 `unload`（`StillReferenced`），帧把它当硬失败炸掉整帧；投影按帧侧算、读回按 provider 算，`Overspend` 在正确的帧上误报。

因此本片不给第二条加载路径，而是让帧的后端**就是**那张句柄表：一个 key 空间、一条 `load` 路径、一个引用计数真相。

## 2. 结构与 API

`src/frame_residency_backend.rs`（855 行，feature `frame_residency = ["dep:prism_world_frame"]`，不要求 `std`）：

```rust
pub const fn asset_key(key: ResidencyKey) -> HlodAssetKey;        // :82  cluster/level 一一对应
pub const fn residency_key(key: HlodAssetKey) -> ResidencyKey;    // :88  反向，保证无损
pub fn provider_budget_for(limits: ResidencyLimits) -> HlodProviderBudget;  // :105 见 §5

pub struct FrameResidencyBackend<R: HlodProxyReader> { /* :284 */ }
impl<R: HlodProxyReader> FrameResidencyBackend<R> {
    pub fn new(reader: R, limits: ResidencyLimits) -> Self;                  // :305
    pub fn from_provider(provider: HlodResidencyProvider<R>) -> Self;         // :317
    pub fn provider(&self) / provider_mut(&mut self) / reader(&self) / reader_mut(&mut self);
    pub fn counters(&self) -> FrameResidencyCounters;                        // loads/reuse_hits/releases/deferred/drained/unknown_handles
    pub fn held_len(&self) -> usize;   pub fn held_keys(&self) -> impl Iterator<Item = HlodAssetKey> + '_;
    pub fn handle(&self, key: HlodAssetKey) -> Option<HlodProxyHandle<R::Geometry>>;  // 消费方克隆
    pub fn token_of(&self, key: HlodAssetKey) -> Option<ResidencyHandle>;
    pub fn visible(&self, cluster: u64) -> Option<VisibleSlot>;  pub fn visible_levels(&self) -> Vec<(u64, u32)>;
    pub fn deferred_len(&self) -> usize;                                      // :406
    pub fn provider_usage(&self) -> HlodProviderUsage;
    pub fn drain_unloads(&mut self) -> HlodUnloadDrain;                      // :422
    pub fn publish(&mut self, switches: &[ResidencySwitch]) -> Result<(), FrameResidencyError>;  // :442
    pub fn verify_no_gap(&self) -> Result<(), FrameResidencyError>;          // :491
}
impl<R: HlodProxyReader> ResidencyBackend for FrameResidencyBackend<R> { /* :554 */ }

pub enum FrameResidencyError { Read, Provider, UnknownHandle, MismatchedHandle, Gap, ArithmeticOverflow }
pub enum FrameResidencyHostError { Stage(ResidencyStageError<FrameResidencyError>), Publish { cause, retained } }

pub struct FrameResidencyHost<R: HlodProxyReader> { /* :746 */ }
impl<R: HlodProxyReader> FrameResidencyHost<R> {
    pub fn new(reader: R, limits: ResidencyLimits) -> Self;
    pub fn from_backend(backend: FrameResidencyBackend<R>, limits: ResidencyLimits) -> Self;
    pub fn stage(&self) / stage_mut(&mut self) / backend(&self) / backend_mut(&mut self);
    pub fn frames(&self) -> u64;  pub fn usage(&self) -> ResidencyUsage;
    pub fn visible(&self, cluster: u64) -> Option<VisibleSlot>;  pub fn visible_levels(&self) -> Vec<(u64, u32)>;
    pub fn drain_deferred(&mut self) -> HlodUnloadDrain;
    pub fn advance_frame(&mut self, frame: u64, demand: &ResidencyDemand)
        -> Result<ResidencyStageReport, FrameResidencyHostError>;            // :834
}
```

`FrameResidencyError` 的 `code()` 是稳定串：`frame_residency_read|_provider|_unknown_handle|_mismatched_handle|_gap|_overflow`；`published()` 恒为 `None`，因为「已发布多少树」只有阶段自己知道（`ResidencyStageError::published` 会补上）。`FrameResidencyHostError` 直接转发阶段的 code，`Publish` 用 `frame_residency_publish`。

## 3. 三个方法的映射

| 阶段方法 | 这里的实现 | 位置 | 关键契约 |
|---|---|---|---|
| `declare(key)` | 已驻留 → `handle.byte_len()`；否则 → `reader.declared_bytes(key)` | :569 | 投影与读回同源：已驻留答真实字节，新 key 答 reader 上限，provider 在 `begin_load` 时按它预留，超声明直接拒，不会「先读爆预算」 |
| `acquire(key)` | 已驻留 → 直接返回旧 token（`reuse_hits +1`，零读）；否则 `provider.load(key)` → 校验 `handle.key()==key` → 铸 token 存入 `held`/`by_token` | :588 | 幂等（同 key 同 token、无第二次读）；`MismatchedHandle` 拦住 provider 把两个帧 key 别名到一份 payload 的唯一形状 |
| `release(token)` | token → key；`references() > 2` ⇒ `defer_unload`（`deferred +1`），否则 `unload`（`releases +1`）；`unload` 返回 `StillReferenced` 时回退到 `defer` | :623 | 共享句柄**不是**错误：provider 的驻留表自己占一个 `Arc` 引用，`references()==2` 才表示「没人看得见」，可以销毁 |
| `usage()` | 只数本后端 `held` 表 | :653 | 帧末口径：消费者仍持有的 payload 不算这一帧的驻留，共享 provider 也不得凭空造 `Overspend` |

`publish` / `verify_no_gap` 不在 trait 里，是宿主的镜像：`publish` 先整体校验（每个 `switch.to()` 必须有句柄）再落 `visible`，所以被拒的装槽不会留下半更新的镜像；`verify_no_gap` 证明「显示的级别 ⇒ 有句柄且 token 相同」，即 `HlodDisplayLedger::verify_no_gap` 的同一条契约被搬到帧的显示集这一侧。

`advance_frame` 一行完成：`stage.plan_frame(frame, demand)` → `backend.publish(report.switches())` → `backend.verify_no_gap()` → `frames += 1`。除 `Publish` 外没有额外记账，报告的 `projected/actual/loaded/released/switches/usage/digest` 全部是阶段自己算的。

## 4. 排序理由：为什么是「取句柄 → 装槽 → 释放」

`HlodTickHost`/`HlodDisplayLedger::frame` 的顺序本来就是这三段：先取齐新显示级别的句柄，再把槽指过去（旧句柄最后 drop），最后把既不显示也不保留的全部 `defer_unload`。换成「先释放」会在切换帧出现空窗：旧级别已销毁、新级别还没到，而槽还指在旧级别上——这正是 no-gap 禁止的状态。

本片不另立一套顺序：**顺序的权威在阶段的 `commit` 内部**（`residency_stage.rs` 的 `plan_frame`：`acquire` 全部 → 插入 residents → `publish` 装槽（**gap 检查**）→ 释放不需要的 → `verify_no_gap` → `usage` → `check_overspend`）。宿主只做两件阶段不做的、属于运行时侧的事：把 `report.switches()` 镜像进 `visible`，然后用 `verify_no_gap` 复核。这样「装槽」在两边是同一次提交的两个投影，而不是两次独立决策。

由此也直接得到 `rolled back` 语义：阶段在 `commit` 里对已 acquire 的 key 做 release 回滚，本后端的 `release` 在 `StillReferenced` 时降级为 defer，所以回滚不会因为共享而失败；失败帧的句柄表、显示集与计数与失败前一致（§6 测试）。

## 5. 投影（peak）与帧末（end）的差异，以及为什么允许

阶段声明的是帧的**峰值**，读回的是帧**结束**时的状态：

- `projected.handles()` = 上一帧的 residents ∪ 本帧 wanted（`residency_stage.rs:98-104` 用 `self.peak.len()`）；
- `actual.handles()/bytes()` = `usage()`，即帧末仍在的那些（`:230-235`）。

一个切换帧在同一瞬间同时持有同一 cluster 的旧级别与新级别，所以投影 2 个句柄、结束时 1 个（测试 `switch_frame_declares_a_peak_above_its_end_usage` 断言的正是 2 vs 1）。这不是记账误差，而是「加载必须先于释放」的直接代价——要压到 1 就只能先卸载再加载，那就会产生 gap。

取舍的第二半在 provider 侧：provider 的 `bytes` 覆盖**所有**驻留 payload，包括延迟卸载留给外部消费者的尾巴，这个尾巴最大可以是一整帧。所以 `provider_budget_for` 取帧上限的 2 倍（`handles×2`、`bytes×2`；`max_in_flight_loads=1`，因为本后端串行加载；`max_deferred_unloads=handles`，共享 payload 恰好一条延迟项）。帧的四个维度仍是**唯一**权威：`Budget` 在任何加载发生之前就拒帧，provider 预算只是它下面的 fail-closed 地板。

## 6. 不变量与对应测试（23 条）

| 不变量 | 断言方式 | 测试 |
|---|---|---|
| no-gap：显示的级别必有句柄且 token 相同，绝不「刚还在、现在没了」 | 每帧后 `verify_no_gap() == Ok`，且 `visible_levels() == snapshot().displays()`，再逐个 `handle_of` 比对 token | `display_set_and_handle_table_agree_after_every_frame`、`publish_refuses_a_slot_without_a_handle` |
| 拒绝后句柄表 + 显示集 + 计数逐位不变 | `fingerprint = (snapshot, usage, counters, visible_levels)` 前后相等；预算拒绝还额外断言 provider `reads == 0` | `budget_refusal_…`、`unknown_release_…`、`duplicate_cluster_…`、`failed_load_rolls_the_frame_back`（含 provider gauges 不变） |
| 幂等：同帧同需求第二遍不加载 | `loaded()/released()/switches()` 皆空、`actual.requests()==0`、计数与 `reads` 不变 | `second_frame_with_the_same_demand_issues_no_loads`、`acquire_is_idempotent_per_key` |
| 共享句柄在两个消费者都在时绝不卸载 | 释放后两次 `drain_unloads` 均 `released==0`；逐个 drop 后最后一次才销毁 | `release_defers_a_shared_payload`、`shared_payload_survives_while_two_consumers_hold_it`、`release_destroys_the_payload_of_the_last_user` |

其余覆盖：`declare` 的两个来源（驻留/未驻留）、`usage` 只算自有表（provider 有 1 个延迟尾巴时帧末仍是 0/0）、延迟队列耗尽时是 `Backend{phase: Release}` 而非 panic 且消费者句柄仍有效、`provider_budget_for` 的 2 倍与饱和、key 互转、六个稳定 code。

## 7. 实测

```text
cargo test -p prism_world_runtime --lib --offline --features frame_residency
    → ok. 247 passed; 0 failed      （224 旧基线 + 23 新）
cargo test -p prism_world_runtime --lib --offline --features frame_residency,world_frame
    → ok. 288 passed; 0 failed      （world_frame 265 + 23 新，两 feature 共存无冲突）
cargo test -p prism_world_runtime --offline
    → ok. 224 passed; 0 failed      （默认基线不退）
cargo fmt -p prism_world_runtime -- --check
    → 干净
cargo clippy -p prism_world_runtime --features frame_residency --no-deps --all-targets --offline
    → 本 crate 2 条既有告警，新文件 0：
      lib.rs:1546 submit_stream_request 8 参数（既有，未开本 feature 时同样存在）
      decoded_scene_host_tests.rs:15 unusual_byte_groupings（既有测试文件）
```

写集：`src/frame_residency_backend.rs`、`text/unit/frame_residency_backend.rs`、`src/lib.rs`（模块 + 测试挂载 + 导出）、`Cargo.toml`（feature）、本页。`prism_world_frame` 与其余 crate 零改动。

## 9. 八维质量评估（`docs/CODE_RULES.md` §12）

| 维度 | 现状 | 依据 |
|---|---|---|
| 性能 | 满足 | `acquire` 一次 `BTreeMap` 查询 + 至多一次 `provider.load`；幂等路径零读、零分配；`declare` 命中驻留表时零 IO；除 `visible_levels`/`held_keys` 的返回容器外无分配；无 `dyn`、无装箱 |
| 效果 | 满足 | 投影与读回同源（§5）；帧末 `usage` 与 provider 驻留可逐项对账；no-gap 每帧可验证；同一 demand 两次跑 `digest` 一致 |
| 易用性 | 满足 | 宿主只需 `advance_frame(frame, &demand)` 一行；`new(reader, limits)` 开箱，`from_provider` 可复用已有 provider；`usage/visible/drain_deferred` 直读，无需自己维护镜像 |
| 易维护性 | 满足 | 单一职责（只做绑定 + 镜像 + 错误翻译）；key 互转集中在两个 `const fn`（:82/:88），不在三个方法里各写一遍；`no_std`（仅 `alloc`）；`prism_world_frame` 零改动 |
| 易拓展性 | 满足 | feature `frame_residency` 默认关闭，叠加不改变既有 feature 语义；`R: HlodProxyReader` 泛型，换字节源不动后端；`from_provider` 允许注入任何 `HlodResidencyProvider` 配置 |
| 易迭代性 | 满足 | 23 条测试锁住 4 条不变量（no-gap / 拒绝原子性 / 幂等 / 共享不释放），改实现不变量仍在；默认基线 224 条不变，未开启 feature 的构建零影响 |
| 健壮性 | 部分 | 全部失败走 `Result` + 稳定 code，生产代码零 `unwrap/expect/panic!`；不引入后台线程或定时器，全部状态推进都由 `advance_frame`/`drain_deferred` 显式驱动；`held`/`by_token` 不一致时 fail-closed 返回 `UnknownHandle` 而非 panic；token 饱和不回绕。**未覆盖**：`usage()` 的 `u32` 句柄数截断、延迟卸载需显式 drain（§9.2） |
| 安全 | 满足 | 继承 crate 级 `#![forbid(unsafe_code)]`；无全局可变状态、无 `static mut`；句柄是 `Arc` 克隆，不跨线程共享可变引用；错误信息只含 key/token 与上游 code，不含地址 |

### 9.1 关键取舍与理由

1. **`references() > 2` 判定共享、降级为 defer 而不是报错**：provider 的驻留表自己占一个 `Arc` 引用，`2` 才是「只有本后端」。把共享当硬失败会让一帧因为「另一个消费者还开着」而整帧回滚——但这不是纪律问题而是正常时序，所以选择延迟卸载 + 计数，把失败限制在「延迟队列本身满了」这一种情况。
2. **`usage()` 只数自有表，不用 `provider.usage()`**：后者含延迟卸载尾巴与其它 owner 的驻留，直接拿它会让 `check_overspend` 在正确帧上误报。代价是宿主若想查运行时总账必须读 `provider_usage()`——两个数各有明确含义，比一个混合数好。
3. **provider 预算取帧上限 2 倍**：一帧最多「把手上全部延迟掉，再装一整套新的」，故 2 倍是精确余量；更小会让帧已受理的加载被 provider 拒绝，更大则失去 fail-closed 意义。`max_in_flight_loads=1` 因为本后端串行加载。
4. **顺序不自己实现**：装槽/释放顺序的权威在阶段的 `commit` 内部，宿主只镜像 `switches` 并复核。代价是 `FrameResidencyBackend` 必须能「镜像」而不是「决策」，收益是运行时与帧不会出现两套顺序。
5. **`published()` 恒 `None`**：已发布的树数只有阶段知道，后端若自报一个数就是第二真相；`FrameResidencyHostError::published()` 转调阶段。

### 9.2 已知未覆盖项（PLANNED）

- **`budget::BudgetArbiter` 未接入**：帧的四个上限是当前唯一配额权威，`prism_world_residency` 的多租户配额仍只作用于选择层（`hlod_streaming`）。要接需在 `acquire` 前插入一次 arbiter 计划，把 `TenantAllocation::over_grant` 变成 `ResidencyLimits`——那会引入「谁拥有这一帧」的新参数，本片不做。**PLANNED**。
- **延迟卸载需要宿主显式 `drain_deferred()`**：消费者 drop 之后没有后台线程/自动触发，句柄会一直留在队列里直到下一次调用。**PLANNED**（可选：帧开始处顺带 drain 一次）。
- **`usage()` 的句柄数是 `u32`，超过 `u32::MAX` 时截断**：现实中不可达（表大小受内存限制），但未测试。**PLANNED**。
- **字节源只有 `HlodMemoryProxyReader`**：端到端未接真实 asset container / cell 字节，`HlodProxyReader` 的其它实现（含 mmap 路径）没有对应用例。**PLANNED**。
- **`verify_no_gap` 失败被归到 `FrameResidencyHostError::Publish`**：没有独立变体，因为它是「不该发生」的镜像错误；若将来要区分，应加 `Mirror` 变体而不是复用 `Publish`。**PLANNED**。
