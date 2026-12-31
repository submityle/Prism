# prism_world_frame 地形写回与重建阶段（`WorldFrameStage::Region`）设计

> 对应变更：`docs/version/v0.1.0.md` 追加段；相关契约 `pkg/prism_world_terrain/src/region_rebuild.rs`、
> `pkg/prism_world_terrain/src/heightfield_edit.rs`、`pkg/prism_world_runtime/src/carve_bridge.rs`。

## 1. 目的：补上断掉的那一段链路

链路本来断在两处：

1. 仿真侵蚀 → `carve_bridge` 产出 `HeightEditInvalidation`（五份清单）与样本写；
2. `region_rebuild::rebuild_regions` 消费清单，做砖块 / 接缝 / 碰撞 / 导航重建。

两者都有、都能单测，但**帧编排器不驱动这条链**：没有「本帧侵蚀 delta → 本帧写回 + 重建」的时序，
也没有帧级的 fail-closed 预算、失败分类与续跑。结果是宿主要么自己写一遍（各自漂移），要么跳过——
跳过就意味着流式提交可能发布**改前几何**（接缝按改前顶点焊接），这正是 `region_rebuild` 文档里
"the order is a contract" 警告的场景。

本阶段把这段链路变成帧的第 4 个位置：`Simulate` 之后、`Stream` 之前。

## 2. 位置与理由

`WorldFrameStage::ORDER` 从 7 位扩到 8 位：

```
Clock → Prepare → Physics → Simulate → Region → Stream → Residency → Seal
```

理由（写进 `stage.rs` 的 ORDER 文档）：

- 写回的输入是**本帧仿真输出**，所以必须在 `Simulate` 之后；放在 `Prepare`/`Physics` 之前就只能看到上一帧的 delta。
- 重建的产物是**流式提交要发布的几何**，所以必须在 `Stream` 之前；一旦提交先跑，接缝就会用改前顶点焊，
  砖块世代与网格世代对不上（`region_rebuild` 的 `StaleMesh`/`StaleBricks`/`StaleSeamRow` 就是这些检查）。
- 与 `Residency` 的相对位置由 `Stream` 决定：`Residency` 已经在 `Stream` 之后（它规划的是已提交世界），
  写回自然落在它前面，不必再动次序。

触发点是**最后一个子步的末尾**（`simulation_step` 计数到 `steps_planned` 时），因此：

- 一帧只跑一次，与子步数无关（`region_runs_once_per_frame`：两子步帧里 source 只被查询一次）；
- 最后一个子步一定开流式通道（`SubStepScheduler::runs_streaming` 的 `position == steps` 分支），
  所以「Region 之后立刻 Stream」是调度器保证的，不是本 crate 的巧合；
- `steps_planned == 0` 的帧**不进入**该阶段：没有子步就没有侵蚀输出，这是有意的边界（见 §11）。

## 3. 数据流与阶段内顺序

```
prepare(frame)
  ├─ pending 非空 ⇒ 先还债：state.plan(pending) → Prepared::Retry         （不再查 source）
  └─ 否则 source.prepare_erosion(&store, frame)
        ├─ None ⇒ 本帧零工作，回执全 0（仍记录、仍进入次序）
        └─ Some(writeback) ⇒ state.plan(writeback.edit().invalidation()) → Prepared::Edit
driver: declared = prepared_work(&prepared) → ledger.reserve(Region, declared)   ← 拒绝点：此后才第一次变更
commit(prepared)
  ├─ Edit：store.apply(edit) → install(commit.snapshots()) → rebuild_regions(commit.invalidation())
  └─ Retry：rebuild_regions(pending)
  → RegionRebuildReceipt（回执）
```

关键约定：`rebuild_regions` 的 dry run（`state.plan`）在**提交之前**就已产出 `RebuildPlan`，
所以申报的 work 是真实计划而不是估值；`HeightEditStore::apply` 是原子的（陈旧/格点/可回滚检查先于任何写入），
所以「预算拒绝发生在第一次变更之前」是可证的，不是自律的（`budget_refusal_precedes_the_first_change` 用
`store.state_fingerprint()` 与 `state.geometry_fingerprint()` 双向比对）。

`commit.snapshots()`（改后快照）必须在重建前装进 `RegionRebuildState`：这是 `heightfield_edit` 的
"owner publishes first" 契约，否则重建读到的还是改前的砖块源。

## 4. 为什么侵蚀映射走端口，而不是直接调 `carve_bridge`

`pkg/prism_world_runtime/Cargo.toml` 有：

```toml
prism_world_frame = { path = "../prism_world_frame", optional = true, default-features = false }
```

即 runtime → frame。若 frame 再依赖 runtime，就是**环路**；实测 Cargo 直接拒绝（`error: cyclic package
dependency`，退出码 101，两个最小 crate 互加 optional 依赖亦然），可选依赖也逃不掉。

于是映射以端口进入：

```rust
pub trait WorldFrameErosionSource {
    type Error: WorldFrameStageError;
    fn prepare_erosion(&mut self, store: &HeightfieldEditStore, frame: u64)
        -> Result<Option<ErosionWriteback>, Self::Error>;
}
```

- 生产实现放在宿主侧（正好可以挨着 `pkg/prism_world_runtime/src/world_frame_streaming.rs`，那里已有同类的
  `WorldSimStage`/`SdfPhysicsStage` 适配器），内部就是 `carve_bridge` 的 `prepare/apply`，**不重写映射**；
- 本 crate 只认「本帧有没有 delta，以及它的 `HeightEditPlan`」，测试用 terrain 原生 `store.prepare(&brush, limits)`
  造真 delta（真 invalidation、真五阶段重建），因此测试也不复制映射逻辑；
- frame → terrain 合法（terrain 不依赖 frame），且 terrain 的 `region_rebuild` 模块**不带 feature**
  （`lib.rs` 里是无条件 `mod region_rebuild;`），所以只需 `prism_world_terrain` 的默认 feature。

`ErosionWriteback { edit, mapping_work, samples, skipped }` 的 `mapping_work` 由宿主申报：映射本身的代价只有宿主知道，
但它是 work 记账的一部分，不能被吞掉（见 §5）。

## 5. work 记账口径

申报值 = 三个**真实数据源**之和，没有任何魔数：

| 组成部分 | 来源 | 读回点 |
|---|---|---|
| 映射 work | 宿主申报（`ErosionWriteback::mapping_work`） | 回执 `work_units` 常量之一 |
| 写回 work | `HeightEditPlan::stats().work_units`（编辑模块自己算的遍历量） | `charge_equals_the_reports_it_read_back` 独立重算 |
| 重建 work | `RebuildPlan::work_units()`（dry run） | 同上 |

`WorldFrameWorkLedger::reserve(Region, declared)` 在**第一次变更前**扣费，扣不动就 `Err(Budget)`，账本保持逐位不变
（`reserve` 的既有原子语义）。提交后回执的 `work_units = mapping + edit + rebuild_report.work_units()`：
**重建用的是报告实测值而不是计划值**，两者差异正是「跳过/延迟」的部分，所以还额外走 `check_overspend`——
阶段多花不能静默通过（`Overspend` 分类）。

预算维度新增 `WorldFrameWorkDimension::Region`（索引 3，`ORDER = [SubSteps, Simulation, Physics, Region, Streaming, Residency]`）。
`WorldFrameBudget::new(..)` 保持 5 参数、把 region 维**关闭（0）**：老调用点不需要改，而一旦某宿主装上了 terrain 阶段却忘了
预算，第一帧有 delta 时就会在写盘前被明确拒绝（`cause = Budget{stage: Region}`），而不是无预算地跑——
这是本维度存在的唯一意义。

## 6. 失败分类与 rollback 诚实性

`RegionStageError` 的 `code()` 直接进 `WorldFrameCause::Stage { stage: Region, code }`：

| 变体 | code | 发生位置 | `published()` | 帧的 rollback |
|---|---|---|---|---|
| `Source` | `source` | 映射失败，写盘前 | `None` | `NothingPublished` / `SubStepsRetracted` |
| `Edit` | `edit` | `store.apply` 拒绝（原子，未写） | `None` | 同上 |
| `Install` | `install` | 已 apply，装快照时失败 | `Some(tiles)` | `PublishedRetained { cells: tiles }` |
| `Rebuild` | `rebuild` | 已 apply、已装快照，重建失败 | `Some(tiles)` | `PublishedRetained { cells: tiles }` |

`driver::resolve_failure` 的既有优先级（fault.published → 流式提交数 → 步数）因此可以原样复用：本阶段只在
**真的动了几何**之后才给 `published()`，不会出现「几何已改却声称 `NothingPublished`」。
`Budget` 与 `Overspend` 由驱动器的 `charge`/`check_overspend` 产生，`Budget` 时阶段还没进场，`region` 回执为 `None`。

回执里另带 `frame`；驱动器与 `report.frame` 比对，不一致就是 `Contract{stage: Region, rule: FrameNumber{..}}`
（复用既有规则，不新增变体），`recovery = HostRepair{stage: Region}`——这是宿主装配错误，重试无意义。

## 7. 续跑语义

- 只在**没做完**时留 `pending`：`RegionRebuildError::is_resumable()`（Stage 变体）或 `is_budget()`。
  这两种情况下编辑已经落盘、重建没完成，invalidation 仍然欠着。
- 下一帧 `prepare` **先**取 `pending` 再考虑新 delta：先把旧债还上，否则新 delta 会叠在滞后几何上，
  旧 invalidation 也可能被覆盖丢掉。
- 已 apply 但被预算拒绝的那一次也留 `pending`（`is_budget()` 分支）：编辑在磁盘上，重建没做，事实就是欠着。
- 接缝延迟（`SeamDeferrals`：内缝/邻居未驻留/行过期）**不**留 pending：那不是本阶段能靠重跑解决的，
  它由宿主加载邻居后自然消解；回执以 `complete = false` 如实标注（`report.is_degraded()` 随之为真）。
- 收敛性由测试固定：紧预算帧失败 → 放宽限制 → 下一帧重建一次即达到「一次性跑完」的几何指纹与重建指纹
  （`resume_converges_to_the_one_shot_result`），且**不会**重新查询 source（`resume_does_not_reconsult_the_source`）。

## 8. 零工作 ≠ 零成本

没有侵蚀输出的帧仍然进入该阶段，回执是**全 0 的回执**（`RegionRebuildReceipt::nothing`）而不是 `None`：
这样「什么都没重建」是关于计数器与指纹的断言（`rebuilt/skipped/deferred/published_tiles/published_samples/work_units`
全 0、`stages` 为空），而不是“报告里没有这一段”这种弱证据。同时 source 被查询了恰好一次——
说明零工作是决定的结果，而不是没被调度（`empty_frame_records_a_zero_work_receipt`）。

## 9. 确定性

阶段不做浮点、不读时钟、不排序哈希容器：`rebuild_regions` 的输出已带 `fingerprint` + `geometry_fingerprint`，
本阶段只做定序映射（`REGION_REBUILD_STAGES` 顺序）与整数加法（全部 `saturating_add`）。同一帧序列两遍的
`WorldFrameReport` 逐位相同（`two_runs_are_bit_identical`）。

## 10. API 表面

- `WorldFrameRegionRebuild`（`traits.rs`，**不**依赖 terrain，保持 `region` feature 关闭时可编译）：
  `is_present` / `prepare` / `prepared_work` / `commit`，与既有四阶段同构（先申报后执行、`is_present` 可空）。
- `RegionRebuildReceipt`：帧级摘要（三个总数 + 五阶段逐项 + 指纹 + 完整/可续跑），并作为 `WorldFrameReport::region`。
- `WorldFrameTerrainWriteback<S>`（`region_stage.rs`，`region` feature）：唯一的具体实现，持有 store / state /
  limits / source / pending；`set_rebuild_limits` 供宿主在预算失败后修盘。
- `&()` 的空实现使 `Reg` 有默认类型参数 `= ()`，既有 ~20 个 `WorldFrameDriver::new(..)` 调用点零改动。

## 11. 八维评估（§12）

| 维度 | 结论 | 证据 / 取舍 |
|---|---|---|
| 性能 | 每帧一次 `plan`（dry run）+ 一次 `apply` + 一次重建；无分配热点在阶段外。`PreparedWriteback` 用 `Box` 装箱 edit，避免枚举体积（clippy `large_enum_variant` 曾告警）。取舍：dry run 与真实重建各遍历一次清单，换来「申报即真实」；清单是五份 Vec，重建本身是 O(触及砖块)，重复遍历远小于重建代价。 |
| 效果 | 帧内改前几何不再可能被提交：位置由 ORDER 契约固定，接缝/砖块/碰撞/导航同帧跟随。 |
| 易用性 | 宿主只实现一个端口 trait；预算不设即拒（明确 `Budget` 原因），不静默无限。 |
| 易维护性 | 复用 `carve_bridge` 的 `HeightEditPlan` 与 `rebuild_regions`，不复制映射、不复制五阶段；`RegionStageError` 只做归类。 |
| 易拓展性 | 新增写回源只实现 `WorldFrameErosionSource`；多源（例如冲刷 + 河道）可组合成宿主侧实现，帧侧不变。 |
| 易迭代性 | 阶段可单独关（feature `region` 默认关、`is_present()` 可空），`Reg = ()` 时不改变既有帧行为。 |
| 健壮性 | 预算拒绝在第一次变更前；apply 原子；`pending` 续跑一帧收敛；回执逐项可核。已知边界见下。 |
| 安全 | 无 `unsafe`、无 panic 路径（`u32::try_from` 用 `unwrap_or(MAX)` 夹取）、无锁、无 IO；错误全部类型化。 |

### 已知边界与未完成项

1. **零子步帧不跑写回**：`steps_planned == 0` 的帧没有仿真输出，因此没有侵蚀；上一帧留下的 `pending`
   会等到下一个有子步的帧才还。若宿主需要「空闲帧也还债」，应显式调用一次 `advance` 或等待下一帧——这是有意的。
2. **接缝延迟不是本阶段能修的**：内缝/邻居未驻留要宿主加载邻居 tile，回执以 `complete = false` 暴露，
   `is_degraded()` 因此为真（诚实但也会让「正常单面 store」长期处于 degraded，宿主应按 `deferred` 字段区分处理）。
3. **`is_resumable()` 语义映射**：`RegionRebuildError` 的 budget 变体不属于 `Stage`，本阶段把
   `is_budget()` 也算作可续跑（编辑已落盘），这比 terrain 侧的严格定义宽一档，理由见 §7。
4. **映射 work 由宿主申报**：本 crate 无法验证 `mapping_work` 的真实性，只能保证它被计入、被扣费、被回读；
   恶意低报会被 `check_overspend` 抓不到（映射不在本阶段执行）。这是端口的固有限制。
5. **多帧并发/未来帧追平**：本阶段是单帧内串行，不做跨帧流水线；`pending` 只保留一份（最新未完成），
   若两帧连续失败仍只保留那一份 invalidation（因为编辑在第二帧被拒绝，不会产生第二份）。
6. **`prism_world_frame/Cargo.toml` 的 `version = "0.1.0"` 独立版本号**（应为 `version.workspace = true`，§9）
   是既有违规，不在本切片写集内的语义改动，未触碰。

## 12. 测试清单（`text/unit/region_stage.rs`，15 项）

| 测试 | 固定的契约 |
|---|---|
| `empty_frame_records_a_zero_work_receipt` | 无 delta = 全 0 回执 + 零工作非零成本（source 查询一次） |
| `one_delta_walks_all_five_stages` | 真 delta 一帧走完五阶段，发布 2 tile、2 内缝延迟 |
| `budget_refusal_precedes_the_first_change` | 预算不足在首变更前拒绝；store / 几何指纹逐位不变 |
| `source_failure_is_a_stage_fault` | 映射失败 = `Stage{source}`，未发布 |
| `rebuild_budget_failure_keeps_the_frame_resumable` | 重建被拒 → `PublishedRetained{cells:2}` + 留 pending |
| `resume_converges_to_the_one_shot_result` | 续跑一帧收敛到一次性几何指纹与重建指纹 |
| `resume_does_not_reconsult_the_source` | 续跑不重复映射（source 只被问一次） |
| `two_runs_are_bit_identical` | 同帧序列两遍报告逐位相同 |
| `charge_equals_the_reports_it_read_back` | 申报/扣费/回执三处一致，且由测试独立重算 |
| `stage_order_places_region_between_simulate_and_stream` | ORDER 8 位、`position()` 一致、`Simulate < Region < Stream` |
| `region_runs_once_per_frame` | 两子步帧只跑一次，且规划时尚未发生流式提交 |
| `frames_without_substeps_never_touch_terrain` | 零子步帧不进入阶段、source 不被查询 |
| `receipt_for_another_frame_is_a_contract_fault` | 帧号不符 = `Contract{FrameNumber}` + `HostRepair` |
| `absent_stage_leaves_the_frame_region_free` | `Reg = ()` 时无回执、零费用，ORDER 不变 |
| `stage_failures_are_distinct_codes` | `source`/`install` 码不同、`published()` 只对后者给值 |
