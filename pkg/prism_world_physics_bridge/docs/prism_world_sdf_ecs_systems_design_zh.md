# SDF 物理的 ECS 调度接线（组件 / 提取 / 系统顺序 / 回写 / 休眠 / 预算）

## 1. 问题与边界

改造前 `prism_world_physics_bridge` 只有库级 API：`SdfContactCache` 要在宿主手里按
`begin_tick → generate/generate_pairs/generate_terrain → solve → end_tick` 手动串起来，且没有任何
「ECS 组件 ↔ 刚体/球批」的同步。宿主因此必须自己保证三件容易做错的事：帧内顺序、失败可见、
写回时机。本轮把这条链路做成可注册的系统，并补上组件与提取层。

写集：`src/ecs/{component,extract,runtime,systems,mod}.rs`（新增）、`src/lib.rs`（两处 re-export）、
`Cargo.toml`（`prism_ecs` path 依赖 + 两个 `[[test]]` 段）、`text/unit/sdf_ecs_systems.rs`、
`text/integration/sdf_ecs_schedule.rs`、本文。`pkg/prism_ecs/**` 与 `Cargo.lock` 未改（`git status`
对 `Cargo.lock` 零改动：`prism_ecs` 早已是 workspace 成员，加入依赖不产生 lock 变更）。

## 2. 组件

| 组件 | 字段 | 语义 |
| --- | --- | --- |
| `SdfRigidBody` | `inv_mass: f32`、`inv_inertia: [f32; 3]`、`linear_damping`、`angular_damping` | 惯量的倒数；`inv_mass == 0` 即不可移动（等价 `BodyKind::Static`） |
| `SdfColliderShape` | `OrientedBox { half_extents_mm: [u32; 3] }` / `SphereBatch { radius_mm }` / `Capsule { half_segment_mm, radius_mm }` | 整数毫米，和 pair 通道的 `SdfPairShape` 一一对应（无浮点等价性判定） |
| `SdfBodyState` | `position: [f32; 3]`、`orientation: [f32; 4]`、`linear_velocity`、`angular_velocity` | 唯一被系统写回的组件 |
| `SdfSleepFlag` | `sleeping: bool`、`quiet_ticks: u32` | 只读镜像，供上层做剔除/展示；判据在 cache 里 |

组件一律用 `[f32; N]` 而非 `glam` 类型：排序键要按 `f32::total_cmp` 逐分量比较，且写回表要能按位
比较（`to_bits()`）验证确定性，数组比 `Vec3` 更直接地表达「这是数据，不是几何预算」。

## 3. 提取的确定性

`SdfExtractPass::run(&mut World, &mut Vec<SdfExtractedBody>)` 做三件事：

1. `world.entity_count() == 0` 直接返回（空世界零成本路径的第一层）；
2. 一次 `query_filtered::<(Entity, &SdfBodyState, &SdfRigidBody, &SdfColliderShape)>()` 遍历，
   把结果推进复用缓冲（`clear()` 后 `push`，容量跨 tick 保持）；
3. `sort_unstable_by(SdfExtractedBody::compare)`。

排序键是全序且**不含任何哈希/指针**，依次比较：`position` → `orientation` → `linear_velocity` →
`angular_velocity`（均逐分量 `f32::total_cmp`，NaN 也有确定位置）→ `inv_mass` → `inv_inertia` →
`linear_damping` → `angular_damping` → `entity.index()` → `entity.generation()`。前 8 项是**值**，
所以两个世界只要物理内容相同，提取顺序就相同，与注册先后无关；`Entity` 只作为最后的重数打破平局
（两个完全相同的刚体在物理上不可区分）。全程不使用 `HashMap`/`HashSet` 迭代序。

镜像世界的 `BodyHandle` 由**排序后的 rank** 赋予（rank → `BodyHandle::new(rank)` 等价物：
`BodyStorage::insert` 按插入顺序发号，插入顺序即 rank 顺序）。因此 handle 与实体注册顺序无关，
`entity ↔ handle` 的映射是 `rank` 的函数。

`SdfExtractPass` 记录 `world_id: Option<WorldId>`，world 变了就丢掉 `QueryState` 重建。这不是防御性
代码：`prism_ecs` 的 `QueryState` 绑定了构建它的 world，跨 world 使用会 panic；同一个 runtime 换 world
（测试、编辑器重载）必须是普通路径而不是崩溃路径。

提取本身 fail-closed：非有限位姿、零四元数、负/非有限质量或阻尼、退化形状（零半长、零半径）
都返回 `SdfExtractError`，在写任何组件之前中止该 tick。

镜像只在「场景签名序列」变化时重建：签名 = 形状 + `inv_mass`/`inv_inertia`/阻尼的位模式。
稳态场景因此保留暖启动冲量与睡眠计时；重建会把两者清零，这是诚实的代价（handle 是 rank 的函数，
body 集合变了 rank 语义就变了），文档与报告里都显式写了 `rebuilds` 计数。

## 4. 系统与帧内顺序

三组 `SystemSet`，全部在 `Phase::FixedUpdate`：

| set | 内容 | 约束 |
| --- | --- | --- |
| `SdfPhysicsSet::Commit` | 宿主放的提交系统（调用 `sdf_physics_commit_system`） | 最前 |
| `SdfPhysicsSet::Step` | `sdf_physics_step_system` | `.after(Commit)` |
| `SdfPhysicsSet::Writeback` | `sdf_physics_writeback_system` | `.after(Step)` |

这对应 `StreamingTickPhase::Physics` 的语义（`pkg/prism_world/src/streaming_tick.rs`：`Physics` 是第 ⑤
相位，`StreamingPhysicsHook::after_commit` 的文档写的是「world **after** the commit」）：物理必须看到
一次已经完成的提交。

**顺序不能只靠 set 边证明。** `Schedule` 没有暴露已解析顺序的查询接口，`before/after` 只能保证
「若两个系统都在图里，则顺序如此」，无法证明「提交真的发生过」。因此加了一个运行期栅栏
`SdfPhysicsCommitBarrier { frame, committed: Option<u64> }`：

- `new()` 的 `committed` 是 `None`（**故意不是 ready**），所以从未提交过的调度在 tick 1 就失败；
- `sdf_physics_commit_system` 调 `advance()`：`frame += 1`，`committed = Some(frame)`；
- `step` 要求 `committed == Some(frame)`，否则返回 `OrderingViolation { frame, committed }`、
  `ran = false`、写回表为空、组件零改动；
- 缺 `SdfPhysicsCommitBarrier` 资源 → `MissingCommitBarrier`；缺 `SdfPhysicsRuntime` → `NotInitialized`。

这就是「系统顺序错误必须可检出」的机制：把物理放到提交之前（或干脆不提交），不是静默跑一帧旧数据，
而是报错且不写。

> **语义更新（v0.2）**：本文 §4 描述的 `SdfPhysicsCommitBarrier { frame, committed }` 是 v0.1 的
> 「一帧一次」版本。屏障现已是「帧 + 子步序号」账本（`SdfSubStepId` / `SdfSubStepTicket`、
> `commit_frame` / `commit_step` / `step` / `finish_frame` / `abandon_frame`），
> `sdf_physics_step_system` 会按 `steps_planned()` 跑满 N 个子步并在子步之间回写。
> 本文 §4、§5、§7 的系统顺序、回写单点性与预算口径仍然成立，但「一帧一 tick」的前提已改为
> 「一帧 N 个子步」；完整设计见
> `pkg/prism_world_physics_bridge/docs/prism_world_sdf_substep_barrier_design_zh.md`。
> 兼容路径不变：`sdf_physics_commit_system` / `advance()` 仍是「提交 1 步」。

三个系统都是 exclusive（`fn(&mut World)`）：`prism_ecs` 的 exclusive 系统签名的 `Out = ()`，通过
`remove_resource::<SdfPhysicsRuntime>()` 拿到独占所有权再调 `step`，用完插回。这样不需要 `unsafe`
（crate `#![forbid(unsafe_code)]`），也不需要 `QueryData` 的可变别名技巧。

## 5. 回写的单点性

`step` 只往 `self.writeback: Vec<SdfWritebackRow>` 写临时表（`{ entity, state, sleeping }`），
不碰任何组件。真正的写只有一处：`sdf_physics_writeback_system` 对每行
`world.get_mut::<SdfBodyState>(entity)` + `SdfSleepFlag`，成功计 `applied`，实体已不存在计 `skipped`。

单点性由此成立：所有可能失败的事（提取、预算、生成、求解、`end_tick`）都发生在填表之前；
填表之后只剩「按行赋值」这一件不可能失败的操作（`get_mut` 失败只是跳过，不中断其余行）。

失败路径还有一条显式规定：`solve` 失败时先 `abort_tick()`（若 tick 仍开着就 `end_tick` 关上），
再 `fail(...)`，写回表清空。所以失败不会留下一个半开的 cache tick 影响下一帧。

## 6. 休眠

休眠判据完全复用 `SdfContactCache`（`SdfSleepConfig::enabled()`），系统侧的职责有三点：

1. `sync_mirror` 把**作者态**的位姿/速度抄进镜像，因此宿主施加的冲量（速度）或瞬移在位姿层面
   会被 `wake_pass` 看到；
2. 睡眠体与不可移动体**不做**重力积分（否则求解器跳过的睡眠体会每 tick 下沉 `g·dt² ≈ 2.7 mm`）；
   清醒体做半隐式欧拉：`v = v_authored + g·dt`，`p = p_authored + v·dt`（朝向不积分，与
   `text/unit/sdf_contact_cache.rs` 的参考积分器一致）；
3. 求解后把 `cache.is_sleeping(handle)` 写进 `SdfSleepFlag`。

判据（`SdfSleepConfig::enabled()`）：`linear_speed ≤ 0.02 m/s`、`angular_speed ≤ 0.05 rad/s`、
穿透 `≤ 0.01 m`、穿透漂移 `≤ 5e-4 m`，连续 `quiet_ticks = 30`（允许 1..=600）个 tick 满足即整岛入睡；
唤醒阈值 `wake_speed = 0.05 m/s`、`wake_angular_speed = 0.1 rad/s`、位移 `> 2e-3 m`。
`max_sleeping_bodies = 1024` 是第四个上限（超出报 `SleepBudgetExceeded`）。

量化证据（`text/unit/sdf_ecs_systems.rs::resting_body_sleeps_on_tick_thirty_and_wakes_on_impulse`，
无重力、球以 0.5 mm 穿透压在地面上、低于求解器 1 mm slop）：

- tick 1..=29：`sleeping == 0`；
- tick 30：`fell_asleep == 1`、`sleeping == 1`、`quiet_ticks_max == 30`、`SdfSleepFlag.sleeping == true`，
  位姿与本 tick 开始逐位相同；
- 给作者态速度 `0.5 m/s` 后下一 tick：`woke == 1`、`sleeping == 0`、速度保持 `0.5`，位姿不变
  （唤醒发生在 solve 内部、在积分之后）；再下一 tick 位移 `= 0.5·dt`，误差 `< 1e-6`。

## 7. 四项预算

`SdfPhysicsBudget { max_bodies, max_contacts, max_queries, max_work }` 全部 `u64`，
`unlimited()` 是全 `u64::MAX`。越界统一返回 `SdfPhysicsFailure::BudgetExceeded { kind, required, limit }`。

| 预算 | 口径 | 检查点 |
| --- | --- | --- |
| bodies | 提取出的刚体数 | 提取后、镜像同步前 |
| pairs | 描述符数（movable×movable + movable×world 的有向盒/球/胶囊对） | 构建描述符时逐条按 `max_queries` 预算预检，生成前整批检查 |
| contacts | `cache.contacts().len()`（常驻接触） | 生成后、solve 前 |
| queries | pair 查询数 + terrain 查询数 | 生成后、solve 前 |
| work | terrain `work` + solve `work` | solve 后、`build_writeback` 前 |

「fail-closed 在写组件之前」是结构性的：`fail()` 会 `writeback.clear()`，而写组件只发生在写回系统里，
所以任何一步越界都不可能有半写状态。库侧 batch 的限值设得很宽（`usize::MAX` 级），是为了让库的
`GenerateBudgetExceeded` 不会抢先于这四项显式检查——预算口径唯一。

量化证据（`every_budget_lowered_by_one_rejects_before_any_write`，地面 + 静置球的稳态场景，实测
bodies 2 / pairs 1 / contacts 1 / queries 1 / work 9）：四项各取 `实测值 - 1` 作为上限，四次都得到
`ran == false`、`applied == 0`、写回表为空、`BudgetExceeded { required: 实测, limit: 实测-1 }`，
且四个实体的 `SdfBodyState` 位模式与 tick 前逐位相同。

## 8. 确定性

- 同输入两遍逐位相同：`replaying_the_same_scene_is_bit_identical` 跑 2 × 8 tick，逐 tick 报告相等、
  写回行 `to_bits()` 全等。
- 与直接调用库 API 逐位相同：`ecs_tick_matches_the_direct_library_tick_bit_for_bit` 用同一套积分/描述符
  规则手工走一遍 `PhysicsWorld + SdfContactCache`，逐 rank 比较位置与速度位模式，并同时校验镜像世界。
- 实体注册顺序无关：`extract_is_registration_order_independent` 用正序、逆序（并夹入无关 `Marker`
  实体）注册同一组刚体，两个世界的提取结果按值相等、顺序相同，规范序从原点刚体开始。
- 系统顺序：`text/integration/sdf_ecs_schedule.rs` 的 `schedule_without_a_commit_fails_closed`
  （不提交 → `OrderingViolation { frame: 0, committed: None }`、`applied == 0`、位姿不动）与
  `missing_barrier_resource_is_reported`。
- 空世界零成本：`empty_scene_takes_the_zero_cost_path` 连续 64 帧断言全部计数为 0、`ran == false`、
  `SdfPhysicsCapacities`（各缓冲 `Vec::capacity()`）与首帧相同、镜像 `bodies.len() == 0`、写回表为空。
  「无分配增长」的可观测形式就是这组 capacity 断言——分配会改变容量，稳态容量不变即没有再分配。

## 9. 未完成边界与决策点

- **只接 pair + terrain 两条通道**，没接 SDF 场快照（`WorldSdfPhysicsBridge` / `SdfPhysicsSnapshot` /
  broad phase）。任务要求的是 `generate(pairs + terrain)`；场通道需要额外的 `SdfSphereContactBatch`
  与快照资源，而 `SdfColliderShape::SphereBatch` 映射到 `SdfPairShape::Sphere` 已经覆盖同样语义。
  场通道可作为后续增量，`SdfPhysicsRuntime` 的生成步骤是逐个函数拆开的，接入点明确。
- **地形要宿主插入资源**：`SdfPhysicsTerrain { body: Entity, positions, normals, indices }` 由上层准备，
  系统只负责把它配对到 `SdfTerrainContactBatch`（`body` 必须能按值在提取结果里找到，否则
  `TerrainBodyMissing`）。
- **朝向不积分**：与既有库参考积分器一致；要真正转起来需要角速度积分 + 惯量张量，超出本轮范围。
- **场景签名变化会重置暖启动与睡眠计时**：这是 rank 语义的必然代价，已用 `rebuilds` 暴露。
- **单 world 绑定**：一个 `SdfPhysicsRuntime` 在一个 world 里装一次；换 world 要重新 `install`。
- **未覆盖**：胶囊形状的 ECS 场景（映射与测试钩子已在，但没写端到端用例）、多线程/并行求解、
  GPU 侧、以及把 `SdfPhysicsTerrain` 从地形资产自动生成的胶水。
- 本轮测试规模（v0.1 时点）：11 个 test target 共 145 项 + 1 doctest 全绿（新增 12 项：
  `sdf_ecs_systems` 8 项、`sdf_ecs_schedule` 4 项），1 个既有 wall-clock 基准仍 `ignore`；
  `cargo fmt -- --check` 干净；`cargo clippy --all-targets --no-deps -- -D warnings` 仍被 7 条既有告警挡住
  （`sdf/sphere_batch.rs:4`、`sphere_batch.rs:376`、`sdf.rs:494`、`sdf.rs:520`、`lib.rs:57`、`lib.rs:347`、
  `lib.rs:462`），本轮新增/改动文件 0 条。v0.2 的数字与增量见下一节。

## 10. 子步版本的增量（v0.2）

按子步记账后的实际规模：11 个 test target 共 **175 passed + 1 ignored + 1 doctest**
（`sdf_ecs_systems` 8 → 16，其中 8 项在 `text/unit/sdf_ecs_substeps.rs`）；预算从 4 项变为 5 项
（追加 `SdfPhysicsBudgetKind::SubSteps` / `max_substeps_per_frame`）；命中通道、求解器与确定性
策略未改。`SdfPhysicsTickReport` 追加 `steps_planned/steps_executed/steps_abandoned/substep/
first_step_id/last_step_id` 与 `covers_all_steps()`，`queries`/`work`/`support_evaluations` 由
「一次 tick」改为「一帧内累加」。新增边界与决策点（跨 crate 不共享类型、`abandon` 与
`next_step_id` 不对称、`inline_writeback` 使写回系统幂等、子步上限有两个来源）见
`pkg/prism_world_physics_bridge/docs/prism_world_sdf_substep_barrier_design_zh.md` 第 8 节。
