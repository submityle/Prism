# 物理运行时持久化（PWH1 物理段）

- 版本：`v0.1.1`
- 适用引擎：Prism `0.20.0-dev`（workspace edition 2024）
- 状态：**SHIPPED**（`text/unit/physics_tests.rs` 17 项可执行证据；lib 138 项全绿）
- 相关文档：`prism_world_persist_design_zh.md`（多代 checkpoint / 清单提交点）、
  `prism_world_persist_scene_segment_zh.md`（场景段）、
  `prism_world_persist_format_migration_zh.md`（格式版本与迁移）、
  `prism_world_persist_integrity_repair_zh.md`（巡检与修复）

目标：checkpoint 除了 `WorldState` 与场景驻留状态，还保存「每个刚体的位置/朝向/线速度/角速度/休眠标志/累积静默 tick」，使重启后模拟接着上一 tick 继续，而不是把刚体回落到初始姿态（那会让整个世界在首帧"抖一下"）。

## 1. 依赖方向

与场景段一致：`prism_world_persist` **不依赖** `prism_world_physics_bridge`，物理状态类型是本 crate 内的镜像类型，读取方按语义对齐：

| 持久化类型 | 镜像的引擎语义（只读参考 `pkg/prism_world_physics_bridge/src/`） |
| --- | --- |
| `BodyKey { entity: u64 }` | `SdfRigidBody` 对应的 ECS `Entity::to_bits()`（`generation << 32 \| index`） |
| `BodyMotion { position, orientation, linear_velocity, angular_velocity }` | `SdfBodyState` 的四个字段；`orientation` 为 `[x, y, z, w]` |
| `BodySleep { sleeping, quiet_ticks }` | `SdfSleepFlag` 的休眠位与静默计数 |
| `PhysicsResidencySnapshot { sequence, tick, bodies }` | 一次 `SdfPhysicsCommitBarrier` 之后的一致性快照 |

不引入外部依赖、不改 `Cargo.lock`；`physics` / `physics_codec` 两个模块在 `no_std + alloc` 下即可编译，文件系统能力仍由 `std` feature 门控。

## 2. 格式：同一 generation 文件的第三个帧

物理段**追加在 `PWP1` 快照帧、`PWS2` 场景帧之后，同一个 generation 文件内**，不新增文件、不改 manifest 布局（仍为 36 字节内容 + 4 字节 CRC）。因此"同批提交、同批 CRC、同一 sequence"由单文件天然保证。

```
generation file = PWP1 frame ‖ [PWS2 frame] ‖ [PWH1 frame]

PWH1 frame:
  magic     : 4B  "PWH1"
  version   : u16le = 1
  len       : u32le    payload 字节数
  payload   : ...
  crc32     : u32le    只覆盖 payload

payload:
  sequence  : u64      与快照帧同一 sequence
  tick      : u64      物理 tick 序号
  body_count: u32
  bodies[]  : entity u64,
              position f32×3, orientation f32×4, linear_velocity f32×3,
              angular_velocity f32×3       （全部按 to_bits() 原样写入）
              sleep_flag u8 (0 = awake, 1 = sleeping), quiet_ticks u32
```

固定尺寸：header 10B + 公共 payload 20B + trailer 4B ⇒ 空段 34 字节；每体 65 字节。测试 fixture（2 体）的帧长 **164 字节**（`the_physics_segment_round_trips_byte_identically` 断言）。浮点按 `to_bits()` 写原始位，不做任何格式化/归一化，因此"解出再编码"逐字节相同。

编码规范化（`NotCanonical` / `DuplicateBody`）：`bodies[]` 必须按 `BodyKey` 严格升序且无重复，一个刚体集合只有一种合法编码；这也是"两次 `open` 编码逐字节相同"的前提。

向后兼容：旧 generation 只有 `PWP1`（或 `PWP1 + PWS2`），尾部字节为空即"无物理段"：`LoadedCheckpoint::physics()` / `CheckpointedWorld::physics()` / `restore_physics()` 都返回 `None` / `Ok(None)`，不是错误，也不改变这些代的字节内容（`a_generation_without_a_physics_segment_stays_readable` 断言文件仍恰好是"快照帧 + 场景帧"）。

## 3. 身份键：不允许用数组下标对齐

物理段里每个刚体带显式身份键 `BodyKey { entity }` = ECS 实体位。恢复时的对齐规则：

1. 物理段的 `sequence` 必须等于快照帧 `sequence`，**并且**等于场景帧 `sequence`（三者同一个提交）；
2. 场景段提供的"实体映射集合" = 所有树根 `root` + 所有 `EntityBinding::entity`（排序去重）；
3. 物理段 `body_count` 不得超过该集合大小（`BodyCountExceeded`）；
4. 任一体 `entity` 不在集合中 ⇒ `UnboundBody { entity }`（fail-closed）。

这样做的理由：数组下标对齐在两处必然失效 —— 场景段在两次存档之间增删了树/实例（下标平移），或部分刚体没有对应的场景实体（服务端独有、或已被销毁但还没被 tick 回收）。显式键让"错配"变成可判定的错误而不是"把速度装到另一个刚体上"。没有场景段的物理段没有身份依据，因此 `decode_archive` 直接返回 `PhysicsSegmentError::SceneRequired`，写入侧 `encode_generation` 也在造字节前拒绝。

## 4. 校验：逐项，全部 fail-closed

构造期（`PhysicsBody::new` / `PhysicsResidencySnapshot::new`，写读两侧都跑）：

| 项 | 判据 | 错误 |
| --- | --- | --- |
| 体标识 | `entity != 0` | `InvalidEntity` |
| 姿态/速度有限性 | 全部 `is_finite()` | `NonFiniteBody { entity }` |
| 四元数单位性 | \| ‖q‖² − 1 \| ≤ `QUATERNION_NORM_SQUARED_TOLERANCE`(2e-3) | `NonUnitQuaternion { entity }` |
| 线速度上界 | ‖v‖ ≤ `MAX_LINEAR_SPEED_M_S`(10 km/s) | `VelocityExceeded { Linear }` |
| 角速度上界 | ‖ω‖ ≤ `MAX_ANGULAR_SPEED_RAD_S`(10 krad/s) | `VelocityExceeded { Angular }` |
| 休眠一致性 | `sleeping` ⇒ `quiet_ticks >= 1` 且 ‖v‖ ≤ 0.05 m/s、‖ω‖ ≤ 0.1 rad/s | `SleepInconsistent { entity }` |
| 规范化 | 严格升序、无重复 | `NotCanonical` / `DuplicateBody` |

解码期额外校验：magic、version、声明长度、CRC32、`reader.finish()`（禁止尾随字节）、`body_count` 与 `len` 自洽、段 `sequence` 与快照一致。

失败分类（`CheckpointFallback`，两者都沿既有"回退上一完整代"路径）：

- `InvalidPhysicsSegment`：CRC/长度/编码/规范化/身份错配/休眠不一致/缺场景段；
- `PhysicsSequenceMismatch`：段 sequence 与快照帧不一致。

版本类失败不走回退而是硬错（`CheckpointError::Format(FormatError::Unsupported)`）——档案本身完好，只是比本构建新。整代（快照 + 场景 + 物理）因 manifest 的 `bytes_len`/`bytes_crc32` 覆盖整文件而一起回退，回退后三者仍是同一代的一致组合。

## 5. 预算：三维，任何状态变更前检查

`PhysicsSegmentBudget { max_bodies, max_bytes, max_check_work }`，默认 `65536 / 2 MiB / 4_000_000`，一维一检查，判定为"等于接受、多一即拒"：

| 维度 | 检查点 | 计数口径 |
| --- | --- | --- |
| `Bodies` | 编码前 `check_snapshot` / 解码前 `check_counts` | `bodies.len()` |
| `Bytes` | 编码后、解码前 `check_frame_bytes` | 整帧字节数（含 header/trailer） |
| `CheckWork` | 编码前、解码循环前 `check_work` | `body_count × PHYSICS_WORK_PER_BODY(9)` |

三项都在 `encode_generation` 内、`create_dir_all` 之前完成，因此被拒的保存**目录零写入**（`each_physics_budget_shrunk_by_one_is_rejected_without_writing` 断言 `nested/` 不存在、目录为空、无残留可加载 checkpoint）。

袋口说明：`65536 × 65 ≈ 4.06 MiB > 2 MiB`，实际生效上限由 `Bytes` 先咬住，约 32,258 体；`65536 × 9 = 589,824 < 4_000_000`，因此按默认值 `CheckWork` 永不先触发，它是给调用方收紧用的（例如按平台预算把单帧校验工作量压到 1e5 以内）。

## 6. 恢复语义：接触缓存不入档，但首帧不许弹

**不入档**：暖启动冲量/接触缓存（`sdf/contact_cache.rs`）是跨 tick 的求解器缓存，不是世界状态；它依赖上一次求解的 manifold 与时间步，跨存档恢复到另一个 tick 没有意义，因此物理段只存"状态"不存"缓存"，恢复后缓存为空，由第一 tick 重新构建。这一点是显式的设计选择，不是遗漏。

**首帧不弹的证据**：`RestoredPhysicsResidency::compare_to_saved(&saved)` 给出恢复态与存档时刻态的逐分量最大差；`RecoveryContinuity::first_step_travel_bound_m(step)` 给出"缓存为空时首 tick 最多走多远"的上界 = `sqrt(最大线速度²) × step`（缓存为空只可能让接触修正滞后一帧，不可能凭空产生位移，位移只能来自恢复的线速度积分）。

测试 fixture（2 体，60 Hz，`step = 1/60 s`）实测：

- 位置/朝向/线速度/角速度最大差 **0.0**，缺体 0、多体 0，`tick_delta = 0`、`sequence_delta = 0` ⇒ `is_exact() == true`；
- 最快刚体 12.375 m/s ⇒ 首 tick 位移上界 **0.2063 m**；
- 对照：若按"回落到初始姿态"恢复，同一刚体重开的位置误差是 **2.5 m**（≈ 上界的 12.1 倍），且这份误差会在首帧一次性出现 —— 这正是物理段消除的"弹跳"。

## 7. 版本与迁移

- `FormatTag` 新增第三个枚举值 `Physics`，`FormatTag::Physics.current() = FormatVersion::new(1)`，`min_readable() = 1`（`PHYSICS_FIRST_VERSION`/`PHYSICS_VERSION` 常量）。
- **物理段 v1 是历史上第一个物理 ABI，因此没有迁移步骤**（`MigrationRegistry` 未注册任何 `FormatTag::Physics` 边，`ArchiveVersions::version_of(Physics) -> None`）。这符合本项目"不保留旧 abi"的口径：升级时不做字段级迁移，而是由 `migrate_with` 把物理段**原样重新编码**进新代（`PreparedMigration.physics`），避免"迁移一次就把模拟重置一次"这种回归。
- 不兼容行为显式：本构建只读 version 1。读到更高版本 ⇒ `PhysicsSegmentError::UnsupportedVersion` 且 `reason = FromNewer`（⇒ `FormatError::Unsupported`，拒绝降级）；读到 0 ⇒ `reason = TooOld`。两者都不会被静默回退成"没有物理段"，因为那等于静默丢掉已提交的模拟状态。
- manifest 布局不变（仍 40 字节），`MANIFEST_VERSION` 不升；物理段是同一 generation 内的附加帧，不新增文件类型。

## 8. 可执行证据（`text/unit/physics_tests.rs`，17 项）

fixture：1 个 sector + 1 棵树（root 实体 `0x9000_0000_0000_0001`，2 条 `EntityBinding` 指向 `0x...0100` / `0x...0101`），2 个刚体（12.375 m/s 与 8.5 m/s），`PWH1` 帧 164 字节。

1. 往返逐字节：`encode→decode→encode` 相同、字段全等、版本 = 1、帧长 164。
2. 真实重开：两代都带物理段，`open` 后 `physics()` 等于 g2 的段，`restore_physics()` 的 `sequence=3`、`tick=180` 保持一致。
3. 向后兼容：只写场景段的代不含 `PWH1`，文件仍恰好 = 快照帧 + 场景帧，重开后 `physics()/restore_physics()` 均为 `None`，场景段仍在。
4. 身份错配（scenario 1）：手写 g2（manifest CRC 自洽）里放一个场景未绑定的实体 ⇒ 回退 g1，分类 `InvalidPhysicsSegment`，回退代带回 g1 的物理段。
5. 身份错配（scenario 2）：物理段 `sequence=5` 而场景/快照为 3 ⇒ 回退 g1，分类 `PhysicsSequenceMismatch`。
6. 身份缺依据：只有 `PWH1` 没有 `PWS2` 的 g2 ⇒ 回退 g1，分类 `InvalidPhysicsSegment`。
7. 写入侧同规则：`save_complete(snapshot, None, Some(physics))` ⇒ `Physics(SceneRequired)`，`nested/` 未创建、目录空。
8. 三项预算各减一 ⇒ `BudgetExceeded{Bodies|Bytes|CheckWork}`，且目录零写入、无残留 checkpoint；等于上限则提交成功并可往返。
9. 截断穷举：物理段的 164 个字节位置逐一截断，全部回退 g1（`LengthMismatch`）并带回上一代物理段。
10. 翻位穷举：164 × 8 = 1312 个位逐一翻转，全部回退 g1（`ChecksumMismatch`）。
11. 首 tick 无弹跳：见 §6 的实测数字（差 0.0 / 上界 0.2063 m / 对照 2.5 m）。
12. 确定性：两次相同操作的两个目录，generation 字节与 manifest 字节完全相同；同一状态两次编码相同。
13. 单体验证：NaN 位姿、零四元数、超界线速度、运动中的睡眠体、`quiet_ticks = 0` 的睡眠体、零实体逐一被拒。
14. 集合规范化：乱序 ⇒ `NotCanonical`，重复 ⇒ `DuplicateBody`。
15. 过期/超前：`restore(3)` ⇒ `StaleSequence{2,3}`，`restore(1)` ⇒ `SequenceMismatch{2,1}`（不静默吞掉）。
16. 空段：0 体的 `PWH1` 可往返、可恢复，且仍要求场景段存在。
17. `decode_archive`：三段齐全时一次返回 `(snapshot, scene, physics)`，`into_all()` 与访问器一致。

验证（真实执行，`CARGO_TARGET_DIR=/private/tmp/prism-t-pphys`，`CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=3`）：

- `cargo test -p prism_world_persist --offline --features std`：**138 lib 全绿**（既有 121 + 新增 17）+ 2 `checkpoint_recovery` + 2 `journal_process_lock`；默认 feature 仍为 7 个 lib 测试全绿。
- `cargo fmt -p prism_world_persist -- --check`：退出 0。
- `cargo clippy -p prism_world_persist --offline --features std --all-targets -- -D warnings`：本次新增/修改文件零告警；唯一剩余告警是既有 `src/log.rs:116` 的 `explicit_counter_loop`（本次未触碰该文件）。

## 9. 边界（未完成部分）

- 只持久化"刚体状态"，不持久化关节/约束求解器内部状态、形状缓存、broadphase 结构：这些在恢复后由 physics bridge 重建。
- 不持久化接触缓存（见 §6），因此恢复首 tick 的接触法向/冲量需要一帧暖启动；已用 `first_step_travel_bound_m` 给出可验证的"不许弹"上界，但"接触求解质量在首帧与连续运行帧完全一致"未做逐接触对比（需要 physics bridge 侧的可观测接口，超出本 crate 只读边界）。
- 本 crate 不知道哪些刚体"应该有"物理段：`validate_against_scene` 只保证"物理段里的体都能在场景里找到身份"，不保证"场景里每个应模拟的实体都在物理段里"。缺失体的检测在 `compare_to_saved`（`missing_bodies`），需要调用方提供对照段。
- `tick` 只做保存/恢复与差值报告，不参与一致性判定（不同平台的固定步长可能不同，用 tick 相等当判据会误伤）。
- 未做跨平台掉电语义验证；`sequence` 由 `CheckpointedWorld` 保证与 journal 对齐，直接调 `CheckpointStore::save_complete` 的调用方需自行保证 `physics.sequence() == snapshot.sequence() == scene.sequence()`（不一致会被拒，不会写坏档案）。
- 未实现"物理段独立增量"：任何物理段变化都导致整帧重写（体状态是全局一致量，字段级 delta 收益低于风险）。

## 10. 多维质量评估（8 维）

| 维度 | 结论 | 依据 |
| --- | --- | --- |
| 正确性 | 强 | 17 项可执行证据；往返逐字节、穷举截断/翻位全部回退，无"半可读"状态 |
| 一致性/原子性 | 强 | 三段同文件同 manifest CRC，整代一起回退；写入前完成全部校验 |
| 崩溃安全 | 强 | 校验全部前置于 `create_dir_all`，被拒的保存目录零写入；提交点仍是 manifest 的 `rename` |
| 确定性 | 强 | 规范升序编码 + `to_bits()` 原始位 + 无格式化，两次编码逐字节相同（有测试） |
| 性能 | 良 | 每体 65 字节 / 9 work 单位，2 MiB 上限约 3.2 万体；无压缩、无二次扫描 |
| 兼容性 | 良 | 无段即旧格式（可读、不报错、不改字节）；但 v1 是首个 ABI，不提供向旧版降级 |
| 可观测性 | 良 | 两个新 fallback 分类 + `RecoveryContinuity` 五项差值 + `BodyCountExceeded`/`UnboundBody` 带具体实体 id |
| 可维护性 | 良 | 与场景段同构（同样的帧样式/预算/fail-closed 路径），新增约 1700 行含测试，公共 API 只增不改 |
