# 场景驻留快照持久化（PWS1 场景段）

目标：checkpoint 不只保存 `WorldState`，还保存「哪些 sector 已驻留、每棵场景树的身份/根实体/实例数/实体映射/变体 override，以及它们的 generation」，使重启后可以恢复已加载的场景，而不是退化到空世界或全量重建。

## 1. 依赖方向

`prism_world_persist` **没有**任何 `prism_world`/`prism_scene` 依赖（`cargo tree -p prism_world_persist --depth 1` 只输出自身；反过来 `pkg/prism_world/Cargo.toml`、`pkg/prism_world_runtime/Cargo.toml` 等依赖本 crate）。因此场景快照类型是本 crate 内自带的镜像类型，不引入外部依赖、不改 `Cargo.lock`：

| 持久化类型 | 镜像的引擎语义 |
| --- | --- |
| `TemplateId(u128)` | `prism_asset::StableGuid` |
| `SectorKey { level, x, y, z }` | `prism_world_stream::SectorId` |
| `SceneTreeKey { template, id }` | `prism_world::scene_transaction::SceneTreeKey` |
| `EntityBinding { entity, local }` + `LocalInstanceId(u64)` | ECS `Entity`（`to_bits()`）到场景本地实例 id 的映射 |
| `InstanceVariant { persistent, tier, overrides }` | `prism_scene::InstanceVariant` |

实体编号按引擎 `Entity::to_bits()`（`generation << 32 | index`）的 `u64` 原样持久化；解码/构造时高 32 位为 0 即视为非法（引擎侧 `Entity::from_bits` 也拒绝 generation 0）。

## 2. 格式：同一 generation 文件的第二个帧

场景段**追加在 `PWP1` 快照帧之后、同一个 generation 文件内**，不新增文件、不改 manifest 布局（`MANIFEST_VERSION` 仍为 1，manifest 仍为 36 字节内容 + 4 字节 CRC）。这样「同批提交、同批 CRC、同一 sequence」由单文件天然保证：manifest 的 `bytes_len`/`bytes_crc32` 覆盖快照帧 + 场景段，任何一段出错都会整代不可读并回退上一代。

```
generation file = PWP1 frame ‖ [PWS1 frame]

PWS1 frame:
  magic     : 4B  "PWS1"
  version   : u8  = 1
  len       : u32le    payload 字节数
  payload   : ...
  crc32     : u32le    只覆盖 payload

payload:
  sequence        : u64
  sector_count    : u32
  sectors[]       : level u8, x i64, y i64, z i64, generation u64
  tree_count      : u32
  trees[]         : template u128, id u64, generation u64, root u64 (0 = None),
                    instances u32, variant_flag u8,
                    [persistent_flag u8, [persistent u128], tier u8,
                     OverrideDelta: count u32 + (field u64 + value)],
                    binding_count u32, bindings[] (entity u64, local u64)
```

编码是规范化的（`NotCanonical`）：sector 按 `SectorKey` 严格升序、树按 `SceneTreeKey` 严格升序、bindings 按 entity 严格升序；重复即 `DuplicateSector`/`DuplicateTree`/`EntityConflict`。`OverrideDelta` 复用既有 codec 的规范化 delta 编码，但拒绝 `OverrideValue::Delete`（删除不是「驻留状态」，返回 `DeleteOverride`）。

向后兼容：旧 generation 只有 `PWP1` 帧，解码时剩余字节为空即「无场景段」，`LoadedCheckpoint::scene()` / `restore_scene()` / `resume_world()` 都返回 `None`/`Ok(None)`，不是错误。

## 3. 恢复语义与错误面

- `CheckpointStore::load*` 返回 `LoadedCheckpoint`，新增 `scene()` 与 `into_parts()`；`CheckpointedWorld::open*` 同时恢复 world state 与场景段。
- `CheckpointedWorld::scene()`：checkpoint 附带的场景段（可能为 `None`）。
- `CheckpointedWorld::restore_scene()`：把场景段与本次恢复的 `report.base_sequence()` 绑定（`SceneResidencySnapshot::restore(sequence)`），得到 `RestoredSceneResidency`；`scene()` 的 sequence 与 checkpoint 不一致时 `SequenceMismatch`（段比 checkpoint 新）或 `StaleSequence`。
- `CheckpointedWorld::resume_world(&dyn SceneTemplatePresence, Option<&SceneGenerationExpectation>)`：显式入口，`None` 表示该 checkpoint 是旧格式。`SceneTemplatePresence` 只用于**重建几何前的模板可用性检查**（`TemplateMissing`），解析结构本身不需要 provider。`SceneGenerationExpectation` 由调用方给出「重开时仍应有效」的 sector/树 generation，任一不符即 `StaleSectorGeneration`/`StaleTreeGeneration`/`MissingSector`/`MissingTree`。
- 实体映射不完整（`bindings.len() != instances`）在构造期与 `restore` 都 fail-closed（`EntityMappingIncomplete`），不会静默丢弃未知实例。
- 读取侧错误分类：`CheckpointFallback::InvalidSceneSegment`（CRC/长度/编码/规范化失败）与 `CheckpointFallback::SceneSequenceMismatch`（段 sequence 与快照帧不一致），二者都走既有「回退上一完整代」路径；只读的 manifest/长度/CRC 失败仍是 `LengthMismatch`/`ChecksumMismatch`，因此整代（快照 + 场景）一起回退。
- `AheadOfJournal` 逻辑不变：`load_at_most(journal_end)` 仍跳过超前 generation 并整体回退，回退后的场景段与回退后的快照 sequence 保持一致（段与快照在同一次提交里写入）。

## 4. 预算

`SceneSegmentBudget` 四维独立，默认 `MAX_SCENE_SEGMENT_BYTES = 4 MiB`、`MAX_SCENE_SECTORS = 4096`、`MAX_SCENE_TREES = 4096`、`MAX_SCENE_ENTITY_BINDINGS = 262144`：

- 条目预算（sector/树/映射）在编码前检查（`check_counts`），帧字节预算在编码后检查（`check_frame_bytes`）；
- 任何一项超限仍是 `CheckpointError::Scene(SceneSegmentError::BudgetExceeded { .. })`，且发生在 `create_dir_all` 之前 —— 目录零写入；
- `CheckpointStore::with_scene_budget(budget)` 可收紧；`snapshot` 总长度预算（`MAX_CHECKPOINT_BYTES`）仍在拼接后统一检查。

## 5. 可执行证据（`text/unit/scene_tests.rs`，10 项）

fixture：2 个 sector（generation 3 / 7）+ 3 棵树（`TEMPLATE_A/1` gen 2、`TEMPLATE_A/2` gen 5、`TEMPLATE_B/3` **原地更新过** gen 11），共 6 条实体映射；该 fixture 的 `PWS1` 帧长 410 字节（payload 397）。

1. 往返：保存 → 关 → `open` → 场景段与保存前逐字段相等（sector/树 key、generation、root、instances、bindings、variant 的 persistent/tier/override 值），`restore_scene()` 的 `replay_sequence` 与 `report.base_sequence()` 相等，journal 尾事务重放 1 笔、state 恢复。
2. 崩溃点-截断：场景段覆盖的 410 个字节位置逐一截断，全部回退到上一代 g1（`LengthMismatch`），且回退代带回上一代的场景段。
3. 崩溃点-翻位：410 × 8 = 3280 个位逐一翻转，全部回退 g1（`ChecksumMismatch`）。
4. 向后兼容：`checkpoint()` 写出的旧格式代不含 `PWS1`，`decode_checkpoint_bundle` 返回 `scene() == None`，重开后 `scene()/restore_scene()/resume_world()` 均为 `None`，world state 仍生效（重放 0 笔）。
5. 一致性-显式拒绝：场景段 sequence(7) ≠ 快照 sequence(5) 时 `save_with_scene` 返回 `SequenceMismatch`，`nested/` 目录未被创建、目录为空、无残留可加载 checkpoint；解码器对同样拼接的字节也返回 `SequenceMismatch`。
6. 一致性-回退：`load_at_most(2)` 跳过超前代并回退 g1（`AheadOfJournal`）且带回 g1 的场景段；`load_at_most(1)` 返回 `NoValidCheckpoint { generation: 2, reason: AheadOfJournal }`；journal 被截到 8 字节头后 `open` 同样 fail-closed；journal 恢复后重新用 g2 与其场景段。
7. `resume_world`：全模板可用时返回场景段；缺 `TEMPLATE_B` 返回 `TemplateMissing`；`StaleSequence`/`StaleSectorGeneration`/`StaleTreeGeneration`/`MissingTree`/`MissingSector` 各自可触发，且满足的 expectation 通过。
8. `restore`：`EntityMappingIncomplete`（2 instances / 1 binding）、`StaleSequence`、`SequenceMismatch` 都可触发。
9. 预算：四项各减一 → 分别 `BudgetExceeded{Bytes|Sectors|Trees|EntityBindings}`，且 `nested/` 不存在、目录空、无残留 checkpoint；精确等于上限则成功并可往返。
10. 构造期拒绝：非规范顺序（sector/树/bindings/expectation）、重复 sector/树、重复 binding、零 generation 实体、`tier > 3`、`Delete` override 全部显式报错。

验证（真实执行，`CARGO_TARGET_DIR=/private/tmp/prism-t-scenep`，`CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2`）：

- `cargo test -p prism_world_persist --offline --features std`：48 lib（既有 38 + 新增 10）+ 2 `checkpoint_recovery` + 2 `journal_process_lock` 全绿；默认 feature 仍为 7 个 lib 测试。
- `cargo fmt -p prism_world_persist -- --check` 干净。
- `cargo clippy -p prism_world_persist --all-targets --no-deps --offline -- -D warnings`：本次新增/修改文件零告警；既有告警两条（`src/log.rs:100` `explicit_counter_loop`、`tests/journal_process_lock.rs` 8 处 `needless_borrow*`）未修。

## 6. 边界

- 只持久化「驻留状态与实例变体」，不持久化几何/网格/材质：`resume_world` 的 provider 仍负责重建几何，缺模板即 `TemplateMissing`。
- 场景段与快照绑定在同一 generation 文件，因此没有「只有场景段、没有快照」的组合；也不支持独立更新场景段（必须整代重写）。
- 未做跨平台掉电语义验证；`sequence` 由调用方（`CheckpointedWorld`）保证与 journal 对齐，直接调用 `CheckpointStore::save_with_scene` 的调用方需自行保证 `scene.sequence() == snapshot.sequence()`（不一致会被拒）。
- 场景树候选/模板 id 仍由调用方提供；本 crate 不解析 cell 载荷，也不判断迁移是否必要。
