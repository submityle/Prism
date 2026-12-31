# prism_scene 模块设计（中文）

本文是 `pkg/prism_scene` 的**模块级**设计补充，只覆盖仓库根
`docs/prism_scene_design_zh.md` 尚未展开到「接口与不变量」层面的部分：起
`v0.13.0` 的**编辑事务与撤销/重做栈**（编辑器侧的「一次拖拽 = 一个 undo 单元」）。

系统级语义（模板/实例/嵌套/驻留的整体模型）仍以仓库根设计文档为准；本文只补齐四
件事：反向命令**怎么造出来**、「commit 前失败零改动」的证明链、四项预算的计费口
径、以及「不可撤销」在类型层怎么表达。

---

## 1. 编辑事务与撤销/重做（`edit_history`，v0.13.0）

模块入口在 `pkg/prism_scene/src/edit_history.rs`，`#[cfg(feature =
"materialize")]`。它**不**新增世界写入原语：组件写入仍然走
`entity_update::ComponentWrite`，实例增删仍然走
`nested_runtime::spawn_nested_typed` / `SceneTreeSpawn::despawn_tree`，变体切换仍
然只写 `SceneInstance` 锚点，热重载仍然走
`template_hot_reload::apply_prepared_hot_reload`。本模块只负责三件事：捕获反向、
把多个命令合成一个单元、以及守住预算。

### 1.1 契约前提

| 前提 | 结论 |
|---|---|
| `World` 不能 `Clone`，没有整世界快照 | 撤销不依赖快照，只依赖**命令级反向** |
| 既有范式：`&World` 上校验/准备，单点不可失败提交 | 本模块照抄：`prepare`（零写）→ 预算（零写）→ `forward`（单点） |
| `#![forbid(unsafe_code)]`、`no_std + alloc` | 只用 `alloc` / `core`，不用 `std` 集合 |
| 组件不要求 `Clone` | 只有**具名**命令（`set_component` / `clear_component`）要求 `C: Component + Clone`，因为要捕获前像 |

### 1.2 命令模型：数据是描述，闭包是能力

`EditCommand` 是封闭枚举（`CommandBody::{Component, Insert, Remove, Variant,
Reload}`），每个变体自带：

- **描述**：`EditKind`（`ComponentWrite` / `InstanceInsert` / `InstanceRemove` /
  `VariantSwitch` / `TemplateReload`），用于 receipt 与错误；
- **能力**：`forward: Op`（正做）与 `inverse: Option<Op>`（反做）。可逆命令两个
  方向都是 `Op::Repeat(Box<dyn FnMut(&mut World) -> bool>)`。

`Op` 是内部类型，两个变体：

```rust
enum Op {
    Once(Box<dyn FnOnce(&mut World) -> bool>),   // 只给不可逆的 barrier 用
    Repeat(Box<dyn FnMut(&mut World) -> bool>),  // 可逆命令双向都是它
}
```

**为什么双向都用 `FnMut` 而不是「前向 `FnOnce` + 反向 `FnOnce`」**：redo 要把同一
个单元再正放一次，undo 之后还可能再 undo/redo，任何 `FnOnce` 都会被消费掉。用
`FnMut` 后，`undo`/`redo` 都能对同一个单元反复回放，**不需要重新 prepare**，也就
不存在「重新 prepare 时世界已经变了，捕获到错的前像」这条失效路径。这是本模块最
关键的一个决策：反向能力在**构造命令时**一次性烘焙，之后永不重读世界。

### 1.3 反向命令的构造方式（逐命令）

| 命令 | 构造器 | 前像从哪来 | 反向是什么 |
|---|---|---|---|
| 组件写 | `set_component::<C>(&World, Entity, C)` | 构造时 `world.get::<C>(entity).cloned()` | 有前像则写回，无前像则 `ComponentWrite::remove` |
| 组件清 | `clear_component::<C>(&World, Entity)` | 同上（必为 `Some`，否则 `NoSuchComponent`） | 写回前像 |
| 实例增 | `insert_instance(template, provider, limits)` | 不需要前像；provider 在构造时校验 `template` 可解析 | `despawn_tree` 掉 forward 刚 spawn 的那棵树 |
| 实例删 | `remove_instance(&World, SceneTreeSpawn, Option<Box<dyn InstanceRestorer>>)` | `SceneInstance` 克隆 + 调用方提供的 restorer | 用 restorer 重建同模板树；无 restorer ⇒ 不可逆 |
| 变体切换 | `switch_variant(&World, Entity, InstanceVariant)` | 旧 `SceneInstance` 克隆 | 写回旧 `SceneInstance` |
| 热重载 | `apply_hot_reload(PreparedReload)` | 没有前像（类型擦除迁移） | **无**，恒不可逆 |

两个细节值得单独说明：

**增删的句柄传递用槽位，不用「事后扫世界」。** `insert_instance` 的 forward 把
spawn 出来的 `SceneTreeSpawn` 放进 `Rc<RefCell<Option<SceneTreeSpawn>>>`，inverse
从同一个槽位 `take()` 出来 despawn；`remove_instance` 反过来，构造时槽位里是调用
方给的树，restorer 在 undo 时把新树写回槽位。槽位是命令**自带**的状态，因此
undo/redo 任意次数都能精确配对，而不需要「找出刚才是哪棵树」。

**删除的正向校验看槽位里当前的树，不看构造时捕获的 `Entity`。** undo 之后世界里的
实体是 restorer 新建的（`Entity` 位模式必然不同），若 forward 去
`world.contains(捕获的 root)`，redo 会永远 false。所以 forward 校验的是
`tree.root.root` —— 槽位里那棵树的根。这一条是测试
`irreversible_removal_is_refused_by_the_type_and_can_be_discarded` 直接钉住的。

### 1.4 事务：`begin` / `apply` / `commit` / `rollback`

```text
begin()                 // 只检查：未污染、无未闭合事务、深度预算
apply(world, edit)      // 三遍：prepare（零写）→ 预算（零写）→ forward（单点）
commit()                // 把 open 单元推入 undo 栈；redo 栈清空
rollback(world)         // 反向回放已应用步骤；不产生 undo 单元
```

`apply` 内部顺序（`apply_inner`）刻意与既有 `entity_update` 三段式对齐：

1. **prepare**：`ReversibleEdit::into_prepared` 已在构造命令时完成；此处复跑的是
   `EditCommand` 的 `validate`（实例增：provider 仍能解析该模板）与
   `world.contains` 类判据 —— 全部只读，失败返回
   `NoSuchEntity` / `ProviderUnavailable` / `Diverged(kind)`。
2. **预算**：`max_commands_per_transaction`（`self.open.steps.len() + 1`）、
   `max_command_bytes`、`max_total_bytes`（`total_bytes + bytes`），第一项超限即
   `Err(Budget{scope, limit, requested})`。**这一遍之前世界一个字节都没动。**
3. **forward**：调 `Op::repeat`。返回 `true` 才算应用；返回 `false` 视为「该命令
   内部原子失败、世界无变化」，映射成 `EditError::Rejected{kind}`，
   `apply` 随即 `rollback` 已应用的步骤。

`commit` 时再查一次 `max_undo_units` 与 `max_total_bytes`（`begin`/`apply` 通常
已经拦住，这里是兜底）；不符则 `Err(Budget)` 且事务仍开着，调用方必须
`rollback`。

### 1.5 零改动保证：证明链

设事务已应用 k 步，第 k+1 步在阶段 i 失败。三类失败的世界状态：

| 失败阶段 | 已写入 | 恢复动作 | 结果 |
|---|---|---|---|
| prepare（含 `begin` 的深度检查） | 0 字节 | 无 | 世界与事务前逐位相同 |
| 预算（含 `commit` 的深度/总量检查） | 0 字节（本步） | 无 | 同上 |
| forward 返回 `false` | 可能半改（理论上） | `rollback` 反向回放 1..=k 步 | 世界回到事务前 |

`rollback` 之所以「不可失败」：每一步的反向操作要么是 `insert` 写回前像、要么是
`remove`/`despawn` 掉 forward 自己造出来的东西，都是**幂等可重放**的 `FnMut`，其
返回值只用来判断「世界是否真的变了」。若某一步反向返回 `false`，说明世界已经偏离
两栈，日志被 `poison()`：清空 undo/redo 并让后续所有操作返回
`EditError::Poisoned`（fail-closed，而不是带着错位的栈继续工作）。

`apply_standalone` = `begin` + `apply` + `commit`，`commit` 被拒时同样回滚，是
「单命令即一个 undo 单元」的便捷入口。

### 1.6 undo / redo 语义

- `undo()` 取 undo 栈顶单元，**原地倒序**遍历 `steps.iter_mut().rev()` 调
  `inverse`，然后整单元推入 redo 栈。**不 `pop` 步骤**：步骤必须留在单元里，否则
  redo 拿到的单元是空的（这是实现期真实踩到的 bug，见 §1.9）。
- `redo()` 取 redo 栈顶单元，**正序**遍历 `steps.iter_mut()` 调 `forward`，然后推
  回 undo 栈。
- `commit()` 一旦把新单元推入 undo 栈，**清空 redo 栈**（`CommitReceipt::dropped_redo`
  报告清掉几个单元）：产生新编辑后，原来那条分支不复存在。这一条也被
  `a_new_edit_invalidates_the_redo_stack` 钉住。
- 任一反向/正向操作返回 `false` ⇒ `poison()` + `Err(Rejected{kind})`，两栈清空。
- `undo_bytes()` / `total_bytes()` 让调用方可断言内存占用；`clear()` 返回
  `ClearReceipt{units, bytes}` 并清空两栈（不触碰世界）。

### 1.7 四项预算与计费口径

| 范围 | 字段（默认） | 何时检查 | `used` 含义 |
|---|---|---|---|
| `CommandsPerTransaction` | `max_commands_per_transaction`（64） | `apply` 前 | 本事务已应用 + 本命令 |
| `UndoDepth` | `max_undo_units`（128） | `begin` 前、`commit` 时 | undo 单元数（含新单元） |
| `CommandBytes` | `max_command_bytes`（1 MiB） | `apply` 前 | 单命令计费字节 |
| `TotalBytes` | `max_total_bytes`（8 MiB） | `apply` 前、`commit` 时 | undo **与** redo 两栈之和 |

字节是**策略计费**，不是分配器字节，公式写死在模块常量里，因此可断言、可复现：

| 命令 | 计费 |
|---|---|
| 组件写/清 | `COMPONENT_EDIT_OVERHEAD(64) + 2 × size_of::<C>() + size_of::<Entity>()` |
| 实例增 | `INSTANCE_EDIT_OVERHEAD(96)`（无 restorer）/ `+ size_of::<SceneInstance>()`（有） |
| 实例删 | `INSTANCE_EDIT_OVERHEAD(96) + size_of::<SceneInstance>()`（带 restorer）/ 无 restorer 时不可逆，不进栈 |
| 变体切换 | `VARIANT_EDIT_OVERHEAD(32) + 2 × size_of::<SceneInstance>()` |
| 热重载 | `RELOAD_ITEM_BYTES(128) × prepared.len()`（只作 barrier 记账，不进栈） |

`OverflowPolicy` 两种：

- `Reject`（默认）：超限即拒，**绝不静默丢历史**；`begin` 在 `Reject` 下先查深
  度，因此「先写后拒」不存在。
- `EvictOldest`：`commit` 时从 undo 栈**最旧**开始淘汰，直到深度与总字节都装得
  下，淘汰数写进 `CommitReceipt::evicted`。

两种策略下四个 `Budget{scope, limit, requested}` 都是 fail-closed，且都在写入之
前或之后**立即回滚**，不会留下半份状态。

### 1.8 不可撤销的显式表达（类型层）

- `EditCommand::into_reversible(self) -> Result<ReversibleEdit, IrreversibleEdit>`：
  **唯一**能把命令送进日志的入口。`ReversibleEdit` 字段私有，只能由这个函数产
  出，因此「往 undo 栈里塞一条没有反向的东西」在类型层就不可能。
- `IrreversibleEdit { kind, reason: IrreversibleReason, command: Box<EditCommand> }`
  是**可检查的拒绝**，不是 panic：调用方拿到后可以 `reason()` 判因、`as_error()`
  转 `EditError::Irreversible{kind, reason}`、`into_command()` 取回原命令，或者
  `discard(&mut World) -> Vec<SceneTreeSpawn>` 释放它仍持有的资源（staged 的热重
  载代、待删除的 live 树），并把树句柄还给调用方 —— 不丢句柄。
- 两类不可逆原因：
  - `ExternalProvider`：删除没有 restorer，世界里没有任何东西记得「模板 + provider」，
    无法精确重建；
  - `TypeErasedPayload`：热重载是类型擦除的逐组件迁移，旧值不在命令手里。
- 唯一的执行通道是 `EditHistory::apply_barrier(world, EditCommand)`：清空 undo 与
  redo（`BarrierReceipt::cleared_undo/cleared_redo`），执行该命令，返回
  `reversibility: Irreversible(...)` 与 `reloaded: Vec<SceneTreeSpawn>`（热重载会
  换掉 live 树，句柄必须还给调用方，否则新实体无人持有 = 泄漏）。barrier 之后
  `undo()` 返回 `NothingToUndo`。

### 1.9 实现期修掉的真实缺陷（供后来者避坑）

1. `undo` 用 `steps.pop()` 抽干步骤再推入 redo ⇒ redo 单元为空、`RedoReceipt.commands == 0`、
   实体不恢复。改为原地 `iter_mut().rev()`。
2. 删除的 forward 校验构造时捕获的 `root` 实体 ⇒ undo 后 restorer 新建实体，
   redo 永远 `false`。改为校验槽位里当前树的根。
3. `IrreversibleEdit` 内含闭包不能 `derive(Debug)` ⇒ 手写 `Debug`（只打
   kind/reason）。
4. `Step.bytes` 无读者 ⇒ 删字段（单元字节仍记在 `EditUnit.bytes`）。
5. `core::mem::size_of` 全路径触发 `unused_qualifications` ⇒ 测试里 `use
   core::mem::size_of;`。

### 1.10 确定性

同一命令序列两遍，世界逐位相同（`the_same_sequence_twice_is_bit_identical`）：

- 命令构造只读世界，不消耗任何全局计数器；`EditUnit::id` 从 0 递增，但只出现在
  receipt 里，不参与世界写入。
- spawn 走 `spawn_nested_typed` 的确定性 remap，`Entity` 位模式只由「世界当前实体
  数 + 计划」决定，因此相同路径从空世界重建得到相同位模式。
- 回放不做任何遍历顺序相关的操作：每个单元内的步骤顺序由 `apply` 顺序决定。

「逐位相同」的判据与既有测试一致：`(Entity::to_bits, Marker.0, Option<(x.to_bits,
y.to_bits)>)` 按树内 local 顺序排列的快照 + `entity_count()` +
`abandoned_nested_stage_leaks()`。

### 1.11 可执行证据

`pkg/prism_scene/text/unit/edit_history.rs`，14 项：

- 单命令：`write_undo_restores_the_world_and_redo_replays_it`（`Transform` 从
  `(1.0, 2.5)` 写到 `(3.0, -4.5)`；undo 后两个分量按 `to_bits` 回到 `(1.0, 2.5)`，
  redo 后回到 `(3.0, -4.5)`）、
  `a_cleared_component_comes_back_on_undo`（前像为 `None` 时反向是移除）。
- 单元：`one_unit_undoes_every_command_of_a_transaction`（一次拖拽 3 条命令，一次
  undo 全回退，`UndoReceipt.commands == 3`）。
- 失败：`a_failed_command_aborts_the_transaction_without_changes`（`fail_after = 0`
  的 provider ⇒ `Rejected`；`entity_count()` 与全部组件值不变、`undo_units() == 0`、
  `commit()` 返回 `NoTransaction`）。
- redo 失效：`a_new_edit_invalidates_the_redo_stack`（undo 后做新编辑 ⇒
  `can_redo() == false`、`redo() == Err(NothingToRedo)`、`dropped_redo == 1`）。
- 预算：`budgets_refuse_before_any_write`（四个 scope 各拒绝一次，`limit`/`requested`
  精确，世界逐位不变）、`evict_oldest_keeps_the_stack_bounded`（`EvictOldest` +
  深度 2 ⇒ 第三个单元淘汰 1 个，`evicted == 1`；`clear()` 后 units/bytes 归零）。
- 不可逆：`irreversible_removal_is_refused_by_the_type_and_can_be_discarded`（无
  restorer ⇒ `Err(ExternalProvider)`，`discard` 后世界与泄漏计数不变；带 restorer
  的删除 undo/redo 往返）、`hot_reload_is_a_barrier_that_clears_both_stacks`
  （`Err(TypeErasedPayload)`、`discard` 取回树、barrier 清栈、marker 由组件写推到
  60 再由 reload 的 `+1` 到 61、之后 `undo() == Err(NothingToUndo)`）。
- 实例：`instance_insert_undo_and_redo_round_trip`（`entity_count()` 2 → 4 → 2 →
  4）、`variant_switch_undo_is_exact`（undo 后 `SceneInstance` 逐位等于旧值）。
- 漂移：`a_standalone_edit_on_a_drifted_world_is_refused`（目标实体已消失 ⇒
  `NoSuchEntity`，日志不变）、`an_unregistered_component_is_refused`（未注册 ⇒
  `UnregisteredComponent`）。
- 确定性：`the_same_sequence_twice_is_bit_identical`。

### 1.12 边界与未完成

- 变体切换只写 `SceneInstance` 锚点（`overrides` / `persistent` / `tier` 三个
  `pub` 字段）。组件级的 override **回放**仍由 runtime 的 `override_replay` 在下一
  帧完成，本命令不逐组件写反射前像 —— 因此撤回锚点后组件值要等回放才一致。这是
  有意的边界：把逐组件前像也塞进命令会让「一次变体切换」的字节预算与撤销延迟不可
  控。需要逐组件精确回滚时，请组合 `set_component` 命令。
- 模板身份发生变化的「切换」不是 `switch_variant`：它是
  `remove_instance` + `insert_instance`（两个单元），因为模板 guid 变更是两条不同
  命令，硬塞进一个单元会让反向构造无解。
- `remove_instance` 的反向依赖调用方注入 `InstanceRestorer`；crate 内不提供「按
  `SceneInstance` 猜模板」的实现（世界里没有模板表，猜测会破坏 fail-closed）。
- `EditUnit::id` 单调递增但 `clear()` 不重置（只影响 receipt 可读性）。
- 日志不做线程安全包装：`EditHistory` 是 `!Sync` 的编辑器侧单线程对象。

## 2. 可持久化的编辑记录与确定性重放（`edit_log`，v0.20.0）

§1 的撤销栈是**进程内**对象：`Step` 里放的是
`Op::Once(FnOnce(&mut World)->bool)` / `Op::Repeat(FnMut(&mut World)->bool)`，闭包捕获
任意 Rust 值，无法序列化，因此崩溃或重启后 undo/redo 全丢。本节记录把它们变成
**可落盘、可重放、由值唯一确定**的记录层的口径与取舍。

### 2.1 为什么是「第二份描述」而不是把闭包序列化

闭包不可序列化是语言层事实，任何「序列化闭包」的方案都会退化成把闭包的操作数重新
表达一遍。因此本模块不尝试省掉记录，而是**显式维护两份等价描述**：

| 描述 | 用途 | 形式 |
|---|---|---|
| `EditCommand`（§1） | 当场执行 + undo/redo | 闭包对（`forward`/`inverse`） |
| `EditRecord`（§2） | 落盘 + 跨进程重放 | 声明式数据（`EditOp` 列表） |

两者的绑定点是 `EditCommand::with_record`：调用方在构造命令时同时给出声明式记录，
`EditHistory` 把它随 `Step` 一起存下（`recorded_units()` 读回）。**没有记录的命令
不会被静默跳过** —— 只要撤销栈里有一个 `Step` 没带 `record`，`recorded_units()`
返回 `EditLogError::UnrecordedUnit { unit }`，因为「部分单元可重放」比「全不可重放」
更危险。

### 2.2 wire 格式（`PWED` / 版本 1）

记录帧（一帧 = 一个 undo 单元）：

```
magic "PWED" (4) | version u16 | flags u16 | unit_id u64 | op_count u32 | body_len u32
| body (body_len) | crc32 u32           (CRC-32 IEEE，覆盖前 24 字节头 + body)
```

`body` 是 `op_count` 个 op，op 由 tag 分派：

| tag | 变体 | 载荷 |
|---|---|---|
| 1 | `Value` | `instance u64 | component u64 | 前像 presence+bytes | 后像 presence+bytes` |
| 2 | `Overrides` | `instance u64 | 前像 presence+bytes | 后像 presence+bytes`（字节 = `OVRD` 规范编码，原样搬运） |
| 3 | `Instances` | 两侧 `InstanceDelta`（`removed` 严格升序 `u64` 列表 + `added` 的 `InstanceSeed` 列表） |
| 4 | `Anchor` | `instance u64 | 前像 presence+u32 | 后像 presence+u32` |

重放目标 `SceneEditState` 自己的编码（`PWSX` / 版本 1）同样由值唯一确定：
`BTreeMap<(instance, component), bytes>` / `BTreeMap<instance, bytes>` /
`BTreeMap<local, InstanceSeed>` / `BTreeMap<local, u32>` 四个全序映射，键升序写出，
`count` 前缀 + 定长字段 + 长度前缀载荷。

**唯一性如何被强制**：`decode_record` / `SceneEditState::decode` 在结构校验之后
**重新编码一遍**并与输入逐字节比较，不等即 `EditLogError::NonCanonical { offset }`。
因此「非规范但可解析」的输入（乱序键、非零保留位、可选侧用非 0/1 的 presence 字节、
多余尾部字节）全部 fail-closed，而不是被宽容接受后再写出不同的字节。这是「解码后
重编码必须逐字节等于输入」这条要求的落点。

### 2.3 错误分层

`EditLogError` 的变体按发现顺序分层，且每层都不产出值：

1. **帧层**：`BadMagic` / `UnsupportedVersion` / `NonZeroReserved` / `Truncated` /
   `LengthMismatch` / `TrailingBytes` / `ChecksumMismatch` / `LengthOverflow`；
2. **结构层**：`BadOpTag` / `BadPresence` / `EmptyRecord` / `UnsortedInstances` /
   `DeltaOverlap` / `SelfParent` / `DuplicateTarget`；
3. **规范层**：`NonCanonical`；
4. **序列层**：`UnitOrder` / `UnrecordedUnit`；
5. **预算层**：`Budget { kind, limit, requested }`。

顺序是刻意的：先证「这段字节是本格式的帧」，再证「字段是合法组合」，再证「这是该值
的唯一写法」，最后才谈预算 —— 否则一个被篡改的长度前缀会以「预算不足」的面目出现。

### 2.4 重放 != 撤销

- `replay(&baseline, &units)`：按 `units` **升序**、每个单元 `ops` **正序**，取每
  个 op 的**前像**（forward 侧）施加到纯数据状态上，是从基线到终态的**正向折叠**。
  它不读撤销栈、不读 `inverse`、不碰 ECS。
- `rewind(&state, &units)`：按 `units` 降序、每个单元 `ops` 降序，取**后像**
  （inverse 侧）。

两者的独立性由测试 `replay_uses_the_forward_side_only` 固定：把记录的 inverse 侧
全部写成哨兵字节，`replay` 的结果不受任何影响；`rewind` 若被误当 `replay` 用，
结果会带上哨兵而被断言抓住。等价的证明方式是**双向**的：

- `replay(baseline, units) == 记录的终态`（逐字节比较 `SceneEditState::encode()`）；
- `rewind(replay(baseline, units), units) == baseline`（同一比较）。

两条都成立才说明「记录 + 基线」是那个状态转移的**完备**描述：只满足前者可能只是
碰巧到达同一状态，只满足后者可能只是逆运算自洽。

### 2.5 三维预算（fail-closed）

`EditLogBudget { max_units, max_bytes, max_work }`，默认
`{1024, 4 MiB, 262_144}`；`work` = 每单元 1 + 每 op 1 + 每存在的一侧 1（结构 op 再把
两侧 `InstanceDelta` 的 `removed.len() + 2*added.len()` 计入）。`EditLogBuilder::
push`/`push_all` 固定按 **units → bytes → work** 检查，任一维不足即返回
`Budget { .. }`，且**先编码到暂存缓冲再落地**：被拒的那次 push 一个字节都不写、
计数一分都不涨；`push_all` 要么整批进、要么整批不进。

### 2.6 边界与未完成

- 本模块不做文件 IO：持久化通道是
  `prism_world_persist::EditJournal`（`PWJE` 段族，见
  `pkg/prism_world_persist/docs/prism_world_persist_edit_journal_zh.md`）。两者之间
  的契约只有两个数：`encode_record` 的字节 + `RecordedUnit::work()`；为什么持久化
  通道放在那个 crate 而不是这里，见该文档 §1。
- `EditOp::Value` / `Overrides` 的载荷是**调用方规范化的不透明字节**。本模块不定义
  组件值的线格式（`Component` trait 没有序列化钩子），因此「同一个组件值的两种等价
  写法」在记录层看起来就是两条不同的记录 —— 唯一性只到「同一份字节」这一层。
- 组件级 override 回放仍需要 provider（与 §1.12 同一条边界）。
- `Instances` 的 `InstanceSeed` 只带 `template` / `tier` / `parent`，不带组件初值：
  结构性重放的目标是「树的形状 + 身份」，值由后续 `Value` op 补齐。
