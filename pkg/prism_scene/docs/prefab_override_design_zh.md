# 嵌套实例属性覆盖：分层、合并与逐字段保留

- 版本：v0.18.0
- 适用引擎：Prism 场景运行时（`pkg/prism_scene`，edition 2024 / MSRV 1.96）
- 状态：SHIPPED（`src/prefab_override.rs` + `text/unit/prefab_override.rs` + 本文件同批提交）

## 1. 问题

`prism_scene` 原有两种 override 粒度，都不足以表达嵌套 prefab：

1. `PropertyOverride` 把**一个** reflect 字段整值写进去（`src/overrides.rs`），粒度是「字段」，
   但表达不了「同一组件里只改这 4 个字节、其余字节继续跟模板」；
2. 重建/热重载时 `cascade_rebuild.rs` 只有整组判定：`validate_for_plan` 通过就搬整个
   `OverrideSet`，不通过就 `VariantDisposition::Dropped{..}` 整组清空
   （`src/cascade_rebuild.rs:1054-1085`）。布局一变，用户调过的实例参数静默消失。

设计文档 §7.3 早已承诺多层叠栈（`A ← B 变体 ← C 变体 ← 实例`，逐层稀疏 delta 自底向上
重放），但代码里没有「层」这个对象，也没有合并规则与冲突报告。本模块补的就是这一层。

## 2. 为什么用「组件行内字节区间」而不是新 ABI

PRST 的列目录只有 `component + blob`，**没有行宽字段**（`src/plan.rs` 的 `Column` /
`ArchetypeGroup`；`template_codec` 的线格式同样没有）。要把覆盖定位到「组件里的某个字段」，
只有两条路：

- 给 PRST 加字段名表 / 加行宽列：改线格式 + 改导出器 + 改解码器，收益与风险都不对等；
- 用**组件行内字节区间** `[start, start+len)`：行宽从调用方（物化器的 `RowLayout`）来，
  已注册的 ABI 不变，老模板老存档继续可读。

本模块选后者。行 ABI 的唯一来源是调用方声明的 [`ComponentLayout`]，
`OverridePlan::verify_plan(&InstantiationPlan)` 只把 `blob.len()/locals.len()` 当作**交叉校验**
（`ColumnRemainder` / `PlanRowWidthMismatch`），从不把它当成真值 —— 谁都不能靠一个
「猜出来的宽度」去校验写入。

## 3. 数据结构

```
OverridePlan                 目标布局：entity_count、generation、组件 → ComponentLayout、可选 declared_local 集
  ComponentLayout            component + row_width + alignment + 可选行校验钩子 fn(&[u8]) -> Result<(), u32>
OverrideLayer                一层：OverrideSource + LayerRank + generation + Vec<LayerEntry>
  LayerEntry                 (target, component, start, payload)  ← 稀疏写入，payload 即该区间的权威快照
MergedOverrides              合并结果：disjoint + 规范序的 Vec<MergedFieldOverride> + OverrideReport
OverrideReport               逐层命中数、被丢弃字段及原因、被跳过的层及原因
```

`LayerEntry` 只有一种表示：区间的目标字节本身。**没有**「补丁列表 + 暂存字节」两份数据，
因为两者一旦不一致就会产生「补丁说改了、字节说没改」的双重表示 bug。

## 4. 合并规则（写死）

- **优先级是 `LayerRank`，不是容器顺序。** 层按 rank 升序在内部排序，同一批层换个
  `Vec` 顺序得到逐字节相同的结果（`layer_slice_order_does_not_change_the_merged_result`）。
- **来源阶梯有序。** `OverrideSource::{TemplateDefault=0, Prefab=1, Instance=2}`；rank 更高
  的层不得声明更低优先级的 source（`SourcePriorityViolation`）。rank 相同即
  `DuplicateLayerRank`，不接受「同 rank 后再按别的键破平局」这种隐性规则。
- **逐字节胜出。** 高层的 span 只覆盖它声明的那些字节；它没声明的字节保留低层的值，
  因此部分重叠是把低层字段**裁短**（`trimmed`）而不是抹掉。
- **同层冲突一律报错，绝不后者胜。** 同一 span 写两次 → `DuplicateField`；部分重叠 →
  `OverlappingField`；条目未按 `(target, component, start)` 递增 → `UnorderedField`。
  三者都在写第一个字节之前返回 `Err`。
- **整组出现/消失按显式声明处理。** 组件是否存在于布局、实体是否在目标集里，都是
  `OverridePlan` 的显式声明（`add_layout` / `declare_local`）；未声明的目标是
  **tolerated drop**（`DropReason::UnknownTarget` / `UnknownComponent`），计入报告，不是错误。
  理由是「旧存档带有新布局没有的组件」属于正常演进，而「同一层写两次」是作者 bug。
- **跨 generation 的层整层跳过。** `layer.generation() != plan.generation()` 说明这些 span
  来自另一套 ABI，逐字段解释它们没有意义；整层跳过并记 `obsolete_layers`。

合并后输出满足两条可执行不变量：`(target, component, start)` 规范序；同
`(target, component)` 内两两不重叠。

## 5. 拒绝清单

硬拒绝（`PrefabOverrideError`，均在任何写入之前）：

| 变体 | 触发 |
|---|---|
| `DuplicateLayerRank` | 两层同 rank |
| `SourcePriorityViolation` | 高 rank 声明低优先级 source |
| `LayerCountOverflow` | 层数超出 u32 编码 |
| `{Layer,Entry,Byte,Work}BudgetExceeded` | 四维预算任一越界 |
| `DuplicateComponentLayout` / `ZeroRowWidth` / `ZeroRowAlignment` | 布局声明非法 |
| `EmptyFieldSpan` / `FieldTooLarge` / `SpanOverflow` | 条目本身非法 |
| `UnorderedField` / `DuplicateField` / `OverlappingField` | 同层冲突 |
| `FieldOutOfBounds` / `UnalignedField` / `ValidatorRejected` | 行 ABI 校验失败 |
| `EntityCountMismatch` / `ColumnRemainder` / `PlanRowWidthMismatch` | `verify_plan` 交叉校验失败 |
| `DecodeEof` / `BadMagic` / `UnsupportedFormatVersion` / `NonZeroReserved` / `BadSourceTag` / `TrailingBytes` / `FingerprintMismatch` | 解码 |

每个变体都有稳定的机器码（`code()`，如 `"override/duplicate_field"`、
`"override/budget_entries"`、`"override/fingerprint"`），排障与埋点不依赖 `Display` 文本。

## 6. 预算（四维 fail-closed）

`OverrideBudgets{max_layers, max_entries, max_bytes, max_work}`，默认
`{256, 1<<20, 64 MiB, 8<<20}`，固定按 **layers → entries → bytes → work** 检查。
work 计价是显式常量：`WORK_PER_LAYER=1`、`WORK_PER_ENTRY=2`、
`WORK_PER_VALIDATED_ENTRY=1`，边界胜出扫描按「候选对数」计费。

`all_four_budgets_fail_closed_before_any_output` 对每维各减一：四次都得到对应
`*BudgetExceeded`，且函数返回的是 `Err` 而不是一份「部分合并」的结果 —— 因为累加器在
校验阶段就已按层建立，任一维拒绝即整体 `return Err`，输出结构根本不存在。

## 7. 校验与复用

- 行宽 / 对齐：`ComponentLayout`。
- 语义校验：`ComponentLayout::with_row_validator(fn(&[u8]) -> Result<(), u32>)`，返回码原样进
  `ValidatorRejected{code}`。这**复用** `materialize.rs` 的 `MaterializeFailure(pub u32)` 口径，
  没有第二套错误约定。
- 结构校验：`OverridePlan::verify_plan` 复用 `InstantiationPlan::validate()` 已知的分组语义，
  只补「声明的行宽 vs 从列推出的行宽」这一条 —— PRST 没有行宽字段，这里必须交叉校验而不是
  信任任何一方。

## 8. 重建 / 热重载：从整组丢弃到逐字段保留

两条路径，都不改既有公开签名与既有断言：

1. **字节层**：`retain_across_plans(&[MergedFieldOverride], &OverridePlan) -> RetainOutcome`。
   字段仍能映射就**原样保留 payload 字节**（不解码、不重编码，所以值与重建前逐位相同），
   映射不上就单条丢弃并带原因（`FieldOutOfBounds{row_width}` /
   `UnalignedField{alignment}` / `UnknownTarget` / `UnknownComponent` / `ValidatorRejected{code}`）。
2. **类型层**：`retain_override_set_with(&OverrideSet, &OverridePlan, RetentionScope)
   -> OverrideRetention`。逐条检查已授权的 `PropertyOverride` / `StructuralOp`，能映射的
   原值搬过去，映射不上的单独记 `DroppedOverride{kind, target, component, path, reason}`。
   保留段（`LocalEntityId::RESERVED_BASE` 起）的实体是实例自己加的，永远可寻址。

两个作用域（`RetentionScope`）：

| 作用域 | 能证明什么 | 能产生哪些 `DropReason` |
|---|---|---|
| `TargetAndComponent`（`retain_override_set` 的语义，字节层/完整 ABI 场景） | 目标实体 + 组件行布局 | 全部五种 |
| `TargetOnly`（v0.19.0 新增，级联重建用） | 目标实体是否仍是新 plan 的合法目标 | `UnknownTarget` |

`retain_override_set` 保留为 `TargetAndComponent` 的薄包装，既有 36 项测试语义一字未改。
`TargetOnly` 存在的原因是 `InstantiationPlan` 不携带行宽/对齐 ABI（`OverridePlan::from_plan`
因此不派生 `layouts`）；在这种 plan 上跑 `TargetAndComponent` 会把每条 property 都判成
`UnknownComponent` 并全量丢弃 —— 那是「没有证据」被误读成「证据表明组件没了」。

**v0.19.0 已接入**：`cascade_rebuild.rs` 的 `VariantDisposition` 从
`Dropped{properties, structural}` 改成逐条账面的结构体，`stage_node` 走
`retain_override_set_with(.., RetentionScope::TargetOnly)`，单调「整组降级」的旧断言
`shape_change_degrades_variant_and_counts_reasons` 已被
`shape_change_drops_the_entries_whose_target_disappeared` 取代（同一场景，改断言「丢了几
条、为什么丢、守恒」）。这**推翻了本节旧文本**里「整组判定保持不变、属下一个切片」的说法，
也推翻了 §11.1 里「接入必须多传 `&FieldMetadata`」的保守判断：类型层保留根本不需要
`FieldMetadata`（只有字节层的 `to_override_set` 才需要），真正的阻塞是 ABI 缺位，而
`TargetOnly` 绕开了它。

保留语义的可测证据（`text/unit/prefab_override.rs`）：

- `retention_keeps_unchanged_layouts_bit_for_bit`：布局不变时
  `retain(&plan).entries() == merged.entries()`，payload 逐字节相同（`[9,8,7,6]` / `[5,4,3,2]`）。
- `authored_set_retention_is_exact_when_the_layout_is_unchanged`：
  `retained.set() == &set`（`OverrideSet` 值相等，含 `F32(1.5)` / `F64(0.25)` 的位模式）。
- `authored_set_retention_mirrors_the_cascade_shape_change`：本地布局从 2 个 local 缩到 1 个，
  2 条 property 中 local 0 的那条保留（`F32(1.5)` 值不变），local 1 的那条被丢弃并报
  `UnknownTarget` —— 即「能映射的字段保留、不能映射的逐字段丢弃」。
- `retention_drops_only_the_fields_that_no_longer_map`：行宽 16 → 12 时 offset 12 的字段被丢弃
  （`FieldOutOfBounds{row_width:12}`），offset 0 的字段保留；对齐 4 → 8 时
  `UnalignedField{alignment:8}`。

## 9. 稳定字节编码与指纹

```
栈头 32 字节: magic "OVRD"(4) | version u16 | pad u16 | layout fingerprint u64 |
              entity_count u32 | generation u32 | layer_count u32 | pad u32
层块 16 字节: source tag u8 | pad[3] | rank u32 | generation u32 | entry_count u32
条目 20+len : local u32 | component u64 | start u32 | len u32 | payload[len]
```

- 层按 **rank 升序**写出，所以编码结果与调用方传入的容器顺序无关；条目按层内既有顺序写出，
  层本身必须已规范序。
- 解码是**布局无关**的（`decode_override_layers(bytes, plan, budgets)` 只把 `plan` 用于
  fingerprint 比对与预算），这样一份捕获的层栈可以先解码、再迁移到新布局；
  真正「这份数据属于哪个布局」由 `DecodedLayers::matches_plan` / `require_plan` 显式判定。
- 解码逐项复检：magic / version / 保留位 / source tag / 条目顺序与重叠 / 尾部多余字节 /
  fingerprint。
- 尺寸：3 层各 1 条的层栈 = 32 + 3×40 = **152 字节**；空栈 = **32 字节**（测试钉死）。
- 指纹 `OverridePlan::fingerprint()` = FNV-1a over
  `b"prism_scene.override_layout"` + generation + entity_count + 布局数 +
  每项 `(component, row_width, alignment, has_validator)`；**只覆盖布局形状**，
  字段 schema 漂移交给校验钩子与 `retain_across_plans`。declared_local 集不参与
  （它只影响可寻址范围，不影响字节布局）。

## 10. 确定性

- 层顺序无关（按 rank 排序）；
- 合并输出规范序，规范序由 `(target, component.raw(), start)` 全序给出；
- 报告里的 `layers` 按 rank 升序、`dropped` 按条目遍历顺序，都是稳定序；
- 层栈编码按 rank 升序，同一栈两种输入顺序编码逐字节相同
  （`encoding_round_trips_and_is_stable` 里对解码结果再编码、以及把层乱序重编，两次都与原字节相等）。

## 11. 未完成边界

1. **`cascade_rebuild` 的保留是地址级的**（v0.19.0 已接入逐字段保留，但只到 `TargetOnly`）：
   行宽/对齐/校验器级的原因不会产生，因为级联路径上没有 `FieldMetadata`。接入字节层
   ABI 需要让调用方在 `stage_node` 里提供 `&FieldMetadata`（`InstantiationPlan` 不会凭空
   多出它），并新增只读世界状态之后的 ABI 预算；属于下一个切片。
2. **`VariantDisposition::drops` 预留了全部 `DropReason::COUNT` 个格子**：地址级路径只用
   到 `UnknownTarget` 一格，其余四格恒为 0 —— 这是为字节层接入预留的，不是死代码。
3. **`prism_world_persist` 未接入**：编码/解码与指纹已就绪且确定性可测，但没有写进存档格式，
   也没有做跨版本迁移测试（只有 `UnsupportedFormatVersion` 的拒绝路径）。
4. **没有 prefab 继承树解析**：层由调用方按 rank 建好，`OverrideSource::Prefab` 的多级父子关系
   由上层（`nested_runtime` / 未来的 variant 栈）决定；本模块只保证「给定层栈 → 确定性合并」。
5. **`Str` / `Bytes` 字段的 span 长度由字段元数据决定**：不做变长尾部编码，超出声明长度的值
   直接 `WidthMismatch`。
6. **未做多线程/分片合并**：合并是单线程 O(entries×log) 的，预算上限之外没有并行加速。

## 12. 多维质量评估（§12）

### 12.1 八维

| 维度 | 状态 | 说明与关键取舍 |
|---|---|---|
| 性能 | 满足 | 合并按组做「扫描边界 → 逐段定胜者」，每组代价 O(k log k + k·边界数)，k 为该组条目数；无反射、无组件解码、无堆分配除输出 Vec。预算 `max_work` 把上界写进 API，恶意输入先被拒再计算。 |
| 效果 | 满足 | 逐字节覆盖 + 部分重叠裁短 + 逐字段保留，正好是设计 §7.3 承诺的语义；36 个测试覆盖优先级、裁剪、冲突、预算、编码、保留。 |
| 易用性 | 基本满足 | 主路径两个入口：`merge_override_layers`（层栈 → 合并集）与 `retain_across_plans`（重建迁移）；类型层给了 `retain_override_set` 与 `to_override_set` / `from_override_set` 桥。仍需调用方自备行宽与字段元数据表（这是 ABI 决定的，不是本模块的偷懒）。 |
| 易维护性 | 满足 | 单一表示（区间即真相）、规则集中在模块顶部 `# Rules, written down once`、错误全部结构化且带稳定码；`fnv1a_64` 复用 `overrides.rs` 的唯一实现（`pub(crate)`），没有第二份哈希。 |
| 易拓展性 | 满足 | 新 source 只改 `OverrideSource::ladder/tag/from_tag` 三处；新校验钩子不用改合并逻辑；编码版本号与 fingerprint 让未来字段表可以并行演进。 |
| 易迭代性 | 满足 | 合并、保留、编码三层互不依赖；`OverrideBudgets` 可注入，测试能一键把任一一维压到 0。 |
| 健壮性 | 满足 | 四维预算 fail-closed 且都在写第一个字节前检查；同层冲突硬报错；跨 generation 层整层跳过；解码全字段复检；tolerated drop 与硬错误边界明确写成文档与测试。 |
| 安全 | 满足 | 无 `unsafe`、无 `panic!/unwrap/expect`（`#![forbid(unsafe_code)]` + 库内零 unwrap）；所有长度运算走 `checked_*` / `u64` 提升；解码拒绝非零保留位与尾部脏字节，不信任任何外部长度。 |

### 12.2 取舍记录

- **字节区间 vs 字段名表**：选区间，因为 PRST 没有行宽字段，加字段表等于改线格式 + 改导出器；
  代价是调用方必须声明行宽（已由物化器持有）。
- **同层冲突报错 vs 后者胜**：选报错。last-write-wins 会让「作者写重了」变成静默数据丢失，
  恰恰是本任务要消灭的失败模式。
- **`canonicalize()` 是显式调用而非构造期自动排序**：隐藏作者的乱序等于隐藏 bug；`new` 保持
  输入原样，让 `UnorderedField` 有机会在合并时报出来。
- **解码与布局解耦**：让捕获的覆盖集可以先落地再迁移；代价是解码本身不能保证「这份数据属于
  这个布局」，因此必须有 `require_plan`。
