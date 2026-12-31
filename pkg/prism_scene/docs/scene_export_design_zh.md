# 运行时场景导出设计（prism_scene）

- 版本：v0.17.0
- 适用引擎：`prism_scene`（`feature = "materialize"`）；依赖 `prism_ecs`、`prism_reflect`、`prism_asset`
- 状态：SHIPPED（`pkg/prism_scene/text/unit/export.rs` 19 项测试全绿）

本文只讲**导出方向**：怎么把一棵已经在世界里活着、被运行时改过的场景实例树，重新写成
一份能被既有 `decode_template` / `decode_template_view` 解析的 PRST 模板，并且从零
`spawn` 回来之后与导出前的世界**逐字段等价**。模板的线格式见
`pkg/prism_scene/src/template_codec.rs`，实例化见 `pkg/prism_scene/src/materialize.rs`、
`pkg/prism_scene/src/instantiate.rs`、`pkg/prism_scene/src/nested_runtime.rs`；本文只补
导出侧多出来的那四件事：行宽从哪来、排序凭什么成立、预算在什么时刻拦、以及拒绝清单。

入口在 `pkg/prism_scene/src/export.rs`，`#[cfg(feature = "materialize")]`。它**只读**世界：
不 `spawn`、不 `despawn`、不 `insert`，也不持有 `&mut World`——签名里根本没有可变借用，
所以「导出把场景改坏了」在类型层面不成立。

## 1. 问题

场景烘焙链路到这一版为止是**单向**的：模板 → 实例（`materialize_plan` / `spawn_typed_plan` /
`spawn_nested_typed`）。反方向缺三块硬骨头：

1. **行宽**。`InstantiationPlan` 的列是 `Arc<[u8]>` 的 opaque 字节，世界侧根本不记「这一行
   有几个字节、字段在哪」。没有行宽就没有「逐行读组件再写回列」的通道。
2. **身份**。世界里的 `Entity` 是分配器发的 id，模板要的是 `LocalEntityId`；实体间引用
   （`Link.target_bits`）在列里存的是 `Entity::to_bits()`，导出时必须换算成模板 local，
   否则实例化回去就指向别的实例。
3. **确定性**。同一个世界导出两次必须逐字节相同，且与「组件是按什么顺序插进去的」无关；
   否则每次运存盘都会产生无意义 diff。

## 2. 导出范围

导出的是**实例树**（`SceneTreeSpawn`），不是「世界的一部分」：

| 导出 | 说明 |
|---|---|
| 根实例实体 | `tree.root` 的 `RemapTable` 覆盖到的、且在世界里仍然活着的实体 |
| 组件列 | 每个实体的 `world.reflect_entity` 可反射组件，按签名分组写成列 |
| 层级 | 只导 `ChildOf`：`[]` = 根、`[p]` = 挂 p 下、`[a, b, ..]` = 拒绝 |
| 实体字段 | encoder 声明的 `EntityField` → `plan.entity_valued_fields` 的 `FieldSlot` |
| 嵌套槽 | `tree.children` 的每个 `SceneTreeChild` → 一个 `NestedSlot` + 子模板 |
| 变体 override | 通过 `SceneSpawn` 的 tombstone（`is_removed`）与 `RemapTable` 的当前映射体现 |
| 身份/标注 | `guid`、`schema`、`NameTable`、`ResidencyPlan` 由 `ExportRequest` 提供 |

不导出的东西（都在 `ExportError` 里有对应拒绝分支，见 §7）：非反射组件、没有 encoder 的
反射组件、共享组件绑定、`ChildOf` 之外的已注册关系、跨实例的实体引用、模板外父节点。

`NameTable` / `ResidencyPlan` 只在**根**层由调用方给：它们属于「这份模板自己的烘焙标注」，
嵌套层是它自己模板的烘焙结果，导出器在这里编造名字或驻留层就是在造假数据，所以子层一律
空表（内部用 `ExportRequest::nested` 派生一份只换 guid 的请求）。

## 3. 行 ABI 与 encoder 注册表

行 ABI 与 `materialize.rs` 完全镜像——这是刻意的：导出写出去的列，正好是实例化要读的列，
两边共用 `RowLayout`，任何一边改口径都会在「导出→实例化」往返里立刻炸出来。

```rust
pub struct ComponentEncoder { /* layout, reflected_type, entity_fields, encode */ }

impl ComponentEncoder {
    pub fn new<T: Reflect + 'static>(
        layout: RowLayout,
        encode: impl Fn(&T, &mut [u8]) -> Result<usize, ExportFailure> + Send + Sync + 'static,
        entity_fields: impl Into<Box<[EntityField]>>,
    ) -> Self;
    pub fn without_entity_fields<T: Reflect + 'static>(layout: RowLayout, encode: …) -> Self;
}

pub struct TemplateEncoderRegistry { /* 按 ComponentTypeId 升序二分 */ }

impl TemplateEncoderRegistry {
    pub fn register(&mut self, component: ComponentTypeId, encoder: ComponentEncoder)
        -> Result<(), EncoderRegistrationError>;
    pub fn register_reflect_binary<T>(&mut self, component: ComponentTypeId, layout: RowLayout)
        -> Result<(), EncoderRegistrationError>
    where T: Component + Reflect + FromReflect + GetTypeRegistration + Clone + Typed;
}
```

编码契约（与 `ComponentMaterializer` 的 decode 契约对称）：

- `encode` 必须恰好写 `layout.size` 字节并**返回**写入数；`row` 进入前已被清零。
  返回值 ≠ `layout.size` → `RowWidthMismatch`，不靠「信任闭包」。
- 返回 `Err(ExportFailure(code))` → `ExportError::Encode { local, component, code }`，
  code 原样透传，便于调用方区分「这个值本就不该进模板」。
- `Reflect` 的 downcast 失败 → `EncoderTypeMismatch`（不是 panic）。
- `EntityField { byte_offset }` 定宽 8 字节，布局与 `RowLayout` 里实体字段的存法一致：
  低 4 字节是实例 local、高 4 字节为 0。导出时把世界 `Entity` 的 bits 换成模板 local 再
  写回低 4 字节、高 4 字节清零，同时产出一条 `FieldSlot`。
- 注册期就把坏布局挡掉：`size != 0`、`alignment` 是 2 的幂、`size % alignment == 0`、
  实体字段偏移 `% align_of::<u32>() == 0`、`offset + 8 <= size`、偏移不重复且升序、
  `ComponentTypeId` 不重复（`EncoderRegistrationError` 六个变体，二分插入保持有序）。

`register_reflect_binary::<T>` 是给「组件本身就是 `Typed` 且能用 `to_binary` 序列化」的
常见情形准备的便捷通道：它按 `to_binary` 的实际长度定行宽（`RowLayout::new(width, 1)`），
把 `Vec<u8>` 拷进行里。**它能用，但不是通用解**：`to_binary` 的帧是变长的，行宽必须由
调用方声明，所以真正的生产路径仍是 `ComponentEncoder::new` 手写定宽列。

## 4. 排序与确定性

同一次导出**逐字节相同**，且不依赖实体/组件/关系的插入顺序。三条来源：

1. **实体序**：只走 `SceneSpawn` 的 `RemapTable`，按 `LocalEntityId` 升序取 `(local, entity)`；
   世界分配顺序、`Archetypes` 的 archetype 顺序都不参与。
2. **组序**：分组的 key 是「该实体全部已注册组件的 `ComponentTypeId` **排序后**的向量」，
   组按这个 `Vec` 全序排（`BTreeMap<Vec<ComponentTypeId>, GroupBuild>`）。同一签名必然进
   同一组，签名相同则组内按 local 升序——与「先插 Hp 还是先插 Link」无关。注意签名里的
   `ComponentTypeId` 与组内 `ComponentId` 必须在**同一趟排序里一起搬**（v0.17.0 修过一次：
   只排签名会让 key 和列错位）。
3. **其余表**：`NameTable` / `ResidencyPlan` 本身是 `BTreeMap`（名字序 / local 序），
   `deps` 排序去重，`children` 按 `(slot_root, template)` 排序，嵌套槽按 `slot_root` 升序。

线格式自身也没有「哈希表遍历序」入口：`template_codec` 写的是有序表，所以只要上面三条成立，
两次导出就是同一串字节（测试里直接 `assert_eq!(first.bytes(), second.bytes())`）。

## 5. 预算

三个维度，**任何分配之前**检查：`measure_level` 只做减法与加法，不 `push`、不 `try_reserve`。

```rust
pub struct ExportLimits {
    pub max_entities: usize,      // 1_000_000
    pub max_column_bytes: usize,  // 256 MiB
    pub max_work: usize,          // 16_000_000
    pub max_instances: usize,     // 4096
    pub max_depth: usize,         // 64
}
```

- `work = entities + component_rows + edges`（`saturating_add` 防溢出）。
- 检查顺序固定为 entities → column_bytes → work，先到先拒，错误带 `kind/limit/found`。
- 差一即拒：`found > limit` 才拒，`found == limit` 通过（测试对三维各做「恰好等于上限」
  与「上限减一」两侧断言）。
- 另外在 `entities > LocalEntityId::RESERVED_BASE` 时直接拒（模板 local 装不下），
  这一条不占三维预算。
- 外层 `instances` / `depth` 在递归时递增，超限即 `InstanceLimit` / `DepthLimit`，
  且是**进入子层之前**判的。

因为预检完全无分配，「预算不够」在语义上等于「世界一个字节都没被碰过」——导出器本来就不
写世界，这一条对调用方的价值是「不会因为一次失败的导出产生半份模板」。

## 6. 嵌套与变体

- 每个 `SceneTreeChild` 递归导出成自己的 `ExportedTemplate`，父层 `nested` 由 children 派生，
  `deps` 是 children 的模板 guid 排序去重。
- 子实例的根节点通常有**一条挂在父实例 slot 上的 `ChildOf` 外边**。这条边是父模板的
  `NestedSlot` 在实例化时重建的，不属于子模板自己的层级，所以 `depth > 0` 时若实例根只有
  一个实例外父节点就跳过它；`depth == 0` 时同样的边仍是 `ForeignParent`（根模板不接受
  模板外父节点），`depth > 0` 时若父在本实例内则 `RootHasParent`。
- 变体：`SceneSpawn` 里被 `mark_removed` 的 local，如果世界实体已经不在，导出时**压缩掉**
  （不进 `entity_count`、不占 local）；如果还在，照样导出。真正被删掉的实体则是
  `StaleEntity`——「映射还在但实体没了」是调用方的 bug，不能静默吞掉。

## 7. 拒绝条件

`ExportError` 共 29 个变体；`local` 字段一律是**实例 local**（`RemapTable` 的原始编号），
不是导出的 dense 编号，方便调用方回查 `SceneSpawn`。

| 类别 | 变体 |
|---|---|
| 预算/规模 | `ResourceLimit{kind,limit,found}`、`InstanceLimit{limit,found}`、`DepthLimit{template,depth}`、`AllocationFailed` |
| 请求 | `NilGuid`、`InvalidSchema{schema}`、`UnknownSlotRoot{root}`、`DuplicateSlotRoot{root}`、`NilNestedTemplate{root}`、`SelfNestedTemplate{root}`、`UnknownNameTarget{local}`、`UnknownTierTarget{local}` |
| 组件 | `NonReflectComponent{local,component}`、`UnregisteredComponent{local,component}`（无 encoder）、`EncoderTypeMismatch{local,component}`、`SharedComponent{local,component}` |
| 编码 | `Encode{local,component,code}`、`RowWidthMismatch{local,component,expected,found}`、`UnresolvedEntityField{local,component,byte_offset}` |
| 层级 | `MultipleParents{local,first,second}`、`ForeignParent{local,parent}`、`MissingParent{local}`、`RootHasParent{parent}`、`StaleEntity{local}` |
| 关系 | `UnsupportedRelation{local,relation}`（`ChildOf` 之外任何已注册关系） |
| 线格式自检 | `InvalidTemplate(TemplateError)`、`InvalidPlan(PlanError)`、`Codec(TemplateCodecError)`、`WireRoundTripMismatch` |

`WireRoundTripMismatch` 是导出器对自己的一道保险：写完 `encode_template` 立刻
`decode_template` 回读，回读结果与内存模板不等就拒——线格式一旦漏字段，这里是最后一个
能拦住它的位置。

## 8. 证据

全部来自 `cargo test -p prism_scene --offline`（`CARGO_TARGET_DIR=/private/tmp/prism-t-sexp`，
`CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=3`）。

- 全量：**333 项**（既有 314 + 新增 19）、**332 passed / 0 failed / 1 ignored**；`--features
  materialize` 同样 333/332/1。唯一 ignored 是既有的
  `text/unit/nested_cascade.rs:277`（进程级计数器，需 `--ignored --test-threads=1`）。
- 既有测试逐项不变：本次只新增 `src/export.rs`、`text/unit/export.rs`，并在 `src/lib.rs`
  加 18 行（模块 + 两处 re-export + 测试挂载），没有改动任何既有函数体。
- 样例 3 实体场景（root: `Hp`+`Link`→1，child1: `Hp`，child2: `Link`→0）：导出
  **272 字节**、3 组、4 列行、`column_bytes = 24`、`work = 11`、2 个 `FieldSlot`；
  连导两次 `identical = true`。
- 嵌套样例（根 2 实体 + 子模板 2 实体、子实例删 1 个实体）：根模板 **172 字节 / 2 实体**，
  子模板 **88 字节 / 1 实体**，`instances = 2`、`deps = 1`。
- 关键测试（真实测试名）：`export_round_trips_a_live_world_field_by_field`（从零
  `materialize_plan` 回来逐字段比对，含 `Entity` 引用解析）、
  `export_is_a_fixed_point_of_the_round_trip`、`export_is_byte_identical_and_allocation_order_independent`、
  `export_is_independent_of_component_insertion_order`、
  `export_refuses_one_unit_over_each_budget`、`export_refuses_stale_locals_and_compacts_tombstones`、
  `export_round_trips_nested_slots_and_variant_state`。
- `cargo fmt -p prism_scene -- --check` 退出 0；`cargo clippy -p prism_scene --all-targets`
  在本文件与测试上零告警。

## 9. 未完成边界

- **不导出共享组件绑定**（`Archetype::shared_bindings`）：仓库里没有通用的共享组件插入
  API，导出器无法表达就无法往返，故直接 `SharedComponent` 拒绝，而不是丢字段。
- **只支持 `ChildOf` 层级**：其它已注册关系（如 `Glow`）一律 `UnsupportedRelation`。
  多父 `ChildOf` 不可往返（计划里每个 child 只能一个 parent），也拒绝。
- **不跨实例解析实体引用**：实体字段的目标必须在本实例的 `RemapTable` 里，跨实例一律
  `UnresolvedEntityField`——跨实例引用需要模板级「外部引用表」，那是另一层设计。
- **名字/驻留标注只覆盖根层**：嵌套子模板的 `names`/`tiers` 恒为空（见 §2）。
- **不校验组件值语义**：`Hp { value }` 是否合法由调用方的 encoder 决定，导出器只保证
  「写进去的字节 = 注册表声明的行宽」。
- **不做增量导出**：没有「只导出脏实体」的路径，一次导出就是全量；也没有导出缓存。
- `register_reflect_binary` 的 `RowLayout::new(width, 1)` 在宽行上对齐差（对 uint 列无所谓），
  高保真批量路径应手写定宽 encoder。
- 预算的 work 是计费模型，不是实测耗时；数字只用于「同一世界的相对成本」比较。

## 10. 多维质量评估（§12）

| 维度 | 结论 | 依据 |
|---|---|---|
| 性能 | 预检零分配；每列一次 `try_reserve_exact`；无锁、无 panic | `measure_level` 只加减；`Work` 计数在分配前判 |
| 效果 | 逐字段等价，往返固定点 | `export_round_trips_…` / `export_is_a_fixed_point_…` |
| 易用性 | 一个函数 + 一张注册表；`without_entity_fields` / `register_reflect_binary` 给默认路径；`Default` 预算可直接用 | 全 `pub` 项带 `///`；`ExportError` 每个变体文档写明触发条件 |
| 易维护性 | 与 materialize 镜像的行 ABI，共用 `RowLayout`；七阶段流程分函数；`no_std + alloc` | `prism_ecs::…::RowLayout` 同源；无 `std` 依赖（`std::error::Error` 在 `std` feature 下） |
| 易拓展性 | 新组件 = 加一个 encoder；新关系 = 扩 `hierarchy_edges`；预算维度集中在 `ExportLimits` | `TemplateEncoderRegistry` 按 `ComponentTypeId` 二分，O(log n) |
| 易迭代性 | 只增不改：新文件 + 18 行接线，既有 333 项测试零改动；version/v0.17.0.md 记录落地范围 | §5.2 增量文档 |
| 健壮性 | 全 `Result`，30 个结构化变体带 local/component/relation；不静默丢字段 | §7 表；`WireRoundTripMismatch` 自检 |
| 安全 | 零 `unsafe`、零 `unwrap/expect/panic!`；所有下标访问先判边界 | `#![forbid(unsafe_code)]` 在 `lib.rs`；clippy `--all-targets` 干净 |

### 10.1 取舍记录

- **在 `materialize.rs` 里加导出方法 vs 新开 `export.rs`**：选新文件。导出是纯读，
  `materialize.rs` 是写侧；混在一起会让「这个函数碰不碰世界」变得靠注释判断，而不是靠
  `&World` / `&mut World` 的签名判断。
- **复用 `RowLayout` vs 自造行宽类型**：复用。往返正确性靠的就是两边同一套行宽口径；
  自造类型会立刻出现「导出 4 字节、实例化读 8 字节」这类只能靠测试发现的错位。
- **`EncodedTemplate` 里存 bytes 还是只存 `SceneTemplate`**：两个都存。模板是调用方要的
  语义产物，bytes 是「逐字节确定性」的唯一可断言形态；只存其一会让另一半测试要重算。
- **预算三维 vs 沿用 `MaterializeLimits`**：新开 `ExportLimits`。读侧有 `max_rows`（行数），
  写侧没有行概念；写侧的 `work` 读侧也没有。强行共用会让两个方向的「默认值」互相牵制。
- **嵌套层空 names/tiers vs 继承父层**：空。继承会伪造作者意图，且父层名字在子模板里
  没有意义（名字是模板内 local 的标注）。
