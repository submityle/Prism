# prefab 继承链：解析、就近覆盖与最终值求解

- 版本：v0.22.0
- 适用引擎：Prism 场景运行时（`pkg/prism_scene`，edition 2024 / MSRV 1.96）
- 状态：SHIPPED（本文描述的实现已落地并有测试覆盖；PLANNED 项见 §11）

## 1. 问题

`prefab_override`（v0.18.0）解决的是「一个实例被谁覆盖成了什么样」：它持有**一层**
按 `LayerRank` 排序的覆盖栈，把各层声明的字段合并成逐字节无冲突的赢家集合。

它没有「prefab 派生自 prefab」这个概念。于是下面这个问题无法回答：

> 基 prefab `weapon_rifle_base` 声明了 `transform.translation` 与 `material.albedo`，
> 派生 prefab `weapon_rifle_rare` 只声明了 `transform.scale`。
> 一个实例化 `weapon_rifle_rare` 的实体，它的 `transform.translation` 是**多少**？
> 这个值是**从哪个 prefab 继承来的**？

把派生 prefab 的声明塞进同一层覆盖栈也不行：

- 同层内同名字段只能有一个值，无法同时保留「基声明」与「派生声明」两个事实，
  也就无法在基改动后重算；
- 没有链，就没有「就近胜出」的判据，也没有「此值继承自 X」的来源信息；
- 无法检测 `A 继承 B 继承 A` 这种环。

本切片在**不改动**既有单层路径的前提下新增 `prefab_chain`：把「基 → … → 叶」的
有序节点序列解析成校验过的对象，并把「这个实例的最终字段值 + 每个字段的来源节点」
一次性算出来。

## 2. 边界：我不做什么

| 不做 | 理由 |
|---|---|
| 不改 `merge_override_layers` / `retain_override_set` / `VariantDisposition` | 它们在别的切片里刚被测过（36→39 项），语义必须一字不变；本模块只**调用**合并器 |
| 不做 prefab 资产落盘格式 | 链是运行期视图；序列化仍是 `encode_override_layers` 的职责，链可按节点拆成层调用它（PLANNED） |
| 不做「实例覆盖的持久化合并」 | 实例自己的 delta 只以 `ChainInstance::with_layer` 折入，写回由既有 `OverrideSet` 负责 |
| 不做跨链引用（一个 prefab 同时属于两条链） | 那需要 DAG 语义与另一套预算；当前模型是**单链**，分叉显式拒绝（§5.3） |

## 3. 数据结构

```text
PrefabId(u64)                     稳定 prefab 标识（磁盘 id / GUID 哈希）
PrefabNode { id, parent: Option<PrefabId>, generation, entries: Vec<LayerEntry> }
PrefabChain { nodes: Vec<PrefabNode>, budgets, fingerprint }
PrefabChainBudgets { max_depth, max_nodes, max_fields, max_bytes, max_work, max_output_bytes }
ChainInstance<'a> { plan: &OverridePlan, layer: Option<&OverrideLayer> }
ResolvedFields { merged, origins: Vec<FieldOrigin>, generation, chain_fingerprint,
                 resolved_fingerprint, report }
ResolvedField<'a> { entry: &MergedFieldOverride, origin: FieldOrigin }
FieldOrigin = Prefab { depth: u32, id: PrefabId } | Instance
```

- `PrefabNode` 的字段集合直接复用 `LayerEntry`（`(target, component, start, payload)`），
  所以「一个节点的声明」与「一层覆盖」是同一份字节，不存在两套编码。
  构造时就要求条目按 `(target, component, start)` 升序且不重叠（与合并器对层的要求
  一致）：坏节点在**定义期**被拒，而不是每次解析都重新发现。
- `PrefabNode::empty` 是声明为空的直通 prefab（只贡献链深度与 generation）。
- `PrefabNode::from_override_set` 是编辑器方向：`OverrideSet`（路径 + 类型的属性写）
  经 `FieldMetadata::from_override_set` 变成字节 span，字节与既有实例层路径完全一致。
- `PrefabChain::new(Vec<PrefabNode>, budgets)` 是所有校验发生的地方；`resolve` 只做
  预算检查 + 合并 + 来源映射，不会失败于形状问题。

## 4. 链语义：rank 用链深度，不用显式 rank

### 4.1 问题

既有合并器的规则是「`LayerRank` 大者胜」，rank 由调用方显式给出。链需要「叶覆盖基」。
两种做法：

- **A. 显式 rank**：每个 `PrefabNode` 自带 `rank`，链序由 rank 决定；
- **B. 深度即 rank**：节点在链中的下标就是它的 rank（基 = 0，叶 = `n-1`），不可授权。

**选 B。** 理由三条：

1. **两个事实合并成一个事实。** 「谁离叶更近」与「谁 rank 更高」在 A 里是两个独立
   事实，必须随时保持一致；一旦不一致（父的 rank 比子大），链的形状就与合并结果
   矛盾，只能靠第二个校验器去拒绝。B 让「父 rank < 子 rank」成为**构造上的恒真**，
   校验器不需要存在。
2. **rank 唯一性免费获得。** 合并器会拒 `DuplicateLayerRank`；B 之下链内 rank 是
   `0..n` 的下标，重复不可能发生，这个错误分支从「可能发生的输入错误」变成
   「只能由外部层引入的错误」。
3. **单节点链与既有单层路径逐字节相同。** 一个节点的链产出
   `OverrideLayer::new(OverrideSource::Prefab, LayerRank::new(0), entries)`，这正是既有
   单层测试构造的层；`resolve` 的输出与 `merge_override_layers` 直接合并的结果
   逐字节相等（测试 `single_node_chain_matches_single_layer_merge` 逐字段断言）。
   这一点是**不改动既有行为**的关键：`retain_override_set` 根本不读 rank，它能被
   影响的方式只有「链没能逐位复现单层合并」，而 1 节点链恰好就是单层。

### 4.2 就近胜出的形式化表述

对每个 `(target, component)` 的每个字节位置，赢家是「声明覆盖该位置的节点中深度最大
者」；深度相等不可能出现（同一节点内已禁止重叠）。B 之下这正是
`merge_override_layers` 的「rank 最大者胜」，因此解析直接复用合并器，不对每个字段
再写一遍 `max_by_key`。

### 4.3 实例层必须严格高于叶

实例自己的 delta 以 `ChainInstance::with_layer` 折入。它的 rank 必须 **> 叶的 rank**
（`InstanceRankBelowChain`），否则实例覆盖会被叶静默压掉。

这里选择 fail-closed 而不是「自动钳到叶之上」：rank 是调用方声明的优先级，自动改写
会让「我看到的值」与「我声明的优先级」不一致，而这正是覆盖系统最容易出错的地方。
「实例恒高于 prefab」这条规则本来就可以用 `PrefabChain::rank_of` 表达，让调用方自己
写清楚。

## 5. 环与深度：两件不同的事

### 5.1 环检测不依赖深度上限

父链是单出边的有向图，环检测用迭代染色（`0` 未访问 / `1` 在当前行走栈上 / `2` 已证明
无环），从每个未访问节点出发沿 `parent` 走，遇到 `1` 即判环并报出该节点。全程无递归
（Rust 的栈深度不参与判定），也不看 `max_depth`。

顺序上先判环，再判根/分叉/连通，最后判深度，因此：

- 2 节点环 `A→B→A`、自环 `A→A`、3 节点环 `A→B→C→A` 都是 `Cycle`；
- 非环但过深的链是 `DepthExceeded { depth, limit }`；
- 两个错误码不同（`prefab_chain/cycle` vs `prefab_chain/depth`），**不会互相掩盖**。
  用「深度上限」当环检测是本设计明确拒绝的做法：它会把环报成「太长」，让编辑器的
  报错指向错误的原因。

### 5.2 形状校验

| 形状 | 拒绝 |
|---|---|
| 空输入 | `EmptyChain` |
| 两个节点同 id | `DuplicatePrefabId` |
| `parent` 指向链外的 id | `UnknownParent` |
| 两个节点无父（多根） | `MultipleRoots { roots }` |
| 一个父有两个子（分叉 `A→B,C`） | `BranchingChain { id, children }` |
| 有节点无法从根到达（断链） | `Disconnected { at }` |
| 深度超预算 | `DepthExceeded` |

## 6. 来源追踪

`resolve` 产出的每个字段都带 `FieldOrigin`：

- 链上节点贡献的值 → `FieldOrigin::Prefab { depth, id }`，`id` 就是编辑器的
  「此值继承自 X」文案；
- 实例 delta 覆盖的值 → `FieldOrigin::Instance`；
- `FieldOrigin::depth()` 对实例值返回哨兵 `INSTANCE_DEPTH = u32::MAX`，使访问器总是
  有值，同时 `prefab()` 返回 `None`，调用方不会把实例值误当作某个 prefab。

映射方式是把合并结果的 `layer().raw()`（= 该字段赢家的 rank = 链深度）反查回节点：
`rank < nodes.len()` → 该深度的节点；否则（只可能是实例层，因为链内 rank 恒在
`0..n`）→ `Instance`。反查是 O(1) 下标，不需要额外 map，也不依赖遍历顺序。

`ResolvedFields::row_bytes(plan, target, component, template_default)` 做「模板默认 +
链覆盖」的一次性叠加：模板默认提供所有没人声明的字节，链写其余；行宽来自 plan 声明
的布局，长度不符是 `RowWidthMismatch`，字段越界是 `FieldOutOfRow`（拒绝而不截断）。

## 7. 预算：六维 fail-closed

`PrefabChainBudgets` 六个维度，各自在**它约束的那次分配之前**检查：

| 维度 | 检查点 | 错误 |
|---|---|---|
| `max_nodes` | `new` 第一件事（进入任何按节点分配的容器之前） | `NodeBudgetExceeded` |
| `max_fields` | 累计字段数后、建索引之前 | `FieldBudgetExceeded` |
| `max_bytes` | 累计规范编码字节后 | `ByteBudgetExceeded` |
| `max_work` | parse work 后；resolve 再加实例/输出 work | `WorkBudgetExceeded` |
| `max_depth` | 形状校验之后（环已排除，所以「太长」不会混同「有环」） | `DepthExceeded` |
| `max_output_bytes` | `resolve` 第一件事（用合并前可算的上界） | `OutputBudgetExceeded` |

**差一即拒**：`required_budgets()` 返回恰好能通过的最小预算，任何一维减一都必须被拒。
测试逐维断言（`budget_*_minus_one_is_refused`、`refused_parses_leave_the_chain_usable`），
并断言拒绝之后原链仍然可用、解析结果逐字节不变——拒绝不产生半成品状态。

**work 记账**（`work()` 是本链一次解析 + 一次解析结果扫描的全部 work）：

```text
parse_work(n, f) = 2·n + 4·f           // 每节点 2：索引/父链/着色；每字段 4：定序/拷贝/合并
work()           = parse_work(n, f) + 2·f + 1·f   // 再加合并扫描 2·f 与输出扫描 1·f
resolve work     = work() + 4·|instance 字段|
```

被合并掉的字段让输出少于 `f`，所以 `1·f` 是上界——预算按上界收费，绝不按实际值
「事后补票」。

**输出上界为何能在分配前算出**：合并对每个 `(target, component)` 的每个字节只留一个
赢家，重叠只会**减少**总字节，因此「声明 payload 字节之和（含实例层）」就是输出字节
的严格上界。`output_upper_bound` 先算它，再决定是否分配结果。

## 8. 确定性与指纹

- 节点可以任意顺序传入：父子关系通过 `BTreeMap<u64, usize>` 解析，与切片下标无关；
  最终链路按深度排成 `Vec`，因此「打乱兄弟节点定义顺序」不改变任何结果。
- 字段在合并前由合并器规范化排序（节点定义期已强制规范序）。
- 所有内部映射都是 `BTreeMap`（无哈希迭代序）。
- `PrefabChain::fingerprint()`：域分隔 `b"prism_scene.prefab_chain"` 上折叠
  「规范 `base→leaf` 序列的 `(id, parent, generation, span, payload)`」，
  与输入顺序无关（测试 `shuffled_definitions_resolve_byte_identically` 断言三种
  传入顺序指纹相同、解析结果 `PartialEq` 相等）。
- `ResolvedFields::resolved_fingerprint()`：链 + 实例层 + 赢家，两次解析逐字节相同
  （测试 `two_resolves_are_identical`）。指纹变了但字节没变的情况不存在，反之亦然。

## 9. 与既有路径的关系

- `retain_override_set` / `retain_override_set_with` / `VariantDisposition`：**未修改**，
  36 项 prefab 相关测试一字不改继续通过（本切片全库 419 → 451，见 §10）。
- 一致性由测试固定，而不是由注释承诺：
  - 单节点链的解析 == `merge_override_layers` 单层合并（逐字段）；
  - 单节点链 `to_override_set` == 既有 `retain_override_set` 保留的集合（`OverrideSet`
    相等，且 `is_fully_preserved()`）；
  - 链解析用到的 `OverrideLayer` 与既有编码器同构，因此链可按节点逐层喂给
    `encode_override_layers`（PLANNED 提供便捷入口）。

## 10. 校验

`pkg/prism_scene/text/unit/prefab_chain.rs`，32 项（`#[path]` 在 `src/lib.rs` 挂载，
测试不在 `src/` 内）：

| 分组 | 项数 | 覆盖 |
|---|---|---|
| 单节点等价单层 | 2 | 逐字段字节与合并器一致；`OverrideSet` 往返 == 既有保留集合 |
| 三节点就近覆盖 | 1 | 逐字段断言最终字节 + 来源 `(depth, id)`；根/叶/`depth_of` |
| 环与过深 | 4 | 2 节点环、自环、3 节点环、非环但超深度（错误码区分） |
| 确定性 | 4 | 定义顺序反转/轮转逐字节相同；独立链互不影响；两次解析相同；指纹覆盖 payload/generation |
| 基字段删除 | 1 | 基删掉字段后派生未声明字段回落到模板默认；派生自己的覆盖不失效 |
| 预算 | 8 | 六维各「减一即拒」+ 精确最小值可过 + 拒绝后链状态不变 |
| 实例层 | 2 | 实例层高于叶并被标记 `Instance`；rank 等于叶被拒 |
| 行叠加 | 2 | 模板默认 + 链覆盖；行宽不符/未知组件被拒 |
| 合并丢弃 | 2 | 未知组件、未知目标被丢弃并记录 `DropReason` |
| 节点形状 | 6 | 重复 id、未知父、分叉、多根、空链、条目乱序/重复/重叠 |

## 11. 未完成边界（PLANNED）

1. **PLANNED：链的落盘格式。** 当前链由节点现场拼装；`OVRD` 编码器能逐层编码，
   但没有「一条链」的容器头（节点 id/父/generation 的清单）。需要时另立 `PCHN` 容器，
   并把 `fingerprint` 写进头。
2. **PLANNED：`export_scene_template` 接线。** 模板导出仍只记录单层覆盖；导出派生
   prefab 时应记录「链指纹 + 叶节点」，本切片未改 `export.rs`。
3. **PLANNED：DAG / 多重继承。** 一个 prefab 属两条链、或 `A` 从 `B` 与 `C` 同时继承，
   当前显式拒绝（`BranchingChain`/`MultipleRoots`）。DAG 需要「同一字段两条路径
   深度相同」的裁决规则，属另一个设计。
4. **PLANNED：增量重算。** 改动基节点的一个字段会重算整条链的合并。按
   `(target, component, span)` 做「受影响字段集」的增量传播尚未实现。
5. **PLANNED：编辑器侧来源聚合。** 现在来源是逐字段的；编辑器「整行继承自 X」
   需要按行聚合（若一行内字段来自不同节点，应如何显示）尚未定义。
6. **PLANNED：链的 generation 语义。** `generation` 目前只参与指纹与「最高者胜」的
   报告值；没有「基节点 generation 提升触发所有派生实例失效」的传播（那属级联重建）。

## 12. 多维质量评估

### 12.1 八维

| 维度 | 评估 |
|---|---|
| **性能** | 解析一次 O(n + f·log n)：父链索引 `BTreeMap`，形状校验线性；解析一次 O(f)。解析复用既有合并器，不引入第二套扫描；`fields()` 是零拷贝迭代器（`ResolvedField` 只持有 `&MergedFieldOverride` + 一个 `FieldOrigin`）。1 节点链与既有单层路径同一实现路径，无额外分配（层 `Vec` 容量 `n+1`）。 |
| **效果** | 「这个实例某字段最终是多少、来自哪个 prefab」一次调用答完，且字节与既有单层合并逐字节一致——不是「等价语义」而是「同一份字节」。基改动后派生重算的结果能被逐字段断言。 |
| **易用性** | 两条构造路径：`PrefabNode::new`（已有字节 span）与 `from_override_set`（编辑器属性写 + `FieldMetadata`）。实例侧只需 `ChainInstance::new(&plan)`，要折入实例覆盖时 `with_layer`。预算有 `required_budgets()` 直接给出最小可行值。 |
| **易维护性** | 无 unsafe、无 panic 路径（`forbid(unsafe_code)` + 生产代码无 `unwrap/expect`）；错误是结构化枚举 + 稳定 `code()`；不复用 `LayerRank` 语义的第二套实现，而是复用合并器本体。 |
| **易拓展性** | 新错误变体只需加枚举项 + `code()` 分支；`FieldOrigin` 是封闭枚举，加「来自别的链」需要新变体（编译期会点名所有 match）。节点字段集与层条目同构，编码格式演进可两边共享。 |
| **易迭代性** | 语义决策集中在 §4；改 rank 策略（例如允许显式 rank 做「基优先」）只需改 `rank_of` 与文档，其余不变。预算维度隔离，调参不改逻辑。 |
| **健壮性** | 六维预算全部 fail-closed 且在任何分配之前；环检测与深度上限解耦（不会把环报成太长）；解析不产生部分结果（`Result` 一次性返回）；拒绝后原链仍可用（测试固定）；行叠加越界拒绝而不截断。 |
| **安全** | 无 unsafe；所有下标访问都经 `get`/`get_mut` 或已校验深度，无越界；不读环境、不做 I/O；预算上界防止构造性超大输入（`Vec::with_capacity` 只在预算内使用）；来源信息不泄露指针或地址。 |

### 12.2 取舍记录

1. **rank = 深度（放弃显式 rank）**：换来「形状与优先级不可能矛盾」，代价是
   「让某一层比叶更优先」这类需求在链内无法表达——但那是实例层的位置，
   由 `ChainInstance` 承担。见 §4.1。
2. **单链而非 DAG**：DAG 需要「同深度两条路径」的裁决规则与更大的预算面；单链先用
   `BranchingChain`/`MultipleRoots` 显式拒绝，把语义留白显式化，而不是猜。
3. **实例层 rank 必须严格大于叶（拒绝自动钳制）**：宁可让调用方多写一行
   `rank_of(chain.depth())`，也不让「声明的优先级」与「实际生效的优先级」悄悄不同。
4. **输出预算按上界收费**：`payload 之和` 可能比实际输出大，代价是极少数情况下
   预算偏紧；换来的是「分配前就能拒绝」，这是本 crate 的既有约定。
5. **基字段删除 = 继承失效而非报错**：继承是**按值**的——派生节点没有声明该字段时，
   基不再提供值，字段就回落到模板默认；不存在「指向基字段的引用」，因此也没有
   「失效传播」需要实现。此语义在测试里显式断言（`base_field_removal_drops_inherited_value_only`），
   避免用户误以为派生会保留旧值。
6. **节点条目在定义期就强制规范序**：多一次 O(f) 检查，换来「解析期不可能因为输入
   乱序而失败」，也让「打乱输入顺序不改变结果」这条性质只作用于**节点级**顺序。
