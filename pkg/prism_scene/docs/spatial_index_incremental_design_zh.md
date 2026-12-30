# 空间索引增量维护设计（prism_scene）

本文只讲 v0.15.0 新增的**增量维护**：`SpatialIndex` 如何在实体增 / 删 / 移动 /
尺寸变化后就地更新，而不必整棵重建；以及「更新后与从零重建逐项相同」这条核心不变量
如何被结构、算法与可执行证据三方共同保证。

系统级语义（BVH 建法、查询裁决、预算口径）见仓库根
`docs/prism_scene_design_zh.md` 与 `pkg/prism_scene/docs/version/v0.9.0.md`；本文不重复，
只描述差量与新增契约。

## 1. 问题

v0.9.0 的索引只有两个刷新入口：`refresh`（规范重建）与 `refresh_incremental`
（集合不变时只 refit，集合一变就退回整棵重建）。因此「一个实体挪了一毫米」的代价
等于「重建整棵树」，编辑器里每次拖拽都要付这个钱。要的是本地性：一次移动应该只碰
它所在的那条根到叶路径。

## 2. 数据结构的三处改造

要让「就地增删」成为可能，节点必须能独立持有自己的实例、能自底向上找父节点、能回收
内存。为此把索引内部拆成三层（`pkg/prism_scene/src/spatial_index/mod.rs`）：

1. **叶子内联 payload**：`NodeKind::Leaf { slots: [u32; 4], len: u32 }`，直接持有
   `0..=4` 个 entry 下标；`NodeKind::Branch { left, right }`。原先的
   `Leaf { start, len }` 区间形式被删除——区间形式要求 `entries` 数组按叶子连续分段，
   而 `swap_remove` 式的删除会立刻破坏这个前提。内联后叶子与 `entries` 的下标完全解耦。
2. **双向导航**：新增 `parents: Vec<u32>` 与 `owners: Vec<u32>`（entry 下标 → 所在叶
   节点）。`parents` 让 `refit_from` 能自底向上，`owners` 让「按实例定位叶子」是 O(1)。
3. **节点回收**：`spare_nodes: Vec<u32>` 记录已释放的节点下标；释放即写
   `TOMBSTONE`（`height == 0`、空 payload），复用时优先弹栈。`live_nodes()` 是
   `nodes.len() - spare_nodes.len()`，`node_count()`、`depth()`、`check_invariants`
   与 `refit()` 全部只看 live 节点。

此外 `keys: BTreeMap<(u32, LocalEntityId), (Entity, u32)>`（路径下标 + 局部 id →
实体句柄 + entry 下标）成为**规范表**：它是「哪些实例被索引」的唯一真相，`len()` /
`is_empty()` / `same_contents` 都读它，`slot_of_reference` 用它反查 entry 下标。
`paths` 与 `path_slots` 保持 append-only（首次出现序），重建时才压实，因此**跨索引
不能比较路径下标**——所有跨索引断言都投影成 `(SlotPath, LocalEntityId, Entity)`。

## 3. 增量算法

三个操作，全部在 `pkg/prism_scene/src/spatial_index/incremental.rs`。

### 3.1 插入

`insert_entry`：登记路径 → 追加 entry 并登记规范表 → 空树则新建根叶 → 否则
`descend` 到目标叶 → `place_in_leaf`。

`descend` 自根向下，在分支处比较两个子节点容纳新盒子的**边长和增量**
`enlargement = Σextent(union) - Σextent(current)`（i128，无溢出），走增量小的一侧，
平局走左。这保证选择与插入顺序、与内存地址无关，只与几何有关。

`place_in_leaf`：叶子未满（`len < 4`）→ 直接追加并 `owners[slot] = leaf`；叶子已满
→ 取 5 个 slot（4 个原有 + 新），在**最宽质心轴**上按 `(centroid[axis], reference)`
排序后 2/3 切分成两个新叶子，原节点原地变成它们的父分支（`height = 2`），两个新叶子
从 `spare_nodes` 复用或新分配。最后 `refit_from(parent)`。

### 3.2 删除

`remove_instance` 五步：

1. `owners[slot]` 直接定位叶子，在 payload 内左移删除、`len -= 1`。
2. 从规范表移除，`entries.swap_remove(slot)` + `owners.swap_remove(slot)`。
3. 若被移动的尾部 entry 换了位置：修规范表里的 slot，并**在它所在叶的 payload 里把
   旧下标改成新下标**（`moved_leaf` 可能与 `leaf` 相同，所以必须先写回叶子再修正，
   否则会漏改或改到已删的槽位）。
4. 若叶子被删空：`prune_leaf` 让父节点**吸收兄弟的内容**（兄弟是分支则连 children 的
   `parents` 一起改，是叶子则改它每个 slot 的 `owners`），然后把叶子和兄弟都
   `free_node` 进 `spare_nodes`。于是树上不会留下单孩子分支。
5. `refit_from`。

### 3.3 移动 / 尺寸变化

`set_bounds`：按规范表定位 entry，直接改 `entries[slot].bounds`，从 `owners[slot]`
向上 `refit_from`。

`refit_from(start)` 自底向上重算 `bounds = 子 union`、`height = max(子 height)+1`，
**一旦某节点的 bounds 与 height 都没变就提前 break**——移动一个局部实例时通常只触碰
两三层。这也解释了 work 计费：work 记的是实际访问的节点数，不是树高。

## 4. 与「从零重建」等价的论证

等价的判据不是「结构逐位相同」（增量维护刻意不做 re-balance，所以节点数与树形允许
不同），而是**查询语义逐项相同**：

- 查询只读三样东西：`entries`（每个实例的 bounds）、`nodes`（树形）、`owners`
  （只被写路径使用）。于是「等价」= 对同一实例集合，两条路径产出的
  `(entry 集合, 每个节点的 bounds 与 payload 覆盖关系)` 一致。
- `check_invariants` 把这件事写成可执行后置条件：每个 live 节点恰被访问一次、分支
  bounds 是两个子的**精确** union、叶 bounds 是 payload 的精确 union、height 自洽、
  每个 entry 恰被一个叶拥有、规范表与 entry 互逆。三种增量操作都在**局部**维持这些
  条件：分裂只重算被切的那一层的 union；删除只重算受影响子树的 union；`prune_leaf`
  让父节点原地继承兄弟的 bounds/height，因此祖先的 union 不变（这也是它能直接返回
  grandparent 而不必回填的原因）。
- 平局规则统一为 `InstanceRef` 全序（`(path, local, entity)`）与 `(centroid, reference)`
  排序键，所以「同样的实例集合」在两条路径上得到同样的裁决，与插入顺序无关。

三条独立证据（`text/unit/spatial_index_incremental.rs`）：

1. **与从零重建对照**：每步之后新建一个索引，`same_contents`（按身份比 bounds，与
   布局无关）必须成立，且 AABB / 球 / 射线三类查询的结果（投影成身份并排序）逐项
   相等。
2. **与暴力对照**：同一批查询再与测试自己维护的 `BTreeMap` 逐实例判定比较，避免
   「两条路径共享同一个 bug 于是互相印证」。
3. **与不变式对照**：每步 `check_invariants()` 必须 `Ok`。

随机化序列是固定种子（`0x5eed_00a1`）的 200 步增 / 删 / 移混合脚本，每步做 2 轮
（随机盒、随机球、瞄准射线）三重对照。

## 5. 版本与过期语义

`IndexVersion(u64)` 单调递增（`saturating_add`），`new()` 为 `initial()`（0），每次
**成功**的重建或非空提交后 `next()`。

- `version()` 读出当前版本；`check_version(expected)` 不等即
  `SpatialIndexError::Stale { required, actual }`。
- 带版本查询：`query_aabb_at` / `query_sphere_at` / `raycast_at` /
  `raycast_where_at`，先校验再转发。
- 无版本查询：`query_aabb` 等原有入口**显式声明为「允许过期」**——它们回答的是
  「当前树」的事实，调用方自己承担「读到的版本可能已变」的语义。两种选择都在类型上
  可见，没有隐式宽容。
- `commit_update` 在写入前校验 `PreparedUpdate::version()`：prepare 之后索引若被别的
  路径推进过，提交被 `Stale` 拒绝，一个字节都不写。

## 6. 批量更新与零改动

`prepare_update(&self, &[IndexChange]) -> Result<PreparedUpdate, _>` 是只读门
（只拿 `&self`），把**所有**拒绝理由在这里判完：

| 检查 | 错误 |
|---|---|
| 两条变更命中同一 `(path, local)`；或插入一个已存在的实例 | `DuplicateInstance` |
| 删除 / 改盒一个索引不持有的实例，或本批已删除的实例 | `UnknownInstance` |
| 投影后的实例数超限 | `InstanceBudget` |
| `nodes_needed = max(0, 2*inserts - spare_nodes.len())` 后超限 | `NodeBudget` |
| `work_bound` 超限 | `BuildWorkBudget` |

同批「先 `Remove` 再 `Insert` 同一 `(path, local)`」是允许的（实体替换的常见形状）：
`plan_update` 用 `released` 集合把被本批释放的键从「已占用」里排除。反向顺序
（先 `Insert` 再 `Remove`/`SetBounds` 同一身份）仍被拒——`Insert` 之后它在本批里还没
有下标。

`commit_update(prepared)` 因此**构造上不可失败**（除非版本已过期）：逐条
insert / remove / set_bounds，最后统一 `bump_version` 并回填
`UpdateReport { work, nodes, depth, version, .. }`。

`apply_changes(&mut self, &[IndexChange])` = prepare + commit，是给一般调用方的一步
入口；`apply_change` 是单条简写。失败零改动由测试
`failed_batch_leaves_index_and_version_untouched` 用 `same_index` 逐位比较证明
（版本号另比）。

## 7. 六类退化

1. **空索引**：`node_count() == depth() == build_work() == 0`，查询返回空 / 无命中；
   插入第一条即长出根叶；删回空时 `IndexData::clear()` 把 `nodes`/`parents`/
   `owners`/`keys`/`spare_nodes` 一起清空，于是与「新建空索引」`same_index` 成立。
2. **单实体**：移动不增加节点，旧位置立刻不命中，新位置命中。
3. **全同位置**：8 个实例完全同盒，全部命中且可区分（按 `InstanceRef` 全序），删掉
   一个后仍剩 7 个、射线的平局裁决落在最小身份上。
4. **极大 / 极小 AABB**：整坐标域盒子与退化点盒共存，查询结果仍与暴力一致；把极大盒
   缩成 1mm 盒只需 refit。
5. **删除后不再命中**：`bounds_of` / `reference_of` 返回 `None`，原位置查询不再包含它。
6. **移动后旧位置不命中**：见 2 与 `moved_instance_misses_old_position_and_hits_new_one`。

## 8. work 计费与实测数字

work 只数操作，不看墙钟：插入每访问一个节点 +1（`descend`），附加 1 次 entry 写；分裂
另计「5 个 slot 的排序 + `ceil_log2(5)` + 2 次 alloc + 2 次 owner 回写」；删除另计
「payload 左移 `len` + swap_remove + 被移动槽位修正」；`refit_from` 每个实际访问的节点
+1；`set_bounds` 另 +1。

实测（`incremental_work_stays_far_below_rebuild_work`，256 个实例、16×16 网格、
盒 500mm）：

| 操作 | work | 相对整棵重建（1919） |
|---|---|---|
| 整棵重建（256 实例） | **1919** | 1× |
| 一次移动 | **8** | 约 **240×** 更省 |
| 一次插入（含分裂） | **32** | 约 **60×** 更省 |
| 8 次移动的批量 | **60** | 约 **32×** 更省（`work_bound = 80`） |

测试断言用保守倍数（移动 ×8、插入 ×8、批量 ×4 都仍小于重建），因此不看具体数字也
不会因为一次无害的实现微调而失效；上表是当前实现的实际值。

## 9. 预算 fail-closed

`work_bound` 是**上界估计**而不是预测：

```
worst_depth = depth + ceil_log2(inserts + 1) + 1
work_bound  = (inserts + removes) * (3 * worst_depth + 8)
            + bounds_updates * (worst_depth + 2)
```

`3 * worst_depth + 8` 覆盖「下降 + 分裂 + 排序 + refit 全路径且每次都分裂」的最坏
形状，`worst_depth + 2` 覆盖「改盒 + refit 全路径」。三项预算（实例 / 节点 / work）
在 prepare 阶段按固定顺序检查，任一超限即拒绝、索引与版本都不动；`commit_update`
之后还会断言 `report.work <= plan.work_bound`（测试
`incremental_work_stays_far_below_rebuild_work` 里的批量断言）。三项预算各减一的
测试（`one_unit_short_budgets_fail_closed`）确认「差一个单位」也拒绝。

## 10. 拾取接线

`Picker` 原本独占一个 `SpatialIndex`。v0.15.0 加了三样东西，不复制索引：

- `Picker::version()` / `Picker::apply_changes(&[IndexChange])`：后者先让索引增量
  更新，再**顺手删掉被移除实例的掩码**（为此给 `InstanceMasks` 加了 `remove`），
  避免掩码表比索引更长。
- `pick_ray_at` / `pick_rect_at` / `drag_candidates_at`：带版本校验的入口，过期返回
  `PickError::Index(SpatialIndexError::Stale { .. })`。
- 测试 `picker_on_incremental_index_matches_rebuild` 用「增量索引上的 picker」与
  「同一最终实例集合重建索引上的 picker」比较 12 条随机射线的
  `(身份, 参数, 入射点)` 与一组拖拽候选的 `(身份, 平方距离)`，逐项相等。

## 11. 边界与决策点

**明确不做**（写在这里以免被当成遗漏）：

- **不做 re-balance**。删除只剪掉被删空的叶子，不收缩、不重排，所以增量维护后的
  节点数可以高于同集合的重建结果（`node_count` 文档已改成这个语义），深度最坏
  `O(删除次数)` 地增长后被后续插入自然摊平。选择理由：re-balance 会带来「旋转后与从
  零重建仍不同」的不确定性，而任务的第一要求是**查询结果**等价；阈值化重建留给
  调用方（`refresh` 仍在，且与从零构建逐位相同）。
- **不做同批「先 Insert 再 SetBounds 同一实例」**。`prepare_update` 只按身份判定，
  插入的实例在本批里还没有 entry 下标；调用方应先提交插入，或用
  `Insert`+`Remove` 表达替换。
- **path 表不中途压实**。`paths()` 的文档已改为「append-only、首次出现序、重建才
  压实」，跨索引比较必须投影成身份。
- **`refit()`（全量）与 `refit_from()`（局部）语义不同**：前者遍历全部 live 节点、
  work 恒等于节点数（既有 `refresh_incremental` 契约 `work == nodes_before` 依赖
  它），后者有提前终止、work 按实际访问计。

**决策点**：

1. 为什么叶子内联 4 个 slot 而不是保留区间：删除必须能 `swap_remove`，区间形式要求
   数组按叶连续，二者不可兼得。4 是原有 `LEAF_CAPACITY`，保持不变以维持既有树形与
   测试中的 `depth`/`node_count` 期望。
2. 为什么用 `enlargement`（边长和增量）而不是面积增量：整数域下面积是乘积，溢出
   边界更早；边长和是 i128 且与坐标域线性相关，256 实例实测选路质量足够（查询结果
   与重建一致，不依赖树的形状）。
3. 为什么 `same_index` 不比较版本号：既有 `refresh_incremental` 的测试会拿「刷新后
   的索引」与「新建索引」比较，二者版本必然不同。版本相等的比较放在
   `same_change_sequence_twice_is_bitwise_identical` 里单独做。
4. 为什么批量零改动靠 prepare 而不是靠回滚：与 `cascade_rebuild`、`edit_history`
   一致——拒绝发生在写入之前，就不需要「撤销已经写下去的东西」这类不可验证的路径。
