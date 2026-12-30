# HLOD 自动聚类划分与代理误差

日期：2026-12-31

## 权威与用途

`prism_world_residency::build_hlod_clusters` 把一组**叶节点**（稳定 id + 整数包围盒 + 内容摘要）划分成层级 cluster 树，产出 `HlodClusterPartition`：每个 `HlodClusterNode` 记录自身 `id`、`level`、整数包围盒、成员集合、子节点、父 cluster 引用、`radius_units`、`error_units`、`enter_distance`。`HlodClusterPartition::hlod_cluster(id)` 把节点投影成既有 `HlodCluster` + `HlodLevel` 表，直接喂给 `HlodStreamingSelector`，不需要适配层。

本层不拥有场景真相：叶节点身份、内容摘要、包围盒都由调用方给出。此前 cluster 是外部给定的，缺的正是「从一组实体/几何自动划分 cluster 并绑定父子」这一步，也就是本模块。

## 划分算法与确定性来源

1. 校验配置 → 叶节点数超过 `max_leaves` 立即拒绝（此时除按 id 排序的 `max_leaves` 有界副本外没有任何分配）→ 按稳定 `id` 排序为**规范序** → 同一 id 出现两次报 `DuplicateLeaf`。
2. 从并集 AABB 派生**根立方体**：最小角取并集最小角（`i64` 精确），棱长为覆盖最宽轴的 2 的幂，且不小于 `max_level`（保证最细分辨率每格至少 1 单位），也可由 `span_bits` 显式钉住。
3. 分辨率从最细（根立方体 `max_level - 1` 次细分，格边长 `2^(span_bits-(max_level-1))`）到最粗（整个根立方体）。某分辨率下，一个叶/cluster 归属**其中心所在的格**；格按 `(格坐标, 规范序)` 升序排列。
4. 一个格内的连续项是一个合并组；超过 `max_members` 的组按规范序切成**均衡连续块**（块数 `ceil(len/max_members)`，尺寸只差 1）。只合并 ≥2 个 child 的组；只有 1 个 child 的分辨率上的组**原样透传到更粗分辨率**，不产出单 child 代理。
5. 一个分辨率的组成为上一层 cluster 的父节点，最粗分辨率产出 `roots`。层级从 1 起。

确定性来自三点，且都不依赖哈希迭代顺序：**输入先规范排序**、**格按 `(格, 规范序)` 元组排序**、**cluster id 只由自身成员/包围盒/内容摘要的 FNV-1a 摘要派生**。因此叶节点表换序后 `partition_hash` 逐位相同（测试 `permuting_the_leaf_table_produces_the_same_partition` 覆盖 reverse 与 `rotate_left(7)`，并直接比较全部 node id 序列）。

## 误差度量与 enter_distance 推导

用 cluster 代理替代成员时引入的误差定义为**包围盒相对最大子节点的膨胀**：

```text
radius_units = ceil(半对角线)        // 整数 isqrt，不引入 libm
error_units  = radius_units - max(child radius_units)   // saturating
```

`error_units == 0` 当且仅当代理不增加体积（点、共位叶、且子节点已覆盖同一盒）。屏幕误差系数放在 `HlodClusterErrorPolicy`：世界空间误差 `error_units` 的代理在投影像素误差降到 `max_screen_error_milli` 的距离上被接纳：

```text
enter_distance = ceil(error_units * screen_scale_milli / max_screen_error_milli)
```

再夹到 `[min_enter_distance, distance_ceiling]`（`u128` 除法 + `div_ceil`）。因此它**只由 bounds + 相机系数导出**、对误差**单调**、在夹取区间内**严格成正比**。

`HlodClusterPartition::hlod_cluster` 把节点投影成声明：`levels[0]` 是成员集合本身（`leaf_set_asset_key`，`enter_distance = 0`），随后依次是本节点代理、父代理、…直到根，`enter_distance` 强制严格递增，超过 `distance_ceiling` 时截断（声明无法表达非递增边界）。

## 稳定性判据

叶节点在任一分辨率的格只依赖自身中心，cluster id 只依赖自身成员与包围盒，所以**根立方体不变**的内部增删只重写被编辑叶的祖先链。

量化判据与实测（4×4 网格 16 叶、`min_members=2 / max_members=4 / max_level=2`，上界 `max_level + 1 = 3`）：

- 删 1 叶：`removed = 2`（被编辑格 + 根）、`added = 2`、`changed = 2`、`total = 4`，其余 3 个格 cluster 复用。`2 ≤ 3` ✓
- 增 1 叶（落在已满的格，5 > `max_members`）：`removed = 2` 仍只有祖先链 ✓，但该格分裂成 3+2、最粗分辨率也分裂成 3+2，于是 `added = 4`、`total = 6`、`level_counts = [5, 2]`、`roots = 2`。
- 增 1 叶（`max_members = 8` 放得下）：`removed = 2`、`added = 2`、`changed = 2`、单一 root ✓

因此判据分两层，文档与测试都按此断言：**被废弃的旧 cluster 数 `removed ≤ level_count + 1`（祖先链）恒成立**；而 `added` 反映分裂产生的新兄弟，可以更多。`HlodClusterDiff` 三个字段各有明确语义（`removed` 作稳定性上界、`added` 作新增、`total = removed + added`、`changed = max`）。

边界编辑会改变派生根立方体，此时按设计整体重算；两个划分用 `root_span_bits` / `root_min` 差异报告，`with_span_bits` 可钉住立方体让边界编辑同样局部。

## 四项预算（fail-closed）

`HlodClusterBudget` = 叶节点数 / 合并步数 / cluster 数 / work，全部在**任何 cluster 记录、成员表、层级表分配之前**判定：

- 叶数：排序副本之前先比 `max_leaves`。
- 合并步数、cluster 数、member_links 由「只计数不建节点」的 `level_shapes` 干跑得到，再按 `MergeSteps → Clusters → Work` 顺序判定。
- work = `4·leaves + 2·merge_steps + 1·member_links + 8·clusters`（饱和加）。

实测（同一 16 叶网格，四项真实值 16 / 20 / 5 / 176）：`15`、`19`、`4`、`175` 分别各减一都被拒，`BudgetExceeded { kind, required, limit }` 报出具体值；`176` 恰好放行。

## 六类退化行为

| 输入 | 行为 |
| --- | --- |
| 空表 | 空划分：0 cluster、0 root、`level_counts` 空、`work.units() = 0`，两次 `partition_hash` 相同 |
| 1 个叶节点 | 0 cluster、0 root：1 成员代理只是叶的副本，不产出 cluster；用它查 cluster 得 `UnknownCluster` |
| 全部重叠（8 叶同点） | 单格内均衡切块 → `level_counts = [2, 1]`，`radius = error = 0`，`enter_distance = min_enter_distance` |
| 零体积 bounds | `extent = [0,0,0]`、`radius = 0`；反序角点被 `new` 归一化而非拒绝 |
| 跨极/超大 bounds（`i32` 全域） | 偏移用 `i64` 精确算，`root_span_bits = 32`、`extent = [u32::MAX; 3]`、`radius > 3e9`，`enter_distance` 饱和到 `distance_ceiling`；`with_span_bits(8)` 报 `SpanTooSmall { required_bits: 32, pinned_bits: 8 }`，`with_span_bits(40)` 报 `InvalidConfig` |
| 共线（两轴退化） | 正常划分，`extent = [300, 0, 0]`、`radius = 150`，只按长轴分裂 |

## 接入既有类型

`HlodClusterNode::proxy()` 是 `HlodBounds`（`min`/`max`/`center`/`radius`），直接用于烘焙与流式的位置；`hlod_cluster()` 产出 `HlodCluster::new(id, members, levels)` 所需的全部字段，`HlodStreamingCluster::new` 只需再补世界中心与每级 `level_work`。投影对所有节点都可断言有效（`levels[0].enter_distance == 0`、距离严格递增、`transition_width` 来自 policy）。

## 可断言与确定性

- 两遍构建 `input_hash` / `partition_hash` 相同；换 `identity_seed` 则 `partition_hash` 不同。
- 内容摘要修订（同几何）只重写该叶的祖先链：`removed = 2`、3 个格 cluster 复用。
- 声明被既有选择器直接消费：二分阶梯 8 叶（间距 16）得到 `level_counts = [4, 2, 1]`，`error/enter = 8 → 16 → 32` 逐级严格 ×2，chain 距离 `[0, 8, 16, 32]`，`level_for_distance(4) = 0`、`(8) = 1`、`(16) = 2`、`(32) = 3`；`screen_error_milli(error, enter_distance)` 恰等于预算。

## 复现入口

```bash
CARGO_TARGET_DIR=/private/tmp/prism-t-cluster CARGO_PROFILE_DEV_DEBUG=0 \
CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2 \
cargo test -p prism_world_residency --offline
```

测试在 `pkg/prism_world_residency/text/unit/hlod_cluster.rs`（23 条）：`grid_of_sixteen_leaves_builds_two_levels_with_expected_counts`、`level_cap_of_one_groups_leaves_without_a_parent`、`permuting_the_leaf_table_produces_the_same_partition`、`deleting_one_leaf_changes_at_most_depth_plus_one_clusters`、`inserting_one_leaf_invalidates_only_its_ancestor_chain`、`enter_distance_follows_bounds_and_error_proportionally`、`enter_distance_is_monotone_and_clamped_by_the_policy`、`cluster_projections_are_valid_declarations_for_every_node`、`two_runs_produce_bit_identical_results`、`revising_one_leaf_content_rewrites_only_its_ancestors`、`empty_input_yields_an_empty_partition`、`a_single_leaf_yields_no_cluster`、`coincident_leaves_split_into_balanced_clusters`、`zero_volume_bounds_report_zero_radius_and_zero_extent`、`extreme_span_uses_exact_arithmetic_and_saturates`、`collinear_leaves_leave_two_axes_degenerate`、`undersized_clusters_are_reported_not_crossed`、`duplicate_leaf_identity_is_rejected`、四个预算测试 `leaf_budget_…` / `merge_step_budget_…` / `cluster_budget_…` / `work_budget_…`、`invalid_configurations_are_rejected`。

## 边界与决策点

- **`max_members` 是每层硬上限，`min_members` 是目标**。为了让一个父节点包含其所有子节点（包含不变量），不跨格取成员，所以某个格真的不足 `min_members` 时 cluster 会偏小，由 `is_undersized` / `undersized_clusters()` 报告而不是硬凑。
- **最粗分辨率仍超上限时产生森林**（多个 `roots`，`roots.len() = ceil(items / max_members)`），而不是让 root 例外突破成员上限；这一条是本模块明确的取舍。
- **格内切块按规范序而非空间细分**：多一层空间细分需要 `max_level + 1`；规范序切块让结果与输入顺序无关且稳定。
- 不做：sector 与 cluster 统一调度接线、真实 IO、代理烘焙几何生成、跨帧增量维护（每次调用是全量重算，但差异由 `diff` 量化）。
- 预算只覆盖划分过程的分配；`HlodBakeBudget` 仍独立负责烘焙侧预算。
