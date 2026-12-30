# 变换层级与脏传播设计（prism_scene）

本文只讲 v0.16.0 新增的**场景变换层级**：局部变换到世界变换怎么表示、父子关系怎么存、
一次局部改动后只重算受影响子树、以及世界变换变化后空间索引如何同步到「与新包围盒一致」
且不出现「索引与变换不一致」的观察窗口。系统级语义（`SceneSpawn` / `ChildOf` / 嵌套 slot）
见仓库根 `docs/prism_scene_design_zh.md`；空间索引的增量维护见
`pkg/prism_scene/docs/spatial_index_incremental_design_zh.md`。

## 1. 问题

场景实例在 `pkg/prism_scene/src/scene.rs` / `nested_runtime.rs` 里只有**局部**位置信息：
每个实例的世界 AABB 由调用方注入（`InstanceEntry::bounds`），系统本身没有「父变换」概念。
因此：(1) 移动一个父实例无法带动子树；(2) 每次拖拽都要外部把整棵树的包围盒全部重算一遍；
(3) 索引里的盒子与「实例当前在哪」之间没有任何一致性契约。

要的是本地性 + 可断言性：改一个叶子只该重算那个叶子；改根只该重算整棵子树；索引必须
在**同一帧内**跟上新的世界盒子，且拒绝时两边都不许动。

## 2. 变换表示：Q16.16 整点仿射

`pkg/prism_scene/src/transform/affine.rs` 定义 `Affine3`：3×4 仿射矩阵，`basis: [[i64; 3]; 3]`
存线性部分，`translation: [i64; 3]` 存平移；`basis` 是 Q16.16 定点（`FIXED_ONE = 1 << 16`，
`FIXED_FRACTION_BITS = 16`），`translation` 是毫米整数——与 `spatial_index` 的
`MAX_COORD_MM = 1 << 40`、`Aabb3` 的整数毫米约定同一套口径，不引入浮点、不引入依赖。

- 构造：`new` 校验每个分量，`from_translation`、`from_scale_q16` 都是 `Option`；
  `from_quarter_turns(axis, turns)` 是唯一**不会失败**的旋转构造：先取整数 0/±1 的
  `turns % 4` 次幂（纯整数矩阵乘），再整体乘 `FIXED_ONE`，所以 90° 旋转的基是精确的
  `0/±1`，不会出现 `sin/cos` 的舍入残差。
- 组合：`compose` 用 `i128` 做 27 次基乘加 + 9 次平移乘加，统一「四舍五入远离零」
  （`round_shift`），因此同一组输入在任何平台上逐位相同。
- 范围：`MAX_BASIS_Q16 = 1 << 24`、坐标 ±`MAX_COORD_MM`。越界一律返回 `None`
  （映射到 `TransformError::ArithmeticOverflow`），**不环绕**——包装过的矩阵会让
  「世界变换」变成一个看起来合法但错误的数。

`transform_point` 是 9 乘 3 加 + 平移；`transform_aabb` 取 8 个角点的 min/max。旋转下
盒会变大（AABB 是保守外壳），这是刻意选择：索引只需要「不漏」的外壳，精确 OBB 留给
后续工作（见 §7）。

## 3. 层级存储：位置空间与局部 id 解耦

`pkg/prism_scene/src/transform/hierarchy.rs` 的 `TransformHierarchy` 是结构数组（SoA）：

- 一套**稠密位置** `0..len`（排序后局部 id 的下标），所有列（`locals` / `parents` /
  `depths` / `local` / `world` / `positions` / `subtree_end` / `child_offsets` /
  `child_list`）都按位置寻址；
- 一张 `BTreeMap<LocalEntityId, u32>`（`index_of`）把调用方的 `LocalEntityId` 映到位置，
  所以「按 id 找节点」是 `O(log n)`，而帧内遍历是纯数组扫描；
- `order: Vec<u32>` 是**前序**（根按局部 id 升序、孩子按局部 id 升序），因此父永远在
  子之前，一棵子树是 `[positions[p], subtree_end[p])` 一段**连续区间**；
- 孩子用 CSR：`child_offsets[p..=p+1]` 切 `child_list`，切片天然按局部 id 升序；
- `dirty: BTreeSet<u32>`（位置集合）只记「本帧被显式标记的节点」，子树由区间隐含。

构造 `new(nodes)` 一次完成：按局部 id 排序 → 查重（`DuplicateLocal`）→ 解析父
（`MissingParent`）→ 建 CSR → 前序遍历并检出不可达（`Cycle(最小不可达 local)`）→
逆前序求子树大小 → 前序合成全部 `world`。所以**新建的层级永不过期**：第一次
`propagate` 之前 `world` 就是正确的。

`world_transform_of` 在读到「自己或任一祖先被标记」时返回 `TransformError::Stale`
而不是旧值——这是「绝不返回过期世界变换」的类型级保证；`is_stale(local)` 沿父链
`O(depth)` 判定。

## 4. 脏传播：合并区间 + 帧内父值

一次 `propagate(&budget)` 分三段，任何一段失败都不发布：

1. **闭包**（`dirty_closure`）：把每个标记的子树区间 `[positions[p], subtree_end[p])`
   取出，按起点排序后合并重叠/相邻区间，展开成前序位置列表；`requested` 是标记数，
   `positions.len()` 是真正要重算的节点数。标记父节点会吸收子节点的标记
   （`insert_mark` 沿父链查已标记祖先，直接返回 `false`），所以重复标记不重复计费。
2. **合成**（`compose_closure`）：按前序扫闭包；父在闭包内就从**本帧刚算出的**
   `composed` 表里取，父在闭包外则取已发布的 `world`（它必然是干净的）。这一步是
   正确性关键：读已发布的父值会让「根变化」只移动根、子孙全部保留旧值，表现为
   「重算了 4681 个节点但只有 1 个盒子动了」。
3. **发布**（`commit_worlds`）：把合成结果逐位置写回 `world`，然后 `dirty.clear()`。
   闭包是全部标记子树的并集，所以一次发布消费掉所有标记。

`propagate` 的报告 `TransformReport { requested, recomputed, work, max_depth }` 里
`recomputed` 是**前序**的局部 id 列表，测试可以逐项断言集合相等。

## 5. 与空间索引联动：三段式 + 无窗口

`pkg/prism_scene/src/transform/scene.rs` 的 `SceneTransforms` 把层级、实例表
（`BTreeMap<LocalEntityId, InstanceSlot>`：索引引用 + 局部盒 + 已发布世界盒）和
`SpatialIndex` 放在一起。`apply(&budget)` 的固定顺序是：

1. `prepare_worlds`（只读）：算闭包、查 Dirty / Work 预算、合成到**分离的** `Vec`；
2. 用合成结果映射每个被重算实例的局部盒（`transform_aabb`），只把**真的变了**的盒子
   stage 成 `IndexChange::SetBounds`；`bounds_work = 被重算且被索引的实例数 × 24`；
   查 Work（变换 + 盒）与 IndexUpdates（stage 条数）预算；
3. `index.prepare_update(&changes)?` → `index.commit_update(prepared)?`（内部先校验
   版本，非空批次只 bump 一次 `IndexVersion`）；
4. `hierarchy.commit_worlds(&prepared)` 发布世界变换；
5. 写回 stage 的世界盒缓存。

**为什么没有不一致窗口**：四个预算检查全部在第 3 步之前，任何拒绝都在索引版本、
`world` 列、盒缓存三处零改动（拒绝后 `dirty_count` 仍为标记数，可直接重试）；而读
索引的 `query_aabb` / `query_aabb_at` 与读变换的 `world_transform_of` 都要求
`&mut self`，所以外部没有「先读变换、再读索引」之间插入观察的路径——一致性由
**排他借用**保证，而不是靠调用方纪律。`query_aabb_at` 传旧版本会得到
`SpatialIndexError::Stale`，不会回答过期盒子。

## 6. 三项预算与 work 计费

`TransformBudget { max_dirty, max_work, max_index_updates }`，`Default` 是
`1 << 20 / 1 << 26 / 1 << 20`（实用上等于不限），检查顺序固定为
**Dirty → Work → IndexUpdates**，超限返回 `TransformBudgetReject { scope, limit, required }`
并保持零改动。work 是**可复算的模型**，不是计时：

| 项 | 单位 | 含义 |
|---|---|---|
| `VISIT_WORK` | 1 / 节点 | 前序访问一个闭包节点 |
| `COMPOSE_WORK` | 36 / 节点 | 3×3 基乘加 27 + 平移 9 |
| `BOUNDS_WORK` | 24 / 实例 | 盒映射：8 角 × 3 轴 |

于是 `hierarchy.propagate` 的 work = `闭包长度 × 37`；`SceneTransforms::apply` 的
work = `闭包长度 × 37 + 被重算且被索引的实例数 × 24`，报告里另给
`transform_work` / `bounds_work` / `index_work` 三个分项，便于定位是哪一段超支。

## 7. 数字（同一 fixture，真实执行）

- 32 层链（`chain(32)`）：全量重算 work **1184**（32 × 37），只改叶子 **37**；叶子的
  31 个祖先逐位不变，叶子等于「改完局部变换后从零重建」。
- 10 节点树：改根 work **370**（10 × 37）；只标记 local 1 的子树 work **111**
  （3 × 37），其余 7 个节点零重算且逐位不变。
- 4681 节点（8 叉、深 4）整景：改根一帧 `transform_work = 173197`（4681 × 37）、
  `bounds_work = 112344`（4681 × 24）、合计 **285541**；只改最深叶子一帧 **61**
  （37 + 24），比值 **4681×**，`moved = index_updates = 1`。
- 8 节点链的整景改根：`transform_work = 296`、`bounds_work = 192`、合计 **488**，
  `moved = index_updates = 8`，版本 `+1`；增量索引与「按当前世界盒从零 `build`」
  `same_contents` 相同。
- 预算各减一：Dirty 31/32、Work 1183/1184（层级）/ 243/244（整景）、
  IndexUpdates 3/4 全部被拒，索引版本、盒缓存、`world` 列零改动；恰好等于上限时成功。

## 8. 确定性

同一组 `set_local_transform` 作用在两棵独立构造的 `SceneTransforms` 上，两遍的
`FrameReport`（含 `recomputed` 顺序、三个 work 分项、`index_version`）、每个实例的
缓存盒、每个节点的世界变换逐字段相同。确定性来自：输入先按局部 id 排序；前序由
「根升序 + 孩子升序」唯一确定；闭包按位置排序后合并；`compose` 只用整数与固定舍入；
`SpatialIndex` 的构建键本身是 `(centroid, InstanceRef)` 全序。

## 9. 未完成边界

- 没有层级 `Clone` / 快照：`SpatialIndex` 不是 `Clone`，整景快照仍由调用方负责
  （与「`World` 不能 Clone」一致）。
- 旋转的 AABB 是保守外壳，不是精确 OBB；盒只会变大，不会漏，但会多报。
- `TransformHierarchy` 不支持增删节点（重建整棵层级是唯一路径）；场景实例增删仍走
  既有的 `instantiate` / `cascade_rebuild`。
- 索引更新只处理「已有实例的盒子变化」；新实例插入 / 删除不在 `apply` 范围，需要
  调用方重建 `SceneTransforms`（或后续接 `IndexChange::{Insert, Remove}`）。
- `Affine3` 没有逆变换、没有投影、没有非均匀缩放的分解；`from_scale_q16` 只用于构造
  与测试。
- 预算的 work 是计费模型，不是实测耗时；性能结论只用于「全量 vs 脏传播」的相对比较。
