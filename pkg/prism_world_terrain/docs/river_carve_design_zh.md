# 河道侵蚀写回（`river_carve`）

> 状态：已落地（`pkg/prism_world_terrain/src/river_carve.rs` 1 498 行，无 feature 门控；同切片小幅扩展
> `src/heightfield_edit.rs` 2 711 → 3 057 行，为其补「按任意格点集合批量写回」入口）。
> 测试：`text/unit/river_carve_tests.rs` 763 行 19 项 + `text/unit/heightfield_writes_tests.rs` 405 行 13 项。
> 上游：`heightfield_edit`（事务、精确前像、五视图失效）、`tile::TileKey`、`bake::HeightfieldTile`。
> 下游：未来的 runtime 适配层（把 `prism_world_sim` 的侵蚀/河网输出翻译成纯数据样本），
> 以及既有 `bake`/`dc_incremental`/`face_seam`/`terrain_collision_lod`/`nav` 的重建入口。
> **本模块不依赖 `prism_world_sim`，不新增任何依赖，不新增 feature。**

## §0 真实缺口

世界系统此前已经能把「用户用刷子改一块地形」做成事务（`heightfield_edit`：预演 → 预算 → 单点提交 →
逐位撤销），但仍然没有一层回答**「仿真算出来的侵蚀/搬运结果怎么落回几何」**。缺口的四个具体形态：

1. **仿真有结果、几何没有入口**：`prism_world_sim` 的侵蚀语义是「每格 eroded/deposited 的毫米量 +
   河网的 reach 朝向下游」，而地形侧唯一的写入口是刷子——`HeightEditShape`（圆盘/矩形）×
   `HeightEditOp`（Raise/Lower/Smooth/Flatten/SetHeight）。拿圆盘去模拟河道会退化成「一串圆盘」：
   河道边缘由 `falloff` 决定而不是由格点决定，汇流处两串圆盘叠起来的深度不可控，也无法断言
   体积守恒。
2. **样本坐标不是格点坐标**：侵蚀输出是毫米世界/面局部坐标，一般落在四个格点之间。**取最近点**
   会让窄河道（宽度不到一个格距）只剩一部分格点被改到，且「下切量」随坐标落到哪一侧而跳变——
   河道走样，体积也不守恒。必须按面积把每个样本分摊到相邻格点。
3. **河道有方向**：普通侵蚀只保证「这一格被切了多少」，不保证「沿河不出现反坡」。反坡死水在
   物理上就是错的（水不会往高处流），但任何单点写回都不会发现它。需要一条显式约束：沿 reach
   的河床单调不升；而且这条约束必须**与 reach 的书写顺序无关**，否则两次运行结果不同。
4. **共享边界样本属于两个 tile**：落在 `x == side` / `x == 0` 那一行、或 face 角点上的下切，如果
   只写「最近的那个 tile」，接缝两侧的高程就分叉——`face_seam` 会看到 0.5 m 的台阶，
   `terrain_collision_lod` 会在同一位置给出两个高度。写回必须同时写两侧并保证两侧相等。

本模块把四件事收口成「纯数据输入 → 可预演 → 可提交 → 可逐位撤销」，并刻意**不做**仿真的事
（不实现侵蚀物理、不建河网拓扑图、不做运行时的流式调度，见 §6）。

## §1 契约

### 1.1 输入是纯数据，不是 crate 依赖

```text
CarveSampleKind { Erosion, Deposition }
CarveSample     { kind, position_mm: [i64; 2], delta_mm: i32 }
CarveReach      { points: &[[i64; 2]], width_mm: u32 }   // 上游 → 下游的有向折线
CarveBounds     { Reject, Clip }
CarveRequest    { samples: &[CarveSample], reaches: &[CarveReach], bounds: CarveBounds }
```

- 单位全是**整数毫米**（位置 + 高程），不引入浮点：仿真侧的毫米量与地形侧的 `i64` 毫米网格同量纲，
  中间不存在第二次舍入。
- 符号即语义：`Erosion` 必须 `delta_mm < 0`、`Deposition` 必须 `delta_mm > 0`，否则
  `CarveError::SampleSign { delta_mm }`；`delta_mm == 0` 是 `EmptySample`。这条校验存在的理由是
  **账本可读**：`splatted_mm` 的正负号必须真的代表「淤」和「蚀」，否则「净体积守恒」会掩盖
  方向错误。
- `CarveReach::new` 要求 `points.len() >= 2`、`width_mm > 0`、总长度非零，否则 `InvalidReach`。
  一条 reach 的下切走廊宽度就是 `width_mm`，半径 `width_mm / 2`（整数除，向下）。
- `CarveSample::erosion(position_mm, delta_mm)` / `CarveSample::deposition(...)` 是快捷构造，仍然走
  同一套符号校验。
- **默认 `CarveBounds::Reject`**：越界样本直接 `OutsideLattice { position_mm }`。要「裁剪后继续」
  必须显式 `with_bounds(CarveBounds::Clip)`，此时越界部分进 `dropped_mm` 并把
  `out_of_lattice_samples` 加一（按**合并后**的样本计数，不是按角点计数）。没有第三种策略，
  也**没有静默丢弃**的路径。

### 1.2 格点映射：四舍五入规则写死，落点不是最近点

样本位置到格点的映射分两步，两步都用整数。

**(a) 最近格点（只用于河床取高，不用于落盘）**：

```text
nearest_index(offset) = (2 * offset + spacing) / (2 * spacing)      // div_euclid，即 round-half-up
```

`spacing = 1000 mm` 时 `offset = 1500 → 2`、`offset = 500 → 1`、`offset = 499 → 0`、`offset = -500 → 0`
（负数走 `div_euclid`，仍是 half-up 而非 half-away-from-zero）。这条规则写死并有测试：`[1500, 2500]`
与 `[1234, 567]` 的落点全部可复算。

**(b) 落盘分摊：精确的 Q16 面积重分配**：

```text
split_axis(position, origin, spacing) -> (lower_index, weight_q16)
    index    = (position - origin).div_euclid(spacing)
    fraction = (position - origin) - index * spacing
    weight   = (fraction * 65536 + spacing / 2).div_euclid(spacing).min(65536)

allocate_share(delta, cumulative) = (delta * cumulative).div_euclid(65536 * 65536)
```

每个样本被看成一个边长 `spacing`、中心在 `position_mm` 的方格（这就是「面积分摊」的字面含义：
格点共享量为重叠面积，只是这里把面积比在 Q16 上取整）。四个角点（左下 LL、左上 UL、右下 LU、
右上 UU）的权重是互补双线性对：

```text
LL = (W - wx) * (W - wz)      UL = wx * (W - wz)
LU = (W - wx) * wz            UU = wx * wz          // W = 65536
```

**四份权重之和恒为 `W² = 2^32`**，这是整个守恒性的支点。分摊量用累积和差分算，而不是各自乘再除：

```text
share_i = allocate_share(delta, c_i) - allocate_share(delta, c_{i-1})   // c_0 = 0, c_4 = W²
```

望远镜求和给出 `Σ share_i = allocate_share(delta, W²) - allocate_share(delta, 0) = delta`——**余数恒为
0**，不是「有界余数」。这正是测试 `an_awkward_fraction_conserves_every_millimetre` 钉住的东西：
`delta = 999`、位置 `[1234, 567]`（两轴都非整除）时，四角分摊之和**恰好** 999，
`ledger.allocation_remainder_mm() == 0`。若改用「各自 `round(delta * w / W²)`」，四舍五入会带来
±2 毫米的漂移，窄河道累加起来就是可见的深度误差。

每个角点是否越界逐个判定（`0 <= index <= 2^level`）：`Reject` → 整个样本 `OutsideLattice`；
`Clip` → 只保留界内角点，其余进 `dropped_mm`。索引恰好等于 `2^level`（face 边界格点）是**合法**
格点，不是越界。

> 诚实解读：`spacing = 1000 mm` 的夹具下 Q16 权重是精确的（1000 整除 65536 的倍数不成立，但
> `fraction * 65536 / spacing` 在 `spacing | fraction * 65536` 时精确；`fraction = 500` 时
> `500*65536/1000 = 32768` 恰为一半）。非整除时权重本身有 ≤1/65536 的取整，但**分摊之和仍然
> 精确等于 `delta`**——守恒性不依赖权重精度，只依赖「权重和为 `W²`」与望远镜差分。这点必须分清：
> 我们保证的是**总量守恒**，不是「每个角点的份额都等于解析面积比」。

### 1.3 河道约束下切：单调由前缀最小保证

给定 reach 后，本模块只做一件仿真不做的事：**保证沿河不出现反坡**。

1. **采样站位**：每段以 `step = max(1, spacing / 2)` 的弧长前进，`steps = ceil(len / step)`，
   站位 `centre = a + round_div(Δ * station, steps)`；折线末点总是补一个站位（否则最后一段会被截断）。
   `spacing = 1000 mm` 时 `step = 500 mm`，`[[0, 1000], [8000, 1000]]` 得到 **17 个站位**。
2. **走廊**：半径为 `width_mm / 2` 的圆盘，换算成格点是 `cells = ceil(radius / spacing)` 圈，
   候选 `(2·cells + 1)²` 个，用**整数**判定 `distance_sq <= radius_sq`（`i128` 中间量，`checked_*`）。
   站位自身最近格点无条件纳入，所以 `width < spacing` 时走廊至少一格宽，不会出现空reach。
3. **河床取高**：站位的河床高度取**该站位最近格点（轴向采样）**的 splat 后高程，**不是**走廊内
   的最小值。这个选择是刻意的：如果取走廊最小，一条低于河床的河岸会把下游河床一路拖到河岸的
   高度，河床会「贴着岸走」；而取轴向采样，河岸再低也只会自己被 cap 到上游河床，不会改写河道
   纵剖面。
4. **前缀最小**：沿站位序列累积 `cap_i = min(h_0, h_1, ..., h_i)`。于是链上任意一点的高程不超过
   它上游任何一点——**反坡在构造上不可能**。下切量为 `cap_i - h_i`（只在 `cap < h` 时生效，
   只降不升：本模块**不会**为了单调而填高下游）。
5. **多 reach 取最小**：所有 cap 收进 `BTreeMap<[i64; 2], i64>` 并以 `min` 合并，所以「两条 reach
   谁先写」不影响结果（`two_reaches_combine_in_any_order`：两条 reach 合起来
   `monotone_mm == -3600`，等于较长那条的最小值，**不是**两者相加）。

测试 `a_reach_cuts_the_channel_to_the_upstream_bed` 的实测：基态 `base_height(gx, gz) = 100·(gx + 2·gz)`，
`[0,1000] → [8000,1000]` 宽 1000 mm 的 reach 让 `x = 1..8` 的河床**全部落到 200**（= 入口 `x = 0` 的
200，入口本身逐位未动），`monotone_adjusted_samples == 8`、`monotone_mm == applied_mm == -3600`
（= 100 + 200 + … + 800），河岸 `(9,1)`、`(1,2)` 保持基态。反向折线（下游 → 上游）得
**0 次下切**：`plan.is_empty()`、`commit.edit().is_none()`、指纹不变——方向是契约的一部分，
不要指望本模块猜。

### 1.4 顺序无关：先合并、再落盘

样本按 `position_mm` 归并（`BTreeMap<[i64; 2], i128>`，`delta` 以 `i128` 累加）后才进入分摊。
所以：输入顺序不同 → 同一份合并结果 → 同一份分摊 → 同一份写集 → 同一个 `fingerprint()`。
`sample_order_does_not_change_the_result` 把 5 个混合样本顺序反转，断言 `plan_a == plan_b`、
`fingerprint()` 相等、提交后 `state_fingerprint()` 与逐格高程全等。合并也保证「同一位置 +300 与
-100」只产生一次分摊（`repeated_positions_merge_before_splatting`：`samples == 2`、
`merged_samples == 1`、`requested_mm == splatted_mm == 200`）。

### 1.5 账本：两条恒等式，余数应当为 0

`CarveLedger` 是公开字段的纯计数结构（`Clone + Copy + Default + Eq`），两条恒等式是它的全部意义：

```text
allocation_remainder_mm() = requested_mm - splatted_mm - dropped_mm        // 期望 0
applied_remainder_mm()    = applied_mm  - splatted_mm - monotone_mm - range_mm   // 期望 0
is_conserved()            = 两条都为 0
```

- `requested_mm` = 合并后样本的 `delta` 之和；`splatted_mm` = 落到格点上的分摊之和；
  `dropped_mm` = `Clip` 策略下被裁掉的部分。**体积**= 毫米量 × `cell_area_mm2() = spacing²`，
  所以毫米层面的恒等式就是体积守恒（整数乘法，无浮点）。夹具 `spacing = 1000 mm` 时
  `cell_area_mm2() == 1_000_000`，`-3600 mm` 就是 `-3.6 × 10⁹ mm³`。
- `monotone_mm` = 因河道单调被额外切掉的量，`range_mm` = 因撞 `height_range_mm` 被夹回的量，
  `applied_mm` = 最终所有格点的实际改变量之和。第二条恒等式把「侵蚀/淤积」「河道约束」
  「高程上下限」三种来源拆开记账，任何一项被静默吃掉都会让余数非零。
- 另有 `monotone_adjusted_samples` / `range_clamped_samples`（各被调整了多少格点）、
  `out_of_lattice_samples`、`grid_points`、`written_samples`（**格点数**，边界样本只算一次）、
  `tiles`、`stations`、`corridor_points`（被写入上限的走廊格点数）、`work_units`、`peak_bytes`。

### 1.6 事务：完全复用 `heightfield_edit`

本模块**没有**自己的编辑事务。数据流是：

```text
prepare_carve(&store, &request, carve_limits, edit_limits) -> CarvePlan { edit: Option<HeightEditPlan>, ledger, bounds, fingerprint }
apply_carve(&mut store, plan)                              -> CarveCommit   // 内部 store.apply(plan.edit)
revert_carve(&mut store, &commit)                          -> CarveRevert   // 内部 store.revert(&commit.edit)
```

`CarvePlan::invalidation()` 直接把 `HeightEditPlan::invalidation()` 转出来（五视图：tiles / bricks /
seams / collision_tiles / nav_tiles），`CarvePlan::edit()` 暴露底层计划，`into_edit()` 用于只关心
几何的调用方。因此「预演 → 预算 → 单点提交 → 逐位撤销」的性质**不是重新证明的，是继承的**：
`apply` 照抄 `plan.after()` 不重算、基态变了 `StalePlan`、提交被覆盖 `StaleCommit`、撤销用精确
前像 `before()`。`a_carve_commits_and_reverts_exactly` 断言撤销后每个受影响 tile 的 snapshots
逐位等于提交前。

**为什么必须扩 `heightfield_edit` 而不是另写一套**：刷子入口的写集是一个**矩形窗口**（一个刷子
落在一个 tile 上就是一个 bbox），而河道的写集是**任意格点集合**（一条窄河道在一个 tile 上可能是
几段互不相连的格点）。若在 `river_carve` 里自己写 store，就必须重新实现量化快照复用、
`snapshot_changed` 判定、`undo_bytes` 记账、`revertible` 准入门槛、五视图失效与 brick 一层膨胀
——六份会漂移的逻辑，而漂移的表现是「刷子能撤销、河道不能」这类最难查的不一致。

最小增量（`src/heightfield_edit.rs`，+346 行）：

```text
pub struct HeightEditSampleWrite { tile: TileKey, index: [u32; 2], height_mm: i64 }
    // Clone + Copy + Debug + Eq + PartialEq（刻意不 derive Ord：要求的批内序是 (tile, z, x)，与字段序不同）

HeightfieldEditStore::prepare_sample_writes(&self, writes: &[HeightEditSampleWrite], limits: HeightEditLimits)
    -> Result<HeightEditPlan, HeightEditError>
```

- 批内序**必须是严格的 `(tile, z, x)` 递增**（不是字典序、不是 `(x, z)`）：这样每个 tile 的写集是
  一段连续切片，逐 tile 用一个前向游标归并即可，不需要哈希或排序。乱序 → `UnsortedWrites { at }`；
  空集 → `EmptyWriteSet`；`index >= samples_per_edge` → `WriteIndexOutOfRange`。
- 每个 tile 的 `HeightEditSampleWindow` 取写点 bbox（统计口径与刷子一致），因此
  `written_samples` 仍是「窗口采样数」而 `changed_samples` 是「真的变了的采样数」——两者在批量写回
  里差别很大（一个 tile 上两个相距很远的河道点会把 bbox 撑开），文档与测试都写明这一点。
- 顺序与校验不变：**先**校验全部写点（不动 store）→ **再**算 work/bytes/undo → **再**逐 tile
  staging（捕获精确前像、复用未变的量化快照）→ **然后** `SampleLimit` → 最后算失效与 stats。
  任何一步失败，store 一个字节都没动。
- 内部把「逐 tile staging」抽成一个共享的私有函数 `plan_tile(tile, window, source)`，
  `source` 是 `HeightEditTileSource::{Brush(&brush), Writes(&[..])}`。刷子路径的求值顺序、夹取、
  计数、量化比较**逐行没动**（既有 16 项刷子测试逐项不改仍然通过，这就是证据）；写回路径直接取
  调用方给的后像。新增 `UnstagedWrites { remaining }` 表示「游标没走完」的内部不一致——它不该
  发生，但发生了必须报错而不是静默少写。
- `[lints] workspace = true` 未改；新代码零 `unsafe`/`panic!`/`unwrap`/`expect`/`todo!`/`println!`。

## §2 确定性

- **全整数**：位置与高程 `i64`、delta `i32`、权重 Q16 `i64`、分摊 `i128`、距离 `i128`。没有 `f32`/`f64`，
  所以「同一批样本两次写回逐位相同」不依赖平台浮点。
- **顺序无关**：样本与 cap 都先按 `position_mm` 归并（`BTreeMap`），write 批按 `(tile, z, x)` 排序
  后交给 store。`BTreeMap` 的迭代序是全序，因此中间容器本身不引入不确定性。
- **指纹**：`CarvePlan::fingerprint()` 是 FNV-1a over（版本号 + `bounds` 标签 + 全部计数 +
  全部毫米账 + 排序后的写批）。同一请求两次预演指纹相等；改一个毫米量、改一个策略、改一个写点
  都会变。
- **两遍一致**：`sample_order_does_not_change_the_result` 与
  `a_carve_commits_and_reverts_exactly`（撤销后重新预演得到同一指纹）覆盖。

## §3 失效传播：五视图 + 谁重建

写回后的失效报告直接来自 `HeightEditPlan::invalidation()`（复用，不重算）：

| 视图 | 内容 | 谁负责重建 |
|---|---|---|
| `tiles()` | 被写到的 tile | 该 tile 的 mesher（`bake::HeightfieldMesh::update` / DC 提取器） |
| `bricks()` | tile 上的脏 brick（一层膨胀） | 增量 DC（`dc_incremental`），只重建这些 brick |
| `seams()` | 被触及的 tile 边（含 `shared_samples`、`neighbor_in_store`） | `face_seam`（`weld_face_seam`/`bridge_face_seam`） |
| `collision_tiles()` | 碰撞表征脏的 tile | `terrain_collision_lod`（`build_collision_lod`） |
| `nav_tiles()` | 导航脏的 tile | `nav`（`NavRuntime::invalidate` + `rebuild`） |

- **接缝两侧都标脏**：`axis_owners` 对边界样本返回两个 owner，因此写集会同时包含 `(tile, 0)` 与
  `(tile-1, side)`，两个 tile 都进 `tiles()`，`seams()` 也自然带上这条边。
  `a_border_sample_updates_both_owners` 的实测：一个落在 `x = 4000 mm`（共享列）的 +300 mm 样本
  `written_samples == 1`（一个格点）但 `changed_samples == 2`（两侧各一次写）、`tiles == 2`、
  `collision_tiles == nav_tiles == 2`。两侧的高程由同一次计算给出，所以**不会分叉**——如果 store
  里两侧已经不一致（外部改过一侧），`read_height` 直接 `BorderSampleMismatch
  { position_mm, previous_mm, height_mm }` 拒绝（`a_carve_refuses_disagreeing_owners`：
  `{position_mm: [4000, 2000], previous_mm: 1300, height_mm: 800}`）。
- **face 角点**：`index == 2^level` 在 x 与 z 上都成立时归最后一个 tile（`axis_owners` 返回
  `[(side-1, side)]`），因为角点在 face 上只有一个 owner（`y` 方向没有「下一个 face」）。
- 本模块**只回答谁脏了**，不重建任何东西：重建是有 LOD/预算/线程上下文的决定，塞进写回会让
  一次提交变成一次帧内重建。

## §4 fail-closed 预算（四维 + 分类）

`CarveLimits::new(max_samples, max_grid_points, max_work_units, max_bytes)`，四维都在**第一次分配之前**
比较，差一即拒：

| 维度 | 计数口径 | 超限错误 |
|---|---|---|
| 样本数 | `request.samples.len()` | `SampleLimit { samples, limit }` |
| 格点数 | 新出现的分摊角点 + 新出现的 cap 点 | `GridLimit { points, limit }` |
| work | 见下 | `WorkLimit { work_units, limit }` |
| 字节 | 见下 | `ByteLimit { bytes, limit }` |

计价（`work` / `bytes` 都是真实记账量，不是估算）：

```text
起点            work += samples.len()          bytes += samples.len() * 40
每个合并样本    work += 4                      bytes += 160
每个新格点      work += 1（charge_grid_point）
每个站位        work += steps；work += candidates；work += 1；bytes += candidates * 24
写集            work += 1 / 每个合并索引      bytes += owners.len * 40 / 每个改动样本
```

`a_carve_refuses_each_budget_dimension` 逐个钉住边界值：`SampleLimit { samples: 2, limit: 1 }`、
`GridLimit { points: 2, limit: 1 }`、`WorkLimit { work_units: 5, limit: 4 }`、
`ByteLimit { bytes: 200, limit: 160 }`（两个样本、各落在一个既有格点上：`2*40 + 2*... ` 的实测值）。
被拒时 store 逐位未动（预演只拿 `&store`，这由签名保证）。

**越界样本不静默丢**：`Reject` 是默认且显式（`OutsideLattice` 带位置），`Clip` 必须显式选择，
并且 `dropped_mm` + `out_of_lattice_samples` 把「丢了多少毫米、涉及几个样本」写进账本。
`an_out_of_lattice_sample_is_refused_or_clipped`：`[16500, 500]` +800 mm（`face_extent = 16000`）
在 `Reject` 下是 `OutsideLattice { position_mm: [16500, 500] }`；`Clip` 下
`requested 800 = splatted 400 + dropped 400`，`out_of_lattice_samples == 1`，界内的
`(16, 0)`/`(16, 1)` 各 +200。

## §5 证据（真实执行）

### 5.1 单元测试：19 项，每项钉一条子句

| 测试 | 钉住的不变量 |
|---|---|
| `a_sample_on_a_lattice_point_moves_only_that_point` | 落在格点上的样本只改一格；`cell_area_mm2() == 1_000_000` |
| `a_sample_between_lattice_points_is_split_by_area` | `[1500, 2500]` +1000 → 四角各 +250 |
| `an_awkward_fraction_conserves_every_millimetre` | `[1234, 567]` +999 → `splatted_mm == 999`、余数 0 |
| `repeated_positions_merge_before_splatting` | +300 与 −100 合并成 200，只分摊一次 |
| `sample_order_does_not_change_the_result` | 逆序输入 → 同指纹、同计划、同存储指纹 |
| `a_border_sample_updates_both_owners` | 共享列样本写两侧；`tiles/collision/nav` 各 2；`seams` 非空 |
| `a_face_corner_sample_uses_the_last_tile` | `[16000, 16000]` 归 `tile(3,3)`，基态 4800 |
| `a_reach_cuts_the_channel_to_the_upstream_bed` | 17 站位；`x = 1..8` 河床全 200；单调不升；岸不动 |
| `a_reach_follows_its_declared_direction` | 反向折线 → 0 次下切、空计划、指纹不变 |
| `two_reaches_combine_in_any_order` | 两条 reach 任意顺序同结果；`-3600` 是 min 不是和 |
| `a_carve_commits_and_reverts_exactly` | 提交 +1 版；撤销逐位回前像，且重算同指纹 |
| `an_empty_batch_commits_nothing` | 空请求 → `ledger == default()`、`cell_area_mm2() == 0`、版本不动 |
| `an_out_of_lattice_sample_is_refused_or_clipped` | `Reject` 带位置拒绝；`Clip` 记账 800 = 400 + 400 |
| `a_carve_refuses_each_budget_dimension` | 四维各差一即拒，错误值精确 |
| `a_carve_refuses_a_sample_with_the_wrong_sign` | `SampleSign { 5 }`、`SampleSign { -5 }`、`EmptySample` |
| `a_carve_refuses_an_unusable_reach` | 1 点 / 宽 0 / 零长度 → `InvalidReach` |
| `a_carve_refuses_a_missing_owner_tile` | 未加载 owner → `MissingTile { tile(2,2) }` |
| `a_carve_refuses_disagreeing_owners` | 两侧不一致 → `BorderSampleMismatch { .., 1300, 800 }` |
| `a_stale_carve_plan_is_refused` | 二次提交 `StalePlan{0,1}`、二次撤销 `StaleCommit{1,2}` |

另有 `heightfield_writes_tests.rs` 13 项钉住扩展入口本身（批内序、空集、越界索引、窗口 bbox、
`clamped_mm_total` 的符号、未变快照复用、撤销逐位、与刷子入口在同一基态上等价）。

### 5.2 真实输出

```text
$ cargo test -p prism_world_terrain --features mesh --offline
running 478 tests
test result: ok. 478 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 17.36s
   Running text/integration/heightfield_edit_integration.rs   2 passed
   Running text/integration/nav_integration_tests.rs          6 passed
   Running text/integration/terrain_collision_dc_integration.rs   3 passed
   Running text/integration/terrain_collision_lod_integration.rs  6 passed
   Doc-tests prism_world_terrain                              0 passed

$ cargo test -p prism_world_terrain --offline          # 无 feature
running 474 tests
test result: ok. 474 passed; 0 failed
```

切片前实测 **446（lib）+ 15（既有集成）= 461**，切片后 **478 + 17 = 495**，即 **lib +32**（13 写回 + 19 河道），
既有 446 项逐项不变（未改任何既有测试断言）。无 feature 下 474/478 之差仍是 4 个 `mesh` 门控用例。

### 5.3 规范检查

```text
$ cargo fmt -p prism_world_terrain -- --check          # FMT_OK
$ cargo clippy -p prism_world_terrain --features mesh --offline
```

`src/river_carve.rs`、`src/heightfield_edit.rs`、两个新测试文件 **0 条告警**；crate 级仍有 6 条既有告警
（`dual_contouring.rs` 4、`planet_publication.rs` 3 处），在本写集之外未改。`src/` 内零内联 `mod tests`、
零 `#[test]`；新测试全部走 `text/unit/` + `#[path]` 挂载；新代码零 `unsafe`/`panic!`/`unwrap`/`expect`。

## §6 未完成边界

1. **runtime 适配层未接**：`CarveSample`/`CarveReach` 由调用方填。把 `prism_world_sim` 的侵蚀输出
   翻译成这两个结构体（尤其是「每格 eroded/deposited」到「样本位置」的换算：格心？格点？面积加权？）
   属于未来的适配层，且它的换算规则会直接决定守恒口径，不能在本层猜。
2. **跨 face 未做**：一条 reach 越过 cube face 边界时越界部分按 `bounds` 处理（`Reject`/`Clip`），
   不做重投影。跨 face 的河道要在球面上重采样，语义上不是「一条折线」，需要单独设计。
3. **河网拓扑未建模**：本模块只吃「若干条有向 reach」，不做汇流点判定、不做支流级别（Strahler）、
   不做流量加权。两条 reach 在同一格点汇合时取 `min`（更深的那个赢），这不是水力学结论，只是
   「水往低处流」的必要条件。
4. **侵蚀物理不在本层**：不实现侵蚀/搬运/沉积的演化方程，只接收结果。
5. **重建未接线**：失效五视图给出「谁脏了」，但没有触发重建、没有测过重建耗时、没有跨 LOD 的
   一致性与 morph 处理（若写回发生在 morph 窗口内，`terrain_collision_switch` 的 bound 需要调用方
   重新测量）。
6. **撤销栈未管理**：`apply_carve` 返回 `CarveCommit`，撤销栈（深度、合并、跨命令撤销）留给调用方。
7. **单调只沿 reach 链**：不是全局最短路/水面向量场；滩地、辫状河道、回水区都不在覆盖范围内。

## §7 决策记录

- **复用 `heightfield_edit` 的事务，只在它的写入口做最小增量**（而不是在 `river_carve` 里自建
  store）：精确前像、量化快照复用、`undo_bytes`、五视图失效、brick 膨胀、`StalePlan/StaleCommit`
  这六件事已经写在别处并且有测试，复制一份必然漂移。代价是必须给 store 补一个「按格点集合批量
  写」的入口（`prepare_sample_writes`），并接受它的窗口统计口径（bbox）与刷子一致。
- **分摊用望远镜差分，不用四舍五入**：`round(delta·w/W²)` 会引入 ±2 mm 的漂移，且误差随样本数
  累积；望远镜差分让 `Σ = delta` 成为恒等式，代价是单个角点的份额可能与解析面积比差 1 mm——但
  我们保证的是**总量**，而总量才是体积守恒的语义。
- **越界默认拒绝、裁剪必须显式且记账**：静默裁剪会让「河道到边界断掉」看起来像仿真没算，
  而且丢掉的体积无人知晓。`Clip` 是一种**可审计的妥协**：`dropped_mm` 让它进入账本。
- **河床取轴向采样，不取走廊最小**：见 §1.3 第 3 点。走廊最小会让河岸拖动河床，产生「河床贴着
  岸走」的错误剖面。
- **只降不升**：为了单调而填高下游会与侵蚀语义（水只搬走物质）矛盾，也会让 `applied_mm` 的正负
  无法解释。需要「填平反坡」是另一个模块的事。
- **多 reach 用 `min` 合并**：与顺序无关、可交换、可结合，且不需要知道哪条 reach 更「主」。
  相加会让汇流处深度翻倍（两条河重叠一次就深一倍），明显错误。
- **边界样本写两侧而不是「归一个 tile + 事后 weld」**：事后 weld 需要一次额外的接缝遍历，且
  「哪一侧是权威」没有答案；写两侧是一次计算、两个写点，天然相等。
- **`HeightEditSampleWrite` 不 derive `Ord`**：要求的批内序是 `(tile, z, x)`，而字段序是
  `(tile, index=[x, z], height)`，derive 出来的序会误导调用方（并且 `x`/`z` 反了照样能编译）。
  显式排序键在文档与校验里写死。

## §8 多维质量评估（`docs/CODE_RULES.md` §12 八维）

| 维度 | 现状 | 依据 |
|---|---|---|
| 性能 | **满足** | 预演零分配以外只有 `BTreeMap`/`Vec` 的 `try_reserve_exact` 一次性分配；无锁、无浮点、无 `panic`。合并与写集都是「一趟归并」，复杂度 `O(n log n + g + w)`（`n` 样本、`g` 格点、`w` 写点）。热路径（`split_axis`/`allocate_share`）是纯整数算术。真实耗时未测（§6），但 work 计数是真实操作数，可作为回归基线。 |
| 效果 | **满足** | 分摊守恒是恒等式（余数 0 有测试）；河道单调由前缀最小构造性保证（`x = 1..8` 全 200 有测试）；边界样本两侧逐位相等；顺序无关、两遍逐位相同。**没有**做与仿真侧物理的比对（§6.1）。 |
| 易用性 | **部分满足** | `CarveRequest::new` + `roomy()` 之外没有默认预算（预算必须显式给，这是 fail-closed 的代价）；三条入口函数一问一答（预演/提交/撤销）；`CarvePlan` 直接转出 `HeightEditPlan` 与五视图，调用方不需要了解内部阶段。缺 doctest（`no_std` crate 无 doctest 传统），用 19 项测试代替。 |
| 易维护性 | **满足** | `no_std + alloc`，单文件单职责；事务逻辑**没有复制**（复用 `heightfield_edit`）；账本把三种改变来源拆开，任何一项被吃掉都会让余数非零；注释写 why（为什么取轴向采样、为什么不 derive `Ord`、为什么望远镜差分）。 |
| 易拓展性 | **满足** | 输入是纯数据结构，新增「搬运」「沉积掩码」等来源只需加字段/变体，不动事务；`CarveBounds` 是策略枚举，扩展点明确；`HeightEditSampleWrite` 是无状态入口，未来的 runtime 适配层可以直接用它（不必经过河道语义）。无 ABI 变更，无新 feature。 |
| 易迭代性 | **满足** | 无 feature 门控；version 文档按切片追加；设计文档给出「谁重建」表与未完成边界，下一刀（适配层/跨 face）可以只改一侧。 |
| 健壮性 | **满足** | 全部 `Result`，零静默丢弃（越界必须 `Reject` 或记账后 `Clip`）；四维预算分配前 fail-closed 且差一即拒；`BorderSampleMismatch`/`MissingTile` 显式拒绝不一致的基态；`StalePlan`/`StaleCommit` 继承自事务；19 + 13 项确定性测试。 |
| 安全 | **满足** | `#![forbid(unsafe_code)]`（crate 级），零 `unsafe`；输入全校验（符号、零、reach 形状、索引范围、坐标溢出走 `checked_*` → `CoordinateOverflow`/`SizeOverflow`）；无新增依赖（所以没有供应链增量）；分配走 `try_reserve_exact` → `AllocationFailed`，OOM 不 abort。 |

### 8.1 关键取舍

- **偏向「健壮性 / 效果」、牺牲「易用性」**：预算必须显式给、越界默认拒绝、reach 反向直接 0 次
  下切——都在逼调用方把语义写清楚。可接受的理由是：这是**几何写回**，一次静默的错误下切会污染
  存档与碰撞/导航，事后无法从结果反推原因；而多写两行预算参数的代价是一次性的。
- **偏向「易维护性」、牺牲一点「性能」**：`BTreeMap` 的 `O(log n)` 插入比排序 `Vec` 略慢，但换来
  「先合并再分摊」这一条不会写错的顺序无关性，且样本量（一次侵蚀批）远小于格点量。
- **不做「为了单调而填高」**：牺牲了「完全消除反坡」的强度（只保证下游不高于上游，不保证上游
  被填到下游），换取与侵蚀语义（只搬走物质）一致。真正的反坡治理需要沉积模型，属 §6.3。

### 8.2 已知未覆盖项

见 §6：runtime 适配层、跨 face、河网拓扑、侵蚀物理、重建接线与跨 LOD morph、撤销栈、全局水面。
它们的共同点是**都需要调用方的语境**（仿真口径、球面重采样、帧预算、撤销命令边界），塞进本模块
会让「一个纯几何写回」变成「半个运行时」。

## §9 跨 face reach 重投影与汇流级别（v2 追加）

> 本节追加于 §1–§8 之后，**不改写历史条目**：§6.2「跨 face 未做」与 §6.3「不做支流级别」记录的是 v1 的
> 边界，自 `RIVER_CARVE_VERSION = 2` 起由本节取代。其余未完成项（runtime 适配层、侵蚀物理、重建接线、
> 撤销栈、全局水面）仍然成立。

### 9.1 只复用 `face_seam` 这一套映射

- 沿棱坐标一律走 `face_seam` 的 30 位定点：`FaceEdge::new(face, edge)` → `face_seam_neighbor` →
  `map_lattice`（内部是 `from_lattice` → `map_param` → `to_lattice`）。方向位由 `map_param` 的
  `reversed` 处理，本层不写第二张表、不做第二种取整。
- 哪条棱是共享棱由 `face_seam_neighbor` 决定（24 条有向棱、对合）；本层只负责「按 `TileEdge::ALL` 的
  固定序找第一条使两面相邻的棱」，答案唯一故可复现。
- 非邻接面（含正对的两面）没有共享棱，返回 `CarveError::CrossFaceNotAdjacent{from, to}`，**不**退化成
  「最近的棱」。
- 反向配对自检：`back.face() != target || back.edge() != edge.edge()` 时同样拒绝。它挡的是「映射表被
  改坏而恰好还能算出数」这一类静默错位。

### 9.2 两个坐标都要带：沿棱 + 到棱的格距

- 沿棱：`p[src_axis]` 经 30 位定点映射到邻居面。`from_lattice`/`to_lattice` 不取整（要求
  `raw % step == 0`），故格点到格点精确；落不进对侧格点才 `ParamNotRepresentable`。
- 跨棱：到共享棱的格距。两面关于棱所在平面互为镜像，**距离不变、侧位翻转**：
  `across = |p[perp] - const_src|`，目标侧 `const_dst == 0 ? across : segments - across`
  （`const_*` 是 `FaceEdge::constant_index`）。
- 两个坐标都保留 ⇒ 映射是格点上的双射，`A→B→A` 逐位恒等。备选实现「只保留沿棱坐标」会把所有不在棱上
  的点折到棱上、往返不恒等——这条被 `a_seam_projection_round_trips_every_lattice_point` 排除。

### 9.3 一条 reach 仍是一条河

- 每个点无论作者标的是本面还是邻面都重投影到 store 的面上，整条折线产出**一条** `CarveReach`，中途
  不切开：`FACE→NEIGHBOR→FACE` 是一条连续河道，而不是「两段 + 一段丢掉」。
- 连续重复格点去重（只碰一下棱的 reach 恰好结束在棱上，不多出零长度尾巴）；投影后退化为单点则跳过
  （没有方向，不产生下切）。
- 语义边界：邻面深处（离棱 `d` 格）会镜射到本面同样 `d` 格处。这是镜像对称的直接后果，不是插值；
  要「沿球面越走越远」需要球面弧长，属 §9.7。

### 9.4 汇流级别：整数、越大越深、扣在前缀最小之后

- `CarveReach::with_order(u32)` / `CarveFaceReach::with_order(u32)`，`order = 0` 是源头。
- 深度 `order_depth_mm(order) = min(order, CARVE_ORDER_MAX) * CARVE_ORDER_DEPTH_MM`，
  `CARVE_ORDER_DEPTH_MM = 250`、`CARVE_ORDER_MAX = 8`。饱和是刻意的：outlet 编号再大也不会无限加深。
- 扣减位置在 `channel_caps`：**先**取前缀最小 `prefix_min`，**再** `cap.checked_sub(order_depth)`。
  三条理由：① 非增序列减同一常数仍非增 ⇒ 下游 cap 不高于上游；② `min` 与常量平移可交换 ⇒ 多 reach
  顺序无关；③ 若在每个站位都从「当前 cap」再减一次，深度会按站位线性叠加，把河床压成与设计无关的斜坡。
- 只作用于走廊内样本，河岸逐位不动（测试断言 `(9,1)`、`(1,2)` 等于基态）。
- 与既有 `min` 合并一致：更深级别与更浅的重叠，取更深的那条。

### 9.5 新的一维预算，仍 fail-closed

- `CarveLimits::max_cross_face_points` 由 `CarveLimits::new` 置 **0**（默认拒绝任何面标签 reach，
  opt-in），用 `with_cross_face_points(n)` 显式放开。
- 检查在**任何重投影之前**：先把所有面标签 reach 的点数 `checked_add` 求和，超限即
  `CrossFaceLimit{points, limit}`——此时还没映射、没合并、没扫描，store 逐位不变。
- 准入后逐 reach 计 `charge_work(len)` 与 `charge_bytes(len * 32)`（与既有 work/byte 同一本账）。
- 另外两处拒绝：`face_side > FACE_SEAM_PARAM_ONE`（30 位装不下该 LOD 的格点）→
  `SeamLodOutOfRange{segments}`；单个索引越面边 → `Seam(ParamNotRepresentable)`。

### 9.6 验证证据（无容差）

要点：4 条棱 × 17 × 17 = 1156 点往返恒等；逐点「到棱等距」+ 距离带点数两侧相等 + 沿棱索引是置换
（不是折叠）；跨面 reach 与同面等价 reach 的账本除两个新字段外逐字段相等、提交后 16 个 tile 的 `i16`
样本全等；order `0/1/2/8/15` 河床 `200/−50/−300/−1800/−1800`；`monotone_mm == applied_mm == −5850`；
预算 limit 0/1 各拒一次且 `{points, limit}` 精确、指纹与 `revision` 不变；两遍 `fingerprint()`/
`ledger()`/全 store 逐位相同。完整数字见 `docs/version/v0.1.0.md` 的「`river_carve` v2」段与 §5。

### 9.7 已知边界（本切片的诚实边界）

1. 只支持**同 level、同间距**的邻面（`CarveFaceReach` 的索引与 store 的 `segments` 同一口径）。
   `map_lattice` 本身已带 `source_segments`/`neighbor_segments`，支持跨 LOD 只差「`CarveGeometry` 持有
   两面各自的 lattice」，接入点属下一刀。
2. 跨棱方向是镜像而非球面弧长（见 9.3）。真正的球面重采样需要球面几何，不在本层。
3. 只支持一跳相邻面。`FACE→NEIGHBOR→OTHER`（OTHER 与本面不邻）在 OTHER 那个点被拒绝，不做链式投影。
4. 级别只缩放深度，不改宽度、流量、弯曲度；汇流点判定与 Strahler 编号仍由调用方给，本层只吃整数。
5. `RIVER_CARVE_VERSION` 1 → 2 仅因为 `CarveLedger` 多了两个字段（指纹覆盖它们）；`face_seam.rs`
   **零改动**（只读复用），它既有的 20 项测试逐项未变。
