# 地形高程编辑（`heightfield_edit`）

> 状态：已落地（`pkg/prism_world_terrain/src/heightfield_edit.rs` 2 711 行，无 feature 门控）。
> 上游：`tile::TileKey`（`neighbor_with_edge`）、`bake::HeightfieldTile`（`from_encoded_samples`）、
> `representation::HeightfieldSpec`、`face_seam::{FaceEdge, face_seam_neighbor}`。
> 下游：编辑器刷子工具、地形雕刻、程序化地质生成、增量 mesh 重建（`bake::HeightfieldMesh::update`）。

## §0 真实缺口

世界系统此前能**烘焙**高程（`bake`）、能**查询**高程（`surface_query`）、能**审计**一致性
（`terrain_lod_audit`），但没有任何一层回答「用户用刷子改了一块地形之后会发生什么」。缺口的四个
具体形态：

1. **编辑没有事务边界**：改一格高程要么当场写进 `HeightfieldTile`（没有「先看看会改多少」的
   形态），要么在编辑器里另写一份影子状态、提交时对账。前者让「拖拽预览」无法实现（每拖一格
   就是一次发布），后者让预览与提交是两套代码，必然漂移。
2. **撤销没有精确前像**：常见做法是记「差值」或「操作序列」再重放，浮点/量化一来就还原不到
   原位；`Smooth` 与 `Flatten` 更是不可逆（前者依赖邻居、后者依赖当时的基态）。
3. **增量重建没有闭包**：`dc_incremental` 已经证明「脏 brick → 一层膨胀 → 逐位等价」，但高度场
   侧的闭包**不一样**（高度场的法线只多读一格 halo，不像 DC 的 quad 要读进 +1 brick），照抄
   DC 的膨胀会多算一层、且没人能说清「结果是否与从零重建相同」。
4. **失效传播是隐式的**：跨 tile 边界的刷子会改到共享采样点，接缝（`face_seam`）、碰撞
   （`terrain_collision_lod`）、导航（`nav`）都会悄悄用旧数据。没有一层显式说出「谁脏了、谁负责
   重建」。

本模块把四件事收口成「可预演 → 可提交 → 可撤销」的事务，并刻意**不**做「编辑器的事」：不做
UI、不做撤销栈管理、不做多 LOD 变形（见 §6）。

## §1 契约

### 1.1 坐标、格点与合法范围

- 一把刷子只在**一个 cube face、一个 LOD level** 内生效：`HeightEditLattice { face, level,
  spacing_mm, origin_mm, height_range_mm }`。理由写在 `heightfield_surface` 模块头：`TileKey`
  不含 XZ 位置，平面嵌入必须由调用方给出；跨 face 的刷子需要重投影，语义上不是「一个圆盘」。
  跨 face 的**编辑**被显式拒绝（`lattice.validate_tile` → `TileFaceMismatch`），跨 face 的
  **接缝失效**则照常上报（§3.3）。
- 格点数恒为 `(2^level + 1)^2`、索引 `z * side + x`、`lod == tile.level()`——与 `bake` 的硬约束
  逐项一致（`samples_per_edge()` / `index_of`）。`side_len = 1 << level`，`tile_extent_mm =
  side * spacing`，`face_extent_mm = side * side * spacing`。
- `spacing_mm > 0`、`level <= MAX_TILE_LEVEL (30)`、`min_height_mm <= max_height_mm` 在 `new` 里
  就拒绝（`InvalidSpacing` / `InvalidLevel` / `InvalidHeightRange`）。
- 每个采样点的世界位置由 `sample_position_mm(tile, [x, z])` 给出（整数毫米，i128 中间量 + 
  `checked_*`）。**共享边界采样点**（相邻 tile 的 x==side / x==0 那一行）在两个 tile 里是同一个
  点，编辑必须同时写两侧（§2.2）。

### 1.2 刷子：形状 × 操作，全整数

- 形状 `HeightEditShape`：`Disc { center_mm, radius_mm, falloff }` 与 `Rect { min_mm, max_mm }`
  （闭区间、满权重）。半径 0 拒绝（`InvalidBrush`）。
- 衰减 `HeightEditFalloff` 三条曲线全在 Q16 整数域求值（`HEIGHT_EDIT_WEIGHT_ONE = 1 << 16`）：
  `Binary` 含边（`d <= r` 满权重）、`Linear = (r - d) * ONE / r` 截断、`Smooth` 再加
  `t²(3 - 2t)`（`t` 亦为 Q16）。两条 ramp 在 `d >= r` 处**恰好为 0**，所以斜坡圆盘最外圈不改。
  距离用 `isqrt_u128(dx² + dz²)`（逐位整数开方，零浮点），因此同一刷子在所有目标上权重逐位相同。
- 操作 `HeightEditOp`：`Raise { delta_mm }` / `Lower { delta_mm }` / `Smooth { strength_q16 }` /
  `Flatten { target_mm }` / `SetHeight { height_mm }`。全部走 `blend_mm(from, to, w)`：
  `w == 0` 返回 `from`、`w >= ONE` 返回 `to`、否则 `from + round_div((to - from) * w, ONE)`
  （四舍五入远离零）。`SetHeight` **忽略衰减**、逐格写 `height_mm`——这是它与 `Flatten` 的唯一
  区别，也是「刷子压平」与「刷子设定高度」两种工具语义的分界。
- `Smooth` 的邻居平均读**全局 lattice**（`lattice_height`），不是 tile 本地网格：跨 tile 边界的
  两侧读同一个 3×3 邻域，否则接缝处会出现「各自平滑一半」的台阶。`needs_neighbourhood()` /
  `strength_q16()` 把这件事实暴露给预算方（多读 8 格要计 work）。

### 1.3 裁剪与「如实报告」

两处裁剪，都是**先夹后报**，绝不静默：

| 裁剪 | 入口 | 报告字段 |
| --- | --- | --- |
| 刷子出 face 边界 | `clipped_footprint` | `HeightEditPlan::requested_footprint()` / `clipped_footprint()` / `was_clipped()` |
| 高程出 `height_range_mm` | `clamp_height` | 每 tile `clamped_samples()` / `clamped_mm_total(): i128`；全事务 `stats.clamped_samples` / `stats.clamped_mm_total` |

`clamped_mm_total` 是**带符号**的「被夹掉的毫米数之和」（`edited - clamped`），所以「加高被上限
吃掉 9 000 mm」与「降低被下限吃掉 9 000 mm」在上报里是可区分的。`clamped_samples` 只统计**真的
被动过**的格子；被夹后恰好等于原值的格子不计入（避免「刷了但没变」污染统计）。

### 1.4 预演只读：`&` 就够

```rust
pub fn prepare(&self, brush: &HeightEditBrush, limits: HeightEditLimits)
    -> Result<HeightEditPlan, HeightEditError>;      // 只有 &self
pub fn apply(&mut self, plan: HeightEditPlan) -> Result<HeightEditCommit, HeightEditError>;
pub fn revert(&mut self, commit: &HeightEditCommit) -> Result<HeightEditRevert, HeightEditError>;
pub fn affected_tiles(&self, brush: &HeightEditBrush, max_tiles: usize)
    -> Result<Vec<TileKey>, HeightEditError>;         // 只问「哪些 tile 会脏」，不建计划
```

- `prepare` 的签名只有 `&self`——这一点由测试 `preview_only(&HeightEditStore)` 用编译期事实
  固定：预览函数只接收不可变引用，**物理上不可能改状态**。
- 计划里带 `before`/`after` 两份窗口高程与 `base_revision`。`apply` 依次校验 `lattice`
  （`LatticeMismatch`）、`base_revision`（`StalePlan`）、**当前窗口是否仍等于 `before`**
  （`StalePreimage { tile }`，逐格比对），然后**照抄计划里的 `after`**——提交不重新求值，所以
  「预演看到的」与「提交写入的」逐位一致（§5.1 有断言）。
- 同一计划只能提交一次：`StalePlan { expected: plan.base_revision(), actual: self.revision }`。
  重放旧计划不会二次叠加，也不会静默改成「基于新基态」。

### 1.5 撤销：精确前像，不是差值

- `HeightEditPlan::undo_bytes()` = `written_samples * size_of::<i64>() + tiles * 32`（前像网格 +
  逐 tile 元数据）。`is_revertible()` = `undo_bytes <= undo_budget_bytes`
  （`HEIGHT_EDIT_DEFAULT_UNDO_BYTES = 64 MiB`，`set_undo_budget` 可调）。
  于是**预演阶段就能回答**「这次编辑可撤销吗」，而 `apply` 把答案当作**第五维准入门槛**：
  不可撤销的计划在写第一个字节之前就被 `NotRevertible { undo_bytes, budget_bytes }` 拒绝
  （测试 `non_revertible_plan_is_refused_before_writing` 断言 store 指纹与 `revision` 都没动）。
  想做「大笔刷、不要撤销」的调用方必须**显式**调大 `set_undo_budget`，而不是让本模块悄悄
  放弃精确前像。
- 前像是 `Vec<i64>` 毫米网格（`HeightEditTilePlan::before()`），`revert` 用
  `insert_heights(tile, before)` 重写：量化规则与 `bake` 同一条（§2.3），所以 `i16` 样本逐位还原。
- `revert` 先校验 `commit.revision() == self.revision`（`StaleCommit`），再逐 tile 比对**当前**
  高程是否仍等于该次提交的 `after`（`StalePreimage { tile }`）——外部改过基态就拒绝，不会把
  「别人的编辑」一起擦掉。`apply`/`revert` 共用同一个 `verify_window`，所以两条路径的过期语义
  是同一份代码。

## §2 确定性

### 2.1 全整数

所有几何、权重、混合、量化都是整数运算：距离用 `isqrt_u128`，权重 Q16，混合用
`round_div`（远离零），量化用 `bake` 的同一条规则
（`if height < 0 { (h - scale/2)/scale } else { (h + scale/2)/scale }`）。没有任何
`f32`/`f64`，所以不存在「x86 与 aarch64 差一位」的问题——这不是靠容差兜的，是结构上不可能。

### 2.2 顺序无关与共享边界

- `tile_windows` 在**全局采样索引**上算区间：`first = ceil_div(low, spacing)`、
  `last = div_floor(high, spacing)`、`low_tile = first / side`、`high_tile = last / side`；
  当 `first > 0 && first % side == 0` 时 `low_tile -= 1`——落在 tile 边界上的采样点同时属于两个
  tile，必须两边都写。这个 −1 是「共享采样点在两块 tile 里是同一个点」这条契约的唯一实现点，
  测试 `shared_border_samples_agree_across_tiles` 逐位比对两侧副本。
- 上界用 `face_samples = side * side` 夹（不是 `side`）。早期实现用 `side` 夹，于是所有超过
  第一条 tile 列的刷子都被静默压到索引 `side`——这正是本切片要求「不许静默截断」的反面教材，
  现在有专门测试（`wide_strokes_reach_the_whole_face`）。
- `HeightEditBrickLayout::plan(&dirty)` 内部 `sort_unstable` + `dedup` + 膨胀后再 `sort_unstable`，
  所以「脏 brick 表的输入顺序」不影响输出；tile 表用 `BTreeMap`，迭代顺序恒为 `TileKey` 的
  `Ord`（face, level, x, y）。

### 2.3 与 `bake` 逐位相同的量化

`quantize_height(h, scale)` 与 `bake::sample_region` 的取整规则、边界判定相同，`i16` 越界
`HeightOutOfRange`（不夹、不回绕）。`adopt(&HeightfieldTile)` 走 `dequantize`（`sample * scale`，
精确），再量化回去得到同一个 `i16`——所以「接管一张已烘焙 tile」是逐位保真的，测试
`adopt_round_trips_the_payload` 钉住。

## §3 增量重建与失效传播

### 3.1 高度场的 brick 闭包（与 DC 的差别）

模块头给出了推导：

```
mesh(B) = f( samples in W(B) ∪ H(B) )        W = 本 brick 的格点，H = 一圈一格 halo
```

- 位置/三角形只依赖 `W(B)`；法线依赖 `W(B)` 的一格邻域（`bake.rs` 里 `SampleBounds::expanded(side)`
  就是这条 reach），而 halo 的采样点属于相邻 brick → 闭包 = 脏 brick 的 **26 邻域（一层 brick
  膨胀）**。
- **不需要**像 `dc_incremental` 那样再多一层：DC 的 quad 会读进 +1 brick 内部（`block(B) =
  f(W(B) ∪ W(B+1层))` 是为了 quad 的 4 个角），高度场没有跨 brick 的四边形邻接。照抄 DC 会多算
  一整层 brick，这一点在模块头与 `HeightEditBrickLayout::plan` 的文档里都写明。
- 数量级：`spe = 65`、`brick_samples = 8` → `dims = 9 × 9 = 81` brick/tile；一个贴角的刷子在
  4 块 tile 上共脏 4 brick，膨胀后 `rebuild == 25`（实测，见 §5.2），`retained == 324 - 25 = 299`。
- `HeightEditBrickPlan::{dirty, rebuild, rebuild_count, retained_count, is_rebuilt, layout}` 与
  `HeightEditInvalidation::bricks()`（`HeightEditBrickRef { tile, brick }`）是给 mesh 侧
  `HeightfieldMesh::update(GridChange)` 的输入：**只有 `rebuild()` 里的 brick 需要重算法线/顶点**。
  越界/未知 brick 返回 `UnknownBrick`，不会静默跳过。

### 3.2 与「从零重建」的逐位等价

`HeightfieldEditStore::insert_heights` 是「从零重建同一高程」的正式入口：它从毫米网格出发，
走与 `bake` 相同的量化，产出全新 `Arc<HeightfieldTile>`。等价性不是「看起来很接近」，而是
集成测试把提交后的 16 块 tile 的毫米网格喂给一个**全新 store**，再逐 tile 比对
`HeightfieldTile::samples()`（`i16`）与 `heights()`（`i64`）——全部 `assert_eq!`（§5.1）。

### 3.3 失效传播：谁脏、谁负责重建

`HeightEditInvalidation` 是这一次提交的**完整失效清单**，五份视图：

| 视图 | 内容 | 谁负责重建 |
| --- | --- | --- |
| `tiles()` | 快照真的变了的 tile（`snapshot_changed`，去量子量化级以下的空刷子） | `bake::HeightfieldMesh::update`（逐个 `GridChange`） |
| `bricks()` | 上述 tile 上闭包内的 brick（`HeightEditBrickRef`） | mesh 侧重算法线/顶点，只碰这些 |
| `seams()` | 每条**被触及**的边：`{tile, edge, neighbor_tile, neighbor_edge, neighbor_in_store, shared_samples, lod}` | `face_seam::weld_face_seam` / `face_geometry_seam::stitch_face_seam`；`source_face_edge()` 在跨 face 时给出 `FaceEdge`，同 face 边界返回 `None`（用 `TileKey::neighbor_with_edge` 即可） |
| `collision_tiles()` | 与 `tiles()` 同集合 | `terrain_collision_lod::build_collision_lod`（或整块 `CollisionLodState::replace`）；**不允许**用旧 `CollisionLodRepresentation` 继续做碰撞 |
| `nav_tiles()` | 与 `tiles()` 同集合 | `NavRuntime::invalidate()` 后 `rebuild()`（`NavSource::from_representation` 用新的碰撞表征）；**不允许**拿旧网格寻路 |

- `crosses_faces()`：任一 seam 的 `neighbor_tile.face() != tile.face()` 即为真——接缝要走 cube
  球面映射（`face_seam_neighbor` 已覆盖 24 条有向棱）。
- 接缝两侧 tile 可能**未加载**：`neighbor_in_store` 为假时 `has_unloaded_neighbor()` 为真，调用方
  必须把它当作「该边可能需要 rollout」的信号，而不是当作「没有邻居」。
- 只有 `snapshot_changed` 的 tile 才进失效清单：亚量化级的刷子（`changed > 0` 但 `i16` 全等）在
  下游看来**什么都没发生**，不该触发接缝/碰撞/导航重建。这条区分由
  `sub_quantum_strokes_do_not_invalidate` 固定。

## §4 fail-closed 预算

`HeightEditLimits { max_tiles, max_samples, max_work_units, max_bytes }`，四维在**任何分配之前**
比较（`prepare` 的两遍制：先按窗口算账、再 staging）：

| 维度 | 拒绝变体 | 口径 |
| --- | --- | --- |
| `max_tiles` | `TileLimit { tiles, limit }` | 受影响 tile 数（含共享边界的两侧） |
| `max_samples` | `SampleLimit { samples, limit }` | `changed_samples`（真变的格子） |
| `max_work_units` | `WorkLimit { work_units, limit }` | `written * 3 + changed * 2 + smooth_reads`（确定性遍历单位） |
| `max_bytes` | `ByteLimit { bytes, limit }` | `before + after + 快照预留 + 计划结构`（逻辑峰值） |
| undo 预算（第五维） | `NotRevertible { undo_bytes, budget_bytes }` | 精确前像字节（§1.5），同样在任何写入之前比较 |

- 拒绝时**零改动**：`prepare` 不碰 `self`（只有 `&self`），所以「拒绝」在类型层面就是「没写」。
  测试对四维各减一逐项断言被拒，且 store 指纹逐位未变。
- 第五维（undo 预算）不是「预算用完就降级成近似前像」，而是**直接拒绝**：宁可让调用方显式
  调大 `set_undo_budget`，也不产出「看起来能撤销、实际还原不到原位」的提交。
- 所有尺寸计算用 `checked_add` / `checked_mul`，溢出 `SizeOverflow`；`Vec` 全部经
  `try_reserve_exact`（`reserve` 帮助函数），分配失败 `AllocationFailed`——不 panic、不 abort。

## §5 证据（真实执行）

环境：`CARGO_TARGET_DIR=/private/tmp/prism-t-hfedit CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0
CARGO_BUILD_JOBS=2`，`--offline`，debug 口径（未测 release，诚实标注）。

### 5.1 单元测试（`text/unit/heightfield_edit_tests.rs`，792 行 16 项）

| 测试 | 钉住的不变量 |
| --- | --- |
| `prepare_previews_without_touching_state` | 预览后 store 的网格、`revision`、快照指针全不变；`preview_only(&store)` 在编译期证明只需要 `&` |
| `apply_writes_exactly_the_planned_samples` | 提交后全 store 的 `i64` 网格 == 「基态 + 只改计划窗口」 |
| `revert_restores_the_exact_preimage` | 撤销后 `i64`/`i16` 逐位 == 提交前；指纹因 revision 变化而不同（断言 `assert_ne!` 并注明原因） |
| `face_clamp_is_reported_not_silent` | 圆盘出 face 边界：`requested [−1500,1500]` → `clipped [0,1500]`，每轴丢掉 1500 mm，仍改到 4 个采样（角 + 两轴 + 对角线 1414 mm） |
| `height_clamp_is_reported_in_millimetres` | `SetHeight 20000` 撞上限 10000：9 格全夹、`clamped_mm_total == 90 000`、`max_abs_delta_mm == 9 700` |
| `smooth_reads_the_lattice_halo_across_a_tile_border` | 跨边界平滑两侧读同一全局邻域 |
| `all_four_budgets_refuse_without_changing_state` | 四维各减一 → `TileLimit`/`SampleLimit`/`WorkLimit`/`ByteLimit`，指纹与网格不变 |
| `identical_strokes_are_bitwise_identical` | 同一刷子同一基态两遍 apply → 网格与 `state_fingerprint()` 逐位相同 |
| `brick_plan_rebuilds_only_the_dirty_bricks` | 角 brick → 4 brick 闭包；`retained + rebuild == 25`；窗口外逐位不变 |
| `sub_quantum_stroke_leaves_downstream_invalidations_empty` | 亚量化编辑 `snapshot_changed == false`，接缝/碰撞/导航三份失效清单全空 |
| `seam_collision_and_nav_invalidations_name_the_touched_tiles` | 跨边界编辑后三份清单指向被触及的 tile；同 face 边界的 `source_face_edge()` 为 `None` |
| `non_revertible_plan_is_refused_before_writing` | `set_undo_budget(0)` → `apply` 返回 `NotRevertible`，零写入 |
| `stale_plan_and_stale_preimage_are_refused` | 计划晚一拍 → `StalePlan{0,1}`；基态漂移 → `StalePreimage`；被后一次提交覆盖的 `revert` → `StaleCommit` |
| `falloff_ramps_hit_the_exact_millimetre` | 半径 2000：中心 +1000、轴向 +500、边缘 +0；`Linear.weight_q16(999,1000) == 65`、`Smooth.weight_q16(500,1000) == 32768` |
| `operations_cover_raise_lower_setheight_and_flatten` | 五种操作各自的语义边界（含 `SetHeight` 忽略衰减） |
| `unloaded_tiles_and_foreign_tiles_are_refused` | `EmptyFootprint` / `MissingTile` / `TileLevelMismatch` / `LatticeMismatch` 四类拒绝 |

`cargo test -p prism_world_terrain --features mesh --offline`：**446 lib passed / 0 failed**
（本切片前 430，+16；既有 430 项逐项不变，未触碰任何既有测试文件断言）；
`--offline`（无 feature）：**442 lib passed / 0 failed**（426 + 16）。

### 5.2 集成测试（`text/integration/heightfield_edit_integration.rs`，230 行 2 项，新 `[[test]]`）

夹具：level 6（65 采样/边）、4×4 = 16 块 tile、间距 1 000 mm、整块 67 600 个采样；刷子是半径为
2 500 mm 的 `Smooth` 圆盘，圆心压在四块 tile 的公共角上，`Raise 2 345 mm`。

实测（`--nocapture` 原样输出）：

```
heightfield edit: tiles=4 written=36 changed=32 total_block_samples=67600 \
                  commit=1.021458ms from_zero_rebuild=4.685125ms
heightfield edit bricks: affected_tiles=4 rebuild_bricks=25 bricks_on_affected_tiles=324
```

- **写入面**：36 个采样（写窗口）里 32 个真的变化 = 整块的 **0.05%**；`total_block_samples`
  67 600。增量提交只 staging 这 4 个窗口，不 staging 其余 12 块 tile。
- **耗时**：提交 1.021 ms vs 从零重建 4.685 ms ≈ **4.6×**。诚实解读：**per-tile 成本没有变便宜**
  ——两边都是「量化一整块 tile」（提交侧为 4 块、重建侧为 16 块），省钱的部分恰好等于「没被
  碰到的 tile 比例」。这正是要证明的东西：成本随**被触及的面积**走，不随世界大小走；但不要
  把它说成「同一块 tile 上的重建更快」。
- **brick**：闭包 25 brick，而这 4 块 tile 上共 324 brick（`25/324 = 7.7%`），其余 299 个保留。
- **逐位等价**：提交后的 16 块 tile 的毫米网格喂给全新 store 重建，`i16` 与 `i64` 两侧逐 tile
  `assert_eq!` 全等（这是 §3.2 声称的可执行形式）。
- **确定性**：同一刷子在同一基态上再跑一遍（另一个 store），`state_fingerprint()` 与全网格逐位
  相同。
- **撤销**：`revert` 后 `restored_samples == changed`，全网格逐位回到基态，且与「用基态 dump
  重建的新 store」逐 tile 相同。

`cargo test -p prism_world_terrain --offline`：既有 6 + 3 项集成 + 新 2 项全部通过。

### 5.3 规范检查

- `cargo fmt -p prism_world_terrain -- --check`：通过。
- `cargo clippy -p prism_world_terrain --features mesh --offline --all-targets`：本切片的三个文件
  **0 条告警**；crate 级仍有既有告警（`dual_contouring.rs` 4、`planet_publication.rs` 3、
  `bake.rs` 2、`planet_mesh.rs` 1）在本写集之外，未改。
- 零 `unsafe`、零 `unwrap`/`expect`/`panic!`/`todo!`/`println!`（生产代码）、零内联 `mod tests`
  （测试全部在 `text/unit/`、`text/integration/`）。

## §6 未完成边界

1. **跨 face 的刷子不环绕**：刷子出 face 边界被裁剪并上报，不做球面重投影。要做「跨越 cube 棱
   的连续刷子」需要把 footprint 投到球面、在邻居 face 上重建一片 lattice，属于另一个切片。
2. **多 LOD 编辑未做 2:1 变形**：本模块只在一个 level 上工作。相邻 tile 的 LOD 差异导致的接缝
   变形仍由 `dc_lod_multilevel` / `terrain_collision_lod::CollisionLodBand` 负责，本模块只标脏。
3. **mesh 侧重建未接**：`invalidation().bricks()` 是给 `HeightfieldMesh::update(GridChange)` 的输入，
   但「把 brick 闭包直接喂进 mesh 重算」需要一个 `GridChange` 的构造函数（现在 `bake` 只从
   `rebake` 内部产出）。本切片只到「谁脏了 + 谁负责」，不假装已经端到端跑通。
4. **`undo_bytes` 是估算**：`written * 8 + tiles * 32` 计的是前像网格与元数据，不含 `Vec` 的
   capacity 取整余量；它在 `set_undo_budget` 里是「准入判据」而非精确分配量。
5. **未做 fuzz / 未测并发**：`prepare` 是 `&self`，天然可并行预演，但没有并发测试；`apply` 需要
   `&mut`，与既有单线程发布流一致。
6. **未测 release 性能**：§5.2 的数字是 debug 口径（与 crate 内其它切片一致）。

## §7 决策记录

- **权威状态用 `i64` 毫米，不用 `HeightfieldTile` 的 `i16` 编码**：精确前像 + 逐位撤销要求
  「读回 == 写前」，而 `i16` 编码是 `height / height_scale` 的有损量化；若以 `i16` 为真值源，
  两次 `Smooth` 之后 `before` 就还原不到原位。代价是每 tile 多 8 倍内存（`i64` vs `i16`），
  换来「撤销是精确的」这条硬保证。
- **计划携带 `before`/`after` 两份窗口，`apply` 不重新求值**：避免「预览与提交是两套代码」的
  经典漂移；也让 `apply` 是纯写入（可被审计为「写的正是计划里的」）。
- **`SetHeight` 忽略衰减**：与 `Flatten` 形成清晰对偶（`Flatten` = 按权重趋近目标，`SetHeight` =
  硬写）。若 `SetHeight` 也按权重混合，两个工具在 UI 上无法区分。
- **不可撤销就拒绝提交，而不是降级成近似前像**：`revertible` 由预演回答、由 `apply` 强制。
  另一条路（允许提交、撤销时返回 `NotRevertible`）会让编辑器在「已经改了」之后才发现还原不了；
  现在的形态让「改不了」在写入前就可见，代价是调用方要为大笔刷显式调大 `set_undo_budget`。
- **只有 `snapshot_changed` 才失效**：否则亚量化刷子会每帧触发接缝/碰撞/导航重建，而下游看到
  的数据位数完全没变。
- **`HeightEditError` 独立成枚举**（30 变体）而非扩 `BakeError`：两个模块的拒绝语义不同（前者
  「事务不可接受」，后者「烘焙失败」），合并会让匹配式互相污染。

## §8 多维质量评估（`docs/CODE_RULES.md` §12 八维）

| 维度 | 本切片的论证 | 取舍 / 未覆盖 |
| --- | --- | --- |
| 性能 | 成本随被触及面积走：4 块 tile / 36 个写采样 / 25 个 brick 的提交 1.021 ms，vs 16 块从零重建 4.685 ms（4.6×）。`prepare` 两遍制（先算账后 staging），无重复遍历；窗口外零触碰；`BTreeMap` 保证迭代顺序稳定 | **per-tile 成本未变便宜**（两侧都量化整块 tile），收益完全来自「未触及比例」；未测 release；未做 bench 基线 |
| 效果 | 「增量 == 从零重建」用 16 块 tile 的 `i16`+`i64` 双侧 `assert_eq!` 证明，不是「看起来一样」；撤销逐位还原；衰减曲线在整数毫米上可精确断言（`Linear(999,1000)==65`） | 只覆盖平面 lattice；球面/多 face 编辑未做（§6.1） |
| 易用性 | 三步 API（`prepare`/`apply`/`revert`）+ 一句 `affected_tiles` 预问；`HeightEditPlan` 的 12 个 getter 覆盖「改了什么/夹了什么/能不能撤销/哪些 tile 脏」；`HeightEditLimits::new` 四参数；失效清单五视图直接对应下游五个模块 | 四参数位置列表（既有 crate 惯例，未引入 builder）；无 `redo`（重做 = 重新 `prepare`，已在文档写明而不是假装支持） |
| 易维护性 | 单文件 2 711 行、单一职责；模块头给出 brick 闭包推导与「为什么比 DC 少一层」；每处裁剪/边界都有注释（尤其 `tile_span` 的 `first % side == 0` 那条 −1）；常数全 `pub const` 带 `///`；`no_std + alloc` | 与 `bake`/`face_seam`/`terrain_collision_lod`/`nav` 有天然耦合（复用其类型），是目的而非缺陷；但既有模块改建语义时本模块需同步复核 |
| 易拓展性 | 新增操作 = 加一个 `HeightEditOp` 变体 + `evaluate` 一支 + `needs_neighbourhood` 判断；新增形状 = 加一个 `HeightEditShape` 变体 + `footprint`/`weight_q16` 两支；brick 粒度是构造参数（`HEIGHT_EDIT_BRICK_SAMPLES`） | 形状与操作都是封闭枚举（非 trait 对象），第三方无法在不改 crate 的前提下加曲线；255 行级别的 `evaluate` 会随操作数增长 |
| 易迭代性 | 纯新增模块，不改任何既有 API 语义；无 feature 门控（两种 feature 组合都跑）；设计文档 + `version/v0.1.0.md` 条目同步；`HEIGHT_EDIT_VERSION` 给出版本锚点 | 版本常数目前无消费者（留给序列化侧），属于预防性声明 |
| 健壮性 | 30 个错误变体、`Display` 消息两两不同；四维预算 + undo 预算先检查后分配、拒绝时零改动（`prepare` 只有 `&`，`apply` 的全部校验在 `stage_from_plan` 之前）；`checked_*` 覆盖尺寸与累加；`try_reserve_exact` 覆盖分配；亚量化编辑不进失效清单；`StalePlan`/`StaleCommit`/`StalePreimage` 三层过期校验 | 未 fuzz；未测极端 `level 30`（`face_samples = 2^60` 在 `u32` 索引下会先被 `SizeOverflow` 拒绝，但没有大规模实测）；`undo_bytes` 是估算 |
| 安全 | `#![forbid(unsafe_code)]`；零 `unsafe`、零 `unwrap`/`expect`/`panic!`/`todo!`/`println!`（生产代码）；所有索引经 `get()`/长度校验的 `usize::try_from`；溢出全部 `checked_*` → `Err`；无浮点（`clippy.toml` 的超越函数禁令天然满足） | 依赖 `bake` 的量化规则与 `HeightfieldTile::from_encoded_samples` 的预算语义（委派，不复算） |
