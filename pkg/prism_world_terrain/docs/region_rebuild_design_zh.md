# 失效清单的重建编排器（`region_rebuild`）

> 状态：已落地（`pkg/prism_world_terrain/src/region_rebuild.rs` 2 133 行，无 feature 门控；`src/lib.rs`
> +11 / −0，只加模块挂载与 re-export，不改任何既有 API 语义）。
> 测试：`text/unit/region_rebuild_tests.rs` 1 001 行 / 27 项（`#[path]` 挂载，`src/` 内零 `#[cfg(test)]`）。
> 上游：`heightfield_edit`（`HeightEditInvalidation` 五份清单、`HeightEditBrickLayout`、`HeightfieldTile`）、
> `bake`（`HeightfieldMesh`）、`face_seam`（`weld_face_seam`）、`terrain_representation_transition`
> （`RegionSurface`）、`terrain_collision`（`export_collision`）、`nav`（`NavLattice`/`build_nav_grid`）。
> 下游：`prism_world_runtime::carve_bridge` 这类「只产出清单」的上游适配层，以及宿主的世界层。
> **本模块不重写任何重建算法，不新增任何依赖，不新增 feature。**

## §0 真实缺口

刷子编辑（`heightfield_edit`）、河道下切（`river_carve`）、侵蚀写回（`carve_bridge`）都已经能提交几何，
并且都如实产出**五份失效清单**：`tiles` / `bricks` / `seams` / `collision_tiles` / `nav_tiles`。
问题出在清单的**下游**：没有任何一层消费它们。`heightfield_edit` 的模块文档把这句话写死了——
"The rebuild itself is the owner's call"——因为 mesh、碰撞、导航各自位于引擎的不同边缘：

| 层 | 谁本该重建 | 实际状态 |
|---|---|---|
| tile 显示网格 | mesh owner（`bake::HeightfieldMesh::build`） | 清单给了 tile，没人调 |
| brick 顶点发布 | mesh owner（`HeightEditBrickLayout::plan` 的读窗口） | 清单给了 brick，没人抽 |
| 跨 face 接缝 | 世界层（`face_seam::weld_face_seam`） | 清单给了 seam，没人焊 |
| 碰撞表示 | 碰撞 owner（`terrain_collision::export_collision`） | 清单给了 tile，没人建 |
| 导航网格 | 导航 owner（`nav::build_nav_grid`） | 清单给了 tile，没人建 |

于是缺口的四个具体形态是：

1. **静默不一致**：宿主按清单逐项调用、漏掉一项，就得到「显示几何变了、碰撞没变」的世界。
   没有任何断言会失败，玩家穿过地板是唯一反馈。
2. **顺序没有契约**：先 weld 再重抽 brick 不会报错，但 weld 用的是**改前的顶点**；先建碰撞再重建
   tile 同样不报错，碰撞描述的是旧几何。顺序错了必须**被拒绝**，而不是得到一份看起来正常的结果。
3. **重复执行没有定义**：同一份清单跑第二遍，是「无变化」还是「再重建一次」？没有答案时，宿主
   最安全的做法是每次都全量重建，增量收益为零。
4. **失败没有语义**：第五步失败时，前四步已经改了世界。「已重建的部分」与「未执行的部分」如果
   不分开放进报告，调用方只能全量重来或假装成功。

本模块就是补这个 owner：**只编排，不重写**。

## §1 契约

### 1.1 入口

```text
RegionRebuildState::new(lattice, size_metres, bake_limits) -> Result<Self, HeightEditError>
RegionRebuildState::install_tile(&mut self, Arc<HeightfieldTile>) -> Result<(), StageError>
RegionRebuildState::install_seam_row(&mut self, FaceEdge, FaceSeamRow) -> Result<(), StageError>
RegionRebuildState::plan(&self, &HeightEditInvalidation) -> RebuildPlan
rebuild_regions(&mut RegionRebuildState, &HeightEditInvalidation, RebuildLimits)
    -> Result<RegionRebuildReport, RegionRebuildError>
```

`plan` 是**纯函数**：只读 `&self`，返回逐阶段的 `StagePlan { requested, pending, work_units }`
与总 `work_units`。宿主可以「先算账再决定是否重建」，测试用两遍 `plan` 的指纹相等 + 状态指纹不变
把这条性质钉死（`a_plan_carries_no_state_and_is_reusable`）。

`rebuild_regions` 先 `plan`，再 `admit_rebuild`，**任何变更之前**比完全部六个维度，然后按
`REGION_REBUILD_STAGES` 顺序跑五个阶段。

### 1.2 五阶段与各自驱动的既有 API

| 阶段 | 驱动的既有 API | 为什么在这一位 |
|---|---|---|
| `Tiles` | `bake::HeightfieldMesh::build(&HeightfieldTile, size_metres, BakeLimits)` | tile 的顶点流是后面每一阶段的输入 |
| `Bricks` | `HeightEditBrickLayout::new` + `HeightEditBrickLayout::plan(dirty)` + `read_window` | brick 是 mesh owner 发布顶点的单位 |
| `Seams` | `face_seam::weld_face_seam(&FaceSeamRow, &FaceSeamRow, FaceSeamLimits)` | 跨 cube 棱要两侧共享格点被识别为同一顶点 |
| `Collision` | `RegionSurface::heightfield(..)` + `terrain_collision::export_collision(&[surface], &[], CollisionFormat::HeightfieldPatch, CollisionExportLimits)` | 碰撞网格是显示网格的函数 |
| `Nav` | `NavLattice::new(level, spacing_mm, &[i32], &[])` + `build_nav_grid(&lattice, NavSource, NavBuildLimits)` | 导航是碰撞表示的函数（`NavSource` 携带碰撞指纹） |

三个刻意的「不重写」决定：

* **brick 闭包直接用清单**：`HeightEditInvalidation::bricks()` 已经是 `HeightEditBrickLayout::plan`
  膨胀过的结果（`heightfield_edit` 的 `mesh(B) = f(W(B) ∪ H(B))`，halo 一层）。本模块**不再膨胀一次**
  ——重复膨胀会多抽一圈，让 `bricks()` 的计数与真实工作量脱钩。
* **tile 走 `build` 而不是 `update`**：`HeightfieldMesh::update` 需要一个 `GridChange` 令牌
  （`revision` 链 + 变更 bbox），而一次编辑提交只给出**新的** `HeightfieldTile` 快照，没有令牌能证明
  「从哪到哪变了」。硬造令牌会伪造 provenance；从快照 `build` 是唯一诚实路径，预算仍是同一份
  `BakeLimits`。`update` 留给持有 `rebake` 令牌的 owner。
* **seam 只 weld 不 bridge**：`bridge_face_seam` 用于两侧行**不重合**的接缝（需要 `DcMultiLevelTransition`
  排升序细格序）。清单里的 seam 两侧共享样本数由 `heightfield_edit` 给出（`shared_samples() > 0`），
  属于「同一批格点」的情形，`weld_face_seam` 就是它的定义。需要桥接的接缝要在世界层先桥接再交进来，
  见 §6.4。

### 1.3 顺序是契约，而且有反例测试

`REGION_REBUILD_STAGES = [Tiles, Bricks, Seams, Collision, Nav]`，每条边都是一条真实的数据依赖，
由状态里的**代（generation）**证明：

* **bricks 在 tiles 之后**：brick 的 payload 是从 tile 的显示网格里抽出来的，网格必须先是当前
  revision 的。先跑 Bricks ⇒ `StageError::MissingMesh`。
* **seams 在 bricks 之后**：weld 消费的那两行是 tile **发布**的顶点挤出来的，而 brick 闭包就是那次
  发布的单位。在闭包重新发布之前 weld，识别的是**改前**顶点——接缝看着正常、与网格不一致。守卫是
  硬的：清单里出现某 tile 的 brick 而该 tile 的 brick 代仍落后时，seam 阶段直接
  `StageError::StaleBricks { tile, bricks, snapshot }` 拒绝（`bricks_must_run_before_seams` 用
  `rebuild_stage(Seams, ..)` 直接构造这个反例）。
* **collision 在 tiles 之后**：`RegionSurface` 只对已发布的 tile 有意义。守卫 `StageError::StaleMesh`。
* **nav 在 collision 之后**：`NavSource` 携带碰撞指纹，导航只能描述**已经存在**的碰撞。
  守卫 `StageError::MissingCollision` / `StageError::StaleCollision`。

顺序不是靠调用方自觉：`RebuildStage::dependencies()` 把它写成数据（`stage_order_contract_is_declared`
逐条断言），`rebuild_stage` 对越序调用返回带字段的错误而不是降级执行。

## §2 确定性

* 全整数记账：`work_units` 是 `usize` 计数，几何指纹是 FNV-1a（`FNV_OFFSET = 0xcbf2_9ce4_8422_2325`、
  `FNV_PRIME = 0x0000_0100_0000_01b3`，与 `heightfield_edit`/`terrain_collision_lod` 同一套）over
  `f32::to_bits` / `u64` / `u32`，没有任何浮点比较。
* 所有层的缓存都是 `BTreeMap`（`TileKey` 有序、`HeightEditBrickId` 实现 `Ord`、行键用私有 `edge_key()`），
  遍历顺序即清单顺序，故报告逐字段可复现。
* **两遍逐位相同**：两个独立状态吃同一份编辑 → `RegionRebuildReport` 全字段相等、`fingerprint()`
  相等、`geometry_fingerprint()` 相等（`two_independent_states_produce_bit_identical_reports`）。
* 两个指纹分工明确：`fingerprint()` 覆盖**报告**（每阶段 requested/rebuilt/skipped/deferred/work +
  deferral 计数 + 总 work），`geometry_fingerprint()` 覆盖**几何**（tile revision、顶点/法线 bits、
  brick digest、weld 位置、碰撞指纹、导航指纹）。所以「同一清单第二次跑」是
  `report.is_empty()`（工作量为 0）而 `geometry_fingerprint()` **不变**，两者可分别断言。

## §3 幂等与增量

每个阶段都以它描述的数据的代为键：

| 层 | 代 | 含义 |
|---|---|---|
| tile mesh | `snapshot.revision()`（存在 `mesh_generation`） | 该 tile 的显示网格是否已是当前快照 |
| brick | `revision`（存在 `brick_generation`） | 该 tile 的 brick 闭包是否已抽自当前网格 |
| seam row | `row.epoch` vs `max(mesh_epoch[两侧])` | 行是否在两侧最后一次重建**之后**安装 |
| collision | `source_revision` + `brick_generation` + `fingerprint()` | 碰撞是否由当前网格与当前 brick 导出 |
| nav | `collision_fingerprint` | 导航是否由当前碰撞构建 |

* **空清单是零工作**：`plan.is_empty()`、`rebuild_regions` 返回 `report.is_empty()`、`work_units() == 0`、
  没有一次 `build`/`weld`/`export` 被调用；连全零 `RebuildLimits` 都能准入（
  `empty_invalidation_rebuilds_nothing`、`empty_invalidation_is_admitted_by_zero_budgets`）。
* **重复同一清单第二次 = 无变化**：`tiles/bricks/collision/nav` 的 pending 变为 0，各阶段 `rebuilt == 0`，
  `geometry_fingerprint()` 与 `epoch()` 逐位不变，清单项全部落到 `skipped`
  （`second_run_of_the_same_invalidation_does_no_work`：skipped = 2/8/2/2）。
* **只有上一步真改了几何才会再重建**：tile 的 `revision` 变了或 brick 的代落后时，对应阶段才回到
  pending——这正是「第二次无变化」不会掩盖真实变化的保证。

`epoch` 是每条被重建的 tile 网格各 +1（`heightfield_edit` 的 `revision` 是每 tile 一条链，接缝需要的是
「两侧各自最后一次重建」，所以一对 tile 的两个 epoch 必须能区分先后）。溢出返回
`StageError::EpochExhausted`，不静默回绕。

## §4 失败语义与 fail-closed 预算

### 4.1 两类错误，两种分区

```text
RegionRebuildError::Budget { dimension: RebuildDimension, needed, limit }
RegionRebuildError::Stage  { failed: RebuildStage, cause: StageError,
                             completed: Vec<StageOutcome>, not_executed: Vec<RebuildStage> }
```

* **`Budget`**：在第一次变更之前拒绝。`completed` 概念上为空（`is_budget()` 为真，`completed()`/`not_executed()`
  返回空/全量），状态与层内数据**逐位不变**（测试逐个维度断言 `geometry_fingerprint()` 不变）。
* **`Stage`**：某一步在**已经提交了前序阶段**之后失败。`completed` 是已完成阶段的结果（带着它们真实的
  rebuilt/skipped/work），`not_executed` 是 `REGION_REBUILD_STAGES[failed.index()..]`——**失败阶段本身
  也算未执行完**，因为它的部分结果不可当作完成。这个选择让「失败阶段」与「未执行阶段」的并集恰好是
  剩余工作，续跑判定不需要额外状态。

### 4.2 不做隐式回滚

高度场编辑一旦提交，旧几何就只存在于撤销前像里（`HeightEditCommit`），重建器没有也不该有回滚能力。
所以 `Stage` 错误**保留**已完成阶段写入的每一层：`mesh`、`brick`、`weld` 都在，碰撞与导航仍是旧值或
缺失。调用方拿到的是真实世界状态，而不是一份假装的「全有或全无」。

### 4.3 状态永远可续跑

续跑不需要重置：已完成的阶段因为代已当前而 pending 归零，失败阶段从它停下的位置重试。测试
`failure_after_tiles_reports_the_partition_and_resumes` 把碰撞导出的 `max_triangles` 调成 1 制造第四步
失败，断言：

* `completed == [Tiles, Bricks, Seams]`、`not_executed == [Collision, Nav]`、`failed == Collision`；
* 已提交的 `mesh`/`brick` **还在**，`collision`/`nav` 为空；
* 把预算修好后重跑同一份清单：tiles/bricks 的 `rebuilt == 0`（没有重复重建），collision/nav 各
  `rebuilt == 2`，整条流水线收敛。

`is_resumable()` 把「这是 Stage 错误而非 Budget 拒绝」显式化。

### 4.4 六个维度，各减一即拒

`RebuildLimits::new(max_tiles, max_bricks, max_seams, max_collision_tiles, max_nav_tiles, max_work_units)`：

* 前五个是**计数**：按该阶段的 `pending` 比较，`pending > limit` 即
  `Budget { dimension, needed: pending, limit }`。
* 第六个是**总量**：按 `plan.work_units()`（五阶段 work 之和）比较。逐阶段的 work 也在
  `admit_stage` 里单独检查，所以 `rebuild_stage` 这类低层入口同样 fail-closed。
* seams 的 `pending` 是「尚未 Current 的清单项」——包含将被推迟的 `Interior`/`Unloaded`/`StaleRow`，
  因为阶段必须先**判定**它们；但 work 只算真正 weld 的行样本数（deferral 不记 work）。这个不对称是
  有意的：计数维度回答「要检查多少项」，work 维度回答「要搬多少数据」。

六个维度各有「差一即拒」测试（`tile_budget_one_short_is_refused_without_mutation` 等 5 项 +
`work_budget_is_compared_against_the_total`），每条都断言拒绝后 `geometry_fingerprint()` 逐位不变；
`zero_budgets_refuse_a_non_empty_invalidation` 断言全零预算被 `Tiles` 维度拒绝且状态零改动。

## §5 证据（真实执行）

环境：`CARGO_TARGET_DIR=/private/tmp/prism-t-rrb`、`CARGO_PROFILE_DEV_DEBUG=0`、`CARGO_INCREMENTAL=0`、
`CARGO_BUILD_JOBS=2`，全部 `--offline`。

| 命令 | 结果 |
|---|---|
| `cargo test -p prism_world_terrain --features mesh --offline` | lib **531** + 集成 2/0/0/6/3/6/0 = **548 passed, 0 failed**（切片前 521，故 +27） |
| `cargo test -p prism_world_terrain --offline` | lib **527** + 17 = **544 passed, 0 failed**（切片前 517，+27） |
| `cargo fmt -p prism_world_terrain -- --check` | 通过 |
| 编译告警 | 零（`#![warn(missing_docs)]` 下无缺失文档告警） |

fixture 与关键实测值（`level = 3`、`spacing = 1 000 mm`、2×2 tile、基础场 `100·(gx + 2·gz)` 毫米）：
矩形笔画 `Rect{[7000,3000],[8200,5200]}` + `Raise{500 mm}` ⇒ `tiles == 2`、`bricks == 8`、`seams == 2`
（全部面内、`interior == 2`）、`collision_tiles == 2`、`nav_tiles == 2`；整条流水线 `total_rebuilt() == 14`；
碰撞 `vertex_count() == 81` / `triangle_count() == 128`；导航 `level() == 3`、`cells() == 8`、`side() == 9`、
`walkable_cells() > 0`；同一清单第二遍 `is_empty()` 且 `geometry_fingerprint()` 不变；碰撞预算失败后
`completed == [Tiles, Bricks, Seams]`、`not_executed == [Collision, Nav]`，续跑后 tiles/bricks
`rebuilt == 0`、collision/nav 各 `2`。

## §6 未完成边界

### 6.1 跨 face seam 的清单无法从 `heightfield_edit` 造出来

`HeightfieldEditStore` 是**一个 cube face** 的 store，所以 `HeightEditSeamRef::cross_face()` 为真的
清单项永远带着 `neighbor_in_store() == false`，而 `HeightEditInvalidation` **没有公开构造器**。
本模块为此把跨 face 分支拆成公开的
`RegionRebuildState::weld_seam_pair(source_tile, neighbor_tile, source: FaceEdge, neighbor: FaceEdge)`
（含「行的 epoch 必须不早于两侧最后一次重建」的守卫），由世界层在两侧都载入时调用；
`cross_face_pair_welds_through_the_shipped_weld` 直接测它（同 LOD、两侧同序 ⇒ `positions().len() == 5`、
`shared_vertices == 5`、`triangles == 0`、`source_to_welded == [0,1,2,3,4]`）。
真实跨 face 的清单项要等 `heightfield_edit` 有跨 face store，见 §6.5。

### 6.2 碰撞的 morph band 路径没接

`terrain_collision_lod::build_collision_lod` 需要一条父 LOD 的 band，而 `HeightEditInvalidation` 不点名
任何 band（band 是父 LOD 的决策）。所以碰撞阶段导出的是**无 band** 的 heightfield patch
（`export_collision(.., HeightfieldPatch, ..)`）。需要 morph 一致碰撞的场景要走
`terrain_collision_lod` 的入口自己补，或者在清单里加 band 字段（那要先改 `heightfield_edit`）。

### 6.3 tile 走 `build` 而不是 `update`

见 §1.2：没有 `GridChange` 令牌，`update` 的 `StaleChange` 守卫无法被诚实满足。代价是每次重建成
`O(side²)` 而不是「只改 bbox」；对一次刷子编辑（一两个 tile）可接受，对整帧重发布要用
`rebake`/`update` 的既有路径。

### 6.4 需要 `bridge_face_seam` 的接缝不处理

两侧行不重合（格点落不进对侧）时 `weld_face_seam` 会按 gap/法线判据拒绝，本模块把拒绝如实上报为
`StageError::Seam`。桥接（`bridge_face_seam` → `DcMultiLevelTransition`）是另一个决定，牵涉到「桥出来的
三角形谁拥有」，留给世界层。

### 6.5 已知的既有缺陷（本刀只记录，不修）

1. `FaceSeamError`、`BakeError<E>`、`RepresentationTransitionError` **没有 `impl Display`**，只能用
   `{error:?}` 打印。本模块的错误 `Display` 因此在这三处用 `Debug` 格式（其余错误有 `Display`）。
2. `nav` 已经导出 `NAV_BUILD_WORK_PER_SAMPLE`，与重建器的同名常量冲突，本模块改名为
   `NAV_REBUILD_WORK_PER_SAMPLE`（语义也不同：一个是 nav 构建自身的 work，一个是编排记账）。
3. `HeightEditInvalidation` 无公开构造器，导致「跨 face seam」与「跨 face 邻居已载入」两类清单项在
   crate 外**不可构造**，只能经由 store 的真实操作产生。
4. `HeightEditBrickLayout::read_window` 的 `expanded(1)` 只扩一个样本：9×9 网格 + 8 样本 brick 时
   `dims == [2,2]`，四个 brick 的读窗口分别是 81/18/18/4 个样本（不是四个 81）。工作量必须按
   `read_window().count()` 记账，按整格乘会高估。本模块的 work 记账与测试都按真实窗口算。
5. `HeightfieldMesh::update` 的令牌（`GridChange`）只能从 `rebake`/样本写路径获得，`HeightEditCommit`
   不返回它，所以「编辑后增量更新同一张网格」在既有 API 下做不到（§6.3）。

## §7 决策记录

* **不用 `DcBrickStore`**：它是 3D SDF 的 brick（`DcBrickLayout::new(cell_dims: [u32;3], ..)` +
  `SdfGrid`），而高度场的 brick 是 2D 的 `HeightEditBrickLayout`。几何维度不同，硬套会让
  「brick 闭包」变成另一种意思。编排器只消费 `heightfield_edit` 已算好的闭包。
* **不重写 brick 闭包膨胀**：清单已经是膨胀后的结果，重复膨胀会多抽一圈（§1.2）。
* **seam 的 pending 含 deferral**：阶段必须先判定「面内/邻居未载入/行过期」，否则计数维度无法回答
  「要检查多少项」。work 只算真正 weld 的行。
* **`not_executed` 含失败阶段**：见 §4.1。
* **`epoch` 每 tile 递增**：接缝守卫要的是「两侧各自最后一次重建的时刻」，不是「整个流水线第几轮」。
* **`REGION_SURFACE_EDGE = TileEdge::North`**：碰撞导出没有接缝输入（清单不点名），所以 `RegionSurface`
  的边界行选哪条边不影响导出；固定一条让两遍结果逐位相同。
* **预算先于一切**：`plan` 纯函数 + `admit_rebuild` 在第一次变更前比较六维，是「拒绝后状态逐位不变」
  这一断言的唯一实现方式（不是 try 后回滚）。

## §8 多维质量评估（`docs/CODE_RULES.md` §12 八维）

| 维度 | 现状 | 依据 |
|---|---|---|
| 性能 | **部分满足** | 每阶段的缓存是 `BTreeMap`，单次重建 `O(n log n)`；`plan` 是 `O(清单长度 log n)` 且零分配以外只有 `Vec::with_capacity(5)`。但 tile 走 `HeightfieldMesh::build`（`O(side²)` 全量）而非 `update`（§6.3），大 tile 上是重的是这部分。真实耗时未测；`work_units` 是真实操作计数，可作回归基线。 |
| 效果 | **满足** | 五份清单各有触发测试；顺序契约含反例；空清单零工作；重复清单第二遍无变化；两遍逐位相同；失败分区 + 续跑收敛。 |
| 易用性 | **部分满足** | `plan` + `rebuild_regions` 一问一答，`RebuildLimits::roomy()` 供测试；但预算必须显式给（fail-closed 的代价），`install_seam_row` 要求调用方自己按整条 cube 棱给行（tile 子行不在 `FaceSeamRow` 的定义域里）。 |
| 易维护性 | **满足** | 不复制任何重建算法，五个阶段的实现各是一个函数，只做「取代 → 调既有 API → 记账」；顺序与理由写在模块文档与 `dependencies()` 里，改顺序会先挂测试。 |
| 易拓展性 | **满足** | 新增阶段只需加 `RebuildStage` 变体 + 一个 `stage_*` + 一条 `dependencies`；新增预算维度只需加 `RebuildDimension` 与一个字段。碰撞 band（§6.2）与桥接（§6.4）是要在清单里加字段才能接的扩展点，边界明确。 |
| 易迭代性 | **满足** | 无 feature 门控；version 文档按切片追加；`REGION_REBUILD_VERSION` 随指纹一起折叠，语义变化可被指纹捕获。 |
| 健壮性 | **满足** | 全 `Result`，零静默降级（错序拒绝、缺行拒绝、代落后拒绝）；六维预算在第一次变更前 fail-closed 且差一即拒；失败不回滚但保留可续跑分区；`EpochExhausted` 不静默回绕；27 项测试含 6 项预算拒绝与 1 项失败分区。 |
| 安全 | **满足** | `#![forbid(unsafe_code)]`（crate 级）零 `unsafe`；输入全校验（`install_tile` 校验 level 与 `samples_per_edge`，不认识的 tile 直接拒绝）；`checked_add` 管 epoch、`saturating_*` 管计数、`usize::try_from` 管索引；无新增依赖；无 `panic!`/`unwrap`/`expect`（生产代码）。 |

### 8.1 关键取舍

* **偏向「健壮性 / 效果」、牺牲「易用性」**：预算显式、错序硬拒绝、缺行硬拒绝、跨 face 需调用方装行。
  理由与 `river_carve` 同构：这是几何重建，一次静默错序会污染碰撞与导航，事后无法从结果反推原因。
* **偏向「易维护性」、牺牲一点「性能」**：`BTreeMap` + `build` 而不是增量 `update`，换取「顺序与代
  可以逐条断言」。等到 `GridChange` 令牌能被编辑提交携带时，`stage_tiles` 内部可以换成 `update`，
  阶段边界不用动。
* **不做隐式回滚**：宁可让调用方看到「前四步已生效、第五步失败」，也不假装世界回到了初始状态——
  回滚在几何上不可能，假装只会掩盖问题。代价是调用方必须处理 `Stage` 分区（`is_resumable()`）。

### 8.2 已知未覆盖项

见 §6：跨 face seam 清单的构造（需跨 face store）、碰撞 morph band、tile 增量更新（需 `GridChange`）、
`bridge_face_seam` 桥接接缝、以及既有 API 的五个缺陷记录。它们的共同点是**都需要上游先改清单的
形状或提供令牌**，塞进本模块会让「一个编排器」变成「半个几何引擎」。
