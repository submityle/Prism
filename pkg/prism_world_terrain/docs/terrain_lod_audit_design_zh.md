# 地形整帧 LOD 一致性审计（`terrain_lod_audit`）

> 状态：`SHIPPED`（`pkg/prism_world_terrain/src/terrain_lod_audit.rs`，2 121 行；测试
> `pkg/prism_world_terrain/text/unit/terrain_lod_audit_tests.rs`，1 291 行 / 30 项；无 feature 门控）。
> 适用引擎：`prism_world_terrain` 0.1.0（`no_std + alloc`，`#![forbid(unsafe_code)]`）。
> 上游：`terrain_collision_lod`（morph 一致）、`terrain_collision_switch`（切换窗口）、
> `face_seam`（跨 face 焊接）、`nav`（可通行性）、`face_geometry_seam`（2:1 阶梯）。
> 下游：世界流送完成后的整帧校验、编辑器「这一帧为什么穿模」诊断、CI 的回归闸门。

## §0 真实缺口

crate 里每个一致性契约都有自己的模块与自己的反例测试，但**没有任何一层能看一整帧**：

- `terrain_collision_lod` 只保证「显示 morph 与烘焙碰撞面之差 ≤ amplitude」，它看不到同一格里
  显示面是不是真的画在那张格架上；
- `terrain_collision_switch` 只保证「窗口内 `h = max(active, outgoing) ≥ 任一被画侧`」，它看不到
  窗口**之外**的瓦片；
- `face_seam` 只判定**给定的两行**能不能焊，它不知道帧里到底有没有那两行、丢了哪一行；
- `nav` 只拒绝「源不是当前碰撞面」的网格，它不知道装进帧里的这张网格是哪来的。

于是运行时出错时的症状是「某个地方穿地/裂缝/走不上去」，而定位只能靠人肉猜。缺口的四个具体形态：

1. **谁和谁**：一旦帧里出现 `|ΔLOD| > 1` 的相邻瓦片，没有任何一处会同时看到这两个瓦片；
2. **哪一侧**：显示 LOD 与碰撞 LOD 的关系（含切换窗口期两侧同时在）没有任何地方被逐瓦片表达；
3. **哪一格**：接缝两侧顶点/参数不一致时，既有 weld 只返回一个错误码，不告诉你哪个格点差多少；
4. **同源**：导航网格与碰撞网格是否同源同水位，只有 `nav` 自己知道，帧层不知道。

本切片只补这一层：**一个只读函数，吃一个已提交的地形帧，吐一份带定位信息的报告**。它不重写任何
既有判据（接缝判定整份委派 `weld_face_seam`），只把帧里散落的契约重新从外面核一遍。

## §1 输入：一帧是什么

```text
TerrainLodAuditInput
├── tiles    : Vec<AuditedTile>           显示 LOD（DisplayTileLod）+ 已提交碰撞表征
├── switches : Vec<CollisionSwitchState>  当前驻留的表示切换窗口
├── seams    : Vec<FaceSeamRow>           这一帧正在焊的边界行
├── nav      : Option<NavGrid>            这一帧装上的导航网格
└── limits   : TerrainLodAuditLimits      预算 + 接缝准入判据
```

- `AuditedTile { display: DisplayTileLod, collision: RegionCollisionRepresentation }`，构造期校验
  「两者同一个瓦片键」「显示 LOD == 碰撞 LOD」（后者是既有不变量：碰撞表征的 `lod()` 由瓦片层级
  决定），不一致直接 `TerrainLodAuditError::TileCollisionMismatch`。
- `DisplayTileLod` 携带**画出来的**高度格架 `DisplaySurface`：`side = 2^lod + 1`、`z * side + x`
  行主序、1 m/格。这是本切片与上一刀（`terrain_collision_lod`）唯一新增的输入面。理由见 §2 第 16–18 项。
- `SwitchTileMismatch` 一类判定需要**帧里实际提交的碰撞指纹**，它取自 `AuditedTile::collision()`，
  不额外传参。

### §1.1 只读是类型性质，不是承诺

```rust
pub fn audit_terrain_lod(
    input: &TerrainLodAuditInput,
) -> Result<TerrainLodAuditReport, TerrainLodAuditError>;
```

- 全链路没有 `&mut`：`TerrainLodAuditInput` 的 getter 全为 `&self`，审计器内部状态 `Audit` 只持
  `&'a TerrainLodAuditInput`，从不调用任何 `_mut` 入口；
- `RegionCollisionRepresentation`、`CollisionSwitchState`、`FaceSeamRow`、`NavGrid` 的查询口全是
  只读的，审计器只读；`face_seam::weld_face_seam` 也是纯函数式入口（入参 `&FaceSeamRow`）；
- 测试 `the_frame_survives_an_audit_unchanged` 用**内容指纹**证明：审计前后每个瓦片碰撞表征的
  `fingerprint()`（内容派生的 FNV-1a）逐位相同；`two_audits_of_one_frame_agree_field_by_field`
  再证「同一输入两遍审计逐字段相同」。

## §2 审计项与判据来源

22 项，全部是整数/位/既有闭式上的可执行等式或不等式，**没有一项是「看起来对不对」**。每项都有
最小反例测试（§3）。

| # | 违规项 | 判据 | 判据出处 |
| --- | --- | --- | --- |
| 1 | `DuplicateTile` | 帧内瓦片键两两不同 | `TileKey` 是四元组 `(face, level, x, y)`，重复即同一瓦片被提交两次 |
| 2 | `DisplayLodOutOfRange` | `display.lod <= 30` | `tile::MAX_TILE_LEVEL`，格架 `2^lod + 1` 的位宽上限 |
| 3 | `DisplayLodNotTileLevel` | `display.lod == tile.level` | 瓦片层级即 LOD；既有全部构建器都用 `2^level + 1` 采样 |
| 4 | `MorphLadderMismatch` | `display.morph().delta() == collision.heightfield().weight().delta()` | `terrain_collision_lod`：碰撞面按同一 `Q0.32` 权重烘焙，delta 不一致则 morph 中间态必然错位 |
| 5 | `NeighborDeltaExceeded` | `abs_diff(lod, neighbor_lod) <= max_neighbor_delta`（默认 1，可显式放宽到 8） | `face_geometry_seam` 把跨 face 2:1 写死为 `|Δ| ≤ 1`；`face_seam`/`dc_lod_multilevel` 允到 `FACE_SEAM_MAX_DELTA = 8`。审计默认 2:1，放宽须显式传参（见 §6） |
| 6 | `SeamUnpaired` | 每行都有配对行 | `face_seam::weld_face_seam` 的 `admit_pairing` |
| 7 | `SeamDuplicateDiverges` | 同一有向边上的两行逐位相同 | 同一条边只能有一份顶点流；两份不同即无法判定哪份被焊 |
| 8 | `SeamDeltaExceeded` | `abs_diff(coarse.lod, fine.lod) <= FACE_SEAM_MAX_DELTA (8)` | `face_seam::weld_face_seam` 的 `LodDeltaTooLarge` |
| 9 | `SeamGapExceeded` | `distance3(coarse[i], fine[map_lattice(i)]) <= max_seam_gap` | 同 `weld_face_seam` 的 `SeamGapExceedsLimit`，逐索引重走以给出定位 |
| 10 | `SeamNormalMismatch` | `dot(unit(n_c), unit(n_f)) >= min_normal_cos` | 同 `weld_face_seam` 的 `NormalMismatch`（两侧都归一化，与 weld 同序） |
| 11 | `SeamRejected` | `weld_face_seam(coarse, fine, criteria)` 必须 `Ok` | 整份委派既有 weld；本项只在「拒了但单点都说得通」时兜底（坐标/退化拒绝） |
| 12 | `SwitchTileMismatch` | 窗口 `active.tile() == outgoing.tile()` | `CollisionSwitchState::switch` 安装新面为 active、旧面为 outgoing，同瓦片才叫窗口 |
| 13 | `SwitchTileMissing` | 窗口所在瓦片在帧里 | 窗口描述「这一帧里此瓦片两侧同时在」，缺帧即无法核对 |
| 14 | `WindowRepresentationNotResident` | 帧里提交的碰撞指纹 ∈ {active, outgoing} | 窗口声明「两侧都活着」；提交第三张面说明窗口与帧不同步 |
| 15 | `DisplaySurfaceShape` | `surface.side == 2^collision.lod() + 1` | 索引对齐的前提：同索引必须是同一空间点 |
| 16 | `DisplayNotCovered` | `h_collision >= h_display`（逐索引，**无容差**） | `terrain_collision_switch`：`max(h_A, h_O) ≥ h_s` 恒成立；碰撞不低于显示 = 不踩空 |
| 17 | `DisplayExceedsBound` | `abs(h_collision - h_display) <= bound` | 窗口内 `mode.switching_bound(amplitude)` / `state.deviation_bound()`，窗口外 `mode.bound(amplitude)` / `0.0`；即 `terrain_collision_lod` §2.2 与 `terrain_collision_dc` §2.2 的闭式 |
| 18 | `NavTileMissing` | 导航源的瓦片在帧里 | `nav` 的源必须来自本帧碰撞面 |
| 19 | `NavSourceMismatch` | `kind` / `lod` / `fingerprint` 逐项相等 | `NavSource::from_representation` 的三个身份字段 |
| 20 | `NavSpacingUnsupported` | `grid.spacing_mm() == 1000` | `nav` 的格距必须与碰撞格架（1 m/格）对齐，否则采样点不是同一个点 |
| 21 | `NavSampleMismatch` | `abs_diff(nav_mm, collision_mm) <= max_nav_delta_mm` | `nav_height_mm_from_metres` 是两侧唯一的毫米换算，故断言的是一条既有等式 |
| 22 | `SampleUnavailable` | 每个被比较的样本都必须有答案 | 无答案 ≠ 通过；既有 `height_at` 把 `OutsideSurface/OutsideLattice` 折成 `Unavailable`，审计如实上报而不是跳过 |

### §2.1 为什么 16–18 项要新增显示侧高度输入

早先的设计把审计项写成「碰撞 LOD 是否等于显示 LOD」「声明上界是否等于 `mode.bound()`」「切换上确界
是否成立」「超出是否 ≤ 上界」——这些**在帧里恒真**：`lod()` 就是瓦片层级、`height_error_bound()`
就是 `mode.bound()` 导出的值、`height_at` 内部就是 `max(active, outgoing)`、`deviation_bound` 是
切换时实测的。恒真的判据没有反例，也就没有审计价值。

唯一**可构造**的主契约是 `h_collision >= h_display`（无容差）与它的上界伴随项
`|h_collision - h_display| <= bound`。它需要「显示侧逐格高度」这一个新输入，因此有
`DisplaySurface`：**没有插值**，同索引即同一格点；这正是把「比较」做成精确等式而非数值猜测的关键。

`MorphLadderMismatch`（第 4 项）随之只保留**有信息量**的那一半：比较 `delta`（姿态阶梯），不再
比较 `level`（其恒等于瓦片层级，已由第 3 项覆盖）。

## §3 反例清单（每项一条最小反例）

| 违规项 | 测试 | 反例构造（最小） |
| --- | --- | --- |
| `DuplicateTile` | `a_duplicate_tile_is_reported` | 同一瓦片压两次 |
| `DisplayLodOutOfRange` | `a_display_lod_above_the_ceiling_is_reported` | `display.lod = 31` |
| `DisplayLodNotTileLevel` | `a_display_lod_off_the_tile_level_is_reported` | level 2 瓦片配 `lod = 3` |
| `MorphLadderMismatch` | `a_mismatched_morph_ladder_is_reported` | 碰撞 delta 2、显示 delta 1 |
| `NeighborDeltaExceeded` | `a_neighbour_two_levels_coarser_is_reported` | level 3 瓦片与跨 face level 1 邻居（`|Δ| = 2`），经 `coarser_neighbor` 链在 `max_ancestor_probe = 2` 内可达 |
| `SeamUnpaired` | `an_unpaired_seam_is_reported` | 只提交一条行 |
| `SeamDuplicateDiverges` | `seam_rows_that_disagree_at_one_lod_are_reported` | 同一有向边两条 LOD 2 行，其中一条第 2 个采样偏 0.5 m |
| `SeamDeltaExceeded` | `a_seam_beyond_the_ladder_width_is_reported` | LOD 0 对 LOD 9（`|Δ| = 9 > 8`） |
| `SeamGapExceeded` | `a_seam_gap_beyond_the_limit_is_reported` | 单个粗采样偏 0.5 m，`max_seam_gap = 0` |
| `SeamNormalMismatch` | `a_seam_normal_that_turns_is_reported` | 单个采样的法线由 `[0,1,0]` 转成 `[1,0,0]`（cos = 0） |
| `SeamRejected` | `a_seam_refused_by_the_weld_is_reported` | 两行整体平移 2 km（超 `max_abs_coordinate = 1 km`），逐点 gap 仍为 0、法线一致 → 单点无法解释的拒绝 |
| `SwitchTileMismatch` | `a_switch_window_across_tiles_is_reported` | 窗口 active 在 `(1,0)`、outgoing 在 `(0,0)`，帧里提交 `(1,0)` |
| `SwitchTileMissing` | `a_switch_window_without_its_tile_is_reported` | 窗口的瓦片不在帧里 |
| `WindowRepresentationNotResident` | `a_window_whose_committed_surface_is_a_third_one_is_reported` | 窗口两侧 A/B，帧里提交第三张面 C |
| `DisplaySurfaceShape` | `a_display_surface_off_the_collision_lattice_is_reported` | 碰撞 LOD 3（9 采样）配 5 采样显示面 |
| `DisplayNotCovered` | `a_display_above_the_collision_is_not_covered` | 单格显示比碰撞高 0.5 m |
| `DisplayExceedsBound` | `a_display_far_below_the_collision_exceeds_the_bound` | 单格显示比碰撞低 0.5 m 而 bound 为 0（单向隔离：低于不会触发覆盖项） |
| `NavTileMissing` | `a_nav_grid_without_its_tile_is_reported` | 网格的源瓦片不在帧里 |
| `NavSourceMismatch` | `a_nav_grid_from_another_surface_is_reported` | 网格由另一张碰撞面构建（指纹不同） |
| `NavSpacingUnsupported` | `a_nav_grid_at_another_spacing_is_reported` | `spacing_mm = 500` |
| `NavSampleMismatch` | `a_nav_sample_off_the_collision_height_is_reported` | 单点毫米高度偏 1 mm，`max_nav_delta_mm = 0` |
| `SampleUnavailable` | `a_sample_the_surface_cannot_answer_is_reported` | 只在左下四分之一盖三角面的 DC 碰撞表征，右上角采样无答案 |

## §4 预算与 fail-closed

### §4.1 闭式

| 常数 | 值 | 何时扣 |
| --- | --- | --- |
| `AUDIT_WORK_PER_TILE` | 24 | 逐瓦片，检查前 |
| `AUDIT_WORK_PER_NEIGHBOR` | 16 | `16 × (2 + max_ancestor_probe) × 4 × N_tiles`，检查前一次性扣 |
| `AUDIT_WORK_PER_SEAM_PAIR_TEST` | 1 | 每个候选行对，`rows·(rows−1)/2` |
| `AUDIT_WORK_PER_SEAM_VERTEX` | 8 | 每个被折叠的顶点（仅 `|Δ| ≥ 1` 的配对） |
| `AUDIT_WORK_PER_SAMPLE` | 1 | 每格高度采样，**在表征自身 `work_units()` 之上** |
| `AUDIT_BYTES_PER_TILE` | 32 | 逐瓦片索引项 |
| `AUDIT_BYTES_PER_VERTEX` | 48 | 接缝顶点 |
| `AUDIT_BYTES_PER_NAV_SAMPLE` | 4 | 导航样本 |

`max_work_units`/`max_bytes` 在**检查该项之前**按闭式扣减，超限立即返回；`max_tiles`/`max_switches`/
`max_seams`/`max_vertices`/`max_samples` 在**任何工作之前**比较。**不存在「审了一半就当干净」**：
超过任一预算的返回类型是 `Err`，不是「部分报告 + 空 findings」。

合法帧（2 个 level-2 瓦片 + 1 对接缝 + 25 样本导航网格）实测：

```text
work = 2·24 + 16·(2+2)·4·2 + 1 + (158+1)·25·2 + 25 = 8 536
bytes = 2·32 + 25·4 = 164
```

`the_budget_accounting_follows_the_published_constants` 逐项重算这个闭式，所以「报告里的账」本身
也是被审计的。

### §4.2 四项计数预算各减一即拒

| 预算 | 测试 | 断言 |
| --- | --- | --- |
| `max_tiles` | `the_tile_budget_is_enforced` | `needed = 2`；`2` 干净、`1` 返回 `TileLimit { count: 2, limit: 1 }` |
| `max_samples` | `the_sample_budget_is_checked_up_front` | `needed = 50`；`50` 干净、`49` 返回 `SampleLimit { count: 50, limit: 49 }` |
| `max_work_units` | `the_work_budget_refuses_instead_of_truncating` | `needed` 取自干净帧；`needed` 干净、`needed − 1` 返回 `WorkLimit { required > limit, limit: needed − 1 }` |
| `max_bytes` | `the_byte_budget_refuses_instead_of_truncating` | 同上，`ByteLimit { required > limit, limit: peak − 1 }` |

四个测试都**先断言 `needed` 恰好干净**，再断言 `needed − 1` 被拒——「差一即拒」是双向的，既不是
「随便给小值就炸」也不是「下限有松弛」。

## §5 指纹与确定性

`TerrainLodAuditReport::fingerprint()` 是 FNV-1a over：

1. `TERRAIN_LOD_AUDIT_VERSION`（1）与 `TERRAIN_LOD_AUDIT_TAG`（`0x004e_4156_4752_4944`，防跨工具别名）；
2. 帧形状：`tiles` / `switches` / `seams` 三项计数；
3. `findings.len()`；
4. 逐条 finding 的 `code()`（1..22，稳定编号）与全部判定字段。

**不折叠**浮点测量值以外的任何可变内容；`max_display_gap` 一类的实测值以 bits 参与。确定性由三条
纪律保证：

- **记录顺序固定**：瓦片（输入序，索引 `sort_unstable` 后再按 `TileEdge::ALL` 探针）、接缝对
  （`(i, j)` 字典序）、导航单点；
- **同类只记一次**：每个 (瓦片, 类别) 至多一条 finding，故输出不依赖「后面还有多少采样也错了」；
- **纯函数**：不读时钟、不读全局、不随机、不并行。

`two_audits_of_one_frame_agree_field_by_field` 对同一 `&input` 连跑两次，逐字段比较整份报告
（含指纹）。

## §6 未完成边界（诚实标注）

1. **2:1 的放宽是显式参数，不是自动推断**。`face_geometry_seam` 把跨 face 2:1 写死为 `|Δ| ≤ 1`，
   而 `face_seam`/`dc_lod_multilevel` 允许到 8。审计默认按 2:1（`TERRAIN_LOD_AUDIT_MAX_NEIGHBOR_DELTA
   = 1`），需放宽时由调用方显式传 `max_neighbor_delta`（上限 8，超限即 `LimitsInvalid`）。审计**不
   猜**帧想用哪一套阶梯。
2. **只审「已提交的一帧」，不审历史**。它回答「这一帧对不对」，不回答「上一帧为什么对、这一帧为什么
   错」；不追踪 delta 来源，也不做时序重建。
3. **`SeamRejected` 是兜底而不是定位**。当 weld 因坐标/退化而拒、而每个采样单看都成立时，报告只给出
   这一对行，不指认具体点。
4. **不校验 `dc_lod_multilevel` 的闭式**（顶点/三角形/字节公式）。那是构建器自己的预算职责，审计
   只读成品。
5. **导线（`face_seam_normal_band`）不在审计范围**：法线带是可选后处理，帧里没有「带」的驻留表示。
6. **导航只读单张网格**。跨瓦片拼接、分量标签的全局一致性属于 `nav` 与上层，不在本切片。
7. **不做 fuzz / 不做并发审计**（无 `&mut`，天然可并行，但未验证）。
8. **接缝参数域只核「顶点位置 + 法线」两件**。`SeamParam` 定点映射本身由 `face_seam` 的
   `map_lattice` 保证；原先计划把它单列一项（`SeamParamNotRepresentable`），但该错误只在格点数
   `> 2^30` 时可能出现——那需要一行 `2^30 + 1` 个顶点（约 24 GB），任何被准入的帧都到不了，**因此
   这一项无法构造反例，已删除**，落回 `SeamRejected`（在 §2 第 11 项里如实记录）。

## §7 验证证据

- `cargo test -p prism_world_terrain --features mesh --offline`：**lib 430 passed / 0 failed**，
  集成 15 项全绿（`nav_integration` 6、`terrain_collision_lod_integration` 6、
  `terrain_collision_dc_integration` 3），合计 **445 / 445**；`--no-default-features`：**426**
  lib + 15 集成 = **441**。本切片前实测 lib 400 + 集成 15 = 415（`version/v0.1.0.md` 的 `nav`
  条目），即**新增 30 项、既有 415 项逐项不变**（未触碰任何既有测试文件）。
- `cargo fmt -p prism_world_terrain -- --check`：通过。
- `cargo clippy -p prism_world_terrain --features mesh --all-targets`：本切片两个文件 **0 条**
  告警；crate 级既有告警（`bake.rs`/`dual_contouring.rs`/`planet_*`）在本写集之外，未改。
- 无容差证据：合法帧上 50 个显示采样与碰撞面**逐位相等**（`max_display_gap == 0.0`），
  因为夹具曲面 `x·0.25 − z·0.125` 的系数全是二进制有理数，格点值在 `f32` 里精确；
  `a_display_above_the_collision_is_not_covered` 的最小改动是 0.5 m，远高于任何舍入噪声。
- 只读证据：审计前后每个瓦片碰撞表征的 `fingerprint()` 逐位相同。
- 确定性证据：同一 `&input` 两次审计**逐字段相等**（含报告指纹）。

## §8 多维质量评估（`docs/CODE_RULES.md` §12 八维）

| 维度 | 本切片的论证 | 取舍 / 未覆盖 |
| --- | --- | --- |
| 性能 | 单文件线性扫描；每项检查前按闭式扣 work/bytes，**热路径零分配**（`Vec` 仅在 `check_tiles` 建一次索引、`check_neighbors` 收集一次键表）；无锁、无 `unsafe`、无 panic 宏。合法帧实测 `work = 8 536`、`peak_bytes = 164`，其中 7 950（93%）来自碰撞表征自身声明的逐查询 `work_units()`——审计的固定部分只占 7% | 未做 benchmark；未测 release 数字（诚实标注 debug 口径）。大帧下 `check_seams` 是 `O(rows²)` 的候选对，靠 `max_seams` 上限兜住 |
| 效果 | 22 项判据全部是整数/位/既有闭式上的等式或不等式；接缝判定整份委派 `weld_face_seam`（不重造 gap/法线判据）；每个违规项都有最小反例测试；`h_collision >= h_display` 在合法帧上逐位相等 | 不能证明「既有 weld 判据本身正确」，只保证「按既有判据这一帧不合格项都报出来了」（§6.3） |
| 易用性 | 一条龙门 `audit_terrain_lod(&input)`；`TerrainLodAuditLimits::new` 有 11 个显式参数且 `is_valid()` 拒绝零/越界；报告 13 个 getter 覆盖全部计数与实测幅度，`is_clean()` 是唯一的「通过」定义；`NavSourceField::label()` 给出稳定文案 | 11 个位置参数偏长（既有 crate 惯例如此，未引入 builder）；无 doctest（crate 无 doctest 惯例） |
| 易维护性 | 单文件 2 121 行、单一职责（只读审计）；判据表写在模块头 `//!` 并与实现逐项对应；每处「为什么这样判」都有注释（尤其 §2.1 的恒真项剔除理由）；常数全部 `pub const` 且带 `///`；`no_std + alloc` | 与 `face_seam`/`nav`/`terrain_collision_*` 有天然耦合（复用其判据），这是本切片的目的而非缺陷；但既有模块改判据时本模块需同步复核 |
| 易拓展性 | 新增一个违规项只需加一个 `TerrainLodAuditFinding` 变体 + 一个 `code()` 标号 + 一处 `check_*`；`DisplaySurface`/`AuditedTile` 已为「第三种表征」留了 `RegionCollisionRepresentation` 枚举扩展点 | `code()` 编号一经发布即不可重排（进指纹），删项会留下空号或引发重编号——本切片已删掉一个不可构造项（§6.8），编号从 1..22 重排一次，此后冻结 |
| 易迭代性 | 纯新增、无 feature 门控、不改任何既有 API 语义；设计文档 + `version/` 条目同步；判据来源逐项可追到既有模块 | 预算常数是编译期常数，运行时调参需要新入口（与 `nav` 同取舍） |
| 健壮性 | 13 个错误变体、消息两两不同；`Result` 全覆盖（`§7.1`）；计数预算先检查后工作、work/bytes 先扣后检查；`checked_*`/`saturating_*` 覆盖尺寸与累加；无静默截断（超限即 `Err`）；`no_std + alloc` | 未做 fuzz；未验证并发（无 `&mut` 故天然可并行，但未测） |
| 安全 | `#![forbid(unsafe_code)]`；零 `unsafe`、零 `unwrap`/`expect`/`panic!`/`todo!`/`println!`（生产代码）；索引访问全部经 `get()`/`binary_search` 或长度已校验的 `usize::try_from`；浮点只用于既有判据复算，无 `sqrt` 以外的超越函数 | 依赖 `libm::sqrtf` 与既有 `distance3` 的取整行为；审计不复算坐标范围（委派 weld） |
