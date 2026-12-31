# 地形瓦片 LOD 选择与流送请求编排（`terrain_lod_select`）

> 状态：`SHIPPED`（`pkg/prism_world_terrain/src/terrain_lod_select.rs`；测试
> `pkg/prism_world_terrain/text/unit/terrain_lod_select_tests.rs`，27 项；无 feature 门控，`no_std + alloc`）。
> 适用引擎：`prism_world_terrain` 0.1.0（`#![forbid(unsafe_code)]`，`#![warn(missing_docs)]`）。
> 上游：`tile`（瓦片键与邻居）、`cube_sphere`（面参数化）、`lod`（屏幕误差定义）、
> `terrain_collision_lod`（FNV 折叠，指纹同源）。
> 下游：世界流送调度器（把 `loads/unloads` 直接翻成 IO）、渲染提交（只认 `frame_tiles`）、
> CI 回归（同一 `request` + 同一 `ledger` 必须得到同一 `fingerprint`）。

## §0 真实缺口

在这之前，crate 能判「一对相邻瓦片的 LOD 差能不能焊」（`face_seam`、`dc_lod_transition`、
`dc_lod_multilevel`），能判「整帧契约是否自洽」（`terrain_lod_audit`），但**没有任何模块回答“这一帧
到底该画哪些瓦片、每片画几级、该发哪些请求”**。于是每个调用方各自拼：

- 有的用相机距离直接切层级，切出来的集合不保证 2:1，只能靠 `terrain_lod_audit` 事后报错；
- 有的把 `candidate` 和 `display` 混成一个数，相机在阈值附近抖动时每帧在两级之间来回；
- 有的把「请求集合」当「显示集合」，卸载掉的对象下一帧还要重下，或者出现「显示里有一片既不在
  内存里、也不在请求里」的黑洞；
- 预算要么不设，要么静默裁剪，裁剪之后没人知道这一帧少了哪片。

本切片只做这一件事：**一个纯函数**，吃 `(config, camera, budget, ledger)`，吐一份带请求、统计、
接缝说明和指纹的计划；所有裁剪要么是显式拒绝（`Result::Err`），要么是文档化的确定性降级，绝不静默。

## §1 输入与输出

```rust
pub fn select_terrain_lod(
    request: &LodSelectRequest,     // config + camera + budget
    ledger: &TerrainLodLedger,      // 已驻留瓦片 + 显示集合 + 逐瓦片层级上限
) -> Result<TerrainLodPlan, LodSelectError>;
```

计划里有五个互相独立的集合，语义不重叠：

| 出口 | 类型 | 语义 |
| --- | --- | --- |
| `target_tiles()` | `&[TileKey]` | 误差模型要的层级（经 2:1 收敛后） |
| `frame_tiles()` | `&[PlannedTerrainTile]` | 这一帧**实际画**的瓦片，是 `target` 的一个划分 |
| `loads()` / `unloads()` | `&[TileKey]` | 流送请求，严格升序、无重复、互不相交 |
| `pending_seams()` | `&[PendingSeam]` | 帧内残留的 `Δ ≥ 2` 边界 + 解释它的在飞请求 |
| `fingerprint()` | `u64` | 上面全部内容的 FNV-1a 折叠 |

`PlannedTerrainTile` 同时给出两个层级，这是本模块的核心区分：

- `candidate_level()`：误差模型此刻**想要**的层级；
- `display_level()`：这一帧**画出来**的层级（`None` 表示这片还没进内存，只发请求不画）。

`disposition()` 用两者关系表态：`Displayed`（正好）、`HeldCoarser`（先粗着画）、
`HeldFiner`（先细着画）、`PendingLoad`（只请求）。

## §2 屏幕误差推导

几何误差取「该层级的角分辨率 × 半径」，全程整数，单位 µm：

```text
q(level) = ceil( R_mm · 1000 · (π/2) / (2^level · cells_per_edge) )
```

`π/2` 用定点比 `LOD_SELECT_HALF_PI_Q9 / LOD_SELECT_HALF_PI_Q9_ONE`，且**向上取整**，所以误差永不
被低估（低估会让画质悄悄变差，高估只会多画一片）。屏幕误差：

```text
e_milli_px = ceil( q(level) · pixels_per_radian_q16 · 1000 / distance_um )
```

`pixels_per_radian_q16` 由视口高与 `fov_y` 一次算出（`TerrainLodSelectConfig::pixels_per_radian_q16_from_fov`），
之后每帧只做整数乘除；`libm::tan` 只在配置期调用一次，不会把平台 tan 的差异带进层级选择。

`max_lod`、`cells_per_edge`、`max_screen_error_milli_px` 都在 `TerrainLodSelectConfig::new` 里校验，
越界是 `Err` 而不是静默钳制（`max_lod > 30` 才拒绝，`30` 合法）。

实测（地球 R=6 371 km、cells=8、ppr Q16.16≈1024、预算 100 000 milli-px、400 km 高度）：
相机正下方 level 5 瓦片报 **81 018 / 100 000** milli-px，level 6 会报 ~40 500（半分辨率），
所以模型停在 level 5 —— 这正是「刚好在阈值内」的那一级。

## §3 滞回：`candidate` 与 `display` 分离

阈值不是一条线，是一条带（`LOD_SELECT_BAND_NUM/DEN = 1/8`）：

- 升级：`e(display) > max · 9/8` 才允许更细；
- 降级：`e(display 的父级) ≤ max · 7/8` 才允许更粗；
- 带内：`candidate = min(display, base + LOD_SELECT_HOLD_LEVELS)`，即最多高一级，因为再往上一级
  就是 4 倍瓦片。

`LOD_SELECT_HOLD_LEVELS = 1` 的理由：一次「多高一级」是 4× 面积，两级是 16×，预算立刻破。

**实测**：相机高度在 400 km ± 20 km 之间来回 9 次，`display` 一次都没动，开关数 **0**
（测试 `hysteresis_holds_the_display_across_nine_reversals`）。同一组相机若用单阈值实现，
每次穿越都翻一次，9 次往复就是 9 次翻面。

拉近到带外时，`candidate` 立刻变成严格目标，而 `display` 只能跟着驻留走：
**level 3 → 5 用了 1 个计划**（栏板（rail）一次到位，见 §6），不会停在中间层假装在爬。

## §4 2:1 约束（正确性硬约束）

最终 `target` 集合必须满足任意相邻对的 `|ΔLOD| ≤ 1`，否则 `dc_lod_transition` / `dc_lod_multilevel` /
`face_seam` 会拿到不支持的组合。做法是显式迭代到不动点：

```text
loop {
  for tile in snapshot: 找 tile 在集合内最深相邻层级 deepest（含跨 face 的 coarser_neighbor）
  if deepest > tile.level + 1: 把 tile 拆成 4 个子瓦片（首选）; passes += 1
  if 没有要拆的: return
}
```

三个必须说清的点：

1. **迭代上界**：`max_passes = max_lod + 1`，超界返回 `ConstraintIterationLimit { passes }`，
   不会挂死。跨 face 邻居用 `coarser_neighbor`（由 owner 的父级跨边推出），不是 `neighbor().parent()`。
2. **级别上限优先于 2:1**：若某片已被 `set_level_cap` 封顶，拆它就等于画「上限说不存在」的几何，
   因此返回 `ConstraintViolation { coarse, fine }` 而不是继续拆。测试
   `a_cap_that_cannot_afford_a_ladder_step_is_refused` 用这么一对最小反例钉住：
   `(PositiveZ,1,0,1)` 与 `(PositiveZ,1,1,1)` 同级合法，`(PositiveZ,3,4,4)` 与前者 `Δ=2` 必须被拒。
3. **每帧整帧复核**：`TerrainLodPlan::verify(request, ledger)` 重算一遍划分、邻接、请求方向、接缝
   解释链；`select_terrain_lod` 内部对每一份计划都跑一次，跑不过就是 `Err`（也就没有计划）。

**实测**：稳定帧 9 个 target / 9 片画、0 次细化、0 次拆分；一次拉近才出现 21 次拆分。

## §5 剔除：宁多画，不漏画

两层剔除，都作用在**整块 AABB**上（含曲面与网格化误差）：

- 视锥：对每个平面取 AABB 里**最远**的角点，只有它都在平面内侧（退后超过 `slack`）才剔除；
- 地平线：对 AABB 最大化 `dot(unit(camera), p)`，只有整块都在 `radius² / |camera|` 之下才剔除。
  （用 `radius - slack` 会在地球尺度上把可见弧从 19.8° 缩到 1° 以内，实测会漏画整片可见瓦片。）

`slack = max(2 mm, radius / 1e6)`，覆盖 f32 方向精度与 AABB 膨胀。`tile_bounds_mm` 不是「四个角点取
min/max」——曲面上 root 瓦片的面心比角点远 √3 倍，只取角点会漏掉可见区域；它按每个轴的**精确极值**
（u/v 驱动 + 常量法向轴）求，再用 `floor/ceil` 外扩。

**保守性反例测试**：相机看向 +Z 面一点，`culling_never_drops_a_tile_the_camera_is_looking_at` 要求
该点必落在某个 `frame_tiles` 的盒子里；窄视场下 90 片里被视锥剔 44 片、被地平线剔 16 片，
被剔的没有一片含该点。

## §6 请求集合：`wanted` 与「无洞」

```text
wanted = { 每个 target }
       ∪ { 每个 target 的整条祖先栏板（parent..root）}
       ∪ { 每个 target 的 8 个同级邻居 + 每个边的 coarser_neighbor }
       ∪ { 本帧 frame_tiles }
loads   = wanted - 已驻留
retained = wanted ∪ frame ∪ frame 的 4 个子片 ∪ frame 的整条祖先栏板
unloads  = 已驻留 - retained        （既不在 wanted、也不在 display、也不在带的任何一侧）
```

三个不变量（每份计划都验）：

1. **无洞**：`frame_tiles` 是 `target_tiles` 的**划分**，任何 target 都被恰好一片 frame 覆盖；
2. **不画未驻留**：`frame` 里每一片的 `display_level` 都来自内存（`display_level()` 是 `Some`）；
3. **不卸载要画的**：`loads ∩ unloads = ∅`，`unloads` 不含任何 `display` 瓦片。

栏板（祖先链）必须整条请求，而不是只请求父级：`frame` 退回到某级祖先时，只有「中间那几级还在飞」
才能解释这个落差；否则落差永远修不好，就只能在「画不支持的组合」和「摆一个洞」之间二选一。

**`pending_seams` 的真实语义**（`SHIPPED` 但边界要说清）：它是**过渡期通道**。当 `frame` 里出现
`Δ ≥ 2` 边界时，必须有一份在飞请求落在粗侧祖先栏板上，`verify` 才放过；否则整份计划被拒
（`ConstraintViolation`），上屏的仍是上一帧的好数据。测试
`a_broken_rail_is_refused_instead_of_drawn_as_a_seam` 把栏杆拔掉一级，断言的就是这条：宁可拒绝，也不
把 `Δ=2` 交给 `dc_lod_transition`。稳定帧里 `pending_seams` 恒为空（实测 `seams 0`）。

**实测（冷启动基准帧）**：`targets 9 / frame 2 / loads 44 / unloads 0 / splits 21 /
coverage_merges 8 / visited 90 / culled_frustum 44 / culled_horizon 16 / work 4166`；
`apply` 之后 `inserted 44, removed 0, displayed 2, resident 50`。

## §7 预算语义

四个预算，四个维度，每次消耗都先记账后动手（`WorkMeter`）：

| 预算 | 计入什么 | 越界结果 |
| --- | --- | --- |
| `max_tiles` | `frame` 片数 | `BudgetExceeded { dimension: Tiles, required, limit }` |
| `max_requests` | `loads + unloads` 条数 | `BudgetExceeded { dimension: Requests }` |
| `max_transitions` | 与上一帧不同的显示区块数 | `BudgetExceeded { dimension: Transitions }` |
| `max_work` | 访问/邻居/配对/请求的加权工作量 | `BudgetExceeded { dimension: Work }` |

约定：**只拒绝、不裁剪**。四条各有一个「比需求少 1」的测试，且都断言拒绝前后
`ledger.fingerprint()` 不变（失败的计划绝不半应用）。没有「静默降级」分支；唯一的确定性降级是
`HeldCoarser`（先画粗的），而它是**画得更多**而不是更少，并且明确写进 `disposition`。

`TerrainLodLedger::apply(&plan, request)` 先整份复核再一次性提交：先摘 `unloads`、再装 `loads`、
最后整体重写 `displayed` 位，返回 `LedgerReceipt { inserted, removed, displayed, resident_after }`。

## §8 确定性论证

- **无浮点比较参与决策**：层级选择只用 `i64`/`i128` 整数（`screen_error_milli_pixels_ceil`、
  `geometric_error_um`）。`f64` 只出现在几何上（AABB、视锥平面、地平线），只做**保守方向的比较**
  （取最远角点 / 最大点积），误差方向恒定，不会翻层级。
- **无哈希序**：所有集合是 `BTreeSet`/`BTreeMap`，`loads/unloads/target/frame` 都按 `TileKey` 的
  `Ord` 输出，顺序与插入次序无关。
- **无时钟、无随机、无全局态**：`Planner` 的全部输入是 `(config, camera, budget, ledger)`，
  `WorkMeter` 只是计数器。
- **指纹**：`TERRAIN_LOD_SELECT_TAG` + 版本 + 配置 + ledger + 全部出口，用
  `terrain_collision_lod::{fold, FNV_OFFSET}` 折叠（与碰撞侧同源）。

**实测**：同一请求跑两遍，`frame fingerprint 33be6cb5ed1a8b74`（2 片）与整份
`plan.fingerprint()` 完全一致；收敛后 `ledger.fingerprint() == e041a78ecb1e0975`。

## §9 失败模式表

| 症状 | 现在的行为 | 出口 |
| --- | --- | --- |
| 相机在行星内部 | 拒绝 | `LodSelectError::CameraInsidePlanet` |
| 相机/朝向含 NaN/Inf | 拒绝 | `LodSelectError::NonFinite` |
| 半径 ≤ 0 或 > 1e12 mm | 拒绝 | `RadiusOutOfRange { radius_mm }` |
| `face_count != 6` | 拒绝 | `UnsupportedFaceCount { faces }` |
| `cells_per_edge` 0 或 > 256 | 拒绝 | `CellsPerEdgeOutOfRange { cells }` |
| `max_screen_error ≤ 0` | 拒绝 | `MaxScreenErrorOutOfRange { milli_px }` |
| `pixels_per_radian ≤ 0` | 拒绝 | `PixelsPerRadianOutOfRange { q16 }` |
| `max_lod > 30` | 拒绝 | `MaxLodOutOfRange { max_lod }` |
| 2:1 迭代超界 | 拒绝（不是死循环） | `ConstraintIterationLimit { passes }` |
| 上限封死、无法拆以满足 2:1 | 拒绝 | `ConstraintViolation { coarse, fine }` |
| 四个预算之一越界 | 拒绝，ledger 不变 | `BudgetExceeded { dimension, … }` |
| 计划内部自相矛盾（重叠/请求方向错/接缝无解释） | 拒绝 | `OverlappingTiles` / `DisplayOverlap` / `ConstraintViolation` |

## §10 未做完的边界（诚实清单）

1. **`pending_seams` 几乎不可达**：栏板整条请求之后，一个「粗侧驻留、它的父级却在飞」的状态只可能
   来自外部手工改动 ledger。当前实现把它当防御通道（有解释才放过，否则拒绝），没有构造出稳定的
   可观测案例；如果将来要做「半帧渐进上屏」，这里需要重新设计。
2. **帧划分只做「能拆就拆、不能拆就退」**：`insert_partition` 在某个粗片子的 4 个子片没全驻留时，
   会把该粗片下已画细片整体回退到粗片（计入 `coverage_merges`）。这在数值上安全（无洞），但一次
   回退会吃掉最多 4 片细节。没有做「只回退冲突的那个子片」的局部解。
3. **不做请求排序/优先级**：`loads` 只按 `TileKey` 升序，几何上由近到远、空间上按面与格子排，
   没有按相机距离/屏幕误差做优先级（流送端若需要，应在外部排序，别改这份顺序，否则指纹不稳）。
4. **不做跨帧预算结转**：每帧独立算，没有「上一帧没花完的预算」概念，也没有带宽速率限制。
5. **2:1 只在同一 `target` 集合内收敛**：如果调用方给的 ledger 里已经存在不合法的显示集合，
   计划不会去修复它，只会让 `apply` 在 `DisplayOverlap` 处拒绝。
6. **不支持非 6 面**：`face_count` 只接受 6；立方球以外的参数化要另开模块。
7. **`max_lod = 30` 时的工作量**：理论上界仍在预算内，但极深的 cap 组合没有做压力测试（只有
   `a_cap_that_cannot_afford_a_ladder_step_is_refused` 一条）。

## §11 八维质量评估

| 维度 | 评价 | 证据 | 代价 |
| --- | --- | --- | --- |
| 性能 | 中上 | 基准帧 4 166 work units / 90 片访问 / 0.02 s 跑完 27 项测试；`libm` 只在配置期算 tan | 每帧重新遍历四叉树，没有增量缓存 |
| 效果 | 好 | 阈值实测 81 018/100 000；9 次往复 0 次开关；稳定帧 0 接缝 | 带外拉近是 1 个计划直接到位，没有渐进动画 |
| 易用性 | 好 | 一个函数 + 一个 ledger；`apply` 返回回执；错误带 `dimension/required/limit` 三元组 | 调用方要自己维护 ledger 生命周期 |
| 可维护 | 中上 | 单文件自洽，常量全部带理由注释，`verify` 每帧自检 | 文件较大（约 2 600 行），内部 `Planner` 有 11 个方法 |
| 可扩展 | 中 | `set_level_cap` 已留成「外部视角限制」的口子；`LodSelectFrustum::from_half_spaces` 可接任意裁剪体 | 请求优先级、带宽模型都未内置 |
| 可迭代 | 好 | 指纹 + 版本号 + `TERRAIN_LOD_SELECT_TAG`，改语义必然改指纹 | 指纹一变，下游缓存全失效（设计如此） |
| 健壮性 | 好 | 12 类拒绝路径；退化输入全部显式拒绝；预算只拒不改 | 拒绝即整帧不更新，没有「画一半」 |
| 安全性 | 好 | `#![forbid(unsafe_code)]`，无 `unwrap/expect/panic`，全整数决策，无全局态 | 无 |

## §12 测试分布（27 项，全绿）

| 关注点 | 项数 | 代表用例 |
| --- | --- | --- |
| 误差模型/阈值边界 | 4 | `geometric_error_halves_with_every_level`、`screen_error_rounds_up_and_never_hides_a_pixel`、`one_milli_pixel_over_the_threshold_asks_for_one_level_finer` |
| 滞回 | 2 | `hysteresis_holds_the_display_across_nine_reversals`（9 次往复 → 0 开关）、`a_pull_in_outside_the_band_reaches_the_target_level` |
| 2:1 阶梯 | 2 | `the_minimal_two_to_one_counterexample_is_refused`、`the_frame_keeps_the_two_to_one_ladder_with_a_bounded_pass_count` |
| 邻接/接缝 | 2 | `adjacency_refuses_containment_and_corner_contact`、`a_broken_rail_is_refused_instead_of_drawn_as_a_seam` |
| 剔除保守性 | 3 | `culling_never_drops_a_tile_the_camera_is_looking_at`、`the_horizon_mask_removes_the_far_side_and_keeps_the_near_one` |
| 无洞/请求集合 | 3 | `the_frame_is_a_partition_of_the_target_without_holes`、`requests_are_sorted_unique_and_land_on_the_correct_side`、`a_cold_start_draws_the_coarsest_cover_and_requests_the_chain` |
| 收敛 | 1 | `applying_every_request_converges_to_the_target` |
| 预算（四条各一） | 4 | 每条都是「需求 −1 必拒、ledger 指纹不变」 |
| 确定性 | 1 | `two_runs_produce_identical_plans_and_fingerprints` |
| 退化输入/相机在行星内 | 2 | `degenerate_configurations_are_refused_not_clamped`、`a_camera_inside_the_planet_is_refused` |
| 层级上限 | 2 | `a_level_cap_limits_the_target_level`、`a_cap_that_cannot_afford_a_ladder_step_is_refused` |
| 实测基准 | 1 | `measured_reference_frame`（本文件所有数字的来源） |

全 crate：`cargo test -p prism_world_terrain --features mesh --offline` → **575 通过 / 0 失败**
（基线 548 + 本模块 27）。`cargo fmt -p prism_world_terrain -- --check` 零差异；
`cargo clippy -p prism_world_terrain --features mesh --offline --lib` 对本文件 0 警告
（crate 内另有 9 条既有警告，未触碰）。
