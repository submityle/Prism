# 地形层级 Z 缓冲（HZB，ABI v1）

## 状态

`terrain_cull.wgsl` 的遮挡规则原先只吃一张**单层最近深度**的网格：
`occluders[row + x]` 是这一格已记录遮挡体里最近的那个深度，于是
`worst < near_depth` 就成了「被挡住」。这在两种情况下会失效：

1. **只能表达一层覆盖**。一格只能记「最近的那个遮挡体」，回答不了「这一格里
   最远的遮挡体有多远」——而这正是判断「一个跨多格的 tile 是否整体落在遮挡体
   之后」需要的量。缺了它，跨格 tile 只好退回不剔（过度保守、漏剔）。
2. **无法在多级之间复用结论**。屏幕分辨率越高，单层网格就越贵；想用粗一层
   换便宜查询，就必须有「粗格覆盖的所有细格」的规约结果，而单层网格没有。

本模块把这张单层网格升级成**真正的层级 Z 缓冲**：从深度源建 mip 链，每级每格
存 **near（最近）与 far（最远）两个 u32 深度**，逐级规约由 GPU compute kernel
完成，主机不回读整图。`terrain_cull.wgsl` 新增一个消费该链的候选入口，原入口
保持原样（无 HZB 时的既有路径）；`src/terrain_occlusion.rs` 的角空间金字塔继续
作为无 GPU 时的回退先验。

已实现：`src/terrain_hzb.rs`（布局 / 链 / 查询 / 预算 / 计数）、
`src/terrain_hzb/stage.rs`（设备侧链缓冲 + 逐级规约管线 + 读回）、
`src/shaders/terrain_hzb.wgsl`（规约核）、`terrain_cull.wgsl` 的
`terrain_cull_candidates_hzb_main` 入口与 binding 5、
`terrain_cull::{GpuTerrainCull::new_with_hzb, dispatch_packed_hzb, terrain_cull_routed_with_hzb}`、
`text/reference/terrain_hzb.rs` 整数孪生、`text/unit/terrain_hzb.rs` 24 项、
`text/integration/terrain_hzb_gpu.rs` 6 项（Apple M2 实卡）。

帧计划侧：`src/planet_terrain_hzb.rs`（米制↔深度字换算、逐 tile 矩形、feed、
帧内计数）与 `planet_terrain_frame::plan_planet_terrain_frame_with_hzb`
（消费上一帧读回的链，主机角空间金字塔作回退）；既有
`plan_planet_terrain_frame` / `plan_planet_terrain_frame_occluded` 的签名与行为不变。
`text/unit/planet_terrain_hzb.rs` 12 项、`text/unit/planet_terrain_hzb_frame.rs` 15 项、
`text/integration/planet_terrain_hzb_frame_gpu.rs` 3 项（Apple M2 实卡）。
未实现见「未完成边界」。

## 布局

深度源是 level 0 的 `cells = [w, h]` 网格，一格 8 字节：`near` 在前、`far` 在后。

```
cells_at(l)  = (cells + 2^l - 1) >> l           // 每级向上取整，最少 1
levels       = ceil_log2(max(w, h)) + 1          // 一级更粗就减半，直到 1 格
offset(l)    = Σ_{k<l} cells_at(k)[0] * cells_at(k)[1]
字数         = 2 * Σ_l cells_at(l)[0] * cells_at(l)[1]
```

整条链是**一个扁平的 `array<u32>`**（不是每级一个缓冲）：这样规约核只需要一次
绑定、一次 `queue.write_buffer` 就能种下整个 level 0，级别之间也不存在绑定
数量随层级增长的问题。指针算术与核内 `hzb_level_offset` 完全一致。

地址：`offset(l) + 2 * (y * cells_at(l)[0] + x)`，即 `[+0] = near`、`[+1] = far`。

`[8,8]` → 4 级、170 字、680 B；`[64,64]` → 7 级、10922 字、43688 B。

空格的语义是**两个极值都填 `TERRAIN_HZB_DEPTH_FAR`**（`u32::MAX`）。深度约定与
`terrain_cull.rs` 一致：数值越小越近。

## 规约：为什么每级要存两个极值

```
near(parent) = min over children of near(child)
far(parent)  = max over children of far(child)
```

`near` 是**可证明可见**的证据：这个矩形里最近的遮挡体就在这个深度，任何比它更
近的东西都还没被挡。`far` 是**可证明被挡**的证据：矩形里最远的遮挡体也只到这里，
任何比它更远的东西一定被盖住。

两条极值各自单调、各自只能朝保守方向退化，所以规约是幂等且确定的（同一输入两次
构建逐字节相同，见证据 5）。

关键性质：**一个没记录过的孩子会把 `far` 拉到 `DEPTH_FAR`**（`max(FAR, x) = FAR`），
于是任何包含空格、不够完整的矩形都永远剔不掉——这与既有单元测试
`an_unrecorded_cell_disables_the_cull` 的语义严格一致：不完整的覆盖不能当证据。
而同一个孩子的 `near` 仍然是「已记录部分里最近的」，所以「可见」结论照样成立。

## 查询规则（保守性）

给定屏幕矩形 `[min, max]` 与候选的最近深度 `near_depth`：

```
if min > max or max >= cells: 不剔（越界＝没有证据）
for l in 0 .. levels:
    w = (max.x >> l) - (min.x >> l) + 1;  h 同理
    if w * h > TERRAIN_HZB_QUERY_CELLS: continue        // 这一级太细，换更粗的
    nearest  = min over 该级覆盖的 ≤4 格 of near
    farthest = max over 该级覆盖的 ≤4 格 of far
    if nearest >= near_depth: return 不剔               // 已证明这一块是空的
    return farthest < near_depth                        // 严格小于才剔
return 不剔
```

三条性质，逐条可证：

1. **只有 `farthest < near_depth` 才剔**。`farthest` 是矩形内最远遮挡体的上界，
   它严格小于候选最近点意味着矩形里每一个遮挡体都严格更近——整块被盖住。
2. **`<=` 不剔**。等深度时几何可能共面，共面不算「被挡住」；这也让设备规则比
   主机规则**严格一档**（主机在 `blocked <= nearest` 时就剔），因此设备结果只能
   是主机结果的子集，不能更激进。
3. **早退是纯捷径**。`nearest >= near_depth` 时函数返回「不剔」，而同一情形下
   末尾的 `farthest < near_depth` 也必然为假（`farthest >= nearest >= near_depth`），
   所以早退不改变任何答案，只是省掉几次读取。

`w * h > 4` 就 `continue`：每级最多折 4 格，是「一次查询最多 4 × levels 次读取」
的硬上界，也是 `TerrainHzbBudget` 计量查询成本的依据。

核内（`terrain_cull.wgsl::hzb_fully_occluded`）与主机
（`TerrainHzbChain::occludes`）是同一套规则逐行对照实现，`text/reference/terrain_hzb.rs`
是第三份独立实现：三者同场景同答案（见证据 3、证据 2）。

## 与主机角空间金字塔的对照

`src/terrain_occlusion.rs` 在**相机角空间**逐级栅格化遮挡体的凸锥轮廓，每格存
一个 `blocked_depth`（0 表示无声明），查询时从细到粗找第一个能覆盖球投影的格：

```
if blocked > 0.0 && nearest >= blocked: occluded        // 注意含等号
```

两条路径的**证据口径不同**，所以只能比较结论而不能比较数字：

- 主机的粗级结论比它自己的细级更松（4 角锥栅格除以该格最小前向余弦），粗格
  `blocked` 是该格里所有锥的最大值再放大——所以主机在粗级上剔得**更多**。
- HZB 的 `far` 是真规约：粗格的 `far` 恰好是细格 `far` 的最大值，没有任何放大。
  因此凡 HZB 判「被挡」的矩形，主机在同一矩形上也必然判「被挡」，反之不然。
- 等深度那一档，主机剔、HZB 不剔（规则 2）。

实测（`the_hzb_cull_set_is_a_subset_of_the_host_plan_per_tile`，level-0 单格矩形，
32 个候选）：设备剔 8 个、主机剔 8 个，逐 tile 完全一致；`device_only = 0`。
更细的对照在单元测试 `every_angular_cell_the_host_culls_is_also_culled_by_the_chain`
里对每个角空间格取 `near ∈ {word-1, word, word+1}` 三点探针：`device_only == 0`，
`host_only` 恰好等于「等深度」的那一档。

## 接线

**cull kernel**：新增入口 `terrain_cull_candidates_hzb_main`，与既有
`terrain_cull_candidates_main` 共用 20 字节记录写入器 `emit_record`、共用 frustum /
距离 / LOD / 屏幕误差四条规则（`culls_without_occlusion`），只把遮挡规则换成
`hzb_fully_occluded`。布局参数走 uniform 第 8 行（`TerrainCullConfig::pack`
本来就把第 8 行清零，`TERRAIN_HZB_LAYOUT_ROW = 8` 因此不占新空间）：
`(hzb_base_x, hzb_base_y, hzb_levels, 0)`，`levels == 0` 表示没有链。
链在 `@group(0) @binding(5)`（`array<u32>`，只读）。

既有 5 个绑定与既有两个入口**一字未改**，所以旧布局、旧管线的字节账本
（`text/unit/terrain_cull.rs::the_byte_budget_accounts_for_every_buffer` 钉死的
`candidates*64 + records*20 + occluder_cells*4 + 144 + 4 + (records*20+4)`）保持不变：
HZB 自带一套预算类型，不挪用旧的字节模型。新增的 `HzbStage` 只在
`GpuTerrainCull::new_with_hzb` 里创建，`GpuTerrainCull::new` 完全不受影响。

**host 侧回退**：`terrain_occlusion.rs` 一行未动。无适配器 / 软件适配器 / 设备故障
三条路径仍然返回 `TerrainCullOutcome::CpuFallback`，携带主机计划
（`terrain_cull_plan_from_packed`），其遮挡结论来自角空间金字塔。

**规约 dispatch**：`GpuTerrainHzbChain::record_reduce` 在候选趟之前，按级别逐个
`compute pass`（每级一条管线，`level` 是 pipeline-overridable constant），
每个 pass `entries.div_ceil(64)` 个 workgroup。级别数固定，所以一帧的 dispatch 数
在链建好时就已知，不需要运行时循环判断。

## 预算与失败关闭

```
TerrainHzbBudget { max_levels, max_queries, max_chain_bytes }
bytes_for(cells, queries) -> TerrainHzbAdmission
admit(queries, layout)    -> 依次检查 级别数 → 查询数 → 字节数
```

`TerrainHzbAdmission` 里的账目是 `chain_bytes`（链本身）与 `staging_bytes`
（读回缓冲，等长），`total_bytes = 2 * chain_bytes`。
`reduce_dispatches = levels - 1`，`reduce_threads` 按 64 向上取整到 workgroup。

`GpuTerrainCull::new_with_hzb` 的顺序是**先剔预算、再剔 HZB 预算、最后才碰设备**：
两个 `admit` 都在任何 `create_buffer` 之前，所以任一预算差一即拒时设备上一个缓冲
也没被创建（`TerrainHzbCounters::stages_built == 0` 就是这件事的可观测证据，
`stages_refused` 记拒绝次数）。`terrain_cull_routed_with_hzb` 在设备不可用的分支
之前就做完两个 `admit`，因此降级路径也不会偷偷跳过预算。

路由入口的签名是

```rust
pub fn terrain_cull_routed_with_hzb(
    context: Option<&GpuContext>,
    config: &TerrainCullConfig,
    candidates: &[TerrainCullCandidate],
    occluders: &[u32],
    budget: &TerrainCullBudget,
    hzb_budget: &TerrainHzbBudget,
    ledgers: &mut TerrainCullHzbLedgers<'_>,
) -> Result<TerrainCullOutcome, TerrainCullError>
```

两个账本（`TerrainCullCounters` 与 `TerrainHzbCounters`）打包成
`TerrainCullHzbLedgers { cull, hzb }`：一次路由两边都要记账，绑在一起传既让调用方
看得出「这两个计数器必须一起给」，也把参数个数留在可读范围内。

## 帧计划接线（一帧延迟 + 回退）

`planet_terrain_frame` 现在有两个遮挡来源：既有
`plan_planet_terrain_frame_occluded` 保持原签名与原行为（只吃角空间金字塔），
新增入口 `plan_planet_terrain_frame_with_hzb(input, residency, frame_index, hzb)`。

`src/planet_terrain_hzb.rs` 是这条接线唯一的胶水：

- `TerrainHzbDepthScale::new(units_per_meter)`：把米制深度换算成链深度字的**唯一**
  声明。`depth_word` 用 `f64::from(meters) * f64::from(units_per_meter)` 再
  **向下取整**，对 `<= 0` 与非有限输入返回 0，并把结果钳在
  `TERRAIN_HZB_DEPTH_FAR - 1`（绝不给空单元哨兵）。
- `PlanetTerrainHzbTile { tile, min, max, nearest_meters }`：一个 tile 在本帧链里的
  level-0 cell 闭区间，以及它的**最近**米制深度下界。
- `PlanetTerrainHzbFeed<'a>`：`chain` + `depth` + `rendered_frame` +
  `rendered_camera` + `tiles`（按 `TileKey` 升序）+ `host`（主机先验，可缺）。
- `PlanetTerrainHzbStats { queries, answered, occluded, degraded, level }`：本帧两项
  可校验信息——`level` 是**产生证明的最细层级**（本帧没有证明时为 `None`），
  `degraded` 是「因为 HZB 过期/缺失而退回主机先验」的候选数。

### 一帧延迟

链是**上一帧**的深度。`is_fresh_for(frame_index, camera)` 要求
`rendered_frame.checked_add(1) == Some(frame_index)` 且 `rendered_camera == camera`，
两个判据都按相等比较：早一帧、晚一帧、跳帧、换相机、计数器回绕全部判 stale。
不满足就**不查询**（`queries == 0`），每个进入遮挡规则的候选 `degraded += 1`。

### 回退（只可能漏剔）

降级只在「链无法回答」时发生：stale、候选没有矩形、或 `occludes` 找不到能折叠的
级别。降级后按 `feed.host` 回答；`host` 为 `None` 时**保留**该 tile。

反过来，链一旦回答就**是权威**：链给出 `proved_visible` 时不再问主机先验，即使
主机先验会剔。这是保守性的核心——两份证据取「更保留」的一侧，而不是取并集。
主机先验的相机不匹配仍是硬错（`OcclusionCameraMismatch`，调用方矛盾）；链的相机
不匹配只降级（正常的一帧延迟）。

### 为什么这样换算是保守的

`occludes` 的判据是 `farthest < near_depth`（严格小于）。`near_depth` 由
`nearest_meters` 换算而来，向下取整保证 `near_depth <= units_per_meter * nearest`：

- 真值落在 `[near, near+1)` 字区间内，取 `near` 只让阈值**更小**，
  `farthest < near_depth` 更难成立 → 只可能漏剔。
- 若改成向上取整，一个深度恰好等于阈值的 tile 会被判成「严格更远」而误杀。
  `text/unit/planet_terrain_hzb.rs::rounding_up_would_cull_a_tile_the_floor_keeps`
  钉住反例（8.8 → 8 不剔，9 剔），帧级同样有
  `the_floored_depth_word_is_what_keeps_an_equally_near_tile`。
- 钳到 `FAR - 1` 而不是 `FAR`：`FAR` 是「这一格没有几何」的哨兵，把真实远深度
  写成它会与「无几何」混淆；宁可少一位。
- 矩形本身也是保守的：`min`/`max` 允许放大（覆盖更多格），`occludes` 用 `far` 的
  max 折叠，放大只会让 `farthest` 更大或不变，仍然不会误剔。

### 预算与不变式

- 每个进入遮挡规则的候选恰好计 1 次 `occlusion_queries`，**与最终由谁回答无关**：
  降级不会白拿第二次查询。`max_occlusion_queries` 差一即
  `OcclusionQueryBudgetExceeded { queries, limit }`，拒绝时不产出任何图。
- 既有不变量不变：`candidates == culled_frustum + culled_distance + culled_lod +
  culled_occlusion + admitted`（`stats.partitions()`）；`hzb.*` 是纯计数器，不参与分账。
- 同一输入两遍调用逐字段相同：`tiles` 的二分查找只读，`hzb.level` 取 min 可交换，
  `feed` 的全部状态都在 `&` 后面。
- 空帧合法：`candidates` 为空时 `hzb` 全零、0 pass。

### 校验与失败关闭

`plan_frame` 在消费 `feed` 之前先 `validate_hzb_feed`：每项 `is_well_formed()`
（`min <= max`，`nearest_meters` 有限且非负），`tiles` 严格按 `TileKey` 升序且不重复。
乱序会让二分查找静默漏格，把「查不到」变成错的结论，所以是硬错
（`UnsortedHzbTiles` / `DuplicateHzbTile` / `InvalidHzbTile`），不是降级。

## 验证证据

- `cargo test -p prism_world_gpu --features planet_terrain_rhi --offline`：
  **574 passed / 0 failed / 30 个 target**（上一版 **544 / 29 个 target**，本切片
  净 +30 全部为新增：`planet_terrain_hzb` 12 项、`planet_terrain_hzb_frame` 15 项、
  集成 target `planet_terrain_hzb_frame_gpu` 3 项）。
  `PRISM_REQUIRE_GPU=1` 下同一条命令同为 **574 passed / 0 failed**。既有 target 计数未变；
  对既有代码的改动只有 `src/planet_terrain_frame.rs` 的加法（`stats.hzb`、三个错误
  变体、新入口，既有字段与两入口语义不变）、`src/lib.rs` 的模块声明与重导出、
  `Cargo.toml` 的一个新 `[[test]]`；`cargo fmt --check` 与 clippy 对本切片四个文件
  零诊断。
  `wgsl_compile::terrain_cull_uses_only_integer_arithmetic_and_the_declared_binding_abi`
  随新入口把入口数从 2 改成 3、绑定集从 5 扩到 6（binding 5 只读），其余断言不动。
- `PRISM_REQUIRE_GPU=1 cargo test ... --features planet_terrain_rhi --offline`
  在 Apple M2 / Metal（`IntegratedGpu`）上 7 项全部真实执行（无适配器/软件适配器
  都会让 `PRISM_REQUIRE_GPU=1` 失败而不是跳过）。
- **证据 1（保守性反例）**：`[4,4]` 网格、`occluders[0] = 100`、`occluders[1] = 300`，
  候选矩形 `[0,0]-[1,0]`、`near_depth = 200` → 设备 `plan.draw_count == 1`（照画）。
  正确的 `far` 折叠是 `max(100, 300) = 300 > 200`，所以不剔；若把极值折成
  「存在一个更近的遮挡体就该剔」（min 折叠），这里会算出 100 而误剔。单元测试
  同样钉住 `verdict.nearest < near_depth` 且 `!verdict.occluded`，粗级（经祖先格，
  `far` 被空格毒化成 `DEPTH_FAR`）仍然不剔。
- **证据 2（与 host 对照，逐 tile）**：`[8,8]`、32 个候选（其中 16 个带 level-0
  单格矩形，`near_depth = 300 + index`）。设备剔 **8** 个（tile 0, 2, 4, …, 14，
  即偶数位、带单格矩形、落在近带 `depth ≈ 10..16` 的那批），主机剔 **8** 个
  （同一批），`device_only = 0`；奇数位没有矩形、tile 16..31 的矩形落在
  `depth ≥ 500` 的远带，两侧都保留。角空间
  逐格对照（`every_angular_cell_the_host_culls_is_also_culled_by_the_chain`）：
  `device_only = 0`，`host_only` 全部落在等深度探针上。
  真机侧的同一对照（`the_device_cull_set_is_a_subset_of_the_angular_pyramid`）用
  `TerrainOcclusionPyramid::footprint` 给每个探针取主机自己会用的 level-0 矩形，
  主机与设备因此看同一格、同一个 `blocked`：`[32,32]` 网格上 **510 个探针**
  （0 跳过）分三类（`nearest = blocked+5` / `blocked` / `blocked*0.5`），
  设备剔 **180**、主机剔 **327**、**`device_only = 0`**、`host_only = 147`，
  且 147 个全部是「等深度」（`flush`）那一类——设备与主机的差别恰好只有
  `far < near` 与 `blocked <= nearest` 的等号，一个是「严格更保守」，而不是更激进。
  该测试同时断言关闭遮挡规则后 510 个探针一个不少，确保比较的是遮挡而非视锥。
- **证据 3（真机逐位）**：`[8,8]` → 4 级 / 170 字 / 680 B / 3 次规约 dispatch；
  `[64,64]` → 7 级 / 10922 字 / 43688 B / 6 次规约 dispatch。两级规模的整条链读回
  与 `text/reference/terrain_hzb.rs` 的整数孪生**逐字、逐字节相同**（0 处差异）。
  候选趟 / 压缩趟的记录与 `terrain_cull_reference` 逐字节相同（既有 8 项 legacy
  测试未改、仍全绿）。
- **证据 4（规模与剔除率）**：`[64,64]`、256 个候选 → **8 次 dispatch**
  （6 次规约 + 候选 + 压缩），链 43688 B、staging 43688 B、HZB 合计 87376 B，
  剔除侧缓冲 43160 B，设备总计 **130536 B**；同一批次关掉遮挡规则是 41 个 draw，
  开 HZB 是 **20 个 draw**，剔除率 **0.512**。
- **证据 5（确定性）**：同一 stage 两次 `dispatch_packed_hzb_raw`，记录+计数读回
  `bytes` 全等、链字全等；链构建本身两次构建也逐字相同。
- **证据 6（预算失败关闭）**：取准入值（级别数 5 / 查询数 8 / 字节数精确值）先跑通
  一次（`stages_built == 1`），再把三个上限各减一：分别命中
  `LevelCountExceedsBudget` / `QueryCountExceedsBudget` / `ChainBytesExceedBudget`，
  且 `stages_built == 0`、`stages_refused == 1`、`counters.total() == 0`、
  直接调 `GpuTerrainCull::new_with_hzb` 同样报错——设备缓冲未被创建。
- 全整数：两个 naga 门禁（`text/unit/terrain_hzb.rs` 内）断言规约核与 cull 核
  零 f32/f64 标量、零矩阵、零原子、零浮点字面量，且绑定集/入口名/workgroup 与
  Rust 侧常量一致。
- **证据 7（帧计划：设备链 vs 主机先验）**：Apple M2 / Metal 真机，`[8,8]` 链
  （第 0 行深度 10，其余 900）经 `GpuTerrainCull::new_with_hzb` +
  `dispatch_packed_hzb_raw` 写出后读回，四个候选各带一格 level-0 矩形
  （`near_depth = 300`，`units_per_meter = 1.0`）：帧计划
  `queries = 4 / answered = 4 / occluded = 2 / degraded = 0 / level = Some(0)`，
  `culled_occlusion = 2`、`admitted = 2`，且与用 `TerrainHzbChain::build` 在主机上
  重建的同一条链给出的 `stats` 与 `selection` 逐字段相同
  （`the_frame_plan_consumes_the_words_a_device_reduction_wrote`）。同一条链规划两遍，
  `stats` 与 `selection` 全等（`two_plans_from_one_device_chain_are_identical`）。
- **证据 8（帧计划：过期降级）**：同一条 frame-0 链用来规划 frame 4 →
  `degraded = 4`、`queries = 0`、`occluded = 0`、`culled_occlusion = 0`、
  `admitted = 4`；与不带遮挡源的 `plan_planet_terrain_frame` 相比
  `admitted / draws / command_count / buffer_bytes / selection` 全等，而
  `occlusion_queries` 后者为 0、前者为 4——降级不解费
  （`a_stale_device_chain_is_never_trusted`）。单元侧另有「HZB 与 host 先验结论
  相同」「host 会剔而设备不剔（保守反例）」「设备已证明可见时不采信 host 剔除」
  「无 host 先验时过期链一个都不剔」四组，见 `text/unit/planet_terrain_hzb_frame.rs`。
- **证据 9（预算与不变式，帧侧）**：`max_occlusion_queries` 差一即
  `OcclusionQueryBudgetExceeded { queries: 2, limit: 1 }`，再差一到
  `{ queries: 1, limit: 0 }`；拒绝走 `Err`，帧计划不做任何写入，与既有 host 路径
  的失败关闭语义一致。空帧（`candidates` 为空 + 有链）`command_count == 0`、仍然
  是 0 pass；`stats.partitions()` 在有 feed / 无 feed / 空帧三类新单元测试里都被
  直接断言。

## 未完成边界

- **深度源仍是 level-0 网格**。真正接渲染管线时，level 0 应由深度预处理 pass 从
  深度附件直接写出，而不是主机展开 `seed_words` 后 `write_buffer`。当前阶段主机
  种子只用于测试与工具路径，接口（`upload_seed`）已经按「一次写入整级」设计。
- **没有跨帧复用**。链每帧从头规约。深度金字塔通常可以增量更新（只重算被改动的
  格子及其祖先），但增量更新会引入跨帧状态与「何时失效」的判定，留给下一阶段。
- **多级同时查询未做**。当前查询在第一个「覆盖格数 ≤4」的级别就返回；更聪明的
  做法是比较多个级别的证据强度，但那需要一个代价模型，本阶段不做。
- **不做重投影**。链不按新相机重新投影：换相机即降级，没有「用上一帧的深度重投影
  到这一帧」的近似。
- **不做跨帧老化**。只有「恰好上一帧」可用，`frame_index - 1` 之外一律降级；没有
  多帧混合、没有 TAA 式复用、没有「链最多旧 N 帧仍可信」的松弛。
- **不做设备侧逐 tile 查询**。判定在主机上对读回的字做，没有再发一次 compute；
  几十万 tile 时的带宽账还没算。
- **未利用多级**。每个 tile 用第一个「覆盖格数 ≤4」的级别，`level` 目前只是报告值，
  还不参与查询预算或 LOD 决策。
- **矩形由调用方提供**。从 LOD 选择 / 瓦片覆盖直接生成 `feed.tiles` 的那一步在调用
  方，本模块只校验、不推导。
