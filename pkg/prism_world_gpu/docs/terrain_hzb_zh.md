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
`src/shaders/terrain_hzb.wgsl`（规约核）、
`src/terrain_hzb/depth.rs` + `src/shaders/terrain_hzb_depth.wgsl` +
`src/shaders/terrain_hzb_depth_msaa.wgsl`（从深度目标直写 level 0 的预处理 pass、
采样式、四项预算、render graph 目标适配；见「深度源」）、
`terrain_cull.wgsl` 的
`terrain_cull_candidates_hzb_main` 入口与 binding 5、
`terrain_cull::{GpuTerrainCull::new_with_hzb, dispatch_packed_hzb, terrain_cull_routed_with_hzb}`、
`text/reference/terrain_hzb.rs` 整数孪生、`text/unit/terrain_hzb.rs` 24 项、
`text/integration/terrain_hzb_gpu.rs` 6 项（Apple M2 实卡）；
深度源侧 `src/terrain_hzb/depth.rs`、`text/reference/terrain_hzb_depth.rs` 独立孪生、
`text/unit/terrain_hzb_depth.rs` 22 项、`text/integration/terrain_hzb_depth_gpu.rs` 7 项
（Apple M2 实卡，含逐字节等价性）。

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

## 深度源（设备直写 level 0）

### 为什么需要它

上一版的 level 0 由主机展开 `seed_words` 再 `queue.write_buffer` 上传。那条路把深度图
在 CPU 上重算一遍：多一次整级拷贝、多一份主机侧与渲染管线无因果关系的深度近似，而且
无法与真正的深度输出对齐（主机算的与实际画出来的不是同一份数据）。现在 level 0 由一条
**深度预处理 pass 直接从深度目标写出**，中间不回读主机：

```
深度目标 (texture_depth_2d / texture_depth_multisampled_2d)
  └─ terrain_hzb_depth_main / terrain_hzb_depth_msaa_main   ← 每个 level-0 格一个线程
       └─ 写 chain[2*index] = near, chain[2*index+1] = far
            └─ 既有 terrain_hzb_reduce_main × (levels-1)      ← 逐级 2×2 规约，未改动
```

`GpuTerrainHzbDepthPrepass::record_build_from_depth` 把预处理与全部规约压进**同一个
encoder**，所以一次提交就是「深度 → 整条链」。主机侧的 `upload_seed` 保留原样：它是
等价性测试的对照，也是没有渲染管线时的工具路径。

### 分辨率关系与舍入方向

深度目标分辨率 `source = [Sx, Sy]` 与 level-0 网格 `cells = [Dx, Dy]` 不必相等。一格
覆盖的 texel 区间按**向外取整**：

```
begin(x) = floor(x * S / D)
end(x)   = ceil((x+1) * S / D) - 1        // 含端
```

即区间是所有「中心落在该格内」的 texel 的**超集**。为什么必须向外：

- **向内取整会漏 texel**。若取 `end(x) = floor((x+1)*S/D) - 1`，当 `S/D` 不是整数时，
  某个中心恰好落在格内的 texel 会被丢给右邻格，该格的 `far` 就此**少报**一个深度。
  少报 `far` 会让剔除规则（`farthest < near_depth`）把一个「有一部分还在遮挡体之前」
  的格判成被挡——画面开洞，而不是少剔一点。反例由
  `text/unit/terrain_hzb_depth.rs::the_inward_rounding_would_drop_a_texel_the_outward_rounding_keeps`
  钉住（同一输入下向内取整读 2 个 texel，向外取整读 3 个，且丢掉的那个中心确实在格内）。
- **向外只会多读，不会少读**。多读的 texel 是邻格的中心，它给出的深度是真实数据，
  折进 `min`/`max` 只会让格的深度区间变宽 → 更难被判成被挡 → 保守方向。
- **`S == D` 时区间退化为单 texel**（`begin == end == x`），于是设备路径逐字节等于
  主机 seed 路径——这是等价性的构造性来源，而不是巧合。
- **`S < D`（目标比网格更细）时每格只覆盖不足一个 texel**：区间退化为包含该格的那一个
  texel，`near == far`，语义是「把该格放大到 texel 粒度」，没有更细的数据可取。此时不
  存在「面积平均」的近似，也不存在漏读。

静态上界：每轴 `ceil(S/D) + 1` 个 texel，这是预算里 `samples_per_cell` 的来源；实际
区间用 `exact_block_max()` 可以量出这个上界有多松（`[64,64] → [8,8]` 实测 9×9，
静态上界同为 9），紧致性由
`the_static_block_bound_covers_the_exact_block` 与 `the_block_of_a_cell_tiles_the_target_without_a_gap`
两项钉住。

### 深度值语义：与既有链逐项一致

深度是 **u32 定点字**，不是浮点：`depth32float` 的 bit pattern 被 `bitcast<u32>` 一次，
之后核内只有整数比较与 `min`/`max`。`[0,1]` 归一化深度里 bit pattern 的序与非负浮点的
序一致，所以整数字的序就是深度序。

```
magnitude = bits & 0x7FFF_FFFF
bits 的 magnitude == 0            → 0                    // +0 / -0 同深度
符号位为 1（负深度）               → FAR                  // 无信息
magnitude >= 0x3F80_0000 (1.0)     → FAR                  // 远平面、+inf、NaN、>1
否则                               → min(magnitude, FAR-1)
```

- **远平面哨兵 `FAR = u32::MAX`** 沿用既有链的定义（它是 NaN 的 pattern，真实深度
  永远取不到），表示「这里没有信息」。
- **`FAR−1` 钳制**：合法 pattern 的最大值是 `0x3F7F_FFFF`，本来就够不到 `FAR`，钳制是
  把「合法深度绝不会等于哨兵」写成一条规则而不是一句注释；
  `no_legal_depth_can_reach_the_far_sentinel` 扫描 `[0,1)` 的边界值钉住它。
- **`far < near` 判定**（`farthest < near_depth`，严格小于）没有改：预处理只负责写
  level 0 的两个极值，判定仍在既有查询路径里。
- 两个核的 `depth_word` 块**逐字节相同**，由
  `the_depth_word_rule_is_written_once_across_the_two_kernels` 抽出两段文本比对。

**前提**：这条链假定 `0 = 近`、`1 = 远`（标准归一化深度）。反相 Z（`1 = 近`）的管线
不能直接喂这条链，`depth_word` 会把近平面读成远平面；检测不出这一点（纹理里没有这个
信息），所以它是调用方契约，记在「未完成边界」。

### 多采样深度目标（MSAA）

规则：**一格的 `near` 是其覆盖范围内每个 texel 每个 sample 的最小值，`far` 是同一集合
的最大值**，即把全部 sample 折进极值，而不是先把 texel 解析成单个深度再折。

为什么不是「取最近的那个 sample」：

1. **`far` 会少报**。轮廓处的 texel 四个 sample 分属前后两层：只取最近的那个，会把
   落在边之后的 sample 丢掉，该格的 `far` 因此比实际更近。剔除规则拿 `far` 与遮挡体
   的 `near` 比，少报 `far` 就会把一个「有一部分还在遮挡体之前」的格判成被挡——开洞。
   `a_multisampled_texel_folds_to_the_extremes_of_its_samples` 用
   `{0x3F00_0000, 0x3E80_0000, 0x3E00_0000, 0x3F40_0000}` 这一组 sample 把两种规则
   的差钉成 `far = 0x3F40_0000`（极值）对 `0x3E00_0000`（只取最近）。
2. **它和规约用的是同一种组合律**。上一级对子格取 `min`/`max`，level 0 对 sample 也取
   `min`/`max`，于是「某一级的 `near` 是它所覆盖的一切的最小值」这条不变式在单采样与
   多采样源上同样成立。
3. **与 sample 顺序无关**。`min`/`max` 可交换可结合，驱动报什么顺序都得到同一对字，
   这是「同一输入两次建链逐字节相同」的前提。

代价：sample 不一致的 texel 会报出比任何单个 sample 都宽的区间，这类格更难被判成被挡
——保守方向（少剔，不会误剔）。sample 全相同的区域（清屏、平坦面）折出来就是那个值，
此时多采样链与单采样链**逐字节相同**，在真机上由
`a_multisampled_target_resolves_to_the_nearest_sample_on_the_device` 的第二段断言
（4 sample 清成 `0x3F20_0000` 与 1 sample 写 `0x3F20_0000` 同链）。

`@builtin(sample_index)` 在 Metal 上不以 per-sample 频率执行（实测四个 sample 拿到同一个
值），所以 MSAA 夹具用**几何**制造 sample 差异（全屏三角形写 0.75、半屏三角形写 0.25），
而不是靠 sample_index 分支。

### 预算：四项，全部在 `create_buffer` 之前

```
TerrainHzbDepthBudget { max_preprocess_bytes, max_staging_bytes, max_dispatches, max_samples }
admit 顺序：预处理字节 → staging 字节 → dispatch 次数 → 采样数
```

- `preprocess_bytes = cells * 8`：预处理写出的 level-0 字节（每格 `near`/`far` 两个字）。
- `staging_bytes = chain.staging_bytes`：读回缓冲，与链等长（既有口径）。
- `dispatch_count = 1 + reduce_dispatches`：预处理 1 次 + 既有逐级规约 `levels-1` 次。
- `samples = entries * samples_per_cell`：每格静态上界 block × 采样数，按 64 线程
  workgroup 向上取整算 `workgroups`。
- `TerrainHzbDepthBudget::for_layout_and_source(layout, source, samples)` 给出**恰好**
  够用的预算（每一项都是精确值，不是宽松估计），测试据此做「各减一必拒」。

顺序保证：`GpuTerrainHzbDepthPrepass::new` / `for_graph_target` 先算采样式、再校验真实
纹理（维度 / 深度面 / 尺寸 / 采样数），然后 `admit`，最后才 `create_buffer`。任一预算差
一即返回对应错误，设备上一个缓冲也没创建——`TerrainHzbDepthCounters::stages_refused`
加一、`stages_built` 保持 0，且链内容仍是拒绝前的字节（真机断言在
`a_budget_one_short_refuses_before_any_gpu_write`）。

### 等价性证据（这是「设备直写可以替代主机 seed」的硬证据）

真机 Apple M2 / Metal，`PRISM_REQUIRE_GPU=1`，同一命令 7 项：

| 工况 | 级别 | 链字节 | level-0 字节 | dispatch | 采样数 |
|---|---|---|---|---|---|
| `[8,8]` = `[8,8]` | 4 | 680 | 512 | 4（1+3） | 256 |
| `[64,64]` = `[64,64]` | 7 | 43688 | 32768 | 7（1+6） | 16384 |
| `[12,20]` = `[12,20]` | 6 | 2592 | 1920 | 6（1+5） | 960 |
| `[17,5]` = `[17,5]` | 6 | 1024 | 680 | 6（1+5） | 340 |
| `[64,64] → [8,8]` | 4 | 680 | 512 | 4 | 5184（block 9×9） |
| `[100,37] → [16,8]` | 5 | 1368 | 1024 | 5 | 6144（block 8×6） |
| `[37,41] → [4,6]` | 4 | 264 | 192 | 4 | 2112（block 11×8） |

- **逐字节相同**：`source == cells` 的四组工况里，设备直写链与主机 `upload_seed` 链
  `assert_eq!(device, host)` 直接比 `Vec<u8>`，失败时按字给出第一个不同的下标。这就是
  「回归到主机路径」的充分条件：两条路的输出是同一串字节。
- **非整比工况**同样比：设备链对上主机侧 `TerrainHzbDepthSampling::words` +
  独立孪生 `text/reference/terrain_hzb.rs::reduce_chain` 折出的整条链(逐字相等)。
- **确定性**：同一目标两次建链逐字节相同（`[64,64] → [16,16]`，2728 B 两次）；第二次
  跑在第一次已经填好的链上，因此它还证明了规约是「输入的函数」而不是「缓冲历史的函数」。
- **耗时口径（不是吞吐对比）**：每组的 eprintln 都打了 host vs device 的 `Instant` 差值，
  `[8,8]` 约 host 2.8 ms / device 51 ms、`[64,64]` 约 1.4 ms / 24.7 ms。这个数把
  **prepass 的管线编译**与**一次阻塞读回**都算进去了（`readback` 内部 `map_async` +
  等待），且必须在测试里把两条路各建一次，所以它衡量的是测试夹具，不是 pass 的稳态开销。
  生产路径应当复用 `GpuTerrainHzbDepthPrepass`（管线建一次、每帧只 record），本阶段没有
  跨帧复用，见「未完成边界」。
- **render graph 目标是一等公民**：
  `terrain_hzb_depth_sampling_from_target` 从 `PlanetTerrainTarget`
  （`TextureDesc::size` 按 `swapchain` 解析 + `sample_count`）推出采样式，而不是由调用方
  再写一遍数字，尺寸随图一起动；`GpuTerrainHzbDepthPrepass::for_graph_target` 用真实
  `wgpu::TextureView` 再校验一遍（尺寸 / 采样数 / 深度面），不一致即拒。真机上
  `for_graph_target` 建出的链与数字入口逐字节相同。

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

- **反相 Z 未支持**。`depth_word` 假定 `0 = 近`、`1 = 远`；反相 Z 管线的深度目标
  会被读成「近平面即远平面」。纹理本身没有这个信息，所以它是调用方契约，
  `TerrainHzbDepthSampling` 还没有对应的标志位。
- **深度目标只接受单 mip、单层**。多维/带 mip 的深度目标在
  `terrain_hzb_depth_sampling_from_target` 处就被拒（`TargetSubresourcesUnsupported`），
  没有「取第 0 个 mip / 某一层」的选项。
- **没有采样器路径**。预处理用 `textureLoad`（逐 texel 精确取），不支持
  `textureSampleCompare` 之类的过滤读；需要硬件 PCF 的场合要另开一条路。
- **每帧重建 prepass**。`GpuTerrainHzbDepthPrepass::new` 每次都编译管线；生产路径应把
  它和链一起缓存复用，本阶段只在测试里建（见「深度源」的耗时口径说明）。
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
