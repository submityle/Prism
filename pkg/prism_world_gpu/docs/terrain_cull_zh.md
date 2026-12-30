# 行星地形 GPU 剔除核与 indirect 参数生成（ABI v1）

## 状态

`plan_planet_terrain_frame` 在主机侧决定哪些候选 tile 存活，代价是每帧每候选一次
判定。流式地形把候选数推到上万之后，这段判定本身成了每帧的固定成本，而且它的
产物（20 字节 indirect 记录）本来就要交给 GPU 的 `multi_draw_indirect`——主机
算完再上传，等于把一份纯算术结果在 PCIe 上搬一遍。

本模块把判定搬到 compute kernel，直接把 20 字节记录写进渲染器 `multi_draw_indirect`
拿的那个缓冲，主机不回读、不碰任何一条 indirect 记录。

已实现：整数定点剔除核（四条规则）、串行压缩到 indirect 记录、ABI v1、host 侧
打包与失败关闭校验、`TerrainCullConfig::radius_slack` 的保守性推导、三项预算、
显式 CPU 回退（携带主机计划）与计数、`text/unit/terrain_cull.rs` 40 个单元测试、
Apple M2 实卡 8 个集成测试（含逐字节读回、两次 dispatch 一致、空帧、回退计数）。

未实现见「未完成边界」。

## 四条规则与主机的一致性

核内规则顺序与 `src/planet_terrain_frame.rs` 的 `select` 完全一致，且判定逻辑被
抽成共享谓词 `planet_terrain_candidate_verdict`，主机路径改为调用它——两条路径
不可能各自漂移：

1. **frustum**：包围球整体落在六个平面之一的外侧，`signed_distance(center) + radius < 0`；
2. **distance**：`surface_distance > max_distance`；
3. **LOD**：`lod > max_lod` 或 `screen_error > max_screen_error`；
4. **occlusion**：屏幕矩形被严格更近的几何完全覆盖（仅在调用方提供金字塔时）。

## 为什么 GPU 只能更保守，不会多剔

每条规则都是「主机量的下界」对「主机阈值的上界」比较，所以核内判为剔除
蕴含主机也判为剔除：

```
frustum    sd_low + radius_upper < 0          ⟹  sd + r < 0
distance   length_floor - radius_upper > max_upper
LOD        lod > max_lod（精确整数）∧ screen_error_floor > max_error_upper
occlusion  worst_occluder_depth < near_depth_upper
```

上下界由打包侧供给：`center` 与平面数据按最近舍入，`radius` / `max_distance` /
`max_screen_error` 向上取整，`screen_error` 向下取整，并且 `radius` 额外加上
`TerrainCullConfig::radius_slack()`。

### slack 推导

frustum 点积最多累积三类误差：

| 来源 | 上界 |
| --- | --- |
| 三次 `mul_q16` 的舍入（每次 ≤ 2⁻¹⁷） | `3 · 2⁻¹⁷` |
| 法向分量量化（每个 ≤ 2⁻¹⁷，权 `max_normal_magnitude`） | `3 · NMAX · 2⁻¹⁷` |
| 中心分量量化（每个 ≤ 2⁻¹⁷，权 `max_center_magnitude`） | `3 · CMAX · 2⁻¹⁷` |
| 平面距离量化 | `2⁻¹⁷` |

即 `slack = 3 · 2⁻¹⁷ · (NMAX + CMAX + 2)`。默认 `NMAX = 1`、`CMAX = 16384`
（半径 6371 的行星，远侧 tile 中心距相机约 12742），于是
`slack = 49161/131072 ≈ 0.37507` 世界单位，`slack_fixed = ceil(slack·2¹⁶)+1 = 24582`。

`CMAX` 用 `f64` 参与缩放：`f32` 下 `16384 · 65536` 的乘积本身就有几十个 ULP 的
偏差，会直接吃掉 2⁻¹⁷ 的界。

### 反例（`text/unit/terrain_cull.rs` 里可执行）

平面 `[1,0,0]`、`d = 100`、`r = 2`、相机在原点：

* 主机：`x < -102` 剔除；
* 核内：`x·2¹⁶ + 6553600 + 155654 < 0`，即 `x < -102.3751` 剔除。

`[-102.00003, 0, 0]`（f32 在 102 附近的间距是 7.63e-6，可表示且严格小于 −102）
落在带宽内：主机 `Some(Frustum)`，孪生保留。这正是「可少剔不可多剔」的可检出
形态。

## 整数化方案

全部 Q16.16、`i32`，分辨率 `2⁻¹⁶`，因此域内字段与调用方数值的差不超过 `2⁻¹⁷`。
核内 **0 个浮点值、0 个原子**：没有任何厂商浮点自由度（FMA 合并、denormal 冲刷、
超越函数 ULP）能影响判定，也没有归约顺序可依赖。

* 乘法 `mul_q16`：round-half-away-from-zero，饱和到 `±2147483647`；
* 加法 `sat_add` / `sat_sub`：饱和，显式夹到 `[I32_MIN, I32_MAX]`；
* 开方 `isqrt_wide`：精确整数下取整（32 步逐位法，不用浮点）；
* `length3_q16`：三个 `wide_mul` 平方和逐次带进位相加，一次开方。

相机放在原点的坐标系：所有打包中心都是 `center - camera`，每个平面距离在主机侧
以 `f64` 预折成 `d + n·camera`，所以核内不需要相机位置，且位置量级更小、slack
更紧。主机规则数学不变，因为 `n·(c-cam) + (d+n·cam) == n·c + d`。

## ABI

### 候选记录：64 字节 / 4 行，第 N 行在第 `16·id + N` 个字

| 行 | 内容 |
| --- | --- |
| 0 | `(index_count, first_index, base_vertex, lod)` |
| 1 | `(center.x, center.y, center.z, radius)`（Q16.16，相机相对） |
| 2 | `(max_distance, screen_error, rect_min_x, rect_min_y)` |
| 3 | `(rect_max_x, rect_max_y, near_depth, 0)` |

`rect_*` 是闭区间金字塔格坐标；`near_depth` 是 tile 最近点在金字塔同一单调
`u32` 单位下的深度。

### indirect 记录：5 个字 / 20 字节，第 N 个字在第 `5·id + N` 个字

```
(index_count, instance_count, first_index, base_vertex, first_instance)
```

与 `prism_render_driver::DRAW_INDEXED_INDIRECT_ARGS_SIZE`（= 20）逐字节相同，
单元测试断言两者相等。`base_vertex` 是 `i32`（驱动侧 `draw_indexed` 的签名如此）。
`first_instance` 携带候选槽位，压缩后仍能把一条绘制映射回原 tile。

### uniform：9 行 / 144 字节

| 行 | 内容 |
| --- | --- |
| 0..5 | `(plane.normal.x, plane.normal.y, plane.normal.z, plane.distance)` |
| 6 | `(candidate_count, max_lod, max_screen_error, occlusion_enabled)` |
| 7 | `(occluder_cells_x, occluder_cells_y, 0, 0)` |
| 8 | 保留 |

### 遮挡金字塔

刻意**不复用** `src/terrain_occlusion.rs`：那套实现是 `f64` 加角度域超越函数，
无法逐位对齐。核内用的是一个 `u32` **最近遮挡深度金字塔**，`cells_x × cells_y`，
越小越近，`TERRAIN_CULL_DEPTH_FAR = 4294967295` 表示该格没有遮挡体。

每个候选由主机预先算出一个包住“整块 tile 投影 + 最近深度”的闭区间屏幕矩形。
核内取矩形内 `worst = max(cell)`，当 `worst < near_depth` 时剔除：若连矩形里**最远**
的最近遮挡深度都比 tile 的最近点还近，那么每格都比 tile 近，tile 的每个像素都在
几何之后。构造上保守：空格的 `FAR` 会让归约失败（少剔），矩形越界
（`max_x >= cells_x || max_y >= cells_y || min > max`）直接拒绝剔除。全程只用
`>` / `<`，没有超越函数，没有原子。

## 两趟 dispatch 与确定性

* `terrain_cull_candidates_main`（`@workgroup_size(64)`）：一个候选一线程，按自己的
  槽位写一条记录。被剔的写 `instance_count = 0`（全零），存活的写
  `instance_count = 1` 与自己的 index span 和 `first_instance = 槽位`。无原子、
  无 workgroup memory。
* `terrain_cull_compact_main`（`@workgroup_size(1)`，`dispatch(1,1,1)`）：单线程按
  槽位升序走一遍，把每条存活记录就地拷到 `write++`，最后写
  `draw_counts[0] = write`。

压缩用串行走而不是原子 append，因为原子给出的顺序不确定；也不用多级前缀和，
因为串行走可证明有序、无原子、O(count)，而 count ≤ 4096。写游标永远不超过读游标，
所以就地拷贝安全——实现上先把 5 个字读进局部变量再写回。

于是绘制列表恰好是存活候选的**升序子序列**，与 workgroup 分解无关。

## 三项预算

`TerrainCullBudget::admit` 在任何 `create_buffer` 之前按序检查：

1. 候选数 `≤ max_candidates`；
2. indirect 记录数 `≤ max_indirect_records`；
3. 自有缓冲总字节 `≤ max_buffer_bytes`。

全部走 `checked_mul` / `checked_add`，溢出报 `ArithmeticOverflow`。任一项越界是
硬错误、**不分配任何资源**，绝不是裁剪半批。

注意遮挡金字塔是自有缓冲：`TerrainCullBudget::for_candidates` 不含它，开启遮挡的
调用方必须用 `for_candidates_and_occluders(candidates, occluder_cells)`，否则会被
第 3 项（失败关闭）挡下——这个坑由一个单元测试钉住。

## 空帧

全剔时压缩趟把 `draw_counts[0]` 写成 0，`draw_count == 0`、`indirect_bytes() == 0`。
图仍然可执行：`build_planet_terrain_indirect_render_graph` 走 `tiles.is_empty()`
分支返回 `RenderGraph::new(extent)`，`pass_count() == 0`，不是错误。记录缓冲仍按
容量分配（渲染器依旧会 bind 它）。

## 回退

无 compute 能力或设备故障时 `terrain_cull_routed` 返回
`TerrainCullOutcome::CpuFallback { reason, plan }`：

* `reason` ∈ `{ NoAdapter, SoftwareAdapter, DeviceFault { stage } }`；
* `plan` **携带主机侧整数孪生算出的计划**，调用方据此走正确的直绘路径，而不是
  静默画空；
* `TerrainCullCounters { gpu_culls, cpu_fallbacks }` 记录事件，`total()` 可直接
  作为指标上报。

只有 `DeviceFault` 会降级，其它错误照常上抛。CPU 孪生 `terrain_cull_reference`
是公开生产 API（同时服务回退），与 WGSL 共用同一套打包字，用 `i64`/`u64` 复现
`sat_add` / `mul_q16` / `isqrt`，逐位一致。

## 实测

```
PRISM_REQUIRE_GPU=1 cargo test -p prism_world_gpu --features planet_terrain_rhi \
  --offline --test terrain_cull_gpu -- --nocapture
```

Apple M2（Metal，IntegratedGpu）：48 个候选 → 8 条 indirect 记录（160 字节），
读回逐字节等于 CPU 参考；第二次 dispatch 与前一次逐字节相同；空帧 0 draw 且图
`pass_count() == 0`；全遮挡帧 0 draw；无设备时返回
`CpuFallback { NoAdapter }` 且计划等于参考、计数 +1。

## 未完成边界

* 遮挡金字塔的上传仍是每帧整块 `COPY_DST`：没有做脏格增量，也没有把金字塔本身
  的构建搬到 GPU（那需要 tile 光栅化，属于另一条链路）。
* 压缩趟是单线程串行 O(count)。count ≤ 4096 时它远小于候选趟，但如果候选预算
  上调到十万级，需要换成两级前缀和（并同时说明它为什么仍是确定序）。
* 没有接进真实引擎的 `multi_draw_indirect` 调用点：本模块只保证记录缓冲（带
  `INDIRECT` usage）可以这样用，替换调用点是引擎侧的事。
* 没有跨适配器矩阵：仅在 Apple M2 Metal 上实测读回。
