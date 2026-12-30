# 地形散布实例 GPU 剔除与 indirect 记录生成（ABI v1）

## 状态

散布是地形系统里基数最大的一类绘制对象：一块 patch 上几万个草簇、碎石、枯枝，
每个实例几何简单但位置各异，主机每晚做一次「先算可见性、再把结果拼成 indirect
记录、再上传」，成本随实例数线性上升，而产物（20 字节一组的 draw 参数）本来
就是给 `multi_draw_indirect` 直接吃的。

本模块把「四条剔除规则 + 按层压缩成 indirect 记录」整体搬进一个两趟 compute
kernel，`slots` 与 `records` 都在设备上，主机只在需要证据时读回一次。

已实现：整数定点剔除核（四条规则）、组主序压缩到 indirect 记录、ABI v1、host
打包与失败关闭校验、`radius_slack` 的保守性推导与反例、四项预算、显式 CPU 回退
（携带主机计划）与计数、`text/unit/scatter_cull.rs` 45 个单元测试、Apple M2 实卡
6 个集成测试（逐字节读回、两次 dispatch 一致、保守性边距、全剔除帧、部分
workgroup 尾、遮挡标志）。未实现见「未完成边界」。

## 两趟与压缩策略

一次 dispatch 由两个 pass 组成，共用一套 8 个绑定：

1. **候选趟** `scatter_cull_candidates_main`（`@workgroup_size(64)`，一实例一线程）：
   按 ABI 读该实例的 4 行 `vec4<i32>`，依次判 frustum → distance → LOD/screen
   error → occlusion，把 `0`（剔除）或 `1`（保留）写进 `slots[index]`。写入的是
   **判定平面**，与实例下标一一对应，因此结果与线程调度无关。
2. **压缩趟** `scatter_cull_compact_main`（`@workgroup_size(1)`，单线程串行）：
   ① 清零 `group_state`；② 升序扫一遍判定平面，按层累加每层幸存数；③ 串行前缀和，
   把每层的 `(offset, offset, count, 0)` 写回 `group_state` 并在 uniform 的
   `visible` 槽记下总幸存数；④ 再升序扫一遍，把第 `k` 个幸存实例下标写到
   `slots[count + state.x]` 并把 `state.x` 加一；⑤ 把游程平面 `[count+visible, 2·count)`
   零化；⑥ 逐层写一条 indirect 记录，`draw_counts[0] = visible`。

两个 pass 都只做整数运算、都是确定序：候选趟每个线程只写自己的槽位，压缩趟是
单线程顺序扫描，因此**同一份打包输入在同一适配器上永远产出同一串字节**（实卡
两次 dispatch 逐字节相同，见下）。

### 为什么槽缓冲是两平面而不是原地压缩

最省事的写法是原地压缩：读 `slots[i]` 判定，直接把它写到 `slots[offset + j]`。
这在本模块的组主序输出下**不安全**：输出位置由当前层之前的幸存数决定，而输入
位置是实例下标的升序，两者不同步。构造性反例：三层，层 0 的幸存者下标是
`100..104`（5 个），层 1 的下标 0 也幸存。层 1 的起点 `offset₁ = 5`，于是第 0 个
槽位会被写到 `slots[5]`——而 `slots[5]` 的判定还没被读到。原地压缩于是把「尚未
读取的输入」覆盖成「已经算出的输出」，结果依赖扫描顺序与数据分布，且这种覆盖不
会产生越界错误，只会静默改变剔除集。

本模块用**两个平面**彻底消除别名：判定平面 `[0, count)` 与游程平面
`[count, 2·count)` 互不重叠，压缩趟只从判定平面读、只往游程平面写。这样不需要
任何顺序论证、不需要临时缓冲、不需要原子，代价只是每实例多 4 字节。

## 四条规则与保守性

规则顺序与主机计划 `scatter_cull_plan_from_packed` 一致，命中第一条即停：

1. **frustum**：包围球整体落在六个平面之一外侧，`signed_distance(center) + radius < 0`；
2. **distance**：最近表面点距离 `|center - camera| - radius > max_distance`；
3. **LOD**：`lod > max_lod` 或 `screen_error > max_screen_error`；
4. **occlusion**：屏幕矩形被严格更近的几何完全覆盖（要求实例带
   `FLAG_OCCLUDER_RECT` 且金字塔启用）。

保守性要求「可见的实例绝不能被剔除」。前三条规则本身是精确的（球/盒的解析
判定），但 kernel 在 Q16.16 定点里算，打包时的舍入可能把半径抹小、把距离抹大。
因此打包器只在**一个方向**上掺入余量：

```
radius_slack() = 3 · 2⁻¹⁷ · (1 + max_center_magnitude + 2·max_normal_magnitude)
```

三项分别覆盖：三个轴的取整误差（每轴 `½·2⁻¹⁶`）、中心分量与法线的乘积累加
（`|n|·|c|`）、以及平面折叠距离的取整。存盘半径 = `ceil(radius) + ceil(slack)`，
即半径只增不减、距离只进不退——两个方向都朝"更容易保留"偏。

默认参数（`max_center_magnitude = 16384`、`max_plane_distance = 8192`、
`max_normal_magnitude = 1`）下 `radius_slack() = 49161/131072 = 0.37506866455078125`，
`radius_slack_fixed() = 24582` 单位 = `0.375091552734375`。

### 反例（固定为测试）

平面 `(1,0,0)`、`d = 0`、相机在原点时，主机规则是 `x + r ≥ 0`，核内规则是
`x + r_stored ≥ 0`。取半径 102：

| x | 主机 `x + 102 ≥ 0` | 核内 `x + 102.3751 ≥ 0` | 含义 |
|---|---|---|---|
| -102.0 | 保留（取等） | 保留 | 恰在边界 |
| -102.1 | **剔除** | 保留 | 余量内：多画一次，不会漏画 |
| -102.375 | 剔除 | 保留 | 余量边缘 |
| -102.4 | 剔除 | **剔除** | 余量外 |

单元测试 `the_kernel_rejects_a_strict_subset_of_what_the_host_rejects` 断言
「主机保留 ⇒ 核内保留」对整条扫描成立，并单独钉住 -102.1 与 -102.4 两端（余量
外的点由存盘半径反推，不写字面量，避免 f32 精度把边界钉到错误的刻度上）；
实卡测试 `the_device_keeps_the_documented_conservatism_margin` 把同一组点送上
Metal，断言设备判定等于孪生判定（`[1,1,1,0,0,0]`）。

## 组分类与记录布局

一个散布类别（草 / 石 / 枝）共享同一段索引区间，因此 `index_count`、`first_index`、
`base_vertex` 属于**组**而不是实例：这正是"整类塌成一条 indirect 记录"的机制。

压缩趟按层分组、组内保持实例下标的升序，输出是组主序的游程平面。每条记录 =
一个组，位置固定（第 g 条就是第 g 组），**空组也写一条 `instance_count = 0` 的
记录**：渲染侧的循环形状因此与可见性无关，不存在"帧 A 有 3 条、帧 B 有 5 条"
的分支。记录字段为 `(index_count, instance_count, first_index, base_vertex, first_instance)`，
其中 `first_instance` 是**该组在游程平面内的相对起点**，渲染侧要加 `count`（平面
基址）才是 `slots` 的绝对下标——因为实例下标是 `u32` 卡片编号，不是缓冲偏移。

## ABI（v1）

| 缓冲 | binding | 大小 | 内容 |
|---|---|---|---|
| uniform | 0 | 144 B | 9 行 `vec4<i32>`：6 个平面 `(n.xyz, d)`、`[count, max_lod, threshold, occlusion]`、`[cells_x, cells_y, 0, 0]`、保留行 |
| candidates | 1 | 64 B/实例 | 4 行 `vec4<i32>`：`(group, lod, flags, 0)`、`(center_q16, radius_q16)`、`(max_distance, screen_error, rect.min.xy)`、`(rect.max.xy, near_depth, 0)` |
| groups | 2 | 16 B/组 | `(index_count, first_index, base_vertex, 0)` |
| occluders | 3 | 4 B/格 | 深度金字塔（`u32`，`u32::MAX` 表示"空"） |
| slots | 4 | 8 B/实例 | 两平面：判定 `[0, count)`、游程 `[count, 2·count)`，`u32` |
| records | 5 | 20 B/组 | indirect 记录，`INDIRECT` usage |
| group_state | 6 | 16 B/组 | 压缩趟的 `(cursor, offset, count, 0)` 暂存 |
| draw_counts | 7 | 4 B | `visible` |

uniform 与 candidates 都是 `vec4<i32>`，与既有 `terrain_cull` 完全同构；轴对齐盒
`ScatterBounds::Aabb` 打包前先归约成外接球（半径为半程之和 `Σ(hi-lo)/2`，是半
对角线的上界，因此"覆盖四角"只在轴对齐时严格，斜置盒请由调用方自己给球）。

## 四项预算与字节模型

四条预算全部在**任何分配之前**检查，差一即拒，且拒绝路径不留下半个缓冲：

* `max_instances`：实例数上限（`InstanceCountExceedsBudget`）；
* `max_indirect_records`：记录数上限，即组数上限（`IndirectRecordsExceedBudget`，先于组数检查）；
* `max_groups`：组数上限（`GroupCountExceedsBudget`）；
* `max_buffer_bytes`：全部自有缓冲之和（`BufferBudgetExceeded`）。

字节模型（`ScatterCullBudget::bytes_for`，每项 `max(4)` 以保证可绑定）：

```
total = 144 (uniform) + 4 (counts)
      + 64·N (candidates) + 8·N (slots 两平面) + 8·N (staging 的槽平面)
      + 16·G (groups) + 20·G (records) + 16·G (group_state) + 20·G (staging 的记录段)
      + 4·C (occluders)
      + 4 (staging 的计数段)
```

`dispatch_threads = ceil(N/64)·64` 单独记账，用于调用方估算工作量而不是字节。
`ScatterCullBudget::for_instances` 不给遮挡金字塔留字节，因此一个按它建的预算
无法准入带金字塔的 dispatch——这是刻意的（金字塔是自有缓冲，不能白用）。

## 失败关闭与显式回退

`scatter_cull_routed` 的顺序是固定的：实例数/组数 `i32` 上限 → 预算准入 → 打包
（含组下标与包围体校验）→ 适配器选择。前几步失败**不**记为回退：预算是调用方
的合同、打包错误是调用方的输入错误，把它们算成"设备不可用"会让计数失真。

只有三种情况走 `CpuFallback` 并携带完整主机计划：无适配器（`NoAdapter`）、只有
软件适配器（`SoftwareAdapter`）、设备侧 dispatch 失败（`DeviceFault{stage}`）。三种
都不静默：`ScatterCullCounters` 分别记 `gpu_culls` / `cpu_fallbacks`，调用方可以断言
"这一帧真的走了 GPU"。

## 验证

```sh
# 单元 + 全部 integration target
CARGO_TARGET_DIR=/private/tmp/prism-t-scull CARGO_PROFILE_DEV_DEBUG=0 \
CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2 \
cargo test -p prism_world_gpu --features gpu --offline

# 实卡（PRISM_REQUIRE_GPU=1 把跳过变成失败）
PRISM_REQUIRE_GPU=1 cargo test -p prism_world_gpu --features gpu --offline \
  --test scatter_cull_gpu -- --nocapture
```

Apple M2（Metal，IntegratedGpu）：48 个实例 / 3 层 → 24 个幸存、3 条记录，读回
（两个槽平面 + 3 条记录 + 计数）与 host 计划、与 `text/reference/` 金标孪生三者
逐字节相同；第二次 dispatch 与第一次逐字节相同；输入逆序后判定集不变但游程平面
逐字节改变（证明顺序不是巧合）；全剔除帧输出 3 条 `instance_count = 0` 的记录；
130 个实例（4 个 workgroup，末组只有 2 个活线程）的末两个判定存在且置位。

## 未完成边界

* 压缩趟是单线程串行 O(N)。N ≤ 8192 时它远小于候选趟；若预算上调到十万级，需要
  换两级前缀和，并同时重新论证确定序。
* 遮挡金字塔仍是每帧整块上传，没有脏格增量，也没有把金字塔构建搬到 GPU。
* 未接进真实引擎的 `multi_draw_indirect` 调用点：本模块只保证记录缓冲带 `INDIRECT`
  usage 且字段顺序正确。
* 只在 Apple M2 Metal 上实测；没有跨适配器矩阵，也没有软件适配器上的字节对照
  （软件后端允许不同的算术顺序，这正是本文件拒绝它的理由）。
* 实例的几何本身（草簇网格、LOD 索引区间）不在本模块范围内，调用方须保证同一组
  的实例共享同一段索引区间。
