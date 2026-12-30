# 帧级合并间接绘制计划：地形瓦片 + 散布实例（ABI v1）

## 状态

地形瓦片剔除（`terrain_cull`）与散布实例剔除（`scatter_cull`）此前是两个独立
模块，各自打包 uniform、各自上传视锥与遮挡金字塔、各自读回一套 20 字节 indirect
记录。一帧里两类对象本来共享同一个相机、同一个帧序号、同一份遮挡金字塔，却要走
两遍主机打包、两次上传、两次读回。

本模块把两类剔除合成**一个帧级计划**：一次打包、一次上传、一个 compute pass
序列，产出**同一块记录缓冲里的两个分段**——瓦片段在前、散布段在后，段宽由布局
决定，两侧都能独立寻址。两类仍然互不依赖：`FrameDrawClasses` 可以让其中一类
单独跑，另一类安静地留空。

已实现：合并 uniform（10 行 `vec4<i32>` = 160 B）、单缓冲双分段布局、共享视锥/
金字塔/帧序号的单次上传、`FrameDrawClasses` 四态、空集合法化、四项 fail-closed
预算、确定性两遍 dispatch、照序无关、`text/reference/frame_draw_plan.rs` 的
整数孪生、`text/unit/frame_draw_plan.rs` 10 个单元测试、Apple M2 实卡 6 个集成
测试（逐字节对照、单类运行、两次 dispatch 一致、空帧清空）。未实现见「未完成
边界」。

## 一次调用、两块记录

```
records: [ 瓦片段 tile_capacity × 5 words | 散布段 group_capacity × 5 words ]
          ^-- tile_base 起                ^-- scatter_base = tile_capacity × 5 起
```

两段都是 5 个 `u32` 的 indirect 记录
`[index_count, instance_count, first_index, base_vertex, first_instance]`，因此
`multi_draw_indirect` 可以直接从任一段的起点发 draw，段之间不共享游标、不需要
重排。布局只存三个数（`tile_capacity`、`group_capacity`、`instance_capacity`），
段起始、段字节数、槽缓冲字数全部由它们推导，主机与核内各自算一遍并互相校验。

`FrameDrawLayout::total_record_bytes()` 是 `(tile_capacity + group_capacity) × 20`：
一个槽就是一条 20 字节记录，所以「字数 × 4」与「槽数 × 20」必须同值。这条不变
量在实现时被写错过一次（字数乘 20，`new(7,3,5)` 报出 1000 而不是 200），由单元
测试 `layout_segments_share_one_buffer_without_overlap` 抓出。

## 共享输入

一次 dispatch 只上传一次：

* **uniform**：绑定 0，160 B。行 0..5 是六个视锥平面（`normal.xyz` + `distance`，
  定点），行 6 是策略（`tile_count`、`max_lod`、`max_screen_error`、`occlusion`），
  行 7 是 `(occluder_cells.x, occluder_cells.y, instance_count, group_count)`，
  行 8 是分段（`tile_base`、`scatter_base`、`tile_capacity`、`group_capacity`），
  行 9 是 `(frame_lo, frame_hi, instance_capacity, record_words)`。
* **遮挡金字塔**：绑定 4，两类的判定读同一个数组、同一个 `occluder_cells`。
* **帧序号**：行 9 的 lo/hi 两字。清除趟把它回写到 `plan_counts[3..5]`，读回时
  据此证明这块缓冲属于哪一帧。

两类共用一套 bind group，只有一个 group、九个绑定：`uniforms`、`tile_candidates`、
`scatter_candidates`、`groups`、`occluders`（四个只读输入），`records`、
`plan_counts`、`slots`、`group_state`（四个读写输出）。八个 storage buffer 正好
是 `max_storage_buffers_per_shader_stage` 的下界，设备申请时显式要 8。

绑定序号就是 ABI：阶段按「记录、计数、槽、组状态」的落盘顺序绑定，shader 若
单纯改了编号，核内就会把一个缓冲写进另一个。实现时这正是第二个真实 bug（见
下），现在 `merged_kernel_matches_the_core_integer_abi` 逐个断言绑定**名字**。

## 五个入口

| 入口 | workgroup | 作用 |
| --- | --- | --- |
| `frame_draw_plan_clear_main` | 1 | 清零记录、两平面槽、组状态、计数头，再写回帧序号 |
| `frame_draw_plan_tiles_main` | 64 | 一瓦片一线程：四条规则判定，存活者暂写成位平面 |
| `frame_draw_plan_tiles_compact_main` | 1 | 串行压缩：按序把存活记录搬到段首，写 `plan_counts[0]` |
| `frame_draw_plan_scatter_main` | 64 | 一实例一线程：同一套四条规则，判定写 `slots[index]` |
| `frame_draw_plan_scatter_compact_main` | 1 | 串行：按层计数 → 前缀和 → 组主序游程 → 逐层写记录 |

散布的压缩必须整段跑，即使一个实例都没活下来：某一层的实例全被剔除时，渲染器
仍然需要那条 `instance_count = 0` 的记录来保持层与 draw 的下标对应。所以阶段在
`instance_count > 0 || group_count > 0` 时就调用压缩趟，只有当散布段整个没被要求
时才跳过。

## 空集与退化

三种退化都有可执行证据：

1. **一类为空**：`FrameDrawClasses::TILES_ONLY` / `INSTANCES_ONLY` 下，没跑的那
   一段全零，`count_words()` 对应位为 0，`tile_records()` 里没有可画记录。实卡上
   与主机 `frame_draw_plan_from_packed_classes` 逐字节相同。
2. **两类都空**：清除趟仍然跑，记录缓冲被清零。测试先发一帧真数据把缓冲填满，
   再发空帧，读回必须全零——所以这条断言同时否掉了「没清零就返回」。
3. **布局为零工作**：`FrameDrawLayout::new(0, 0, 0)` 被 `GpuFrameDrawPlan::new`
   以 `CapacityExceeded { required: 1, capacity: 0 }` 拒绝，且发生在分配任何
   缓冲之前。

## 四项预算

`FrameDrawPlanBudget { max_tiles, max_instances, max_records, max_bytes }`，
`bytes_for(...)` 一次算出总足迹并返回 `Option<FrameDrawPlanAdmission>`；
`admit(...)` 按**文档顺序**检查瓦片数 → 实例数 → 记录数 → 总字节，第一条越界即
`Err`，不存在「部分分配后才发现超预算」。每次分配至少 4 字节（`max(4)`），
因为 wgpu 不接受零长度的 storage buffer，而空集必须合法。

以实卡测试的布局（64 瓦片 / 6 组 / 48 实例 / 8×8 金字塔）为例：瓦片候选 4096 B、
实例候选 3072 B、组表 96 B、组状态 96 B、金字塔 256 B、记录 1400 B、槽 384 B、
落盘 1912 B，总计 11504 B；`max_bytes` 减一即 `BufferBudgetExceeded`，其余三项
减一同理。

## 确定性与顺序无关

* 两次 dispatch 逐字节相同：候选趟每个线程只写自己的槽位，压缩趟是单线程顺序
  扫描，没有原子、没有浮点、没有依赖调度的归约。
* 输入逆序等价：单元测试把瓦片与实例数组各自反转后重新打包，得到的记录集
  （记录集合 + 每组的 `first_instance` 与顺序）逐字节相同——记录的**身份**由
  候选自带的 `first_index`/`base_vertex`/`index_count` 决定，跨分段位置由压缩
  顺序决定而不是输入顺序。
* 核内 0 浮点 0 原子由 naga 门禁断言（`text/integration/frame_draw_plan_gpu.rs`
  的 `merged_kernel_matches_the_core_integer_abi`），这也是「可以逐字节比对」的
  前提。

## CPU 孪生与实卡对照

`text/reference/frame_draw_plan.rs` 是**只看设备字**的实现：输入只有 `rows`
（40 个 uniform 字）、两类候选字、组表字、金字塔字，容量与偏移全部从 uniform
行里反推，因此它无法「因为共享打包代码而与核内一致」。定点原语
（`mul_q16`/`isqrt`/`length3_q16`/`signed_distance_q16`）与
`text/reference/scatter_cull.rs` 同源，规则顺序与核内一致。

实测（Apple M2 / Metal / IntegratedGpu，`PRISM_REQUIRE_GPU=1`）：

* 64 瓦片里 8 个存活（相机后、距离、LOD、遮挡四条规则都命中），48 实例分 6 组
  共 44 个存活、6 条散布记录；记录段 350 字 = 1400 B。
* 落盘的 1912 B（记录 1400 + 计数头 32 + 两平面槽 384 + 组状态 96）与孪生
  **逐字节相同**；`count_words()` 给出 `[8, 6, 44, 17, 7, 0, 0, 0]`，帧序号
  回写正确。
* 单类运行（`TILES_ONLY`/`INSTANCES_ONLY`/`NONE`）三种都与主机计划逐字节相同。
* 同一帧连发两次，两次读回逐字节相同。
* 空帧清空：先发满一帧再发空帧，记录缓冲全零。

这套对照在实现期抓到两个真实 bug：

1. `FrameDrawLayout::total_record_bytes()` 把**字数**乘了 20（应为槽数乘 20），
   `new(7, 3, 5)` 报 1000 B 而非 200 B，连带污染 `staged_bytes()` 与所有缓冲
   尺寸。单元测试抓出。
2. shader 的绑定 6/7/8 是 `slots`/`group_state`/`plan_counts`，而阶段按
   `counts`/`slots`/`group_state` 绑定：核内把绘制计数写进了 32 字节的计数缓冲
   之外的组状态缓冲，把组状态写进了槽缓冲。naga 编译得通、单元测试全绿，只有
   实卡逐字节对照能发现。修复后 naga 门禁增加绑定**名字**断言，防止回归。

## 决策点

* **合并到单模块而不是复用两个既有 `*_cull` 模块的拼接**：两类剔除的候选 ABI
  与规则已经相同，差异只在记录归属与压缩策略；合并后一次上传、一个 bind group、
  一套规则，代价是要把两个 5 字记录映射到同一个 `FrameDrawRecord`（用两个
  `From` 实现，字段名本来就一致）。
* **分段而不是交错**：交错排列能让一次 `multi_draw_indirect` 同时吃两类，但会让
  「只跑一类」变成必须重排整块缓冲。分段后 `tile_base = 0`、`scatter_base =
  tile_capacity × 5` 是常量，单类运行的输出天然就是合法前缀。
* **`FrameDrawClasses` 而不是 `Option` 双入参**：调用点写 `TILES_ONLY` 比
  `frame(Some(tiles), None)` 更难写错，且 `NONE` 有明确语义（只清屏）。
* **`FrameDrawFrame` 入参包**：`frame_draw_plan_routed` 原本要 9 个参数，包成
  5 个后不必给函数加 `#[allow(clippy::too_many_arguments)]`（那会触发
  `allow_attributes_without_reason`）。
* **单元测试用 `expect`**：`text/` 下既有 45 个测试全都用 `.expect(...)`/`panic!`
  表达「夹具坏了」，`src/` 侧保持零 `unwrap/expect/panic`。新单元测试沿用既有
  风格而不是另立一套。

## 未完成边界

* 未接入 `planet_terrain_render_graph`：图里还没有一条 pass 直接吃这块合并记录
  缓冲，本模块只产出计划与读回证据。
* 未做两级间接（`multi_draw_indirect_count`）的计数消费端：`plan_counts` 已经
  给出四个数，但还没有 renderer 使用它来省掉一次 CPU 往返。
* 金字塔仍是单层最近深度，不是真正的 HZB 层级采样；这与 `terrain_occlusion`
  的既有边界一致，未在本模块扩大。
* 覆盖的是 Apple M2（Metal）与无适配器两条路径；软件适配器被显式拒绝，
  Vulkan/DX12 未在本机验证。
