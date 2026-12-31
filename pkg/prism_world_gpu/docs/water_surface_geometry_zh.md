# 水文河网 → 可渲染水面几何与 GPU 记录（ABI v1）

版本：Prism 0.1.0（`prism_world_gpu` v0.1.0）  
适用引擎：Prism 0.1.x（`docs/CODE_RULES.md` §5.1 设计文档规范）  
状态：**SHIPPED**（单元 21 + 集成 6 全绿，见 §9；未落地部分见 §10）

## 1. 状态与范围

水面是水文模拟与渲染之间的最后一公里：`prism_world_sim` 已经算出每个 cell 的
水深、水位与 D8 汇流累积，`prism_world_gpu` 需要把它变成能直接画的东西——
带索引的三角形、能上传给 compute 的定长记录、以及一个不会因为「河网比预算大
一点」而在半路分配失败的构建流程。

本切片交付四件事：

1. **整数换算**：`WaterCellSample`（来自 `HydrologyCell` / `RiverReach` 的字段）
   → 该格的 `level_mm / depth_mm / half_width_mm`，全整数定点，无浮点、无查表、
   无迭代。
2. **几何**：逐格四边形 + **按值焊接的 lattice 角点**，相邻 cell 共享边上的顶点
   是同一条记录（同一 `u32` 索引），因此接缝差恒为 0，不是「小于 epsilon」。
3. **GPU 记录**：64 字节 cell 记录 + 16 字节顶点 + 16 字节 strip，全部定长、小端、
   双向往返校验；一个 compute workgroup 展开 64 个 cell = 256 顶点。
4. **四项预算 fail-closed**：河段数 / 顶点数 / 字节 / work 在任何分配或状态变更
   之前检查，各减一即拒，拒绝路径零写入。

已实现：上述四项、主机整数参考孪生（`text/reference/water_surface.rs` 的
`vertex_words` / `vertices` / `bytes`，只吃设备字节、不 import 本 crate）、
WGSL kernel（`src/shaders/water_surface.wgsl`）与 Apple M2 实卡逐字节对照、
`text/unit/water_surface_geometry.rs` 21 个单元测试、
`text/integration/water_surface_gpu.rs` 6 个集成测试。

## 2. 数据源：只读依赖与最小适配层

`prism_world_sim` 的水文产出是 `HydrologyField` / `HydrologyAnalysisCell` /
`RiverReach` / `RiverNetwork`（`pkg/prism_world_sim/src/hydrology.rs:178`、
`river_network.rs:284`）。本切片**不修改**该 crate，也**没有**在
`pkg/prism_world_gpu/Cargo.toml` 里新增 `prism_world_sim` 依赖：本 crate 目前不依赖
`prism_world_sim`，新增一条 crate 间边会把 `prism_world_sim` 的全部传递依赖
（`prism_world_io`、`persist` 等）拉进渲染 crate 的构建图，而渲染层真正需要的
只是每格 6 个标量。

因此适配层是本 crate 内的**值拷贝**结构 `WaterCellSample`（`src/water_surface/math.rs:341`）：

```rust
pub struct WaterCellSample {
    pub coord: WaterCellCoord,   // i32 x, i32 z（水平面，y 为竖直轴，与 CellCoord 同约定）
    pub elevation: i32,          // = HydrologyCell::elevation
    pub water: u32,              // = HydrologyCell::water
    pub ice: u32,                // = HydrologyCell::ice
    pub capacity: u32,           // = HydrologyCell::capacity
    pub accumulation: u64,       // = HydrologyAnalysisCell::accumulation
}
```

`WaterCellSample::total_water()` 是 `water.saturating_add(ice)`，与
`HydrologyCell::total_water()`（`hydrology.rs:178` 附近）同义：冰盖河道的水面与
液态水同高，冻结/融化不改变 `water + ice`，所以水位在相变前后连续。

河网侧同样只取拓扑：`WaterSurfaceReach { cells: Vec<WaterCellCoord> }` 对应
`RiverReach::cells`（**上游→下游**顺序，`river_network.rs:284` 的契约），
`WaterSurfaceInput::ponds()` 对应「有水量但没有被任何 reach 覆盖的 cell」。
适配只需一行 map（`samples.iter().map(|c| WaterCellSample::new(...))`），不做算术，
所以适配层不引入第二套语义。

**为什么不是「直接引用 sim 类型」**：那会让渲染 crate 的公开 API 暴露模拟层的
`HydrologyCell`，任何模拟侧字段改动都变成渲染侧的破坏性变更；反之值拷贝让两层的
演进解耦，代价是调用方要多写一次 `map`。这个取舍记录在 §11。

## 3. 从 cell 水位到水面顶点：整数换算

### 3.1 公式

全部在 `src/water_surface/math.rs`，签名都是 `pub fn`、无 `&mut`、无缓存：

```text
column_mm  = capacity == 0 ? 0
           : clamp(total_water * max_depth_mm / capacity, 0, 4 * MAX_DEPTH_MM)
level_mm   = elevation * elevation_mm + column_mm
half_width = min(min_half_width + ((min(accumulation, 2^16) * flow_gain) >> 8), max_half_width)
```

- `column_mm`（`math.rs:458`）：一格装到 `capacity` 时柱高正好是 `max_depth_mm`；
  超过容量按同一比例继续长高（**不截断到 capacity**），这是池塘能溢流到邻居、而不是
  每个格各自封顶成台地的原因。`capacity == 0` 定义为 0 柱高（无容器的裸岩不积水）。
- `level_mm = elevation * elevation_mm + column_mm`（`math.rs:506` `cell_surface`）：
  地形高度先换成毫米再加柱高，于是水位与柱高共用一个毫米单位。
- `half_width_mm`（`math.rs:480`）：河道断面半宽由汇流累积派生，`>> 8` 是
  「每 256 个累积单位长 `flow_gain_mm` 毫米」，累积先饱和在 `2^16`，乘法不会溢出。

`cell_surface` 返回 `WaterCellSurface { level_mm, depth_mm, half_width_mm }`，三者都是
`i32`。

### 3.2 域（先证再算）

`WaterSurfaceProfile`（`math.rs:202`）的域由 `try_new` / `validate` 检查：
`cell_mm ∈ [16, 4096]` 且**必须偶数**、`elevation_mm ∈ [1, 2^15]`、
`max_depth_mm ∈ [1, 2048]`、`min_half_width_mm ≤ max_half_width_mm ≤ 4096`、
`flow_gain_mm ∈ [0, 256]`。

样本域由 `WaterCellSample::validate`（`math.rs:393`）检查：
`|x|, |z| ≤ 2^16`、`|elevation| ≤ 2^15`、`total_water ≤ 2^18`、`capacity ≤ 2^18`。

这两组界合起来保证 §3.1 的每个中间量都在 `i64` 里：

| 中间量 | 上界 | 由谁保证 |
| --- | --- | --- |
| `total_water * max_depth_mm` | `2^18 * 2^11 = 2^29` | 样本域 + profile 域 |
| `elevation * elevation_mm` | `2^15 * 2^15 = 2^30` | 样本域 + profile 域 |
| `level_mm` | `2^30 + 2^13 < 2^31` | 上面两行 |
| `accumulation * flow_gain` | `2^16 * 2^8 = 2^24` | 饱和 + profile 域 |
| `corner_mm = lattice * cell_mm` | `2^16 * 2^12 = 2^28` | 角点域 + `cell_mm ≤ 4096` |

所有乘法在 `i64` 里做、结果过 `i32::try_from`；越界不是静默饱和而是
`WaterSurfaceError::ArithmeticOverflow`（唯一的 `clamp` 是 §3.1 里写明的柱高上限，
它是模型语义，不是溢出保护）。**因此「域内必不出错、域外必被拒」是可以逐行核对的，
不依赖任何隐式回绕。**

### 3.3 为什么整数能保证同一输入逐位可复现

四条理由，缺一条都成立不了：

1. **没有浮点**。`f32`/`f64` 的 `+ * /` 在 IEEE-754 下是正确舍入的，但 `fma` 是否
   融合、`x87` 80 位中间值、编译器是否把 `a*b+c` 缩成一条指令，都取决于目标与
   优化等级；同一份源码在 `-O0` 与 `-O2` 下可以给出不同的最后一位。整数运算没有
   这个问题：`+ - * / >>` 在 Rust 里对所有平台上都有唯一定义（`/` 与 `>>` 对负数
   向零取整，Rust 明确规定了这一点）。
2. **没有依赖迭代顺序的规约**。`corner_level_mm` 取的是四个角邻格 level 的**最大值**，
   而 `max` 满足结合律与交换律，且在整数上是精确运算——所以遍历顺序不影响结果。
   换成浮点 `max` 仍然精确，但换成「平均」或「按权重求和」就不再成立，这也是本设计
   刻意避开平均的原因（焊接要求角点值是**键的纯函数**，见 §4）。
3. **每个顶点都是键的纯函数**。顶点值 `(x_mm, level_mm, z_mm)` 只依赖
   `(profile, 角点 [x,z], 接触该角点的湿格样本)`，不含「第几个被写入」「邻居是谁」
   这类上下文。同一 key 的两次计算走同一条代码路径、同样的输入，所以逐位相同——
   这是 `two_builds_of_one_input_are_bitwise_identical` 断言的内容（比较的是
   `to_bytes()`，不是数值相等）。
4. **端序在写字节时固定**。内存里的 `i32` 是宿主端序，但 `to_bytes()` 逐字
   `to_le_bytes()`，`decode()` 逐字 `from_le_bytes`，所以「逐位相同」在
   x86_64 与 aarch64 上都是同一串字节（§5.4）。

反过来说，这套论证不覆盖的东西也明确：它不保证**跨 ABI 版本**一致（`abi` 字变了
就该变，见 §5.3），也不保证**跨 `profile`** 一致（换 `cell_mm` 就是换坐标系）。

## 4. 几何：逐格四边形 + 角点按值焊接

### 4.1 为什么不是「沿中心线的变宽条带」

最直接的做法是沿 reaches 中心线生成带宽随流量变化的条带。这个做法在两个地方必然
开裂，而这两处都不是边界情况：

- **汇合点**：`RiverNetwork` 里一个 reach 止于「下一个汇合 cell 的上一个 cell」，
  所以 A.mouth 的下游 cell 才是 B.head——A 与 B 在汇合处**不共享** cell，条带的
  横向断面在汇合 cell 附近会形成 T 型接缝。
- **湖泊**：积水区根本没有中心线，条带无法覆盖。

要修就得在汇合处引入「扇形补片」，并在补片与条带之间做顶点吸附。吸附意味着
**容差**，容差意味着「两端算出来的坐标差 1 mm 也算焊接」，于是接缝不再是 0 而是
「≤ 1 mm」。任务要求的是「差 0 或可证上界」，而容差方案连「可证上界」都给不干净
（它会随数据漂移）。

### 4.2 采用的方案：表面是格子高度场

水面被建模成**逐格四边形的高度场**：每个湿 cell 贡献一个 quad，quad 的四个角是
**lattice 角点**（cell 的格点坐标，不是格心），相邻 cell 的 quad 在共享边上用
**同一个** lattice 角点，于是它们在索引里就是同一个顶点。

- **角点值**：`corner_level_mm(input, profile, coord, corner)`（`topology.rs:195`）
  取接触该角点的四个 cell 里**有水的**那些的 `level_mm` 的**最大值**；四个都干时
  退化为该 cell 自己的 level。这个值只依赖角点坐标 `[x, z]` 与水文的湿格集合，
  不依赖「是谁先算的」。
- **角点坐标**：`corner_lattice(coord, corner)`（`math.rs:539`）把
  `corner ∈ {0,1,2,3}` 映射成 `0=(x,z), 1=(x+1,z), 2=(x,z+1), 3=(x+1,z+1)`
  （`corner & 1` 取 x 步、`corner >> 1` 取 z 步），所以两个共享边的 cell 会用
  **相同的整数对**命名同一个角点。
- **焊接**：`WaterSurfaceMesh::build` 用 `BTreeMap<[i32;2], u32>` 把角点对映射成
  顶点下标（`topology.rs:237` 起），`emit_cell` 对四个角点做 `entry().or_insert_with()`。
  命中已有角点就复用下标，不新写顶点。
- **索引**：`WATER_SURFACE_QUAD_INDICES = [0, 2, 1, 1, 2, 3]`，两个三角形
  `(0,2,1)` 与 `(1,2,3)` 的 `e1 × e2` 的 **y 分量都 > 0**（+Y 朝上），与
  `pkg/prism_world_terrain/src/bake.rs:610` 的 `[a,c,b,b,c,c+1]` 约定一致。
  `every_water_triangle_faces_up` 逐个三角形验算朝向。

### 4.3 「共享顶点 / 边界无裂缝」的实测证据

不是断言，是三个可直接复现的量：

1. **索引相同**：`shared_edge_corners_weld_to_one_vertex_with_zero_seam_difference`
   断言共享角点 `[1,0]` 的 `vertex_index_at([1,0]) == 1`，且两个引用者
   （cell `(0,0)` 的 corner 3、cell `(1,0)` 的 corner 2）读到的
   `vertex_at(key)` 是**同一条**记录，位置误差 `worst = 0` mm。
2. **字节差 0**：`two_reaches_sharing_a_lattice_line_do_not_crack` 对共享线 `z=1`
   上的两个角点分别从上游行（corner 2）与下游行（corner 0）**独立**计算
   `corner_level_mm`，`max_difference = 0`（真实运行打印：
   `2 reaches, 4 cells, 2 shared lattice corners, worst seam difference 0 mm,
   9 welded vertices for 16 quad corners`）。
3. **上界证明**（对任意输入成立，不只是夹具）：设角点 K 被 cell A 与 cell B 共享。
   两者的 `corner_level_mm` 都等于 `max{ level(c) : c ∈ N(K), c 湿 }`，其中
   `N(K)` 是 K 的四个角邻格——这个集合**只由 K 决定**，与 A、B 无关。`max` 在整数上
   是精确的，所以两次计算的结果是同一个 `i32`，`|Δ| = 0`（不是一个需要 epsilon 的
   小数）。坐标同理：`corner_mm` 用 `corner_lattice` 的同一整数对乘同一个 `cell_mm`，
   `|Δx| = |Δz| = 0`。标志字恒为 0（`WATER_SURFACE_VERTEX_FLAGS`），也不会分歧。

   这就是「按值焊接」比「按位置焊接」强的地方：**判等发生在构造顶点的唯一键上，
   而不是在算完之后对浮点坐标做距离测试**。即使两个 `level_mm` 差 1 mm（不同数据），
   它们也会被算出两个不同的顶点、并在网格里留下 1 mm 的台阶——但那不是裂缝，
   而是数据本身的不连续，渲染上表现为可见的台阶，测试能定位到具体角点。

### 4.4 条带与一条 draw

`WaterSurfaceStrip`（16 字节）把索引缓冲切成互不重叠的区间，每个区间就是**一条
draw**：

- **reach**：一个 reach 的所有四边形，`first_index` 递增、`index_count = 6 * cells`，
  `reach` 字段是该 reach 在输入里的下标（`KIND_REACH = 0`）。
- **pond**：每个湿地 cell 一条，`reach = STRIP_NO_REACH (u32::MAX)`
  （`KIND_POND = 1`）。

`strips_partition_the_index_buffer_into_one_draw_each` 逐个断言
`first_index == cursor`、`end_index == cursor + count`、最后 `cursor == indices.len()`，
所以条带既不重叠也不留空洞——一条 draw 一次 `draw_indexed` 就够。

### 4.5 宽度

任务的措辞是「宽度随流量**或**河道格宽度派生」。本切片采用后者：河道宽度 = 该格的
lattice 宽度（`cell_mm`），因为四边形方案的接缝零裂缝**依赖**「角点只由 lattice
坐标决定」；一旦角点随流量横向移动，两个相邻 cell 对同一角点就会给出不同坐标，
按值焊接立刻失效。

流量派生的半宽没有被丢掉：`half_width_mm` 照 §3.1 换算，写进
`WaterSurfaceCellRecord` 的 word 13（§5.3），随记录上传到设备端，供后续
「变宽细分 pass」直接使用（kernel 不读它）；单元测试
`cell_surface_is_a_pure_integer_function_of_the_sample` 断言它随 `accumulation`
单调不减、在 `max_half_width_mm` 饱和。变宽 pass 本身列为未完成边界（§10）。

## 5. 记录布局与 ABI v1

所有记录都是**定长、纯整数、小端**。「端序无关」的含义是：写用 `to_le_bytes()`、
读用 `from_le_bytes()`，因此字节流与宿主端序无关；设备端按 `u32` 数组读，WGSL 的
`array<u32>` 布局也就是小端字节序的 `u32` 序列。

### 5.1 顶点 `WaterSurfaceVertex`：16 字节 / 4 word

| 偏移 | 类型 | 字段 | 说明 |
| --- | --- | --- | --- |
| 0 | `i32` | `x_mm` | 角点 x，毫米 |
| 4 | `i32` | `height_mm` | 角点水位，毫米 |
| 8 | `i32` | `z_mm` | 角点 z，毫米 |
| 12 | `u32` | `flags` | 保留，ABI v1 恒 0 |

`flags` 保留为 0 而不是存「这是第几个角点」：焊接后一个顶点可能被多个 cell 的
不同 corner 引用，若把 corner 索引写进顶点，先写入者的 corner 就决定了字节，
共享顶点的字节会随遍历顺序变化，接缝不再是 0。（这是实现期发现并修掉的一个真实
缺陷，测试 `two_builds_of_one_input_are_bitwise_identical` 复现它。）patch 种类在
strip 上，不需要挤进顶点。

`words() -> [u32;4]`、`to_bytes() -> [u8;16]`、`decode(&[u8]) -> Result<Self, _>`、
`decode_all(&[u8]) -> Result<Vec<Self>, _>`（长度必须是 16 的整数倍，否则
`ShortSlice`）；`validate()` 检查 `flags == 0`。

### 5.2 条带 `WaterSurfaceStrip`：16 字节 / 4 word

| 偏移 | 类型 | 字段 |
| --- | --- | --- |
| 0 | `u32` | `first_index` |
| 4 | `u32` | `index_count`（6 的倍数） |
| 8 | `u32` | `reach`（`u32::MAX` = 无） |
| 12 | `u32` | `kind`（0 = reach，1 = pond） |

### 5.3 单元记录 `WaterSurfaceCellRecord`：64 字节 / 16 word

| word | 类型 | 字段 | 说明 |
| --- | --- | --- | --- |
| 0 | `i32` | `x` | 格点 x |
| 1 | `i32` | `z` | 格点 z |
| 2 | `i32` | `level_mm` | 格心水面高度 |
| 3 | `i32` | `depth_mm` | 柱高 |
| 4–7 | `[i32;4]` | `corner_0..3_mm` | 四个角点的**焊接后**高度 |
| 8 | `u32` | `flags` | bit0 = 河道（`FLAG_CHANNEL`），bit1 = 池塘（`FLAG_POND`） |
| 9 | `u32` | `accumulation` | 饱和到 `u32` 的汇流累积 |
| 10 | `u32` | `water` | 总水量（液态 + 冰，`total_water()`） |
| 11 | `u32` | `capacity` | 容量 |
| 12 | `i32` | `elevation` | 地形高程（原始单位） |
| 13 | `i32` | `half_width_mm` | 流量派生半宽（§4.5） |
| 14 | `u32` | `reserved_1` | 保留，必须为 0 |
| 15 | `u32` | `abi` | **1**（`WATER_SURFACE_ABI_VERSION`） |

`decode` 校验 word 15 等于当前 ABI（否则 `AbiMismatch`）、`reserved_1 == 0`
（否则 `ReservedWordNotZero`）、`flags` 只用 `CELL_FLAGS` 里的位（否则
`ReservedWordNotZero { word: stray }`）。把 ABI 放在**最后一个** word 是刻意的：扩容时
新字段插在 word 14 之前，旧 reader 读旧布局会先在 word 15 上失败，不会把新字段
误当 ABI。word 13 是留给变宽 pass 的（§4.5），kernel 不读它——记录里已经有主机
算好的半宽，设备端要做变宽不需要第二次上传。

### 5.4 uniform `WaterSurfaceParams`：16 字节 / 4 word

`[cell_mm: u32, count: u32, abi: u32, workgroup: u32]`。kernel 只信 `count` 与
`cell_mm`，`abi`/`workgroup` 是给读回对账用的自描述（设备端不校验，主机侧
`upload` 每次写入当前值，测试读回时比对）。

### 5.5 双向校验

`to_bytes()` / `decode()` 都各有一个往返测试：

- `vertex_records_round_trip_their_little_endian_bytes`：构造 `(1_000, 5_500, -2_000, 0)`
  等值，断言 `to_bytes()` 的四个 word 是 `1000 / 5500 / -2000 / 0` 的
  **小端字节**（含负数的 `0xFFFFF830` 之类），`decode` 回来相等，`decode` 短切片
  报 `ShortSlice { required: 16, available: 12 }`，坏 flags 报错。
- `cell_records_round_trip_and_pin_the_abi_word`：64/16 word 往返、word 15 == 1、
  word 13 == `half_width_mm`（且等于 `half_width_mm(&profile, accumulation)`）、
  word 14 非 0 报 `ReservedWordNotZero { word: 1 }`、ABI 改 2 报 `AbiMismatch`。

## 6. kernel 与 dispatch 规模

`src/shaders/water_surface.wgsl`，入口 `water_surface_main`，
`@workgroup_size(64, 1, 1)`：

- binding 0：`uniform WaterSurfaceParams`（16 字节）；
- binding 1：`cells: array<u32>`，`storage` + **只读**（64 字节 / 16 word 一格）；
- binding 2：`vertices: array<u32>`，`storage` + 读写（16 字节 / 4 word 一顶点）。

一条 invocation 处理**一个 cell**，写 4 个顶点：

```wgsl
let record = cell * 16u;
let dx = i32(corner & 1u);
let dz = i32((corner >> 1u) & 1u);
let x_mm  = (x + dx) * cell_mm;
let z_mm  = (z + dz) * cell_mm;
let level = bitcast<i32>(cells[record + 4u + corner]);
let base  = (cell * 4u + corner) * 4u;
vertices[base + 0u] = bitcast<u32>(x_mm);
vertices[base + 1u] = bitcast<u32>(level);
vertices[base + 2u] = bitcast<u32>(z_mm);
vertices[base + 3u] = 0u;
```

规模：

- **一个 workgroup** = 64 个 cell = **256 个顶点** = 4 KiB 顶点 + 4 KiB 记录。
- **一次 dispatch** = `ceil(cells / 64)` 个 workgroup（`encode` 里 `div_ceil`），
  测试夹具 5 个 cell → 1 个 workgroup。
- **一条 draw** = 一个 strip（§4.4）。
- 设备端读回：`encode_readback(encoder, dst, offset, cells)` 把
  `cells * 64` 字节从 vertices 拷到 dst（dst 必须有 `MAP_READ | COPY_DST`）。

**门禁**：`the_shader_is_the_documented_integer_kernel` 用 `wgpu::naga` 解析 + 校验
shader，并断言：恰好一个 entry point 且名为 `water_surface_main`；`workgroup_size ==
[64,1,1]`；恰好 3 个 binding 且 group 都是 0；binding 0 在 `AddressSpace::Uniform`；
binding 1 是 `Storage { access: LOAD }`（只读）；binding 2 是 `Storage { access:
LOAD | STORE }`；所有标量/向量类型的 kind 都不是 `Float`（整数-only 的结构性证据）。

## 7. 四项预算与字节模型

`WaterSurfaceBudget { max_reaches, max_vertices, max_bytes, max_work }`
（`src/water_surface.rs:199`），`try_new` 拒绝全零（`DegenerateBudget`）；
`admit(&plan)` 按**声明顺序** reaches → vertices → bytes → work 检查，第一个不满足
的维度返回 `BudgetExceeded { dimension, required, limit }`。

`plan(input)`（`topology.rs:81`）是**纯计数**，不分配任何 `Vec`/`BTreeMap`
（它只做 `checked_add`/`checked_mul`），所以候选调用方可以在分配之前问「我装得下
吗」。计费口径（`cells` = reach cells + pond cells）：

| 维度 | 公式 | 4 cells 夹具 |
| --- | --- | --- |
| `reaches` | `input.reaches().len()` | 2 |
| `vertices` | `4 * cells`（焊接前的**上界**） | 16 |
| `indices` | `6 * cells` | 24 |
| `bytes` | `64*cells + 16*vertices + 4*indices` | 608 |
| `work` | `1*cells + 6*cells + 3*(2*cells)` | 52 |

顶点按 `4 * cells` 计（焊接会减少实际顶点数，夹具里 16 → 9），这是**保守上界**：
预算在焊接之前就能判定，不需要先建 map。`bytes` 只算本 crate 自己拥有的三块
（记录 / 顶点 / 索引），uniform 的 16 字节在 GPU 阶段单独计（§8）。

**实测**（`plan_matches_the_built_mesh` 打印）：
`plan: 2 reaches, 4 cells, 16 vertices, 24 indices, 608 bytes, 52 work`。

## 8. 失败关闭

两层，都是「检查在前、写入在后」：

**构建层**（`WaterSurfaceBuilder::rebuild`）：先在**局部** `WaterSurfaceMesh` 上
`build`，成功才 `self.mesh = mesh`；失败只让 `refused += 1`，`rebuilds` 不变，
mesh 保持上一次的内容。`each_budget_dimension_refuses_at_one_under_and_writes_nothing`
把四个维度各减一（1 / 15 / 607 / 51），逐个断言：

- 返回的正是 `BudgetExceeded { dimension, required, limit == required - 1 }`；
- `builder.refused() == 1`、`builder.rebuilds() == 0`；
- `builder.mesh() == &WaterSurfaceMesh::default()`（**零写入**）。

再断言「恰好等于上界」时同一份输入被接纳（`rebuilds == 1`、4 条记录），证明上面的
相等不是空转。`a_refused_rebuild_keeps_the_previous_mesh` 再验一次「拒绝不破坏已有
内容」。

**设备层**（`GpuWaterSurface::new` / `upload` / `encode` / `encode_readback`）：

- `new`：先 `profile.validate()`，再算 `record_bytes = capacity * 64`、
  `vertex_bytes = capacity * 64`、`owned = record_bytes + vertex_bytes + 16`，
  与 `max_buffer_bytes` 比；**再**与 `device.limits().max_storage_buffer_binding_size`
  逐 buffer 比（`DeviceLimitExceeded { limit, required, allowed }`）；**之后**才
  逐个 `create_buffer`。
- `upload`：`records.len() > capacity` 直接拒（`CapacityExceeded`），先于任何
  `write_buffer`；逐条 `validate()` 也在写入之前，一条不是小端合法记录就整批不写。
- `encode`：`cells > capacity` 拒；`cells == 0` 直接返回（不编码空 dispatch）。
- `encode_readback`：`offset + cells*64` 超出目标 buffer 的 `size` 就拒
  （`ReadbackTooShort`），先于 `copy_buffer_to_buffer`。

集成测试 `the_stage_refuses_every_ceiling_before_writing` 逐条验证：footprint 656
（320 记录 + 320 顶点 + 16 uniform）减 1 → `BufferBudgetExceeded { required: 656,
limit: 655 }`；容量 5 上传 6 条 → `CapacityExceeded { required: 6, capacity: 5 }`；
`encode(6)` 同；读回目标 319 字节 → `ReadbackTooShort`；最后提交那个**只装了拒绝
路径**的 encoder，读回全 0——证明拒绝路径一个字节都没写。
`a_cell_over_capacity_is_refused_before_the_records_are_rewritten` 再验「拒绝后
旧记录仍然正确」（读回与孪生逐字节相同）。

## 9. 验证（真实运行）

命令与真实输出：

```text
$ CARGO_TARGET_DIR=/private/tmp/prism-t-water CARGO_PROFILE_DEV_DEBUG=0 \
  CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=3 \
  cargo test -p prism_world_gpu --features "gpu terrain_scatter" --offline
...
test result: ok. 325 passed; 0 failed   (lib: 基线 304 + 新增 21)
test result: ok. 487 passed; 0 failed   (28 个 target 合计；基线 460 + 新增 27)
```

- **总量**：487 passed / 0 failed（27 个 target + 1 个 doc-tests target）。
  `--skip water_surface` 的对照跑得 466（= 487 − 21 个单元测试；集成 target 的 6 个
  测试名不含 `water_surface` 所以仍计入），故**基线 460，增量 +27**，
  `--lib` 那一跑另外报 `304 filtered out`，把 lib 基线钉在 304。
- **GPU**：Apple M2 / Metal / `IntegratedGpu`（`evidence()` 打印
  `AdapterEvidence { backend: "Metal", device_type: "IntegratedGpu", device: "Apple M2", ... }`），
  6 个集成测试全绿：
  - `hardware_readback_is_byte_identical_to_the_host_twin`：5 个 cell、20 个 quad 角点、
    读回 320 字节，与孪生 `twin::bytes` **差 0 字节**（逐字节循环比较，打印差异数）；
  - `every_readback_vertex_is_the_welded_mesh_vertex_of_its_corner`：20 个角点逐个
    断言「读回字节 == 焊接 mesh 顶点字节」，20 个角点焊成 **13** 个顶点；
  - `two_dispatches_of_one_upload_are_byte_identical`：同一上传两次 dispatch 逐字节相同；
  - 另外三个是 shader 门禁与两条 fail-closed 路径（§6、§8）。
- **单元测试**（21 个）关键行：
  - `2 reaches, 4 cells, 2 shared lattice corners, worst seam difference 0 mm,
    9 welded vertices for 16 quad corners`；
  - `plan: 2 reaches, 4 cells, 16 vertices, 24 indices, 608 bytes, 52 work`；
  - `test result: ok. 21 passed; 0 failed; ... 304 filtered out`。
- **格式与静态检查**：`cargo fmt -p prism_world_gpu -- --check` 退出 0；
  `cargo clippy -p prism_world_gpu --features "gpu terrain_scatter" --all-targets
  --offline` 对本切片 6 个文件零诊断（既有文件告警未新增）。
- **生产代码禁用项**：`src/water_surface.rs`、`src/water_surface/{math,record,topology}.rs`、
  `src/water_surface_gpu.rs` 里 `unwrap(` / `expect(` / `panic!` / `todo!` / `unsafe ` /
  `println!` 六个模式计数均为 0（`unwrap_or` / `unwrap_or_else` 是 `Option`/`Result`
  的正常取值，不是 `unwrap`；字面量扫描按 `unwrap(` 计）。

## 10. 未完成边界

| 项 | 现状 | 缺口 |
| --- | --- | --- |
| 流量派生的**变宽条带** | 半宽已换算并进记录，几何仍按格宽 | 需要「沿中心线重采样 + 断面细分」的第二趟 pass，且要重新解决汇合处 T 型接缝（§4.1）；在此之前 `half_width_mm` 只是随记录上传的元数据 |
| 每条 reach 的**河道中心线偏置** | 无 | 现在 quad 严格贴 lattice，河道在格内居中；真实河道应受地形梯度偏置 |
| 水面**法线/UV** | 无 | 顶点 16 字节已用满，加字段要升 ABI v2（word 15 的检查会先失败，是预期的迁移点） |
| **湿格判定** | `total_water > 0` | 没有「薄膜水不生成几何」阈值，`water = 1` 也会造一个 quad；阈值应在适配层按项目口径给 |
| **冰面** | 冰计入 `total_water`，与液态同高 | 没有独立的冰颜色/粗糙度通道，也没有「冰盖不随风起波」的表现层标记 |
| **跨 chunk 边界** | 输入是一次性给出的全量 | chunk 流式加载时，chunk 边界上的角点需要跨 chunk 共享顶点池；当前 `build` 是全量的，边界外的邻格缺样本会退化成「只按湿格取 max」 |
| **GPU 侧 strip 生成** | 主机建索引，设备只展顶点 | 索引/shrip 仍在主机（本切片的目标是「顶点展开 + 记录」）；把 strip 也搬上设备需要设备端前缀和 |
| **变宽与重焊的稳定性** | — | 任何让角点坐标依赖于「哪些 cell 湿」之外的量（流量、法线）都会破坏按值焊接的键唯一性，`PLANNED` 时要重新设计键 |
| **跨 ABI/跨 profile 复现** | 不承诺 | §3.3 只承诺同一 ABI + 同一 profile 下逐位相同 |
| **多 LOD** | 无 | 远距离水面应降采样成更大的 quad；当前 `cell_mm` 是单一分辨率 |

## 11. 多维质量评估

| 维度 | 现状 | 依据 / 取舍 |
| --- | --- | --- |
| 性能 | 满足 | 构建 O(cells·log vertices)（`BTreeMap` 焊接）；`plan` 零分配、纯 `checked_*`；GPU 每 cell 一条 invocation、写 4 个 16 字节顶点，无原子、无分支发散（只有 `cell >= count` 的尾判断）；无 `unsafe`、无浮点、无锁 |
| 效果 | 满足 | 接缝差 **0 mm**（实测，非 epsilon）；全部三角形 +Y 逐个数过；13 顶点覆盖 20 个 quad 角点；实卡读回与孪生 **0 字节差异** |
| 易用性 | 部分 | `WaterSurfaceWorld::new().with_reach(..).with_pond(..).with_sample(..)` 链式构造，`plan_and_admit` 一个函数给调用方做预算闸门；**缺口**：`WaterSurfaceInput` 是 trait，跨 crate 适配（`HydrologyField` → 样本）需要调用方写 10 行 `map`，没有提供 `From` 实现（避免把 sim 类型拖进本 crate 的公开 API，见 §2） |
| 易维护性 | 满足 | 四个文件单一职责（`math` 换算 / `record` 布局 / `topology` 拓扑 / `water_surface` facade）；`src/` 零测试、测试全在 `text/`；每个模块顶部 `//!` 讲 why；`WaterSurfaceError` 22 个变体各自可定位 |
| 易拓展性 | 部分 | 记录靠 word 15 的 ABI 检查支持「加字段并让旧 reader 失败」；strip 的 `kind` 可加新种类；**未覆盖**：变宽、法线/UV、多 LOD、GPU 侧索引生成（§10），其中变宽会动焊接键，属于要重新设计的扩展而不是加字段 |
| 易迭代性 | 满足 | 纯新增：`lib.rs` 只加 `pub mod`/`pub use`，既有 API/ABI 未动；既有 460 个测试全绿（487 = 460 + 27）；版本文档见 `docs/version/v0.1.0.md` |
| 健壮性 | 满足 | 全部 `Result`；域外的坐标/高程/水量/容量在换算前被拒；`plan` 阶段就拒，不是分配完之后；拒绝路径零写入（构建层与设备层各测一遍）；`capacity == 0` 定义为 0 柱高而不是除零 |
| 安全 | 满足 | `#![forbid(unsafe_code)]`；`u32`→`i32` 全部走 `try_from`/`checked_*`；设备限制（`max_storage_buffer_binding_size`）在 `create_buffer` 之前检查；shader 只读记录、只写自己那 4 个顶点，无越界写路径（`cell >= count` 早退） |

### 11.1 关键取舍

- **偏向「零裂缝」牺牲「河道居中」**：逐格四边形让接缝成为坐标恒等式（差 0），
  代价是河道被吸附到 lattice 上，丢失了中心线偏置与变宽。反过来（条带 + 吸附）
  能得到更好看的河道，但接缝只能给「≤ epsilon」的上界——任务要求的是差 0 或可证
  上界，而 epsilon 方案的上界会随数据漂移。
- **偏向「解耦」牺牲「便利」**：不引入 `prism_world_sim` 依赖、用值拷贝适配层，
  渲染 crate 不被模拟层的字段改动牵连，代价是调用方多写一次 `map`（§2）。
- **偏向「可复现」牺牲「表现力」**：全整数定点，无浮点法线/插值；水面细节
  （波纹、法线混合）留给表现层，本层只保证几何与记录逐位可复现。
- **偏向 fail-closed 牺牲「尽力而为」**：预算差 1 就整批拒绝（不是截断到预算），
  一次拒绝不留下半个 mesh；大世界必须按 chunk 切片喂给 builder，而不是让它
  「尽量画」。
- **已知未覆盖项**：§10 全表。
