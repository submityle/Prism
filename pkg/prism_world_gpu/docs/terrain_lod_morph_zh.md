# 地形 LOD 过渡：GPU 顶点 morph

## 状态

`gpu` feature 下的 `terrain_lod_morph` 把 `prism_world_terrain` 已经算出来的
阶梯规则搬到 GPU 上：给定一段过渡带（coarse rail / fine rail 与一个阶梯节点
`i/d`），compute kernel 把每个 fine 顶点从"弦上的插值点"位移到细 LOD 位置，
位移量由 ladder 权重决定。

已实现：64 字节 morph 顶点 ABI、`Q0.32` 定点段内参数、逐顶点的 ladder 权重
（作为整数 `level`/`delta` 过 ABI）、单 workgroup-64 的 compute kernel、
顶点/记录/读回三种预算、Apple M2/Metal 实卡读回与 CPU 阶梯逐位对照。

已实现（驻留）：`terrain_lod_morph_residency` 把 morph 记录缓冲按"面 owner +
边"驻留起来，同键重建不涨字节，驱逐后重插逐位还原（见"驻留与增量重建"）。

未实现：产品渲染帧接线（`prism_render_*` 不改）、顶点着色器侧的 morph
（本模块只产出位置记录）、法线/切线的 morph、cross-face 焊接的 GPU 侧等价、
跨进程的烘焙结果缓存（只做进程内驻留，不落盘）。

## 为什么是 compute 预烘焙而不是 vertex-stage

两条路都可以用同一份 ABI。选 compute 的理由是**同一批次可以被多种消费者复用**：

- 顶点着色器里做 morph 意味着每个 draw call 都要带全部三个位置槽（96 字节的
  fetch）与权重解码，阴影 pass / 深度预 pass / 法线 pass 各付一次；
- compute 预烘焙一次到 16 字节的位置记录，后续所有 pass 只读记录，且记录可以
  直接喂给 `planet_terrain_render_graph` 的 indexed draw 作为顶点缓冲；
- 预算与失败点前移到"上传之前"，而不是"第一次 draw 时"。

代价是多一个 dispatch 与一个 16 字节/顶点的中间缓冲，见"预算"一节。

## ABI

版本：`TERRAIN_LOD_MORPH_ABI_VERSION = 1`。三个结构都是扁平的 32 位字网格，
没有隐式 padding（`vec3<f32>` 在 storage 数组里会被撑到 16 字节 stride，所以三个
位置槽直接写成 `vec4<f32>`，占位词属于 ABI 而非余量）。

### 输入顶点（64 字节 / 16 字）

| 偏移 | 字 | 字段 | 含义 |
|------|----|------|------|
| 0 | 0..3 | `fine` | 细 LOD 目标位置（米），`.w` 是占位词 |
| 16 | 4..7 | `coarse_a` | 弦起点（coarse 锚点），`.w` 是占位词 |
| 32 | 8..11 | `coarse_b` | 弦终点（下一个 coarse 锚点），`.w` 是占位词 |
| 48 | 12..15 | `params` | `[local_q32, level, delta, reserved]` |

`params[0]` 是段内参数 `r / 2^delta` 的 `Q0.32` 定点编码，即
`r << (32 - delta)`。因为 `delta ≤ 8`，低 `32 - delta` 位必为 0，编码无损；
kernel 用 `f32(local_q32) * 2^-32` 解码，对 `delta ≤ 8` 的所有 `r` 都精确。

`params[1..3]` 是整数 `level` 与 `delta`，不是浮点权重：kernel 自己算
`f32(level) / f32(delta)`，与 CPU 阶梯里的 `level as f32 / delta as f32` 是同一条
IEEE-754 除法，所以两边逐位相同（单测 `weight_is_bit_identical_to_the_cpu_division`
覆盖 `delta ≤ 8` 的全部 45 个节点）。

`params[3]` 与三个占位词必须是 0；非 0 报 `ReservedWordNotZero`，这样把
"写了一个 morph 不使用的 `w` 分量"当成错误而不是静默忽略。

### 输出记录（16 字节 / 4 字）

| 偏移 | 字段 | 含义 |
|------|------|------|
| 0 | `position.x` | morphed X（米） |
| 4 | `position.y` | morphed Y（米） |
| 8 | `position.z` | morphed Z（米） |
| 12 | `applied_weight` | 本顶点实际使用的 ladder 权重 |

第四个分量回写权重，是为了让下游（或测试）区分"morph 到 0 权重"与"没有 morph
过"：前者是合法几何，后者是缓冲没写。

### dispatch uniform（16 字节）

`[count, reserved0, reserved1, reserved2]`；kernel 用 `count` 做边界检查，因此
启用顶点数小于容量时不会越界写记录。

## morph 规则：复用 CPU 阶梯，不发明新规则

CPU 侧（`pkg/prism_world_terrain/src/dc_lod_multilevel.rs`）的阶梯是

```
P(i, j) = lerp(chord, fine[j << (d - i)], i / d)
chord   = lerp(coarse[n >> d], coarse[(n >> d) + 1], (n & (2^d - 1)) / 2^d)
```

其中 `d = delta`、`i = level`、`n` 是 fine lattice 下标。GPU 侧逐字复现这个式子，
只把 `i/d` 换成整数 `level`/`delta`、把 `(n & mask)/2^d` 换成 `Q0.32`：

```
local  = f32(local_q32) * 2^-32        // == r / 2^d，精确
weight = f32(level) / f32(delta)       // == i / d，与 CPU 同一条除法
chord  = coarse_a + (coarse_b - coarse_a) * local
morphed = chord + (fine - chord) * weight
```

顶点对应关系由 `TerrainLodMorphBatch::push_band` 生成，规则与 CPU 的
`Ladder::level_offset` 完全一致：

- band 的顶点是 fine lattice `0..=S·2^delta`（闭合 band 为 `0..S·2^delta`），
  即 CPU sheet 的 level-`delta` 环；
- 第 `n` 个顶点的锚点是 `coarse[n >> delta]`，弦终点是它的下一个锚点（闭合
  band 的最后一个段回卷到 `coarse[0]`），段内步长是 `n & (2^delta - 1)`；
- 所以 level-`i` 环的第 `v` 个节点就是 band 的第 `v << (delta - i)` 个顶点，
  与 CPU 的 `offset(i) + v` 一一对应。

单测 `every_ladder_node_matches_the_cpu_sheet_bit_for_bit` 直接拿 shipped
`DcMultiLevelTransition` 当参考：对 `delta ≤ 4`、每个 level、每个节点，断言
"kernel 算术的 host 镜像"与 CPU sheet 的 `positions()` **逐位相等**（不是近似）。
CPU 参考实现没有第二份拷贝，测试用的就是产品代码。

## 误差界

解析上界：morph 由两次单精度 lerp 组成，每次 `a + (b - a) * t` 在 `f32` 里有三次
舍入（减法、乘法、加法），所以

```
|morph_gpu - morph_cpu| ≤ 2 · u · (1 + max|p|),  u = 2^-24
```

其中 `max|p|` 是参与的坐标绝对值上界。基准 fixture（`|p| ≤ 1`）给出
`≈ 4.8e-7`；实测 fixture（`max|p| = 33.3`）给出 `≈ 4.1e-6`。

实测（Apple M2 / Metal，5 个 GPU 测试全绿）：

| 场景 | 偏差 |
|------|------|
| 精确二进制分数 fixture，level 0/1/2/3 全部节点 | `0e0`（逐位相同） |
| 非精确坐标（`0.1`、`0.7`、`-33.3` 等），level 2 / delta 4 | `1.9073486e-6`，上界 `4.0888785e-6` |

精确 fixture 上为 0 说明 operand 顺序没有意外重排；非精确 fixture 上有 2 ULP
级别的差，落在上界内，说明 Metal 没有做超出允许范围的 FMA 收缩（若做了，
差值会超过 `2·u·(1+max|p|)`）。

注意"逐位确定性"的边界：**同一适配器上重跑**逐位相同（GPU 测试
`hardware_readback_is_bit_identical_across_reruns` 断言三次重跑的全部 `f32`
位模式相同）；跨适配器不承诺逐位相同，只承诺上面的误差界。

## 预算与 fail-closed

| 项 | 上限 | 越界错误 |
|----|------|----------|
| `delta` | `TERRAIN_LOD_MORPH_MAX_DELTA = 8`（= `DC_MULTILEVEL_MAX_DELTA`） | `DeltaTooLarge` |
| `level` | `≤ delta` | `LevelExceedsDelta` |
| ratio | `2^delta`，必须是 2 的幂 | `RatioNotPowerOfTwo` / `RatioTooLarge` |
| 顶点数 | `TERRAIN_LOD_MORPH_MAX_VERTICES = 2^22` | `VertexLimitExceeded` |
| 顶点字节 | `max_vertex_bytes` | `VertexByteBudgetExceeded` |
| 记录字节 | `max_record_bytes` | `RecordByteBudgetExceeded` |
| 缓冲总量 | `new(..., max_buffer_bytes)` | `BufferBudgetExceeded` |
| 上传顶点数 | `capacity` | `VertexCountExceedsCapacity` |
| batch 长度 | `batch.len()` | `BatchTooSmall` |
| 读回缓冲 | 目标 buffer 大小 | `ReadbackTooSmall` |
| 段内步长 | `< ratio` | `LocalStepOutOfRange` |
| 定点精度 | 低 `32 - delta` 位必须为 0 | `LocalQuantisationNotExact` |
| 坐标 | `|c| ≤ 1e6` 且有限 | `NonFiniteCoordinate` / `CoordinateOutOfRange` |
| 别名 | coarse/fine 不能是同一 slice | `RailAliased` |

所有检查都在写入前完成：一个被拒绝的 band 不会给 batch 留下半个 band
（`rejected_band_leaves_earlier_bands_intact` 断言已接受的 band 字节不变），
一个被拒绝的 `new` 不会分配任何 buffer。

## 驻留与增量重建

`terrain_lod_morph_residency` 回答的是"每帧重算还是缓存"：一条 tile 边上的
morph 带只随「owner tile、边、ladder 节点、模板版本、顶点字节」变化，所以可以
驻留，并且只重建真正变了的那一条。

### 键：owner + 边，不是 LOD 节点

`TerrainLodMorphBandKey` 由 `TileKey`（面 + level + x + y）与 `TileEdge`
（West/East/South/North）组成。LOD 变化必须**改键以外的东西**——把节点写进键
会让每级 LOD 各留一份，驻留量随相机移动线性膨胀；本模块因此把 `level`/`delta`
与 `template_version` 放在值里，重建时原地替换。

`TileEdge` 没有 `Ord`（它的顺序是渲染顺序而非地址顺序），所以表用 `HashMap`，
迭代顺序由 `edge_rank()`（West 0 / East 1 / South 2 / North 3）显式排序，
`bands()` 因此是确定序，`encode_all` 的 dispatch 顺序也确定。

### 两层：主机账本 + 设备缓存

| 层 | 类型 | 职责 |
|----|------|------|
| 纯逻辑 | `TerrainLodMorphResidency` | 准入、字节记账、变更分类、顶点字节镜像；无 GPU、无 adapter 也能测 |
| 设备 | `TerrainLodMorphCache` | 一条 pipeline、每 band 三个 buffer（顶点/记录/uniform）与一个 bind group |

每 band 字节 = `vertices × (64 + 16) + 16`，即顶点缓冲 + 记录缓冲 + dispatch
uniform，与 `GpuTerrainLodMorph::logical_bytes` 同口径，两层的账可以直接相加。

每 band 独立 buffer 而不是一个大 slab：storage binding 的对齐是 256 字节，
slab 会把"绑定偏移"变成 ABI 的一部分，且重建要重写整块；per-band 全在偏移 0，
一次重建只写这一条。

### 重建顺序：template → shape → ladder → geometry

`insert` 与 `upload_band` 按此顺序比较，返回 `TerrainLodMorphChange`：

1. `Rebuilt(TemplateChanged)`：模板版本变了，烘焙本身不同；
2. `Rebuilt(ShapeChanged)`：顶点数变了，**唯一会重新分配**的重建；
3. `Rebuilt(LadderChanged)`：同键同形，`level`/`delta` 变了，权重全动；
4. `Rebuilt(GeometryChanged)`：同键同形同阶梯，只是顶点字节变了；
5. `Unchanged`：不上传、不分配、不 bump generation、字节不涨。

`ShapeChanged` 必须压过 `LadderChanged`：buffer 大小由顶点数决定，若让阶梯
先命中，`needs_allocation()` 会是 false，重建就会写进一条尺寸不符的缓冲。
`plan`/`commit` 拆开是为了让"先算、后改"：设备分配失败时账本还没动，
所以失败的 `insert` 不会留下半个 band（`a_plan_that_loses_its_admission_is_rejected_at_commit`
覆盖了并发式用法：plan 之后账本被别的插入推进，commit 会重新校验并拒绝）。

### 预算

| 项 | 字段 | 越界错误 |
|----|------|----------|
| band 数 | `max_bands` | `BandLimitExceeded` |
| 单 band 顶点 | `max_band_vertices` | `BandVertexLimitExceeded` |
| 单 band 字节 | `max_band_bytes` | `BandByteLimitExceeded` |
| 驻留顶点 | `max_vertices` | `VertexBudgetExceeded` |
| 驻留字节 | `max_bytes` | `ByteBudgetExceeded` |

`TerrainLodMorphResidencyBudget::for_vertices(max_vertices, max_bands)` 按
`v × 80 + 16` 推字节上限（饱和运算，不溢出）。`TerrainLodMorphCache::new` 额外
把 `max_band_bytes` 对 `device.limits().max_buffer_size` 比一次，超了直接
`DeviceBandLimit`——构造期失败好过运行期分配不出。

所有上限都在变更之前检查：被拒绝的请求既不进表、也不动 `resident_bytes` 与
`generation`（差一拒绝由 `byte_budget_one_short_rejects_without_mutating_the_set`
与实卡 `byte_budget_minus_one_rejects_and_preserves_the_device_band` 钉住）。
`remove` 返回 `TerrainLodMorphReleasedBand`（键、顶点数、字节、权重、模板版本），
`clear` 在空集上是真空操作，不无故推进 `generation`。

### 驻留证据

```bash
CARGO_TARGET_DIR=/private/tmp/prism-t-morphres \
  cargo test -p prism_world_gpu --features terrain_scatter terrain_lod_morph_residency
```

- 主机 23 项（`text/unit/terrain_lod_morph_residency.rs`）：键与派生邻居、
  `edge_rank` 稠密、首插脚印、重复插入零增长、三种原地重建、`ShapeChanged`
  重新分配、`upload` 的未知键/改形拒绝、五种预算的差一拒绝、驱逐重插逐位还原、
  `clear` 语义、跨阶梯 batch 拒绝、空 batch 拒绝、确定性迭代序、plan/commit
  失效准入。
- 实卡 6 项（`text/integration/terrain_lod_morph_residency_gpu.rs`，Metal 上
  全部执行；无硬件适配器时跳过）：重复插入的字节与 generation 稳定、驱逐重插
  读回逐位相同、band 数与字节预算差一拒绝且已驻留 band 仍可读回、generation 只在
  记录或形状真变时前进、单条增量上传不扰动兄弟带。

## 验证

```bash
CARGO_TARGET_DIR=/private/tmp/prism-t-morph CARGO_PROFILE_DEV_DEBUG=0 \
  CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2 \
  cargo test -p prism_world_gpu --features gpu --offline --no-fail-fast
```

- 单测 20 项（`text/unit/terrain_lod_morph.rs`）：ABI 偏移、naga 离线校验、
  ladder 节点与 CPU sheet 逐位对照、`Q0.32` 往返、band 计数、闭合回卷、
  别名、坐标域、三种预算、拒绝后原子性、重建字节一致。
- 实卡 5 项（`text/integration/terrain_lod_morph_gpu.rs`）：fine 环对照、
  全 level 对照、三次重跑逐位一致、非精确坐标误差界、预算 fail-closed。
  软件适配器直接 `assert!(is_hardware())` 失败而不是跳过；无适配器才跳过。

## 八维评估

| 维度 | 结论 |
|------|------|
| 正确性 | 与 CPU 阶梯逐位一致（45 个 ladder 节点 + 每个 level 的全部 lattice 节点）；实卡对照偏差 0（精确 fixture）。 |
| 确定性 | 权重与段内参数都是整数过 ABI；同适配器重跑逐位相同；跨适配器有 `2·u·(1+max|p|)` 的解析界。 |
| 误差 | 解析界 `2·u·(1+max|p|)`；实测 `1.9e-6`（`max|p| = 33.3`），远小于地形顶点精度需求。 |
| 性能 | 每顶点一次 dispatch 内的两次 lerp；64 字节读 + 16 字节写，无分支（除边界）。预烘焙后所有 pass 只读 16 字节记录。 |
| 内存 | 顶点 64 B、记录 16 B、uniform 16 B；`logical_bytes()` 精确报告，默认上限 `2^22` 顶点 = 256 MiB + 64 MiB。 |
| 可维护性 | morph 规则只存在于 CPU 一处与 WGSL 一处，测试把两者钉在一起；ABI 有版本号与显式占位词。 |
| 失败模式 | 14 类错误全部 fail-closed，且都在第一次写入前；`Display` 给出字段值。 |
| 边界 | 不接产品帧、不碰 `prism_render_*`、不做法线 morph、不做 cross-face 焊接的 GPU 等价。 |
