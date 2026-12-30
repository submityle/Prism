# 地形材质分层与 splat 权重（整数域、跨 LOD / 跨 face / 跨表示一致）设计

- 版本：Prism 0.1.0
- 适用引擎：Prism `pkg/prism_world_terrain`（engine-neutral，`no_std + alloc`，CPU 侧派生，产物可直接上传 GPU）
- 状态：SHIPPED（层集合/归一化/规则表派生/跨 LOD/跨 face 接缝/表示不变性/GPU 打包+解码往返/四项 fail-closed 预算，全部由 11 项单元测试证明）；PLANNED（GPU 顶点属性槽接线与 RHI 侧 `VertexFormat` 声明、splat 采样器在 `prism_render_driver` 的实际着色器验收、triplanar 与 splat 纹理数组的绑定约定、`MaterialLayerSet` 的热重载/流式加载）
- 代码：`src/terrain_material.rs`（1426 行，`mod terrain_material;` 已挂入 `src/lib.rs`）；测试：`text/unit/terrain_material_tests.rs`（953 行，11 项）
- 依赖：只读复用 `src/representation.rs` 的 `RepresentationKind`、`src/terrain_representation_transition.rs` 的 `RegionRepresentation`；测试另用 `src/bake.rs` 的 `HeightfieldSpec` / `HeightfieldTile` / `HeightfieldMesh`、`src/face_seam.rs` 的 `FaceSeamRow` / `face_seam_neighbor`、`src/cube_sphere.rs` 的 `FaceUv`；**不修改任何既有模块的公开签名与语义**
- §12 八维评估见 §8

## 1. 范围

`pkg/prism_world_terrain` 此前只有几何：`bake.rs` 产出 positions/normals/uvs/indices，`representation.rs` 与 `terrain_representation_transition.rs` 决定同一块地形用 heightfield 还是 dual contouring 表示，`face_seam*.rs` 保证跨 face 的几何不裂。渲染侧拿不到任何"这块地表是岩石还是雪"的信息，只能整块贴一张材质，无法按坡度/高度/表示混材质。

本切片补齐 M6 缺口「地形材质分层与 splat 权重」：

- **层集合**：`MaterialLayer` 目录（8 个枚举值，一组层集合最多 8 层）与定点权重表 `MaterialWeights`（`u16` 权重，和恒等于 `MATERIAL_WEIGHT_ONE = 65535`）；
- **权重派生**：`SlopeQ16`（`sin(坡度)` 的 Q16 定点）× `HeightBand`（毫米高度半开区间）× `RegionRepresentation` 三路输入，规则由 `MaterialLayerRule` 参数表给出，派生结果与输入顺序无关；
- **一致性**：跨 LOD、跨 face 接缝权重相等，表示切换（heightfield ↔ dual contouring）后权重语义不变；
- **GPU 输出**：`MaterialPackedVertex`（4 层 `u8` 权重 + 4 层 `u8` 层索引 = 8 字节）+ 逐位往返一致的 `decode()`；
- **预算**：`MaterialBudget` / `MaterialWork` 对层数、顶点数、权重字节、work 四项 fail-closed，`derive_batch` 在任何分配前先判预算。

**不含**（有意留给后续切片）：GPU/RHI 侧的顶点格式声明与着色器采样（本切片只保证字节布局与解码）、triplanar/splat 纹理数组绑定、材质层表的运行时热重载、按材质分块的绘制批次划分。

## 2. 分层模型与归一化

### 2.1 层目录

`MaterialLayer` 是 8 个固定枚举值，`index()` 即磁盘/GPU 上的层号：

| index | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| 层 | Rock | Soil | Sand | Snow | Grass | Mud | Gravel | Ice |

固定目录（而不是任意字符串名）的理由：层号要进 GPU 顶点属性，必须两端一致；`from_index` 对越界返回 `None`，不 panic。`TERRAIN_MATERIAL_MAX_LAYERS = 8` 是层集合上限，`TERRAIN_MATERIAL_VERTEX_LAYERS = 4` 是单顶点可打包层数上限——超过 4 层的权重表仍然可以派生，但 `pack()` 返回 `VertexLayersExceeded`（明确报错，不静默截断）。

### 2.2 权重表与归一化

不变量（由 `MaterialWeights::new` 强制，任何一条不满足即 `Err`，不做静默修正）：

1. `layers.len() == weights.len()`（`WeightTableMismatch`）；
2. 非空（`EmptyWeightTable`）且不超过 `TERRAIN_MATERIAL_MAX_LAYERS`（`TooManyLayers`）；
3. 层号**严格升序**（`UnsortedLayers`）、每层合法（`InvalidLayerIndex`）、权重非零（`ZeroWeight`）；
4. `sum(weights) == 65535`（`WeightSumNotOne`）。

第 3 条的"严格升序"是刻意的：权重表是**规范形式**，同一物理状态的两种历史写法不能并存，跨 LOD / 跨 face 的比较才能退化成逐位 `==`。

显式重归一化路径是 `MaterialWeights::normalize(layers, raw)`：对原始打分做**最大余数法**（largest remainder / Hare quota）分摊 `65535`，余数按"分数大者优先、同分按层号小者优先"分配，因此结果确定且与输入顺序无关（测试 `derivation_is_order_independent_and_bitwise_reproducible` 断言 `normalize(&[1,4], &[1,1]) == new(&[1,4], &[32768,32767])`）。原始分全为 0 时返回 `ZeroWeightSum`——**不静默缩放**，因为"没有任何层承载这处地表"是配置错误而不是可修复状态。

关键决策：`MaterialLayerSet::derive` 内部**就是**调用 `normalize`，不另写一套取整逻辑。派生与显式归一化共用一条代码路径，二者不可能给出不同的表，也就没有"派生结果和写入结果对不上"的整类 bug。

## 3. 权重派生规则

### 3.1 三路输入的定点化

- **坡度**：`SlopeQ16::from_normal_q16([i32;3])` 用整数求 `sin(坡度) = sqrt(h² / l²)`，`h²` 与 `l²` 都是 `u64` 以内精确积，商取 Q32.32 后开方（`u64::isqrt`），饱和到 `u16::MAX`；全程无浮点、无 `unsafe`。实测：`[1,1,0]` → 46340（`sin 45° ≈ 0.7071`），`[0,1,0]` → 0，`[0,0,1]` → 65535，`[3,0,4]` → 39321。
- **高度**：毫米 `i64`，定义域 `[-1_000_000_000, 1_000_000_000]`，越界即 `HeightOutOfRange`（不 clamp——clamp 会把"另一个星球的顶点"混进同一层）。
- **表示**：`RegionRepresentation::{Heightfield, DualContouring}`，只通过规则里的 `scale_q16` 参与打分。

`SlopeQ16` 再分桶到 `SlopeBucket`（`bucket = q16 >> 8`，共 256 桶，桶宽 256）。坡度**按桶比较**而不是按 q16 比较，是为了让"跨 LOD 的法线浮点噪声"落在桶内而不改变层结果；跨桶边界时层结果按规则表突变，这是有意的一级台阶（测试 `one_bucket_absorbs_every_slope_inside_it` 对每桶取 1/127/255 三个偏移逐一验证：同一桶内任意坡度给出的权重表**逐位相同**）。

### 3.2 规则表

`MaterialLayerRule { layer, slope: SlopeBand, height: HeightBand, scale_hf_q16, scale_dc_q16 }`，两个 band 都是**半开区间**：`SlopeBand::contains(bucket) = min <= bucket < max`，`HeightBand::contains(h) = min_mm <= h < max_mm`。半开的好处是相邻区间既不重叠也不留缝，边界点归属唯一且可写死（见 §3.4）。

`DEFAULT_MATERIAL_RULE_SPECS`（5 条规则，覆盖整个定义域）：

| 层 | 坡度桶 | 高度 mm | 语义 |
|---|---|---|---|
| Rock 0 | [96, 256) | [-1e9, 1e9+1] | 陡坡即岩石，不分高度 |
| Soil 1 | [64, 160) | [100, 1500) | 中坡中海拔 |
| Sand 2 | [0, 96) | [-1e9, 100) | 缓坡低海拔 |
| Snow 3 | [0, 224) | [1500, 1e9+1] | 缓坡雪线以上 |
| Grass 4 | [0, 96) | [100, 1500) | 缓坡中海拔 |

**派生算法**：按层号升序遍历规则，命中者把自己的 `scale_q16(representation)` 作为打分累加进 `scores[]`，最后 `normalize(matched_layers, scores)`。未命中任何规则 → `NoLayerMatched`。因为规则表里相邻层可能同时命中（例如雪线以上但坡度很陡时 Rock 与 Snow 同时命中），**重叠即混合**，混合比例由两条规则的打分决定，这就是"分层 + splat 权重"的来源。

### 3.3 确定性与顺序无关

- 遍历顺序固定为层号升序（规则表本身被 `MaterialLayerSet::new` 校验为升序），与调用方传入顺序无关；
- 最大余数法的余数分配用"分数降序、层号升序"的全序比较，不依赖排序算法的稳定性；
- 所有中间量是整数，`65535` 是常量，因此同样输入必然逐位同输出（测试对同一批 8 个样本正序/逆序各跑一遍，断言输出字节流互为镜像；再跑一遍相同输入，断言字节流逐位相同）。

### 3.4 边界取值（显式钉死）

| 输入 | 命中规则 | 权重表 |
|---|---|---|
| 桶 95，h=500 | Soil, Grass | `[Soil 32768, Grass 32767]` |
| 桶 96，h=500 | Rock, Soil | `[Rock 32768, Soil 32767]` |
| 桶 120，h=1499 | Rock, Soil | `[Rock 32768, Soil 32767]` |
| 桶 120，h=1500 | Rock, Snow | `[Rock 32768, Snow 32767]` |
| 桶 20，h=99 | Sand | `[Sand 65535]` |
| 桶 20，h=100 | Grass | `[Grass 65535]` |

规则：**同分时多出的 1 个单位给层号较小者**。所以两条规则平分 `65535` 时永远是 `[32768, 32767]`，而不是"看谁先算出来"。这条 tie-break 是权重表规范形式的一部分，跨 LOD/跨 face 比较依赖它。

## 4. 跨 LOD / 跨 face / 跨表示的一致性

### 4.1 跨 LOD

权重只依赖 `(slope_bucket, height_mm, representation)`，不依赖网格分辨率。所以"同一世界点在 LOD n 与 LOD m 上权重相同"要证明的是**几何侧**的两件事：同一世界点的位置与法线是否与分辨率无关。

证据（`the_same_world_point_keeps_its_weights_across_lods`）：用 `HeightfieldTile::from_encoded_samples` + `HeightfieldMesh::build` 在同一 `TileKey` 的 level 2（`(2²+1)² = 25` 顶点）与 level 4（`(2⁴+1)² = 289` 顶点）上烘同一片线性斜坡地形，取 `stride = 4` 的 25 个共享世界点，断言：

- 位置、法线、高度**逐位相等**；
- 权重表逐位相等；
- 每层权重 `abs_diff <= 1`（更强的兜底断言，防止未来法线实现改成非逐位一致时静默漂移）；
- 该 tile 恰好产生 2 张不同的权重表（它跨过 1500 mm 雪线），证明这组 fixture 真的踩到了分层，而不是全表同值。

**踩过的坑（保留为教训）**：`bake.rs` 的法线是 `f64` 中心差分、边界退化为单格单侧差分，除以真实世界间距。若地形的整数采样在粗/细网格上不是精确同一条直线（第一版用 `200*z/s`，在 `s=16` 时 `200*1/16 = 12` mm 而精确值 12.5 mm），两个 LOD 的边界法线就会真的不同——实测 tile 角点 `(0,0)` 处粗网格 `[-0.44676706, 0.8935341, -0.044676706]` vs 细网格 `[-0.44680202, 0.89360404, -0.042892992]`，跨越了坡度桶边界，权重表随之不同。修正方式是让 fixture 的斜坡在两个网格上都整除（`2000*x/s`、`320*z/s`）。结论写进设计：**跨 LOD 权重一致的前提是几何侧逐位一致；材质层无法也不应该"吸收"几何侧的真实差异**。真实地形若在两个 LOD 上法线不同（例如非线性的高度场），权重差落在同一桶内被吸收，落在桶边界则会出现一级台阶——这是坡度分桶的已知代价，见 §8「效果」维。

### 4.2 跨 face 接缝

证据（`both_sides_of_a_face_seam_derive_the_same_weights`）：对全部 6 个 face × 4 条棱，用真实的 `RegionSurface::heightfield(tile, positions, normals, indices, edge)` 发布 LOD-2 的 5 采样点 `FaceSeamRow`，再用 `face_seam_neighbor(face_edge)` 的 `map_lattice(index, 4, 4)` 找到对侧 face 上的同一世界点，断言：

- 两侧位置**逐位相等**（不是 `<= 1e-6`，实测最大缝隙正好 `0.0`）；
- 两侧法线逐位相等 ⇒ 两侧权重表逐位相等；
- 同一法线下 heightfield 与 dual contouring 给出的表也相等（表示不变性，§4.3）；
- 额外构造"同桶不同法线"的对照组：每个采样点再用 `bent_normal` 造两个法线（`sin = (bucket*256+40)/65536` 与 `(bucket*256+216)/65536`），断言两法线不同、仍落在同一桶、且权重表相同。这一条把"跨缝法线的小幅不一致不会造成材质裂缝"从口号变成断言。
- 规模：120 对（`6 × 4 × 5`）逐位相等，另 120 对同桶不同法线对照。

因为位置与法线在接缝上逐位相等，材质层不需要任何跨缝特判——这是"把一致性下沉到几何层"的收益。

### 4.3 表示切换

`RegionRepresentation` 只通过规则的 `scale_q16` 参与打分，两条规则可以给 heightfield 与 dual contouring 不同的打分（`with_representation_scales`）。默认表两者都是 `65535`，即 **表示无关**；`MaterialLayerSet::representation_invariant()` 直接回答"切换表示会不会改变权重"，`validate_representation_invariance()` 在不满足时返回 `RepresentationScaleMismatch`——给不想承担语义漂移的调用方一个 fail-closed 的闸门。

证据（`a_representation_switch_keeps_the_weight_semantics`）：

- 默认表在 256 桶 × 7 高度 = 1792 个样本上，两种表示的表逐位相等；
- 反向对照：构造一张打分不等（65535 → 32768 / 32768 → 65535）的表，断言 `!representation_invariant()`、`validate_representation_invariance() == Err(RepresentationScaleMismatch)`，并且它**真的**派生出不同的表——证明闸门不是空转；
- 拓扑侧：把 level-3 的 `RegionSurface::heightfield` 的 `FaceSeamRow` 通过 `.with_boundary_row(row)` 交给 `RegionSurface::dual_contouring(...)`，断言切换后接缝行顶点逐位不变、两侧权重表逐位不变。即"换表示不换材质语义"在几何与材质两侧都有断言。

## 5. GPU 输出格式

`MaterialPackedVertex` 每个顶点 8 字节：

| 偏移 | 内容 |
|---|---|
| 0 | `weights[0..4]`：4 个 `u8` 权重，按权重降序槽位排列 |
| 4 | `layers[0..4]`：对应的 `MaterialLayer` 层号 |

- 权重和恒等于 `MATERIAL_PACKED_WEIGHT_ONE = 255`；
- `slots()` 是有效槽位数（1..=4），空槽权重为 0；
- `layer_mask()` 把 4 个层号压成 `u8` 位图（供着色器分支/纹理数组索引剪枝）；
- `to_bytes() -> [u8; 8]` 是 8 个 `u8` 的连续布局（全程单字节元素，与端序无关），可直接 `memcpy` 进 GPU 顶点缓冲（本不可变布局刻意选择"权重在前、层号在后"，因为权重在同一顶点的 4 个槽位上连续访问最热）；
- `from_parts(weights, layers, slots)` 是加载侧（从 GPU 读回/从磁盘读）入口，`decode()` 会**重新做全部校验**，非法属性返回 `InvalidVertexAttribute` 而不是修复。

**往返逐位一致**的构造性理由：`u8` 权重 `w` 解码为 `w * 257`，而 `257 * 255 = 65535`，所以 `u8` 的 256 个取值**精确**覆盖 `u16` 的 257 步网格，无取整误差。权重表若不在该网格上（即不是"顶点域"），`pack()` 先做显式量化（最大余数法量化到 255 再解码回 65535），`decode(pack(x))` 与 `x` 每层差 `<= 255`（测试断言 `<= 255` 并给出实测 `[32896, 32639]`）；`is_vertex_domain()` 回答"这张表能否逐位往返"，`quantize_vertex_domain()` 给出显式量化路径。

实测往返：`{Soil 32768, Grass 32767}` → slots 2、weights `[128,127,0,0]`、layers `[1,4,0,0]`、`layer_mask() == 0b0001_0010`、字节 `[128,127,0,0,1,4,0,0]`；`decode()` → `[32896,32639]`（和仍为 65535），再 `pack()` 得回同一 `MaterialPackedVertex`。one-hot 表（单层 65535）→ slots 1、weights `[255,0,0,0]`、`decode() == 原表`（严格逐位）。

5 层表 `pack()` 返回 `VertexLayersExceeded`——层数上限是 fail-closed 的，绝不静默丢掉后两层。

## 6. 预算（四项 fail-closed）

`MaterialBudget { max_layers, max_vertices, max_weight_bytes, max_work }`，`MaterialWork::estimate(layers, vertices)` 给出成本：

- `weight_bytes = vertices * 8`（`TERRAIN_MATERIAL_VERTEX_BYTES`）；
- `work_units = vertices * (layers + 1)`（每个顶点对每条规则做一次命中测试）；
- 两项乘法都用 `checked_mul`，溢出返回 `CostOverflow`。

`admits(budget)` 按 **层数 → 顶点数 → 权重字节 → work** 的顺序逐项检查，每一项超限都返回自己的错误变体（`LayerBudgetExceeded` / `VertexBudgetExceeded` / `WeightBudgetExceeded` / `WorkBudgetExceeded`），便于调用方定位是哪个预算卡住。`derive_batch(samples, budget)` 在**任何分配之前**先判定，因此被拒的批次不会产生任何部分产物。

实测（4 个样本、5 层表）：`layers = 5`、`vertices = 4`、`weight_bytes = 32`、`work_units = 24`。`MaterialBudget::new(5, 4, 32, 24)` 恰好通过；四项各减一（`new(4,4,32,24)`、`new(5,3,32,24)`、`new(5,4,31,24)`、`new(5,4,32,23)`）分别被对应错误拒绝——在 `MaterialWork::admits` 和 `derive_batch` 两条入口上都验证过。`MaterialBudget::tile()` 是"一整块 tile"的预设预算：65536 顶点通过，65537 被拒。`estimate(5, u64::MAX) == Err(CostOverflow)`。

## 7. 错误模型

`MaterialError`（27 个变体，`Display` + `core::error::Error`）按来源分组：

- 层集合与规则表：`EmptyLayerTable` / `TooManyLayers` / `UnsortedLayerTable` / `DuplicateLayer` / `InvalidLayerIndex` / `InvalidSlopeBand` / `InvalidHeightBand` / `InvalidScale` / `NoLayerMatched`；
- 权重表：`EmptyWeightTable` / `WeightTableMismatch` / `UnsortedLayers` / `ZeroWeight` / `WeightSumNotOne` / `ZeroWeightSum`；
- 样本：`HeightOutOfRange` / `DegenerateNormal` / `NonFiniteNormal`；
- GPU 属性：`VertexLayersExceeded` / `InvalidVertexAttribute`；
- 表示：`RepresentationScaleMismatch`；
- 预算与容量：`LayerBudgetExceeded` / `VertexBudgetExceeded` / `WeightBudgetExceeded` / `WorkBudgetExceeded` / `CostOverflow` / `AllocationFailed`。

所有错误路径都是显式 `Result`，没有 `unwrap/expect/panic!`（crate 级 `#![forbid(unsafe_code)]`）。

## 8. 多维质量评估（§12）

| 维度 | 状态 | 依据 / 取舍 |
|---|---|---|
| 性能 | 满足 | 派生路径全整数、命中判定零堆分配（`layers`/`scores` 是栈上 `[u8; 8]`/`[u16; 8]`；结果表按顶点数一次性 `try_reserve_exact`）；每顶点成本 `(layers+1)` 次区间比较 + 一次 `O(n log n)` 的 8 元素分摊；`derive_batch` 一次性 `try_reserve_exact` 后顺序写，输出 8 字节/顶点、无临时缓冲。代价：为跨 LOD 一致牺牲了"直接存浮点 splat"的精度，见「效果」 |
| 效果 | 部分 | 平面/斜坡/悬崖/雪线四类 fixture 的权重表钉死并断言和为 65535；跨 LOD 与跨 face 逐位相等；表示切换语义不变。**未覆盖**：坡度分桶在桶边界有一级台阶（同一三角形内可能出现材质突变带），需要 shader 侧做桶间插值或后续引入"按顶点混合两个桶"的过渡层——本切片有意不做，因为那会破坏"同桶权重逐位相同"这条跨 LOD 一致性的基石 |
| 易用性 | 满足 | 默认表 `MaterialLayerSet::shipped()` 直接可用且覆盖全域；常用入口是 `derive(sample)` / `derive_batch(samples, budget)` 两个函数；`MaterialPackedVertex::to_bytes()` 给出可直接上传的 8 字节；规则表构造器 `MaterialLayerRule::new` 有默认打分，只有需要表示差异时才用 `with_representation_scales` |
| 易维护性 | 满足 | 单一职责：文件只做"定点层权重"，不碰几何、不碰 RHI；`no_std + alloc`，无 `unsafe`；派生与显式归一化共用 `normalize` 一条路径，不存在两份取整逻辑；注释写的是"为什么半开区间""为什么 257 步网格"这类理由而非复述代码 |
| 易拓展性 | 满足 | 层目录是 8 个固定枚举值，新增层需要同时改 `MaterialLayer` 与两个上限常量（有意让它是编译期可见的破坏性变更，而不是运行时静默扩表）；规则表是数据，调参不需要改代码；`MaterialLayerSet::new` 接受任意升序规则集，支持"另一颗行星的地表规则" |
| 易迭代性 | 满足 | 新模块独立成文件 + 独立测试文件，`lib.rs` 只加一行 `mod` 与一组 `pub use`；不修改任何既有模块；错误变体集中在一个枚举，新增变体不影响既有匹配（crate 内无 `match MaterialError` 的穷举分支）；本文档即增量设计文档，PLANNED 段列清未落地能力 |
| 健壮性 | 满足 | 4 条权重表不变量 + 4 项预算全部 fail-closed，非法输入 16 类逐一有测试；越界高度报错而不是 clamp；全零打分报 `ZeroWeightSum` 而不是静默缩放；`decode()` 对 GPU 读回的数据重新校验；派生的字节流可重复（同样的输入两遍逐位相同） |
| 安全 | 满足 | crate 级 `#![forbid(unsafe_code)]`，本模块无 `unsafe`；无 `unwrap/expect/panic!`；所有索引访问前有 len 校验；`u64`/`u128` 中间量 + `checked_mul` 防溢出；不引入新依赖（`libm` 已在用，且派生路径完全不用浮点） |

**关键取舍**：

1. **整数分桶 vs 浮点坡度**：分桶（256 桶）换来跨 LOD/跨 face 的逐位一致与"同桶即同表"，代价是桶边界的一级台阶。选择分桶是因为"材质接缝"比"坡度量化误差"更伤害画面。
2. **重叠即混合 vs 优先级覆盖**：多规则命中按打分成比例混合，而不是"后者覆盖前者"。前者天然支持雪线附近的 rock/snow 过渡，后者需要额外的过渡表。
3. **8 层目录 vs 任意字符串层名**：固定枚举让层号能进 GPU 顶点属性且两端可校验，代价是新增层是破坏性变更。
4. **4 层/顶点硬上限**：8 字节顶点属性是常见 `VertexFormat` 的上限（`u8x4` × 2）；超过 4 层必须显式报错，由调用方决定分批还是降到 4 层。

**已知未覆盖项**（PLANNED）：shader 侧桶间插值与 triplanar 采样、GPU 顶点格式声明、贴图数组绑定、按材质分块绘制、层表热重载、真实地形（非线性高度场）在两个 LOD 上法线不一致时的实际台阶宽度评测。

## 9. 可执行证据清单

`text/unit/terrain_material_tests.rs`（11 项，`cargo test -p prism_world_terrain --features mesh --offline` 全部通过）：

| 测试 | 证明 |
|---|---|
| `every_bucket_and_height_band_derives_a_normalised_table` | 256 桶 × 9 高度 = 2304 张表：层数 ≤ 4、和 == 65535、升序、无零权重 |
| `fixture_tables_match_the_plane_slope_cliff_and_snow_line` | 平面/斜坡/悬崖/雪线四类 fixture 的权重数字 |
| `band_edges_are_half_open` | 坡度桶 95/96、高度 1499/1500、99/100 的显式取值与 tie-break |
| `one_bucket_absorbs_every_slope_inside_it` | 同桶内任意 q16（含三个偏移）权重表逐位相同 |
| `the_same_world_point_keeps_its_weights_across_lods` | LOD-2 vs LOD-4 的 25 个共享世界点位置/法线/权重逐位相等 |
| `both_sides_of_a_face_seam_derive_the_same_weights` | 6 face × 4 棱 × 5 采样：位置逐位相等（缝隙 0.0）、权重表逐位相等；120 对同桶不同法线对照 |
| `a_representation_switch_keeps_the_weight_semantics` | 1792 样本表示无关 + 反向对照报 `RepresentationScaleMismatch` + 拓扑切换后接缝行不变 |
| `the_packed_vertex_round_trips_bit_for_bit` | 8 字节布局、`257` 步精确网格、one-hot 严格往返、量化误差 ≤ 255、5 层报错 |
| `every_budget_rejects_one_unit_past_its_limit` | 四项预算各减一被拒（两条入口）+ `tile()` 预设 + `CostOverflow` |
| `derivation_is_order_independent_and_bitwise_reproducible` | 逆序输入字节流镜像、重复运行逐位相同、`normalize` 与 `derive` 一致 |
| `invalid_tables_samples_and_attributes_are_rejected` | 16 类非法输入 + 损坏 GPU 属性的拒绝路径 |

## 10. 决策点（供 review）

1. **归一化单位**：`MATERIAL_WEIGHT_ONE = 65535`（`u16::MAX`）而不是 65536。选 `2^16 - 1` 是为了让 `u8` 权重经 `*257` 精确映射（`257 * 255 = 65535`），GPU 往返无误差；代价是"一半"是 `32768/32767` 而非 `32768/32768`，tie-break 规则因此必须写死并被测试钉住。
2. **坡度用 `sin` 而不是角度**：`sin` 从法线直接可得且无需 `atan`（无浮点依赖）；分桶后与角度分桶近似等价。
3. **高度分界用毫米 `i64`**：与 `HeightfieldTile::height_mm` 同单位，避免在边界上做单位换算。
4. **层表不随表示变化（默认）**：表示切换是 LOD/性能决策，不应该顺带改变地表外观；需要区分的调用方显式用 `with_representation_scales`，并被 `validate_representation_invariance` 拦下。
5. **`derive_batch` 先判预算再分配**：与 crate 内既有 `SurfaceQueryLimits` / `BakeLimits` 的 fail-closed 风格一致。
