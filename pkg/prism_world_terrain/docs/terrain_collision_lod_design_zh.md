# 地形碰撞 / 显示 LOD 一致层设计（`terrain_collision_lod`）

## 1 要修的问题

显示侧已经对 LOD 切换做了 **GPU 顶点 morph**（`pkg/prism_world_gpu/src/terrain_lod_morph.rs` 与
`src/shaders/terrain_lod_morph.wgsl`，不在本 crate 内）：

```wgsl
let t = f32(local_q32) * MORPH_Q32_SCALE;        // MORPH_Q32_SCALE == 2^-32
let w = f32(level) / f32(delta);                 // level in 0..=delta
let chord = anchor + (coarse_b - anchor) * t;    // 父瓦片弦
let morphed = chord + (fine - chord) * w;        // 细顶点向弦收拢
```

碰撞侧原先导出「当前生效 LOD 的几何」，于是有两处不一致：

1. **morph 中间态**：可见高度是 `chord + (fine − chord)·w`，碰撞面取的是某一端的几何，
   两者最多差一个 morph 幅度（本层叫 `amplitude`，即该接缝上 `|fine − chord|` 的最大值）。
2. **切换瞬间**：碰撞面整面跳变一次，跳变量同样是一个 `amplitude`——也就是
   「看得见的地面踩不到 / 踩到的地面看不见」。

本模块（`pkg/prism_world_terrain/src/terrain_collision_lod.rs`，1776 行）把碰撞表征改成
**按 morph 权重烘焙**，并给出闭式上界、切换原子性与 fail-closed 预算。

## 2 闭式：不一致到底有多大

对每个接缝列，记

- `t = local_q32 / 2^32 ∈ [0,1]`（段内细参数，与 kernel 同一个 `Q0.32` 字）
- `chord(t) = a + (b − a)·t`（`a`、`b` 为父瓦片相邻两个锚点，`f32`）
- `A(t) = fine − chord(t)`（弦偏差，带符号）
- 显示高度 `h_d(α) = chord(t) + A(t)·α`，`α` 为显示权重
- **`amplitude := max_t |A(t)|`**，由本层在接缝行上精确测出（见 §7 证据）

### 模式 B：`DisplayBlend`

`h_c = chord + A·w_c`，与 kernel 同式、同操作数序。于是

```
e_B = |h_c − h_d| = |A(t)|·|w_c − w_d|  ≤  amplitude·|w_c − w_d|  ≤  amplitude
```

`w_c == w_d` 时两个表达式是同一串 `f32` 运算，**逐位相同**（`e_B = 0`，实测 254 个样本 bit-for-bit）。
**声明上界**：`CollisionMorphMode::DisplayBlend.bound(amplitude) == 0.0`（同权重）；
跨权重时 `switching_bound(amplitude) == amplitude`。
设备侧允许 FMA 收缩，故 `device_error_bound = amplitude · 2^-23`
（`COLLISION_LOD_DEVICE_RELATIVE_ERROR`）。

### 模式 A：`ConservativeEnvelope`

`h_c = max(chord(t), fine)`，**与 `w_c` 无关**。于是

```
e_A ≤ |A(t)| ≤ amplitude      且与任一 α 的差值都 ≤ amplitude
```

`bound(amplitude) == amplitude`，`switching_bound(amplitude) == amplitude`。
因为它不随权重变化，切换时碰撞面**零位移**——不需要逐阶梯重建。

## 3 两种模式的取舍（方案 A / B 的决策）

| | B `DisplayBlend` | A `ConservativeEnvelope` |
|---|---|---|
| 与显示差值 | 同权重 **0**（逐位） | ≤ `amplitude`（恒高估） |
| 切换位移 | 随权重连续变化，需每个阶梯位重建一次 | **0**，一次烘焙到位 |
| 语义 | 「走到哪看到哪」 | 「踩到的地面绝不低于看得见的地面」 |
| 代价 | 每次切换一次 `export_collision`（`work = side + V + 4T`） | 恒定高 ≤ amplitude（约 1–1.7 m 量级会「悬空」） |
| 默认 | **是** | 硬约束模式（落脚点判定）用 |

选 B 为默认的理由：主机侧与 kernel 逐位一致（证据是 0 误差而不是「小误差」），切换过程
碰撞面与显示面同步连续，不会出现「切换中踩空气」；代价只是一次预算内的重建。
A 保留为「绝不踩空」的保守模式，它的价值是 **与权重无关**（切换零位移）和构造性保证。

## 4 构造性证明：任何中间态都落在两侧之间

设 `w_c, w_d ∈ [0,1]`（`MorphWeight` 强制 `level ≤ delta`，`weight = level/delta`）。

1. `h_d(w) = chord + (fine − chord)·w` 是 `chord` 与 `fine` 的凸组合，故
   `min(chord, fine) ≤ h_d(w) ≤ max(chord, fine)` 对所有 `w` 成立。
2. 因此取 **较细一侧**（`w = 1`）有 `h_c = fine ≥ h_d(w)`；取较粗一侧（`w = 0`）有
   `h_c = chord ≤ h_d(w)`。这就是「保守取细」的构造性证明：无需任何容差，只需凸组合性质。
3. A 的 `max(chord, fine)` 覆盖符号两侧：
   - `fine ≥ chord` 时 `max = fine ≥ h_d(w)`；
   - `fine < chord` 时 `max = chord ≥ h_d(w)`。
   故 A 对**任意** `α` 都满足 `h_c ≥ h_d(α)`——踩到的地面不低于看得见的地面。

## 5 切换原子性

`CollisionLodState` 持有 `active: CollisionLodRepresentation`（**不是 `Option`**），所以
「两侧都不可用」的空档在类型层面就不存在。`replace(next, limits)`：

1. 复核 `next.stats()` 是否越界（与 `build` 同一组预算，二次校验）；
2. 写入 `CollisionLodReceipt { previous, current, vertices, triangles, bytes, work_units }`；
3. **最后一步**才把 `active` 换掉。

失败路径只返回 `Err`，`active` 与 `fingerprint()` 逐位不变。
指纹是 FNV-1a：`(TERRAIN_COLLISION_LOD_VERSION, tile, edge, delta, level, mode, amplitude bits,
offset bits, 全部顶点坐标 bits, 全部高度 bits)`。同一输入的两次构建指纹相同，
不同输入指纹不同（测试各一例）。

## 6 接缝

`build_collision_lod(tile, edge, heights, band, mode, weight, limits)` 烘焙的是**细格
heightfield patch**（1 m/格，`z*side + x`，对角 b–c 分割，索引 `[a,c,b, b,c,d]`），
**只把接缝那一行**（`edge` 指向的行，`side` 个格点）替换成 `band.morphed_heights(...)`，
其余格点逐位原样。因此：

- 2:1（`delta = 1`）与多级（`delta ≤ 8`，`COLLISION_LOD_MAX_DELTA`）走同一公式，差别只有
  `ratio = 2^delta` 与 `Q0.32` 步长 `2^-delta`；
- 不接缝的格（`z ≥ 1` 且 `z ≤ side−2`）在切换前后**逐位不变**（测试断言 `to_bits` 相等）；
- 跨接缝列上 `height_at` 夹逼：`h_mid ∈ [min(h_fine, h_coarse), max(...)]`；
- `closest_point` 的返回点始终落在全局地表带 `[min_y, max_y]` 内，`raycast` 的命中高度也夹在
  两侧之间——**不下穿**。

一个必须说清的边界：从地面上方 `0.01 m` 处查 `closest_point`，最近点**不是**查询列上的点，
因为斜面使邻近点更近（实测最远 `0.00906 m`）。所以「不穿地」的正确表述是
「返回距离 ≤ 探针高度，且点在 `[min_y, max_y]` 内」，不是「点在同一列」。

## 7 预算（fail-closed，分配前拒绝）

| 量 | 闭式 |
|---|---|
| 顶点 `V` | `side²` |
| 三角形 `T` | `2·(side−1)²` |
| 字节 | `24V + 12T + 4V + band.bytes()`（`band.bytes() = 16·side`） |
| work | `side + V + 4T` |
| 采样数 | `side`（`CollisionLodBand` 构造期检查） |

`CollisionLodLimits::new(max_samples, max_vertices, max_triangles, max_bytes, max_work_units,
max_morph_amplitude, max_abs_coordinate)`。检查顺序：`LimitsInvalid` → tile/edge/delta 一致
（`BandTileMismatch`/`BandEdgeMismatch`/`WeightDeltaMismatch`）→ 格点数（`NotALattice`/
`FineCountMismatch`）→ 顶点 → 三角形 → 字节 → work（`VertexLimit`/`TriangleLimit`/`ByteLimit`/
`WorkLimit`）→ 幅度（`MorphAmplitudeLimit`）→ 坐标（`CoordinateRange`）→ 接缝行一致性
（`BandSurfaceMismatch`）→ **之后**才第一次分配。五项预算各减一全部被拒，且此时
`CollisionLodState` 的指纹不变。

`lod = 3` 实测：`V = 81`、`T = 128`、`bytes = 3948`、`work = 602`、`band = 144`。

## 8 与 GPU 逐位对齐的论证

逐位一致要求三件事同时成立，本层都按此实现：

1. **同一个 `t`**：`MorphWeight::local_q32(step) = step << (32 − delta)`，与 kernel 的
   `local_q32` 同义；`parameter() = q32 as f32 · 2^-32`，常量与 `MORPH_Q32_SCALE` 相同。
2. **同一个 `chord`**：`chord() = a + (b − a)·t`，`a`/`b` 是父瓦片锚点的 `f32` 值。
3. **同一个混合顺序**：先 `chord`、再 `chord + (fine − chord)·w`。**不允许**写成
   `fine·w + chord·(1 − w)`：代数等价但 `f32` 结果不同。

主机侧不做 FMA 收缩，所以与「禁止 FMA 的 WGSL」逐位相同（254 个样本 `to_bits` 相等）；
若驱动把乘加收缩为 FMA，残差 ≤ `2^-23·|A|`，即 `device_error_bound`。

## 9 未做的边界

- **没有**在真的 GPU 上做 bit 对比（本切片不跑 GPU；对齐是按 kernel 语义建模并用 254 个
  样本的主机侧重算验证的）。
- 只接 heightfield 格点：`RegionRepresentation::DualContouring` 侧的碰撞导出未接入。
- 水平方向的 morph 位移（顶点 xz 的移动）刻意忽略：接缝缝合归 `face_seam` / stitch 所有，
  本层只对**高度**一致负责。
- 跨 face 接缝复用 `face_seam` 的行，未在碰撞侧单独建模。

## 10 实测证据（全部真实数字）

| 项 | 数字 |
|---|---|
| `amplitude` 精确性 | 声明 1.0 vs 加密采样 1.0（9 个样本）；多级 `lod 6 / delta 6` 为 `1.6875` |
| B 模式同权重误差 | 27 个样本硬 0（`to_bits` 相等） |
| B 与 kernel 逐位 | 254 个样本全等 |
| morph 中间态（5 个 α，25 组 α 对，每对 9 列） | blend 误差 `[0, 1]`、envelope 误差 `[0, 1]`，声明上界 `1 / 1` |
| envelope 误差随阶梯 | `min 0, max 1`（amplitude 1.0） |
| 独立 `SurfaceQuery` 交叉验证 | 49 点高度 `worst \|diff\| = 0`；32 条射线 `worst \|diff\| = 0` |
| 接缝两侧（lod 3 / delta 2） | 64 次查询 `\|diff\| ∈ [0, 0.967741935483871]`，四分量 `[8, 8, 8, 8]` |
| 接缝两侧（lod 6 / delta 6） | 64 次查询 `\|diff\| ∈ [0, 1.03225806451613]`（amplitude 1.6875），四分量 `[14, 15, 3, 0]` |
| 夹逼（64 列 + 64 射线） | 全部在两侧之间；最宽 `0.9841269841269842`（lod 3）/ `1.3333333333333304`（lod 6） |
| 切换 | 100 次提交、200 次查询全部成功；6 个不同指纹（3 阶梯位 × 2 模式） |
| 拒绝切换 | 5 次被拒，指纹 `48775b0de11e1120` 未变 |
| 预算减一 | 5 项各减一全部拒绝，状态指纹 `1d59adac721edada` 保持 |
| 两遍同输入 | 64 高度 + 64 最近点逐位相同；整栈 308 words 逐位相同；指纹 `4fe7bd7fa5ab3b3c` |
