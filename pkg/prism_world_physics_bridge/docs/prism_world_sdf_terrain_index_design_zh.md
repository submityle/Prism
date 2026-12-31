# SDF Terrain Triangle Index & Integer Capsule Contacts（地形三角空间索引与整数胶囊接触）

- 版本：v0.3.0（`prism_world_physics_bridge` 0.3.0）
- 适用引擎：Prism workspace（Rust edition 2024）
- 状态：SHIPPED（确定性整数砖块索引 + 胶囊-地形全整数窄相位 + solve report 只读快照；索引 opt-in，
  默认关闭时逐位复现旧行为；仍未接 ECS 自动注册与 GPU physics）
- 日期：2026-12-31
- 关联：`docs/prism_world_sdf_terrain_contact_design_zh.md`（前作：地形通道本体）、
  `src/sdf/terrain_index.rs`、`src/sdf/terrain_contact.rs`、`src/sdf/contact_cache.rs`；
  测试 `text/unit/sdf_terrain_index.rs`、`text/unit/sdf_terrain_contact.rs`、`text/unit/sdf_contact_cache.rs`

## 1. 问题与边界

前作（`prism_world_sdf_terrain_contact_design_zh.md`）把地形三角接进了接触管线，但留下三个缺口，
本切片逐个补上：

1. **只有逐三角 AABB 粗筛**：每个查询体都要扫过整个三角表，代价是 `O(bodies × triangles)`。
   三角数上万后这是地形通道的主要开销。
2. **胶囊-地形是 f64 路径**：`closest_point_on_triangle` / `closest_segment_segment` 在 `f64` 上做
   分类与距离判定，与盒通道的全整数口径不一致，退化情形（零长胶囊、轴段落在三角面内）没有明确定义。
3. **可观测性缺口**：`solve` 按值返回 `SdfContactSolveReport`，`ShapeScene` 之类的调用方拿不到上一
   tick 的报告，胶囊的 `position_rotations` 断言不到（见 `prism_world_sdf_witness_rotation_design_zh.md`
   §「capsule 的 `position_rotations` 读不到」）。

不在本切片范围内：BVH / 层次结构、三角-三角（动态网格）、GPU 侧索引、把索引默认打开。

## 2. 索引结构

### 2.1 键空间

三维稀疏砖块网格，全部整数：

```rust
pub struct TerrainBrickIndex {
    limits: SdfTerrainIndexLimits,
    keys: Vec<u64>,    // 排序去重后的砖块键
    starts: Vec<u32>,  // 砖块 i 的条目区间 [starts[i], starts[i + 1])
    entries: Vec<u32>, // 三角 rank（构造期规范化后的序号）
    stamp: Vec<u64>,   // 每 rank 一位的访问位图（查询期复用）
    triangles: usize,
    build_work: usize,
}
```

- 键：`(x + BIAS) << 42 | (y + BIAS) << 21 | (z + BIAS)`，每轴 `21` bit、偏置 `1 << 20`，
  因此可表示 `±1048.576 km`（`cell_um = 1 mm` 时），越界在构造期返回
  `IndexCoordinateOutOfRange { triangle, axis }`。键的大小顺序就是 `(x, y, z)` 的字典序，
  这让「x 方向一层」是数组里的一段连续区间。
- 砖块坐标：`floor` / `ceil` 把米制 AABB 换成微米整数端点，再 `div_euclid(cell_um)` 得到闭区间
  `[lo, hi]`。`div_euclid` 对负数向下取整，保证区间单调。
- 每个三角写进它 AABB 覆盖的**所有**砖块（`(hi - lo + 1)` 的三重循环）。

### 2.2 构建

`SdfTerrainContactBatch::enable_index(limits) -> Result<SdfTerrainIndexStats, SdfTerrainContactError>`：

1. `limits.validate()` → `InvalidIndexLimits { field }`；
2. 三角数预算 → `IndexTriangleLimitExceeded`；
3. 逐三角枚举砖块，每对 `(key, rank)` 记一次 build work → `IndexBuildWorkLimitExceeded`，
   条目数 → `IndexEntryLimitExceeded`；
4. `pairs.sort_unstable()`，数出不同键数 → `IndexCellLimitExceeded`；
5. 字节预算 `cells * 8 + (cells + 1) * 4 + entries * 4 + words * 8` → `IndexByteLimitExceeded`；
6. `try_reserve_exact` 三个数组 → 失败即 `AllocationFailed`（不 abort、不 panic），
   然后填充 `keys` / `starts` / `entries` / `stamp`。

构建**先写进局部变量，成功后才赋值给批次字段**；任何一步 `Err` 都不改变批次已有的索引
（`a_rejected_index_build_leaves_the_batch_untouched` 钉住这一点：失败的首次构建不装索引，
失败的重新构建保留旧索引，`disable_index()` 清空）。

### 2.3 查询

```rust
pub(crate) fn query(
    &mut self,
    bounds: ([f64; 3], [f64; 3]),
    margin: [f64; 3],
    cells_visited: &mut usize,
    candidates: &mut Vec<u32>,
) -> Result<(), SdfTerrainContactError>
```

- 每轴把 `bounds.0 - margin` / `bounds.1 + margin` 换成砖块闭区间，并夹到可表示范围内；
- 用 `partition_point` 在 `keys` 上二分出 x 方向的区间 `[from, to)`，这段的**长度**即本查询打开的
  砖块数，累加进 `cells_visited` 并检查 `max_query_cells`；
- 逐个砖块过滤 y / z，命中的砖块把它的 `entries` 复制进 `candidates`；
- 去重与排序靠 `stamp` 位图（见 §2.4），最后按 rank 升序输出。

### 2.4 `stamp` 位图：去掉热路径上的排序

第一版查询是「收集候选 → `sort_unstable` → `dedup`」。实测在 dev profile 下这一步是索引的主要成本
（`sort_unstable` + `dedup` 一次：968 个 rank 204 µs、1144 个 228 µs、3234 个 745 µs、
4224 个 999 µs），导致 131072 三角的地形上索引反而比线性扫描慢（16806 µs vs 11799 µs）。

改为每 rank 一位的位图：

- 查询开始 `stamp.fill(0)`；
- 写入候选时先测位：位为 0 才置位并计入 `offered`（顺带完成去重，且 `offered` 就是去重后的候选数，
  超 `max_query_candidates` 即拒）；
- 结束时按 word 从小到大的顺序扫位图，`trailing_zeros` 逐个输出。

这条路径的**输出顺序天然是 rank 升序**，与线性扫描的访问顺序逐项相同，所以既不需要排序，也不需要
额外保证顺序；位图清空是 `O(triangles / 64)`，一次查询的固定成本远小于此前的一次排序。
位图本身计入索引字节，清扫成本按「每 64 个三角 1 单位 work」计入既有 `report.work`。

## 3. 保守性论证

要求是「只可能多访问、不可能漏访问」。分四步：

1. **整数端点包住浮点 AABB**：`brick_inward(v) = (floor(v * 1e6) - 2).div_euclid(cell)`，
   `brick_outward(v) = (ceil(v * 1e6) + 2).div_euclid(cell)`。`2 µm` 余量覆盖 `f64` 乘法
   （`v * 1e6`）的舍入误差；`floor` / `ceil` 保证整数端点区间包含浮点区间。
2. **查询区间包含三角区间**：查询用的 `margin` 逐轴非负且不小于精确粗筛用的 `margin`
   （盒用 `[diagonal; 3]`，它逐轴 ≥ 精确粗筛的 `diagonal * |n_axis|`；球 / 胶囊用 `[0; 3]`，
   与其精确粗筛一致）。若三角的精确粗筛通过，则三角 AABB 与 `bounds ± margin` 逐轴相交，
   于是三角的整数砖块区间与查询的整数砖块区间至少共享一个整数点。
3. **`div_euclid` 单调**：`a ≤ b ⇒ a.div_euclid(c) ≤ b.div_euclid(c)`（`c > 0`），所以共享整数点意味着
   共享砖块键；三角一定被写进该砖块，查询一定打开该砖块，于是该 rank 一定进入候选。
4. **精确粗筛仍然逐候选执行**：索引只是候选的超集预筛，`cull_margin` + `bounds_overlap` 一个都没少。
   因此「与无索引路径逐位等价」是**结构性**的，而不是「数值上恰好相等」。

反例钉住（`a_triangle_touching_the_query_box_exactly_is_not_dropped`）：一面 `x = 0.5` 的墙
（两个三角，法线 `-x`）+ `y = 0` 的地面，球心 `(0.4, 0.1, 0.0)` 的 AABB 最大值**恰好等于**墙面、
`(0.4, 0.098, 0.0)` 的球 AABB 最小值在地面下方 2 mm。索引开启与关闭的结果、计数、逐点
`to_bits()` 全等，且相切那一对三角没有被漏掉（该对因浮点末位噪声被精确粗筛剔除——
所以断言的是「两条路径一致」而不是「必须有接触」）。

`a_coarse_brick_still_matches_the_linear_scan` 用 `100 m` 的粗砖块（`stats.cells <= 8`）把
「粗砖只多访问、不漏访问」再钉一次：候选数 ≥ 精确粗筛存活数的一半，逐位结果与线性扫描相同。

## 4. 胶囊-地形接触定义（全整数内核）

### 4.1 形状与端点

胶囊 = 轴段 `[centre - h·u, centre + h·u]` 的 `radius` 邻域。整数化：

- 中心 `centre_um = [i64; 3]`（作者侧微米量化，误差 ≤ 0.5 µm）；
- 轴 `u = basis.columns()[0]`（`Q16.16`，逐分量误差 ≤ 1.53e-5）；
- `half_um = half_segment_mm * 1000`；
- 端点 `tail/head = centre_um ∓ round(half_um · u[c] / 2^16)`（`div_round` 四舍五入远离零）。

### 4.2 最近特征优先级

对每个三角（整数化后的 `TriangleI`：角点微米、法线 `Q16.16`），按固定顺序取**第一个**命中项，
因此结果与遍历顺序无关、可复现：

| 序 | 特征 | 判定 | 法线 | 穿透 |
| --- | --- | --- | --- | --- |
| 1 | 内部穿越 | 两端点在三角平面两侧（`(tail_signed > 0) != (head_signed > 0)`）且交点 `point_in_triangle_um` | 三角法线 | `radius_um` |
| 2 | 端点投影在面内 | `point_in_triangle_um(project_onto_plane_um(endpoint))` | 三角法线 | `radius_um - signed_distance_um(endpoint)` |
| 3 | 端点-边 | 端点对三条边取最近点（`closest_point_on_segment_um`） | 单位化 `axis_point - closest` | `radius_um - dist` |
| 4 | 轴段-边 | 轴段对三条边取最近点对（`closest_segment_segment` 只用来**定位**采样点，结果再量化回微米） | 同上 | 同上 |

候选之间用 `i128` 平方距离比较（无 `sqrt`、无浮点比较），严格 `<` 保留先出现者（与旧 f64 路径
的 tie 规则一致）。最终只发布 `penetration > 0` 的点；见证点构造为
`point_b = point_a - normal * penetration`，因此 `point_a - point_b == normal * penetration`
按构造成立（测试断言 `< 1e-5`）。

### 4.3 退化与相切

- **相切**（`penetration == 0`）：不发布接触。半径 0 的「裸线段」因此永不与薄面接触
  （`capsule_terrain_bare_segment_never_contacts_a_thin_surface`）。
- **零长胶囊**（`half_segment_mm == 0`）：两端点重合，退化为半径 `radius_um` 的球；
  与 `SdfPairSphere` 行为一致，落在平面内 2 mm 时穿透 `0.002`，恰好相切时 `None`。
- **轴段完全落在三角面内**：两端点 `signed == 0`，穿越测试不触发（严格 `>` / `<` 比较），
  落到规则 2，穿透 `radius_um`，法线取三角法线。
- **轴段穿越但交点落在三角外**：规则 1 不发布，继续按规则 2/3/4 走最近特征。
- 唯一残留浮点：`closest_segment_segment` 用 `f64` 选采样点（它是轴段-边这一类的最近点定位器），
  选出的点再 `quantise_vec_um` 回微米；**之后所有距离、法线、穿透判定都是整数**。
  该残差只影响「轴段-边」这类候选的定位精度（微米级），不影响确定性（同一输入同一输出）。

## 5. 预算

| 预算 | 字段 | 超限错误 |
| --- | --- | --- |
| 三角数 | `max_triangles` | `IndexTriangleLimitExceeded { required, limit }` |
| 砖块数 | `max_cells` | `IndexCellLimitExceeded` |
| 条目数 | `max_entries` | `IndexEntryLimitExceeded` |
| 索引字节 | `max_bytes` | `IndexByteLimitExceeded` |
| 构建 work | `max_build_work` | `IndexBuildWorkLimitExceeded` |
| 单次查询砖块 | `max_query_cells` | `IndexQueryCellLimitExceeded` |
| 单次查询候选 | `max_query_candidates` | `IndexCandidateLimitExceeded` |

默认 `SdfTerrainIndexLimits`：`cell_um = 1_000_000`（1 m）、`max_triangles = 1 << 18`、
`max_cells = 1 << 18`、`max_entries = 1 << 20`、`max_bytes = 24 MiB`、`max_build_work = 1 << 21`、
`max_query_cells = 1 << 16`、`max_query_candidates = 1 << 14`。任一字段 ≤ 0 →
`InvalidIndexLimits { field }`。

fail-closed 的落点：构建期拒绝**不装索引**（批次保持原状）；查询期拒绝在
`output.extend_from_slice(scratch)` 之前返回，因此输出 `Vec` 与既有 `report` 的
「先算完再发布」语义一致（`a_query_that_outgrows_its_budget_rejects_before_publishing`）。

## 6. 可观测性：上一 tick 的 solve report

```rust
impl SdfContactCache {
    /// 上一 tick 成功 `solve` 的报告；`solve` 被拒时保留上一次的值。
    #[must_use]
    pub const fn last_solve_report(&self) -> SdfContactSolveReport;
}
```

只在 `solve` 成功路径的末尾写入（`self.last_solve_report = report;` 紧邻 `Ok(report)`），
因此「被拒的 tick 不改变快照」与「拒绝时任何状态都不动」一致。`ShapeScene`（测试 harness）
增加 `report: Option<SdfContactSolveReport>` 与 `last_report()`，`step()` 保存 solve 结果；
新测试 `solve_report_snapshot_is_readable_after_the_tick` 用真实惯量的倾斜胶囊压地面盒，
断言 60 tick 内 `position_rotations > 0`、`max_rotation_rad > 0`、两次运行报告相等。

## 7. 可执行证据（真实数字，dev profile）

### 7.1 索引等价性与计数（`text/unit/sdf_terrain_index.rs`，8 项）

- **逐位等价**：16×16 网格（512 三角）+ 球 / 胶囊 / 盒 3 个查询体，线性扫描 vs 全量 vs 索引三条
  路径的 `(ordinal, 法线, point_a, point_b, penetration)` 逐 `to_bits()` 全等，`Outcomes`
  （除 work / index 计数外的全部字段）也全等，且线性路径的 `index_cells / index_candidates` 恒为 0。
- **访问数**：24×24 网格（1152 三角）下 `index_candidates * 2 < triangles * bodies`，
  `work` 更小、`queries` 相同。
- **相切反例**：见 §3。
- **预算各减一**：`max_triangles` / `max_cells` / `max_entries` / `max_bytes` / `max_build_work`
  取实测值成功、减一被拒且错误变体匹配；`cell_um` / `max_query_cells` / `max_query_candidates = 0`
  → `InvalidIndexLimits`；`cell_um = 1` → `IndexCoordinateOutOfRange`。
- **拒绝不改状态**：失败的首次构建不装索引；失败的重新构建保留旧索引；`disable_index()` 清空。
- **查询预算**：`max_query_cells = 1` / `max_query_candidates = 1` 时按错误判别式被拒，输出为空。
- **两遍一致**：同一 fixture 跑两遍，逐位相同。
- **粗砖块**：`100 m` 砖块，`stats.cells <= 8`，逐位相同。

### 7.2 索引开销对比（同一次运行内交替开启 / 关闭，取 10 次最小值）

| 三角数 | 线性扫描 | 索引 | 加速 | 访问对 | 预算 work | 砖块打开 |
| --- | --- | --- | --- | --- | --- | --- |
| 8 192 | 794 µs | 460 µs | 1.73× | 24 576 → 1 336（18×） | 25 344 → 2 488（10×） | 252 |
| 131 072 | 11 835 µs | 5 541 µs | 2.14× | 393 216 → 17 944（21×） | 400 064 → 30 936（12×） | 252 |

索引构建：8 192 三角 → 648 砖块 / 36 864 条目 / 156 260 字节；
131 072 三角 → 648 砖块 / 331 776 条目 / 1 351 268 字节（`cell_um = 500_000`）。
两档的窄相位存活数完全相同（96 / 856），即索引没有改变任何判定。

### 7.3 胶囊四类特征（`text/unit/sdf_terrain_contact.rs`，7 项）

单位四边形 `[-1,1]²`、`y = 0`、两个三角：

| 用例 | 姿态 / 中心 / 半长 | 结果 |
| --- | --- | --- |
| 面 | 恒等、`(0, 0.098, 0)`、100 | 穿透 `0.002`、法线 `+y`、`point_a.y ≈ 0` |
| 边 | 轴 `+z`、`(1.02, 0.05, 0)`、100 | 穿透 `0.0461484`、法线 `≈ (0.3714, 0.9285, 0)`、`point_a.x ≈ 1.0` |
| 点 | 轴 `+z`、`(1.05, 0.05, -1.05)`、50 | 穿透 `0.0292893`、法线 `≈ (0.7071, 0.7071, 0)`、`point_a ≈ (1, 0, -1)` |
| 内部 | 轴 `+y`、`(0, 0.05, 0)`、300 | 穿透 `0.1`（= 半径） |
| 零长 | 半长 0、半径 100、`y = 0.098` / `0.1` | `0.002` / `None`（相切零残差） |
| 裸线段 | 半径 0，面内 / 面下 1 mm / 面上 20 cm | 全部 `None` |

确定性：五个用例（含零长球）两遍 `probe_bits()`（法线、`point_a`、`point_b`、穿透共 10 个
`f32::to_bits`）完全相等。

注意：水平胶囊压在两三角地面上会发布**两个**流形（每个端帽一个，见证点相距 0.2 m）；
旧 `capsule_penetration` 助手的 `manifolds <= 1` 断言只在它自己的 fixture 上成立（那里被去重合并）。

## 8. 与前作的口径变化

- `capsule_triangle` 从 `f64` 线段-三角改为 §4 的整数内核；`segment_triangle_crossing`、
  `point_in_triangle`（f64）与 `SDF_TERRAIN_BARYCENTRIC_SLACK` 因唯一使用者消失而删除。
- 既有胶囊断言值**未改**：端帽 `0.002`、侧壁 `0.002`、竖直穿越 `0.1`（= 半径）全部仍通过。
- 索引是 opt-in：默认关闭时 `run` 走原线性分支，`work` / `queries` / `triangles_tested` 与旧版逐位相同。

## 9. 未覆盖边界

- 索引是**均匀网格**，不是 BVH：地形高度场尺度单一（三角尺寸相近）时命中率高；若三角尺寸跨度极大
  （例如 1 km 三角与 1 cm 三角混排），粗砖块会退化成「多访问」——正确性不受影响，只是收益下降。
- 盒查询体必须按 `[diagonal; 3]` 扩张（因为索引不知道三角形的法线，而精确粗筛的余量是
  `diagonal * |n_axis|`），所以盒的收益小于球 / 胶囊；实测盒体单体会比线性扫描慢（可见
  `index_costs` 的逐体数据）。要改善得把法线纳入键空间或做层次结构，不在本切片。
- 索引不随三角表更新：地形重烘焙后需要 `enable_index` 重建（当前无增量更新接口）。
- 轴段-边候选仍用 `f64` 定位最近点（见 §4.3），是内核里唯一的浮点残留。
- 不接 ECS 自动注册、GPU physics，也不构成 M7 整体完成。
