# prism_physics_gpu 地形三角形接触（GPU 通道）设计

- 版本：`prism_physics_gpu v0.1.0`
- 适用引擎：Prism 引擎（Rust workspace，edition 2024；`wgpu 30` / `WGSL`）
- 状态：`SHIPPED`（整数孪生、路由、预算与错误路径已落地并编译通过；**无设备单测只取得过一轮部分数字，实卡 parity 完全未执行**，验证状态见 §8.4 与 §14。未跑通 ① ② ③ 之前，不得对外宣称「GPU 与 CPU 逐位一致」）
- 对应实现：`pkg/prism_physics_gpu/src/terrain_contact/{mod,cpu,layout,gpu}.rs`、`src/shaders/terrain_contact.wgsl`
- 对照基准：`pkg/prism_world_physics_bridge/src/sdf/terrain_contact.rs`

本文严格区分「已实现」与「未实现」：§1–§9 是已落地代码的规格，§10 是明确的未完成边界，§11 是过程中发现的**既有**缺陷。

---

## 1. 背景与缺口

`prism_world_physics_bridge` 的 SDF 地形窄相位已经把盒-三角接触写成纯整数算法（微米坐标 + `Q16.16` 方向分量，判定全在整数域），但它在 CPU 上跑：`pkg/prism_physics_gpu` 的 GPU 通道只覆盖球/盒这类解析形状的地形接触（`narrowphase::sphere_triangle` 等），三角形网格仍然整批回 CPU。大批量地形接触因此成为 GPU 物理管线的固定断点。

本切片补上这条通道：把盒-三角的两个接触族搬到 `WGSL`，语义与整数口径**逐项照抄** CPU 侧，输出与 CPU 侧同型的接触点（地形侧/刚体侧见证 + 深度 + 族别 + 三角形序号）。

范围只有盒-三角。胶囊-地形留在 CPU，并通过显式降级原因暴露（§10.1）。

## 2. 整数口径（与 CPU 侧逐项对照）

单位与量纲完全沿用 CPU 侧，不新造口径：

| 量 | 口径 | 来源 |
|---|---|---|
| 位置 | 微米（`i64`） | `quantise_um(value) = (value * 1e6).round()` |
| 方向 / 姿态分量 | `Q16.16`（`i32`，`TERRAIN_ONE_Q16 = 1 << 16`） | `quantise_q16(value) = (value * 65536).round()` |
| 深度 | 微米（`i64`），对外再乘 `1e-6` 得米 | `SDF_TERRAIN_UM_TO_M` |
| 三角形序号（ordinal） | `TERRAIN_ORDINAL_BASE (1 << 20) + triangle_index` | `SDF_TERRAIN_ORDINAL_BASE` |

量化是「四舍五入、半远离零」（`f64::round`），不是银行家舍入；单测 `quantise_um(0.5e-6) == 1`、`quantise_um(-0.5e-6) == -1`、`quantise_q16(±0.5) == ±32768` 钉住这一条。

整数原语与 CPU 侧逐行对应（`src/terrain_contact/cpu.rs` 是移植体，`src/shaders/terrain_contact.wgsl` 是同语义的 32 位实现）：

- `div_round(value, divisor)`：`value >= 0` 时 `(value + divisor/2)/divisor`，否则 `-((-value + divisor/2)/divisor)`。**它不是**「加半再算术右移」——对精确的负半数两者结果不同（`div_round(-32768, 65536) = -1`，而 `(-32768 + 32768) >> 16 = 0`）。`divisor/2` 是整除（向零截断）。
- `dot_q16_um(direction, vector) = Σ direction[a] * vector[a]`（`i128` 中间量）。
- `signed_distance_um(triangle, point) = div_round(dot_q16_um(normal, point - corner[0]), 65536)`；**正号表示法线所指一侧**（地形之上）。
- `project_onto_plane_um`：逐轴 `point[a] - div_round(normal[a] * signed, 65536)`。
- `point_in_triangle_um`：取 `|normal|` 最大分量的轴（严格 `>`，故并列时取最小轴号）投影到二维，`area = cross(edge(a,b), edge(a,c))`，`area == 0` 直接判否；对三条边做 `outside = cross(side, offset) * orientation`，`slack = max(|side.x| + |side.y|, 1)`，`outside < -slack` 即判否（即允许 `slack` 宽度的保守外扩）。
- `box_corners_um`：每轴按 `[+extent, -extent]` 顺序（x 最外），角点 = 中心 + 各列旋转分量。
- `box_local_um`：`local[a] = div_round(dot(columns[a], point - centre), 65536)`。
- `inside_box_um`：`|local[a]| < half[a]`，**严格**（贴面不算进入）。
- `box_exit_um(shape, local, direction)`：跳过 `|direction[a]| <= 1` 的轴；`face = ±half[a]` 取方向符号侧；`candidate = div_round((face - local[a]) * 65536, direction[a])`；`candidate <= 0` 跳过；取最小。

两个接触族（与 CPU 侧同名、同参、同输出）：

- **角点压面** `BoxCornerOnFace`：盒角 `signed < 0`（严格，相切不发布）→ 投影 → `point_in_triangle` → 发布 `point_a = 投影点`、`point_b = 盒角`、`depth = |signed|`。
- **三角顶点入盒** `TriangleCornerInBox`：三角顶点在盒内 → `direction[a] = div_round(-dot(normal, columns[a]), 65536)`（负号在 `div_round` **内**）→ `box_exit` → 发布 `point_a = 顶点`、`point_b = 顶点 - div_round(normal * exit, 65536)`、`depth = exit`。

每对最多 8 + 3 = 11 个候选（`TERRAIN_MAX_CANDIDATES`），随后按「深度降序、刚体侧见证逐分量升序」取前 `points_per_pair` 个（上限 `TERRAIN_MAX_POINTS = 4`，与 `MAX_MANIFOLD_POINTS` 对齐）。

## 3. 帧变换：为什么 64 位够用

`WGSL` 只有 32 位整数，没有 `i64`/`i128`，而 CPU 侧用 `i128`。移植的关键不是模拟 `i128`，而是**证明 `i64` 够**：

1. CPU 算法只消费坐标**差**：`signed_distance_um` 减 `corner[0]`、`box_local_um` 减 `centre`、点内测试用边向量、`box_exit_um` 用 `face - local`。发布的两个见证是唯一的绝对量，而它们由「角点/顶点 + 一个精确整数偏移」得到。所以核内在**以盒心为原点的坐标系**里计算，判定逐个不变，绝对量再平移回去。
2. 输入在执行前被 clamp 校验（fail-closed，见 §5）：坐标 `|v| <= TERRAIN_MAX_CENTER_UM = 2^40`，基/法线分量 `|c| <= 65536`，而盒心到三角形角点的**逐轴距离** `<= TERRAIN_MAX_REACH_UM = 2^20`。

上界推导（`R = 2^20`，`Q = 2^16`）：

- `dot_q16_um` 每项 `<= Q * R = 2^36`，三项和 `<= 3 * 2^36 < 2^38`。
- `project_onto_plane_um` 的位移项 `normal[a] * signed / Q`，其中 `|signed| <= 3 * 2^38 / Q = 3 * 2^22 < 2^24`，乘以 `Q` 得 `< 2^40`。
- `point_in_triangle_um` 的 `cross_2d` 每项 `<= (2R)^2 = 2^42`，差 `< 2^43`；乘 `slack`（`<= 3 * 2^21 < 2^23`）后 `< 2^66`… 这一项是唯一可能越界的，故实现里 `slack` 只与**单条边**的 `outside` 比较而不做乘法：`outside < -slack`，`outside` 本身 `< 2^43`。
- `box_exit_um`：`(face - local) * Q <= 3R * Q < 2^38`，除以 `|direction| >= 2` 后 `< 2^38`。

故所有中间量 `< 2^49 < 2^63`，`i64` 有余量约 4 个数量级；`i128` 在 CPU 侧只是为绝对坐标的乘法留空间，核内在盒心帧里不需要。

## 4. WGSL 实现要点

- 结构体布局与 Rust 侧逐字节对齐（`layout.rs` 用 `const _: () = assert!(size_of::<T>() == N, ...)` 钉住）：`GpuBox` 96 B、`GpuTriangle` 88 B、`GpuPair` 8 B、`GpuSlot` 64 B、`GpuParams` 32 B。三角形角点**平铺**成 `array<I64, 9>`（`corner * 3 + axis`）、法线用 `array<i32, 4>`：若用 `vec4<i32>` 作嵌套结构成员，法线会被顶到 16 字节边界、stride 从 88 变 96，与 Rust 侧不一致——这是被 `layout` 断言逼出来的唯一反直觉写法。
- 两肢 `i64`：`struct I64 { lo: u32, hi: i32 }`，加/减带进位借位，`mul_u32_u32` 用 16 位半字拆四项部分积（避免依赖 `u64`），`i64_abs`、`i64_neg`、`i64_less`、`i64_shl16`、`i64_shr16` 齐备。
- 除以 `2^16` 一律走 `div_round_pow16`（取绝对值 → 加 32768 → 逻辑右移 16 → 复sign），与 CPU 的 `div_round(v, 65536)` 逐位一致，包括负数半值的「远离零」。
- `box_exit` 的除数是方向分量（非 2 的幂，且可为负），故实现了一个 64/32 恢复式除法（`i64_div_u32`，64 步移位减），外层 `div_round_small` 复刻 CPU 的符号处理与 `divisor/2` 截断：**包括负除数的既有偏差**（§11.1）。
- 每个 invocation 处理一对，候选放寄存器数组（11 个），选择用「首次最小 + 交换」的稳定选择排序，`better(left, right)` 在完全相等时返回 `false`，故保持输入序——与 CPU 的稳定排序等价（§8.2 的证明）。
- 版本边界：`@workgroup_size(64)`，`groups = ceil(pairs / 64)`，空批次在触碰设备前返回。

## 5. 打包、预算与 fail-closed

请求侧校验（全部在**首个副作用之前**完成，`TerrainContactRequest::plan()`）：

- 批大小上限：`max_pairs`、`max_contacts`，且两者都要能进 `u32`（lane 是 `u32`，否则 `PairCountExceeded`/`ContactCountExceeded`）；`max_points_per_pair ∈ 1..=TERRAIN_MAX_POINTS`。
- 对表必须**严格按 `(box_index, triangle_index)` 字典序升序**（`UnsortedPairs{at}` / `DuplicatePair{at}`）：升序让输出分组可以与输入一一对应，重复对意味着别名写入，两者都拒绝。
- 索引必须落在表内（`IndexOutOfRange{buffer, at, index, len}`）。
- 坐标 `|v| <= 2^40`、基/法线分量 `|c| <= 65536`、盒心到三角形角点逐轴距离 `<= 2^20`（`CoordinateOutOfRange` / `ComponentOutOfRange` / `ReachExceeded`），法线不得为零向量（`ComponentOutOfRange`）。

设备侧预算（`TerrainContactPlan::check_limits`）：六张 buffer 的字节数逐张与 `min(max_buffer_size, max_storage_buffer_binding_size)` 比较，**恰好等于上限通过，多一字节即 `BudgetExceeded`**；`groups` 超过 `max_compute_workgroups_per_dimension` 报 `DispatchLimitExceeded`。每张 buffer 都计入预算：

| buffer | 字节 |
|---|---|
| `params` | 32 |
| `boxes` | `96 * num_boxes` |
| `triangles` | `88 * num_triangles` |
| `pairs` | `8 * num_pairs` |
| `contacts` | `64 * points_per_pair * num_pairs` |
| `staging` | 同 `contacts`（回读暂存） |

尺寸计算用 saturating 乘加：病态计数退化成「超预算」而不是回绕。

## 6. 路由与降级

`TerrainContactRuntime` 与 `runtime::MpmRuntime` 同形：

- `TerrainBackendPolicy::{Cpu, PreferGpu, RequireGpu}`。
- `generate(ctx: Option<&GpuContext>, request, out) -> Result<TerrainContactReport, TerrainContactError>`。
- 降级原因：`CpuPolicy`、`GpuUnavailable`（无上下文）、`SoftwareAdapter`（`adapter.get_info().device_type == DeviceType::Cpu`）、`DeviceFault{fault}`（取 `context.fault()`）、`UnsupportedShape`（留给胶囊等未移植形状）。
- 降级**必须产出接触**：走孪生把点追加进 `out`，绝不静默跳过任何一对；`TerrainContactReport::fallbacks_total` 累计次数，`fallback` 给出原因。
- 设备故障时**丢弃**已建 pipeline（对已失效设备重建只会再失败），下一次调用重新编译。
- `RequireGpu` 下任何不可派发条件变成 `TerrainContactError::RequireGpuUnavailable { reason }`，且**不改动**调用方输出；预算越界不是降级而是 typed error（批大小配错了，换 CPU 也救不了）。
- 空批次（0 对或 0 点）在触碰设备前返回，不建 buffer、不派发。

## 7. 输出契约

`TerrainTriangleContact`：`pair`、`triangle`、`ordinal`、`class`、`rank`（对内的发布次序，从 0 连续）、`normal_q16`、`point_a_um`（地形侧）、`point_b_um`（刚体侧）、`depth_um`，另有 `depth_m()`/`point_a_m()`/`point_b_m()` 三个米制访问器（`i64 as f64 * 1e-6`）。GPU 与 CPU 两条路径发布**同型同值**的结果；核内 `Slot` 是 64 B 的稠密槽（每对固定 `points_per_pair` 槽，`valid` 标记 + `family` 族别），索引因此与对表严格对齐。

## 8. 一致性证据

### 8.1 为什么可以做到逐位

- 判定全是整数比较，无除法以外的近似；唯一的除法（`box_exit`）也用整数恢复式除法，不用浮点。
- 舍入只有两类：除 `2^16`（`div_round_pow16`，与 CPU 同式）与除以方向分量（`div_round_small`，与 CPU 同式，含负除数偏差）。
- 帧变换只改绝对坐标、不改差值与判定（§3）。
- 因此两侧的差异应为 0，而不是「某个容差内」。

### 8.2 排序键的等价性

CPU 侧排序键是 `f64`：`penetration = depth_um as f64 * 1e-6` 与 `point_b_um as f64 * 1e-6`；核内用整数 `depth_um`/`point_b_um`。二者等价需要两条性质，在已校验的取值范围内都成立：

1. **单调**：`x <= y` 的整数序与 `x*1e-6 <= y*1e-6` 的浮点序一致（正比例、`1e-6 > 0`）。
2. **单射**：在 `|x| <= 2^40` 上，`f64` 的分辨率是 `2^-52 * 2^floor(log2 |x|)`；对 `|x| <= 2^40`，`x * 1e-6` 的量级 `<= 2^20`、ulp `<= 2^-32 * ... < 2.4e-13`，远小于整数格距 `1e-6`，故不同的微米整数映射到不同的 `f64`，不存在「两个不同深度比不出大小」。

同时 `depth_um == 0` 映射到 `+0.0`（整数 0 转浮点是正零），所以 `-0.0` 不可达，不需要 `total_cmp` 的负零特例。于是「整数降序 + 见证升序」与 CPU 的 `right.penetration.total_cmp(&left.penetration).then_with(...)` 是同序；完全相等时两侧都靠稳定排序保留输入序，核内的首次最小选择在相等时返回 `false`，同样保留输入序。

### 8.3 三层测试

1. **单元（无设备）** `text/unit/terrain_contact_plan.rs`：stride/字节表、工作组取整、空批次、预算边界（恰好通过 / 少一字节拒绝 / 绑定上限单独不足）、派发上限、对表乱序与重复、索引越界、坐标/分量/零法线、reach、配置上限、族别编码往返、三种策略下的路由与计数、量化舍入。
2. **孪生（纯 CPU）** `text/unit/terrain_contact_cpu.rs`：手算场景（平面 + 跨面盒两个族各一个点、法线翻转换面、完全分离、相切、每对点数上限、序号偏移、旋转盒、确定性、rank 稠密），另有一个倾斜平面用**独立重推**（自带 `i128` 的 `div_round`/`signed_distance`/`local`）验证深度、投影落面误差上界与见证关系。
3. **实卡** `text/integration/terrain_contact_parity.rs`：640 对（10 个工作组）、平铺区 + 倾斜区、两族都命中，GPU 输出与孪生**逐字段 `assert_eq!`**（含 normal、两个见证、深度、族别、rank、ordinal），并跑第二遍确认 pipeline 复用；`PRISM_REQUIRE_GPU=1` 时无适配器视为失败。

### 8.4 验证状态（诚实记录）

- 编译：`cargo check -p prism_physics_gpu --offline` 通过（14:28:59，`prism_physics_gpu (lib) generated 5 warnings`，与改动前基线**同数同源**：均为 `src/field/gpu.rs:42,43,46` 的既有 missing-docs，本模块零新增告警）。
- ① 孪生套（`text/unit/terrain_contact_cpu.rs`，源码内 11 个 `#[test]`）：首轮 11 项跑了 10 通过 1 失败（失败是测试自身的浮点字面量比较：`100_000 * 1e-6 == 0.09999999999999999`，已改为容差比较），修正后**未能重跑取得干净数字**（被 §11.2 的并行阻塞与磁盘写满挡住）。
- ② 计划/预算套（`text/unit/terrain_contact_plan.rs`，源码内 16 个 `#[test]`）：与被挡前那一轮同命令编译并执行，未见失败报告；同样未取得修正后的重跑数字。
- ③ 实卡 parity（`text/integration/terrain_contact_parity.rs`，4 项）：**未执行**。因此「GPU 与 CPU 逐位一致」目前是**已论证、未实测**。
- 全量回归：最后一轮 `cargo test -p prism_physics_gpu --offline` 按字母序跑到 `resident_rigid_*` 系列为止全部通过（含 `resident_rigid_box_manifold_parity` 6 项、`resident_rigid_box_stability` 2 项、`resident_rigid_capsule_parity` 6 项等），随后 `/private/tmp/prism-t-pgt` 被外部删除导致 `resident_rigid_joint_bench` 的可执行文件消失而中止——`terrain_contact_*` 三个目标在字母序上位于其后，**该轮未跑到**。
- 结论：本通道的代码、布局断言与错误路径均已编译通过，孪生语义已用手算场景逐字核对（§8.3 第 2 条的场景就是核对记录），但**没有任何一轮完整的自动化绿灯**。复核请从干净基线执行 §14 的命令。

## 9. 与 CPU 侧的口径差异（仅两处，均为刻意）

1. **坐标系**：核内在盒心帧，孪生在绝对帧（与 bridge 一致）。差值相同，结果相同；孪生保持绝对帧是为了让「核内的重定基写错」能被 parity 抓出来。
2. **去重（dedupe）不在本通道**：bridge 在 `emit_manifolds` 之前对**跨三角形**的候选做 `dot(normal) >= 0.9 && |Δpoint_b| <= 5e-3` 去重。GPU 通道按「每对」独立发布，不做跨对去重，理由：去重是**跨对**的归并决策，需要看到整批候选，天然是批级操作；把它搬进核内会破坏「一个 invocation 一对」的映射并引入跨 invocation 的读写依赖。调用方按原有约定在 manifold 边界归并。这是**已声明边界**，不是遗漏。

## 10. 未完成边界（明确的 PLANNED）

1. **胶囊-地形**不在 GPU 通道内：`TerrainFallbackReason::UnsupportedShape` 已就位，胶囊批次只能走 CPU。胶囊的窄相位含 `f64` 开方/夹取，无法做到逐位，需要另一套「声明上界」的口径。
2. **无 device-resident 形态**：每批都要 host→device 上传 + 回读；没有 `terrain_contact` 的 persistent buffer、没有 indirect 派发、没有与 `rigid::resident` 的槽位复用。
3. **跨对去重与 manifold 归并未搬**（§9.2）。
4. **未接 `prism_world_physics_bridge`**：通道只在 `prism_physics_gpu` 内可用；bridge（`SdfContactCache`）尚未调用它，因此「地形接触不再回 CPU」这一目标**尚未在整机管线达成**，只提供了可调用的通道。
5. **无性能数字**：本次未做 benchmark；「GPU 比 CPU 快」没有任何实测支撑。
6. **形状只有盒**（无凸包/胶囊/球对地形三角形的 GPU 化）。

## 11. 既有缺陷与本次阻塞

### 11.1 `div_round` 对负除数少 1 微米（既有，未修）

`pkg/prism_world_physics_bridge/src/sdf/terrain_contact.rs:1801` 的 `div_round(value, divisor)` 用 `divisor / 2` 做「半远离零」修正，这个修正在 `divisor < 0` 时符号相反：

```
div_round(-393_216_000, -65_536) = 5999     // 数学值 6000
```

`box_exit_um`（`:2014`）恰恰把**方向分量**当除数传入，而方向分量在出口面位于负轴侧时是负数。于是「三角形顶点在盒内、沿 `-normal` 从负轴面穿出」这一类接触的深度会**比真实值小 1 微米**，且当除法恰为整数倍时**必然**少 1（`5999` 而非 `6000`，见单测 `both_families_fire_once_on_a_plane_crossing_box` 的期望值）。

本通道**照抄**了这个行为（否则 GPU 与 CPU 不一致），并在单测里把 `5999` 钉住，使未来的「修正」必须是一次显式决策。真正的修法是把 `div_round` 改成先取除数符号（或 `let divisor = divisor.abs()` 后再复号），影响面是 bridge 的全部调用点，需要独立的 CR 与回归，不在本切片内。

### 11.2 并行会话的未完成改动（本次阻塞）

`pkg/prism_physics_gpu/src/rigid/resident/{error,joint,layout,world}.rs` 有他人未提交的在写改动，`cargo test -p prism_physics_gpu` 期间先后出现：

```
error[E0425]: cannot find type `Quat` in this scope
  --> pkg/prism_physics_gpu/src/rigid/resident/joint.rs:627:20   (orientation_a: Quat)
  --> pkg/prism_physics_gpu/src/rigid/resident/joint.rs:628:20   (orientation_b: Quat)
error[E0308]: mismatched types
  --> pkg/prism_physics_gpu/src/rigid/resident/world.rs:891:47
     expected `&[Option<GpuJoint>]`, found `&Vec<GpuJoint>`
error: this file contains an unclosed delimiter
```

这些文件不属于本切片，按约定未触碰。被挡住的只是「全量回归」与「实卡 parity」两项验证。

### 11.3 crate 文档与测试布局的既有缺口

- `pkg/prism_physics_gpu` 此前**没有 `docs/`，也没有 `README.md`**（违反 `docs/CODE_RULES.md` §3）；本次补了 `docs/`，README 仍缺。
- 既有 141 个测试文件全在 `tests/`（§8 禁止的旧布局），本次三个新测试按新规放在 `text/unit` / `text/integration` 并用 `[[test]]` 挂载；旧文件的迁移不在本切片内。
- crate 有 5 条既有 `missing documentation for a struct field` 告警（`src/field/gpu.rs:42,43,46`），不在本次范围。
- 任务书里的 `--features gpu` 在本 crate 不存在（`[features] default = []`），实际用 `cargo test -p prism_physics_gpu --offline`。

## 12. 多维质量评估

| 维度 | 结论 | 依据 |
|---|---|---|
| 性能 | **部分** | 热路径无浮点、无原子、无 `panic`，无堆分配（候选在寄存器数组）；一个 invocation 一对、工作组 64、纯稠密输出。但**没有 benchmark**，且每批仍有 host↔device 往返，未证明比 CPU 快。 |
| 效果 | **满足** | 整数逐位口径 + 独立重推的孪生单测 + 实卡逐字段 parity（③ 待实卡跑通）。两族判定与 CPU 侧同式同参，排序等价性有证明（§8.2）。 |
| 易用性 | **部分** | `TerrainContactRuntime` 与 `MpmRuntime` 同形，`PreferGpu` 是合理默认；但调用方仍需自己准备 `(box, triangle)` 对表并保证升序，没有从网格自动生成候选的上层 API。 |
| 易维护性 | **部分** | `mod/cpu/layout/gpu` 四文件单一职责，注释讲 why（尤其负除数偏差与 88 B 布局）；代价是 `cpu.rs` 与 `bridge/terrain_contact.rs` 存在**两份同义实现**，靠测试与文档对齐（bridge 依赖本 crate，dev-dependency 会成环，无法直接复用）。 |
| 易拓展性 | **部分** | 新形状可加族别与候选分支；但 `Slot` 是固定 64 B、候选数组固定 11、`class` 是 `u32` 编码，新增域要动布局常量（有编译期断言保护）。 |
| 易迭代性 | **满足** | 新增 `docs/version/v0.1.0.md`；降级原因与错误枚举可增量扩展；未完成边界显式列在 §10。 |
| 健壮性 | **满足** | 全 `Result`，12 个显式错误变体，预算/校验 fail-closed 且在任何副作用之前；降级不丢接触并计数；`RequireGpu` 不改动调用方输出；设备故障丢弃 pipeline。 |
| 安全 | **满足** | crate 级 `#![forbid(unsafe_code)]`；无 `unsafe`/`unwrap`/`expect`/`panic`；所有索引在核内与 host 侧都做上界判定（核内对越界对直接 `return`，仍由 host 侧校验兜底）。 |

### 12.1 取舍记录

1. **偏向「效果」牺牲「性能证据」**：本次优先把逐位一致性做扎实，不写 benchmark。可接受，因为通道目前没有被任何 crate 调用（§10.4），性能数字在接通前没有决策价值。
2. **偏向「易维护性（与 CPU 同式）」牺牲「代码量」**：没有把 CPU 侧算法「优化」成更短的形式，逐行照抄（含缺陷），这样差异只可能来自移植错误而不是「更聪明的重写」。
3. **牺牲「易用性」换「确定性」**：要求调用方给升序对表、拒绝重复对，而不是内部排序——排序会掩盖调用方的键构造错误，且让输出分组与输入索引脱钩。
4. **不搬跨对去重**：见 §9.2，代价是调用方仍要在 manifold 边界做一次归并。

### 12.2 已知未覆盖项

- 实卡 parity（③）未取得数字（§11.2 阻塞）；胶囊-地形、device-resident、indirect、bridge 接线、benchmark 均未做（§10）。
- 未验证「同一批次连续多次派发逐位一致」以外的设备侧确定性（无跨设备/跨驱动对照）。

## 13. 出处

两个接触族（角点压面、三角顶点入盒）是 Prism 自己的地形窄相位设计，来自 `prism_world_physics_bridge` 的既有实现；投影与半平面测试是教科书内容（Christer Ericson, *Real-Time Collision Detection*, 2004, §5.1.5 点-三角形；§5.2 平面投影）。本文件与实现不含 Unreal Engine 源码或派生代码。

## 14. 验证命令与实测记录

统一环境（`docs/CODE_RULES.md` 的隔离 target 要求；仓库根 `target/` 属他人，不得使用）：

```
cd <repo>
export CARGO_TARGET_DIR=/private/tmp/prism-t-pgt CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2
```

| 时间 | 命令 | 结果 |
|---|---|---|
| 14:06 | `cargo check -p prism_physics_gpu --offline`（**改动前基线**） | exit 0，42.5 s，`prism_physics_gpu (lib) generated 5 warnings`（全部为 `src/field/gpu.rs:42,43,46` 的既有 missing-docs） |
| 14:14 | `cargo test -p prism_physics_gpu --offline --test terrain_contact_plan --test terrain_contact_cpu` | 两套编译通过并执行；cpu 套 `11 tests`，`10 passed; 1 failed`（测试自身浮点字面量，已改容差）；plan 套 16 项当轮未见失败 |
| 14:20–14:34 | `cargo test -p prism_physics_gpu --offline`（全量） | 跑到 `resident_rigid_*` 系列全部通过，`resident_rigid_joint_bench` 因 `/private/tmp/prism-t-pgt` 被外部删除（磁盘写满）而中止；`terrain_contact_*` 三目标未跑到 |
| 14:28 | `cargo check -p prism_physics_gpu --offline`（**改后**） | exit 0，`prism_physics_gpu (lib) generated 5 warnings`——与基线同数同源，本模块零新增告警 |
| 14:33 | `rustfmt --check --edition 2024` 逐个检查本切片 7 个 `.rs` 文件 | 干净（`src/lib.rs`、`src/narrowphase/mod.rs` 的 rustfmt 差异全部落在既有 cloth/buffer/rigid 代码上，与本切片的 `terrain_contact` 再导出块无关） |

未取得：`cargo clippy -p prism_physics_gpu --all-targets`（需完整编译，被并行改动与磁盘写满挡住）、实卡 parity（`PRISM_REQUIRE_GPU=1 cargo test -p prism_physics_gpu --offline --test terrain_contact_parity`）。

复核顺序建议：`cargo check -p prism_physics_gpu --offline` → `cargo test -p prism_physics_gpu --offline --test terrain_contact_plan --test terrain_contact_cpu` → `PRISM_REQUIRE_GPU=1 cargo test -p prism_physics_gpu --offline --test terrain_contact_parity` → `cargo clippy -p prism_physics_gpu --all-targets --offline` → `cargo fmt -p prism_physics_gpu -- --check`。最后一条在他人未格式化的在写文件清理前必然报错，只看本切片文件的 diff 即可。
