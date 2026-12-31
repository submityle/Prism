# 水面着色属性：整数 ABI + 每格一次的 compute 核

把 `water_surface` 已经算好的水面格网（每格一个表面高度）变成**着色需要的三个数**：
单位法线、视线余弦、Schlick 菲涅尔项 —— 全部定点整数，全部在设备上算，且与一份
**主机孪生实现逐字节相等**。

## 1. 状态与范围

**状态：SHIPPED。** 生产代码三处：

- `src/water_shading.rs`（无 feature 门控）：ABI 常量、格记录与输出记录、梯度规则、
  归一化、余弦、菲涅尔、四维预算、`WaterShadingField::build` —— 纯主机路径，零设备。
- `src/shaders/water_shading.wgsl`：同一个算子的 WGSL 版本，每格一次 invocation。
- `src/water_shading_gpu.rs`（`#[cfg(feature = "gpu")]`）：固定容量的设备阶段
  `GpuWaterShading`。

参考孪生 `text/reference/water_shading.rs`（i64，测试专用）与内核**互为规格**：三者
（主机 / 孪生 / WGSL）必须逐字节一致，这条由实卡测试断言。

测试：`text/unit/water_shading.rs`（21 项，null driver）、
`text/integration/water_shading_gpu.rs`（3 项，`required-features = ["gpu"]`）、
`text/integration/wgsl_compile.rs` 里新增 1 项**免设备**的 WGSL 解析/校验门禁。

契约边界：

- 本模块**不**建 render pass、**不**画像素：它产出的是 compute 核写的记录，不是颜色。
  真正把它接进帧（水面几何 → raster pass）的是 `water_render_graph`；把顶点发光的是
  `water_surface`。本模块只回答「这一格的表面朝哪、反多少光」。
- 输入是 `&WaterSurfaceMesh`（同一份格网），**不**是顶点缓冲：着色是逐格的量，不是逐顶点的
  量，从 mesh 的 `records()`（每格 `x / z / level_mm`）直接推邻居比从顶点缓冲反推可靠。
- 浮点被**排除在 ABI 之外**：`f32` 在设备与主机上的 `1/(4x)`、`powf` 实现不同，一旦进
  ABI，逐字节比对就永久失效。代价是自己实现 `isqrt` 与定点级数（§5），收益是「设备算的
  就是主机算的」可以被测试证明。

```rust
pub fn build(
    mesh: &WaterSurfaceMesh,
    cell_mm: i32,
    view: WaterShadingView,
    f0_q16: u32,
    budget: &WaterShadingBudget,
) -> Result<WaterShadingField, WaterShadingError>;
```

## 2. 数据流

```text
WaterSurfaceMesh.records()          每格 (x, z, level_mm)
        │
        ├─ 邻格查表（BTreeMap<(x,z), level_mm>）──► 四邻 level 或「缺席」
        │
        ├─ WaterShadingCellRecord::from_levels  ──► 10 字 = 40 B 的格记录
        │
        └─ WaterShadingAttributes::compute
               ├─ gradient_x / gradient_z（中心差 / 单边×2 / 无邻为 0）
               ├─ unit_normal_q16([-gx, 2·cell_mm, -gz])
               ├─ cos_theta_q16(normal, view)     = Σ (nᵢ·vᵢ) >> 15，钳到 ±2¹⁶
               └─ schlick_fresnel_q16(cos, f0)    = f0 + (1-f0)(1-cos)⁵
                                    │
                                    ▼
                        WaterShadingRecord = 8 字 = 32 B
```

`WaterShadingField` 同时持有两侧：`cells()`（上传给设备的输入）与 `attributes()`
（主机算出的期望输出）。这正是零设备也能验证内核的原因 —— 设备的职责只是复现
`attributes()`。

设备侧 `GpuWaterShading` 的生命周期：

```text
new(context, cell_mm, capacity, max_buffer_bytes)   三块缓冲 + 一条 pipeline，一次性分配
  ├─ cells:   capacity × 40 B（storage, read）
  ├─ records: capacity × 32 B（storage, read_write）
  └─ params:  32 B uniform
upload(&cells, view, f0)    逐条 validate → 全过才 write_buffer（拒绝时零写入）
encode(encoder, cells)      dispatch_workgroups(ceil(cells / 64), 1, 1)
encode_readback(encoder, dst, offset, cells)
```

## 3. ABI（三张表，版本 1）

### 3.1 格记录 `WaterShadingCellRecord` —— 10 字 / 40 B

| 字 | 字段 | 含义 |
| --- | --- | --- |
| 0 | `x` | 格点 `x` |
| 1 | `z` | 格点 `z` |
| 2 | `centre_mm` | 本格表面高度 |
| 3 | `x_minus_mm` | `(x-1, z)` 的高度，缺席时为 0 |
| 4 | `x_plus_mm` | `(x+1, z)` |
| 5 | `z_minus_mm` | `(x, z-1)` |
| 6 | `z_plus_mm` | `(x, z+1)` |
| 7 | `presence` | 四位存在掩码（§4） |
| 8 | `reserved_1` | 必须为 0 |
| 9 | `abi` | `WATER_SHADING_ABI_VERSION = 1` |

### 3.2 输出记录 `WaterShadingRecord` —— 8 字 / 32 B

| 字 | 字段 | 含义 |
| --- | --- | --- |
| 0..2 | `normal_q16[3]` | 单位法线，Q16.16 每分量 |
| 3 | `cos_theta_q16` | 与视线的余弦，Q16.16，`[-65536, 65536]` |
| 4 | `fresnel_q16` | Schlick 项，Q16.16，`[f0, 65536]` |
| 5 | `flags` | 缺席边掩码 = `~presence & 15` |
| 6 | `reserved_2` | 必须为 0 |
| 7 | `abi` | 版本 1 |

### 3.3 分派 uniform `WaterShadingParams` —— 32 B

| 偏移 | 字段 | 类型 |
| --- | --- | --- |
| 0 | `view_x` | `i32` Q1.15 |
| 4 | `view_y` | `i32` Q1.15 |
| 8 | `view_z` | `i32` Q1.15 |
| 12 | `cell_mm` | `u32`，偶数，`16..=4096` |
| 16 | `count` | `u32` 有效格数 |
| 20 | `f0_q16` | `u32` Q16.16 |
| 24 | `abi` | `u32` = 1 |
| 28 | `reserved` | `u32` = 0 |

三张表都是 `#[repr(C)]` 只含 `i32`/`u32`，且序列化走显式 `to_bytes`/`words` 而不是
重解释内存 —— 因此字节序、填充、对齐在任何目标上一致。

## 4. 缺席邻格与边缘掩码

四个轴邻格用**位 + 显式零**表示，而不是哨兵值：

```text
present  ⇔ 该 side 的位为 1
absent   ⇒ 该 side 的高度必须恰好是 0（AbsentNeighbourLevelNotZero）
```

- 为什么不用「邻居缺失就填 `centre`」：那会把岸线变成无限平的平台，法线在岸上永远是竖直的，
  而真实岸线的正确读法是「这一侧没有水面，用单边差、斜率加倍」。
- `edge_mask = ~presence & 15` 与格记录的 `presence` **互补**：设备输出的是「缺哪几边」，
  这样下游（泡沫、岸边描边）不必再做一次取反。

> 实卡测试抓到的一个真实缺陷：核里原来写的是 `(!presence) & 15u`。WGSL 的 `!` 是**逻辑**
> 非、只接受 `bool`，整数取反是 `~` —— 于是 `create_shader_module` 直接失败
> （`Operation LogicalNot can't work with [18]`）。这个 shader 在此前一版从未被编译过，
> 因为 `wgsl_compile` 没有收录它。修成了 `~presence`，并把该 shader 补进
> `wgsl_compile` 的免设备门禁。

## 5. 法线归一化的整数实现

### 5.1 为什么不用浮点

`normal / |normal|` 里的 `1/sqrt(x)` 在 `f32` 上是 `rsqrt` 近似 + Newton，各家实现不同；
`f64` 在设备上普遍缺席。一旦用浮点，主机与设备就只能在容差内「大致相等」，
「异常格集为空」这种判据也就无从谈起。所以这里是纯整数：`isqrt`（恢复法，16 次迭代）
+ 展开到 `u²` 的 **截断**级数。

### 5.2 四步

```text
1. 预放大：while S < 1024 { 每分量 ×2 }            ⇒ d = isqrt(S) ≥ 32，|u| ≤ 1/32
2. 分解：  S = a² + b² + c² = d²(1 + u),  u = (S - d²)/d²
3. 级数：  p = ⌊(S - d²)·2¹⁵ / d²⌋ = u/2（Q16）
           1/√(1+u) = 1 - u/2 + 3u²/8 - …
           修正项 3p²/8 取 ⌊3p²/2¹⁷⌋
4. 分量：  nᵢ = ⌊|vᵢ|·2¹⁶ / d⌋ · scale_q15 >> 15，再钳到 ±16384，回填符号
```

**预放大为什么必须**：视线方向是 Q1.15 的 `(1,1,0)` 时 `S = 2`，`u` 是 O(1) 量级，
级数第一项就错到几十 ulp。放大到 `S ≥ 1024` 之后 `d ≥ 32`，`u ≤ 1/32`，
被丢弃的三次项 `u³/16` 在 Q16 上小于 1 个 ulp。

### 5.3 误差界（声明 vs 实测）

| 量 | 声明界 | 实测最坏 | 测量方式 |
| --- | --- | --- | --- |
| 法线单分量 | 6 ulp | **2.296 ulp** | 324 个格点方向全扫（`text/unit/water_shading.rs`） |
| 法线长度 | 12 ulp | **2.569 ulp** | 同上 |
| 菲涅尔项 | 16 ulp | **13.488 ulp** | 全部 65537 个可表示余弦（`cos = 361` 是最坏点） |

独立 Python 模型在同域更宽的一组方向上预测 2.307 / 2.758，与实测同量级；
菲涅尔的全域扫描一开始只按步长 256 采样（257 点，测到 5.288 ulp），**恰好跳过了**
`cos = 361` 这个真实最坏点 —— 现在单元测试扫全部 65537 个余弦，界才真的被验证过。
13.488 对 16 是 84% 的占用：这是链式四次 `>>15` 截断（各至多 1 个自身尺度单位，
折算到最终 Q16 结果合计 < 6 ulp）加末次乘法截断（< 1 ulp）叠加的必然结果，
不是实现缺陷；若要更宽余量，应把末次乘法改成四舍五入而不是放宽声明界。

## 6. 余弦与菲涅尔

余弦是**普通点积**，Q1.15 × Q16.16 = Q31.31，一次算术右移落回 Q16.16，
单分量量级 `2147418112`，不会溢出 `i32`：

```text
cos = clamp(Σ (nᵢ · vᵢ) >> 15, -65536, 65536)
```

由此 `WaterShadingView` 的语义是「**从水面指向观察者**的单位向量」：平水面（法线 `+y`）
从上方看 ⇒ `cos = 1` ⇒ `fresnel = f0`；水下看 ⇒ `cos < 0` ⇒ Schlick 饱和到 1.0。
常量因此叫 `WaterShadingView::UP`（早期叫 `DOWN`，那会把「从上往下看」写成
`cos = -65534`，上游每一次角度断言都跟着错）。

菲涅尔用「半量平方」链避开 `Q16 × Q16` 的 64 位中间值：

```text
g     = 65536 - cos                 （Q16，grazing 程度）
half  = g >> 1                      （half/32768 = g）
sq    = (half·half) >> 15           （sq/32768 = g²）
cubed = (sq·half)   >> 15           （cubed/32768 = g³）
fifth = (cubed·sq)  >> 15           （fifth/32768 = g⁵）
F     = f0 + ((65536 - f0)·fifth >> 15)      ← 恰好回到 Q16
```

每一步的 `>>15` 都把中间量留在 Q15 尺度、却让「除以 32768」的因子恰好被下一次乘法
吸收，最后一次乘法把它清干净 —— 全程只需 `u32` 乘法。
Schlick 在余弦上**单调递减**（掠射是镜子、正视多透明），这一点被单元测试按整域断言。

## 7. 预算与 fail-closed

`WaterShadingPlan::count(cells)` 给出四项闭式代价，`WaterShadingBudget` 逐维 fail-closed：

| 维 | 每格 | 来源 |
| --- | --- | --- |
| cells | 1 | `records().len()` |
| bytes | 72 | 40 B 格记录 + 32 B 输出记录 |
| work | 33 | 5（取层级）+ 16（isqrt）+ 3（梯度项）+ 3（余弦项）+ 5（菲涅尔）+ 1（写记录） |
| dispatches | ⌈cells/64⌉ | 一个 workgroup 64 格 |

预算在建场之前判：超出即 `BudgetExceeded`，**一个字节都不分配**。设备阶段另有
`max_buffer_bytes`（三块缓冲之和）与 `DeviceLimitExceeded`（单块超过 adapter 的
`max_storage_buffer_binding_size`），两者都在第一次 `create_buffer` 之前检查。

拒绝一律具名、一律零写入：`upload` 先把每条记录 `validate` 完、字节攒在局部 `Vec` 里，
全过之后才 `write_buffer` —— 因此一次拒绝不会把上一帧的合法记录打成半新半旧。

## 8. 验证（真实运行）

### 8.1 免设备（22 项）

```bash
cargo test -p prism_world_gpu --features planet_terrain_rhi --offline \
  --test water_shading --test wgsl_compile
  → water_shading: 21 passed / 0 failed
  → wgsl_compile: 10 passed / 0 failed（含本切片新增的 water_shading 门禁）
```

`wgsl_compile` 里那项断言该内核：naga 解析 + 全 capability 校验通过、恰好一个
entry point `water_shading_main`、`workgroup_size = [64, 1, 1]`、绑定恰好
`0 = uniform` / `1 = storage read` / `2 = storage read_write`、且**没有任何浮点标量类型**。
它不需要 GPU，所以是比实卡测试更早的一道闸。

### 8.2 实卡（3 项，Apple M2 / Metal / IntegratedGpu）

```bash
CARGO_TARGET_DIR=/private/tmp/prism-t-water2 cargo test -p prism_world_gpu \
  --features planet_terrain_rhi --offline --test water_shading_gpu
  → 3 passed / 0 failed
```

| 测试 | 判据 | 证明什么 |
| --- | --- | --- |
| `the_shader_is_the_documented_integer_kernel` | entry 名/工作组/三个绑定/无浮点标量 | 内核就是文档写的那一个，且不会因为一行 `f32` 悄悄漂移 |
| `the_device_records_match_the_host_twin_byte_for_byte` | 设备读回 == 主机 `attributes_bytes()` == 孪生 `bytes()`，5 格 | 三者逐**字节**相等，不是「在容差内接近」 |
| `a_repeated_dispatch_is_identical_and_refusals_write_nothing` | 两次分派相等；容量超限、读回过短、零视向、`f0 > 1`、超容量上传各自具名拒绝 | 幂等 + 拒绝零写入 |

场景：两条各 2 格的 reach + 一个 `(4,4)` 的孤立塘，高度 `0,1,1,2,0` mm，`cell_mm = 1000`。
没有 adapter 时三项 `eprintln!` 后干净跳过；有 adapter 但不是硬件时 `assert` 失败
（`context.evidence().is_hardware()`），所以「过」永远意味着真的在 GPU 上跑过。

### 8.3 回归

```text
CARGO_TARGET_DIR=/private/tmp/prism-t-water2 cargo test -p prism_world_gpu \
  --features planet_terrain_rhi --offline
  → 36 个 test target + doctests：passed = 667, failed = 0
```

基线 642 → **+25**（本切片 21 + 3 + 1），既有 target 逐项不变（`wgsl_compile` 由 9 变 10，
新增的一项属于本切片）。

`cargo fmt -p prism_world_gpu -- --check` 退出 0；`cargo clippy -p prism_world_gpu
--features planet_terrain_rhi --all-targets --offline` 对本切片文件零诊断。

## 9. 未完成边界

| 项 | 现状 | 缺口 |
| --- | --- | --- |
| **接入帧** | `water_render_graph` 在 raster 侧画几何，本模块写的是 compute 记录 | 没有 pass 读这些记录去调制水面颜色：下游 shader 还不存在 |
| **多视向 / 逐帧** | 一次 `upload` 一个视向 | 没有「每帧按相机更新 uniform」的驱动；重传是整段 `write_buffer`，不做增量 |
| **法线精度** | 2.3 ulp 单分量 | 若下游要法线做高光（而不是只要菲涅尔），`Q16.16` 的 2 ulp 会变成高光的可见台阶，需要提到 `Q24` 或改用切空间 |
| **梯度域** | 单轴梯度 ≤ 16384（邻格落差 ≤ 8192 mm） | 断崖式步长（> 8 m 一格）会被 `NeighbourDeltaOutOfDomain` 拒绝而不是钳制：这是刻意的 fail-closed，但意味着陡崖水面需要更细的格 |
| **CPU 回退的一致性** | 主机路径与设备路径共享同一份规格 | 没有「同一帧无设备时用主机结果」的接缝：设备缺席就是不画（与 `water_render_graph` 同一条取舍） |
| **多 LOD** | 单分辨率格网 | 沿用 `water_surface` 的单分辨率 lattice（见 `water_surface_geometry_zh.md`） |
| **菲涅尔极化** | 单一标量 `f0` | 没有 s/p 分量、没有金属度，也没有水体吸收：需要的是水体介质模型，不是这个 ABI |

## 10. 多维质量评估

| 维度 | 现状 | 依据 / 取舍 |
| --- | --- | --- |
| 性能 | 满足 | 每格 1 次 invocation、33 单位闭式代价、16 次 `isqrt` 迭代；设备阶段固定容量、零重分配；写入是「一次 `write_buffer` 记录 + 一次 dispatch」 |
| 效果 | 满足 | 实卡逐字节相等 ⇒ 设备算的就是主机算的；菲涅尔全域误差 13.488/16 ulp，法线 2.3/6 ulp，都是可证伪的数值判据而不是「看起来对」 |
| 易用性 | 部分 | 一个 `build` + 一个设备阶段；**缺口**：没有 shader 消费这些记录（§9 第一行），调用方拿到记录还得自己写下游 |
| 易维护性 | 满足 | 单文件 + 一份 WGSL + 一份孪生；三者的差异只有类型宽度（`i32` / `u32` / `i64`），常量一一对应；错误 21 变体各自可定位 |
| 易拓展性 | 部分 | 加一种输出属性（例如曲率、湿润度）是局部改动；**未覆盖**：多视向、多 LOD、介质吸收（§9） |
| 易迭代性 | 满足 | 纯新增：`lib.rs` 加 `pub mod` + `pub use`，`Cargo.toml` 加一个 `[[test]]`，既有测试只加了 `wgsl_compile` 里一项、未改动任何断言 |
| 健壮性 | 满足 | 全部 `Result`；`isqrt` 的 16 步在 `value < 2³¹` 上收敛有界；梯度钳制作为防御层存在；拒绝路径零写入 |
| 安全 | 满足 | `#![forbid(unsafe_code)]` 延续自 crate；字节用显式 `to_bytes`/`read_words`，不解引用缓冲；`u32`/`usize`/`u64` 互转全走 `try_from` |

### 10.1 关键取舍

- **偏向「整数」牺牲「省事」**：自己实现 `isqrt` 与截断级数，换来「设备 == 主机 == 孪生」
  可以逐字节断言。若用 `f32`，同一句断言只能降级成容差比较，而容差一旦引入，
  「异常格集为空」这类判据就再也不能写。
- **偏向「逐格」牺牲「逐顶点」**：着色是面属性；从顶点缓冲反推每格法线要走「找相邻顶点」
  这一步，而 mesh 里本来就有格记录。代价是记录 40 B/格 的带宽。
- **偏向「显式缺席位」牺牲「哨兵值」**：`presence` 四位 + 缺席高度必须为 0，而不是用
  `i32::MIN` 之类的哨兵。收益是岸线的单边差语义是数据的一部分，不是隐式约定。
- **偏向「截断」牺牲「更宽的误差余量」**：级数取到 `u²` 就停（`u³/16` 已小于 1 ulp），
  菲涅尔链全程截断。实测 13.488/16 ulp 有 16% 余量；要更宽就得把末次乘法改成四舍五入，
  那是一次三处同步的语义变更，当前不值得。
- **偏向「拒绝」牺牲「尽力而为」**：超容量、零视向、`f0 > 1`、邻格落差超域、缺席高度非零
  全部具名拒绝，而不是钳制或跳过。一次拒绝不留下半个缓冲。
- **已知未覆盖项**：§9 全表。
