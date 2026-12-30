# 位置层旋转：逐见证即时施加 + 流形内残余扣减（真 Gauss-Seidel）

## 1. 范围

- 影响 crate：`prism_world_physics_bridge`（不新增依赖）
- 改动文件：`src/sdf/contact_cache.rs`、`src/sdf/orientation.rs`、`src/sdf.rs`、
  `src/lib.rs`、`text/unit/sdf_stack_stability.rs`
- 对应版本记录：`docs/version/v0.3.0.md`（追加小节「位置层旋转逐见证即时施加」）
- 不在本切片内：其它 crate、根 `docs/**`、`Cargo.lock`、任何 git 写操作

## 2. 改之前的结构

`SdfContactCache::solve` 的迭代结构是恒定的：

```
wake pass → 预检（contact/anchor/work/orientation 预算）→ 建解算点 + warm start
→ for round in 0..position_rounds {
      for _ in 0..velocity_iterations { velocity_sweep }
      position_pass
  }
→ integrate_orientations（把角速度积分成朝向）
```

其中 `position_pass` 是这样处理「一个见证的一侧」的：

1. 由残余穿透算出 `correction = min(baumgarte * depth * share, budget - applied)`；
2. 按 `inv_mass + rotational_mass` 把 `correction` 拆成该刚体的 `share`；
3. 先求旋转 `limited_rotation(...)`，量出它在该见证处实际交付的法向位移
   `delivered`，再用平移补齐 `share - delivered`；
4. **把旋转按刚体累加进 `position_bodies` / `position_rotations`，轮末一次性
   `clamp_rotation(Σr)` 后 `turn_body`。**

第 4 步是本次要改的地方。它的两个结构性后果：

- 同一刚体的 k 个见证，各自算出的旋转**直接相加**，既不是真 Gauss-Seidel，
  也不是按见证顺序的复合：中间姿态从未存在过，第 2 个见证看到的几何仍是
  本 tick 窄相位的几何。
- `max_position_angle_rad` 钳制的是**向量和**，所以四个角点的旋转会互相抵消，
  一个本应「几乎不转」的对称流形确实几乎不转；但一旦某个见证的
  `limited_rotation` 被位移上限截断，抵消就失效，而失效的量无法归因到任何一个
  见证。

## 3. 改之后的结构

`position_pass` 现在把「一个见证的一侧」的旋转**立刻施加**到刚体上：

```
对每个见证（按 self.order），对每个可动侧（A: direction = -normal，B: +normal）：
    applied  = 该刚体本轮已施加的旋转（position_rotations 里的当前值）
    step     = if applied 内还有角度预算 {
                   clamp_rotation(applied + limited_rotation(inertia, lever,
                                                             direction * share, share),
                                  max_angle) - applied
               } else { 0 }
    delivered = step.cross(lever).dot(direction).clamp(0, share)
    position += direction * (share - delivered)
    if step != 0 { turn_body(刚体, step); position_rotations += 1 }
    position_translations[idx] += direction * (share - delivered)
    position_rotations[idx]    += step
```

**关键点：`lever` 用本 tick 窄相位给的力臂，不随已施加的旋转刷新。**
片切语里的「逐见证即时施加」指的是**求解顺序**——处理第 k 个见证时，刚体的
姿态、以及下一轮迭代看到的几何，已经包含前 k-1 个见证的结果；而不是「每处理
完一个见证就把力臂重算一遍」。§3.1 是这一行的实测依据。

三个不变量：

1. **逐见证落地**：`turn_body` 发生在处理下一个见证之前，下一轮 `position_pass`
   与下一轮 `velocity_sweep` 看到的都是更新后的姿态。
2. **按合向量封顶**：`step = clamp(applied + requested) - applied`，于是
   `Σ step == clamp(Σ requested)`：一个刚体一轮的总转量仍被
   `max_position_angle_rad` 限制，和批量实现一致。这一条是必须的——如果改成
   「每个见证各自钳到 `max_angle`」，四角接触一轮就能转出 4 倍上限；实测塔倾角
   0.8520°（批量 0.5016°，不刷新力臂的最终实现 0.4817°），是最差的一版。
3. **平移只补余量**：`delivered` 用同一个力臂测量，所以两个通道之和恰好是
   `share`，不是 1.5 倍（沿用 6304112235 的语义，仍是 position pass 的
   「先问旋转、量出交付、再补平移」）。

### 3.1 力臂是否随姿态刷新（实测对照，600 tick）

本切片的第一版在 `applied != 0` 时把力臂刷新成 `rotated(identity, applied) * lever`
（「后续见证看到更新后的杠杆」），随后被实测推翻：

| 场景 | 指标 | 刷新力臂（第一版 9791bf4e26） | 不刷新力臂（本版） |
|---|---|---|---|
| 8 层塔 | 最大倾角 (°) | 0.4886 | **0.4817** |
| 8 层塔 | 第 600 tick 倾角 (°) | **0.0280** | 0.4817 |
| 8 层塔 | 漂移 (mm) | 9.7237 | **3.3205** |
| 8 层塔 | 最大穿透 (m) | 7.361e-3 | 7.361e-3 |
| 8 层塔 | 末速 (m/s) | 3.027e-3 | **5.220e-5** |
| 8 层塔 | 倾角 < 0.5° 的收敛 tick | 595（来回穿越） | **559** |
| 20 盒金字塔 | 倾角 (°) | 0.0816 | 0.0816 |
| 20 盒金字塔 | 漂移 (mm) | **0.0331** | 0.0551 |
| 20 盒金字塔 | 末速 (m/s) | 2.209e-5 | **7.196e-6** |

「收敛 tick」定义为**最后一个**倾角 ≥ 0.5° 的 tick（此后不再越过）：刷新力臂
那版在 100/500/600 tick 的倾角是 0.7891 / 0.0862 / 0.0280，是振荡收敛；不刷新
那版是 0.1607 / 0.5436 / 0.4817，稳定在一个 0.48° 的静态倾斜上。

结论（诚实记录两边）：不刷新力臂在**漂移（2.9x）、末速（58x）、峰值倾角、
金字塔漂移**上更好，因此成为默认；刷新力臂唯一更好的是**第 600 tick 的静态
倾角**（0.0280° vs 0.4817°），代价是 2.9 倍漂移和 58 倍末速——塔靠「一直在动」
换来最后一刻更直，不是可接受的口径。

### 3.2 流形内残余扣减（Gauss-Seidel 缺的那一半）

§3 让**同一个见证**的两侧按顺序落地，但**同一流形的其它见证**仍在用本 tick 的
陈旧重叠：本体为见证 1 移动之后，见证 2 至 4 的分离量已经变了，批量实现靠
`correction_share = 1/k` 把这个效应「假设」成平均分摊。真正的 G-S 应该把它
**量出来**。`manifold_residual_decay` 打开时：

1. 分组索引：`assign_correction_shares` 把解算点按 `(body_order(body_a),
   body_order(body_b))` 排序，写进两个**持久预留**缓冲
   `manifold_points: Vec<u32>`（`max_contacts`）与
   `manifold_ranges: Vec<ManifoldRange>`（`max_contacts`，`{start, len}`），
   每个点记下自己的 `manifold: u32`。一个见证只碰自己那一组，不扫全表。
2. 基线冻结：pass 开始时 (`pass_stamp` 换代) 每个见证记
   `baseline_penetration = (penetration - applied_correction).max(0)`。
3. 同步扣减：一侧的平移/旋转落地后，`apply_manifold_closure` 用本轮**累计**
   位移重算整组：

   ```
   r              = 刚体本轮累计平移
   ω              = 刚体本轮累计旋转
   approach       = (r_a + ω_a × r_a_lever) - (r_b + ω_b × r_b_lever)
   closed         = approach · (-normal)              // 该见证实际闭合的法向重叠
   residualᵢ      = (baselineᵢ - closedᵢ).clamp(0, baselineᵢ)
   ```

   每条不变量都对得上要求：

   - **从基线重算、绝不累减**：同一个位移永远给出同一个残差，走两遍等于走一遍，
     已扣掉的不会被扣第二次。
   - **不会出现负残差**：`residual` 下钳 0。
   - **也不会被算大**：上钳 `baseline`——一次把见证推进表面的修正不许让本 pass
     要求比它一开始的重叠更多的位移（第一版没上钳，塔末速冲到 1.050e-2，
     越过 5.0e-3 断言；上钳后回到 1.648e-3）。
   - **单见证流形原样返回**（`range.len <= 1`），它的 `applied_correction`
     记账本来就精确，保持逐位不变。
4. `correction_share` 仍为 `1/k`。实测把它改成 `1.0`（让扣减独自承担分摊）会让
   塔穿透从 7.032e-3 退到 7.884e-3、单盒抬高 40 µm，因此保留 `1/k`，把「分摊」
   与「扣减」两个机制都留在里面（两者叠加略偏保守，见 §7）。

**默认关闭**（`manifold_residual_decay: false`）：它让塔更直（0.4817° → 0.2572°）
也更浅（7.361e-3 → 7.032e-3），但把金字塔倾角从 0.0816° 抬到 0.5595°（6.9x）、
漂移从 0.0551 mm 抬到 0.7095 mm（12.9x），并把静止单盒的漂移从 0.00000 变成
0.00001 mm。一个让既有场景退 7 倍的机制不能当默认值，所以它作为可开关维度交付，
数字见 §6。

### 3.3 楔形力偶（`manifold_wedge_correction`，默认开启）

**要消的是默认路径的静态倾角**：8 盒塔峰值 0.4817°、末态 0.4817°，而金字塔
0.0816°、单盒 0°。先定位它是哪来的，而不是先调参。

**定位（倾斜起步实验）**：把单盒以 0.5° 起步，它会衰减到**恰好** 0.2712° 并从此
不动（tick 10 到 600 逐位不变）；1.0° 起步停在 0.0713°；两盒 1.0° 起步停在
0.1520°。0.2 m 半宽在 0.2712° 下的角差是 `0.2 * sin(0.2712°) = 0.947 mm`，
恰等于 `penetration_slop_m = 1.0 mm`。即：**逐见证的 slop 死区把薄于 slop 的楔形
整块藏起来了**——每个见证都被同量 `slop` 扣掉，角差永远进不了 `depth`。

塔的逐体倾角链是 `[0.07, 0.21, 0.31, 0.34, 0.39, 0.42, 0.44, 0.48]°`，每一层界面
只藏 `~0.05°`（角差 `~0.17 mm`），远在死区以内，于是**每一层的倾斜都被藏住，
逐层累加成 0.48°**，没有任何一层能把它拉回来。旁证：slop 扫描不单调
（0.0002 → 末态 0.2533°、0.0005 → 0.3733°、0.001 → 0.4817°、0.002 → 0.1251°、
0.004 → 0.9724°，漂移 2.2–7.9 mm 乱跳），Baumgarte 参数扫描（0.1 / 0.4 / 0.8）
也没有系统性收益——它不是某个参数的偏置，而是死区加上逐层累加。

**被否掉的做法：改提升量的参考值**。把每见证的 `depth` 参考从 `slop` 换成
流形内最浅见证或均值，塔确实更直（0.4817° → 0.2094°），但金字塔倾角从
0.0816° 退到 0.5771°、`position_rotations` 从 6 672 涨到 256 554；换均值更差
（塔 0.6486°、末速 1.78e-2 越过 5.0e-3 断言）。原因是 `depth` 承担的是**抗重力
的提升**：金字塔的平坦/局部贴面一旦丢掉平均提升就开始抖。因此本版**不动提升量**。

**做法：一个纯力偶**。位置通道的每见证提升保持 `depth = (residual - slop).max(0)`
逐位不变（这是金字塔与单盒不动的根本原因），另外对每个流形算一个只产生旋转、
不产生位移的力偶：

1. `freeze_manifold_means` 在一次读数里同时冻结 `baseline_penetration`（与扫描
   自身序言同一公式）与流形均值，因此扫描的序言事后成为空操作，力偶不会追自己。
2. **死区闸门**：流形内 `deepest - shallowest > slop` 时整块跳过。死区内的见证
   都被同量 `slop` 扣过，因此剩下的角差恰好是扫描没动的部分；死区外则是扫描正在
   收的重叠，力偶再动就是重复修正（漏这个闸门时金字塔倾角 0.0816° → 3.99°）。
3. 楔形量 `wedge = baseline - mean`，力矩 `Σ (r × n) * wedge`，力臂
   `Σ |r × n|²`，按可动性分摊 `delta = ±gain * inv_side / (inv_a + inv_b) * moment / lever`
   （最小二乘口径，不是 `I⁻¹`；用 `I⁻¹` 时杠杆大 5–10 倍，塔直接翻倒到 179.87°）。
4. **刚体层 Jacobi**：`wedge_bodies` / `wedge_rotations` 先把所有流形的 `delta`
   按刚体累加（同一刚体求和、非有限值与零跳过），最后一次 `turn_body_by` 施加，
   因此结果与流形访问顺序无关（每流形各转一次的版本会被接触数放大：金字塔倾角
   0.3084°、`position_rotations` 102 919）。
5. `turn_body_by` 只做 `apply_position_share` 的旋转半边：`clamp_rotation` 上钳、
   `turn_body`、记账 `position_rotations` / `orientation_position_rad`，**不改位移**。

**增益扫描**（`MANIFOLD_WEDGE_GAIN`，600 tick，塔 / 金字塔：峰值倾角 / 漂移）：

| gain | 塔 | 金字塔 |
| --- | --- | --- |
| 关闭 | 0.4817° / 3.3205 mm | 0.0816° / 0.0551 mm |
| 0.5 | 0.1758° / 3.4141 mm | 0.3084° / 5.4297 mm |
| 0.25 | 0.2017° / 4.1619 mm | 0.0000° / 0.1023 mm |
| **0.1** | **0.0396° / 0.9374 mm** | **0.0000° / 0.0757 mm** |
| 0.05 | 0.1251° / 1.4327 mm | 0.0000° / 0.0947 mm |
| 0.03 | 0.1631° / 2.5426 mm | 0.0000° / 0.0910 mm |

金字塔随增益减小单调变好（增益是「每轮消掉楔形的几分之一」，太大就冲过头）；
塔是混沌采样（模块文档已写明竖直柱对最后一位指数敏感），0.05 / 0.03 反而变差。
取 `0.1`：它是塔与金字塔**同时**优于基线的唯一采样点（塔倾角 ÷12.2、漂移 ÷3.5）。

**默认开启**（`manifold_wedge_correction: true`）：要修的正是默认路径的倾角，
关掉发货等于没修。实测（600 tick，锚点关闭）：

| 场景 | 峰值倾角 | 漂移 | top y | 末速 | `position_rotations` |
| --- | --- | --- | --- | --- | --- |
| 塔 关闭 | 0.4817° | 3.3205 mm | 0.741732 m | 5.220e-5 | 87 222 |
| 塔 开启 | **0.0396°** | **0.9374 mm** | 0.744989 m | 1.664e-4 | 24 162 |
| 金字塔 关闭 | 0.0816° | 0.0551 mm | 0.447283 m | 7.196e-6 | 6 672 |
| 金字塔 开启 | **0.0000°** | 0.0757 mm | 0.447282 m | 3.624e-4 | 49 377 |

金字塔穿透与基线逐位相同（2.7255e-3，因为提升量没动），单盒 / 两盒场景力偶
恒为零（平贴面无楔形，`position_rotations = 0`），确定性 120/120 逐位一致。

**与锚点通道的交互**：两个通道同时开启时，力偶让姿态活得久、接触重挂更频繁，
锚点复用率从 89.45% 降到 74.4%，倾角 0.5454°（力偶单独 0.0396°、基线 0.4817°）。
锚点通道是 opt-in，默认路径不受影响；这条交互由
`wedge_couple_keeps_the_anchor_channel_legal` 与
`enabled_anchor_channel_reuses_most_witnesses` 成对覆盖。

## 4. 数值口径

- 判定路径仍是整数 SDF 场（`SdfFixedBasis` Q16.16 只做授权态，不参与求解），
  刚体状态 `Vec3` / `Quat` / `Mat3` 是 `f32`，和速度层同一层，不引入第二套数值层。
- 确定性来自：固定的 `self.order` 遍历顺序、无并发、无时钟、无随机、无
  fast-math。新增的 `position_bodies` 线性查找只用于「本轮是否已经转过这个刚体」，
  顺序由 `self.order` 唯一决定。
- 复用既有预留缓冲 `position_bodies: Vec<BodyHandle>` /
  `position_rotations: Vec<Vec3>`（各 `2 * max_contacts`），语义从「轮末待施加
  的累加量」变成「本轮已施加的旋转」。
- 流形通道新增两个预留缓冲：`position_translations: Vec<Vec3>`
  （`2 * max_contacts`，本轮累计平移，扣减要用它算见证位移）与
  `manifold_points: Vec<u32>` / `manifold_ranges: Vec<ManifoldRange>`
  （各 `max_contacts`，分组索引）。三者都在 `SdfContactCache::new` 里
  `try_reserve_exact`，失败映射为 `AllocationFailed`，运行期不分配。
- `SdfContactCacheLimits::footprint_bytes` 因此被补全：**每个 2N 缓冲都被计价**
  （两个 `BodyHandle` 缓冲、两个 `Vec3` 缓冲——之前只计了一个 `BodyHandle` 与一个
  `Vec3`，属于既有低估），另加 `ManifoldRange` 与 `u32` 各 `max_contacts`。
  内存预算因此比上一版更保守，测试
  `memory_budget_refuses_one_byte_less_than_the_footprint` 仍按函数本身取值，未改口径。
- `inertia_a` / `inertia_b` 仍取建解算点时的世界系逆惯量；只有力臂随姿态刷新。
  一个惯量椭球非球形的刚体，若连逆惯量一起刷新，步骤会依赖见证访问顺序，而角度
  上限已经限定了这个近似能造成的代价。这是本通道明确记录的口径。

## 5. 预算（fail-closed）

逐见证施加把位置层旋转从「每个刚体每轮一次写」变成「每个见证侧每轮一次写」，
所以新增了一个标量上限：

- `SdfOrientationConfig::max_position_rotations: usize`（默认
  `SDF_ORIENTATION_MAX_POSITION_ROTATIONS = 1_048_576`）
- `SdfContactCacheError::PositionRotationBudgetExceeded { required, limit }`
- `SdfContactSolveReport::position_rotations: usize`（本 tick 实际写次数）

预检发生在 `solve` 里、`wake_pass` 之前（和 `planned_work`、`max_anchors` 同一
位置），因此拒绝对世界是零写入：

```
required = active * 2 * position_rounds        // active = 本 tick matched 记录数
```

楔形力偶（§3.3）额外把面（流形）两侧各转一次，因此在它开启时上界翻倍：

```
required = active * 2 * position_rounds * 2    // 每个流形至多 1 个、每轮 1 次
```

与逐见证通道的区别在于力偶是**刚体层 Jacobi**：同一刚体被多个流形命中时只记
一次写，所以 `* 2` 仍是上界而不是预测（实测塔的 `position_rotations` 反而从
87 222 降到 24 162）。

这是**上界**而不是预测：无穿透的见证、不可动的一侧、已经花掉角度预算的刚体都
不产生写。上界的意义正是「可以在第一次写之前算出来」。

`SdfOrientationConfig::validate` 额外拒绝
`max_position_angle_rad > 0 && max_position_rotations == 0`
（`InvalidSolverConfig { field: "orientation.max_position_rotations" }`）；
`max_position_angle_rad == 0`（纯平移）时 `0` 合法。

流形内残余扣减是第二个新维度，同样 fail-closed：

- `SdfContactSolverConfig::max_manifold_corrections: u64`（默认
  `SDF_MANIFOLD_MAX_CORRECTIONS = 4_194_304`）
- `SdfContactSolverConfig::manifold_residual_decay: bool`（默认 `false`）
- `SdfContactCacheError::ManifoldCorrectionBudgetExceeded { required, limit }`
- `SdfContactSolveReport::manifold_corrections: u64`（本 tick 实际重算了多少个残差）

预检同样在 `solve` 里、`wake_pass` 之前：

```
required = active * MAX_MANIFOLD_POINTS * MAX_MANIFOLD_POINTS * position_rounds
           // 通道关闭时为 0
```

`k` 个见证、每个修正重写 `k` 条残差、`k <= MAX_MANIFOLD_POINTS = 4`，所以这是
上一界而不是预测。`validate` 拒绝
`manifold_residual_decay && max_manifold_corrections == 0`
（`InvalidSolverConfig { field: "max_manifold_corrections" }`）；通道关闭时 `0`
合法。

## 6. 实测（600 tick，锚点通道关闭）

> 本节的塔 / 金字塔数字是**楔形力偶关闭**那版的口径（`manifold_wedge_correction`
> 尚未交付时的基线），保留它是为了对照 §3.3 的增益扫描。当前默认路径的数字在
> §3.3 的表里：塔 0.0396° / 0.9374 mm，金字塔 0.0000° / 0.0757 mm。

命令：

```
export CARGO_TARGET_DIR=/private/tmp/prism-t-wrot CARGO_PROFILE_DEV_DEBUG=0 \
       CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2
cargo test -p prism_world_physics_bridge --offline
```

四组场景、六列指标，「通道开启」= `with_manifold_decay(true)`：

| 场景 | 指标 | 基线 6304112235 | 9791bf4e26 刷新力臂 | **本版默认** | 通道开启 |
|---|---|---|---|---|---|
| 8 层塔 | 顶面 (m) | 0.7416 | 0.7391 | 0.7417 | 0.7415 |
| 8 层塔 | 最大倾角 (°) | 0.5016 | 0.4886 | **0.4817** | **0.2572** |
| 8 层塔 | 第 600 tick 倾角 (°) | — | **0.0280** | 0.4817 | 0.2264 |
| 8 层塔 | 漂移 (mm) | 3.1277 | 9.7237 | 3.3205 | 4.3718 |
| 8 层塔 | 最大穿透 (m) | 7.361e-3 | 7.361e-3 | 7.361e-3 | **7.032e-3** |
| 8 层塔 | 末速 (m/s) | 2.390e-3 | 3.027e-3 | **5.220e-5** | 1.648e-3 |
| 8 层塔 | `position_rotations` | — | 95 790 | 87 222 | 81 885 |
| 8 层塔 | 倾角 < 0.5° 收敛 tick | — | 595 | **559** | 88 |
| 20 盒金字塔 | 顶面 (m) | 0.4473 | 0.4473 | 0.4473 | 0.4474 |
| 20 盒金字塔 | 最大倾角 (°) | 0.0816 | 0.0816 | **0.0816** | 0.5595 |
| 20 盒金字塔 | 漂移 (mm) | 0.0222 | 0.0331 | 0.0551 | 0.7095 |
| 20 盒金字塔 | 最大穿透 (m) | 2.725e-3 | 2.725e-3 | 2.725e-3 | 2.725e-3 |
| 20 盒金字塔 | 末速 (m/s) | 3.359e-5 | 2.209e-5 | **7.196e-6** | 2.902e-5 |
| 20 盒金字塔 | `position_rotations` | — | 7 932 | 6 672 | 9 958 |
| 单盒静置 | 漂移 (mm) | 0.00000 | 0.00000 | **0.00000** | 0.00001 |
| 单盒静置 | 高度 y (m) | 0.048680 | 0.048680 | **0.048680** | 0.048656 |
| 单盒静置 | 末速 (m/s) | 1.863e-9 | 5.960e-9 | 2.104e-8 | 1.335e-7 |
| 单盒静置 | `position_rotations` | — | 36 | 36 | 36 |
| capsule-on-box | 高度 (m) | 0.119000 | 0.119000 | **0.119000** | 0.119000 |
| capsule-on-box | 四元数 | (0,0,0,1) | (0,0,0,1) | **(0,0,0,1)** | (0,0,0,1) |
| capsule-on-box | 倾角 / 滑移 / 自旋 | 0 / 0 / 0 | 0 / 0 / 0 | **0 / 0 / 0** | 0 / 0 / 0 |
| 确定性（60 tick 两遍） | 逐 tick 指纹一致数 | 60/60 | 60/60 | **60/60** | 60/60 |

塔的倾角采样（tick 100/200/300/400/500/600）：

- 刷新力臂：0.7891 / 0.9354 / 0.9700 / … / 0.0862 / 0.0280 —— 振荡
- 本版默认：0.1607 / 0.1998 / 0.3077 / 0.6296 / 0.5436 / 0.4817 —— 静态倾斜
- 通道开启：0.1170 / 0.0928 / 0.3077 / 0.2131 / 0.2264 / 0.2572

capsule 的 `position_rotations` 读不到（`ShapeScene` 不暴露 solve report），
这里只断言姿态与位置不变，计数不参与比较。

### 6.1 预算证据（两条新维度都 fail-closed）

- 位置层旋转：塔 3 tick 后 `active = 4`，`required = 4 * 2 * 3 = 24`；
  `max_position_rotations = 23` 时 `solve` 返回
  `PositionRotationBudgetExceeded { required: 24, limit: 23 }`，位置/朝向/线速度/
  角速度/冲量指纹逐位不变（`position_rotation_budget_rejects_before_any_write`）。
- 流形扣减：同一场景 `active = 4`，
  `required = 4 * 4 * 4 * 3 = 192`；`max_manifold_corrections = 191` 时返回
  `ManifoldCorrectionBudgetExceeded { required: 192, limit: 191 }`，五组指纹
  逐位不变；恢复默认预算后同一场景重新开始扣减
  （`manifold_budget_refuses_one_less_than_the_plan`）。
- `manifold_residual_decay && max_manifold_corrections == 0` 被 `validate` 拒绝；
  通道关闭时 `0` 合法（`manifold_budget_rejects_a_zero_cap`）。
- 通道关闭时 `manifold_corrections` 恒为 0，且与默认配置逐位一致
  （`manifold_decay_ships_disabled_and_counts_nothing`）；开启后指纹必须变化
  （`enabled_manifold_channel_closes_what_it_subtracts`）。

### 6.2 逐见证证据

单盒（四见证）单 tick 最大 `position_rotations = 12`，恰为 `4 见证 * 3 轮`；
批量实现的同场景上限是「每刚体每轮一次」= 3，因此这个计数就是结构改变的观测
特征（`the_position_pass_writes_once_per_witness`）。`orientation.enabled == false`
时该计数恒为 0、`orientation_position_rad` 恒为 0。

## 7. 未达标 / 已知边界

1. **穿透这次真的动了，但只动了 4.5%**。`max_penetration_m` 来自窄相位、在
   `solve` 之前测得，所以它反映的是**上一 tick 留下的姿态**：第 1 tick 的
   7.361e-3 在所有变体里逐位相同，通道开启后跑完整 600 tick 的最大值降到
   7.032e-3，是因为峰值出现在沉降段的某个 tick，而不是第 1 tick。金字塔
   （2.725e-3）与单盒（1.000e-3）没有变化。要让这条指标真正动，只能改窄相位。
2. **默认配置下塔的漂移仍是 3.32 mm vs 基线 3.13 mm**（+6%）。这一列在模块文档
   里已写明是混沌采样：竖直柱对旋转算术的最后一位指数敏感。刷新力臂那版是
   9.72 mm，本版把它收回到 3.32 mm。既有断言 `drift < 1.6e-2` 与
   `worst_mid_run < 3.0e-2` 未放宽。
3. ~~**默认配置下塔的静态倾角停在 0.48°**~~：已由 §3.3 的楔形力偶关掉（默认
   0.4817° → 0.0396°，漂移同时从 3.3205 mm 降到 0.9374 mm）。它的代价是位置层
   旋转从 87 222 次降到 24 162 次（力偶一次刚体只转一次），以及 `position_rotations`
   的预算上限翻倍（§5）。
4. **流形扣减与 `1/k` 分摊叠加后偏保守**：两者都在压同一个重叠，所以开启通道后
   塔的漂移升到 4.37 mm、金字塔倾角升到 0.5595°。要消掉这个双重保守，需要把
   `correction_share` 在通道开启时改成 1.0，实测那样塔穿透会退回 7.884e-3、
   单盒抬高 40 µm——两害相权保留现状。
5. **只做了同流形（同一 `(body_a, body_b)` 对）的扣减**，跨流形（一个刚体同时
   与多个刚体接触）的残余没有互相扣减；那需要按刚体分组的第二层索引。

## 8. API 变更

新增：

- `SdfOrientationConfig::max_position_rotations`、`with_position_rotation_budget(usize)`
- `SDF_ORIENTATION_MAX_POSITION_ROTATIONS`、`SDF_MANIFOLD_MAX_CORRECTIONS`
  （crate 根与 `sdf` 模块再导出）
- `SdfContactCacheError::PositionRotationBudgetExceeded { required, limit }`
- `SdfContactCacheError::ManifoldCorrectionBudgetExceeded { required, limit }`
- `SdfContactSolveReport::position_rotations`、`SdfContactSolveReport::manifold_corrections`
- `SdfContactSolverConfig::manifold_residual_decay: bool`（默认 `false`）
- `SdfContactSolverConfig::max_manifold_corrections: u64`
  （默认 `SDF_MANIFOLD_MAX_CORRECTIONS`）
- `SdfContactSolverConfig::with_manifold_decay(bool)`、`with_manifold_budget(u64)`
- `SdfContactSolverConfig::manifold_wedge_correction: bool`（默认 `true`，见 §3.3）、
  `with_manifold_wedge_correction(bool)`
- `SdfContactSolveReport::manifold_wedge_witnesses`

删除（内部，未被再导出）：

- `accumulate_rotation(bodies, rotations, body, rotation)` 被
  `apply_position_share(...)` 取代
- `assign_correction_shares` 里每次 solve 现分配的 `Vec<((u32,u32),(u32,u32),usize)>`
  被两个持久预留缓冲取代（少一次分配）

破坏性变更：

- `SdfOrientationConfig` 与 `SdfContactSolverConfig` 各新增公开字段：用结构体
  字面量构造且未写 `..Default::default()` 的调用方需要补字段（仓内只有
  `orientation.rs` / `contact_cache.rs` 自己这样构造，测试一律用 `::ENABLED` /
  `::DISABLED` / `Default` + builder）。
- `SdfContactSolveReport` 新增字段（`Default` 构造不受影响）。
- `position_pass` 不再在轮末统一 `clamp_rotation` 后写朝向：逐见证写，且同一
  刚体一轮的总转量仍受 `max_position_angle_rad` 约束（钳制对象从「和」变成
  「合向量的逐步差」，等价）。
- `SdfContactCacheLimits::footprint_bytes` 变大（补全了 2N 缓冲的计价）：同样的
  `max_contacts` 现在报更多字节，`max_memory_bytes` 紧贴边界的调用方可能被
  `MemoryBudgetExceeded` 拒绝。
