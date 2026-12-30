# 位置层旋转：逐见证即时施加（真 Gauss-Seidel）

## 1. 范围

- 影响 crate：`prism_world_physics_bridge`（不新增依赖）
- 改动文件：`src/sdf/contact_cache.rs`、`src/sdf/orientation.rs`、
  `text/unit/sdf_stack_stability.rs`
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
    applied = 该刚体本轮已获得的旋转（position_rotations 里的当前值）
    current = if applied == 0 { lever } else { rotated(identity, applied) * lever }
    requested = limited_rotation(inertia, current, direction * share, share)
    step = clamp_rotation(applied + requested, max_angle) - applied
    delivered = step.cross(current).dot(direction).clamp(0, share)
    position += direction * (share - delivered)
    if step != 0 { turn_body(刚体, step); position_rotations[idx] += step }
```

三个不变量：

1. **逐见证落地**：`turn_body` 发生在处理下一个见证之前。第 k 个见证处理时，
   刚体的当前姿态已经包含前 k-1 个见证的旋转；`current` 就是由这个姿态反解出的
   力臂（平移同时移动质心与见证，不改力臂；只有旋转改力臂）。
2. **按合向量封顶**：`step = clamp(applied + requested) - applied`，于是
   `Σ step == clamp(Σ requested)`：一个刚体一轮的总转量仍被
   `max_position_angle_rad` 限制，和批量实现一致。这一条是必须的——如果改成
   「每个见证各自钳到 `max_angle`」，四角接触一轮就能转出 4 倍上限；实测塔倾角
   0.8520°（批量 0.5016°，本实现 0.4886°），是最差的一版。钳制合向量既保住了
   上限，又保住了对称流形依赖的抵消。
3. **平移只补余量**：`delivered` 用**当前**力臂测量，所以两个通道之和恰好是
   `share`，不是 1.5 倍（沿用 6304112235 的语义，仍是 position pass 的
   「先问旋转、量出交付、再补平移」）。

### 3.1 力臂是否随姿态刷新（实测对照）

本切片要求「后续见证看到更新后的几何」，所以 `current` 由 `applied` 刷新。
**但是**：窄相位给出的 `penetration`（进而 `depth` 与 `correction_share`）仍是
本 tick 的值，pass 内不会重跑窄相位的更新。于是「刷新力臂 + 陈旧深度」是一个
混合线性化：请求的旋转按当前姿态算，重叠量按更新前的姿态算。

把这两者对齐（即不刷新力臂，旋转请求仍用本 tick 的 lever）实测更好：

| 场景 | 刷新力臂（本实现） | 不刷新力臂（消融） | 批量（基线） |
|---|---|---|---|
| 塔 顶面 (m) | 0.7391 | 0.7417 | 0.7416 |
| 塔 倾角 (°) | 0.4886 | 0.4817 | 0.5016 |
| 塔 漂移 (mm) | 9.72 | 3.32 | 3.13 |
| 塔 末速 (m/s) | 3.03e-3 | 5.22e-5 | 2.39e-3 |
| 金字塔 倾角 (°) | 0.0816 | 0.0816 | 0.0816 |
| 金字塔 漂移 (mm) | 0.033 | 0.055 | 0.022 |
| 金字塔 末速 (m/s) | 2.21e-5 | 7.20e-6 | 3.36e-5 |

消融的实现差别只有一行（`current` 取 `lever` 而不是
`rotated(identity, applied) * lever`）。本实现按切片指定的机制交付（刷新力臂），
消融数字留档，判断权交给下一片：如果后续要的是「收敛更快」，应选消融版；如果
要的是「见证看到更新后的几何」，选当前版。

## 4. 数值口径

- 判定路径仍是整数 SDF 场（`SdfFixedBasis` Q16.16 只做授权态，不参与求解），
  刚体状态 `Vec3` / `Quat` / `Mat3` 是 `f32`，和速度层同一层，不引入第二套数值层。
- 确定性来自：固定的 `self.order` 遍历顺序、无并发、无时钟、无随机、无
  fast-math。新增的 `position_bodies` 线性查找只用于「本轮是否已经转过这个刚体」，
  顺序由 `self.order` 唯一决定。
- 复用的是既有预留缓冲 `position_bodies: Vec<BodyHandle>` /
  `position_rotations: Vec<Vec3>`（各 `2 * max_contacts`），语义从「轮末待施加
  的累加量」变成「本轮已施加的旋转」，**不新增任何预留缓冲**，
  `SdfContactCacheLimits::footprint_bytes` 不变。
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

这是**上界**而不是预测：无穿透的见证、不可动的一侧、已经花掉角度预算的刚体都
不产生写。上界的意义正是「可以在第一次写之前算出来」。

`SdfOrientationConfig::validate` 额外拒绝
`max_position_angle_rad > 0 && max_position_rotations == 0`
（`InvalidSolverConfig { field: "orientation.max_position_rotations" }`）；
`max_position_angle_rad == 0`（纯平移）时 `0` 合法。

## 6. 实测（600 tick，默认配置，锚点通道关闭）

命令：

```
export CARGO_TARGET_DIR=/private/tmp/prism-t-wrot CARGO_PROFILE_DEV_DEBUG=0 \
       CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2
cargo test -p prism_world_physics_bridge --offline
```

| 场景 | 指标 | 基线 6304112235 | 本实现 | 变化 |
|---|---|---|---|---|
| 8 层塔 | 顶面 (m) | 0.7416 | 0.7391 | −0.34% |
| 8 层塔 | 倾角 (°) | 0.5016 | 0.4886 | **−2.6%** |
| 8 层塔 | 漂移 (mm) | 3.1277 | 9.7237 | +211% |
| 8 层塔 | 最大穿透 (m) | 7.361e-3 | 7.361e-3 | 0 |
| 8 层塔 | 末速 (m/s) | 2.390e-3 | 3.027e-3 | +27% |
| 20 盒金字塔 | 顶面 (m) | 0.4473 | 0.4473 | 0 |
| 20 盒金字塔 | 倾角 (°) | 0.0816 | 0.0816 | 0 |
| 20 盒金字塔 | 漂移 (mm) | 0.0222 | 0.0331 | +49% |
| 20 盒金字塔 | 最大穿透 (m) | 2.725e-3 | 2.725e-3 | 0 |
| 20 盒金字塔 | 末速 (m/s) | 3.359e-5 | 2.209e-5 | −34% |
| 单盒静置 | 漂移 (mm) | 0.00000 | 0.00000 | 0 |
| 单盒静置 | 末速 (m/s) | 1.863e-9 | 1.041e-9 | −44% |
| capsule-on-box | 高度 (m) | 0.119000 | 0.119000 | 0 |
| capsule-on-box | 四元数 | (0,0,0,1) | (0,0,0,1) | 0 |

确定性：塔 60 tick 两遍运行的逐 tick 指纹（位置/朝向/线速度/角速度 `to_bits`
+ `work` + `iterations_run` + 两个残余速度位）完全相同，60/60 tick 逐位一致
（`two_runs_are_bit_identical`）。

预算：

- 塔（3 tick 后）`active = 4`，`required = 4 * 2 * 3 = 24`；
  `max_position_rotations = 23` 时 `solve` 返回
  `PositionRotationBudgetExceeded { required: 24, limit: 23 }`，位置/朝向/线速度/
  角速度/冲量指纹逐位不变；恢复默认预算后同一场景重新开始写旋转。
- `max_position_angle_rad > 0 && max_position_rotations == 0` 被 `validate` 拒绝。

逐见证证据：单盒（四见证）单 tick 最大 `position_rotations = 12`，恰为
`4 见证 * 3 轮`；批量实现的同场景上限是「每刚体每轮一次」= 3，因此这个计数就是
结构改变的观测特征。`orientation.enabled == false` 时该计数恒为 0、
`orientation_position_rad` 恒为 0。

## 7. 未达标 / 已知边界

1. **穿透没有改善，而且不可能由本改动改善**：`max_penetration_m` 来自窄相位、
   在 `solve` 之前测得，600 tick 里的最大值出现在第 1 tick，此时所有变体的状态
   完全相同。要让这条指标动，只能改窄相位或逐 tick 的重叠测量。
2. **塔的倾角只改善 2.6%，谈不上「显著」**。倾角本身的量级来自速度层
   （`tilt_attribution_names_both_channels` 显示两半都贡献），位置层能动的只有
   其中一部分。
3. **塔的漂移 3.1 mm → 9.72 mm（3.1x）是退化**。该列在模块文档里已经写明是
   混沌采样：竖直柱对旋转算术的最后一位指数敏感（1 tick 后 7e-12，600 tick 后
   变成毫米量级）。金字塔（非混沌）的漂移 0.022 → 0.033 mm，绝对值仍可忽略。
   既有断言 `drift < 1.6e-2` 与 `worst_mid_run < 3.0e-2` 都未放宽，均通过。
4. **塔的末速 2.39e-3 → 3.03e-3 是退化**（仍远低于 5.0e-3 断言）。这与「收敛更
   快」的预期相反，消融（不刷新力臂）把末速降到 5.22e-5，说明代价来自「刷新
   力臂 + 陈旧深度」这个混合线性化，而不是逐见证施加本身。
5. **同一流形的其它见证没有被同步扣减**：真 Gauss-Seidel 还应在本体移动后更新
   同流形其它见证的残余重叠（那需要按 (body_a, body_b) 分组索引，`O(n)` 扫描
   或新增预留缓冲）。本切片没做，`apply_position_share` 只更新自己那一侧的
   平移与旋转，这是「收敛更快」没有兑现的直接原因。

## 8. API 变更

新增：

- `SdfOrientationConfig::max_position_rotations`（公开字段）
- `SdfOrientationConfig::with_position_rotation_budget(usize)`
- `SDF_ORIENTATION_MAX_POSITION_ROTATIONS`（crate 根与 `sdf` 模块再导出）
- `SdfContactCacheError::PositionRotationBudgetExceeded { required, limit }`
- `SdfContactSolveReport::position_rotations`

删除（内部，未被再导出）：

- `accumulate_rotation(bodies, rotations, body, rotation)` 被
  `apply_position_share(...)` 取代

破坏性变更：

- `SdfOrientationConfig` 新增公开字段：用结构体字面量构造且未写
  `..Default::default()` 的调用方需要补字段（仓内只有 `orientation.rs` 自己这样
  构造，测试一律用 `::ENABLED` / `::DISABLED` + builder）。
- `SdfContactSolveReport` 新增字段（`Default` 构造不受影响）。
- `position_pass` 不再在轮末统一 `clamp_rotation` 后写朝向：逐见证写，且同一
  刚体一轮的总转量仍受 `max_position_angle_rad` 约束（钳制对象从「和」变成
  「合向量的逐步差」，等价）。
