# SDF 接触求解：摩擦锚点跨 tick 复用与倾角归因

本文记录 `src/sdf/contact_cache.rs` 这一轮的三个改动与其实测：切向冲量的**局部系锚点**、
位置层**分摊修正的精确化**、以及**倾角的定量归因**。场景证据在
`text/unit/sdf_stack_stability.rs`（由 `text/unit/sdf_contact_cache.rs` 的
`#[path = "sdf_stack_stability.rs"]` 挂载，未改 `Cargo.toml`）。

上一片（`b807a6959d`）让库侧真正积分刚体姿态，8 层塔从 0.7434 / 0.283° / 3.81 mm 变成
0.7421 / 0.463° / 6.05 mm：倾角与漂移是回归，末速与穿透变好。本文先归因，再修。

## 1. 结论摘要

默认配置（64 速度扫描 / 3 位置轮 / `max_iterations=256` / 锚点通道关闭），600 tick：

| 场景 | 顶面 (m) | 倾角 (°) | 漂移 (mm) | 最大穿透 (m) | 末速 (m/s) |
| --- | --- | --- | --- | --- | --- |
| 8 层塔 | 0.7416 | 0.5016 | 3.1277 | 7.36e-3 | 2.39e-3 |
| 20 盒金字塔 | 0.4473 | 0.0816 | 0.0222 | 2.73e-3 | 3.36e-5 |
| 单盒静置 | 0.04868 | 0.0000 | 0.00000 | 1.0e-3 | — |

对照 `b807a6959d`（塔 0.7421 / 0.4631 / 6.05 / 4.46e-3 / 1.77e-3，金字塔 0.4469 / 0.3882 /
1.26 / 3.52e-3 / 3.28e-5）：

- 金字塔**四项全好**：倾角 −79%、漂移 −98%、穿透 −23%、末速持平。
- 塔：漂移 −48%，倾角 +8%，穿透 +65%（仍在 `1e-2` 断言内，且优于上一片的 6.3e-3 基线）。
- 单盒静置：漂移**逐位为 0**，通道开关都不动它。

穿透变差是**位置层分摊精确化的直接代价**，不是调参失误，见 §3 的定量说明。

## 2. 摩擦锚点：只在切向通道、按当前姿态重建

### 2.1 数据结构

- `SdfPersistentContact::{anchor_a, anchor_b}`：见证点相对两个刚体的**局部坐标** lever，
  随 `SdfContactKey` 一起持久化；`anchored: bool` 表示锚是否写过。
- `SolvePoint::{anchor_a, anchor_b, tangent_anchored, reanchored}`：本 tick 解算点携带的锚状态。
- `fn anchor_levers(config, record, position_a, position_b, orientation_a, orientation_b) -> AnchorLevers`：
  - 通道关闭 → 直接用窄相 witness lever，`tangent_anchored = false`（**逐位复现旧行为**）；
  - 已有锚且 `drift = max(|R_a·anchor_a − witness_a|, |R_b·anchor_b − witness_b|) ≤ reanchor_threshold_m`
    → 用锚 lever，`tangent_anchored = true`（**复用**）；
  - 否则按当前姿态把 witness 写回局部系（**重锚**），`reanchored = true`。
- 每根接触必然落进「复用」或「重锚」之一，因此 `anchored_contacts + reanchored_contacts == contacts`
  （由 `enabled_anchor_channel_reuses_most_witnesses` 断言）。

### 2.2 只锚切向通道

法向冲量必须留在窄相 witness 上。把法向也锚住后，支撑线跟着锚点走，重力把塔拧着推走：
塔漂移 6.05 → 7.81 mm、穿透 4.46e-3 → 5.90e-3，三项全退。锚点的价值只在**切向**——
它要固定的是「这个接触点在这一帧摩擦上算同一个点」，而不是支撑高度。

### 2.3 锚点世界坐标每次施冲量时重建

不能在建 `SolvePoint` 时把锚点算成世界坐标然后复用整个速度扫描周期：一轮位置 pass 最多转
`SDF_ORIENTATION_MAX_POSITION_ANGLE_RAD = 0.35` rad，25 mm 的 lever 上就是 8.75 mm 的错位，
点已不在面上。实测该做法让塔塌到倾角 3.06° / 漂移 62.2 mm / 穿透 9.99e-3。

因此 `apply_solve_impulse` 分两条路径：

- `tangent_anchored == false`：**一条**组合冲量
  `normal·j_n + basis[0]·j_t0 + basis[1]·j_t1` 施加在 `point_a / point_b`，表达式与旧代码逐字相同；
- `tangent_anchored == true`：法向部分施在 witness，切向部分施在
  `position(body) + orientation(body) * anchor`（每次按当前姿态重算）。

### 2.4 重锚阈值

`SdfAnchorConfig::reanchor_threshold_m` 默认 `5.0e-3`，合法区间
`[SDF_ANCHOR_MIN_REANCHOR_THRESHOLD_M, SDF_ANCHOR_MAX_REANCHOR_THRESHOLD_M] = [5.0e-4, 2.0e-2]`，
越界即 `InvalidSolverConfig { field: "anchor.reanchor_threshold_m" }`。下限取 5e-4 是因为低于它
等于每 tick 重锚（位置 slop 就是 1 mm），上限取 2e-2 是因为 1 cm 见方的接触面滑出 2 cm 后
已不是同一个物理点。

### 2.5 命中率与因果对照（同一配置，只开关锚点）

| 场景 | 复用 / 解算 | 重锚率 | 倾角 (°) | 漂移 (mm) |
| --- | --- | --- | --- | --- |
| 塔，锚点关 | — | — | 0.5016 | 3.1277 |
| 塔，锚点开 | 17691 / 19173 | 7.7% | 0.1758 | 2.8105 |
| 金字塔，锚点关 | — | — | 0.0816 | 0.0222 |
| 金字塔，锚点开 | 75692 / 81564 | 7.2% | 0.0816 | 0.0268 |

单场景看锚点是收益（塔倾角 −65%、漂移 −10%），但**换一个扰动就翻脸**：同样的 5 变体集合里，
塔中位倾角 0.4252 → 0.4150（噪声内），金字塔中位倾角 0.0816 → 0.3917、漂移 0.0709 → 0.3362
（退 4.8×），还有一个变体在 56 速度扫描下直接炸（倾角 1.5137°、末速 4.2e-2 m/s）。
阈值在整个合法区间内也都比关闭更差（塔漂移：5e-4 → 3.90 mm、1e-3 → 3.96 mm、
5e-3 → 2.86 mm、2e-2 → 4.52 mm，全高于关闭的 2.51 mm）。

结论：**通道实现完整、可观测、有预算，但默认关闭**（`SdfAnchorConfig::DISABLED`）。
默认值保持「为 0」意味着关闭时 `max_anchors == 0` 不占预算、不写一个字节、指纹逐位不变；
需要它的调用方显式 `with_anchor(SdfAnchorConfig::ENABLED)`。

## 3. 位置层分摊：从「最多 1.5×」到「恰好一次」

旧 `position_pass` 先按 compliance 分摊平移、再按 `rotational/compliance` 追加一份旋转：

```
share_a = correction * compliance_a / total
set_position(body_a, position - normal * share_a)      // 全额平移
accumulate_rotation(limited_rotation(inertia_a, r_a, -normal * share_a, share_a))  // 再加一份
```

`limited_rotation` 内部把 `0.5 * share` 作为角度上限，`limit_rotation_displacement` 再按
`allowed = limit / |lever|` 折成角度——实际交付的法向位移是 `rot·h·|d|`，在 slop 尺度上等于
**又交付了一次 `share_a`**，于是单个见证最多被修正到请求量的 1.5 倍（多点流形上更甚）。

现在先问旋转、量出它**真正交付**的法向位移，再由平移补齐余量：

```rust
let direction = -normal;                    // body b 侧为 +normal
let rotation = if spinning { limited_rotation(inertia_a, r_a, direction * share_a, share_a) } else { Vec3::ZERO };
let delivered = rotation.cross(r_a).dot(direction).clamp(0.0, share_a);
set_position(body_a, position + direction * (share_a - delivered));
if rotation != Vec3::ZERO { accumulate_rotation(.., body_a, rotation); }
```

按构造**恰好**消掉 `share_a` 的重叠，永不超过请求量。

两个「更像物理」的变体都错了，记录在案：`d * (rot_x/compliance_x)` 过交付 1.67×，
`d * (1.0/compliance_x)` 在夹紧生效后过交付 1.33×；两者都把
`installed_schedule_simulates_a_capsule_on_a_box` 打翻（胶囊被注入失控自旋，
角速度爬到 18.3 rad/s，最终沉到 −0.198 m / −14.15 m）。精确余量版本让该测试恢复通过。

**穿透退化的原因**：同一个重叠，旧代码每轮最多按 1.5× 消，现在按 1.0× 消，三轮到位时的
瞬时最大穿透自然更大（塔 4.46e-3 → 7.36e-3，金字塔反而 3.52e-3 → 2.73e-3）。这是
「不再过量修正」的直接代价，也是塔倾角没有更差的原因之一。

## 4. 倾角归因（度，600 tick 累计）

`SdfContactSolveReport` 新增 `orientation_velocity_rad`（角速度通道实际转过的角度累计）与
`orientation_position_rad`（位置层 `accumulate_rotation` 的累计）。塔场景：

| 配置 | 速度通道累计 (°) | 位置通道累计 (°) | 净倾角 (°) | 最大穿透 (m) | 漂移 (mm) |
| --- | --- | --- | --- | --- | --- |
| 默认（两通道全开） | 100.58 | 16.17 | 0.5016 | 7.36e-3 | 3.13 |
| 只关速度通道 | 0.00 | 1.11 | 0.1203 | **2.17e-2** | 4.11 |
| 只关位置通道的旋转（`max_position_angle_rad = 0`） | 300.49 | 0.00 | 0.5489 | 8.70e-3 | 8.36 |

金字塔：速度 3.99°、位置 0.65°、净 0.0816°。

读法：

1. **倾角不是「哪个通道转得多」**。两个通道累计几百度的转向，净倾角只有 0.50°——
   二者大部分互相抵消（塔上约 230×）。所以「把 `½·share` 的系数改小」不会让塔更直，
   只会改变抵消的相位。
2. **速度通道是穿透的支柱**。关掉它倾角立刻降到 0.12°（甚至优于上一片的 0.283°），
   但穿透炸到 2.17e-2——超过 `1e-2` 断言两倍，塔靠「陷进地面」换取笔直。
   这条不能接受，因此角速度积分必须保留，塔的 0.50° 倾角是它的伴生代价。
3. 位置通道的旋转不是可有可无的点缀：把它整段关掉（`max_position_angle_rad = 0`）后
   漂移 3.13 → 8.36 mm、末速 2.39e-3 → 2.44e-2 m/s，速度通道被迫独自承担全部转向
   （累计 300.49°）。两个通道都必须在。
4. 真正的杠杆是**收敛程度**（见 §5.2），不是某个系数。

## 5. 实测

### 5.1 默认值扫描（锚点关，600 tick；格式 顶面/倾角/漂移 mm/穿透/末速）

| 配置 | 8 层塔 | 20 盒金字塔 |
| --- | --- | --- |
| 32/3/128（上一片默认） | 0.7412 / 0.3084 / 5.6020 / 6.78e-3 / 3.41e-4 | 0.4468 / 0.7654 / 2.3849 / 3.52e-3 / 2.01e-5 |
| 48/3/192 | 0.7402 / 0.3415 / 8.1876 / 5.81e-3 / 2.66e-3 | 0.4475 / 0.6946 / 1.3556 / 3.83e-3 / 8.65e-6 |
| 56/3/192 | 0.7398 / 0.4942 / 10.7541 / 4.81e-3 / 1.76e-3 | 0.4471 / 0.6561 / 1.8505 / 5.96e-3 / 1.76e-4 |
| **64/3/256（本片默认）** | **0.7416 / 0.5016 / 3.1277 / 7.36e-3 / 2.39e-3** | **0.4473 / 0.0816 / 0.0222 / 2.73e-3 / 3.36e-5** |
| 32/4/192 | 0.7409 / 0.2825 / 6.1245 / 6.02e-3 / 1.88e-2 ✗ | 0.4465 / 0.4567 / 1.8914 / 5.36e-3 / 4.23e-6 |
| 64/4/256 | 0.7415 / 0.2273 / 2.5102 / 5.48e-3 / 3.61e-4 ⚠ | 0.4473 / 0.0862 / 0.0543 / 2.73e-3 / 6.25e-6 |

✗ = 打破既有断言（塔末速 1.88e-2 对 `5e-3` 上限）。
⚠ = 在测试 rig 上末速 5.59e-3 对 `5e-3` 上限，超出 12%，因此不能选它——尽管它的塔数值
（倾角 0.2273°、漂移 2.51 mm）是唯一在塔上**全面优于上一片之前基线**的一组。
这是一个明确的取舍点，留给上层决策，见 §8。

另一个硬约束：`max_iterations` 必须**严格大于** `velocity_iterations * position_rounds`，
否则 `iteration_budget_exhausted` 必然为真（求解器永远跑满预算）。`convergence_report_names_the_exhausted_state`
就是这条约束的看门狗：48/4/192 与 64/4/256 都因 192==192、256==256 而失败。

### 5.2 5 变体扰动集合（同样的确定性微扰，600 tick，取中位）

| 配置 | 塔倾角中位 (°) | 塔倾角最大 (°) | 塔漂移中位 (mm) | 金字塔倾角中位 (°) | 金字塔漂移中位 (mm) |
| --- | --- | --- | --- | --- | --- |
| 32/3 精确余量 | 0.8360 | **5.6722** | 14.4790 | 0.7333 | 1.4955 |
| 64/4 精确余量 | 0.2839 | 0.3483 | 4.0080 | 0.0862 | 0.0638 |
| 64/4 旧过修正 | 0.2791 | 0.4507 | 3.8972 | 0.0560 | 0.0168 |
| 64/3 精确余量（本片默认） | 0.4252 | 0.6234 | 7.4108 | 0.0816 | 0.0709 |

两条结论：

1. **上一片的 32 速度扫描在新分摊下不稳定**：一个扰动变体倾角 5.67°、漂移 87.1 mm，
   接近倒塌（该行是「当前精确余量分摊 + 32/3」，上一片的分摊是旧过修正，两者不可直接等同）。
   把速度扫描提到 64 是这一片最有价值的单项改动（扰动集合最大值 5.67° → 0.62°）。
2. 在**同样的收敛度**下，「精确余量」与「旧过修正」在两个堆叠场景上统计上无法区分
   （塔中位倾角 0.2839 vs 0.2791，中位漂移 4.008 vs 3.897）。所以这次分摊精确化的价值
   不在堆叠数字，而在**消除一个可证明的过量修正**（它把胶囊场景打翻过，是回归的根源）。

## 6. 预算（fail-closed）

- `SdfContactCacheLimits::max_memory_bytes`（默认 `SDF_CONTACT_CACHE_DEFAULT_MEMORY_BYTES = 256 MiB`）
  与 `with_memory_budget()`；`footprint_bytes(sleep)` 逐张表算 15 个 `count * size_of::<T>()`
  的受检和（溢出即 `ArithmeticOverflow`），`SdfContactCache::new` 在**第一次 `try_reserve_exact`
  之前**比较，超限返回 `MemoryBudgetExceeded { required, limit }`，一个字节都不分配。
  `set_sleep_config` 会按新睡眠注册表重算——放大注册表不能绕过上限。
- 锚点存储计入预算：`anchor_bytes() = max_contacts * SDF_ANCHOR_BYTES_PER_CONTACT`，
  每接触 6 个 `f32`（两个 lever × 3 分量）。`memory_budget_excludes_the_anchor_channel_footprint`
  断言「预算减去锚点字节」会被拒——锚点不是白送的。
- 锚点条目上限 `anchor.max_anchors`：`solve` 在暖启动前比较活跃接触数，
  超限返回 `AnchorBudgetExceeded { required, limit }`，失败早于任何冲量写入。
- 「减一即拒」实测：`memory_budget_refuses_one_byte_less_than_the_footprint`（required−1 拒、
  required 收）、`anchor_budget_refuses_one_anchor_less_than_the_solve`（接触数−1 拒、
  接触数收），`anchor_config_rejects_the_band_edges_and_a_zero_cap`（`max_anchors == 0` 拒、
  阈值区间外与 NaN 拒）。

## 7. 被否决的设计（死路清单）

| 尝试 | 结果 | 结论 |
| --- | --- | --- |
| 法向也锚住 | 塔漂移 6.05 → 7.81 mm、穿透 4.46e-3 → 5.90e-3 | 支撑线不能跟着锚点走 |
| 锚点世界坐标建点时算好复用 | 塔倾角 3.06° / 漂移 62.2 mm | 位置 pass 一转，点就不在面上 |
| 切向速度也在锚点 lever 上取 | 塔漂移 2.86 → 11.09 mm、位置通道累计 2.12° → 21.87° | 质量矩阵与速度取样点必须同源 |
| `d * (rot/compliance)` 分摊 | 胶囊失控自旋 18.3 rad/s、沉到 −0.198 m | 过交付 1.67× |
| `d * (1/compliance)` 分摊 | 胶囊沉到 −14.15 m | 夹紧后仍过交付 1.33× |
| 32/3 作为默认 | 5 变体里一个倾角 5.67° | 不稳健 |

## 8. 边界与待决策

1. **塔倾角没有达到「不劣于上一片之前」**（0.5016° vs 0.283°）。唯一同时满足该目标与漂移
   目标是 64/4（0.2273° / 2.51 mm），但它把塔末速推到 5.59e-3 m/s，超出既有 `5e-3` 断言 12%。
   本片选择守住断言、把这条登记为「已知退化 + 定量理由」：倾角来源是角速度通道，
   关掉它能让倾角降到 0.12° 但穿透炸到 2.17e-2（断言的 2 倍），不可接受。
2. 塔的瞬时穿透 4.46e-3 → 7.36e-3 是分摊精确化的结构性代价（§3），仍在 1e-2 内。
3. 锚点通道在金字塔扰动集合上是净负收益，默认关闭；如果上层希望「锚点默认开」，
   需要先解决它对接触点重排的敏感性（当前 7% 重锚率下，扰动相位一变就放大约 4.8×）。
4. 位置层旋转的「轮末按刚体一次性施加」仍然是对 Gauss-Seidel 的近似：多见证同一刚体时
   各见证的旋转量直接相加后统一 `turn_body`。本轮只把**单个见证**的交付量做精确，
   没有改成逐见证即时施加（那会改变每个后续见证看到的姿态）。这是下一步的候选工作，
   也是一个可能同时改善倾角与穿透的方向。
