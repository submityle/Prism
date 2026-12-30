# Dual Contouring 侧的碰撞表征与表示切换一致性（`terrain_collision_dc` / `terrain_collision_switch`）

本文件对应两个新模块：

- `pkg/prism_world_terrain/src/terrain_collision_dc.rs`（`DcCollisionLodRepresentation`）
- `pkg/prism_world_terrain/src/terrain_collision_switch.rs`（`CollisionSwitchState`）

上一刀（`terrain_collision_lod`，见 `terrain_collision_lod_design_zh.md`）把碰撞表征绑到了显示侧的
**morph 权重**上，但只在 `RegionRepresentation::Heightfield` 上成立。留下两个缺口：

1. **DC 侧没有碰撞表征**。显示侧 DC 顶点是 QEF 解，不在 heightfield 格点上；
   `RegionSurface::heightfield` 要求 `(2^lod+1)^2` 个位置、行必须由格点推导，这条路走不通。
   直接拿 `export_collision` 的三角形汤可以查高度（`height_from_ray`），但没有预算、没有指纹、
   没有「碰撞三角形就是显示三角形」的可断言契约。
2. **表示切换 × LOD 切换叠加时没有一致性保证**。`terrain_representation_transition::switch_representation`
   保证单次切换原子（校验全过才替换 `state.active`），但没有覆盖「切换的那一帧，旧面已经撤下、
   新面还没画上」这个窗口，也没有任何几何差上界。

本层补上这两条，并把二者组合起来：**切换窗口内碰撞取两侧的上确界**。

## 1 DC 侧：碰撞三角形集合 = 显示三角形集合，误差恒 0

### 1.1 为什么新增类型而不扩 `CollisionLodRepresentation`

`CollisionLodRepresentation` 的整个契约建立在「均匀格 heightfield」上：`height_at` 走
`CollisionHeightfieldPatch` 的 O(1) 格点插值，`stats().side` 是格点边长，`build_collision_lod`
只接受 `(2^lod+1)^2` 个高度。若把 DC 塞进同一个类型，就必须加 `Option<lattice>` 字段，而
`CollisionLodState::active` 刻意**不是** `Option`——「永远有一个可回答的表征」正是上一刀的核心性质，
加一个 `Option` 字段会把它变成运行期才能确认的东西。

因此选**两个闭合契约**而不是一个开放契约：

| 类型 | 表示 | `height_error_bound()` | 含义 |
|---|---|---|---|
| `CollisionLodRepresentation` | heightfield patch | `amplitude·|Δw|` | 与显示 morph 的差 |
| `DcCollisionLodRepresentation` | DC 三角形汤 | `0.0` | 与显示几何**同一个三角形** |

DC 侧的上界不是「很小」而是**恰好 0**：没有 morph，没有插值，没有重采样。

### 1.2 构造性

`build_dc_collision_lod(tile, positions, normals, indices, limits)` 把调用方的显示流
（`DualContouringMesh` 的 `positions()/normals()/indices()`）原样拷进一个
`RegionSurface::dual_contouring`，交给既有 `export_collision(.., CollisionFormat::TriangleSoup, ..)`，
然后在**返回之前**逐项复核：

- `vertex_count()` / `triangle_count()` 与输入一致；
- `positions`、`normals`、`indices` 三条流**逐位相同**（`f32::to_bits` / `u32` 相等）；
- `stats().compacted_vertices == 0`（`export_collision` 会丢弃无引用顶点；丢过任何一个就说明
  池不是同一份，直接 `PoolCompacted` 拒绝）。

三条任一不成立即 `PoolMismatch { index }` / `PoolCompacted` 失败，不会返回一个「差不多」的表征。

`pool_fingerprint()` 是 FNV-1a over 版本、顶点数与全部位置 bits、法线数与全部法线 bits、
索引数与全部索引；`dc_collision_pool_fingerprint(...)` 是同一函数的公开形态，供显示侧
（或 GPU 上传路径）对齐同一个池。**显示侧只要把自己的 `positions/normals/indices` 喂给这个函数，
指纹相等就等价于池逐位相同**——这是本层对「碰撞与显示同一份顶点池」的可传递断言。

`height_at` 走 `export_collision` 的既有 soup 分支（从 `bounds.max.y + scale` 向下投射、取最上命中），
定义域外返回 `TerrainCollisionError::OutsideSurface`。这条路径与 heightfield 的 O(1) 格点插值不同：
**DC 侧的高度查询是 O(T) 的**，`work_units` 按 `V + 4T` 计。这是 D 侧有意的代价——
DC 的显示几何本来就不在格点上，换来的是零误差。

## 2 表示切换 × LOD 切换：上确界叠加

### 2.1 状态

```text
CollisionSwitchState {
    active:   RegionCollisionRepresentation,        // 永不为 Option
    outgoing: Option<RegionCollisionRepresentation>,// 仅在切换窗口内为 Some
    deviation_bound: f32,                           // 本窗口的实测几何差
}
```

`height_at(xz) = max(active.height_at(xz), outgoing.height_at(xz))`。

### 2.2 「不踩空」的证明（无需容差）

显示侧在任一帧画的**只能是 `active` 或 `outgoing` 之一**（跨帧的整面替换是显示侧的既定行为，
本层不改它）。设该帧画的是 `s ∈ {A, O}`，则

```text
h_switch = max(h_A, h_O) ≥ h_s = h_display
```

**对任意 `s`、任意 `xz` 成立，且不依赖任何上界**。所以「看得见的地面踩不到」在结构上不可能：
碰撞面在每一点都不低于显示面。

单向超出量与两侧几何差同阶：

```text
h_switch − h_display = max(0, h_other − h_s) ≤ |h_A − h_O| ≤ deviation_bound
```

`CollisionSwitchReceipt` 回报 `measured_deviation`（实测）与 `declared_bound`
（本次准入用的 `max_switch_deviation`），`CollisionSwitchState::deviation_bound()` 是当前窗口的实测值。
`SwitchHeightSample::is_supremum()` 恒为 `true`，`excess` 由调用方另行判定。

`raycast` 取**最近命中**（最小 `t`）；对向下射线这与取最大高度同序，故两个入口结论一致
（测试断言 `hit.position().y == height_at(xz)`）。

### 2.3 单点提交

```text
// 全部校验 + 实测都在这之前，任何一步失败即返回 Err，状态不动。
let previous = core::mem::replace(&mut self.active, next);
let superseded = core::mem::replace(&mut self.outgoing, Some(previous));
drop(superseded);
self.deviation_bound = measured;
```

`active` 从不处于未写入状态，所以**不存在「两侧都不可用」的中间态**——即使提交过程中被打断，
`active` 也已经指向新面。被拒的切换返回 `Err`，`state_fingerprint()`（active 指纹 + outgoing 指纹 +
bound bits）逐位不变。

`settle()` 把窗口收成只剩 `active`（显示侧确认旧面已撤下时调用），返回被撤下的那一侧。
收窗后 `deviation_bound` 归零。

### 2.4 查询语义

| 情形 | 结果 | `SwitchAnswer` |
|---|---|---|
| 两侧都有定义 | `max` | `Both` |
| 只有一侧有定义 | 该侧的值 | `Single` |
| 只有一侧有定义且该侧是 `outgoing` | 该侧的值，**并如实报告** | `Degraded` |
| 两侧都无定义 | `Err(Unavailable)` | — |

`Degraded` 是显式信号而非静默降级：**collision 比显示多兜了一层**，调用方可以据此记日志/降级。
`RegionCollisionRepresentation::height_above` 把 `OutsideSurface`/`OutsideLattice` 映射成 `Ok(None)`，
其余错误一律 `Err(Refused { kind })`——**不把「查询失败」当成「这里没有地面」**。

## 3 组合切换的几何差：为什么没有先验闭式

heightfield 侧是格点双线性/三角插值，DC 侧是等值面提取的 QEF 顶点，**顶点可以落在胞内任意位置**。
两者不是同一曲面的两种采样，而是两个不同的重建算子，中间不存在「细一侧一致收敛到粗一侧」的关系。
所以本层**不声称**一个先验闭式上界。

契约改为 **提交前实测 + 预算准入**：

1. 采样集 = 两侧碰撞几何的**全部顶点 xz** ∪ **全部三角形质心 xz**，按 `f64::to_bits` 去重后排序。
   含质心是必须的：嵌套格点（`LOD i` 与 `LOD i+1` 共享子格）的**顶点**完全重合，只有质心能看见
   「细侧的三角形内部与粗侧的三角形内部不一致」。
2. 逐点用两侧的 `height_above` 求差，取 `max |h_A − h_O|`。
3. `covered == 0` ⇒ `NoCommonCoverage`（两侧没有公共定义域，叠加没有意义）。
4. `measured > limits.max_switch_deviation` ⇒ `DeviationLimit{measured, limit}`，**拒绝提交**。
5. 准入后，上界在**采样集上**按构造成立；`receipt.measured_deviation` 就是这个数字。

`max_switch_deviation` 是**调用方声明**的可接受台阶：地形尺度上通常取「一个格距的竖直误差量级」。
本层不替调用方猜这个数，只保证「不满足就不切换」。

采样集是有限集，**所以这是「声明采样集上的上界」，不是连续域上的证明**。这是本切片唯一需要
上层拍板的契约点，见 §6。

## 4 接缝

`dc_lod_transition` / `dc_lod_multilevel` 已经在显示侧把 2:1 与多级接缝缝成一张无裂缝的带
（`SharedVertices` 零三角形 / `GeneratedBand` `T = 3·S·(2^d−1)`）。碰撞侧**不做二次缝合**：

调用方把 `DcMultiLevelTransition` 的 `positions()/normals()/indices()` 追加进同一个池，
`build_dc_collision_lod` 只做 §1.2 的三条复核。于是接缝带上的三角形**就是**碰撞三角形，
误差仍恒 0。

反事实（也是「不穿地」的定义）：只提交两个板块、不追加接缝带时，接缝线上的向下射线
**没有任何命中**；追加后 64 个采样点全部命中且落在带上。测试同时断言答案的
`CollisionHeightSource::Triangle { triangle }` 一定来自带内三角形（索引 ≥ 板块三角形数），
以免「恰好被板块边缘兜住」被误当成缝合成功。

## 5 预算（fail-closed，分配前拒绝）

### `DcCollisionLodLimits`

| 量 | 闭式 |
|---|---|
| 顶点 `V` | 输入顶点数 |
| 三角形 `T` | 输入索引数 / 3 |
| 字节 | `24V + 12T`（`DC_COLLISION_VERTEX_BYTES` / `DC_COLLISION_TRIANGLE_BYTES`） |
| work | `V + 4T`（`DC_COLLISION_TRIANGLE_WORK`） |
| LOD | `tile.level() ≤ max_lod` |
| 坐标 | `|coordinate| ≤ max_abs_coordinate` |

检查顺序：`LimitsInvalid` → LOD → 流长度一致 → 索引数为 3 的倍数 → 非空 → 字节/work
（`checked_mul`/`checked_add`，溢出为 `SizeOverflow`）→ 四项预算比较 →
逐位置有限性与范围 → 逐法线有限性 → 逐索引范围 → 逐三角形退化（叉积长度为 0 即
`DegenerateTriangle`）→ **之后**才第一次 `try_reserve_exact`。

### `CollisionSwitchLimits`

| 预算 | 检查对象 |
|---|---|
| `max_active_bytes` | **入站一侧** `next.bytes()` |
| `max_active_work_units` | 入站一侧 `next.work_units()` |
| `max_resident_bytes` | 窗口内两侧之和 `active.bytes() + next.bytes()` |
| `max_deviation_samples` | **去重前**的采样数 `footprint(active) + footprint(next)`，`footprint = 顶点数 + 三角形数` |
| `max_deviation_work` | 去重后采样数 × 两侧三角形数之和 |
| `max_switch_deviation` | 实测几何差（`f32`，允许为 0） |

采样预算按**去重前**计数：去重只会让它变小，所以这是保守的一侧。`max_switch_deviation` 允许为
`0.0`（不是 `LimitsInvalid`），此时任何非零实测都触发 `DeviationLimit`——这是「零台阶」的合法配置。

## 6 未做的边界 / 需上层决策

1. **几何差上界是「采样集上」的，不是连续域证明。** 采样集取两侧全部顶点与三角形质心，
   对分段线性面片而言这是最可能被击穿的位置的**超集**（顶点与质心覆盖每个三角形的极值与内部），
   但本层没有把它写成数学定理。可选契约：
   - **(A) 现状**：实测 + 拒绝，上界尊重实测值；
   - **(B) 双向上界**：为 `HF ↔ DC` 声明一个解析包络 `|h_A − h_O| ≤ α·cell + β·qef_r`，
     需要 DC 提取器额外输出每个顶点的 QEF 残差与胞尺寸，**本 crate 的 `DualContouringMesh` 目前不提供**；
   - **(C) 只允许同侧切换**：禁止 `HF ↔ DC`，与需求 2 冲突。
   我选了 (A)，因为它是唯一在现有信息下**不需要**新增提取器输出的闭合契约。
2. **没有在真 GPU 上对比。** 本切片不跑 GPU；DC 侧的等式是宿主侧逐位断言，不涉及 kernel。
3. **跨 face 接缝未在碰撞侧单独建模**：仍由 `face_seam` 的共享池承担；碰撞侧只是把池原样吃掉。
4. **heightfield 侧的 morph 与 DC 侧的零误差不对称**：切到 DC 时 `height_error_bound() == 0`，
   切到 heightfield 时是 `amplitude·|Δw|`。上层若需要一个统一数字，应取两者上界 `max`，
   本层不替它合成。
5. **DC 侧没有 `ConservativeEnvelope` 对应物**：envelope 是 heightfield morph 的概念
   （在弦与细顶点之间取上包络），DC 没有弦，故不提供该模式，而不是提供一个恒等实现。

## 7 实测证据（真实数字，`--features mesh`）

| 项 | 数字 |
|---|---|
| DC 池与显示池 | `lod 3/4/5` 全部 `verify_pool == true`、`compacted == 0`、三条流逐位相同 |
| `height_error_bound()` | 恒 `0.0`（不是小量） |
| 碰撞高度 vs 独立 `SurfaceQuery` | 64 个内部采样 `worst |diff| = 0` |
| 碰撞高度 vs 独立 Möller–Trumbore oracle | 64 个采样 `worst ≤ 1e-9`（射线起点 `f32` 的残差） |
| 池指纹 | 与公开 `dc_collision_pool_fingerprint` 相等；改动一位法线/位置/一个索引即变 |
| 组件规模 `lod 3`（`V=81, T=128`） | `bytes 3480 = 24V+12T`、`work 593 = V+4T` |
| 组件规模 `lod 4`（`V=289, T=512`） | `bytes 13080`、`work 2337` |
| 接缝采样（`delta 1/2/3`） | 每档 64 点（每侧 32）全部命中、`height == 0.0` 恰好、64/64 来自带内三角形 |
| 接缝反事实 | 未缝合池在同一 32 个点上 **0 命中** |
| 100 次混合切换（`[hf3, dc3, dc3_refined]`，步长 2） | 100 次提交、`fully_covered()` 每次成立、900 次查询全部成功、**0 失败** |
| 切换窗口最坏/平均几何差 | `0.2998047 m` / `0.22324219 m` |
| 分对实测（`level 3`，`[0,8]`） | `hf3→dc3 0.21679688`、`dc3→hf3 0.21679688`、`hf3→dc3_refined 0.15332031`、`dc3→dc3_refined 0.2998047`、`hf3→hf4 0.0`（仅定义域不同） |
| 单向超出（`h_switch − h_display`） | 全部 `≥ 0` 且 `≤ measured_deviation`（超上界即测试失败） |
| 预算减一 | DC 侧四项 + `max_lod`、切换侧五项，各减一全部拒绝；两次拒绝后 `state_fingerprint` 逐位不变 |
| 两遍同输入 | 两次构建指纹、`stats()` 与三条流逐位相同；改一位几何或换 LOD 指纹必变 |
| 错误枚举 | DC 19 变体、切换 11 变体，消息两两不同且非空 |
| 测试数 | lib `347 → 370`（+23：DC 11 + 切换 12），集成 `6 → 9`（+3），总计 `353 → 379`，0 失败 |

## 8 与既有模块的关系

- **不改** `terrain_collision.rs`：DC 侧只是它的一个调用者，`CollisionFormat` 仍只有
  `TriangleSoup`/`HeightfieldPatch`——DC 用的是其中已经存在的汤格式。
- **不改** `terrain_collision_lod.rs` 的任何行为：只把四个纯几何助手
  （`closest_on_triangle`/`subtract`/`dot`/`squared_distance`）与两个 FNV 常量从 `fn` 提升为
  `pub(crate)`，零逻辑改动，用于 DC 侧的最近点与指纹。
- **不改** `terrain_representation_transition.rs`：切换层的单点提交仍在它里面，本层只做
  「两个已提交表征之间的叠加窗口」。
- **不改** `dc_lod_multilevel.rs` / `dc_lod_transition.rs`：接缝带由它们生成，本层只把它算进池。
