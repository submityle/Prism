# SDF Terrain Triangle Contacts（地形三角接触通道）

- 版本：v0.1.0（`prism_world_physics_bridge` 0.1.0）
- 适用引擎：Prism workspace（Rust edition 2024）
- 状态：SHIPPED（CPU 窄相位 + `SdfContactCache` 接入，12 项可执行证据真实通过；仍未接 ECS 自动注册与 GPU physics）
- 日期：2026-12-30
- 关联：`docs/prism_world_system_implementation_zh.md` §M7；`src/sdf/terrain_contact.rs`、`src/sdf/contact_cache.rs`；测试 `text/unit/sdf_terrain_contact.rs`

## 1. 问题与边界

M7 的 SDF 接触链路此前只有三个来源：场通道（`generate` / `generate_with_broad_phase`，球心距离查询）、
盒通道（`generate_boxes`，盒面 4 角 SDF 查询）、刚体对通道（`generate_pairs`，盒/球/胶囊统一配对）。
三者都只对**隐式场**或**解析形状**生成接触，没有任何路径能压到地形导出的三角面。

地形侧已经产出 `TerrainCollision`（`prism_world_terrain`，`positions` / `normals` / `indices` 三段借用流）。
本切片把它接进同一套接触缓存：

- 给定「三角集合借用视图 + 每三角可选材质」与一组刚体（球 / 盒 / 胶囊），生成地形接触点；
- 接触点走**同一条** `stage_manifold` → `commit_staged` → `solve` → `end_tick` 管线，因此键、暖启动、
  库仑 + 滚动摩擦、岛级休眠、各类预算全部自动沿用，没有第二套求解器；
- 地形接触、场接触、配对接触可以在**同一 tick 共存**，同一 body 同时被地形与场接触时不重复计冲量。

不在本切片范围内：BVH/八叉树加速、三角-三角（动态网格）接触、高度场专用窄相位、
ECS 自动注册、GPU physics。

## 2. 输入契约与依赖方向

```rust
pub struct SdfTerrainTriangles<'a> {
    positions: &'a [[f32; 3]],
    normals: &'a [[f32; 3]],   // 可为空；为空时用几何法线
    indices: &'a [[u32; 3]],
}
```

- 该视图与 `TerrainCollision::{positions, normals, indices}` **同型**，调用方零拷贝适配
  （测试 `terrain_collision_export_adapts_without_copy` 断言 `as_ptr()` 相等）。
- 依赖方向：`prism_world_physics_bridge` 的 `Cargo.toml` 里 `prism_world_terrain` 已经是直接依赖
  （`cargo tree` 核实），本切片**没有改动任何 `Cargo.toml`**；但通道的输入契约刻意只声明借用视图，
  不把 terrain crate 的类型放进物理内核的地址空间。地形仍是唯一的三角生产者，桥接层不认识
  tile / LOD / seam 语义。
- 每三角材质流 `&'a [Option<SdfContactMaterial>]`：空流 = 全部走缓存默认材质；长度 = 三角数时逐三角生效。
  该覆盖值经 `stage_manifold` 的 `material_override` 直接成为接触材质（不再与 body 材质做 `combine`），
  这是「同一地形分区域摩擦」的入口。
- 体集合 `Vec<SdfTerrainBody { body, shape: SdfPairShape }>` 复用配对通道的形状枚举，构造期校验
  句柄有效、不重复、非世界体，形状走 `SdfPairShape` 既有校验路径。
- `limits` 六项：`max_bodies`、`max_triangles`、`max_points_per_triangle`（1..=4）、`max_contacts`、
  `max_queries`、`max_work`。

## 3. 键空间与通道共存

`SdfContactKey { body_a, body_b, sphere, feature }` 的 `sphere` 槽在既有通道里分别是球批 ordinal、
盒 ordinal、pair ordinal，而这三个键空间的互斥依赖「场通道永远有一端是世界体」这一前提
（`generate_pairs` 的文档论证）。地形通道**不满足**该前提：地形体只是一个普通静态 body，
它的 ordinal 完全可能与某个 pair ordinal 撞号，从而让两个不相干的接触共享暖启动冲量。

因此地形通道占用独立基址：

```rust
pub const SDF_TERRAIN_ORDINAL_BASE: u32 = 1 << 20;
pub const SDF_TERRAIN_ORDINAL_LIMIT: u32 = 1 << 30;
ordinal = SDF_TERRAIN_ORDINAL_BASE + triangle_index;
feature = manifold 内点序;
```

`triangle_index` 在构造期就被限制在 `SDF_TERRAIN_MAX_TRIANGLES` 内（否则
`TriangleOrdinalOverflow`），所以地形键与其余三个通道的键空间**逐位不相交**，共用 `commit_staged`
的二分匹配也不会串味。

共存还需要解决 tick 内的幂等性：`generated: bool` 改成按通道的位掩码
（`CHANNEL_FIELD = 1 << 0`、`CHANNEL_BOX = 1 << 1`、`CHANNEL_PAIR = 1 << 2`、`CHANNEL_TERRAIN = 1 << 3`），
每个通道每 tick 至多一次，`end_tick` 统一清零。这样「场 + 地形」「盒 + 地形」「配对 + 地形」都能在同一
tick 依次生成，而不再被 `GenerateAlreadyPerformed` 挡在第二次调用上。

求解器无需改动：`solve` 遍历的是 `records`，不区分通道来源；休眠、暖启动、摩擦、位置修正都按 key 工作。

## 4. 三类形状的窄相位

三角先规约为 `TerrainTriangle { corners, normal, min, max }`：法线取显式法线流（若提供）否则几何法线，
退化（面积 ~0）与越界索引在构造期拒绝。

### 4.1 球-三角

- 球心到三角平面 signed distance `s = n·(c − v0)`；把球心投影到平面得到 `p`，
  再用重心坐标判定 `p` 是否落在三角内。
- `p` 在内部：最近点 = `p`，径向法线 = `n`，穿透 `pen = r − s`；
- `p` 在外部：最近点取三角的边/顶点最近点，径向法线 = `(c − q)` 归一化，`pen = r − |c − q|`。
- 每个 (body, 三角) 产出一个单点 manifold，法线用该三角自己的法线。

### 4.2 盒-三角

用既有 `SdfFixedBasis`（`Q16.16` 整数 3×3）取 8 个角点的世界坐标，产生两类候选：

1. **角点压面**（盒面贴三角 / 盒棱压三角）：角点 signed distance `s < 0` 且其平面投影落在三角内
   → 穿透 `−s`，见证点沿法线回退；
2. **三角顶点入盒**：三角顶点落在盒内时，沿 `−n` 做 ray-exit，穿透 = 出射距离。

两类候选按穿透降序、再按 `point_b` 字典序排序后截断到 `max_points_per_triangle`，同一投影里多个角点
各自出点（因此「盒面贴三角」天然是 4 点流形，「盒棱压三角」是两个下侧角点同时低于平面）。

### 4.3 胶囊-三角

线段-三角最近点对，穷尽凸情形：

- 线段穿过三角 → 穿透 = 半径，法线 = 三角法线，见证点取穿越点；
- 否则取 `min`：两端点到三角内部最近点、线段与三条边的线段-线段最近点；
- 径向法线 = `(线段最近点 − 三角最近点)` 归一化，`pen = r − dist`。

盒与胶囊的位姿读取与 `contract_pair::resolve_endpoint` 同源（`bodies.position` + `bodies.orientation`
→ `SdfFixedBasis::from_quat`），因为 `resolve_endpoint` 是私有项且 `contract_pair.rs` 不在写集内。

## 5. 去重与冲量分配

每个 body 的接触收集完后再做一次**同通道去重**：法线点积 `≥ 0.9` 且见证点距离 `≤ 5 mm` 的两条接触
视为同一条物理接触，只保留穿透更深者。效果：

- 球压在两个三角的共享边上时，两个三角各出一个穿透几乎相同的点，去重后只留 1 条 → 冲量只计一次；
- 盒面贴三角时同一平面上的重复角点被合并，保留 4 个独立角；
- 锐利山脊（法线夹角大）不会被误合并，两侧各自保留接触。

去重计数在 `SdfTerrainBatchReport::deduped` 里可见，是真实可断言的数字，而不是内部实现细节。

冲量分配本身不新增逻辑：每条接触仍然只是 `records` 里的一条 `SdfPersistentContact`，`solve` 的
顺序冲量迭代按 key 顺序逐条施加，因此「地形 1 条 + 场 1 条」得到的就是两份独立冲量之和。

## 6. AABB 粗筛的保守性

粗筛分形状构造 AABB，再与三角 AABB 做区间相交：

- 球：中心 ± 半径；
- 胶囊：两端点 ± 半径（轴按 `SdfFixedBasis` 取，不用径向列近似）；
- 盒：8 个角点的 AABB，再按轴外扩 `margin[axis] = diagonal · |n[axis]|`，
  `diagonal` 是盒 AABB 的对角线长度。

外扩的论证：接触候选只沿三角法线 `n` 产生，盒上最深点不会比角点低出「盒沿 `n` 的支撑范围」，
而该范围 `≤ diagonal`；见证点相对最深点沿轴 `axis` 的偏移是 `pen · |n[axis]|`，`pen ≤ diagonal`。
所以 `margin` 覆盖了「盒 AABB 与三角 AABB 本不相交、但接触点仍在盒上」的全部情形。

粗筛**只跳过窄相位，不改变任何输出**：`generate_exhaustive` 走同一个 `run` 但关掉粗筛，
两者输出逐位相同（测试对 `ordinal`、法线、两个见证点、穿透逐 `to_bits()` 比较）。
粗筛测试还构造了两类三角：

- 「AABB 相交但三角不相交」（角部三角，所有顶点都在球外）→ 两种路径都 0 接触；
- 「必相交」→ 两种路径都出接触，粗筛没有漏。

工作计数：粗筛路径每三角记 1 单位（AABB 测试），每进入窄相位再记 8 单位；全量路径不记 AABB 成本。
测试实测：3 次查询 / 28 单位（粗筛）对 4 次查询 / 32 单位（全量）。

## 7. 预算与 fail-closed

五类预算全部在**写缓存之前**判定，失败时 `SdfContactCache` 与输出 `Vec` 都不变：

| 预算 | 判定点 | 错误 |
| --- | --- | --- |
| `max_bodies` | 构造期 | `BodyLimitExceeded` |
| `max_triangles` | 构造期 | `TriangleLimitExceeded` |
| `max_contacts`（本批 realised 点数） | 窄相位每出一点 | `ContactLimitExceeded` |
| `max_queries` | 每次进入窄相位 | `QueryLimitExceeded` |
| `max_work` | 每次计费 | `WorkLimitExceeded` |

缓存级还有一道：本 tick 地形 realised 点数（各 manifold 点数之和，不是 manifold 数）超过
`SdfContactCacheLimits::max_contacts_per_tick` 时返回 `SdfTerrainCacheError::ContactBudgetExceeded`，
此时只写了自己的 scratch（`terrain_query`），`staged`、`records`、`generated` 位都没动，
下一个 tick 仍可正常生成。

## 8. 可执行证据（真实数字）

`text/unit/sdf_terrain_contact.rs`，12 项，`dt = 1/60 s`，球 `R = 0.1 m`、1 kg、`inv_inertia = 0`：

- **球落平地**：从 `y = 0.12` 自由落体，240 tick 后 `y = 0.099000 m`（半径 − 1 mm slop），
  最大穿透 `0.000000 m`、最后 60 tick 位置抖动 `0.000000 m`、末速 `0.000000 m/s`；
  不调用地形通道的对照组 60 tick 后掉到 `y < −0.4`。
- **球压两三角（共享边）**：2 个三角都命中、`queries = 2`、`deduped = 1`、`manifolds = 1`、
  `contacts = 1`、缓存里只有 1 条 record；单 tick 内 `−1 m/s` 的法向速度被 1.0 N·s 完全吸收
  （双重计数会留 +1 m/s / 2 N·s）。
- **盒贴斜面（有摩擦）**：`μ = 0.9`、20°、120 tick，沿坡位移 `0.00144 m`、末速 `0.00000 m/s`。
- **盒滑斜面（无摩擦）**：同一几何改为逐三角 `FRICTIONLESS`，30 tick 位移 `0.43338 m`，
  与解析 `0.5·g·sin20°·t² = 0.419 m` 同量级。
- **摩擦锥阈值**：`μ = 0.5` 时 20° 位移 `0.00144 m`（粘住）、35° 位移 `2.28710 m`、末速 `3.01596 m/s`（下滑）。
- **胶囊端帽**：竖直轴、帽底 2 mm 入地 → 穿透 `0.002`；同中心改水平轴 → 无接触（`None`）。
- **胶囊侧壁**：水平轴、2 mm 入地 → 穿透 `0.002`；同中心竖直轴穿过地面 → 穿透 `0.1`（= 半径）。
- **与场接触共存**：墙（法线 +X）与地面（法线 +Y）正交、全 `FRICTIONLESS`。
  仅场：冲量 `1.0`、末速 `(0, −1, 0)`；仅地形：冲量 `1.0`、末速 `(−1, 0, 0)`；
  两者同时：`1.0 + 1.0 = 2.0`、末速 `(0, 0, 0)`、`total_normal_impulse = 2.0`。
  两条 record 各归各的通道，没有一条被算两次。
- **粗筛保守性**：角部三角（AABB 相交、三角不相交）两条路径都无接触；必相交三角两条路径都有接触；
  粗筛与全量的 `ordinal / 法线 / 见证点 / 穿透` 逐位相同；计数 3/28/3 对 4/32/4（queries/work/tested）。
- **预算各减一**：盒压平面实测 `contacts = 4`、`queries = 2`、`work = 18`、`deduped = 2`；
  `max_contacts − 1`、`max_queries − 1`、`max_work − 1`、`max_bodies − 1`、`max_triangles − 1`
  全部被拒且输出 `Vec` 为空；缓存级 `max_contacts_per_tick = 3 < 4` 被拒时 `contacts()` 为空、
  `tick` 仍为 0。
- **两遍 N tick 全等**：20° 斜面 120 tick，两次运行的位姿、速度、每条 record 的
  `(key, normal_impulse, tangent_impulse, penetration)` 逐 `to_bits()` 全等。
- **零拷贝适配**：用 `prism_world_terrain` 真实 `export_collision` 造 `TerrainCollision`，
  `SdfTerrainTriangles::new(positions, normals, indices)` 后三段指针与原切片相等，并生成接触。

## 9. 未覆盖边界

- 只有逐三角 AABB，没有 BVH/网格哈希；三角数大时粗筛仍是线性扫描（work 预算保证有界）。
- 盒通道只沿三角法线出点，不覆盖「三角竖直穿过盒侧壁」的盒面轴接触，也不做三角-三角。
- 胶囊-三角的线段/边最近点对是逐边穷举（3 条边），未做三角形层级加速。
- 去重阈值（`0.9` / `5 mm`）是常量，未做成配置项。
- 不接 ECS 自动注册、GPU physics，也不构成 M7 多消费者或 World 系统整体完成。
