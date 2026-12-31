# HLOD 代理网格（hlod_proxy）

本文件描述 `src/hlod_proxy.rs`：把「一个 HLOD 聚簇」的成员叶折叠成**一份确定性、
可预算、保守**的代理网格，使远处 cluster 用 1 个 draw 取代 N 个叶的 N 个 draw。

范围限定：只做「聚簇 → 代理几何」这一跳。聚簇层级仍由 `hlod_cluster.rs` 决定，
流式选择仍由 `hlod_streaming.rs` 决定，本模块不改动二者，只提供与二者**数值对齐**
的误差量与断言。

## 1. 问题与取舍

| 现象 | 后果 |
| --- | --- |
| 有层级、有流式选择，但没有代理几何 | 远处 cluster 只能画完整叶，draw call 不下降 |
| 叶只有包围盒与 `content_hash`（无顶点流） | 无法做真正的网格抽稀（decimation） |
| 选择器的切换距离来自 `HlodClusterErrorPolicy::enter_distance(error_units)` | 代理若自带另一套误差，切换时机与视觉不符 |

因此代理几何必须是**由包围盒可完全推出**的东西：本模块取**成员叶 AABB 的并集**
（`HlodClusterBounds::union` 折叠）作为代理，渲染为**单一紧致盒**：8 顶点 / 12 三角 /
36 索引。取舍理由：

- 选择器与聚簇的误差模型是 **bounds/expansion 型**，不是屏幕空间网格误差型；
  代理必须控制的是「包围盒过覆盖」（expansion），而不是顶点数误差。
- HLOD 的收益就是 **1 个 draw call**；多盒方案（每叶一个盒 / 每子簇一个盒）只减小
  过覆盖，却把 draw 数与顶点数乘回去，与本模块目标相反。
- 单一盒在「覆盖成员集合」的凸体里是**顶点数最少**的一种：任何包含并集的凸体
  至少 8 个顶点，而盒的过覆盖（到并集的单侧 Hausdorff 距离）也已是该顶点预算下最小。
  所以「8 顶点盒」不是省事，而是该约束下的端点。

## 2. 输入契约与校验顺序

```rust
pub fn build_hlod_proxy(
    cluster: &HlodClusterNode,
    leaves: &[HlodClusterLeaf],
    config: HlodProxyConfig,
) -> Result<HlodProxyMesh, HlodProxyError>
```

- `leaves` 必须**恰好**是 `cluster.members()` 对应的叶（不许多、不许少、不许多带）。
  这既是语义要求，也让「代理是叶集合的函数」成立，从而与调用方的视图缓存一致。
- 叶顺序任意（见 §8 顺序无关性）。
- 校验顺序固定（同一输入的错误种类可复现）：

| 顺序 | 条件 | 错误 |
| --- | --- | --- |
| 1 | `config.validate()` | `InvalidConfig` |
| 2 | `cluster.members()` 为空 | `EmptyCluster` |
| 3 | `leaves.len() > config.max_leaves` | `TooManyLeaves` |
| 4 | `leaves.len() != cluster.members().len()` | `MemberCountMismatch` |
| 5 | 某叶 id 不在升序 `members()` 中（二分） | `UnexpectedLeaf` |
| 6 | 某叶包围盒逃出 `cluster.bounds()` | `LeafOutsideCluster`（取最小叶 id） |
| 7 | 四维预算逐个不足 | `BudgetExceeded`（见 §7） |

第 4/5 步合起来构成**双射证明**：`members()` 是升序集合，长度相等且「每个叶都是成员」
时，若有两叶重复则必有一个成员未被覆盖，与长度相等矛盾。所以成员集合校验既不需要
排序、也不需要额外分配。

代理包围盒**不复用** `cluster.bounds()`，而是对成员叶重新折叠 min/max：这让输出只依赖
叶集合（调用方改了 cluster 结构而叶不变时，代理仍逐字节不变），同时第 6 步保证折叠
结果不会跑出聚簇声明，二者一致。

## 3. 简化算法

```
union  = ⋃ leaf.bounds                     （HlodClusterBounds::union 折叠）
box    = union.min .. union.max            （3 轴对齐盒）
顶点    = 8 个角：corner bit0/bit1/bit2 → (x,y,z) 各取 min 或 max
法线    = 角方向 (±1,±1,±1) · 1/√3，量化为 i8（与 hlod_bake 同一常量 0.577_350_26）
uv      = corner bit0/bit1 → {0, 65535}（即 0.0 / 1.0，浮点接缝处精确）
索引    = 每面 2 个三角，外法线朝外（角色序见下）
```

角色序（`0..7`）：`0=minminmin, 1=maxminmin, 2=minmaxmin, 3=maxmaxmin,
4=minminmax, 5=maxminmax, 6=minmaxmax, 7=maxmaxmax`。

| 面 | 三角形 |
| --- | --- |
| −Z | `0,3,1`、`0,2,3` |
| +Z | `4,5,7`、`4,7,6` |
| −X | `0,4,6`、`0,6,2` |
| +X | `1,3,7`、`1,7,5` |
| −Y | `0,1,5`、`0,5,4` |
| +Y | `2,6,7`、`2,7,3` |

绕序由 `triangle_winding_describes_an_outward_box` 用**整数叉积**逐三角验证（法线方向与
顶点法线同号、6 面各 2 三角、8 角全部被引用），不依赖浮点。

## 4. 保守性：洞只会变小

**命题**：代理盒的足迹 ⊇ 每个成员叶的足迹。

**证明**：`union` 逐轴取成员 min 的下确界与 max 的上确界，因此对任意成员 `L` 与任意轴
`L.min[a] >= union.min[a]`、`L.max[a] <= union.max[a]`；轴对齐盒是逐轴区间的笛卡尔积，
逐轴包含意味着集合包含，故 `L ⊆ union`。∎

**推论（不产生更大的洞）**：叶集合的足迹 `S = ⋃ leaf` 满足 `S ⊆ union`。代理取代叶之后，
可见表面只在 `union \ S` 上「多出材料」，在 `S` 上覆盖一切原本可见的位置；原来的洞
（`S` 的补集里贴着叶的空隙）只会被填充，不会被扩大。这与「合并 + 抽稀」类方案要用
「洞不扩大」来约束的正是同一性质，但本方案是**单调加料**，所以不需要额外约束。

测试 `proxy_bounds_contain_every_member_and_its_interior` 逐成员断言 `union.contains(leaf.bounds)`，
并在每叶内部做 3×3×3 整数采样点断言落在代理盒内；`proxy_closes_holes_instead_of_opening_them`
用一个两叶之间存在空隙的实例断言空隙中心点（`[14,4,4]`）**无叶覆盖但被代理覆盖**。

### 屏幕误差判据（包围盒替身的必答项）

包围盒替身不改变可见面，只增加「空包」体积，因此要判的是：在切换距离处，这部分过覆盖
投影到屏幕上是否仍可接受。本模块给出

```
coverage_units              单侧 Hausdorff 距离的保守上界（世界单位）
screen_error_milli(D) = coverage_units * screen_scale_milli / max(D, 1)
fits_screen_budget(D) = screen_error_milli(D) <= max_screen_error_milli
is_screen_aligned()   = coverage_enter_distance <= enter_distance
```

`screen_error_milli` 对 `D` 单调不增，所以只需在**最早**可能被选中的距离（`enter_distance`）
处检查即可覆盖所有更远距离。`is_screen_aligned()` 为真表示：在声明的切换距离上，
实测过覆盖已经满足屏幕预算——即「选择器的边界」与「视觉结果」一致。注意当
`enter_distance` 被 `distance_ceiling` 或 `min_enter_distance` 夹住时，判据仍成立，
但不再由误差单独决定（此时是配置下限/上限在主导，见 `policy_floor_aligns_small_clusters`）。

`coverage_units` 的算法必须说清楚，因为**「到并集的距离是凸函数」是错的**（并集非凸）：

```
per_member_j = max over 8 corners of dist(corner_j, leaf_j)        // 凸函数 ⇒ 精确
coverage     = min over members j of per_member_j                  // 保守上界
```

对固定成员 `j`，「到该成员（凸集）的距离」是凸函数，在凸多面体（盒）上的最大值必在顶点，
所以 `per_member_j` 是精确值；而真实单侧 Hausdorff 是 `max over box of min over j`，
由 `max min <= min max` 得 `coverage >= 真实值`。单成员时两者相等（测试用两叶手算值与
零体积实例校验：`coverage = 20`、`radius = 16`、`error = 9`）。

## 5. 三个误差量与单调性

| 访问器 | 定义 | 用途 | 单调性 |
| --- | --- | --- | --- |
| `error_units()` | `radius(union) - max(radius(member))`（饱和） | 交给 `policy.enter_distance` 决定切换距离 | 不单调（减去的项随 cluster 变大） |
| `bound_units()` | `radius(union)` | 世界空间上界，供上层做粗判据 | **沿层级单调不减** |
| `coverage_units()` | 见 §4 | 屏幕误差判据 | 不保证单调，但 `<= 2 * bound_units` |

**单调性证明（`bound_units`）**：父 cluster 的成员集合包含子 cluster 的成员集合，故其
`union` 逐轴包含子 `union`，半径（半对角线，`ceil(√(Σextent²)/2)`）逐分量单调不减。∎

`error_units` 为什么**不**该单调：更粗的 cluster 用更大的包围盒换了更少的 draw，
它的「相对其子簇的额外膨胀」可以变小；真正不会变小的是 `bound_units`。测试
`bound_units_never_shrink_up_the_hierarchy` 同时断言 `error_units <= bound_units`、
`coverage_units <= 2 * bound_units`、父 `bound_units >= 子 bound_units`。

实测该不变式在夹具上：level-1 簇 `radius=16, error=9, coverage=10`；level-2 根
`radius=21/28, error=14/21, coverage=15/37`，父级 `bound_units` 严格不小于子级。

## 6. 与流式选择器对齐

`hlod_streaming.rs` 自身不建模误差：选择器只消费 `HlodLevel::enter_distance`，而该值由
`HlodClusterErrorPolicy::enter_distance(node.error_units())` 派生。所以「对齐」的充要条件是
**用同一个 policy、同一个公式、同一个误差量**：

```rust
enter_distance()          == config.policy.enter_distance(error_units)          // 恒等
selector_error_units()    == cluster.error_units()                              // 声明值回读
selector_enter_distance() == cluster.enter_distance()                            // 声明值回读
```

`switch_distance_follows_the_cluster_error_model` 断言：**level-1 簇**上
`proxy.enter_distance() == node.enter_distance()`（逐项相等，夹具中 5 个 level-1 簇全部命中）；
更深层的节点上 `proxy.error_units() >= node.error_units()`，因此
`proxy.enter_distance() >= node.enter_distance()`。

后者是严格的不等式而非等式，理由：节点 `error = radius(node) - max(child cluster radius)`，
而代理 `error = radius(node) - max(leaf radius)`；每个子簇的半径不小于其成员叶的半径
（子簇包围盒包含成员叶包围盒），故 `max(child radius) >= max(leaf radius)`，于是
代理误差 **大于等于** 节点声明误差。方向是安全的：代理不会比声明**更早**被切换，
最坏情况是比声明稍晚（更保守、更远才切），不会出现「选择器说可以切、视觉却已穿帮」。

## 7. 四维预算（分配前检查，差一即拒）

| 维度 | `required` | 精度 |
| --- | --- | --- |
| `Vertices` | `PROXY_VERTEX_COUNT = 8` | 精确 |
| `Indices` | `PROXY_INDEX_COUNT = 36` | 精确 |
| `Bytes` | `40 + 8*20 + 36*4 + 8 = 352` | 精确（头部 40 = cluster 8 + level 4 + 成员数 4 + bounds 24；顶点记录 20 = pos 12 + normal 4 + uv 4；索引 4；尾部 hash 8） |
| `Work` | `4*leaves + 8*1 + 1*8 + 1*36 = 4N + 52` | 精确（`HlodProxyWork::units()`） |

判定顺序固定为 `Vertices → Indices → Bytes → Work`，多个维度同时不足时报告的错误种类
可复现。四项都在**第一次分配之前**判定（`check_budget` 之后才 `Vec::with_capacity`），
并且 `required` 是封闭公式而非估计值，所以「差一即拒」成立：
`each_budget_axis_rejects_one_unit_short` 对四轴各做一次 `limit = required - 1` 的构建，
断言被拒且 `required`/`limit` 与实际值逐项相等。

成员数量上限 `max_leaves` 放在 `HlodProxyConfig`（不是预算）里：它是**语义**上限
（一个代理不该替代任意多叶），而预算是**资源**上限。

## 8. 确定性

- 全整数：位置 `[i32;3]`、法线 `[i8;3]`（量化后的角方向）、uv `[u16;2]`。
- **叶顺序无关**：`union` 的折叠是 min/max（幂等、可交换、可结合），`max_leaf_radius` 是
  max（同理），`coverage` 是 `min over members`（对称），成员 id 表来自 `cluster.members()`
  （已升序）。输出与哈希只依赖这三者的结果，与迭代顺序无关。测试
  `member_order_does_not_change_the_bytes` 用原序、逆序、旋转序三次构建并逐字节比较
  `encode()`。
- 哈希：FNV-1a 逐字节（与 `hlod_cluster.rs` 同一常量），混入 `identity_seed`、cluster id、
  level、成员数、union 六轴、每个顶点/索引、三个误差量与 policy 五字段，因此「同几何不同
  选择策略」也能区分。
- 浮点只出现在**接缝** `to_proxy_geometry()`：`i32 → f32` 在 `|v| <= 2^24` 内是精确的
  （IEEE 就近舍入不改值，世界坐标以单位计远小于该界）；`uv` 只取 `0`/`65535` 映射到
  `0.0`/`1.0`；法线使用与 `hlod_bake.rs` 相同的 `0.577_350_26` 字面量，不经平台
  `fma`/`sqrt`。因此该接缝逐位可复现，`float_seam_matches_the_integer_mesh` 断言
  `to_bits()` 相等。
- 序列化：`encode()` 小端定长，头部 + 8 条顶点记录 + 36 个索引 + 尾部 hash，
  `encoding_layout_matches_the_declared_sizes` 反向解析校验每一段偏移与 padding。

## 9. 证据

夹具：4×4 网格、`STEP=10`、`LEAF_SIZE=8`、16 个叶，`HlodClusterConfig::new(2,4,2, …)`。
实测该夹具的分区是 **5 个 level-1 簇（各 3 成员）+ 2 个 level-2 根（9 与 7 成员）= 7 个簇**。

| 指标 | 单代理 | 7 个代理合计 | 被取代的叶侧 |
| --- | --- | --- | --- |
| 顶点 | 8 | 56 | 16 叶 × 8 = 128 |
| 索引 | 36 | 252 | 16 × 36 = 576 |
| 字节 | 352 | 2 464 | 16 × 352 = 5 632 |
| work | 64 / 88 / 80 | 488 | — |
| draw call | 1 | 7（两个根只需 2） | 16 |

两个根足以覆盖全部 16 叶：**16 draw → 2 draw**，字节 5 632 → 704，顶点 128 → 16。

真实测试输出（`CARGO_TARGET_DIR=/private/tmp/prism-t-hpm CARGO_PROFILE_DEV_DEBUG=0
CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=3 cargo test -p prism_world_residency --offline`）：

```
running 188 tests
test result: ok. 188 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.24s
```

188 = 基线 168 + 本模块 20；`cargo fmt -p prism_world_residency -- --check` 退出 0；
`cargo clippy -p prism_world_residency --offline --all-targets` 对本模块新增文件 0 告警。

20 项测试覆盖：逐字节一致、顺序无关、包围盒包住成员与其内部、层级上界单调、
四维各减一被拒、与选择器误差模型一致（含 level-1 等值）、屏幕预算边界
（早一单位被拒、实测值刚好通过）、policy 下限夹紧、零体积成员、外来/截断叶集、
越界成员、成员数上限、7 种非法配置、三角绕序、编码布局、浮点接缝、draw 计数、
洞只会变小、夹具全簇可构建、夹具契约。

## 10. 未完成边界

- **不做网格抽稀**：叶只有包围盒与 `content_hash`，没有顶点流；真正的 decimation/QEM
  需要上游提供叶的几何，属另一层（资源烘焙侧）的工作。本模块的「简化」是包围盒折叠，
  已用 §4 的单调性论证代替「洞不扩大」的证明。
- **不接入调用点**：`hlod_streaming.rs` 与 `hlod_bake.rs` 未改动；把代理送进
  `HlodProxyRecord`/`bake_hlod` 属于渲染接线，且 `hlod_bake` 的 `HlodProxyRecord` 是
  f32 记录，需要一次显式的 `to_proxy_geometry()` 桥接（本模块已提供）。
- **屏幕判据是毫单位级**：`screen_error_milli` 只做整数投影，不含真实 FOV/分辨率/
  mip 采样；像素级验证需要渲染侧实测，不在 CPU 切片内。
- **`coverage_units` 是上界不是精确值**（多成员时左端可能偏大），因此
  `is_screen_aligned()` 可能保守地返回 false；这是有意的安全方向。
- `to_proxy_geometry()` 在 `|v| > 2^24` 时不再保证逐位精确（世界以单位计无此风险，
  但接口未对此设限，见文档注释）。
- 空 cluster 直接报 `EmptyCluster`，不返回空网格：调用方若想跳过该簇，应在调用前判断。
