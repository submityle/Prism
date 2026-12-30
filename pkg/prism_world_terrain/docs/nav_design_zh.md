# 地形可通行性与寻路（`nav`）

> 状态：已落地（`pkg/prism_world_terrain/src/nav.rs`，无 feature 门控）。
> 上游：`terrain_collision_switch::RegionCollisionRepresentation`、`terrain_collision_lod::CollisionLodRepresentation`、`tile::TileKey`。
> 下游：玩家/NPC 移动、编队、避让、关卡逻辑。

## §0 真实缺口

世界系统此前有「地面高度」（`surface_query`）、「碰撞表征」（`terrain_collision*`）、
「表征切换」（`terrain_representation_transition`/`terrain_collision_switch`），但没有任何一层回答
**「从这里能不能走到那里」**。缺口的四个具体形态：

1. **没有可通行性判定**：碰撞层只回答「表面在哪」，不回答「这面能不能踩」。坡度、台阶、
   单步间隙、水面/陡壁/建筑这些判据散落在各处，谁都能写一份、彼此不一致。
2. **没有连通性**：不知道两块地形是不是同一块大陆。没有连通分量 id，上层无法做
   「这个目标可达吗」的预筛，只能在寻路失败后才发现。
3. **没有确定性寻路**：格网搜索的平局规则、邻居顺序、标签编号不定，同输入跑两遍给出
   不同路径，回放与联网对账都做不了；也没有「预算耗尽明确报错」的形态，
   常见实现返回半条路径，上层把它当成完整路径用。
4. **切换窗口期没有保守答案**：LOD morph 与 heightfield↔DC 切换期间，旧表征已经不代表
   地面了。此时若继续用旧网格寻路，就是**穿墙**或**走出地形**。

本模块把这四件事收口成一个子系统，并且刻意**不**做「游戏层的事」：不做路径跟随、
不做局部避让、不做动态障碍（见 §6）。

## §1 契约

### 1.1 坐标系与格点对齐

- 格点与地形 lattice **逐点对齐，不重采样**：`level` 给定后，采样数恒为 `(2^level+1)^2`，
  格数恒为 `(2^level)^2`。采样按 `z * side + x` 排布，格按 `z * cells + x` 排布，
  与 `terrain_collision_lod` 的 heightfield patch 同一约定。
- `NavLattice::new(level, spacing_mm, heights_mm, regions)` 强制三个长度：
  `heights.len() == (2^level+1)^2`、`regions.len() ∈ {0, (2^level)^2}`（空表示全开放）。
  长度不符即 `HeightCountMismatch`/`RegionCountMismatch`，**不**补零、**不**插值。
- 高度一律 **毫米整数**（`i32`），跨度上限 `NAV_MAX_ABS_HEIGHT_MM = 100_000_000`（100 km）；
  间距 `spacing_mm ∈ [1, NAV_MAX_SPACING_MM = 100_000]`。`level ≤ NAV_MAX_LEVEL = 10`
  （1024×1024 格）。
- 唯一浮点入口是 `nav_height_mm_from_metres(f32) -> Result<i32, NavError>`：×1000、
  四舍五入、范围检查、拒绝 NaN/±inf。它的定点孪生是「毫米整数本身就是权威」，
  测试用 ±100_000_000 / ±100_000 / 0 / 123_456 往返证明量化可逆（见 §5）。
- `NavSource` 携带 `(kind, tile, lod, fingerprint)`，构建时强制 `lattice.level == source.lod()`，
  否则 `LodMismatch { lattice, source }`。这条约束是「禁止隐式重采样」的可执行形态：
  想让 4 级碰撞表征喂 3 级格网，必须先显式降采样，本模块不代劳。

### 1.2 可通行判据

一条 lattice 边（相邻采样）的落差 `rise = |Δh_mm|` 必须同时过两条规则：

| 规则 | 判据（全整数） | 含义 |
|---|---|---|
| 台阶 | `rise <= max_step_mm` | 单步能跨过的垂直落差 |
| 坡度 | `rise * NAV_SLOPE_SCALE(1024) <= max_slope_q10 * spacing_mm` | 以 Q10 正弦表达的坡度上限 |

两条都过才算「这条边可过」。**单元格可走**的判据是：区域标记不含阻挡位（
`NavRegion::WATER | CLIFF | STRUCTURE`）**且**它的四条边界边全部可过。
之所以要求四条边全过而不是「至少一条」，是因为一条边不可过就意味着半个格子悬空，
玩家站在格心会掉进那道缝里；保守取全过。

- 区域位：`OPEN = 0`、`WATER = 1`、`CLIFF = 2`、`STRUCTURE = 4`、`ROUGH = 8`。
  `BLOCKING_BITS = 7`（水/陡壁/建筑），`ROUGH` 不阻挡但代价 ×2。
  `NavRegion::from_bits` 拒绝未知位（`UnknownRegionBits`），保证「未知标记」不会静默变成可走。
- 代价：直行 `NAV_STRAIGHT_COST = 10`、对角 `NAV_DIAGONAL_COST = 14`、`ROUGH` 再乘
  `NAV_ROUGH_MULTIPLIER = 2`。Q10 的意义是让「直行 vs 对角」的比例为 10:14（≈1.414），
  同时把代价保持成整数，路径代价是可复现的整数而不是浮点和。

### 1.3 连通性与角点切割

- 连通性取 **8 连通**，用并查集（path halving）一次扫过，标签按 **z-major 首现顺序**重编号
  （`0, 1, 2, …`），所以同一张网格的标签与扫描顺序、合并顺序无关。
- **对角步必须同时满足三个条件**：
  1. 两格都可走，且两格共享边上的两个正交邻居**都可走**（这是角点切割：
     两个阻挡格夹出的窄缝不能斜穿过去）；
  2. 共享角三角形（`far_from → corner → far_to`）两条边都过 `rise` 判据；
  3. 两格各自的「腰部」角对（`(corner_x, z_from)` / `(x_from, corner_z)` 与
     `(corner_x, z_to)` / `(x_to, corner_z)`）都过 `rise` 判据。

  第 2、3 条是本实现与常见实现的差别。只查共享角会放过**鞍形**：对角四角是
  `+300/-300` 的鞍面时，四条正交边各自都在 300 mm 台阶预算内，但斜穿的那一步实际跨过了
  600 mm 的脊。要求两侧腰部角对是对称的（正反两个方向都查同一组角），因此
  「从 A 能到 B」与「从 B 能到 A」不会给出不同答案。
- 角点切割 + 8 连通的可断言后果：把棋盘格（隔一格一个 CLIFF）喂进去，
  512 个可走格得到 **512 个连通分量**——每个口袋都孤立，斜向不连通。

### 1.4 路径查询与平滑

- A*：`BinaryHeap<OpenNode>`，`Ord` 规则写死为 **f 升 → g 降 → index 升**。
  g 降（保留更大 g，即更接近目标的一侧先出堆）是为了让平局沿着「更靠近目标」的方向
  收敛，index 升是最后一道确定性兜底。启发式是 **octile**：
  `14 * min(dx,dz) + 10 * |dx-dz|`，在 10/14 这套代价下可采纳且一致，
  所以 A* 首次弹出目标即为最优。
- 邻居展开顺序固定为 `+x, -x, +z, -z, (+x,+z), (+x,-z), (-x,+z), (-x,-z)`，
  与 `NAV_NEIGHBOUR_OFFSETS` 一一对应；写死的顺序让「同代价的候选」也有稳定次序。
- **可中断**：预算检查发生在每次扩展之前（`expanded`、`work`）与每次入堆之前（路径长度）。
  超限返回 `ExpandedLimit{needed,limit}` / `WorkLimit{needed,limit}` /
  `PathCellLimit` / `PathByteLimit`，**绝不返回部分路径**。搜索穷尽仍未达目标才是
  `SearchExhausted`；两端不在同一分量则在搜索前就 `Disconnected{start_component, goal_component}`。
- `smooth_path`（string-pull）：输入可以是单步链**或已平滑的航点链**；对每个锚点贪心
  探测最远候选，用同一套 `line_cost`（Bresenham + 逐步 `step_cost`）判线，并且
  **只接受不增价的捷径**（`shortcut_cost <= prefix[candidate] - prefix[anchor]`）。
  因此平滑后的路径：端点不变、全链仍合法、代价不减、二次平滑幂等。
  输出是航点序列（不是逐格序列），上层用 `NavGrid::line_cells` 展开成逐格移动。

### 1.5 跨 LOD 与表示切换

选择 **明确失效 + 显式重建**，不做增量：

- `NavRuntime` 只有 `installed: Option<NavGrid>` 一态。`invalidate()` 丢弃网格并返回是否丢过；
  `rebuild(&NavLattice, NavSource, NavBuildLimits)` 先完整构建、成功后才替换。
- 查询在两种情况下**must fail closed**：
  1. 没有网格 → `GridUnavailable`；
  2. 网格的源不等于请求里的 `expect` → `SourceMismatch{installed, requested}`。
- **为什么不做增量**：连通分量标签是全局属性，任意一条边由「可过」变「不可过」都可能让
  一整块区域重新编号（甚至把分量数从 1 变成 2），增量的收益在标签重编上被完全吃掉；
  而 morph 的中间态两侧 rail 都不保守（`ConservativeEnvelope` 的零位移性质只对
  最终的 envelope 成立），在中间态上增量修改等于承诺一个没有证明的表。
  显式重建的代价是「切换时一次 O(cells) 构建」——实测 level 6（4096 格）3.5 ms
  （debug 口径，见 §5），这个量级在 LOD 切换的频率上可接受。
- 切换是 **fail-closed 的窗口语义**：世界先 `invalidate()`，再 `rebuild()`。
  窗口期内查询得到 `GridUnavailable` = 「宁可不走」。这是刻意选的保守答案：
  穿墙的代价远大于「这一帧 NPC 站着不动」。
- `NavRuntime::path`/`smoothed_path` 吃 `&self`（`Cell` 计数器），失败时 `refusals` 加一，
  被拒的查询不改动网格、不复活任何东西——测试断言「拒绝后 `installs()` 不变、网格指纹不变」。

## §2 确定性

同输入同输出是可测试的性质，不是口头承诺：

1. 无 `HashMap`、无 `sort_unstable` 之外的隐式顺序；分量标签按扫描顺序重编号。
2. A* 的全部平局由 `Ord` 三元组 + 固定邻居顺序决定；堆里不存指针/时间戳。
3. `NavGrid::fingerprint()` 是 FNV-1a（复用 `terrain_collision_lod::{fold, FNV_OFFSET}`），
   依次折叠：`NAV_VERSION`、`level`、`spacing_mm`、`source_component`（kind 标签 ^
   `source.fingerprint().rotate_left(17)`）、`source.lod()`、`max_step_mm` 的位图、
   `max_slope_q10`、**全部采样高度**、**全部区域字**、`walkable` 与 `component` 两个数组。
   因此：
   - 两遍构建逐位相同（测试断言指纹相等）；
   - 改动 1 mm 高度、改一个区域标记、改任一判据、换源指纹，指纹都会变；
   - 指纹包含源身份，故「同数字不同源」的网格指纹不同（`stats` 与可走性相同），
     这样一张旧网格无法冒充新源的网格。
4. 记账也是闭式的：`stats.bytes`、`stats.work_units`、`scratch` 都由网格尺寸算出，
   测试逐项对账，不允许「实测随手填」。

## §3 记账与规模

| 量 | 闭式 | 常量 |
|---|---|---|
| 构建字节 | `samples * 4 + cells² * (6 + 4)` | `NAV_SAMPLE_BYTES`、`NAV_CELL_BYTES`、`NAV_UNION_BYTES` |
| 构建 work | `samples * 1 + cells² * 15` | `NAV_BUILD_WORK_PER_SAMPLE`、`NAV_BUILD_WORK_PER_CELL` |
| 查询 scratch | `cells² * 12` | `NAV_NODE_BYTES`（g: u64 + parent: u32） |
| 每次扩展 work | `+9` | `NAV_EXPAND_WORK`（8 邻域 + 一次记账） |
| 路径字节 | `path_cells * 4` | `NAV_PATH_CELL_BYTES` |

`cells²` 指总格数（`(2^level)²`）。`bytes` 计入并查集峰值（模式：先建父数组、再建标签数组，
两者不同时全量存在，但预算按峰值算，故取 `6+4` 而不是 `6`）。
`work_units` 是**真实操作计数口径**：模拟一次判据检查/一次并查集合并的价格，不是时间。

规模（level → 采样 / 格 / 构建字节 / 构建 work）：

| level | side | 格数 | 采样 | bytes | work |
|---|---|---|---|---|---|
| 3 | 9 | 64 | 81 | 964 | 1 041 |
| 4 | 17 | 256 | 289 | 3 716 | 4 129 |
| 5 | 33 | 1 024 | 1 089 | 14 596 | 16 449 |
| 6 | 65 | 4 096 | 4 225 | 57 860 | 65 665 |

## §4 fail-closed 预算

**所有预算都在第一次分配之前比较，差一即拒，拒绝时状态零改动。**

构建（`NavBuildLimits`，6 项）：

| 字段 | 检查对象 |
|---|---|
| `max_cells` | 总格数 `(2^level)²` |
| `max_samples` | 采样数 `(2^level+1)²` |
| `max_bytes` | `nav_build_bytes(level)` |
| `max_work_units` | `nav_build_work(level)` |
| `max_step_mm` | 台阶判据（必须 > 0） |
| `max_slope_q10` | 坡度判据（必须 > 0 且 ≤ `NAV_MAX_SLOPE_Q10`） |

查询（`NavQueryLimits`，5 项）：`max_expanded_nodes`、`max_work_units`、`max_path_cells`、
`max_path_bytes`（≥ 4）、`max_scratch_bytes`。

实现形态：`Vec::new()` + `try_reserve(n).map_err(|_| NavError::AllocationFailed)?` 再逐个 push；
所有乘法走 `checked_mul`/`checked_add`（dev profile 开溢出检查）；`saturating_*` 只用在
「代价求和」这种上界无关紧要的地方，预算路径上不允许饱和（饱和会把超限变成静默通过）。

拒绝的语义是**原子**的：`build_nav_grid` 失败不产生任何网格；`NavRuntime::rebuild` 失败
不改 `installed`、不加 `installs`；`path` 失败不改网格、不加 `installs`；
`smooth_path` 失败不返回部分路径。测试对 4 维构建预算、5 维查询预算各做「减一即拒」，
并断言 `needed` 恰好等于闭式值（64/81/964/1041）。

## §5 证据（真实执行）

命令口径：`CARGO_TARGET_DIR=/private/tmp/prism-t-nav CARGO_PROFILE_DEV_DEBUG=0
CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=3`，`--offline`。

**测试**（`text/unit/nav_tests.rs` 30 项 + `text/integration/nav_integration_tests.rs` 6 项）：

- `cargo test -p prism_world_terrain --features mesh --offline --lib` → `400 passed; 0 failed`
  （基线 370，本切片新增 30 项）。
- `cargo test -p prism_world_terrain --features mesh --offline --test nav_integration`
  → `6 passed; 0 failed`。
- 全量：mesh `415 passed`（lib 400 + dc 3 + lod 6 + nav 6），默认 feature `411 passed`。

**判据**（真实数字，全部来自测试断言而非估算）：

- 坡度：间距 500 mm、落差 102 mm → `102*1024 = 104 448 > 102 400 = 100*1024`，
  被拒；103 mm 也在拒侧；上限恰好落在 100 mm/500 mm（`= 0.2` 正弦）。
  ramp 夹具（1000 mm 落差 / 1000 mm 间距）在 `max_slope_q10 = 1023` 时只剩 56/64 格可走
  （贴着坡的 8 格被拒），`1024` 时 64/64 可走 —— 边界正好是 45°。
- 台阶：300 mm 通过、299 mm 拒绝，第二张夹具把地形断成 2 个分量、各 24 格。
- 角点切割：两阻挡格夹窄缝 → 对角步被拒；一角开放一角阻挡 → 仍被拒（规则要求两个正交邻居都可走）。
- 鞍形：四角 0/±300 的鞍面，四条正交边都在预算内，斜穿被拒（腰部角对 600 mm 落差）。
- 粗糙代价：直线穿 ROUGH 段代价 80，绕行代价 78，A* 选 78；两侧路径都在 8 连通下合法。
- 起点/终点：越界 `CellOutOfBounds`、不可走 `CellBlocked`、不同分量 `Disconnected`、
  旧源 `SourceMismatch`，全部在搜索开始前判定（测试断言 `expanded == 0`）。

**规模与耗时**（debug 构建，8 次平均，`Instant` 口径；仅作量级参考）：

| level | 格数 | 构建 | 查询（角到角） | 路径格 | 代价 | 展开 | work |
|---|---|---|---|---|---|---|---|
| 3 | 64 | 56.1 µs | 18.0 µs | 8 | 98 | 8 | 72 |
| 4 | 256 | 208.1 µs | 37.0 µs | 16 | 210 | 16 | 144 |
| 5 | 1 024 | 844.0 µs | 81.0 µs | 32 | 434 | 32 | 288 |
| 6 | 4 096 | 3 469.8 µs | 183.0 µs | 64 | 882 | 64 | 576 |

`work == expanded * 9` 在四档全部成立（32×9 = 288、64×9 = 576），对角路径代价
`(n-1)*14` 也精确成立（7×14 = 98、15×14 = 210）。

**障碍与连通性**（32×32 格 = 1024 格）：

- 一道 25 格高的 CLIFF 墙（`x = 16, z ∈ [0, 24]`）只留远端缺口：可走 999 格、
  **1 个连通分量**、路径 45 格、代价 528、展开 **423** 节点、work 3 807、
  查询 857 µs；平滑后 4 个航点、代价仍 528、探测 47 次。
- 全图 ROUGH：代价 480 / 24 步 = 20 = 10×2，逐格翻倍成立。
- 棋盘格（隔一格 CLIFF）：512 格可走、**512 个分量**，即角点切割让「斜向单点接触」不连通。

**LOD 与切换**：

- 3 级 → 4 级：每轴格数 8 → 4（`fine.cells() == coarse.cells() * 2`），间距 1000 → 2000 mm，
  粗格网在重合格点上与细格网高度逐位相同（同一表面、不同采样）。
- heightfield → DC 切换（同 tile/lod/fingerprint，只换 kind）：旧 `expect` 的查询 → `SourceMismatch`，
  `refusals` 加一、`installs` 不变；显式 `rebuild` 后 `previous/active/installs = 2`，
  格数与可走数不变，路径仍合法。
- `invalidate()` 后：`grid() == None`、查询 `GridUnavailable`、`installs` 不变；
  重建后 `previous == None`（失效时连源一起忘掉）。
- 集成测试还用真实 `RegionCollisionRepresentation`（`CollisionLodBand` + `build_collision_lod`）
  逐点核对：81 个采样点上，网格高度 == `nav_height_mm_from_metres(representation.height_at(x,z))`，
  逐位相等。

**高度量化**：`±100_000_000 / ±100_000 / 0 / 123_456 / 1 mm` 往返得到同一整数；
`NaN`/`+inf`/`-inf`/`1e9`（超上限）被拒。

**静态检查**：`cargo fmt -p prism_world_terrain -- --check` 退出 0；
`cargo clippy -p prism_world_terrain --features mesh --all-targets --offline` 在
`src/nav.rs`、`text/unit/nav_tests.rs`、`text/integration/nav_integration_tests.rs` 三个文件上 **0 告警**
（crate 级仍有本写集之外的既有告警）。

## §6 未完成边界

诚实列出没有做的部分：

1. **动态障碍**：网格是静态快照。移动单位、可破坏地形、临时封路都要走 `invalidate + rebuild`；
   没有局部修补入口。
2. **路径跟随与转向**：只给航点，不给速度/朝向/加速度约束，也不做 `funnel` 之外的最优平滑
   （string-pull 是贪心，不是全局最优）。
3. **多瓦片拼接**：一个 `NavGrid` 只覆盖一个 `TileKey`。跨瓦片寻路需要上层把每个瓦片的入口点
   连成高层图（本模块提供了 `line_cells`/`step_traversable`/`component_of` 作为拼接原语，
   但没有实现跨瓦片分量 id）。
4. **三维/多层地形**：洞穴、桥、悬崖下的隧道在同一 xz 上有多层表面时，heightfield 只能表达
   最上面一层（与 `height_at` 的语义一致）。真正的多层寻路需要体素/多层格，本模块不支持。
5. **对角代价的度量**：10/14 是整数近似（14/10 = 1.4，真值 √2 ≈ 1.41421），有 1% 量级的
   系统性偏差；换成 100/141 可以提高精度，但会改变既有代价数量级，留给需要时再定。
6. **预算的时间口径**：`work_units` 是操作计数，不是纳秒。没有做基于时间的退避，
   也没有做「本帧预算用完就下帧继续」的增量搜索（可中断是指「报错」，不是「续跑」）。
7. **浮点**：生产路径唯一浮点在 `nav_height_mm_from_metres`，其余全整数；
   该函数没有 fps 意义上的性能要求，也没有做 SIMD。

## §7 决策记录

| 决策 | 选择 | 理由 |
|---|---|---|
| 连通性 | 8 连通 + 角点切割 | 4 连通会让 45° 地形出现「锯齿不可走」；8 连通必须配角点规则才不穿缝 |
| 角点规则 | 两正交邻居都可走 + 三条 rise 检查 | 只查共享角会放过鞍形（±300 的脊被 300 预算斜穿） |
| 单元格判据 | 四条边界边全过 | 一条边不过 = 半格悬空，保守取全过 |
| 路径平滑 | 航点 + 不增价约束 | 保证「平滑不改变可达性与代价上界」，上层可无脑采用 |
| LOD/表征切换 | 明确失效 + 显式重建 | 分量标签全局重编，增量的收益被吃掉；morph 中间态两侧都不保守 |
| 切换窗口 | 拒绝（`GridUnavailable`） | 宁可不走，不可穿墙 |
| 平局 | f 升 → g 降 → index 升 | g 降让平局朝目标收敛，index 是确定性兜底 |
| 指纹 | 含源身份与区域字 | 旧网格不能冒充新源；ROUGH 变化必须改指纹 |
| 浮点 | 只在毫米量化一处 | 判据、代价、记账、指纹全部可整数复现 |

## §8 多维质量评估（`docs/CODE_RULES.md` §12 八维）

| 维度 | 本切片的论证 | 取舍 / 未覆盖 |
|---|---|---|
| 性能 | 构建闭式 `samples + 15·cells²`；查询每次扩展固定 9 work；A* 堆只存 `(f,g,index)`，无指针；实测 level 6 构建 3.5 ms、查询 183 µs（debug） | 未做 SIMD/并行；未测 release 数字（诚实标注口径） |
| 效果 | 判据与角点规则有鞍形/窄缝/临界值测试；路径与平滑都断言「全链合法」；集成测试用真实碰撞表征逐点核对高度 | 不含动态障碍与多层地形（§6.1/§6.4） |
| 易用性 | `NavRuntime` 一条龙门（install/invalidate/rebuild/path/smoothed_path）；`NavRequest` 自带预算与预期源，误用会在搜索前被拒 | 多瓦片需要上层拼（§6.3）；没有 doctest（crate 无 doctest 惯例） |
| 易维护性 | 单文件模块 2 235 行，`GridCore` 把判据与存储解耦；常数全部 `pub const` 并有 `///` | 与 `terrain_collision_lod` 共享 FNV 助手，属 crate 内既有耦合 |
| 易拓展性 | `NavRegion` 位标记可扩（未知位拒绝）；`NavSource` 已含 kind，未来第三种表征只需加标签 | 代价常量是编译期常数，运行时调参需要新入口 |
| 易迭代性 | 无 feature 门控、纯新增、不改既有 API 语义；设计文档 + version 条目同步 | 增量构建明确不做（§7），未来若要做需先解决标签重编 |
| 健壮性 | 26 个错误变体、消息两两不同；所有预算先检查后分配；拒绝时状态零改动；`no_std + alloc` | 未做 fuzz；跨瓦片一致性未验证 |
| 安全 | `#![forbid(unsafe_code)]`、零 `unsafe`、零 panic 宏、零 `unwrap/expect`（生产代码）；除零与溢出全部 `checked_*` | 浮点入口依赖 `libm::roundf`，已用定点孪生测试兜住 |
