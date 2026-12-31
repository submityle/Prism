# 驻留阶段适配器（ResidencyStage）设计

本文说明 `pkg/prism_world_frame/src/residency_stage/` 这一片改动：为什么它长这样、失败怎么分类、预算怎么算、
依赖方向为什么这么切，以及实测数字与尚未完成的边界。

## 1. 范围

`WorldFrameStage::ORDER` 的第 6 位 `Residency` 原本只有 `WorldFrameResidency` 的 trait 骨架，没有真正的适配器；
`adapters/residency.rs` 里那个 `HlodResidencyStage` 是「HLOD 选择器 + 帧阶段」的胶水，它把 `plan_work` 声明成
选择器预算的上限，帧内并没有一个可失败、可回滚、可复盘的驻留事务。

本片新增的是**帧层面的驻留事务**：

- `ResidencyStage<B: ResidencyBackend>` 实现 `WorldFrameResidency`，宿主注入一个驻留后端；
- 一帧内所有装载 / 切换 / 释放构成一个事务：要么全提交，要么驻留集逐位不变；
- 四维预算投影（请求、句柄、字节、切换），提交后从后端回读句柄与字节；
- 失败分类映射到 `WorldFrameRollback` 与 `WorldFrameRecovery`；
- 「无空洞」不变量在阶段内部被验证，并在测试里从外部再验一遍；
- 请求排序是簇号全序，两遍同输入逐字段相同。

明确不做：不接 `prism_world_runtime`（见 §5），不改 `region_stage.rs` 的阶段位置语义，不动 `ORDER` 与
`WorldFrameBudget::new` 的参数个数，不给 `Residency` 增加新的 `WorldFrameWorkDimension`。

## 2. 一帧的三段：装载 → 发布 → 释放

```
派生 Derive      纯函数：排序 demand、拒绝不自洽的输入、向后端声明峰值字节
   ↓
装载 Acquire     逐条 acquire；任何一条失败 → 卸载本帧已装载的条目，驻留集回到帧初状态
   ↓
发布 Publish     一次性把显示集替换成本帧的显示集（写入 slot 的 level 与 handle）
   ↓
释放 Release     卸载本帧不再需要的驻留条目；此后失败即「已发布」
```

顺序是这一片的**关键决定**，理由是「拒绝时驻留集逐位不变」：

- 如果先释放再装载，一帧被拒绝时，被放掉的旧句柄再也装不回来，驻留集已经被这次拒绝改动了；
- 先装载后释放，装载失败时只回滚**本帧自己**刚装的东西，旧的显示集与旧的驻留集原封不动；
- 发布是一次性的（在一个循环里改 slot，不中间向外暴露），所以外部永远看不到「旧的已经没了、新的还没来」的中间态。

由此产生一个必须写明的口径代价：**峰值口径**。一帧在装载新 payload、还没释放旧 payload 时，句柄数与字节数是本次
事务的峰值，而不是帧结束时的数量。这是「无空洞」的直接后果——旧的显示集必须持有句柄，直到新的显示集能显示为止。

## 3. 失败模式与分类

| 失败点 | 变体 | `rollback()` | `recovery()` | 驻留集 |
| --- | --- | --- | --- | --- |
| demand 自相矛盾（同簇两条、未知句柄、释放正在显示的句柄） | `DuplicateCluster` / `UnknownHandle` / `ReleaseInUse` | `NothingPublished` | `NextFrame` | 不变 |
| 四维预算投影越界 | `Budget` | `NothingPublished` | `NextFrame` | 不变，且没有任何后端变更调用 |
| 派生阶段后端拒绝声明字节 | `Backend { phase: Derive }` | `NothingPublished` | `NextFrame` | 不变 |
| 装载阶段后端失败 | `Backend { phase: Acquire }` | `NothingPublished` | `NextFrame` | 本帧已装载的回滚，其余不变 |
| 释放阶段后端失败 | `Backend { phase: Release }` | `PublishedRetained { cells: 0, trees: n }` | `NextFrame` | 已发布的显示集保留 |
| 回读超出投影 | `Overspend` | `PublishedRetained { cells: 0, trees: n }` | `HostRepair { stage: Residency }` | 已发布，交宿主修后端 |
| 发布后发现显示槽没有句柄 | `Gap` | `PublishedRetained { cells: 0, trees: n }` | `HostRepair { stage: Residency }` | 已发布，交宿主修 |

分类原则就是任务里的那句话：**写盘（发布）前失败 → `NothingPublished`；已发布后失败 → `PublishedRetained`**。
`NothingPublished` 与「驻留集里原本就有别的簇的 payload」并不冲突：那些 payload 是更早帧的发布，不属于本帧，
本帧确实什么都没发布出去。`published()` 同理，只在本帧已发布时返回 `Some`。

`Gap` 是一条**防御性断言**：按 §2 的顺序，`publish` 只能写入本帧已装载的 key，所以正常路径不可达。它存在是为了
让「显示集里的每个元素都有驻留句柄」这条不变量在代码里被显式检查，而不是靠注释承诺；测试用 `every_adopted_frame_ends_without_a_gap`
从外部反复验证它，并用 `the_gap_variant_classifies_as_a_post_publish_failure` 固定它的分类语义。

`recovery()` 与驱动自己的 `resolve_failure` 对齐：驱动把 `WorldFrameCause::Stage{..}` 映射成 `NextFrame`，本阶段的
`NextFrame` 与之一致；只有需要宿主改后端（超支、空洞）时才是 `HostRepair{stage: Residency}`。

## 4. 预算口径

四维与 `WorldFrameWorkDimension` 的 `Residency` 一维是包含关系：阶段把四维当成**声明**，驱动只看到一维 work。
`plan_work` 返回的 work = 本帧的请求数（装载条数 + 释放条数），派生阶段算出来，不碰后端，因此驱动的预算检查
发生在任何副作用之前；`ResidencyReceipt.work_units` 回读同一个数字，驱动的 overspend 检查因此不会因为口径不同而误报。

| 维度 | 投影（`projected`） | 回读（`actual`） | 来源 |
| --- | --- | --- | --- |
| 请求数 | 装载 + 释放条数 | 同投影（按构造应为同一个数） | 派生 |
| 句柄数 | **峰值**：旧驻留 ∪ 本次 wanted 的条数 | 帧结束时后端 `usage().handles()` | 后端回读 |
| 字节数 | **峰值**：对峰值集合逐条 `declare` 求和 | 帧结束时后端 `usage().bytes()` | 后端回读 |
| 切换数 | 有 level 变化的簇数（含隐藏，`to=None`） | 同投影 | 派生 |

只把「多花」判为 `Overspend`（`actual > declared`）。少花不报错：后端在簇之间共享 payload、或提前释放，
都是优化，把它当失败等于惩罚优化。声明峰值而不是帧末值，也让「装载新、释放旧」这一帧在字节维度上不会无辜超支。

四个维度的越界检查按 `ResidencyDimension::ORDER` 顺序进行，所以同时越界两个维度时每次报的都是同一个，日志可比。

## 5. 依赖方向

仓库的依赖边是 `prism_world_runtime → prism_world_frame`（runtime 依赖 frame），所以 frame **不能**依赖 runtime。
因此本模块不出现 `HlodProvider`、`HlodKey`、`HlodStreamingError` 等类型，只定义纯数据接口：

```rust
pub trait ResidencyBackend {
    type Error: WorldFrameStageError;
    fn declare(&self, key: ResidencyKey) -> Result<u64, Self::Error>;
    fn acquire(&mut self, key: ResidencyKey) -> Result<ResidencyHandle, Self::Error>;
    fn release(&mut self, handle: ResidencyHandle) -> Result<(), Self::Error>;
    fn usage(&self) -> ResidencyUsage;
}
```

`ResidencyKey{cluster, level}` 与 HLOD 的 `(cluster_id, level)` 一一对应，`ResidencyHandle` 是不透明句柄，
`ResidencyUsage` 是回读的两个数字。**适配由 runtime 侧后续接**：在 `prism_world_runtime` 里用一个薄适配器把
`HlodHandleProvider` 包成 `ResidencyBackend`，两边命名与语义已经对齐（`declare` ↔ 该 payload 的字节数，
`acquire` ↔ `load`，`release` ↔ `defer_unload`，`usage` ↔ 句柄数与字节数汇总），不需要在 frame 侧加任何可见性。

模块没有 feature gate：它不链接任何子系统 crate，默认构建就带着它，宿主自己拥有驻留策略时正好直接用它。

## 6. 无空洞证据

不变量：**任一被采纳的帧结束时，显示集里每个 `cluster` 都有驻留句柄，且句柄就是显示槽里记的那个。**

两层证据：

1. 阶段内部 `verify_no_gap` 在发布与释放之后运行，任何「槽还在、句柄没了或被换掉了」都会变成 `Gap` 而不是留到渲染侧；
2. 测试从外部再验：`assert_no_gap` 取 `snapshot()` 的显示集，对每个 `(cluster, level)` 断言
   `stage.handle_of(key).is_some()`（句柄就是阶段内部槽里记的那个，`snapshot()` 的显示集不带句柄，
   所以外部只能验「存在」这一半，句柄一致性由阶段内部的 `verify_no_gap` 验），并在 `every_adopted_frame_ends_without_a_gap` 里跨 5 帧脚本、
   在 `two_runs_over_the_same_demand_produce_identical_reports` 里跨 5 帧脚本、在失败用例里跨失败帧反复检查。

## 7. 确定性

- demand 的请求先按簇号排序再做任何判断，重复簇因此报的总是同一个簇；
- 释放句柄先排序再校验，两个坏句柄报的总是同一个；
- 账本是两个 `BTreeMap`，峰值集合是 `BTreeSet`，切换列表按簇号升序遍历合并后的簇集合；
- 摘要 `digest` 是 FNV-1a 64，覆盖帧号、投影、实际、装载/释放序列、切换序列与回读，顺序固定，因此同输入同摘要。

测试 `two_runs_over_the_same_demand_produce_identical_reports` 用两个独立阶段跑同一脚本，逐字段比较报告与快照；
`the_hosts_request_order_does_not_change_the_plan` 把宿主给的顺序反过来，报告与摘要逐字段相同。

## 8. 实测数字（本机 macOS，offline）

| 命令 | 结果 |
| --- | --- |
| `cargo test -p prism_world_frame --features all --offline` | 99 passed + 1 doctest（基线 63 + 1，新增 36） |
| `cargo test -p prism_world_frame --offline`（默认 feature） | 74 passed + 1 doctest（基线 38 + 1） |
| `cargo test -p prism_world_frame --no-default-features --offline` | 69 passed + 1 doctest（新增 36，其余为既有 5 个目标） |
| `cargo fmt -p prism_world_frame --check` | 零 diff |
| `cargo clippy -p prism_world_frame --features all --offline --no-deps -- -D warnings` | 零告警（含 `--all-targets`） |

新增测试文件 `text/unit/residency_stage.rs` 共 36 项，覆盖：正常一帧提交、稳定帧零请求、level 切换先装后放、
隐藏即释放、显式释放、保留 level、拒绝后驻留集逐位不变（含后端调用计数）、装载失败回滚、装载失败不动显示集、
已发布后释放失败的 rollback、超支回读、四维预算各差一、越界维度顺序、空 demand、未知句柄、重复簇、
释放正在显示的句柄、错误分类矩阵、峰值投影、200 簇全序、驱动 pump 出的 receipt 与拒绝、两遍确定性、宿主顺序无关、
无空洞不变量。

`clippy` 需要 `--no-deps`：不加这个参数时 clippy 会去 lint 依赖 crate，并在本仓既有代码上报错
（`prism_physics_geometry/src/narrow/distance.rs:322`、`prism_render_driver/src/capabilities.rs:57`、
`prism_world_persist/src/log.rs:116`），与本片无关。

## 9. 未完成边界

- **runtime 侧适配器未接**：按 §5，`prism_world_runtime` 里把 HLOD provider 包成 `ResidencyBackend` 的那层薄壳
  不在本片写集内，尚未实现；本片只保证接口与语义已经对齐。
- **`region_stage` 与 residency 的次序**：`Residency` 在 `Stream`/`Region` 之后、`Seal` 之前，本片没有改变这个位置，
  也没有让 region 重建失败参与驻留事务——region 失败走它自己的 rollback 路径。
- **`Gap` 是防御性断言**：正常路径不可达（见 §3），因此没有「构造一个真实空洞」的用例，只有分类语义的固定用例。
- **峰值口径的取舍**：句柄/字节按峰值申报，帧末回读通常小于投影。如果将来某宿主需要「帧末口径」的严格等式，
  需要在后端侧给出「已装载但未显示」的可见性，本片没有做这个扩展。
- **`World`/`SceneTreeLedger` 的驻留绑定**：流式阶段仍由宿主自己实现 `WorldFrameStreaming`，驻留阶段只消费 demand，
  两者的衔接（谁在什么时刻给出 `ResidencyDemand`）由宿主决定，本片没有提供默认实现。
