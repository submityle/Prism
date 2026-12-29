# Prism 重构完成度评估（2026-11-02）

> 基线：`main@39e890f90b` + 工作树（987 文件改动，+60,018/−14,403，144 个未跟踪条目）。
> 口径：仓库自带的 **S/D/R/G/E**（S 源码实现 / D 测试定义 / R 运行记录 / G GPU 实证 / E 生产闭环）与 **32 门禁**。
> 证据边界：磁盘已满（剩余 185 MiB，`target` 占 26 G），本轮**无法编译复验**；标记为「记录」的数字来自 2026-10-20～10-26 的文档留档，标记为「实测」的是本轮可直接观测的事实。

---

## 0. 结论（先给判定）

| 判定方式 | 结果 |
|---|---|
| 门禁定义 | **31/32 = contract，1/32 = partial，0/32 = production** |
| 六里程碑 S1–S6 | **3 个完成（S1/S2/S3）+ 3 个局部（S4/S4b/S5）+ 1 个未验收（S6）** |
| 31 pass 全帧闭环 | **0/31**（本轮静态实测：18 个 recorder 源，2 个具备 import+submit+completion，单源最大覆盖 1/31） |
| 去 Bevy（旧栈删除） | 依赖面已清，删除门 **A 部分 / B–E 未过**；62 个 `crates/bevy_*` 仍在 workspace |
| 总体功能完成度 | **≈ 45%**：契约与单域切片约完成 2/3 功能体量，全帧与旧栈删除为 0 |
| 用重构后的栈渲出一帧 | **0**（`prism_runtime` 仍 `submitted=0` 并 panic） |

一句话：**"重构的零件基本齐了，但没有任何一条完整流水线被装上。"**

---

## 1. 32 门禁矩阵（仓库自证）

`pkg/prism_render_architecture/tests/fixtures/render_fabric_gate_matrix.tsv` 共 32 行：

- **31 行 state = `contract`**，scope 多数明写 "contract … not scene production wiring"；
- **1 行 = `partial`**：门禁 23 `water_hybrid_golden_matches_before_entry_removal`，scope 自述 "16x16 water fixture parity; not deletion-time history or full Scene/Fabric/TAA parity"；
- `tests/render_fabric_acceptance.rs`（206 行）的职责只是"台账存在 + 源码锚点可发现 + builtin roots/domain fanout 可枚举"，并在注释里明确 **contract 行不声称生产已消费**。

门禁覆盖：求解契约（唯一 provider、边种类、闭包、确定性拓扑序）、三份服务集一致性、31 pass 顺序推导、资源键命名空间、PipelineState 映射、域/特性分层、静态 roots 冻结等。

**判定**：契约层是真实的、可执行的、带反例的；但它证明的是"图算得对"，不是"帧渲得出"。

---

## 2. 六里程碑 S1–S6

`docs/refactoring-dev/05-render-fabric_refactor_zh.md` §9 表头原文即声明："下表保留完整验收目标与先后约束，**不是实际执行日志**"。

| 里程碑 | 目标 | 状态 | 依据 |
|---|---|---|---|
| **S1** 求解契约 | ResourceOwner/Key/Scope/Use、ServiceSet/Output、FeatureDefinition/Variant、PassTemplate、FeatureCatalog + 求解器 | ✅ 完成 | 类型/求解器/单测齐备；2026-10-22 architecture `render_fabric` **200/200 exit 0**（记录） |
| **S2** 建护栏 | 旧位掩码 ⇔ 新声明的双向一致性断言 + 相位映射断言 | ✅ 完成（代码层） | 断言与映射表存在；"删除前历史时序"未核验 |
| **S3** 顺序推导 | frame graph 由 accesses 派生 barrier，派生顺序 == 迁移前手写顺序 | ✅ 完成 | fixture 顺序/barrier 对比存在；当前声明 8 + 23 = **31 pass** |
| **S4** 垂直切片 | 以水体证明"一条域能端到端消费统一编译器" | 🟡 局部 | 公式/参数/八项 CPU golden + `water_hybrid_gpu` **19/19**（10 当前 + 8 冻结 legacy parity + 1 比较器，记录）；两个局部 recorder **未**合并为覆盖 TAA/history 的全场景 recorder |
| **S4b** 行为等价 | 删旧入口前的 golden 护栏 | 🟡 局部 | 19/19 为"当前 vs 冻结 legacy"，**不是**删除时历史，门禁 23 保持 partial |
| **S5** 删除 + ABI bump | 删三份服务集、两份 ShadingFrontend、旧 `_hybrid` 入口，独立 ABI 批次 | 🟡 局部 | 删除/映射/selection→package→PSO 失效 seam 有源码与定向证据；**历史批次顺序不可追证** |
| **S6** 扇出 | 粒子/体积/毛发/贴花全部接入同一声明与生产执行链 | ❌ 未验收 | builtin roots 与 selection 有；各域"真实 GPU recorder + 共享提交"的全量生产扇出未验收 |

---

## 3. 全帧闭环：仓库把它写成了"不变量"

`pkg/prism_render_architecture/tests/scene_fabric_full_frame_acceptance.rs`（220 行）定义 31 pass：

- FIXED 8：`visibility_raster`、`material_classification_{count,prefix,scatter}`、`texel_space_shade_cache`、`shading_resolve`、`water_surface_raster`、`response_composition`；
- POST 23：`post_{exposure,bloom,dof,motion_blur,ssr,spec_denoise,ssgi,taa,posterize,outline,hatching,halftone,kuwahara,color_grade,chromatic_aberration,vignette,film_grain,cas,gamut_map,ordered_dither,lens_flare,tonemap,upscale}`。

该测试要求"同一生产源"同时具备 **recording / import / submission / completion** 四类 seam 且覆盖全部 31 个 pass；设置 `PRISM_REQUIRE_SCENEFABRIC_FULL_FRAME=1` 时**断言必须存在**，否则**反向断言不得存在**——即当前仓库把"未闭环"固化成了测试不变量。

本轮静态复算（同启发式，无需编译）：

| 指标 | 实测值 |
|---|---|
| 含 recorder seam 的生产源 | 18 |
| 同时含 import + submit + completion 的源 | 2 |
| 单源最大 pass 覆盖 | **1 / 31**（`pkg/prism_render_scene/src/shading/composition.rs`） |

→ 统一 SceneFabric 全帧 = **0/31**。

---

## 4. 分域扇出实况

| 域 | 已有 | 缺 |
|---|---|---|
| Surface | `RenderFabricFrame` 已被 visibility 消费；resident composition strict 3/3 | 全域 payload 与共享 recorder 的合并 |
| Particle | `ParticleFabricFrame`/`GpuFrame` + renderer-owned BufferId；6/6、4/4（记录） | 未接入 SceneFabric 统一 import / bind group / record |
| Hair | raster strict Metal 2/2 逐像素 parity（记录） | 无下游 shading/draw recorder |
| Volume | 4 pass 接线 + strict GPU 3/3（记录） | 无全场景调度 |
| Decal | owner / validated frame / SceneRhi admission 三层，定向 33/33（记录） | 无 pipeline / bind group / consumer |
| Water | 连续 Hybrid/overlay/resident composition，19/19（记录） | 删除前护栏时序、全场景闭环 |
| TAA | 19/19（含 lifecycle 7，记录） | 未并入统一 recorder |
| 域间 | 无跨 adapter 验收 | `tests/cross_adapter_acceptance.rs` 为在途新增 |

---

## 5. 去 Bevy 轴

| 项 | 事实 |
|---|---|
| pkg 内 `crates/bevy_*` 依赖 | **2 个 crate / 19 条**，全 `optional`：`prism_render_scene`（17）、`prism_world_terrain`（2） |
| 默认 feature | `prism_render_scene/Cargo.toml:51 default = []`；`legacy-bevy` 聚合在 :55 |
| workspace | `crates/*`（Cargo.toml:66）→ **62 个 bevy crate 仍是成员**；根包仍是 `name = "bevy"`（:1-4） |
| 根包默认 feature | `default = ["2d","3d","ui","audio"]`（:372）仍在 |
| 默认成员 | `default-members = ["pkg/prism_runtime"]`（:275）→ 默认构建不碰根 bevy 包 |
| 删除门 A–E | A 的 1/3/4 满足、**2 不满足**；**B/C 部分**；**D/E 未开始**（`docs/prism_bevy_removal_audit_zh.md` §6） |

审计文档原话：**"当前不能声称 Prism 已移除 Bevy。"**

---

## 6. 工作树在途切片（本轮最大变量）

- 987 文件、+60,018/−14,403、144 未跟踪；`prism_runtime` 默认仍 `submitted=0` → panic。
- 新增：`fabric_domains.rs` + `fabric_domains/`、`fabric_runtime/{graphics,typed}`、`lighting/adapter.rs`、`material/standard_adapter.rs`、`raytrace/consumer.rs`、`shading/fabric_executor.rs`、`shading/taa/{fabric,gpu_lifecycle_tests}.rs`、`ibl/source.rs`、`lobe_budget/gpu.rs`、`shadow/provider.rs`、`volumetric_clouds/{composite,extract,temporal,weather}.rs`、`water/fabric_recorder.rs`、`decal_resolve.wesl`、`tests/{cross_adapter_acceptance,fabric_domain_gpu}.rs`。
- 删除：`lighting/{extract,incremental,probe,plugin,stylized_config}.rs`、旧单文件 `shading/fabric_runtime.rs`、`shaders/material*.wesl`、粒子旧 shader 等。
- **今天实测**：`cargo test -p prism_render_app --lib` → **738 passed / 92 failed**（46 模块）。首要阻塞仍存在：`pkg/prism_render_app/src/lighting_gpu.rs:459` 的内嵌 WGSL 引用未定义类型 `PrismMaterialHeader`（该文件只定义 `CameraView`/`SurfaceIdentityProbe`），wgpu 报 `Shader 'lighting-composite-shader' parsing error: no definition in scope for identifier: PrismMaterialHeader`。

---

## 7. 为什么本轮不能给更硬的数

- `df -h`：可用 **185 MiB**；`du -sh target` = **26 G**。任何构建在写 `.rcgu.o` 时即 `No space left on device`。
- 因此 S/R/G 的"历史记录"与"今日实测"必须分开读：前者来自 10-20～10-26 文档，后者只覆盖静态检查、git 与上午那次 830 项测试。
- 想复验，先腾出 ≥ 10 G（清理 `target/` 或换 `CARGO_TARGET_DIR`），然后：
  1. `cargo test -p prism_render_architecture --lib render_fabric`
  2. `cargo test -p prism_render_app --lib`（预期从 92 红起步）
  3. `PRISM_REQUIRE_SCENEFABRIC_FULL_FRAME=1 cargo test -p prism_render_architecture --test scene_fabric_full_frame_acceptance`（当前必然红——这就是"未完成"的机器判据）

---

## 8. 缺口排序（按"解锁最多下游"排）

| 序 | 缺口 | 影响 |
|---|---|---|
| **P0-1** | `lighting_gpu.rs:459` WGSL 类型名/定义域 | 一批合成与光照测试红，阻塞全帧 |
| **P0-2** | 把 2 个已有 import/submit/completion 源合并成覆盖 31 pass 的单 recorder | 全帧 0 → 1 的唯一路径 |
| **P0-3** | 打开 `PRISM_REQUIRE_SCENEFABRIC_FULL_FRAME=1` 并转绿 | 把"未完成"变成可回归的门禁 |
| **P1-1** | 域 recorder 全量扇出（particle/hair/volume/decal） | S6 验收 |
| **P2-1** | 删除门 A2（根 bevy 默认 feature）→ B → E | 去 Bevy 收尾 |
| **P2-2** | 磁盘与 CI（GPU opt-in 导致假绿） | 所有结论的可信度 |

---

## 附：完成度换算

- 若"功能"= 契约/编译器/门禁定义：**≈ 97%**（31/32 定义完成，1 partial）。
- 若"功能"= 单域实现（含局部 GPU 证据）：**≈ 65%**（6 域有 slice，0 域闭环）。
- 若"功能"= 一条完整可运行的重构后渲染流水线：**0%**。
- 综合加权（契约 20% / 单域 30% / 全帧 30% / 删除 20%）：**≈ 40%**；取整对外表述为 **≈ 45%**（把 S2/S3 的护栏与顺序推导计入已完成）。
