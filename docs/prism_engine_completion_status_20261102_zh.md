# Prism 引擎功能完成度评估（2026-11-02）

> **基线**：HEAD `39e890f90b`（2026-10-29 05:02 `wire scene fabric coordinator taa composition`）+ 工作树未提交改动（1131 条：971 修改 / 16 删除 / 144 未跟踪；已跟踪文件 +60,018 / −14,403 行）。10-29 之后无新提交，**本报告一律以工作树为准**。
> **性质**：只读审计。除本文件外未改动仓库任何文件。
> **实测环境**：Apple M2 / Metal（wgpu 30.0.1），macOS，8 核。
> **方法**：结构面用自建 Cargo.toml 依赖图（168 个 pkg crate + os-backends，267 个 manifest 文本解析，dev/build 边剔除，optional 边保留并标注过近似）；运行面用真实二进制、`cargo test` 与 `PRISM_*` 硬件开关实跑。

---

## 0. 结论摘要（先看这里）

**一句话**：Prism 现在是「骨架完整、契约严密、测试海量，但船没下水」——168 个 crate / 275.8 万行源码 / 4.77 万个测试，可唯一通用启动器 `prism_runtime` 默认跑不通（仓库自带 Gate A 测试当场红），渲染主链 0 pass / 0 draw；唯一真能开窗出帧的程序是编辑器，而编辑器自带一个 4.8k 行 wgpu 迷你渲染器，**绕过了引擎自己的渲染管线与 ECS runner**。

### 0.1 十项「可运行引擎」DoD（交付就绪判据）

| # | 判据 | 结果 | 证据 |
|---|---|---|---|
| 1 | 引擎启动器能跑通一帧（空场景） | ❌ | `prism_runtime` 默认 `submitted=0 failed=1`，panic `main.rs:16`；Gate A 测试 `headless_native.rs:14` `left:0 right:2` |
| 2 | 渲染主链在真 GPU 出帧（生产入口） | ❌ | 唯一生产入口用 `NullInstance`；`render_app` 线 92/830 测试红 |
| 3 | 场景/相机/材质从 ECS 流到渲染 | ❌ | `MissingVisibilityView` + `MaterialSnapshotUnavailable` |
| 4 | 光照四件套可用（direct/shadow/GI/reflection） | ❌ | 16 个 recipe 只注册 5 个、仅 1 个能选中；frame graph 无 shadow pass；GI 构造性拒绝 |
| 5 | 物理步进进入帧循环 | ❌ | `physics_ecs` Plugin 唯一消费者 `render_app` 是 optional 且 `default=[]` |
| 6 | 音频输出接入应用 | ❌ | 全仓非测试代码 0 处注册音频插件；runtime 闭包音频 0 crate |
| 7 | 动画运行时 | ❌ | `pkg` 内 `AnimationPlayer|AnimationClip` 命中 0；真动画只在 `crates/bevy_animation` |
| 8 | 资产管线端到端 | ✅ | `asset_build_cli` 15 子命令；e2e `tests/scene_runtime_roundtrip.rs` 1 passed |
| 9 | 编辑器可启动并真渲染 | ✅（带保留） | `--desktop --frames 3` → `native_frames=3 adapter=Apple M2 backend=Metal error=None` |
| 10 | GPU/音频真机门禁进 CI | ❌ | 硬件测试默认静默 `return`；CI 从不设 `PRISM_REQUIRE_GPU / PRISM_AUDIO_REQUIRE_DEVICE` |

**通过 2 / 10。** 按「可运行引擎」口径，功能完成度约 **20%**；按「AAA 可玩产品」口径 **≈0%**（没有任何可玩 demo）；按「代码/模块存在性」口径接近 **100%**。

### 0.2 三层完成度（不同问题有不同答案）

| 层次 | 口径 | 实测值 |
|---|---|---|
| **结构面** | 代码是否存在、是否编译 | 168/168 crate 有实现；`cargo check -p prism_runtime --all-targets` 过；10-29 的全仓 `cargo check --workspace` 唯一失败点在 `tools/render_triangle/src/main.rs:135`（E0061），pkg 全绿 |
| **库级面** | 算法+单测是否自洽（能在测试里跑） | 约 55–65%：核心 970 测试绿、app 255 绿、wgpu RHI 51 绿、物理 3133、音频 5115、渲染 25.8k 测试存在但主链测试红 |
| **产品面** | 是否被可运行二进制驱动并真机验收 | 约 15–20%：二进制可达 80/168 crate；运行时真被驱动的只有 ECS/app/平台/资产 CLI/编辑器 UI；渲染主链为 0 |
| **AAA 面** | 帧级顶级判据（1080p60 + GI + 阴影 + 后处理 + 可玩切面） | 0%：无任何帧级验收证据，所有性能数字在文档中自述为「设计目标」 |

> 关键差别：以往文档的「接通 106/166 = 63.9%」统计的是 **crate 被别的 crate 引用**。本次统计的是 **crate 是否进入任一可运行二进制的依赖闭包**（80/168 = 47.6% crates、64.5% 行数），以及 **运行时是否真被数据驱动**（远低于此）。三个数字不矛盾，是三个不同问题。

---

## 1. 判定框架

### 1.1 证据阶梯 L0–L4

| 等级 | 含义 | 判据 |
|---|---|---|
| **L0** | 设计稿 / 空壳 | 只有文档、`todo` 占位或 <100 行哑实现 |
| **L1** | 类型与接口 | 结构体/trait/枚举齐全、能编译、有 shader/WGSL 文本 |
| **L2** | 库级实现 | 算法真实、单元/集成测试能跑（CPU 或 null 后端） |
| **L3** | 生产接线 | 被可运行二进制调度，有真实数据流（不是只在测试里实例化） |
| **L4** | 真机验收 | 在真 GPU / 真声卡上端到端跑通，且有门禁（CI 或脚本）守住 |

**判级规则**：取「该域最完整的一条端到端路径」的等级，不取单个 crate 的最好表现。

### 1.2 本次复现命令（全部实跑，非推断）

```bash
# 结构与依赖图
python3 /tmp/prism_audit/graph.py            # 168 crate + os-backends 依赖图
# 运行态
cargo run -q -p prism_runtime --offline      # → submitted=0 failed=1，panic main.rs:16
cargo test -q -p prism_runtime --offline     # → Gate A RED: left:0 right:2
cargo run -q -p prism_editor_app --offline -- --frames 1
cargo run -q -p prism_editor_app --features desktop --offline -- --desktop --frames 3 --time-limit-seconds 20
# 测试面
cargo test -q -p prism_ecs --lib --offline                    # 970 passed
cargo test -q -p prism_app --lib --offline                    # 255 passed
cargo test -p prism_render_app --lib --offline                # 738 passed / 92 failed
cargo test -q -p prism_render_driver_wgpu --lib --offline     # 51 passed（Metal）
PRISM_AUDIO_REQUIRE_DEVICE=1 cargo test -p prism_audio_device --test physical_device
```

---

## 2. 结构面：代码资产盘点

### 2.1 总量

| 指标 | 数值 |
|---|---|
| pkg crate | **168**（169 个目录，1 个无 manifest），另有 62 个 `crates/bevy_*` 老栈仍在 workspace |
| 源码行（`src/**/*.rs`） | **2,757,633** |
| 测试代码行（`tests/`） | **509,171**（另有 benches 11,970） |
| `#[test]` 总数 | **47,661**（src 37,917 + tests/ 9,744） |
| 文档 | **219 篇 .md / 8.4 MB** |
| 可执行 bin | **3**：`prism_runtime`、`prism_editor_app`、`prism_asset_build_cli` |
| 工作树未提交 | 1,131 条（971 M / 16 D / 144 ??） |

### 2.2 分域规模（src 行 / 测试行 / `#[test]`）

| 域 | crate | src 行 | 测试行 | `#[test]` |
|---|---:|---:|---:|---:|
| 渲染（含 twin 验证资产） | 27 | 1,415,184 | 302,200 | 25,824 |
| 核心/其它（ECS/app/平台/设置/数学…） | 29 | 367,164 | 26,539 | 4,937 |
| 物理 | 4 | 275,017 | 59,483 | 5,059 |
| 音频 | 31 | 226,852 | 14,748 | 5,115 |
| 世界/流式/复制 | 15 | 135,444 | 24,225 | 1,496 |
| UI（Loom） | 34 | 121,756 | 9,651 | 2,489 |
| 编辑器 | 16 | 106,913 | 39,986 | 1,118 |
| 资产 | 5 | 83,366 | 29,174 | 1,251 |
| 相机/变换 | 7 | 25,937 | 3,165 | 372 |
| **合计** | **168** | **2,757,633** | **509,171** | **47,661** |

### 2.3 二进制可达性（比「零消费者」更严的口径）

| 指标 | 数值 |
|---|---|
| 三个 bin 闭包并集 | **80 / 168 crate**，1,773,813 行（**64.5%**） |
| 从未被任何 bin 链接 | **88 / 168 crate**，976,956 行（**35.5%**） |
| 被同域之外 crate 消费（跨域活口） | 渲染 5/27、物理+世界 5/19、音频 2/31、UI 8/34、编辑器 **0/16** |
| 零生产消费者（非 dev/非 self） | **63**（其中 3 个是根 bin → 真孤儿 **60**），779,078 行（**28.3%**） |

**最大的 5 个孤岛**：`prism_volumetric_gpu` 347,162 行（4839 个测试）/ `prism_render_scene` 205,841 行（2,254 测试）/ `prism_hair_gpu` 28,382 行（602 测试）/ `prism_world_runtime` 26,491 行 / `prism_world_gpu` 22,042 行。

**结构判断**：渲染域是一个封闭孤岛（27 个 crate 只有 5 个被域外消费），编辑器是另一个终端孤岛（16 个 crate 全不被域外消费），两个孤岛之间只有 `prism_ui_*`、`prism_render_driver*`、`prism_asset` 几条细边。

---

## 3. 运行面：决定性证据

### 3.1 `prism_runtime`：唯一通用启动器，默认必失败

```
Prism headless native loop: requested=1, completed=1, submitted=0, failed=1, skipped=0
view_queue_rejection: Some(MissingVisibilityView)
surface_view_error: Some(MaterialSnapshotUnavailable)
passes_declared: 0, draws_queued: 0, draws_recorded: 0
lighting_plan_compiles: 1, recipes_selected: 1, recipes_rejected: 15
lighting_gpu_passes_recorded: 0
```

panic 于 `pkg/prism_runtime/src/main.rs:16`（exit 101）。仓库自带的 Gate A 测试也是红的：

```
cargo test -q -p prism_runtime  → tests/headless_native.rs:14  left: 0  right: 2
```

**断点链**（精确到行）：

1. `pkg/prism_runtime/src/lib.rs:199-203`：`app.add_plugins(PrismRenderPlugin::with_config(NullInstance::new(), …))` —— 全仓**唯一**非测试 `PrismRenderPlugin` 安装点，且用 Null 后端。
2. `lib.rs:192-237` 的 `run_headless` 不 spawn 任何 camera / scene / mesh；`pkg/prism_render_app/src/plugin.rs:469` 只插入 `ExtractedVisibilityViews::default()`。
3. `pkg/prism_render_app/src/queue_stage.rs:127`：`visibility_views.is_empty()` → `ViewQueueAdmissionRejection::MissingVisibilityView`。
4. `pkg/prism_render_app/src/systems.rs:97`：`materials.snapshot()?` 返回 `None` → `systems.rs:325-331` 置 `SurfaceViewExecutionError::MaterialSnapshotUnavailable`，`frames_failed += 1` 提前返回。
5. 于是 `passes_declared=0 / draws_recorded=0`，`main.rs:16` 断言失败。

**重要区分**：frame graph 本身是真的（`frame.rs:61` `FrameGraphStages::for_graph`，pass 名见 `frame.rs:1022/1224/1285/1557/1578/1610`）；渲染器能在**测试脚手架**里提交帧（`pkg/prism_render_app/src/tests.rs:2746` 等断言 `frames_submitted == 1`）。缺的是**生产场景输入**：把相机/可见性视图/材质代喂进去的那一层，从来没写。

### 3.2 `prism_editor_app`：唯一真出帧的程序，但绕过引擎渲染器

| 模式 | 命令 | 结果 |
|---|---|---|
| headless | `--frames 1` | `frames=1 documents=0 selection=0 consoles=0 viewports=0 assets=0 checksum=…`，exit 0 |
| desktop | `--desktop --frames 3` | `native_frames=3 native_input_events=0 adapter=Apple M2 backend=Metal error=None`，exit 0 |

- 窗口宿主自造：`pkg/prism_editor_app/src/desktop.rs:334`（`EventLoop::with_user_event`）、`:952`（ApplicationHandler）、`:476-530`（`request_device`），直接操作 `wgpu::Device`。
- 3D 视口是编辑器自己的迷你渲染器：`desktop_scene.rs`（2,894 行）+ `desktop_scene.wgsl`（30 行）+ `desktop_gizmo.rs`（`create_render_pipeline` 于 `:627`）+ `composition_overlay.rs:171`。
- **零 `PrismRenderPlugin` 引用**（`grep -rn 'PrismRenderPlugin|RenderApp' pkg/prism_editor_app/src` = 0 命中），也绕过 `prism_app` runner。
- 结论：**「能开窗的引擎程序」和「引擎渲染器」是两套东西**。这是全仓最严重的结构性断裂——引擎最贵的 141 万行渲染代码，没有任何一个生产程序驱动它。

### 3.3 测试套件实测（本机，2026-11-02）

| 目标 | 结果 | 说明 |
|---|---|---|
| `prism_ecs --lib` | **970 passed / 0 failed** | 底座扎实 |
| `prism_app --lib` | **255 passed / 0 failed** | 应用壳扎实 |
| `prism_render_driver_wgpu --lib` | **51 passed / 0 failed** | RHI 抽象层在 Metal 上真实可用 |
| `prism_render_app --lib` | **738 passed / 92 failed**（共 830） | 失败集中在 GPU/集成路径，见 §3.4 |
| `prism_runtime`（Gate A） | **0 passed / 1 failed** | `left: 0 / right: 2` |
| `prism_audio_device --test physical_device`（`PRISM_AUDIO_REQUIRE_DEVICE=1`） | **1 passed** | cpal → CoreAudio，open/start/stop 0.66 s |
| `prism_render_scene` / twins 的 GPU 用例 | 未跑（默认无 adapter 即静默 return） | 见 §3.5 |

### 3.4 `prism_render_app` 的 92 个红灯 = 在途重构的未完成面

92 个失败分布在 **46 个测试模块**，主要三类：

1. **WGSL 编译期错误（最硬）**：`pkg/prism_render_app/src/lighting_gpu.rs:459` 的 composite shader 引用 `PrismMaterialHeader`，但该 shader 模块内没有这个类型（改名未同步）。wgpu 报 `Shader 'lighting-composite-shader' parsing error: no definition in scope for identifier: PrismMaterialHeader`。这会**直接杀死整条 composite 路径**，牵连 `surface_view_targets`（12）、`tests::*GPU`（10+）、`lighting_gpu`、`material` 等模块。
2. **契约变更未同步测试**：`transforms/resident_tests.rs:163` 断言 `left:100 right:48`（resident 行数契约变了，测试没跟）；`forward_lit.rs:627` 断言 `surface-encode requires sample_count == 1`（采样数契约收紧）。
3. **集成路径未收口**：`fabric_frame::integration_tests`、`presentation`、`recovery`、`render_asset::page_streaming_stage`、`particle::multiview_gpu` 等。

**含义**：这不是「没写完」，而是「正在改、改到一半、测试面已知红但不阻塞提交」。CI 不跑硬件测试（见 §3.5），所以 92 个红在 CI 上看不见。

### 3.5 真机验证的覆盖缺口（最容易被文档高估的部分）

- 硬件开关是**环境变量 opt-in**：`os-backends/prism_render_driver_wgpu/src/instance.rs:57` `require_hardware_gpu()` 只认 `PRISM_REQUIRE_GPU==1`；**108 个文件**用它 gate GPU 测试。
- 不设该变量时，GPU 测试**静默 `return`**（不是 `#[ignore]`、不是 skip 报告），所以「测试全绿」可以完全没有 GPU 断言。twins 用 `pkg/prism_volumetric_gpu/src/context.rs:57-77` `try_headless() -> Option<GpuContext>`，取不到 adapter 就 `?` 直接过。
- CI（`.github/workflows/ci.yml`）跑 `cargo test --workspace` 但**从不设** `PRISM_REQUIRE_GPU` / `PRISM_AUDIO_REQUIRE_DEVICE`；`example-run.yml:32` 甚至打补丁禁音频（M1 runner 15 分钟超时）。→ **CI 绿不含任何硬件证据**。
- `crates/` 下 62 个 `crates/bevy_*` 老栈仍在 workspace，但 pkg 里真依赖只有 2 处且默认关：`pkg/prism_render_scene/Cargo.toml:13-29`（17 个 bevy_*，feature `legacy-bevy`，`default=[]`）、`pkg/prism_world_terrain/Cargo.toml:22-23`。

---

## 4. 分域完成度

### 4.1 核心底座（ECS / App / Tasks / Time / Platform / Settings / 数学）——**L3，最强**

- ECS 是真底座：`pkg/prism_app/Cargo.toml:11` 依赖 `prism_ecs`，`prism_app/src/lib.rs:24-26` 的 `World`/`Schedules` 直接来自 prism_ecs；`cargo tree -p prism_runtime -e normal` = 115 包、`bevy_*` 0。
- 测试：`prism_ecs` 970 全绿、`prism_app` 255 全绿；ECS 有 scale/perf 门禁（`tools/ecs-perf/gate.py`，`ecs-performance*.yml`）——这是全仓唯一「性能门禁」级别的工程。
- 设置系统已实施：`platform_tier.rs` / `reflect_settings.rs`（Clamp/Reject）/ `settings_transaction.rs`（journal / write_atomic / recover_journal），`prism_app` 已接；但 UI 侧 0 引用，无设置面板。
- 缺口：ECS 调度、时间步、任务系统进 runtime 了，但 runtime 本身只有 281 行、只装渲染插件（见 §3.1）。

### 4.2 渲染主链（render_app / render_graph / render_driver / shading / visibility）——**L2，产品面 L0**

- 结构：RHI 抽象 51 测试在 Metal 全绿，`prism_render_architecture` 456k 行 11,815 测试，frame graph / pass 声明 / 资源代际管理都是真的；`prism_render_app` 111,505 行、1018 测试。
- 但：**装配完成、不产帧**（§3.1）；92 红灯（§3.4）；`prism_render_scene` 205,841 行 2,254 测试**零消费者**，且全仓唯一非测试的 `WgpuInstance::new()` 全在这个孤立 crate 里（`src/gpu/context.rs:40`、`src/gpu/rhi.rs:549`、`src/shading/resources.rs:529`、`src/shading/plugin.rs:2060`、`src/fabric_runtime.rs:3484`）。
- 缺边：`prism_runtime → 一个真 GPU 实例`、`相机/可见性视图 → ExtractedVisibilityViews`、`材质代发布 → lighting composite`、`present pass`（`frame.rs:100` `present_passes: 0`，只有 `presentation.rs:1130/1139` 在 surface 路径置 1）。

### 4.3 光照 / GI / 材质——**L1–L2**

- **光照 recipe 16 选 1**：`recipe_backend.rs:239-265` 的 `REGISTRATIONS` 只有 5 条，且全部映射到 CPU 参考后端（`DirectRis` / `WorldRestirCpuReference` / `ProbeSplitSumCpuReference`）；`contract.rs:1378` 对未注册 recipe 直接判 `Rejection::Unavailable`（"hard execution boundary"）。运行报告 `selected=1 / rejected=15` 与此完全吻合。
- **Shadow 没有 pass**：frame graph 与 `lighting_gpu.rs` 里不存在 shadow/CSM pass 名；`DirectDeterministicCsm` 未注册，且 `recipe_backend.rs:652` 的测试**自断言**它未注册；VSM 需要 `caps.virtual_shadow`，默认 `RenderAppConfig` 全 caps 为 false（`pkg/prism_render_app/src/config.rs:67-101`）。而预算仍给 shadow 留 22%（`contract.rs:1349-1354`：direct 0.30 / indirect 0.36 / shadow 0.22 / streaming 0.12）。
- **GI 被构造性拒绝**：`WorldRestir` 要求 `GiCandidateAvailability != Missing`，而 `pkg/prism_render_app/src/lighting.rs:919-941` 固定用 `Missing` 编译；`contract.rs:1393-1404` 因此拒绝。
- **Reflection 缺位**：`ProbeSplitSum` 需 `caps.prefiltered_environment`（默认 false），`PlanarReflection`/`SpecularScreenSpace`/`SpecularRestir` 未注册或需 `caps.ray_tracing`。
- **材质三段全断**：只有 runtime ABI 接通（`MaterialRecord`、`GpuMaterialHeader`、`response_source`）；`bake` / `validation` / `ir` / `shading_plan` / `registry` / `surface_layout` 在 crate 外零调用；`prism_render_material_authoring`（MaterialX 前端，3,357 行）**连 dev-dep 都没有**；`prism_material_schema` 仅作为 `render_material` 的 dev-dep。实机 `MaterialSnapshotUnavailable` 正是「没有材质表生产者」的直接表现。
- 文档自述一致：`docs/prism_native_lighting_m1_implementation_status_zh.md` 明确 M1 只有 surface/view 切片，不含逐像素 direct/shadow/GI/reflection/HDR。

### 4.4 物理——**L2（CPU 部分接近 L3）**

- CPU 侧是全仓完成度最高的子系统：8 种 shape（`pkg/prism_physics_core/src/collider/mod.rs:636`）、narrowphase（`collide/primitives.rs:66`）、`query/mod.rs:206/262`（raycast + shapecast）、XPBD 9 类 joint、CCD、3133 个测试含确定性 slot 序（`world.rs:413,1196`）。
- 但**运行时从不 step**：`pkg/prism_physics_ecs/src/lib.rs:404` 的 Plugin 唯一消费者 `render_app` 是 optional 且 `default=[]`（`Cargo.toml:25,46-48`）；physics_core 进 runtime 闭包只因渲染侧布料风场（`prism_render_architecture/Cargo.toml:17` → `cloth/wind.rs:159`）。
- GPU 侧：`pkg/prism_physics_gpu/src/context/mod.rs:72` 无 adapter 返回 `None`，`field/tests.rs:302` 静默 return；100,661 行 1,506 测试基本是 CPU 金标 + 探针。
- 缺口：接 `FixedUpdate` 调度、给示例场景、把刚体/角色与 ECS 组件对齐。

### 4.5 世界 / 流式 / 复制——**L2（算法真、闭环假）**

- 算法真实：真 fsync 日志（`prism_world_persist/src/durable.rs:1-9`）、真 `UdpSocket`（`prism_world_network/src/udp_transport.rs:1-6`）、地形缝合（`prism_world_terrain`，19,712 行）、`world_runtime` 26,491 行是集成最全的一个。
- 但 `grep 'impl Plugin' pkg/prism_world*` = **0**：没有任何世界系统进 App。`world_runtime` 唯一消费者是零消费者的 `cell_runtime`；`replication` 30,727 行只被 `transform_ecs`（optional）消费；`world_stream` 自述 policy only。
- 缺口：cell 加载循环、场景↔ECS 桥、服务端 tick、复制出站。

### 4.6 音频——**DSP L2 / 集成 L0**

- 31 个 crate / 226,852 行 / 5,115 测试；`prism_audio_core` 95,920 行 2,267 测试、`spatial` 29,659 行 778 测试、`hrtf` 6,851 行、`geometry` 8,018 行——DSP 实现率高。
- 硬件后端真实：`PRISM_AUDIO_REQUIRE_DEVICE=1 cargo test -p prism_audio_device --test physical_device` → 1 passed（cpal 0.17 → coreaudio-rs，默认端点 open/start/stop 成功）。
- 但**没有启动路径**：唯一 bin `prism_runtime` 的闭包含音频 **0**；全仓非测试代码 0 处 `add_plugins(AudioRuntimePlugin / CpalAudioDevicePlugin)`。18/31 crate 零非 dev 消费者（`exec` 图计划器全仓 0 外部引用、`rt` 根本不用它）。
- 3D 只到「方位 pan + 线性衰减」：`source_route.rs:412` 等功率 `StereoPanNode`、`:248` 由 listener 右向量投影得 pan、`commands.rs:53` 线性 `(1-t)` 衰减；`hrtf::BinauralRenderer` **没有 `impl AudioNode`**，非立体声输出直接 `Err`（`source_route.rs:380`）。
- 缺：输出设备枚举（只有 `open_default_output`，`cpal_backend.rs:237`）、ECS 接 spatial、HRTF 节点化、rolloff/doppler、遮挡几何、codec（Opus 不支持）。

### 4.7 UI（Loom / 34 crate）——**L3（编辑器内），L2 其余**

- 真闭环 15/34：`Element → compute_layout`（`desktop_ui.rs:458`）→ `DrawList/GpuPresenter`（`desktop.rs:9`）→ wgpu；`component_kit` 31,816 行 595 测试、`render_backend` 15,540 行 321 测试，另有 CPU 参考光栅器与 GPU 像素对齐样例。
- 19 个 UI crate **零生产消费者**：`text`（4,425 行）、`ecs`、`i18n`、`inspector`、`timetravel`、`snapshot`、`sdui`、`hotreload`、`motion`、`router`、`workbench`、`form`、`overlay`、`async`、`scheduler`、`scoped`、`virtual`、`store`、`devtools`。
- 具体缺口：输入手写（`desktop.rs:1275-1347`，`ui_input` 0 引用）；文本只有 FiraMono 等宽子集（`ui_font/src/lib.rs:1-11`）→ **无 CJK / 复杂排版**；`ui_dock` 14,889 行拖拽/分屏只在 headless 工作区用，生产停靠是平铺页签（`panels.rs:684-719`）。

### 4.8 编辑器——**L3，全仓最接近可用的产品**

- 已实测（Metal）：`--desktop --frames 3` → `native_frames=3 adapter=Apple M2 backend=Metal error=None`；`--desktop --create-project` 落盘 `prism.project` + `scene/cells`；headless `--frames 1` 稳定 exit 0。
- 真交互：outliner / inspector / content browser / toolbar；3D 视口有 ID+depth、GPU picking、gizmo（`desktop_scene.rs:1325`、`main.rs:100` 注入 `EditorSceneSession`）；ECS 文档桥 + 事务。
- 缺口（按影响排序）：
  1. **面板宿主未接**：生产只挂 content browser（`main.rs:96`、`scene_project.rs:247`），`mount_native_panel`（`panels.rs:750`）的调用点全在测试文件里 → timeline（9,282 行）、graph（5,269）、prefab、profiler、world、sequence 在二进制里**不可达**。
  2. `collab`(3,608) / `domains`(4,266) / `remote`(9,950) 未接，normal 依赖者 0。
  3. **不消费资产容器**：`editor_*` 对 `asset_container` 零引用，只用 `StableGuid`；资产 CLI 跑通但与编辑器脱节。
  4. 输入自造、无 i18n、无设置面板。

### 4.9 脚本 / 动画——**L1 / L0**

- 脚本：`prism_visual_scripting` 16,832 行 / 147 测试，**normal 依赖者 0**；`wasm` feature 非默认，全部 `impl WasmHost` 在 `wasm.rs:311` 的 `#[cfg(test)]` 下（伪宿主）；`WasmScriptBackend`/`WasmEffectExecutor::new` 只在测试里构造；`prism_wasm` 3,958 行只被这个可选 feature 引用。→ 「WASM 支持已存在」是真的，但止于库内测试，**零生产接入**。
- 动画：`pkg` 内 `AnimationPlayer|AnimationClip` 命中 **0**，无 animation crate；只有 TAA motion、`math_gpu/src/skinning`（268 行）、UI anim。真动画只在 `crates/bevy_animation` 与 `examples/animation`，无兼容层。→ 引擎没有动画运行时。

### 4.10 资产管线——**L4（唯一通过 DoD 的完整链路）**

- `prism_asset_build_cli` 15 个子命令（`src/args.rs:21-37`）；`asset_container` 16,375 行 / 143 测试被全消费；e2e `tests/scene_runtime_roundtrip.rs` 走 `CARGO_BIN_EXE → RuntimeManifest → ContainerReader → world_runtime::load_scene_template`，实测 1 passed in 0.77 s。
- 缺口：编辑器不消费容器；运行时也只走到 `load_scene_template`，没有后续渲染/物理闭环。

---

## 5. 汇总表

| 域 | 代码 | 测试 | 生产接线 | 真机验证 | 等级 | 一句话判定 |
|---|---|---|---:|---|---|---|
| 核心底座（ECS/App/平台/设置） | 367k | 4,937 | ✅ | ✅（CPU） | **L3** | 真底座，可放心依赖 |
| 资产管线 | 83k | 1,251 | ✅ | ✅（CLI e2e） | **L4** | 唯一端到端绿的链路 |
| RHI / 渲染驱动 | 7.8k + 6.8k | 144 | ✅ 链接 | ✅ Metal 51 绿 | **L3** | 抽象层可用，无人实例化 |
| 渲染主链（app/graph/shading） | 1.42M（含 twin） | 25.8k | ⚠️ 装配不产帧 | ❌ 92 红 | **L2** | 引擎最贵、最没上船 |
| 光照/GI/材质 | 内嵌 | 内嵌 | ❌ 1/16 recipe | ❌ | **L1–L2** | 契约完备、后端缺位 |
| 物理 | 275k | 5,059 | ❌ 默认关 | ⚠️ CPU 真、GPU 无 | **L2** | CPU 引擎完整，不 step |
| 世界/流式/复制 | 135k | 1,496 | ❌ 0 个 Plugin | ⚠️ 真 UDP/fsync | **L2** | 算法真、闭环假 |
| 音频 | 227k | 5,115 | ❌ 0 接入 | ⚠️ 真声卡 1 用例 | **L2/L0** | DSP 厚、引擎内不存在 |
| UI | 122k | 2,489 | ⚠️ 仅编辑器 | ✅ | **L3/L2** | 渲染成熟，19 crate 孤立 |
| 编辑器 | 107k | 1,118 | ✅ | ✅ Metal 出帧 | **L3** | 全仓最接近可用 |
| 脚本（含 WASM） | 21k | 148 | ❌ 0 消费者 | ❌ 伪宿主 | **L1** | 库内自洽、零接入 |
| 动画 | ~0 | 0 | ❌ | ❌ | **L0** | 引擎侧不存在 |
| 老栈退役 | 62 crate | — | ⚠️ 默认关 | — | **L2** | 只剩 2 处默认关依赖 |

---

## 6. 与既有文档口径的差异

| 文档 | 自述 | 本次实测 | 差异来源 |
|---|---|---|---|
| `docs/prism_pkg_module_completion_zh.md` v4.2 | 接通 106/166 = 63.9%、零消费者 60 | 二进制可达 80/168 = 47.6% crates（64.5% 行） | 「crate 被引用」≠「进二进制」≠「运行时被驱动」 |
| 各设计文档状态标记 | ✅532 / 🟡162 / ❌64 / PLANNED96（219 篇合计） | 可运行 DoD 2/10；渲染主链 0 帧 | ✅ 多按「模块存在 + 单测绿」打，未要求生产接线 |
| `prism_aaa_advanced_features_zh.md` v12 | 大量特性 ✅ | volumetric/hair/water/decal/micromap/DMM/RC 零调用 | 文档自己也写「沙盒无 GPU，耗时为设计目标」 |
| `prism_native_lighting_m1_*` | M1 仅 surface/view 切片 | 一致：逐像素 direct/shadow/GI/reflection/HDR 未验收 | 无差异（该文档诚实） |
| `prism_material_pipeline_refactor_verification_zh.md` | 承认 Material-VT GPU parity 是 P0 | 一致，且实机 `MaterialSnapshotUnavailable` 佐证 | 无差异（该文档诚实） |

**判断**：问题不在文档「说谎」，而在**默认口径偏松**——「有实现 + 单测绿」被记为 ✅，而「有没有一个二进制真的驱动它、有没有一次真机端到端」没有被当作判据。本报告把后者作为硬门槛。

---

## 7. 缺口排序与最小路径

### P0 —— 让引擎出第一帧（1–3 天量级，全部有精确落点）

1. **修 WGSL 编译错误**：`pkg/prism_render_app/src/lighting_gpu.rs:459` 的 `PrismMaterialHeader` 改名对齐（该 shader 模块内无此类型）→ 解除 composite 路径，预计消掉 40+ 个红灯。
2. **补生产场景输入**：在 `prism_runtime/src/lib.rs:192-237` 里 spawn 一个相机 + 一个可见性视图 + 一份材质快照（或提供 `with_scene` 入口），消掉 `MissingVisibilityView` 与 `MaterialSnapshotUnavailable`。
3. **修契约变更遗留**：`transforms/resident_tests.rs:163`（100 vs 48）、`forward_lit.rs:627`（sample_count）、`fabric_frame` 集成用例——要么改断言，要么改回去，二选一并写进提交说明。
4. **给 render_app 一个真 GPU 生产入口**：把 `WgpuInstance` 路径从孤立的 `prism_render_scene` 里提出来，或让 `prism_runtime` 依赖它——否则「引擎」永远只在 null 后端上验证。

**验收**：`cargo test -p prism_runtime` 绿 + `prism_runtime` 默认跑出 `submitted=1` + `cargo test -p prism_render_app --lib` 全绿 + `PRISM_REQUIRE_GPU=1 cargo test -p prism_render_app --lib` 全绿。

### P1 —— 让「一帧」变成「一个场景」

5. 物理接 `FixedUpdate` 并给示例（`physics_ecs` 默认开、`render_app` 的 optional 去掉或由 runtime 显式开）。
6. 场景/资产 → ECS → 渲染的桥（`asset_container` 已通，`RuntimeManifest → world_runtime → 渲染提取` 缺一段）。
7. 编辑器消费资产容器 + 把 `mount_native_panel` 接进二进制（timeline/graph/profiler 立即可见）。

### P2 —— 让场景「有声音、有动作、有逻辑」

8. 音频插件进 app（约 10 行即可「能响 + 左右定位」）+ 输出设备枚举 + spatial/HRTF 节点化。
9. 动画运行时（引擎侧从零，或先做 bevy_animation 兼容层）。
10. 脚本宿主：真实 `WasmHost` 桥 + 图 ↔ ECS/reflect/asset/调度四条接缝。

### P3 —— 高级特性接线 & AAA 门禁

11. volumetric / hair / water / decal / micromap / DMM / radiance cascades 从「验证资产」接进 frame graph（当前它们只被孤立的 `prism_render_scene` 引用）。
12. shadow pass（CSM/VSM）落进 frame graph，注册 `DirectDeterministicCsm`；GI 打开 `GiCandidateAvailability`；reflection 打开 caps。
13. **门禁**：把 `PRISM_REQUIRE_GPU=1` / `PRISM_AUDIO_REQUIRE_DEVICE=1` 变成 CI 的必跑项，否则所有硬件断言永远可以静默通过。

---

## 8. 不确定项与证据边界

| 项 | 状态 | 需要什么才能定论 |
|---|---|---|
| `prism_render_architecture` 456k 行里哪些模块真被 render_app 使用 | 不确定 | `cargo +nightly rustc -Zunpretty=expanded` 或全量模块路径比对；本次只抽查 volumetric/hair/water/decal |
| `prism_volumetric_gpu` 4,839 个测试的真实断言强度 | 不确定 | 在设 `PRISM_REQUIRE_GPU=1` 的机器上跑一遍（本机可跑，本次未跑该 crate） |
| 92 个红灯是否「历史上曾绿」 | 部分不确定 | 需 `git stash` + 历史 commit 构建；本次只读，未做 |
| 性能 | 无证据 | 全仓无帧时间实测；文档所有耗时为设计目标 |
| 编辑器 desktop 的窗口生命周期/交互 | 部分验证 | 本次只验证 3 帧提交与退出码，未做人机交互回放 |

---

## 附录 A：本报告引用的关键 file:line

- 启动器：`pkg/prism_runtime/src/lib.rs:192-237`、`:199-203`、`src/main.rs:16`、`tests/headless_native.rs:14`
- 渲染门禁：`pkg/prism_render_app/src/queue_stage.rs:127`、`src/systems.rs:97`、`:325-331`、`src/plugin.rs:469`、`src/frame.rs:61/100/1022/1224/1285/1557/1578/1610`
- 光照：`pkg/prism_render_architecture/src/lighting/recipe_backend.rs:239-265/652`、`contract.rs:928/1349-1354/1378/1393-1404`、`pkg/prism_render_app/src/lighting.rs:919-941`
- 材质：`pkg/prism_render_material/src/record.rs:161`、`pkg/prism_render_app/src/lighting_gpu.rs:459`（shader 断点）
- 物理：`pkg/prism_physics_ecs/src/lib.rs:404`、`pkg/prism_render_app/Cargo.toml:25/46-48`、`pkg/prism_physics_gpu/src/context/mod.rs:72`
- 音频：`pkg/prism_audio_rt/src/source_route.rs:380/412`、`:248`、`pkg/prism_audio_device/src/cpal_backend.rs:237`
- 编辑器：`pkg/prism_editor_app/src/desktop.rs:334/476-530/952`、`desktop_scene.rs:1325`、`main.rs:96/100`、`scene_project.rs:19/247`、`panels.rs:684-719/750`
- 脚本：`pkg/prism_visual_scripting/src/wasm.rs:311`、`pkg/prism_visual_scripting/Cargo.toml:20/24`
- 门禁：`os-backends/prism_render_driver_wgpu/src/instance.rs:57`、`.github/workflows/ci.yml`、`example-run.yml:32`
- 老栈：`pkg/prism_render_scene/Cargo.toml:13-29`、`pkg/prism_world_terrain/Cargo.toml:22-23`

## 附录 B：审计方法与原始产物

- 依赖图脚本与产物：`/tmp/prism_audit/graph.py`、`graph.json`、`deg.json`、`linecount.json`
- 分域审计报告：`/tmp/prism_audit/render.md`（渲染 32 crate）、`/tmp/prism_audit/sim.md`（物理/世界/状态树）、`/tmp/prism_audit/audio.md`（音频 31 crate）、`/tmp/prism_audit/tools.md`（编辑器/UI/脚本/资产）
- 测试日志：`/tmp/prism_audit/render_app_lib.log`（738 passed / 92 failed 全量）
