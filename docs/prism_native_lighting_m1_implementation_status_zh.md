# Prism Native Lighting M1 实施状态与验收记录

> 更新日期：2026-10-22
>
> 状态：M1 surface/view 接入切片进行中；不是 AAA 光照/GI 完成声明。
>
> 设计权威：[v21 AAA 设计](prism_lighting_gi_design_v21_aaa_zh.md)；验证口径：[Native Lighting 验收基线](prism_native_lighting_validation_acceptance_zh.md)。

## 1. 本切片的目标

把后续真实 deferred lighting 所需的两项基础合同落到原生 Prism render app：

1. opaque surface pipeline 只编码 surface，不在 raster provider 内评价灯光；
2. 每个真实 native camera 提供有效的当前/上一帧 clip-from-world 与 viewport，历史无效时显式标记，不合成默认相机。

此切片不包含逐像素 direct lighting、shadow、GI、reflection、HDR output，也不表示已经完成多视图 queue/target/output 或生产照明闭环。

## 2. 当前实现证据

| 项目 | 当前证据 | 状态 |
| --- | --- | --- |
| Surface provider | `pkg/prism_render_app/src/forward_lit.rs` 提供 `SurfaceEncodeProvider`、128B `SurfaceFrame`、32B `SurfaceMaterial` 和实际 group-0 layout；frame/material 为动态 uniform | 已实现，待构建验证 |
| Pipeline/recovery | `MeshPipelines::surface_encode` 作为显式生产构造器；设备恢复时重建 provider layout | 已实现，待构建验证 |
| Native camera extraction | `surface_views.rs` 要求 `PrismCamera + PrismFrustum + GlobalTransform`，验证矩阵、frustum、viewport；拒绝原因结构化 | 已实现；内嵌测试存在，尚未运行 |
| Camera history | 仅连续的同 world/entity incarnation、viewport、epoch 且无 camera cut 才继承上一帧；否则 previous=current 且 history invalid | 已实现；测试存在，尚未运行 |
| Plugin extraction | `surface_views.rs` 和 `visibility_bridge.rs` 已公开导出，并按 surface view → per-view visibility 的顺序注册到 native render extraction 链 | 已接入，待编译验证 |
| Per-view visibility extraction + queue admission | `ExtractedVisibilityViews` 按完整 camera `Entity` 配对 culling `GpuViewRecord`、已校验 `SurfaceView` 与专属 work；`fill_queues` 只接受恰好一个 visibility view 和一个 surface view，并验证 camera 与 surface snapshot 一致后消费该 view 的 work；缺失/多 view/不匹配均记录结构化拒绝原因 | 源码接线已完成，双相机拒绝及配对测试已添加；本轮代码尚无构建/测试通过证据；这是单 view admission，不是 multi-view queue |
| Single-view queue/record admission | `fill_queues` 已使用经校验 view 的专属 work 和 surface frame 数据；`RenderQueues` / `record` 仍不带 view key；`execute_frame` 和 target graph 仍只有一个 `RenderTarget` | 单 view admission 已接线；多视图 record/output 未实现，当前以 gate 拒绝多视图，不能把它当成完整 per-view 渲染 |
| 实际 draw bindings | `CanonicalMaterialBindings` 提供 material bind group；queue 从已配对 `SurfaceView` 准备 frame binding，并为已解析材质生成绑定；缺少必要布局/容量/材质绑定时不入队 | 单 view 的 view/work 来源已校验；动态 offset 对齐、buffer bounds、扩容与 resize 时的在途资源退休尚未验证 |
| GBuffer profile | 当前 provider/target 实际为六附件：XYZ 拆分 world position、normal、albedo、surface ID | 尚未达到 v21 compact surface profile 的字段目标；缺 roughness/metallic/emission packing 与独立 motion |
| 真实 surface/material 输入 | LightingSceneInputs 的默认值和 with_stats 构造器现为空 surface 集，新增回归测试；逐像素材质采样未接通 | 默认输入已修正，draw data 链未完成 |
| GPU raster/readback | 尚无本切片的真实场景→相机→opaque raster→GBuffer readback 证据 | 未验证 |

## 3. 不变量与禁止的捷径

- `PrismCamera.clip_from_world` 已是 clip-from-world；不得再次乘相机 transform。`GlobalTransform` 用于校验相机实体具备有效 native pose。
- 无有效 view 时拒绝或跳过该 view，并留下诊断；不得 identity fallback。
- 全局 queue 不得用 `views.iter().next()` 代表多个相机；当前 admission 仅在 visibility/surface 都唯一且 camera 与 surface snapshot 完全匹配时消费该 view 的 work，多 view 必须拒绝。
- 多视图队列项和 recorder 必须保留 view identity/generation；当前 queue admission 仅允许一个已匹配 view，且身份尚未贯穿 `RenderQueues` / `record`。禁止把不同 view 的工作列表 union 后统一绑定一个 camera。
- provider 的实际 bind-group layout 是资源创建依据；设备恢复后旧 layout/bind group 不可复用。
- dynamic uniform offset 必须符合设备最小对齐；每个 draw 的绑定范围、buffer bounds 和在途帧退休都必须验证。
- 空 bind groups、默认材质/灯光、shader 能编译、pipeline 能创建，都不能作为真实 surface draw 或照明完成证据。

## 4. 下一阶段完成门

### M1a：可提交的真实 surface draw 与 per-view 资源链

- 将当前安全的单 view admission 扩展为携带 view identity 的 per-view queue/record；视图 generation 与 target generation 纳入键，多视图各自使用匹配的 work、frame uniform、viewport 和 target。
- 建立按帧/代际管理的 frame/material uniform arena，验证动态 offset 对齐、最大 binding range、容量溢出策略和 deferred retirement。
- 将 queue 阶段从当前唯一 view 的 admission 扩展为可并存的 view-keyed camera/material/geometry bindings 与 recorder；任一必需输入缺失时 fail closed 并产出结构化诊断。
- 将 default test fixture 移出生产插件初始化，但保留 CPU/GPU oracle 测试 fixture。
- 扩展测试覆盖双相机、resize、camera cut、entity/component 重建、buffer 扩容与设备恢复。

### M1b：像素正确性门

- 真实输入产生不透明几何；验证变换、法线、深度和当前帧 surface metadata。
- GPU raster 后 readback attachments，与确定性 CPU/reference oracle 对拍。
- 单独证明 viewport 裁剪、多 view target 隔离、无效 surface、透明分流和 resize/recovery。

### 后续照明阶段

本记录的 M1a/M1b 是 v21 M1 内部的 surface/view 子步骤，不替代 v21 M1 所要求的紧凑逐像素材质、motion、dynamic binding 与 GPU readback 闭环。随后按 v21 M2 接 direct GGX、传统 shadow 和 HDR 回读，再逐项完成间接光、reflection、temporal、HDR 输出、自动预算与规模化 provider。每项绑定需求、合同、测试、GPU artifact 和退出门。

## 5. 本轮验证记录

| 检查 | 结果 | 说明 |
| --- | --- | --- |
| Surface provider / pipeline 定向 rustfmt | `PASS`（worker 报告） | 仅格式检查，不等于编译 |
| Surface view 模块定向 rustfmt | `PASS`（worker 报告） | 21 项内嵌测试尚未执行 |
| 定向 cargo test | `BLOCKED`（worker 报告） | 当时链接 `parking_lot_core` build script 因磁盘空间不足失败；未清理共享 target |
| `cargo check -p prism_render_app --lib` | `BLOCKED` | target 清理后并发 workspace 构建占满磁盘；Cargo 在建 fingerprint 时返回 `No space left on device`。未重复清理共享 target |
| Visibility bridge / queue admission tests | `NOT VERIFIED` | 较早构建曾在模块声明缺失及 queue system 注册处失败；这些源码问题已修正，queue 已接入唯一配对 view 与多视图拒绝测试，但修正后的构建/测试尚未成功完成。共享 target 空间有限，未清理共享产物 |
| 真实物理 GPU raster/readback | `NOT RUN` | 没有 GPU 像素证据 |
| 性能/显存 P50/P95/P99 | `NOT RUN` | 没有 benchmark 证据 |

## 6. 文件责任边界

- `pkg/prism_render_app/src/forward_lit.rs`：surface-only provider 与 shader/ABI。
- `pkg/prism_render_app/src/mesh_pipelines.rs`：provider selection 与恢复 recipe。
- `pkg/prism_render_app/src/surface_views.rs`：真实相机提取、history 和拒绝诊断。
- `pkg/prism_render_app/src/visibility_bridge.rs`：把每相机 culling 结果与已验证 native surface view 按完整 Entity 配对；差异 fail closed。
- `pkg/prism_render_app/src/queue.rs`、`queue_stage.rs`、`scene.rs`：多视图 queue key/record、独立 frame uniform、绑定生命周期与消费路径的主要缺口；当前 queue_stage 仅完成唯一匹配 view 的 admission。
- `pkg/prism_render_app/src/systems.rs`、`frame.rs`、`target.rs`、`presentation.rs`：单个 offscreen target/graph 到 camera-to-target/output 映射的主要缺口；viewport 也尚未落实到 raster pass。

## 7. 2026-10-21 Direct/GI graph integration checkpoint

此节记录 M1 之外正在进行的 direct/GI 原型，不能解释为 M1 或 M2 已验收：

- `lighting_gpu.rs` 将共享 direct-light WGSL 声明与 composite body 拼接；composite 从当前 target 的 GBuffer 逐像素读取 world position、normal、albedo，并在其中评价 direct。`surface_id` 对 direct 仅作为无效像素哨兵，不作为 direct 数组下标。
- `frame.rs` 不再包含独立 direct-output dispatch；保留 GI compute 与 lighting composite。Direct-only 准入允许 host GI surface 列表为空，且 surface 上传跳过空 payload。graph 的 lighting dispatch 统计只计 GI compute 与 composite；direct recipe 单独作为诊断状态。
- 当前 shader 仍是逐像素全灯 Lambert diffuse 原型，visibility 使用 light record 标量；没有 GGX、shadow provider 或 many-light 剔除/采样路径。其线性全灯循环不是性能验收结果。
- GI composite 仍把 `surface_id` 用作 GI 输出索引；稳定 identity 到紧凑 GI slot 的映射尚未证明。当前不能把 GI 结果视为生产安全的身份查找。
- 测试源码已从旧 direct/final-buffer readback 迁移到真实 HDR target：覆盖了手写 GBuffer 的 direct/GI composite oracle、area-light CPU oracle，以及 recovery 前后的 HDR 像素比较；direct-only area-light 物理 GPU 用例现在刻意使用空 host GI surface 列表，并断言 composite pass 仍可准入。GI estimator 输出仍单独以 buffer 做算法诊断。GI-only graph 的预期 pass label 也已同步 composite dispatch 名称。以上仅表示测试代码已更新，不表示这些测试已编译或执行。
- 本 checkpoint 尚无成功构建、WGSL/pipeline 创建、GPU HDR readback、CPU oracle 对拍的执行结果或性能测量证据；direct/GI 均为 `Experimental / Unverified`，M2 未完成。

## 8. 2026-12-29 原生光照路径实地复核

本节是读代码 + 跑测试得到的**当前事实**，用于替换此前"测试存在即完成"的乐观口径。仍然不是 AAA 光照/GI 完成声明。

### 8.1 执行证据

| 检查 | 命令 | 结果 |
| --- | --- | --- |
| `prism_render_app` lib | `cargo test -p prism_render_app --lib` | `1066 passed / 67 failed`，963.78s；失败集中在 `surface_view_targets::tests`(13)、`transforms::resident_tests`(9)、`lighting_trace_gpu::tests::directional_layered_tests`(6)。这些失败源自本记录之前就已合入的 resident/transforms 重构（`draw.rs:490` "draw item is missing required dynamic render bind groups"），不是 shader 归属迁移引入。 |
| `prism_render_architecture` lib | `cargo test -p prism_render_architecture --lib` | `11892 passed / 9 failed`；9 项全部是 `lighting::contract::tests` 与 `particle::compiler::tests` 对 provider 注册表的**陈旧期望**（见 8.4）。 |
| `prism_render_material_gpu` 集成测试 | `cargo test -p prism_render_material_gpu --tests` | 66 项通过（真实 Metal 适配器，`PRISM_MATERIAL_ADAPTER backend=metal physical=1`）；`cross_backend_adapter_acceptance` 仍是陈旧测试（bind group 定义 2 个 binding，pipeline layout 只声明 1 个）。 |
| legacy 边界 | `tools/check_prism_bevy_boundary.sh --strict` | 168 个成员、7879 个 rust 文件、0 处 `bevy` 前缀命中，7.3s 通过。 |

### 8.2 已经真实成立的链路

- **direct 光照**：`pkg/prism_render_app/src/lighting_gpu.rs:1101` 的 composite compute 逐像素重建 surface；`:859` `composite_evaluate_program` 遍历 directional(`:992`，≤1024)、punctual(`:1002`) 与 area(`:1015`，固定 4 样本)，走 OpenPBR `composite_principled_pre`。真实帧图接线见 `frame.rs:2246` 的 `prism-lighting-composite-dispatch`。
- **HDR 输出**：`lighting_gpu.rs:85` `COMPOSITE_HDR_FORMAT=Rgba16Float`；物理 GPU 回读断言在 `tests/native_nonempty_lifecycle_acceptance.rs:896`（normal `[0,0,1,1]`、albedo 255、HDR≈1.0±0.002）。
- **GI（单次 GPU trace）**：`lighting_trace_gpu.rs` 是真实 GPU 软件 BVH（WGSL 有界栈）；`frame.rs:1748` 派发 trace，`lighting_gpu.rs:360` 建 reservoir，`:1056` 用 `indirect_diffuse` 合成。
- **per-view 资源**：`surface_view_frame.rs` 的 `SurfaceViewQueues`、`surface_view_targets.rs` 的 `SurfaceViewTargets`（key = camera+output+w+h），以及 `frame/surface_views.rs:205` 的逐 view 排序/去重/视口校验。

### 8.3 仍然缺失（不得当作已完成）

> **SUPERSEDED**：见 §9.2、§10、§14.1、§26（五条全部接线：shadow、reflection、GI per-view 见 §9.2 第 1–3 条，temporal 见 §10.1，AOV/EXR 见 §10.2 与 §14.1）。下列正文是 2026-12-29 的当时状态，保留作证据。

1. **shadow 只有 CPU 合同**：`pkg/prism_render_architecture/src/lighting/shadow.rs:1-5` 自述"before it is wired into the render graph"；render app 没有 cascade/shadow-map pass，composite 只吃标量 `light.visibility`(`lighting_gpu.rs:992`)。
2. **reflection 通道恒 0**（当时状态）：`lighting_gpu.rs:1061-1066` 第三实参写死 `vec3<f32>(0.0)`，composite 未绑定 env/IBL；`ProbeSplitSum` 目前只有 CPU reference provider。
3. **GI 只服务首个光照相机**（当时状态）：`frame/surface_views.rs:294-297` 对后续 view 强制 `pass.run_gi=false`，trace 资源仍是单个共享实例。
4. **无 temporal 复用与降噪**（当时状态）：两个 GPU 光照文件都没有 history 命中。
5. **无正式 AOV 导出**（当时状态）；`target.rs:90` 只有 64B/px 的 response 中间产物。

### 8.4 provider 注册表已扩容，contract 测试未跟上

`pkg/prism_render_architecture/src/lighting/recipe_backend.rs:282-286` 现在注册 5 个 provider：`DirectStochasticRt`、`DirectStochasticVsm`、`SpecializedDeterministic`（`RecipeProvider::DirectRis`）、`WorldRestir`（`WorldRestirCpuReference`）、`ProbeSplitSum`（`ProbeSplitSumCpuReference`）。`contract.rs` 里 7 项断言仍按"只有前 3 个注册、WorldRestir 必被判 `Unavailable`"编写，需要按 v21 的口径决定 CPU reference provider 是否计入 `has_execution_backend()`，再统一更新断言——**不能靠放宽断言让它变绿**。

### 8.5 legacy 渲染树已彻底解耦

- 21 个 legacy `.wesl` 快照迁到 `pkg/prism_render_shading/tests/fixtures/legacy_shaders/`，命名空间改 `legacy_shaders::`，作为历史 oracle 而非生产代码。
- 31-pass 清单、gate matrix、边界脚本改读 `pkg/prism_render_architecture/tests/fixtures/`（冻结 commit 见其 README），不再扫描 `pkg/prism_render_scene`。
- 旧 crate 已被删除；`grep -rn prism_render_scene pkg crates tools` 只剩 v21 文档与单行注释里的历史说明。

### 8.6 下一阶段门（按顺序，每项都要有物理 GPU 证据）

1. **shadow**：depth-only caster → cascade/spot map → composite 逐像素 PCF 替换 `light.visibility` 标量；验收：visibility 图与 CPU oracle 逐像素一致 + HDR 与 reference_pt 对拍。
2. **reflection**：给 `ProbeSplitSum` 注册 GPU provider（prefiltered env cube + DFG LUT），填上 composite 的 reflection 通道；验收：固定 roughness 序列的 GPU readback 与 split-sum oracle 一致。
3. **GI per-view**：把 trace/reservoir 提到 per-view，去掉 `run_gi=false`；验收：双相机各派发一次 GI。

## 9. 2026-12-30 检查点：8.3 的 shadow / reflection / GI per-view 全部接线后的实测状态

本节只写实测与代码位置，不含推断。§8 保留为 2026-12-29 的历史口径。

### 9.1 执行证据

| 检查 | 命令 | 结果 |
| --- | --- | --- |
| `prism_render_app` lib | `cargo test -p prism_render_app --lib` | **1239 passed / 0 failed / 790.80s**（Apple M2 Metal，含真机 GPU 用例） |
| `prism_render_architecture` lib | `cargo test -p prism_render_architecture --lib` | **11903 passed / 0 failed / 40.12s** |
| `prism_render_material` lib | `cargo test -p prism_render_material --lib` | **1128 passed / 0 failed / 11.10s** |
| `prism_render_shading` lib | `cargo test -p prism_render_shading --lib` | **3522 passed / 0 failed / 6 ignored / 34.58s** |
| `prism_render_material_authoring` lib | `cargo test -p prism_render_material_authoring --lib` | **21 passed / 0 failed** |
| recovery 定向（真机） | `cargo test -p prism_render_app --lib -- recovery:: --test-threads=1` | **15 passed / 0 failed** |
| 设备丢失/恢复回归 | `-- device_loss::` / `-- transforms::` | 2/0、22/0 |

§8 记录的 `1066 passed / 67 failed`、`11892 / 9` 已全部关闭；关闭过程里修掉的两个真 bug 见 9.3。

### 9.2 §8.3 五条缺口的现状

1. **shadow（已接线，仅 directional）**：`pkg/prism_render_app/src/shadow/{mod,cascade,caster,composite,frame,map}.rs` + `src/shaders/shadow_caster.wgsl`；render graph 插 depth-only caster pass（显式 `DepthLoadOp::Clear(1.0)`，与 reversed-Z 主通道的清 0 不同），composite 在 group 3 采样级联图并把 `clamp(light.visibility,0,1) * shadow_visibility(...)` 乘进 directional 分支。`target_pass` 默认绑中性 fallback group（独立零初始化 uniform/matrix 缓冲、`cascade_count = 0` 时 shader 提前返回 1.0），只有真插入 caster pass 的帧才升级成 live group。证据：`pkg/prism_render_app/text/unit/shadow_gpu.rs`（整帧 `caster_draws == 2*layer_count`、遮挡像素 ×4 变暗、跨 cascade 边界 9 采样无亮缝）+ shadow 单测 46/0。
2. **reflection（已接线，CPU bake + GPU split-sum）**：`src/reflection/{mod,bake,env,composite,resources}.rs`；composite group 0 追加 binding 2/3/7/8/9（不新增 bind group，保持 baseline `max_bind_groups = 4`，storage 仍 row=8 / bindless=9，采样纹理 12→14 ≤ 16）。单次散射 `prefiltered(R, lod) · (F0·scale + bias)`、多次散射 `E(N)/π · F_ms · (1 − E_ss)` 取自 `recipe_backend::execute_probe_split_sum` 与 `particle::ggx_energy_compensation` 的同一表达式；env cube / irradiance cube 在 CPU 上按 reference 的同一求和顺序烘焙，使 D1 比的是 shader 而不是 filter 宽度。无环境时 `flags = 0`，函数首行返回 0，与接线前逐位相同。D2：白炉 0.99975～0.99994；roughness 0.05→1.0 单调不增 0.4003→0.3320；`PRISM_REQUIRE_GPU=1 ... -- reflection` 29/0。
3. **GI per-view（已接线）**：`TraceViewSlot` 按 `(camera, revision)` 持有一份 hit output / upload slot / scatter buffer，`prepare_views` 同帧复用，视图消失或 generation 变化即退休；`GiViewBudget{max_views,max_rays}` 达上限记 `SkippedBudget(ViewCount|RayCount)` 而不是静默降级。`run_gi=false` 的“只服务首个光照相机”限制只在“一帧只有一份 trace”的历史入口保留，窗口/多相机路径已按 view 派发。证据：`text/unit/lighting_gpu_view_lanes.rs`（双相机拿到两个不同 `gi_output` BufferId/bind group，同相机复用同一 lane）+ `lighting_trace_gpu::tests` 121/0。
4. **temporal 与降噪**：仍然缺。两个 GPU 光照文件都没有 history 命中/重投影；`GiDiagnostics` 只统计派发。
5. **正式 AOV/EXR 导出**：仍然缺。`target.rs` 只有 64B/px 的 response 中间产物。

### 9.3 本轮修掉的两个真 bug

- **glint / 各向异性镜面 lobe 恒为零**（`7d4394e7bb`）：`directional_codegen/transport.rs` 的 `emit_glint_reflection_lobe` 与 `emit_anisotropic_reflection_lobe` 把 Smith 可见性写成 `select(1.0e6, lambda, cos <= 1e-6)`；WGSL `select(f,t,cond)` 在 cond 为真时返回 `t`，于是**非掠射**分支拿到 `1e6` 的 lambda backstop（应为 `select(lambda, 1.0e6, cos <= 1.0e-6)`，同文件 `emit_layer_geometry` 的 `layer_lv/layer_ll` 本来是对的）。探针：`layer_rplv = layer_rqlv = layer_rpll = layer_rqll = 1e6`（正常入射应为 0）⇒ `layer_rr = 9.7e-9`（应 0.01943）。修后真机 GPU 与 CPU 一致（`max_abs = 1.33e-3`、`max_rel = 6.62e-4`），`-- directional_layered_tests` 26/0。
- **设备恢复永久卡在 `Recovering`**（`fe68a26e1d`）：`systems.rs:370-377` 的 `drive_render_schedule` 在恢复帧直接 return、整帧不跑 `Render` 调度，而 `extract_native_geometry`/`prepare_native_geometry_gpu` 正挂在 `RenderSystems::Extract`，于是 geometry 冻在丢设备前的 delta，`rebuild_post_startup_resources` 又无条件要求 full snapshot ⇒ 互相等待、attempts 只增不减。修法：恢复帧内用 `crate::extract_geometry_projection(&SceneRegistry, true)` 现算权威投影；`accept_{scene,geometry}_projection_for_device` 在本代 GPU 状态已 prepared 时接受合法 delta；延后门改成“每代最多延后一次”（`state.deferred_generation != Some(gen)`），超时硬报错而非静默自旋。

### 9.4 下一阶段门（按顺序，每项都要有物理 GPU 证据）

1. **temporal**：GI/reflection 的 history 复用 + 重投影（含 disocclusion 判定与 motion vector），验收：静止相机下 8 帧后噪声方差相对单帧下降、移动相机无拖影（与单帧 reference 逐像素对拍）。
2. **AOV/EXR**：直接光/间接光/反射/阴影 visibility 分通道导出，验收：各通道之和等于合成 HDR（容差内）。
3. **many-light**：punctual/spot 聚类 + 重要性采样（今天 composite 是 ≤1024 directional 的线性循环），验收：>1024 灯时每像素耗时与参考图都不退化。
4. **shadow 覆盖**：目前只有 directional 级联；spot/point 仍走标量 `light.visibility`。

## 10. 2026-12-30 检查点（续）：GI temporal 复用与正式 AOV/EXR 导出

§9.2 的第 4、5 条（temporal、AOV）在本节落地，§9 保留为上一检查点口径。本节只写实测与代码位置。

### 10.1 GI temporal：按 stable surface id 累积，不做屏幕空间重投影

- **为什么不需要重投影**：`gi[i]` 的内容是 `surface.albedo.xyz * selected_radiance * (cos(primary_normal, dir)/π) * visibility * reservoir_weight`（`pkg/prism_render_app/src/lighting_gpu.rs:448-457`），**不含任何相机项**；composite 只按 surface 索引读 `.xyz`（`:1060`、`:1646`）。reservoir 的随机性本就按 `(frame, surface, ray)` hash（`lighting_trace_gpu.rs:474-484`），所以历史按「view lane × surface stable id」对齐即可，与相机姿态、深度、motion vector 都无关。这是与 TAA 最大的差异，也是本设计刻意放弃屏幕空间重投影的理由：没有重采样就没有失配/拖影。
- **数据与容量**：每 view lane 一份 history，`GI_HISTORY_SLOT_BYTES = 32`、`GI_HISTORY_BYTES = MAX_LIGHTING_SURFACES(1024) × 32 = 32 KiB`（`lighting_gpu.rs` 常量区；`GiViewLane` 的 `history` 字段），上限仍由 `MAX_TRACED_VIEWS = 4`（`lighting_trace_gpu/gi_views.rs:107`）约束，合计 128 KiB。
- **混合**：`GI_TEMPORAL_SAMPLE_CAP = 8`，权重 `w = n / (n + 1)`、`n' = min(n + 1, cap)`，即稳定后每次只注入 1/9 的新样本。**故意不做邻域 clamp**：GI 值按 surface 身份索引，结构上不可能空间拖影，clamp 只会白丢信息。
- **失效**：surface id 不匹配、或 `HistoryEpochs`（`scene` / `lighting` / `material`）与 lane 记录的 epochs 不同、或 `GI_TEMPORAL_SHADER_VERSION` 变化即重启累积；**相机 cut / 移动不作废**。帧级 epochs 在 `systems.rs` 由 `HistoryEpochs { scene: light_scene_identity, lighting: light_scene_epoch, material: radiance_revision, origin: 0 }` 构造并调 `reconcile_gi_history_epochs`，其中 `radiance_revision` 的既有语义就是「material/texture 求值变化时才前进」（`lighting.rs:641`），因此直接充当 material epoch（`d57b06e8a8`）。
- **接线**：`fe6e952e05` 在 GI dispatch 与 `buffers.publish(lighting.gi_output, gi_output)` 之间插 `"prism-lighting-gi-temporal-blend"`，条件 `lighting.run_gi && lighting.gi_temporal.is_some()`。**该门不可省**：`lighting_gpu.rs:7241` 每帧把 `gi_output` 零化，`run_gi == false` 时若仍混合，画面会被逐帧拉黑。
- **证据**：`text/unit/gi_temporal_history.rs`（S1 纯函数 10 条：cap 饱和、identity 变化重启、epoch 失效、shader version 失效、`w = n/(n+1)` 数值）＋ `text/unit/lighting_gpu_gi_temporal.rs`（真 Metal：首帧直通 `[1,2,4]`、第二帧 `[3,6,12] → [2,4,8]` 且 samples=2、`invalidate_gi_history` 后 `[8,8,8]` 原样且 samples/valid 回 `(1,1)`）。`PRISM_REQUIRE_GPU=1 cargo test -p prism_render_app --lib -- gi_temporal` = 11/0。

### 10.2 AOV 与 EXR 导出

> **SUPERSEDED（末条"已知限制"）**：见 §11.1（`AovCapture::admit()` 的逐 composite 决策已删，改为每张输出图决策一次，`InconsistentLighting` 不再触发）。

- **通道集**（`pkg/prism_render_app/src/aov.rs:65-110`）：`DirectDiffuse`、`DirectSpecular`、`Indirect`、`Reflection`、`Transmission`、`Emission`、`ShadowVisibility`。前六个的 RGB 之和**恰好**等于合成 HDR（`AovChannel::RADIANCE`）；`ShadowVisibility` 是标量（红通道复制到 RGB）。注意 `DirectDiffuse`/`DirectSpecular` 是复合里那一个 direct 值按介质 slab 能量做的**能量拆分**，不是逐 lobe 的 BSDF 求值（注释已写明）。
- **GPU 布局**：`group 1 binding 8` 的 storage texture，行带堆叠成单张 `(width, 7 * height)` 的 `Rgba16Float`（`AovChannel::COUNT` 层）。选这个位置是因为它是 `composite_target_layout` 里唯一的空洞，且是 storage **texture** 而非 buffer，所以 `composite_storage_buffer_count`（row=8 / bindless=9）两条预算合同一字未改。上限：`7 * height ≤ 16384` ⇒ 高度 > 2340 无法捕获（`AovTarget::new` 返回 `None`，显式而非静默）。
- **EXR**：零依赖 writer/reader（`pkg/prism_render_app/src/aov/exr.rs`），FLOAT 数据、magic `0x01312f76`、version 2、8 个必需属性、25 个 channel、扫描线偏移表；拒绝错 magic / multipart / deep / 压缩 / 截断 / 空尺寸。`AovSet::{encode_exr, decode_exr, write_exr, read_exr, from_stacked_planes, to_stacked_planes}`。
- **生产接线**（`ba594e9452`）：`PrismRenderPlugin::with_aov_output(path)`，默认关；`AovStatus::{Written{path,frame}, Unavailable{reason}, WriteFailed{reason}}` 三态，不允许静默降级。不新增 graph pass（复用 composite pipeline 换 bind group + 帧后独立 transfer），故 pass-label 白名单无需改。
- **D2 数字**：6 通道求和 vs `combined()` 的 `max_abs = 1.5258789e-4`（16×16 视口）；**1024 个 combined 采样在 AOV 与 plain pipeline 之间 `to_bits()` 全等**（即关开关时逐位不变）；无阴影时 visibility 恰 1.0，`light.visibility = 0.5` 时 0.5；255 个无效 surface 像素全 0。`--lib -- aov` 20/0、`--test aov_frame_export` 2/0。
- **已知限制（未解决）**：`admit()` 仍拒绝「非空 registered response source」的帧。根因不是程序形状而是**帧形状**：`frame/surface_views.rs:835-862` 要求同一帧所有 lighting pass 共享 `composite_pipeline`，而 AOV 目标只穿过 view-less 的 canonical composite，带 GI lane 的 view 走 `target_pass_for_view`（无 AOV 参数）⇒ AOV/plain 混用必然 `InconsistentLighting`。`633b50a2f7` 先把 registered pipeline 拆成 `(source, variant)` 双槽（`CompositeTargetCache::{registered_pipeline, registered_pipeline_aov}` + `LightingGpuPass::is_aov()`），这是「整帧统一变体」的前置件；真正的解锁要把 AOV 目标穿过 per-view pass 并规定 `lit_views > 1` 时拒绝捕获。

### 10.3 本轮其它真 bug 与质量修复

- **TAA resolve 在无 `FLOAT32_FILTERABLE` 的适配器上非法**（`e5ead9d697`）：`target.rs:97` 的 `TAA_REACTIVE_FORMAT = R32Float`，shader 只用 `textureLoad`，但 resolve layout 的 binding 3 声明成 filterable `Float`。此前没暴露是因为帧从不 `poll_wait()`、硬件验收走延迟假队列。修法：布局抽成 `resolve_bind_group_entries()`，binding 3 改 `UnfilterableFloat`，新增 D1 `taa_history::tests::the_reactive_binding_matches_the_shader_load`。
- **particle 全量并行 flake**（`0a6a2a4045`）：GPU pipeline 由工作线程构建、经 mpsc 回队列，单次 `app.update()` 在高负载下收不到 ⇒ 断言改成最多 64 帧轮询，并删掉只在「恰好一帧」成立的 `frame() == 1`。
- **lobe 缩减策略均衡化**（`58ecdff288`）：超 `MAX_STATIC_EXPANDED_NODES` 时不再反复砍最外层 interface，而是每轮对所有 rough interface 同一几何减半（`*lobes = (*lobes/2).max(1)`）。实测 `[1,4] → [2,2]`、`{3:1,4:4} → {3:2,4:2}`、coverage `[2,2] → [2,1]`；`prism_render_material` 1129/0、`PRISM_REQUIRE_GPU=1 -- dag` 3/0。约束由 `assert_balanced_budget` 钉住（总分支 ≤ 预算、每 interface ∈ {1,2,4,8}、`max ≤ 2*min`、禁止旧的 `min==1 && max>=4`）。
- **DAG 求积分支与 interface 配额不一致**（`18be96e235`、`ad900316fd`、`b578b5de2d`）：codegen 原来固定 `branches = ROUGH_LOBE_COUNT`，与 `plan.interface_lobes` 不匹配；改为逐 interface 取配额后，nonlinear static `max_abs` 1.014e-2 → **2.06e-4**、layered DAG 4.798e-2 → **2.438e-3**（oracle 一行未动）。

### 10.4 执行证据（本节提交后）

| 检查 | 命令 | 结果 |
| --- | --- | --- |
| GI temporal | `PRISM_REQUIRE_GPU=1 cargo test -p prism_render_app --lib -- gi_temporal` | 11 passed / 0 failed |
| AOV | `--lib -- aov` / `--test aov_frame_export` | 20/0、2/0 |
| temporal lane（per-view） | `--lib -- lighting_gpu::gi_view_lane_tests` | 通过（双相机各自 history/bind group、surface=0 → None） |
| material（lobe 均衡） | `cargo test -p prism_render_material --lib` | 1129 passed / 0 failed |
| DAG 对拍 | `PRISM_REQUIRE_GPU=1 cargo test -p prism_render_app --lib -- dag` | 3 passed / 0 failed / 168.36s |
| TAA / particle / recovery 定向 | `--lib -- taa_history::` / `-- particle::` / `-- recovery:: --test-threads=1` | 全绿 |

### 10.5 下一阶段门

> **SUPERSEDED（第 3、4 条）**：见 §29（GI 空域降噪已落地，默认关）与 §14.1/§15/§28/§30（区域光阴影已进 atlas，并有 PCSS 变核与按形状铺 tap）。第 1 条由 §11.1 关闭；第 2 条只部分关闭（§12.1 tile 剔除、§17 树剪枝，两者未合并）。

1. **AOV 解锁 per-view**：把 AOV 目标穿过 `target_pass_for_view`，整帧统一变体；`lit_views > 1` 时显式拒绝捕获（每个 view 各有自己的 target，AOV 栈只能服务一个）。验收：开启 `with_aov_output` 的完整生产帧写出 EXR，通道和 == combined（1e-3 + 1%），且关闭时逐位不变。
2. **many-light**：>64 光源时的候选聚类与重要性采样（今天每 surface 候选上限 64、`LightTables` 线性遍历，area 光 rect/disk/capsule 只有解析积分）。验收：>1024 灯时参考图与耗时都不退化，超预算走显式状态而非静默。
3. **GI 降噪与 AOV 的 indirect 通道**（空间滤波已由 §29 补上，默认关；AOV indirect 通道仍未单独验证）：今天 indirect 通道在 `run_gi == true` 时未单独验证；temporal 之外还没有空间滤波。
4. **区域光阴影**（已被 §14.1/§15/§28/§30 取代：area 光已进 atlas，有 PCSS 变核与按形状 tap）：只有 directional 级联；area 光仍走标量 `light.visibility`。

## 11. 2026-12-30 检查点（三）：AOV 端到端、区域光阴影策略、光源层次

本节记录 §10 之后的三块进展与它们的**真实边界**。凡未接线者一律标注"未接线"，不写作已完成。

### 11.1 AOV 已穿过 per-view pass（§10.2 的限制解除）

- `4971050491` 删掉 `AovCapture::admit()` 的逐 composite 决策，改为 `begin_output(device, generation, OutputShape { width, height, lit_views, views_cover_output }) -> Option<AovTarget>`：**每张输出图决策一次**，该图的全部 lighting pass 共享同一栈 ⇒ 同一帧不再出现 AOV/plain 两种 `composite_pipeline`，`prepare_surface_view_graph` 的 `InconsistentLighting` 不再触发。`target_pass_for_view` 因此新增 `aov: Option<&AovTarget>` 参数，`target_pass_with_aov` 补 `registered_response_wgsl`（registered 程序同样写平面）。
- 显式拒绝仍然是显式的：`lit_views > 1` → `AovStatus::Unavailable { reason }`（一个栈只能服务一个 view 的 target），view target 与输出 extent 不一致同样 `Unavailable`；同帧第二张输出图、上一帧 readback 未完成只写 `last_skip`（瞬时原因不污染 status）。
- `99bcda4300` 修了两个产品路径缺陷：registered 目标路径**此前从不**调 `after_submit`（只有 legacy 分支能导出），以及 `poll()` 在帧首导致同帧捕获被下一帧覆盖、`AovStatus::Written` 从外部不可观测——`poll()` 移到 `execute_frame` 末尾后帧末恰好是 `Written`。
- 证据：`cargo test -p prism_render_app --test aov_frame_export` 2/0，其中 `a_real_frame_writes_its_channels_and_they_sum_to_the_combined_image` 用真 GPU 跑完整帧：`captures() == 1`、`Written { path == output }`、EXR 落盘、逐 texel 六通道和 vs offscreen HDR（容差 `1e-3 + 1%`）、`compared == width * height`。关闭开关时 `--lib -- aov` 的 4096 样本逐位相同用例仍绿。
- **仍缺**：窗口呈现路径不带 `AovCapture`（只有 offscreen/registered 输出可导出）；多 view 不捕获（按设计拒绝）。EXR 无压缩 / 多 part / deep / tiled。

### 11.2 区域光软阴影：策略与 CPU 参考已定案，GPU 侧未接线

> **SUPERSEDED**：见 §14.1、§15、§28、§30（区域光阴影已接线：atlas 追加层、零新增绑定、PCSS 变核、三种轮廓、按形状铺 tap）。本文的"未接线"是当时状态。

- 新文件 `pkg/prism_render_architecture/src/lighting/shadow_area.rs`（`97ceef5abd`）把"区域光阴影"变成可验收的合同，而不是等待实现的模糊愿望：`AreaLightShape { kind: Rect | Disk | Capsule, center, normal, right, up, half_extent, length }`（`orthonormal()`、`bounds()`、`area()`、`emitter_radius()`）、`Occluder { min, max }`、`penumbra_width(radius, blocker_distance, receiver_distance)`（PCSS：`radius * (receiver - blocker) / blocker`，接触为 0，上限 `4 * radius`，非有限入参返回 0）、`area_sample_uv` / `area_sample_position`（分层网格 + 黄金比抖动；disk 同心映射、capsule 沿轴）、`solid_angle_pdf`、`area_visibility_reference(...)`（按 `cos · solid-angle` 加权的可见比例）、`blocker_search_offsets`（黄金角螺旋）、`ray_blocked` / `ray_hits_box`（slab 测试，零厚度也拦）。
- 语义选择：可见比例按**立体角**加权而不是均匀平均（均匀平均会让掠射采样过度代表），所以 oracle 与未来 GPU 实现的比较对象是同一个量。`cargo test -p prism_render_architecture --lib` = 11917/0（含 14 条 D1）。
- **未接线**（当时状态，§14.1 起已接线）：composite 今天对 area 光仍用标量 `light.visibility`；没有区域光阴影图、没有 blocker search 的 GPU 版本、没有预算/降级策略。要落 GPU，最小可行路径是「面光源中心深度图 + PCSS 核 + `area_visibility_reference` 作为 D1 对拍」。

### 11.3 光源层次（many-light 地基）：CPU oracle 已落地，未接进 GI

> **SUPERSEDED**：见 §13、§16、§17（GPU twin 的字节布局与共享遍历、接进 GI evaluator、P1 让剪枝生效）。

- 新文件 `pkg/prism_render_architecture/src/lighting/light_tree.rs`（`19729210b2`）：`LIGHT_TREE_LEAF_SIZE = 32`、`LightTreeSource` / `LightTreeLeaf` / `LightTreeNode` / `LightTree` / `LightTreeStats`、`build_light_tree(&[LightTreeSource]) -> Result<LightTree, LightTreeError>`（最长 AABB 轴 + power 加权中位数，切点量化到 32 的整数倍，确定性可复现）、`sample_light(tree, point, normal, budget, seed, visit_budget) -> LightSelection`。
- 与既有 `stochastic::select_tile_lights` 的语义**逐字节一致**：同一个 `splitmix64` / `hash3` / `unit_f32`、同一套"剩余候选 ≤ budget 时走 exact、weight = 1"的约定、重要性 `power / max(d², 1e-4)`、weight `S / (K · importance)`、重复 draw 用 `BTreeMap` 合并、输出按光源序号升序；`sampled_weights_match_stochastic_tile_selection` 用 `to_bits()` 逐位对拍。`visit_budget` 超限返回 `SkippedBudget(VisitBudget)` 而不是静默截断（截断会引入偏差）。
- 实测规模（`three_thousand_lights_scale_is_compact`，值已写进断言）：3072 灯 → 191 节点（36 B）、96 个 leaf 块、3072 条 24 B 的 leaf 记录，合计 **80604 B ≈ 78.7 KiB ≈ 26 B/灯**、depth 7。**此前 §10.5 写的"~9 KiB / 3072 灯"是错的**：它把 96 个 leaf 块当成了 leaf 记录数；只有把光源属性放进 side buffer、只在块上存 AABB 才能到 9 KiB 量级，那需要改 `LightTreeLeaf` 的字段约定。
- `cargo test -p prism_render_architecture --lib -- light_tree` = 14/0（覆盖性、AABB 紧并、确定性、exact 与暴力逐位相同、100k seed 频率对齐解析概率 < 2%、20k seed 无偏估计 < 1%、visit budget、非法输入、空/单灯边界）。
- **未接线**（当时状态，§13/§16/§17 已接线）：GI 候选仍是 `lighting_gpu.rs` 的逐 surface 64 上限 + 线性 `LightTables` 遍历；light tree 没有 GPU twin，也没有把 `visit_budget` 超限的 fallback（回落 `stochastic::select_tile_lights` 或对命中集走 exact）接进任何渲染路径。

### 11.4 已知的测试债务（不是产品回归）

> **SUPERSEDED（第 1 段）**：见 §12.2（`lighting_m1_acceptance` 已从 0/4 修到 4/4，`--tests` 全部二进制 0 failed）。第 2 段"集成目标不在 `--lib` 里"仍然成立，且 `.github/workflows` 至今没有一条命令跑 `prism_render_app`——见 §32.3。

- `pkg/prism_render_app/tests/lighting_m1_acceptance.rs` 在 HEAD 上 4/4 红，全部是**期望值与现行设计脱节**：去重纹理数仍写 6（现为 8，三张 position 平面各一张独立 `R32Float`）、`assert_target_group` 仍假设 group 1 全是 texture view（现有 13 个 entry，binding 6 是 buffer、7/8 是 HDR/AOV 视图）、且 fixture 从不发布材质（冷帧 `MaterialSnapshotUnavailable` ⇒ 没有 lighting pass ⇒ `target_groups()` 为空）。修复中，判据见 `tests/native_nonempty_lifecycle_acceptance.rs:480-510` 的发布与预热写法。
- 结论性提醒：`cargo test -p prism_render_app --lib`（1239 用例）一直是本轮的验收口径，`tests/` 下的集成目标不在这条命令里，因此它们会静默腐烂；下一阶段门之一是把集成目标也纳入常规回归。

## 12. 2026-12-30 检查点（四）：forward+ 分块光源剔除、集成测试进入常态

本节记录 many-light 的 GPU 主干与「集成目标也能全绿」这件事，并明确它们的边界。

### 12.1 composite 不再是「每像素遍历全部光源」

- `aadcefcd29` 增加 `prism-lighting-light-cull-compute`：每 **16×16** 像素一块，把**有 range 的 punctual** 光源按块剔除，命中块按「重要性 = 亮度 / max(d², 1e-4)」排序取前 `LIGHT_CULL_TOKEN_CAP = 64`；`256f024ec8` 把它作为 `prism-lighting-light-cull` 图 pass 排在 composite 之前。
- 布局：**没有新增 storage buffer、没有第五个 bind group**（composite 已用满 4 组，`Limits::baseline()` 的 `max_bind_groups = 4`）。剔除索引写进 group 1 的 `binding 13`：`texture_storage_2d<r32uint, read_write>`，`word = tile * 65 + slot`（slot 0 是计数），cull 写、composite `textureLoad` 读。实测 limit（Apple M2 / Metal）：`max_storage_textures_per_shader_stage = 32`（wgpu 可移植下限 4，当前用 3：HDR、AOV、tile 列表）、`max_storage_buffers_per_shader_stage = 29`（可移植下限 8，composite 仍 8）。
- 保守性：**不用相机 tile 视锥**，而用 GBuffer position 平面的实际像素 AABB。原因有二：composite 这条缝只带相机 position、没有 view-projection；且引擎有 transmission/subsurface/specular lane，视锥外的光源仍可能贡献。无覆盖像素的 tile 保留全部光源，无法定界（非有限位置）的 tile 直接 `FULL` 回落全量循环。
- 精确性证据：`punctual_count <= 64` 时**不建 target、不派发 cull pass**（`params.cull.x = 0`），composite 走原循环；`light_cull_composite_path_is_bit_identical_to_the_full_loop` 在真 GPU 上对 9×7 fixture 的全部 63 像素 × 4 通道做 `to_bits()` 比对。
- 正确性证据：`light_cull_drops_only_lights_below_the_contribution_limit` 用 200 个伪随机灯 × 3 个 tile，断言每个被剔除光源对块内**每个**覆盖像素的贡献 < 1e-6，且所有重要光源都被保留。
- 本轮抓到的真 bug：cull pass 先注册、composite 后注册，但图调度把 composite 排在 cull 之前 ⇒ composite 读到未写入的 tile word（count = 0）⇒ 65 灯帧退化成「零灯」图像。根因是 `frame.rs` 给 composite 传的是**导入时的原始 handle**（version 0、无生产者），而非 cull pass `write_storage_texture` 铸出的新版本，SSA 调度器因此画不出依赖边。修复前 `gpu = [0.09075928]` vs oracle `[1.1252029]`，修复后 `[1.1240234]`。
- 边界（必须当作未完成）：**directional 与 area 光源不参与剔除**（前者无限远、后者无 range，都无法证明零贡献），因此 3000 个 area 光源仍是逐像素线性；`RenderFrameStats::light_cull_overflow_tiles` 已声明但未填充（计数器在 GPU 上，host 读回是自愿行为）；窗口呈现路径接了 `light_cull_passes` 计数与断言，但没有窗口帧真跑过 cull；AOV + cull 只有结构性覆盖。

### 12.2 集成目标不再是「静默腐烂」的那一半

- `cargo test -p prism_render_app --tests` 全部二进制的当前数字：`aov_frame_export` 2、`ecs_columns` 18、`ecs_columns_incremental` 16、`ember_graph_compile` 13、`lighting_m1_acceptance` 4、`material_performance_evidence` 6（2 ignored）、`material_texture_view_gpu` 3、`native_draw_evidence` 4、`native_full_frame_acceptance` 1、`native_nonempty_lifecycle_acceptance` 34、`native_particle_full_frame_acceptance` 1、`native_performance_evidence` 3、`native_rhi_probe` 1（1 ignored）、`native_shader_ownership` 1、`offscreen_output` 2、`texture_target_gpu` 1，全部 0 failed；`--lib` 同步 **1291 / 0**。
- `da70440b5c` 把 `lighting_m1_acceptance` 从 0/4 修到 4/4，顺带把口径改得更严：group 计数从「全局 1 个」改为「**每个被复合的 offscreen target 各 1 个**」，并用 `destroyed_bind_groups` 过滤已退休的 group（探针只记录不删除，旧写法会数到退休 group）；fixture 补了「发布 canonical `BuiltinProgram::Lit` 材质 + 必须有相机」，因为零相机时 `manual_view_position` 是 NaN 且 `target_pass` 静默返回 `None`（`frames_failed` 也是 0）。
- `c52b5c2e44` 让 registered-output 验收期望 **5** 个 compute dispatch（新增的是 `prism-lighting-gi-temporal-blend`），取证方式是把 `CompletionGate` 扩展为记录 `ComputePipelineId` 与 pass label，逐项比对顺序。

### 12.3 一个真实的产品回归（不是测试债务）

- `c30a133142` 修掉：`fabric_frame::append_native_surface_identity` 用**整帧 items** 去编译一个只含 `SURFACE_IDENTITY_PASS` 的切片，而 `validate_payload` 要求 feature 声明的 payload 被图中某个 pass 引用 ⇒ 只要真实 app 帧含 particle item 且带 surface identity view，图编译必然 `PayloadNotReferenced(PARTICLE_FEATURE_ID)`、帧不提交。修复是把递交项过滤到 `RenderDomain::Surface`（`compile_active` 的文档本来就写明「只递交本切片真实的 import」），编译器契约未放宽（`render_fabric` 217/0 仍守）。
- 该缺陷自 `44a39963cb`（native particle fabric 相位下放）起存在，暴露方式是新增的 `native_particle_full_frame_acceptance`。

### 12.4 下一阶段门（按顺序）

1. **area 光源进入 tile 剔除**：需要可证明的 epsilon 截断预算（area 无 range，逆平方不为零），并保持「≤ cap 时不派发、输出逐位不变」。
2. **area 光源阴影的 GPU 实现**：面光源深度图 + PCSS 核，D1 对拍 `shadow_area::area_visibility_reference`。
3. **light tree 的 GPU twin 与 GI 候选接线**：`visit_budget` 超限时的 fallback 也必须显式（回落 `stochastic::select_tile_lights` 或命中集 exact）。
4. **GI 命中点的直射能量**：当前 trace 的候选辐射只积分自发光 `Le`（`albedo * Le * cos / π`），命中点的光源直射完全缺失；落点在 `prism_render_architecture::ray_scene::native_material_evaluator`，该目录目前有第三方未提交改动，必须先避让。
5. **窗口路径的 cull / AOV 覆盖**与 **temporal 降噪**（今天只有按 stable surface id 的 EMA，没有空域降噪）。

## 13. 2026-12-30 检查点（五）：light tree 的 GPU 布局与共享遍历

§11.3 只交付了 CPU oracle，§12.4 把「GPU twin」列为下一道门。本节记录它的前两级：字节布局与遍历，以及为什么必须先有它们。

### 13.1 为什么不能直接把 `Vec<LightTreeNode>` 上传

CPU 树用 `[f32; 3]` 存包围盒与中心。WGSL 把聚合体对齐到 16 字节，`vec3<f32>` 后必然插 4 字节填充——同一段字节在两侧会被读成不同的结构。因此 `lighting::light_tree_gpu` 定义**唯一**允许共享的布局，把填充显式写出来：

| 记录 | 字段 | 字节 |
| --- | --- | --- |
| `GpuLightTreeNode` | `bounds_min: vec4` / `bounds_max: vec4` / `importance: f32` / `first_child: u32` / `count: u32` / `_pad: u32` | 48 |
| `GpuLightTreeLeaf` | `center: vec4` / `radius_and_power: vec2` / `light: u32` / `_pad: u32` | 32 |
| `GpuLightCandidate` | `light: u32` / `importance: f32` | 8 |

两条不变式：记录字节数都是 16 的整数倍（`storage` 数组在两侧同 stride），importance 与 power 按位存储、往返不丢精度。`repr(C, align(16))` 让 Rust 侧的对齐也等于 WGSL 的 `vec4` 对齐，`encode` 拒绝非有限值（否则 NaN 会被排序到最前），`write_nodes`/`write_leaves` 拒绝过短的缓冲（否则树被静默截断）。

### 13.2 一套遍历，两侧共用

`LIGHT_TREE_GPU_WGSL` 带 `lt_collect_candidates`：深度优先、左子树先弹（与 CPU oracle 的 pop 顺序一致）、同样的 AABB/平面剔除、同样的 `power · max(cos, 1e-3) / max(d², 1e-4)` 重要性。与 CPU 侧的三处差异都是被迫的、且都在接口上写明：

- **没有 64 位整数**（WGSL 无 `u64`），所以 twin 的 salt/draw 是 32 位推导（`gpu_light_hash`/`gpu_light_salt`/`gpu_light_draw`），与 `light_tree::light_selection_salt` 的 `splitmix64` 是两套序列，**不混用**：调用方要么回放 CPU oracle 的 draw，要么回放 GPU 的，没有第三种。
- **没有动态分配**，候选数组由消费方提供，栈固定 `array<u32, 64>`（`LIGHT_TREE_GPU_MAX_DEPTH`）。容量或深度不够时返回 `candidate_overflow`/`visit_overflow` 而不是截断——截断的候选表会让 `1/(K·p)` 估计产生偏差，这是 many-light 里最容易悄悄出错的地方。
- **不排序**：GPU 侧只收集 `(light, importance)`，排序与合并留在消费方（WGSL 没有动态排序）。

### 13.3 证据（D1，无需设备）

- naga **解析 + 类型检查**整个 snippet（`the_traversal_snippet_type_checks_as_wgsl`），并检查 WGSL 结构体的 `size`/`alignment` 与 Rust 打包记录相等（`the_wgsl_record_sizes_equal_the_packed_ones`）——两侧布局从此不可能静默漂移。
- 逐位对拍：`gpu_light_importance` 与 `light_tree::light_importance` 在 4 个点 × 4 个法线（含掠射、背面、零法线）上 `to_bits()` 全等（`the_gpu_importance_matches_the_cpu_oracle`）。
- 往返：3072 灯树逐字段比对（importance/power 按位），leaf 块数与 `LightTreeStats::leaf_count` 一致，写入缓冲的 stride 与 `bytemuck::cast_slice` 解码一致。
- draw 序列：确定性、落在 `[0, 1)`、4096 次 draw 的 8 个分箱偏离期望值均小于 25%。
- 数字：`cargo test -p prism_render_architecture --lib -- light_tree` = **29 / 0**；`--lib` 全量 **11946 / 0**（42.65s）。

### 13.4 D2 证据与一条必须记住的数值事实

`2a76a1429f` 把遍历放到真机（Apple M2 / Metal）上跑，与 Rust 镜像逐项对拍，四组配置共 1213 个候选（48 灯 / cap=1 候选溢出 / budget=2 访问溢出 / 3072 灯 191 节点 + 3072 leaf = 107472 B）：

- **结构逐位相等**：`count`、`visited`、`candidate_overflow`、`visit_overflow`、每个候选的 `light` 索引与顺序，1213/1213 全部 bit-for-bit 一致。这是遍历契约，必须严格。
- **权重不逐位**：`importance` 相差 0~19 ULP（相对最大 1.25e-6），测试用 1e-5 相对预算（8× 余量）而不是等值断言。

根因已用探针坐实，两条都要记住：

1. **Metal 后端默认 fast math**。`wgpu-hal` 30.0.1 对每条 pipeline 都用裸 `MTLCompileOptions::new()`（`wgpu-hal-30.0.1/src/metal/device.rs:272`），Apple 默认 `fastMathEnabled=YES`，`/` 与 `sqrt` 被编成 `div.approx` / `sqrt.approx`。**同样的输入、同样的 shader 文本，单次 `power / falloff` 就可能差 1 ULP**。因此任何「GPU 与 CPU 逐位相等」的期待，在没有关闭 fast math 之前都不成立——这条对后续所有 D2 对拍都适用，写断言时要么给 ULP 预算，要么只要求结构相等。
2. **镜像必须与 shader 同序**。初版镜像用 `center_dot / distance`，shader 用 `dot(normal, delta / distance)`：实数域等价，f32 不等价，三项相消时误差被放大到 19 ULP。镜像已改成逐分量先除再点积（与 shader 同序），偏差回落到 1~2 ULP 量级。这条的教训是：**"数学等价"不是"数值等价"，镜像要照抄运算序列，不是照抄公式**。

### 13.5 仍然缺的那一半

- **没有接进 GI**：`lighting_trace_gpu` 的 bind group 0 已经是 8~9 个 storage buffer（`rays`/`hits`/`triangles`/`attributes`/`outgoing`/`surfaces`/`candidates`/`evaluations`/`nodes`），`max_storage_buffers_per_shader_stage` 的可移植下限是 8。twin 要进 GI 必须先决定是复用 `attributes` 的打包槽，还是走能力门控（像 `composite_bindless_admissible` 那样按适配器 limit 决定）。
- **D2 只覆盖候选收集**：同一棵树、同一查询点的候选集与权重已对拍（§13.4），但「采样 + 重采样后最终选中的光源」还没有对拍。
- **没有和 forward+ 合并**：tile 剔除解决「每像素遍历多少光源」，light tree 解决「数千光源里选哪些」，两者今天互不知情；合并点是「tile 剔除后的超预算 tile 用 tree 采样」，不是简单叠加。

## 14. 2026-12-30 检查点（六）：区域光阴影、GI 命中点直射、以及一条模型债

本节记录 §12.4 里第 2、4 道门的落地，并诚实记下一条**不是 bug、但会吃掉容差预算**的模型债。

### 14.1 区域光软阴影：复用 atlas 加层，零新增绑定

设计前提是预算，不是性能：composite 的 4 个 bind group 已满（`max_bind_groups` 基线 4），storage buffer 8（bindless 9）已到基线，**sampled texture 已 15/16**。所以「每光源一张 RSM/深度图」不是"贵"，是"绑不上"——3 张颜色附件直接 18/16。

采用的做法是复用现有 shadow atlas 的**机制**而不是它的层：同一张 `Depth32Float` D2Array、同一个 bind group、同一个 uniform 块，给 area 光源追加专用 layer，层矩阵是光源自身的投影。

- `df47e2fef8` 扩 ABI：`AREA_SHADOW_SLOTS = 8`、`SHADOW_TOTAL_SLOTS = 24`、uniform 784 B、矩阵 24 项；`validate_shape` 的容量闸门同步（否则第 17 层就 `TooManyLayers`）。
- `e33fa89483` 拟合发射面：rect/disk 生成 `ShadowAreaLight`，按发光功率取前 8 建槽。
- `a47b93562e` 把拟合从**正交**改成**从发光体中心的透视锥**（FOV 90°、near = far/64），WGSL 用 `shadow_area_distance()` 反投影。这是本轮最值钱的一次修正：正交沿 -Y 采样的是接收者自己的"光柱"，不是"从光源出发的射线"，于是半影分界落在 1.2 m 而几何真值是 2.4 m，且中间一段被错误压暗——D2 的比值扫描（x=2.2/2.3/2.4 → 0.334/0.333/0.333，x≥2.5 → 1.000）把这件事钉死。
- `1f191222d8` 修 layer 偏移：area 层原来紧接在已拟合 cascade 之后并报 `layer_count = cascade_layers + slot`，而 `frame.rs` 的 caster 循环遍历 layer 号 `0..pass_count`，于是纯 area 帧清/填 layer 0 而 composite 采 layer 16——**帧永远读不到自己的图**。现在 area 层固定落在保留偏移 `SHADOW_CASCADE_SLOTS + slot`，`ShadowFramePlan` 带 `layer_mask`/`occupied_layer_count`，空层不再付费。
- `f8e8ec8dec` composite 采样：5 tap 黄金角 blocker 搜索 → `penumbra_width` 转 texel → 3×3 PCF；每像素最多 4 个带阴影 area 光源（`SHADOW_AREA_PIXEL_BUDGET`），其余走标量 visibility。
- `a3b35208f7` 修退化投影：接收者正好在发光体平面上时 `w = 0`、uv 是 NaN，`[0,1]` 检查的两个比较都为 false 会漏过，比较结果被判成"被遮挡"——**与光源共面的网格会把自己刷黑**。现在面积路径先拒非有限投影并返回 1.0。

证据：`PRISM_REQUIRE_GPU=1 ... -- shadow` = **63/0**（17.3s，真 Metal）；`-- area` = **30/0**（33.4s，含 `light_cull_area_path_is_bit_identical_to_the_full_loop`）。`physical_gpu_area_light_shadow_darkens_its_receiver` 实测中心像素 blocked `0.0000` vs open `1.7431641`；blocker 移出锥外那帧与「无 blocker」帧四通道 `to_bits()` 逐位相同。

三条明确的政策性取舍（都不是静默近似）：
1. **槽位归属走 `ShadowAreaSlot.light_index` 反查，不写进 `LightingAreaInput.shape_kind.z`**：composite 的光表是带变更检测的增量上传，每帧写一个变化的下标会废掉那套检测。
2. **capsule 不给阴影槽**：线光源的阴影不是单张正交/透视层能表达的，计数进诊断，不给错的。
3. **transmission 瓣不乘面积阴影**（`AREA_TRANSMISSION_LOBE_UNSHADOWED = true` + explain 输出）：单发射体深度图无法表达散射后是否被挡。

已知限制：penumbra 带宽 ~0.3 m（3×3 kernel、`SHADOW_AREA_MAX_PCF_TEXELS=32`），几何真值 ~4 m ⇒ 要真宽度需要真正的 PCSS 变核，是独立一件活；AOV 的 shadow 通道仍只累积 directional（要收 area 必须先加"有槽/无槽"区分）。

### 14.2 GI 命中点直射：WGSL 早就有，缺的是 CPU oracle

任务本来假设消费侧没写。实际查下来 **`shaders/native_gi_material_evaluator.wesl:699 native_incident_context` + `:715 registered_light` 已经在命中点采样 incident 表**，候选侧读的是 `evaluations[ri*5]` 而不是 `outgoing`，生产接线在 `systems.rs:718 .with_scene_lighting(&inputs)`。真正的缺口是 CPU oracle 只把命中三角形的自发光当命中点辐射。

- `b1efe0494c` 把公式收成唯一一处：`lighting_trace_gpu.rs:297 gi_incident_diffuse_radiance` = `albedo_hit/π · Σ E_i · max(N_hit·L_i, 0) · visibility_i`；方向光用 `direction_to_light` 归一化、点光 `1/max(d², 1e-4)` × range 窗 `(1 - min(d²/range², 1)²)²` × 聚光 `cone²`。
- **运算分组与 composite 对齐**：`(E·vis)·cos` 而不是 `(E·cos)·vis`——两者差 ULP，这种不对称是本仓库反复踩过的坑（§13.4）。
- 五条 D1 护栏，其中「只有自发光」那条是全字段 `to_bits()` 比较（`radiance`/`target_pdf`/`source_pdf`/`selection_u01`/`visibility`/`position`/`normal` 全等），不是 `|x| < ε`。
- `d7a6e02644` 硬件对拍（Metal，`--test-threads=1`，**10 passed / 0 failed / 604.30s**）。

### 14.3 模型债：oracle 是 Lambert，产品 BSDF 不是

硬件的三方对拍暴露了一件必须写下来的事：

| 比较 | 最差相对误差 |
| --- | --- |
| Metal 候选辐射 vs 产品 CPU OpenPBR | **2.38e-7**（几个 ULP） |
| 纯 Lambert oracle vs 产品 CPU OpenPBR | **2.47e-3** |

也就是说硬件实现是对的，偏差全在「oracle 与 OpenPBR 的 base diffuse 不是同一个模型」。机制查清了：`specular_weight = 0 / metallic = 0 / base_diffuse_roughness = 0` 时 OpenPBR 仍带一个**常数 albedo 平移** `ε ≈ 7.5e-4`（用 `(cpu − oracle)/oracle × albedo` 反解，三个 `base_color` 都得到 7.4~7.6e-4），等价 `cpu = (albedo + ε)·E/π`。

后果与处置：
- 这条差**已经吃掉 GI 直射类 D1 容差预算的 ~2.5e-3**，未来任何收紧都会先撞它。
- 根治要 `RayHitAttributeRecord` 携带 specular 参数（ABI 改动），属于独立任务，不在本轮。
- 因此 D2 的门拆成两半：**能精确成立的一侧**（Metal vs 产品 BSDF `≤1e-4`，实测 2.38e-7）+ **机制不变量**（偏移必须是白 offset：三通道 `hi/lo < 1.05` 且落在 `5e-4..1e-3`，天花板 3e-3）。有人动了 OpenPBR 的 base diffuse，不变量会先炸——**炸的时候不要放宽这两个界**。

## 15. 2026-12-30 检查点（七）：区域光阴影的 PCSS 变核

§14.1 记下的限制是「penumbra 带宽 ~0.3 m，几何真值 ~4 m」——3×3 固定核 + 32 texel 上限把半影压成了一条线。本节把它换成真正的 PCSS：**先估遮挡物深度，再按 `radius·(receiver−blocker)/blocker` 选核半径**。

### 15.1 缺的不是核，是搜索半径

旧实现只在接收者自己的光柱里搜索 2 texel，那个邻域**永远看不到**造成长半影的遮挡物——所以换更大核只会把亮区糊平，长不出轮廓。`1570a48e19` 把搜索半径改成

```
clamp(emitter_radius / texel_at_receiver, 2, min(512, 0.5 * resolution))
```

其中 `texel_at_receiver` 由接收者深度反投影得到。这是本轮唯一"改一行就打开一档质量"的修正：搜索半径从此由光源尺寸决定，而不是跟着 PCF 核走。

其余三处：

- WGSL 新增 `shadow_area_penumbra_width`，逐行转写 CPU 的 `shadow_area::penumbra_width`（同样的非有限三连守卫、同样的 `1e-3`/`1e-4` 下限、同样的 `min(·, 4r)` 上限）。
- 钳制写成具名分支 `select(requested_texels, max_texels, requested_texels > max_texels)`，并用 `PenumbraKernel { width, texels, clamped }` 把 clamp 显式上报——**宽度值永不被钳，钳的只是 tap 覆盖范围**，否则诊断会把"截断"读成"物理上更窄"。
- `SHADOW_AREA_MAX_PCF_TEXELS` 32 → 512（= 半张 1024 atlas），shader 内再取 `min(该值, 0.5 * resolution)`。

预算：每盏受阴影 area 光 = 8 tap blocker 搜索 + 16 tap Vogel 盘核 = 24；`SHADOW_AREA_PIXEL_BUDGET = 4` ⇒ `SHADOW_AREA_TAP_BUDGET = 96`，同时进 `ShadowDiagnostics::area_taps_per_pixel` 与 `RenderFrameStats::area_shadow_tap_budget_per_pixel`。**没有新增 bind group / sampled texture / storage buffer**，`lighting_gpu.rs` 一行未改。

### 15.2 证据：带宽从 0.3 m 到 2.0 m，且随遮挡物高度单调

同一 D2 夹具（rect 4×4 发射体 @ y=4、blocker 2.4×2.4 @ y=2、地面 y=0、128 px target），按 `ratio = blocked/open` 的第一个 >0.05 与最后一个 <0.95 之间量带宽：

| 帧 | 解析真值 | 实测带宽 |
| --- | --- | --- |
| 改前（3×3 固定核） | 1.41 m 斜坡（0.99→3.81 m） | **0.3 m** |
| 改后 主帧（blocker @ y=2） | 1.41 m | **2.0 m**（1.4→0.0625、1.7–1.9→0.25、2.3/2.4→0.5 正中 2.4 m 轮廓、3.4→0.9375、3.5 起 1.0） |
| 改后 近阻挡帧（blocker @ y=1） | 0.47 m | **0.5 m**（1.4→0.1875、1.6→0.5、2.0 起 1.0） |

即 6.7× 变宽、`low_bandwidth < bandwidth − 0.5` 成立、crossing 落在 2.4 ± 0.3 m、umbra 中心 ratio 0.0（断言 <0.02）、x=3.9 处 >0.98、全程单调。blocker 移出 slab 那帧与 open 帧逐位相同（`caster_draws = 1` 证明被 slab 裁掉）。

D1：`-- shadow` **66 passed**（`shadow_area_mirror` 8 条含 policy 逐位 770 组、kernel 转换与 clamp 上报、几何斜坡 umbra 逐位 0.0、`uv=1.0 → 0.948` vs 真值 0.95、tap 预算 8/16/96）；`prism_render_architecture -- shadow_area` **15 passed**（新增 `penumbra_kernel_converts_to_texels_and_reports_its_clamp`）。

### 15.3 仍然承认的四条

1. **GPU 逐像素钳制次数无法计数**：不新增 storage buffer 的红线下没有计数器，shader 只能上报所施加的上限；精确计数在 CPU 镜像的 `PenumbraKernel::clamped` 里做。
2. 半影超过 512 texel（半张 atlas）的接收器仍会被钳成比物理更窄的阴影——诊断可见，无法避免。
3. area map 在接收者处只覆盖 ±4 m；更大/更远的接收器斜坡会被 map 窗口截断（`uv` 越界走既有 `inside = false ⇒ 1.0`）。
4. 16 tap 让覆盖率以 1/16 阶梯量化，圆盘与直线斜坡模型最多差 ~0.06（D1 容差 0.2，D2 单调断言 +1e-3）。

## 16. 2026-12-30 检查点（六）：light tree 接进 GI evaluator（P0：接通但不剪枝）

§13 交付的是「数据结构与遍历」，§12.4 的门是「接进 GI」。本节记录接通的第一级：树在管线里、被真实帧读到，但**不改变任何结果**。

### 16.1 为什么挂在 material evaluator 而不是 trace

- `lighting_trace_gpu` 的 compute shader 只有 5 个 storage buffer（`nodes`/`triangles`/`attributes`/`rays`/`hits`），**里面没有任何光照代码**：命中点的光源求和发生在 `shaders/native_gi_material_evaluator.wesl` 的两个循环里（`dc` 方向光、`pc` 点光）。
- 在 trace 里加树只会得到一个没有读者的 buffer；而 evaluator 现在是 6 个 storage、上限基线 8 ⇒ 树挂 **group 2 binding 1**（6→7），bind group 数不变（3，上限 4）。
- 树与视点无关（3072 灯 = 107,472 B），因此**不做 per-view**：一份 resident buffer，四个 view 共用。

### 16.2 头信息走 storage，不走 uniform ABI

`NativeGiMaterialEvaluatorConfig` 是已发布的 16 word 结构，`_padding: [u32; 2]` 还带 `ReservedWordsNonZero` 校验，扩它要动跨 crate 的适配器契约。因此头信息放在 buffer 自己的前 4 个 word（`[node_count, leaf_offset_words, select_capacity, visit_budget]`），shader 读 buffer 就知道这棵树有多大、叶从哪开始、允不允许剪枝——buffer 自描述，ABI 不动。

### 16.3 P0 的不变性靠「三个 0」而不是靠断言

`select_capacity = 0`、`visit_budget = 0`、`node_count` 由 header 读出。任何一个为 0，选择钩子直接返回未剪枝的灯数，`registered_light` 返回它今天返回的索引 ⇒ 求和顺序、乘法次数、累加顺序全部不变，因此帧**逐位相同**。降级路径全部绑 16 B 零值 dummy 而不报错：无 punctual、`build_light_tree` 拒绝、`encode` 深度超限、打包字节超绑定上限、`write_packed` 长度不足。

证据（D2，真 Metal）：同一 publication + 同一 registered program 跑两次探针——一次绑真树、一次绑 dummy——比较 radiance/visibility/候选几何/selection draw 的 bit pattern；响应侧的整数（valid 灯数、索引和）在 host 直接算，不复算 shader 浮点。`PRISM_REQUIRE_GPU=1 ... -- light_tree_gi_tests` = **4 / 0**；`-- incident_lighting_tests` = **10 / 0**。

### 16.4 两条写进代码的前置条件

- **缓存前提**：树按 `light_scene_epoch` 缓存。这个 epoch 同时决定灯要不要重新提取（`lighting.rs:1255`/`:1262`），所以「同 epoch ⇒ 同灯集」是可依赖的；把这条写进 `light_tree_written` 的文档，是为了让以后改 epoch 语义的人先看到这个耦合。
- **方位前提**：P0 的钩子以零向量朝向调用遍历。`lt_has_orientation(vec3(0.0)) == false`（`light_tree_gpu.rs:144-147`），于是 AABB 平面剔除被跳过、`lt_importance` 退化为 `power / falloff`——**不是变黑**，而是「背向不再是否决条件」，一旦真的剪枝就会不可预测地丢灯。所以 P1 的第一件事不是调 capacity，而是把着色法线送进这个钩子。

### 16.5 仍然缺的那一半

- **剪枝没有生效**：`select_capacity`/`visit_budget` 恒 0，3072 灯的场景仍然把每个 punctual 都加一遍（breakeven 估计 N ≈ 64）。
- **没有与 forward+ 合并**：tile 剔除是「每像素遍历哪些灯」的宽相位，树是窄相位；今天的接线先做窄相位，两者还是互不知情。
- **没有 area 光源**：`incident_lighting.validate()` 的 fail-closed 没放松，区域光仍不进 incident 表。
- **没有 GPU 侧自检**：`candidate_overflow`/`visit_overflow` 的降级分支在 P0 下不可达，因此本轮没有覆盖到；P1 必须在**第一帧就有一条会让它们发生的用例**，否则「静默截断」这类缺陷会等到用户看见噪点才被发现。

### 16.6 树绑定是可选的（否则基线适配器上 GI 会直接建不出管线）

接线的第一版把树当成必选绑定，结果 `tests::physical_gpu_offscreen_host_graph_traces_builds_gi_and_composites` 立刻报出真实回归：

```
In Device::create_pipeline_layout, label = 'native-gi-material-evaluator-pipeline-layout'
  Too many bindings of type StorageBuffers in Stage COMPUTE, limit is 8, count was 9
```

evaluator 在加树之前**恰好**用满可移植下限：group 0 两个（trace hits、evaluations）、group 1 五个（headers、parameters、texture rows、VT page table、VT config）、group 2 一个（执行表）= 8。树是第九个，于是「能渲染的设备」变成「建不出管线」。这条不能靠提高 device limit 解决——`max_storage_buffers_per_shader_stage` 是适配器事实，不是请求项。

现在的形状：`lighting_trace_gpu` 先数出不含树的 storage buffer 数，再与 `device.capabilities().limits.max_storage_buffers_per_shader_stage` 比较；不够就把 group 2 的 layout 只留执行表、把带钩子的 shader 换成原 source、bind group 只绑一个 entry。也就是说**树在这里降级为「不存在」而不是报错**，与 `composite_bindless_admissible` 的处置一致。

两条不变式（已写成合同测试 `evaluator_binding_contract_matches_portable_and_bindless_descriptors`，逐组合显式给出期望而不是重算规则，否则规则错了测试也会跟着错）：

- 可移植下限 8、非 bindless ⇒ group 2 只有 `[执行表]`；
- 上限 ≥9 ⇒ group 2 是 `[执行表, 树]`，bindless 同理（bindless 自己还要多一个 generation 表，因此它本来就需要更高的上限）。

`NATIVE_GI_LIGHT_TREE_BINDING` 作为 ABI 常量放在 `native_material_evaluator` 里，和其余绑定号同处，并在文档里点明它是**唯一可选**的绑定。

## 17. 2026-12-30 检查点（七）：light tree 让剪枝生效（P1）

§16 把树接通了但预算恒为零，本节点亮它。核心问题不是「怎么剪」而是「什么才算上界」——上一轮把这两个问题混在一起，结果差点用一个会让 NPR 材质变暗的剪枝换掉正确答案。

### 17.1 零法线不是保守，是唯一正确的查询朝向

树的重要性里带朝向因子：`oriented_importance = power · max(N·L, MIN_FACING) / falloff`。要让它成为「该灯任一通道贡献」的上界，需要

```
max(N·L, MIN_FACING) >= body_factor
```

三类消费者里只有一类成立：

| 消费者 | body_factor | 是否成立 |
| --- | --- | --- |
| `lit`（`principled_direct_channels_with`） | 恰好 `N·L` | 成立（两边同一个余弦） |
| `npr`（`stylized_direct`，`wrap ∈ [0,1]`） | 可到 1（wrap 会把背面点亮） | **不成立** |
| 任意 registered body | 自由，可以不乘余弦 | **不成立** |

因此朝向因子是**采样密度**，不是上界——`LightTreeSource::power` 的文档（`light_tree.rs`）本来就是这么写的，P0 里「零法线会不可预测地丢灯」的说法是错的：零法线查询 + 溢出退回全量循环是**精确**的，被去掉的只有「importance 恒为 0」的灯，也就是出 reach 窗、range 窗外的灯，其贡献可证为 0。

零法线的真实代价是**覆盖率**：某点 300 盏在 reach 内、只有 100 盏朝向表面时，零法线要收 300（可能溢出），真法线能装进 256。这是「速度换保守」的取舍，不是正确性差异，因此留作后续任务，且只对 `lit` 路径开（届时要同时改 `light_tree.rs` 的上界契约，不能只改调用方）。

### 17.2 选择是集合，不是抽样

遍历完成时收集到的就是 `importance > 0` 的全部灯，即可达集；上界性由 `power = max(r,g,b)` 保证（`LightTreeSource::power` 文档钉住，测试 `importance_bounds_every_evaluator_punctual_contribution` 432 次断言）。因此：

- **不加 `1/p` 权重**：这是保守剪枝，不是重要性抽样，加了反而错。
- 候选数组满（`candidate_overflow`）或访问预算耗尽（`visit_overflow`）时，shader 报 published count，取**今天的那条全量循环** ⇒ 一帧要么是精确的剪枝结果，要么逐位等于未剪枝的帧，没有第三种。
- `capacity >= punctual_count` 时头里写的就是灯数，循环路径原样保留。
- `range <= 0` 的灯（无距离窗 = 无界衰减）无法用可达性界定，于是**整帧撤销预算**，不是静默丢灯。

### 17.3 变快了还是变慢了要能说清

`light_tree_budget()`（`#[must_use]`）返回 `LightTreeBudget`，其中 `UnboundedReach` 明确表示「本帧因为有灯无距离窗而不剪枝」。没有这条，一个永远没变快的帧会安静地付一次 buffer 代价。

### 17.4 证据（D2，真 Metal）

`lattice_scene(1024)`，hit `[0,0,-1]`，cap 256 / budget 128：

- `published = 1024`，`visited = 23` 个节点，`candidates = 4`，即保留 4 盏、剪掉 1020 盏（**99.6%**）；
- 剪枝后 radiance 与全量循环 **逐位相等**（`5.8297377 == 5.8297377`）；断言仍是 `≤3e-2` 相对差，不依赖本场景「被剪掉的全是 0 贡献」这个巧合；
- 两条降级路径都由**真树溢出**触发（不是合成 flag）：cap=63 触发候选溢出、`budget = visited-1` 触发访问溢出，两者都断言 `to_bits()` 等于未剪枝路径；
- 边界：单灯发布、`punctual_count == capacity` 都逐位相同。

数字：`-- light_tree_gi_tests` **13 / 0**（162.35s）、`-- incident_lighting_tests` **10 / 0**（207.42s）、`-- light_tree`（architecture）**40 / 0**。

### 17.5 仍然缺的

> **SUPERSEDED（第 2 条）**：见 §19 与 §26（区域光已能在树里表达；incident 表也已扩出 area 记录，`lighting_mode` 升到 `3`）。仍未接线的只剩 app 侧只喂 punctual，见 §32.1。

- **没有与 forward+ 合并**：tile 剔除是每像素「哪些灯可能相关」的宽相位，树是窄相位。今天的顺序是先 tile 后树才省，但两条链各自独立编译与计数，合并（树只在 tile 预选集合上建/遍历，或 tile 直接吃树的 node 访问位）还没做。
- **area 光源不进树**（当时状态；树侧表达见 §19，incident 表见 §26）：`incident_lighting.validate()` 的 fail-closed 没放松，区域光仍不进 incident 表，因此也不参与剪枝。
- **registered body 不能引用 `lt_*`**：`covered_gpu.rs` 会重编 registered body 但不注入 light-tree 文本，任何在 body 里出现的 `lt_*` 符号都会编译失败。遍历计数因此不对外发布（测试改用「枚举 count + light id 求和」观测）。
- **没有 GPU 计时**：RHI 不给时间戳，剪枝的收益只能用 CPU 侧节点访问数与候选数间接表示。

## 18. 2026-12-30 检查点（八）：AOV 阴影通道收区域光

§14.1 记的是「区域光阴影落进 atlas」，§14.2 的 AOV 七通道里 `shadow_visibility` 当时只累计方向光。本节补上这一半。

### 18.1 通道语义决定了怎么收

`shadow_visibility` 不是「第一盏灯的可见度」，而是**该像素所有被着色的光源的照度加权平均可见度**（`aov_accumulate_shadow_visibility` 按 Rec.709 亮度加权）。所以区域光要进来，只有一种正确写法：`aov_accumulate_shadow_visibility(area_shadow, illuminance)`，其中 `area_shadow` 是该灯共享的逐光标量可见度（`shadow_area_visibility` 的结果），`illuminance` 是该采样点的实际照度。

区域光可见度是**逐灯**而不是逐采样的，所以对 4 个采样各累计一次、每次带该采样的照度，与「一次带 4 个采样照度之和」在数学上等价——这也正是直接光照通道对 `* area_shadow` 的处理方式。

### 18.2 预算内未阴影的灯按 1.0 记账

`SHADOW_AREA_PIXEL_BUDGET` 限制每像素最多 1 盏区域光拿到阴影贴图，其余按标量 `visibility` 走。这些灯的 `area_shadow == 1.0`，进入加权平均后等价于「它没被遮挡」——与直接光照通道对它们的处理完全一致。这不是掩盖，而是**通道如实报告这一帧实际发生的事**；想让它们也有阴影，要抬的是这个像素预算，不是改通道。

### 18.3 证据

真机（Metal）新增用例 `physical_gpu_shadow_plane_weights_area_lights_with_the_directional`：地面法线 +Y，方向光 `visibility = 0.5`，头顶 2 单位一个 2×2 矩形发光体。

- 区域光辐亮度 1.0 ⇒ 通道严格落在 (0.5, 1.0)；辐亮度 4.0 ⇒ 通道更高且仍 < 1.0（权重单调跟随区域光照度）；
- 直接光照通道 > 0，证明抬升来自真正被着色的光，而不是一个没有辐射在背后的权重；
- **反向验证**：把两处累计删掉重编译，同一用例失败于 `got 0.5`，所以它不可能空转通过。

`--lib -- aov` = **25 / 0**（含 AOV 求和、bit-identity、baseline 开关、EXR 往返）。

### 18.4 仍然缺的

- 通道仍是**逐像素平均标量**，无法回答「这盏灯被遮挡了多少」——要回答它需要每灯一个通道或一张可见度 AOV，属 ABI 决策。
- 透射瓣按 `AREA_TRANSMISSION_LOBE_UNSHADOWED` 的既有口径不乘面积阴影，因此也不进这个通道。
- 区域光阴影仍受 atlas 槽位与 `SHADOW_AREA_PIXEL_BUDGET` 限制，胶囊形发光体依旧不给阴影（§14 已记录理由：线光源的阴影不是一张正交板）。

## 19. 2026-12-30 检查点（九）：区域光进 light tree（架构侧就绪，尚未接线）

§17 让剪枝在一个「只有点光源」的层次上生效。区域光要参与，必须先能在树里表达——这一步在 `prism_render_architecture` 内完成，**app 侧还没调用**，原因写在 19.3。

### 19.1 形状与上界

- `LightTreeSource::for_area(&AreaLightShape, radiance) -> Option<Self>`：`orthonormal()` 失败返回 `None`；`center` 取 `bounds()` 中点，`radius` 取包围盒半对角（capsule 取轴段盒，两端落在球面上）；`power = max(r,g,b) * area()`，全黑给 `MIN_POSITIVE`，非有限或退化（矩形零高、胶囊零长）返回 `None`。
- 上界写在**发光功率**测度下：evaluator 其余因子（`cos_surface`、`cos_source`、`visibility`、`Σ area/N`）逐单位面积都 ≤ 1，所以选择阶段不乘几何项也是安全的。
- `radiance_bound(point) = power / max((|p−c| − radius).max(0)², 1e-4)`：**球内不存在有限上界**（1/d² 在表面附近发散），所以球内接收点只能靠 reach 剪枝，不能靠辐亮度上界。这条限制写进了文档，不是绕开。

### 19.2 无距离窗的两种表达

点光源的 `influence_range == 0` 语义是「reach 就是 radius」（3 条 bit-exact 采样测试依赖它，一个字符都没改）。区域光没有距离窗，用 `UNBOUNDED_REACH = 1.0e30` 表达，并配 `has_bounded_reach()` / `light_extent()`。

GPU 侧的后果是「不剪也不丢」：`radius*radius` 溢出成 `inf` ⇒ reach 剪枝不触发；`radius*|normal|` 主导平面测试 ⇒ 不剪；AABB `center ± reach` 含所有查询点。也就是说区域光在树里**永不因为错误原因被剪掉**。

因此 app 里「range ≤ 0 就撤销整帧预算」的规则对区域光不会触发——等真正接线时，那条规则必须改成按 `has_bounded_reach()` 判定，否则区域光会被当成有界光源静默截断。

### 19.3 为什么还没接线

GI 的命中点直射来自 `incident_lighting` 打包表，而 `NativeGiIncidentLighting::validate()` 仍 fail-closed 拒绝区域光（表里没有 area 记录，`mode` 也没有第三个值）。树里放区域光会产出反向——树给出候选索引，evaluator 却解析不到对应的灯。所以接线的前置条件是 incident 表 ABI 扩出 area 记录（`mode 3`），这属破坏性 ABI 变更，单独决策。

> **2026-12-31 复核**：§26 已把 area 记录扩进 incident 表（`lighting_mode = 3`），所以 19.3 说的前置条件已经满足；仍未接线的只剩 app 侧打包只喂 punctual（`pkg/prism_render_app/src/lighting_trace_gpu/light_tree_upload.rs:267`），见 §32.1。

### 19.4 证据

- `-- light_tree`（architecture）= **47 / 0**（原 40 + 新 7）；`cargo test -p prism_render_architecture --lib` = **11965 / 0**。
- 新测试覆盖：包围球含三种形状各 64 个发射体采样点、`power` 位精确等于 `max(r,g,b)*area`、三种形状 × 9 个距离 × 6 个方向 × 4 个采样共 486 次通道上界检查、无窗口区域光永不被剪（同时把「写成 `influence_range: 0` 会被剪掉」钉成回归）、点光与区域光共处一棵树、GPU 侧 `radius*radius` 溢出后仍然保留该灯且与 CPU 位相等、打包往返保持 `UNBOUNDED_REACH`。

### 19.5 已知限制

> **SUPERSEDED（第 1 条）**：见 §28.1（`AreaLightShape` 已新增 `tube_radius`，`area()`/`bounds()`/`emitter_radius()` 都按它算）。

- **胶囊的管半径无法表达**（当时状态；§28.1 已新增 `tube_radius`）：`AreaLightShape` 没有 tube radius，`bounds()`/`area()` 都按轴段算；带管半径的胶囊需要调用方先膨胀形状，否则包围球小于真实发光体、上界被破。类型上无法强制，只能写在 `for_area` 文档里。
- GPU 侧没有 `radiance_bound` 的着色器对应物（当前也无消费方）。

## 20. 2026-12-30 检查点（十）：光剔降级终于可见

`RenderFrameStats::light_cull_overflow_tiles` 从 forward+ 落地起就存在，却从未被填过值：计数器由 GPU 写、没有 host 去读。帧本身一直是对的（超预算的 tile 保留全部灯），但"本帧有多少 tile 退回了全量"这个事实对调用方不可见 —— 这就是降级最不该有的形态：静默。

### 20.1 读取方式

- 计数器是 GPU 写的，所以**请求必须在提交之后**；`prepare` 会把本帧的计数器收集清空，一个在提交前失败的帧不会把计数器留给下一帧的读取。
- 计数器由 target pass 自己登记（按 buffer 去重），因此多视图帧上报的是**各视图之和**，而不是"最后一个建出来的视图"。
- 一次只有一份拷贝在飞；请求在拷贝未完成时直接跳过 —— 帧跑得比回读快时，丢的是一次读数，不会堆积拷贝。
- 读数**粘滞**：落在 `pkg/prism_render_app/src/lighting_gpu.rs` 的状态里，帧继续上报最近一次已知的降级，而不是在 `None` 与数值之间来回跳。
- 设备代际变化的读数被丢弃，不会记到新设备头上。后端不支持异步回读时字段保持 `None`，而不是编一个 0。

### 20.2 为什么 `None` 与 `Some(0)` 必须分开

`None` 是"还没有读数"，`Some(0)` 是"这一帧跑了 cull 且没有任何 tile 退回"。把两者合并，等于用一个看起来健康的数字掩盖"根本没读到"。D1 里专门有一条测试钉住这一点。

### 20.3 证据

- D1（新 `pkg/prism_render_app/text/unit/light_cull_overflow.rs`，5 条）：每视图一个 offset 0 / size 4 的范围；跨视图求和；不足 4 字节的投递被跳过而不是越界读；`u32::MAX + u32::MAX` 饱和而不是回绕成 0；干净帧报 `Some(0)` 而非与"无读数"混淆。
- D2（`PRISM_REQUIRE_GPU=1`，Metal）：超预算夹具在原有帧之后多跑"一次完成的拷贝 + 一帧提交"，断言发布的字段是 `Some(0)`，即"没有任何 tile 超预算"，证明延迟读取在硬件上真的落地。
- `-- light_cull_` **27 passed / 0 failed / 39.84s**。

### 20.4 仍缺

- 窗口呈现路径的读数与离屏路径共用同一条实现，但窗口帧没有硬件级用例（与 §14 记录的窗口路径缺口同源）。
- 读数只有"退回的 tile 数"，没有"每 tile 被丢掉了多少灯"的分布；要看这个得让 cull 写更细的直方图。

## 21. 2026-12-30 检查点（十一）：窗口呈现路径也有了硬件证据

§14 与 §20.4 都把"窗口路径没有硬件用例"记为缺口：`cull` 与 `light_cull_overflow_tiles` 的读数在离屏路径上有真实 Metal 证据，在 `WindowRenderTargets::drive_with_surface_views` 上只有结构性覆盖。补上这条路径的代价是拿不到真窗口句柄（`WgpuInstance::create_surface` 需要 OS 句柄），所以测试用一个只替换 `Surface` 类型的包装实例（`pkg/prism_render_app/text/unit/window_path_evidence.rs` 的 `WindowlessSurface`，真 wgpu 纹理 + `RENDER_ATTACHMENT | COPY_SRC`）——swapchain 协商、composite、cull、回读全部是生产代码，唯一没覆盖的是"交给平台合成器上屏"这一步。

### 21.1 三条断言与实测

- **cull 真的派发**：`punctual` 65 盏（`LIGHT_CULL_TOKEN_CAP = 64` 的边界 +1）时同一帧同时成立三件事——`light_cull_passes_recorded` 增量 `+2`、`submission` 前进、`stats.execution_trace.outcome == Presented`（离屏路径只会是 `Submitted`）。跨帧累计 0 → 2 → 4，稳定。断言写成"增量 > 0 + 三件套归因"，不硬编码每帧 2 次。
- **回读在窗口路径生效**：cull 帧 `light_cull_overflow_tiles` 为 `None`，`wait_idle()` + 再一帧 `app.update()` 之后为 `Some(0)` —— 正是 `presentation.rs` 里 `request_…` 与 `poll_…` 同帧调用造成的一帧延迟；值是 GPU 拷贝回来的真实计数，不是"非 `None` 就算过"。
- **AOV 在窗口路径不捕获**：启用 `with_aov_output` 后逐帧断言 `AovStatus::Idle`（连 `Pending` 都不许出现）、`captures() == 0`、目标文件不存在；最后断言 capture 根目录存在（`AovCapture::new` 会建目录 ⇒ 证明 capture 真装进了 render world）且目录里 `read_dir` 为空。

### 21.2 为什么 8×8

`WindowlessSurface` 只声明 `Rgba8Unorm` + `Fifo`，协商结果是 `8x8`。8×8 恰好等于**一个 light-cull tile**，所以"没有 tile 超预算"是一个能被核对成 0 的真实数字，而不是"太小了所以没触发"。

### 21.3 仍缺

- 上屏本身（`present()` 在测试里直接 `Ok`）与 VSync 行为无覆盖——这在无头环境里不可观测。
- `warm_native_execution_tables` 硬编码 `RenderRuntimeResource<WgpuInstance>`，包装实例用不了，夹具改为 16 帧预算轮询到 cull 帧出现（首帧冷材料发布会失败，属既有行为）。

## 22. 2026-12-30 检查点（十二）：GI 为什么没有空间变化，以及 P2 的取舍

### 22.1 数据模型决定了 GI 的"分辨率"

GI 的一次 trace 以 `LightingSurfaceInput`（世界位置/法线/albedo/ambient）为单位，而这张表是**每材质一条**：`surface_identity.wesl` 的 `lighting_surface_for_material` 做像素→材质槽的映射，`lighting_gpu.rs` 在准入阶段就拒绝"两个材质映射到同一个 surface"。所以一个只有一种材质的地面，整块地面共享**一个** GI 采样点：屏幕上的 GI 只能是常数，只有材质边界才会出现变化。这不是采样数不够，是数据模型的粒度。

`MAX_LIGHTING_SURFACES = 1024` 与 `MAX_GI_CELLS = 65_536` 现在是两套并存的容量；P1（`b1439ed403`）已经把屏幕 cell 的算术与准入钩子放进去了（`GiCellGrid::for_extent`、`params.gi = [cells_x, cells_y, cell_count, cell_size]`、`gi_cell_build` 标志），但默认 `gi.z == 0`，走旧路径。

### 22.2 P2 的取舍

- **不在 GPU 上生成射线**。trace 的 `rays` 缓冲是 host 构建的（`build_gi_candidates_reference` 与 GPU 侧同构的候选构造都在 CPU），改成 GPU 生成射线等于重写整条 trace 的调度，不是一轮能验证的改动。
- **不抬 `MAX_HOST_TRACE_RAYS`**（`lighting_trace_gpu.rs:76` 的 65,536，每 view 每帧）。显存不是瓶颈（单 buffer 上限 128 MiB，5 MiB 的量级还有 25 倍余量），真正的硬约束是 host 每帧能构建/评估多少条射线。
- 因此采用"少 cell、多 ray"：`GI_MAX_RAYS_PER_CELL = 4`，cell 数 ≤ 65,536/4 = 16,384。1080p 落在 K=12（160×90 = 14,400），1440p K=16、4K K=23。cell 变粗带来的块状感由 P3 的双边上采样补。
- 每 cell 的表面**来自 GBuffer 回读**：一个独立 compute pass 在 cell 中心采样位置 x/y/z（三个 `R32Float`，直接是世界坐标，不需要从深度重建）、法线（`Rgba16Float`）、albedo（`Rgba8UnormSrgb`），写进一张 cell 表；host 用与 cull 溢出计数同一套非阻塞回读把它取回来（一帧延迟，GI temporal 本来是时间累积，可以容忍）。回读失败/尚未完成时**保持上一条**，而不是切回 per-material（切换会造成 GI 数值跳变）。

### 22.3 容量与别名

- cell 记录定在 48 B（位置 + 法线 + albedo + 有效位），16,384 cell = 768 KiB，单 buffer 远低于 128 MiB 绑定上限。**稳定 identity 不在记录里**（见 24.3）：它在 host 侧由世界位置派生，随 surface 一起上传。
- `GI_HISTORY_SLOT_BYTES` 仍是 32（radiance + 世界稳定 id + samples + valid），**没有**涨到 48：cell 是屏幕空间键，但历史匹配用的是位置派生 identity（24.3），"同一 cell 下一帧换了表面"会被 id 不匹配直接拒绝，不需要额外的位置守卫字段。相机不动时的逐位不变由 `-- gi_temporal` 与默认关闭路径共同钉住。
- 选中的 top-N 与 cell 的对应关系仍是**遍历序前缀**，因此任何 overflow 都必须回退全量循环，不能把前缀当样本集（与 light tree 同一条不变式）。

### 22.4 P3 才是肉眼可见的那一半

cell 表本身不可见：composite 仍按像素读自己 cell 的 `gi`，画面会变成 K×K 的方块。P3 要在 temporal **之后**加一个独立滤波 pass（temporal 是原地读改写，别名会竞态，也会污染 `samples` 语义），composite 改成 4-cell 双线性 + 深度/法线权重（硬门：`|Δz| > 0.05 m` 或 `dot(n_p,n_q) < cos30°` 时权重严格 0）。所以 P2 的验收只能是"数据正确 + 默认关闭逐位不变"，画面改善归 P3。

### 22.5 已知会踩到的四处

- `FrameGraphStages::for_graph` 与 `SurfaceViewGraphStages::assert_contract` 的 `lighting_dispatches` 等式：新增 pass 必须同批加计数器，否则 panic（P1 已经为此加了 `gi_cell_build_passes`）。
- `ZERO_OUTPUT`/`ZERO_HISTORY` 是 const 数组，容量涨到 MiB 级后必须改成运行时 `zero_fill(len)`。
- `lighting.rs` 的容量检查从未乘 `MAX_TRACED_VIEWS`，而 `prepare_view_lanes` 不校验就直接建 lane buffer——容量变大后这是第一个漏网点。
- `GI_TEMPORAL_SHADER_VERSION` 必须在 P2/P3 各抬一次，`reconcile_gi_history_epochs` 会自动把所有 lane 的 history 归零，避免新旧语义混用。

## 23. 2026-12-30 检查点（十三）：为什么"超预算 tile 改走 tree 采样"不是下一步

计划里有一条待办叫 `ml-integrate`：light tree 与 forward+ 合并，超预算的 tile 改走树采样。复核语义后**决定不做**，理由与 tree 真正的角色如下。

### 23.1 超预算 tile 的正确行为不是"少选几盏"

forward+ 的 tile 列表在超预算时整块退回全量（`LIGHT_CULL_TILE_FULL`），这不是偷懒，而是**唯一无偏的选择**：tile 里那 N 盏灯的贡献都超过了 `LIGHT_CULL_AREA_EPSILON`，少算任何一盏都会产生可见的、随相机移动而闪烁的能量损失。用树按重要性取 top-64 会变成一种偏置截断（bias），在画面上的表现是"灯多的地方暗一块、相机一动那块就跳"。所以这一条不做。

tree 的 `power = max(r,g,b)` 上界在 tile 剔除里也没有优势：cull 已经用**精确**的包围盒 + 逆平方上界 + 逐灯 epsilon 判定，比树的上界更紧。树能带来的只有"跳过整棵子树"的遍历加速，而 cull 的瓶颈从来不是遍历，是每 tile 的 token 预算。

### 23.2 tree 真正的角色

它已经在做的事（`e0bed1a2b4`、docs §17）：**每个接收点**在"灯的数量超过该点能负担的采样数"时，用保守剪枝把灯表缩到上界可证的部分（`power / d²` 低于阈值的直接剪掉），并保证三条不变式：

- 剪枝只砍"上界可证低于阈值"的灯，不砍"看起来不重要"的灯；
- 任何 overflow（`candidate_overflow`/`visit_overflow`）都必须**回退全量循环**，因为树给的是遍历序前缀，不是样本集；
- 不加 `1/p` 权重：这是集合缩减（做了会静默改变能量）。

这条路径的代价是覆盖率而不是正确性，且已用"剪枝后与全量逐位相等"钉住（1024 盏灯剪掉 99.6%，radiance 位相等）。

### 23.3 仍然值得做、但不在本轮的两条

- **区域光的逐灯阴影可见度 AOV**：现在 `ShadowVisibility` 通道是照度加权的标量，看不出"哪盏区域光被挡了"；要做需要每灯一条通道，EXR 契约会变（多 part 或更宽的通道表）。
- **胶囊的区域光阴影**：`AreaLightShape` 没有 tube radius，阴影 atlas 也没给 capsule 分槽；要做先得让形状携带管半径（是 ABI 变更），再做切片。

## 24. 2026-12-30 检查点（十四）：GI 真的有空间变化了（P2 接线）

§22 把"GI 为什么平"归因到数据模型，这一节是接线结果：接收者从"每个材质一条"变成"每个屏幕 cell 一条"，且默认关闭、关闭时逐位不变。三笔提交：`aa0eed8ceb`（容量）、`aa51c52c10`（发布与接线）、`489b3781c4`（历史身份寻址修复）。

### 24.1 容量：表按 cell 定尺，候选表按射线预算定尺

`MAX_GI_SURFACES = MAX_GI_CELLS = 65_536`，`MAX_LIGHTING_SURFACES = 1024` 原义保留（材质准入表）。

| 表 | 尺寸 | 变化 |
| --- | --- | --- |
| `OUTPUT_BYTES` | 65,536 × 16 = 1 MiB | 16 KiB → 1 MiB |
| `GI_HISTORY_BYTES` | 65,536 × 32 = 2 MiB | 32 KiB → 2 MiB |
| `SURFACE_BYTES` | 65,536 × 80 = 5 MiB | 80 KiB → 5 MiB |
| `GI_CANDIDATE_BYTES` | 65,536 × 64 = **4 MiB，与改动前逐字节相同** | 不变 |

候选表**没有**跟着 cell 涨：按 `MAX_GI_SURFACES × 64 条 × 64 B` 是 256 MiB，超过 `max_storage_buffer_binding_size`（128 MiB），`candidate_availability` 会每帧 `Rejected(DeviceLimits)`，GI 直接不可用。两种模式的候选总数本来就都恰好等于 `MAX_HOST_TRACE_RAYS = 65,536`（材质 1024×64、cell 14,400×4，步长 `GI_MAX_RAYS_PER_CELL = 4`），所以按射线预算定尺才是唯一自洽的写法，已用 `the_candidate_table_is_priced_by_rays_and_stays_bindable` 钉住。

MiB 级 `ZERO_OUTPUT`/`ZERO_HISTORY` const 数组删掉，改为 `ZERO_CHUNK_BYTES = 64 KiB` + `zero_fill`/`zero_chunks`/`zero_history`。每帧零化**不按容量**而按 `max(本帧发布数, 上一帧发布数)`：材质帧仍只写 ≤16 KiB（与改动前逐字节相同），cell 帧写 `14,400 × 16 = 225 KiB`。取 max 是为了让"从 cell 切回材质"时不留下看起来像数据的尾巴。

### 24.2 发布是稠密的，不能只发布有效 cell

`surface_identity.wesl` 的 `lighting_slot_for_pixel` 直接返回 `cell`，所以 slot 必须等于 cell 索引：如果只把 valid cell 挤进前缀，像素会取到别人的 GI。因此 cell `i` 永远发布到 slot `i`，背景 cell 发布全零 surface（normal `[0,1,0]`、albedo 0）且 `GI_CELL_NO_SURFACE_ID = 0`。

### 24.3 历史身份由世界位置派生，而不是槽位

`gi_cell_surface_id(position)`：每轴 `round(value × 1000)`（1 mm 量化）→ 三个 i32 位模式做 FNV-1a 64 → 0 映射到 1。它只依赖世界位置，不依赖 slot、帧号或相机，所以：

- 同一世界点在不同帧落到不同 cell 索引，id 相同 ⇒ 历史可以跨 cell 复用；
- 同一个 cell 下一帧换了表面，id 不同 ⇒ 历史被拒绝；
- 因此 §22.3 里担心的"位置守卫字段"不需要了，`GI_HISTORY_SLOT_BYTES` 保持 32。

### 24.4 一个真缺陷：历史身份读的是 `position.z` 的位模式

`GI_TEMPORAL_BLEND_WGSL` 原先把 80 B 的 `GpuLightingSurface` 声明成 `array<vec4<u32>>`（16 B 步长），`surfaces[index].zw` 落在偏移 8..16，读的是 `position.z/position.w` 的位模式，**不是**偏移 64..80 的 `candidate_range.zw`。材质路径之所以没炸，是因为它每帧发布同一 position，"拿 position.z 当身份"碰巧等价于"身份没变"；cell 路径下身份完全不参与，移动世界点也不会重启历史（实测 samples 从 3 继续涨到 4，`id_low/high` 恒为 `(0,0)`）。修复是 `struct SurfaceWords { words: array<vec4<u32>, 5> }` + `surfaces[index].words[4].zw`，并把 `GI_TEMPORAL_SHADER_VERSION` 1 → 2 让所有 lane 历史归零。**写这类代码时按记录步长寻址，不要假设记录是单个 vec4。**

### 24.5 证据

- 不同 cell 不再相等（真 GPU 16×16、cell_size=1、256 cell、候选 radiance `(1.0,0.5,0.25)`）：cell0（红 albedo）`[0.25433698, 0.03206418, 0.01603209, 1.0]`、cell1（绿）`[0.06412836, 0.12716849, 0.01603209, 1.0]`、背景 cell2 `[0,0,0,1]`；红/绿分量各差 0.19/0.095，远大于 1e-4。
- 同一表面上 cell 与材质两条路径差 2.5e-5（`0.25433698` vs `0.25436231`），根因是 CPU `decode_srgb8` 精确公式与 shader `pow(2.4)` 解码不同，不是接线错误；跨路径断言用 2.0e-4、同路径 1.0e-4。
- 默认关闭：不调用 `with_gi_cells()` 时 `GiCellOptIn` 缺席、不轮询/不请求回读、`params.gi.z` 仍为 0、`surfaces` 仍取自材质表、帧图不记录 `prism-lighting-gi-cell-build`；切回材质帧后 slot0/1 与首帧逐字节相等、slot2..255 全零。
- temporal：同相机连跑 3 帧 `samples` = 1,2,3 且 id 匹配；把世界点移开后 `samples` 回 1、id 换新。
- 定向：`-- gi_cell` 32/0、`-- gi_cell_publish_tests` 7/0、`-- gi_temporal` 14/0、`-- light_cull_` 27/0、`-- aov` 26/0、`-- lighting_gpu::composite_contract_tests` 21/0；全量 `--lib` **1381 passed / 0 failed / 1203.64s**。

### 24.6 P3 才解决的部分（都是结构性的，不是 bug）

- 每个 cell 内所有像素取同一条读数 ⇒ 1920×1080 下 14,400 个硬边界方块，斜面上尤其明显。
- cell 中心落在背景时（细杆、头发、小物体）会丢掉该像素的 GI；中心在地面而像素在遮挡体上时会漏光到边缘。
- normal/albedo 是"每 cell 一份"的常量，材质 ID 级的高频（金属、粗糙度跳变）必然被平均掉。

P3 = temporal 之后的独立双边上采样 pass（4-cell 双线性 + `|Δz| > 0.05 m`、`dot < cos30°` 硬门），本轮**没有**偷偷加滤波，`GI_TEMPORAL_BLEND_WGSL` 里也不采样邻域。

## 25. 2026-12-30 检查点（十五）：把 cell 方块抹掉（P3 双边上采样）

两笔提交：`17b1ed49cc`（内联 4-tap 双边上采样）、`1d09cd2422`（深度门改成切平面距离）。

### 25.1 为什么放在 composite 里内联，而不是新增滤波 pass

P3 的常见做法是"temporal 之后跑一个全屏滤波 pass，写一张全分辨率 GI 再让 composite 采样"。这里没有走那条路，因为它在当前布局下要付三笔账：一张全分辨率 `Rgba16f` GI 目标（1080p = 8.3 MB/view，4K 直接 33 MB/view，四视图就不可忽略）、一次额外的全屏 dispatch、以及一个新的 pass 标签进 `lighting_dispatches` 合同。而 composite 本来就已经绑着 G-buffer 的 position/normal，GI 的读取点就是它，**双线性重建是就地可做的**。于是 P3 没有新增 pass、buffer、binding 或 ABI，只改了两处 GI 读数。

### 25.2 重建方式

- 在 cell 空间做双线性：像素映射到 `(pixel + 0.5)/cell_size - 0.5`，取 `floor` 与其 +1 的两个索引。**分数用未钳制的 floor 计算、只有索引用钳制**，否则插值永远到不了 cell 中心——边界 cell 的采样点会被系统性压缩。
- 每个 tap 三个门（都是"正向比较"，NaN 自然关门）：邻居中心必须被覆盖（`normal.a > 0` 且 `surface_id != 0xffffffff`）、到像素自身切平面的距离 `|dot(Δp, n)| <= 0.05 m`、法线夹角 `dot >= cos 30°`。
- 权重和为 0 时**回退到本槽原读数**，不回退到 0：cell 中心落在背景的像素（细杆、头发）否则会突然变黑。
- `gi.z == 0` 在函数第一行就直接返回旧读数，默认帧连函数体都不进。

### 25.3 深度门的第一版是错的，测出来才发现

第一版用世界 z 轴之差 `|Δz| <= 0.05`。它在平放的平面上工作得很好（同 cell 内相邻像素差 0 → 0.005004883，边界跳变 0.02001953 → 0.005004883），但在**斜面上会把所有邻居都门掉**：1080p、K=12 时 cell 约 12×12 px，45° 面上一个 cell 的 z 跨度就有 10~24 cm，远超 5 cm。于是像素回退到自身 cell，方块原样保留——而 §24.6 写的正是"斜面上尤其明显"。改成到切平面的距离后，45° 面上（每 cell z 跨度 0.24 m）同 cell 内相邻差从 **0.0** 变成 0.005004883，等于格差的 1/4。

教训：**用"到表面的距离"而不是"某个轴上的差"做几何门**。轴差把视点朝向偷偷编码进了门限里。

另加一条切向距离上限（`2.5 × cell`，世界单位）防"同一平面另一侧、隔了半窗洞的共面 tap"。世界每像素尺寸在 composite 里拿不到（`camera_view` 只有位置，`surface_data.w` 是 UV footprint），所以从 G-buffer 沿 +x/+y 各探一个 texel 现测；两探针都落背景时上限**关闭**而不是把整帧门掉——可测量的界才用来拒绝。

### 25.4 证据

- 默认帧逐位不变：真 Metal 8×8 材质模式夹具，改动前全帧 64 像素 × 4 通道的 FNV-1a digest = `8011148701657395269`，改动后同一 digest；另断言每像素严格等于 `[quantize(0.4), quantize(0.2), quantize(0.1)]`（证明不是黑帧空转）。切平面门版本复跑仍为该 digest。
- 朝向上的方块消除（2×2 cell、slot 0.20/0.22）：修复前 row0 R = `[0.19995117×4, 0.2199707×4]`，同 cell 相邻差 **0.0**、边界跳变 0.02001953；修复后 `[0.19995117, 0.19995117, 0.20239258, 0.20739746, 0.21240234, 0.21740723, 0.2199707, 0.2199707]`，相邻差 **0.005004883**、边界跳变同为 0.005004883（−75%），两端 texel 保持自身读数。
- 45° 面（法线 `(1,0,1)/√2`，每 texel 沿 x/z 各 0.06 m，单 cell z 跨度 0.24 m）：修复前同 cell 内相邻差 **0.0**（断言直接失败），修复后 0.005004883。
- 断层零光渗：两半平面相距 0.20 m（4× 门限），两侧逐像素偏差 **严格 0.0**（`assert_eq!`）；法线门 40°（dot 0.766 < 0.866）同样严格 0.0，且有同值同平面的对照证明混合确实会发生（0.35/0.45）。
- 定向：`-- gi_bilateral` 20/0（D1 10、D2 10）、`-- composite` 52/0、`-- gi_cell` 33/0、`-- gi_temporal` 14/0、`-- aov` 26/0。

### 25.5 代价与后续

- cell 模式下 composite 的读放大明显：4 tap × 3 张 position + 1 张 normal + GI 读数，外加每像素 2 个切向探针 ≈ 22 次 load/px。默认材质模式不受影响（第一行就返回）。若要压成本：探针可降为单轴，或把切向上限改成"到本 cell 中心的距离"（一次 load 就够）。
- 没有几何楔体夹具：45° 用例是解析平面上的等距采样（法线与 z 跨度都是真的），因为测试夹具不建几何。它覆盖了旧门失效的充要条件，但不覆盖"自遮挡边界"的真实投影。

## 26. 2026-12-30 检查点（十六）：区域光在每一条 incident 读取路径上都可见

`ddf8c3f062` 把区域光接进了 builtin 材质的 GI 击点直射，但同时承认了三处"同一次发布、两条读取路径不一致"的洞。两笔提交 `db729b3d56`、`56dc01a178` 把它们收口。

### 26.1 三条洞

1. **自定义（registered）程序看不到区域光。** `registered_light` 的计数只有 `dc + pc`，区域行虽然写进了后缀，但对自定义 body 不可见。现在 `native_incident_context` 发布 `lighting.area_count = native_incident_area_count()`，并新增 `registered_area(index)`：按 `row = native_incident_area_base() + index * 28u` 解码，字段与 composite 的区域分支逐字段同构（pos、range=`shape.w`、color、intensity=`radiance.w`、axis_u/half_width、axis_v/half_height、shape、two_sided）。越界（`index >= area_count` 或 `row + 28u > arrayLength`）返回全零 + `shape = 0xffffffff` 的 invalid 记录 ⇒ 贡献恰好为 0，不产生 NaN。
2. **风格化（NPR）分支没有区域光。** 抽出 `native_incident_area_direct_sample(...) -> DirectLightSample`（非有限、`d2 <= 1e-8`、`source_cosine <= 0` 时返回零照度），NPR 分支用同一个 4-sample 求积驱动 `stylized_direct`，LIT 循环也改用它但**表达式顺序不变**（`energy * (measure * 0.25 * source_cosine / d2)`）。选择"实现"而不是"声明为设计"
   ——风格化本来就吃直接光，少一类光会让同一场景两套审美的亮度关系错位。
3. **`lighting_mode = 3` 被折成 1。** `config_mode()` 删除，`with_scene_lighting` 与 `validate` 都用 `self.incident_lighting.mode()`，架构侧 `native_material_evaluator.rs:214` 接受 `1 | 2 | 3`（0/4/`u32::MAX` 仍是 `UnsupportedLightingMode`）。shader 的有效位从"粗粒度类"换成 `abi_mode != mode`，config 类与后缀 header 必须一致 ⇒ 区域行不能再藏在类 1 背后。

### 26.2 无区域光时逐位不变

打包侧零改动：header 仍是 `[MAGIC, mode, dc, pc, ac, 0, 0, 0]`，无区域光时 `mode` 与旧 `config_mode()` 同为 1，config 字与从前相同 ⇒ 上传字节完全一致。shader 侧 `area_count = 0` 让 `registered_area` 走 invalid 早退、两处区域循环 0 次迭代。`incident_mode_names_exactly_the_published_area_capability` 用位级断言把这两件事固定下来：无区域光 `[MAGIC, 1, 2, 2, 0]` 且长度 = `suffix_words(2,2,0)`；带区域光 `[MAGIC, 3, 2, 2, 1]`，且前 `plain.len()` 字节与无区域光版本逐字节相同、总长 +28。

### 26.3 ABI 变更

- 词布局：**不变**（header / stylized / directional 8 词 / punctual 20 词 / area 28 词）。
- `NativeGiMaterialEvaluatorConfig::lighting_mode` 取值域 `1|2` → `1|2|3`（3 = 携带区域光的 analytic 发布）。
- 语义收紧：config 现在携带"精确发布类"，必须与后缀 header 相等，"类 1 + header 3"不再合法。
- 删除 `NativeGiIncidentLighting::config_mode()`（无外部调用者）。

### 26.4 证据

- 自定义程序读区域行：body 累加 `color * intensity * half_width * half_height` 并加 `vec3(1e6)` 哨兵（invalid 记录若被误认有效会立刻暴露）。双矩形场景候选值与解析值差 **0**（`<= 1e-6`）；空场景只剩自发光，哨兵未触发。
- NPR 区域光对拍：`bands = 4` 让采样点落在 band 分数 0.01/0.19~0.21/0.91（避开 softstep 窗口），与 CPU `evaluate_stylized_direct` 最坏差 **2.9802322e-8**（断言 `<= 1e-6`）；LIT 路径仍是 9.23e-8（界 1e-4），未回归。
- 定向：`-- incident_lighting` 16/0（297.97s）、`-- gi_incident` 5/0、`-- light_tree` 15/0（186s）、`-- composite_contract_tests` 21/0、`prism_render_architecture -- native_material_evaluator` 6/0。

### 26.5 仍缺

- 区域光是固定 4-sample 求积（与 composite 同口径），没有解析的矩形立体角积分。
- 击点的区域光**没有阴影射线**，`visibility` 直接取发布值；`shape_kind[1]` 是整数位，半透可见度无法表达（已在测试注释与 §23.3 记过）。
- 只发布矩形一档：盘形（disk）与线形（capsule）仍未进 incident 后缀。
- `db729b3d56` 的 message 尾部误带了一行无关文字，按"不 amend"保留，仅在此记录。

## 27. 2026-12-30 检查点（十七）：cell 模式到底贵多少，以及它凭什么默认关

P2/P3 让 GI 有了空间变化，但 cell 模式一直默认关着，理由只有"composite 读放大"这句话。这一节把它换成数字（提交 `b1518adfca`、`249aeee00b`）。

### 27.1 实测（真 Metal，1080p，每次 dispatch 一次 `wait_idle`）

装置：1920×1080 全屏 G-buffer，`GiCellGrid::for_extent(1920, 1080)` = **160×90、cell_size 12、14,400 cell**；同一已 prepare 的帧上 material / cell 交替采样（配对），200 对 × 两轮取中位数与 p95。

| 场景 | material | cell | delta |
| --- | --- | --- | --- |
| flat | 64.08 / 61.76 ms | 71.28 / 68.68 ms | **+6.48 / +6.47 ms（+10.5% / +11.0%）** |
| chequered | 64.58 / 60.72 ms | 71.24 / 66.38 ms | **+6.52 / +6.01 ms（+10.4% / +10.4%）** |

8×8 校准用来量"每次提交的固定主机开销"（canonical 材质快照、执行表、bind group）：2.16 / 2.74 ms，两模式配对差 ≈ 0（−0.013 / −0.035 ms），即该开销对消，上表增量确实来自合成端。

**局限（引用数字时必须带上）**：没有 GPU timer query，报的是"提交 + `wait_idle`"的墙钟，绝对值偏高，只有相对差是结论；跨运行绝对漂移实测 ±10%；夹具把 GI slot 表一次写死、只切 `params.gi`/`counts.x`，因此**只隔离合成端增量**——不含 cell-build pass、不含每帧 4×14,400 = 57,600 条 trace、不含 65,536 槽回读，端到端只会更贵。

### 27.2 每像素 load 算式

- 材质路径：`gi[fallback_slot]` = **1 次 storage read**。
- cell 路径（改前）：切向探针 2 ×（1 normal + 3 position）= 8 次 texture；4 tap ×（1 normal + 3 position）= 16 次；4 tap × `gi[cell]` + fallback = 5 次 storage ⇒ **24 texture + 5 storage = 29 次/px**；全帧 2,073,600 px ≈ **60.1 M 次 load**。

这就是 +6.4 ms 的唯一来源：两条路径的 identity pass、trace、composite 结构完全相同，唯一变化是两个字节（`params.gi`、`counts.x`）。

### 27.3 只做"位级等价"的优化

两处重排（全合取、无副作用，因此不改结果）：

1. **fallback 惰性读**：入口不再无条件读 `gi[fallback_slot]`，5 个返回点就地读。材质路径仍恰好 1 次，cell 路径解析成功时 0 次。
2. **邻居法线门前移到 position load 之前**：法线门只需要已经到手的 normal word；被门拒绝的 tap 从 4 次读降到 1 次。

结果：最坏 29 → **28 次/px**，且被拒 tap 的带宽确定性下降。**帧时间收益不可声称**：预期 ≈0.2 ms，而 64 对的噪声底就有 ±1.8 ms。没有做的两条（切向探针改"到 cell 中心距离"、`textureGather` 取邻居 position）都会改数值，属于改语义而不是优化，不做。

位级不变证据（改后）：`-- gi_bilateral` 20/0，默认帧 digest 仍 `8011148701657395269`，同 cell 相邻步进仍 `0.005004883`，断层仍严格 0，45° 面仍生效。

### 27.4 默认关，且不加"自动开"条件

判据（已写进 `plugin.rs` 的 `with_gi_cells` 文档）：**只在 cell 边界在画面上确实可见、且该帧有余量时手动开**。

理由：+6.0~6.5 ms 是结构性的（4 个 cell 中心的 4 次读 + 每像素 8 次切线探针，tap 循环里没有可省的重复 load），且这只是合成端；cell 路线还额外付出 57,600 条 trace + cell-build pass + 回读。6.5 ms 在 1080p 60 fps 的 16.7 ms 预算里占 39%，没有任何"分辨率 / rays_per_cell"条件能让它变成白送。

要让 cell 模式默认开，正确的方向不是找条件，而是**降采样**：cell 数由 `MAX_HOST_TRACE_RAYS`（65,536）而不是像素数决定，所以把 cell 数减半（K=17 → 约 7,200 cell）同时把 upsample 的 tap 从 4 降到 2× 一维，可以把合成端增量压到 3 ms 量级——但那要先证明视觉上没有回退，属下一轮。

## 28. 2026-12-30 检查点（十八）：三种区域光轮廓都进了阴影图

§15 只把矩形接进 atlas，长半影也刚由 PCSS 追上。这一节把 disk 与 capsule 补齐，并把"拟合半径"和"核半径"拆成两个概念（提交 `414bf99926`、`2003d92537`、`a935b1cef3`、`3471564209`）。

### 28.1 形状 ABI：`AreaLightShape` 新增 `tube_radius`

| 字段 | rect | disk | capsule |
| --- | --- | --- | --- |
| `center` | 中心 | 中心 | 轴中点 |
| `normal` | 面法线 | 面法线 | 单侧半球方向（正交化后 `right ⟂ normal`） |
| `right` | 面内 x | 面内 x（长短轴） | **轴** |
| `up` | 面内 y | 面内 y | 截面第二轴 |
| `half_extent` | 半宽/半高 | 两半径 | 忽略 |
| `length` | 忽略 | 忽略 | 沿轴的半长 |
| `tube_radius` | 忽略 | 忽略 | 管半径（0 精确退化成线段） |

`capsule` 的截面平面是 `up`×`normal`（`right` 已被轴占掉）。`area()` 用 `4·length·tube + π·tube²`，`tube == 0` 时取 `2·length`——这个在 0 处**刻意不连续**：长度与面积不是同类量，零测度会让 `solid_angle_pdf` 拒掉全部样本；度量只作为求积权重的公因子，任何 visibility 比值与它无关。`bounds()` 按 `|right|·length + tube` 三轴膨胀，`emitter_radius()` 取 `length + tube`（端盘边缘）。

### 28.2 一张 slab 装三种轮廓，但只有一半的管面

拟合只认 `emitter_radius`（rect `hypot(hx,hy)`、disk `max(rx,ry)`、capsule `|b−a|/2 + tube`），因此三种轮廓都落进同一张透视锥。**胶囊是近似**：管面 360° 发光，一张 slab 只覆盖一个半球（水平管取向下、竖直管取侧向），另一侧的遮蔽不参与这张图；`area_transmission_unshadowed` 只统计"无槽位 / 出 slab"的样本，不受该近似影响。轴 ∥ 法线、零长零管、负管、非有限端点各自有 D1 拒绝。

一 emitter 一 layer 不变（layer 是单个 `view_proj`，拆象限需要第二张矩阵），`SHADOW_AREA_SLOTS = 8` 按 importance 排序，槽仍是 32 B、`SHADOW_UNIFORM_BYTES = 784`、`SHADOW_TOTAL_SLOTS = 24`，**WGSL 一行未改**。

### 28.3 拟合半径 ≠ 核半径

- 拟合半径 → `reach`（`8 × radius`）、`depth_span`、texel 密度、blocker 搜索半径。
- 核半径 → PCSS 的 `penumbra_width`。

两者对胶囊不同：`emitter_radius = 1.5`（要盖住端盘），但它的剪影横跨轴线只有 `2·tube = 1.0`。所以新增 `ShadowAreaLight::penumbra_radius`：rect/disk 等于拟合半径，capsule 取 `tube.max(MIN_AREA_EMITTER_RADIUS)`。这只走 Rust 侧，槽布局与 shader 不变。

### 28.4 证据（真 Metal）

| 形状 | 遮挡中心 | 无遮挡 | 5%–95% 带宽 | 50% 交点 | 几何轮廓 |
| --- | --- | --- | --- | --- | --- |
| rect 2×2 | 0.0 | 1.7431641 | 2.0 m | 2.4 m | 2.4 m |
| disk r=√2 | 0.0 | 0.8754883 | 2.0 m | 2.3 m | 2.4 m |
| capsule L=2, tube=0.5 | 0.0 | 0.16455078 | **0.60 m** | 2.4 m | 2.4 m |

胶囊的 `0.60 m` 是"核按截面半径铺"的直接证据：把槽写入改回拟合半径（1.5 m 球）后实测带宽变成 **2.1 m**、且 `x=1.4` 就漏 0.0625，umbra 断言当场失败——这个反向数字写进了测试注释，没有留两套代码。断言区间 `0.5 < 带宽 < 1.6`。

逐位 1.0 的三处证明：① 把遮挡体移出锥外的那一帧与无遮挡体帧四通道 `to_bits()` 全等（原来只比 3 通道，加严）；② 9 组 NaN/±∞/越界投影全部 `to_bits() == 1.0f32.to_bits()`；③ `emitter_radius = 0.0` 的退化 emitter 只会给 0.0 或 1.0，且两者都出现。

### 28.5 顺手抓到的一个真 bug

disk 的 `LightingAreaInput.shape` 只带一个半径（`shape = [radius, 0, 0, 0]`）。第一版直接把 `[half_x, half_y]` 喂给 `disk()` 构造器，而构造器要求两个半轴都 > 0 ⇒ **所有 disk 灯 `area_slots = 0`、完全无阴影**。现在映射传 `[half_x, half_x]` 并写注释。这类"手写字面量 vs 构造器"的差异只有构造器校验才抓得住。

### 28.6 仍缺

> **SUPERSEDED（第 1 条）**：见 §30（`penumbra_tap_frame` 按形状铺 tap，capsule 实测各向异性 `ratio = 3.0001903`）。

- **按形状铺 tap 布局**（当时状态；§30 已落地，但形状只改 tap 位置不改数量）：本轮只把半影**宽度**钉准，**各向异性**没做，所以胶囊的半影仍是圆盘核。
- AOV 的逐灯阴影可见度通道（EXR 契约会变）。
- 胶囊只有一张半球图，背面遮蔽仍是省略项。

## 29. 2026-12-30 检查点（十九）：GI 空域降噪（默认关）

temporal 只做每 cell 的指数滑动平均（`GI_TEMPORAL_SAMPLE_CAP = 8`），composite 的双边上采样又只有一个读数可用，所以低采样时噪声会以 `cell_size` 方块的形式留在画面上。这一节补上 temporal **之后**的 à-trous 滤波（提交 `db42e1f39a`，接线 `frame.rs`/`systems.rs`）。

### 29.1 形状

- 一条 compute pipeline `lighting-gi-denoise-compute`，`@workgroup_size(64)`，一个 invocation 一个 cell；
- 每 view lane 一份 scratch（`OUTPUT_BYTES = 1 MiB`）与**三条** 32 B 参数（不是一条带 offset：wgpu 静态 uniform offset 必须 256 对齐，32 B 步长永远不满足）；
- 4 个 storage binding：追踪读数、scratch、已发布 cell records、参数；**sampled texture 0 个**；
- 三级乒乓：L0 `output → scratch`、L1 `scratch → output`、L2 `output → scratch`，所以三级之后结果落在 scratch，`frame.rs` 发布的就是 scratch（`const _: () = assert!(GI_DENOISE_LEVELS % 2 == 1)` 钉住这条前提）。

### 29.2 权重

`w = w_spatial · w_plane · w_normal`，硬门 `|dot(Δp, n_p)| > 0.05 m` 或 `dot(n_p,n_q) < 0.9` 直接 0；权重和为 0 时保留自身值。平面项用**到像素切平面的距离**而不是世界 z 轴差——§25.3 记过这个错（45° 面上 z 跨 24 cm，轴差门会把所有邻居门掉，于是回退自身、方块原样保留）。

### 29.3 证据（真 Metal，16×16 cell、每 cell 白噪声 ±0.5）

| 指标 | 前 | 后 | 门槛 |
| --- | --- | --- | --- |
| 方差 | 0.249980 | 0.000431 | ≥3× 降（实测 **579.63×**） |
| 均值漂移 | — | **0.377%** | ≤2% |
| 边界对比度 | 0.9 | 0.9（**1.0000×**） | >0.9× |

噪声用 xorshift32 而非棋盘：棋盘是 tent 核的零空间（每对 tap 相互抵消），拿它量方差会虚高。关闭时逐位相同：radiance `2e1856daa617d259`、history `7121d5f830cd1839`、合并 `97fa2c26b8ad40d5`（4,196,352 B），scratch 全零（关闭帧从不 dispatch）。链路契约另有硬件用例（`the_chain_resolves_per_view_and_its_result_lands_in_the_scratch`）：3 级同 pipeline、`workgroups = cell_count.div_ceil(64)`、偶数级读追踪表而奇数级读 scratch、二次解析复用同一 lane、无线程/空网格返回 `None`，实跑后 scratch 方差 0.249985 → 0.000806、均值漂移 0.3%。

### 29.4 开关与嵌套

`PrismRenderPlugin::with_gi_denoise()` 只在 build 时插入 `GiDenoiseOptIn(true)`。它**嵌在** cell 路线里：`systems.rs` 把开关折成 `gi_cells_enabled && gi_denoise_enabled` 再交给 `prepare_with_gi_cells`，因为滤波读的是 cell 读数，材质帧没有 cell 表可滤。这条折法让"只开 denoise 不开 cells"变成明确的 no-op，而不是把一片陈旧读数交给 composite。

### 29.5 仍缺

- cell 模式本身合成端 +6.0~6.5 ms（§27.2），denoise 再加三级 dispatch（每级 `cell_count/64` 个 workgroup），但**没有 GPU timer**，只有 tap/工作项计数，绝对帧时间仍不可声称；
- 只做了一阶（3 级 à-trous），没有方差引导的自适应步长；
- 与 AOV 的关系未验证：AOV 通道读的是 composite 的输出，滤波后语义不变，但没有专门的逐通道用例。

## 30. 2026-12-30 检查点（二十）：区域光半影的形状

§28 把区域光的半影**宽度**钉准了（capsule 0.60 m），但核仍是各向同性的 Vogel 盘，所以 capsule 沿轴方向的半影和横向一样宽——真实台灯的半影是沿灯管拉长的。这一节记录 tap 布局按形状铺开（提交 `6bc534e0f0`）。

### 30.1 唯一布局源

`penumbra_tap_frame` / `PenumbraTapFrame::scale_over` / `penumbra_tap_uv` 定义在 `pkg/prism_render_architecture/src/lighting/shadow_area.rs`，shader 是它的转写、镜像直接调用它——所以 D1 描述的是 shader 而不是一份副本。

- rect：4×4 含端点网格（u 沿 `vector_b`·`half_extent.x`，v 沿 `vector_c`·`half_extent.y`）；
- disk：Vogel 盘原样（scale `(1,1)` 时逐位不变）；
- capsule：轴 × 截面 4×4（轴 = `vector_a - origin`）。

### 30.2 两个必须的修正（都被测试当场抓住）

1. `scale_over` 按**槽公布的 `emitter_radius`** 归一，不能按 frame 自身的 reach。胶囊的 reach 是 1.5 m（要盖住端盘）而横向只有 tube 0.5 m；按自身归一会把横向半影从 0.60 m 压到 **0.20 m**。
2. `TAP_GRID_ROWS` 必须是 4。取 2 时 0.60 m 的 ramp 被量化成两档，50% 交点滑到 2.0 m，超出 0.35 m 容差。

### 30.3 证据（真 Metal，capsule `L=2, tube=0.5`）

`capsule penumbra anisotropy: across=0.59993577 m along=1.7999214 m ratio=3.0001903`

比值 3.0 正是 `(length + tube) : tube = 2.5 : 0.5`，而旧各向同性核该比值恒为 1.0。回归面：rect 5–95% 带宽 **1.8 m**（§28.4 的 2.0 m 因方框核自然收窄）、disk **2.0 m**、capsule 横向 **0.60 m** 均未回退；50% 交点仍 2.4 / 2.3 m；umbra 仍位级 `0.0`；锥外帧四通道 `to_bits()` 仍全等；NaN/±∞/越界 9 组仍位级 1.0。

### 30.4 账目

- **槽布局与 ABI 一行未动**：`SHADOW_AREA_STRIDE = 32`、`SHADOW_UNIFORM_BYTES = 784`、`SHADOW_TOTAL_SLOTS = 24`、`@group/@binding`、`SHADOW_AREA_BLOCKER_TAPS = 8` / `SHADOW_AREA_PCF_TAPS = 16` 全部不变，三条 size/预算断言仍绿；
- tap 数、预算（96/像素）与循环层数**一项没涨**；
- 新增代价是每受影灯每像素 4 次 `lights.areas` storage load + 1 次 `mat4` 投影（1 m 步进求 uv 轴）——要拿形状就得读回来，32 B 槽里没有形状（动槽就破 ABI）。

### 30.5 仍缺

- 形状只从 composite 已绑定的 `lights.areas[slot.light_index]` 读，故 `slot.light_index` 必须继续是该表索引（现在是，未来加间接层时要一起改）；
- 采样仍是固定 8+16 tap 的量级，形状只影响 tap 的**位置**，不改变 tap 的**数量**，所以极细长胶囊的中段仍会有 1/16 的量化阶梯；
- 没有 GPU timer：`area_taps_per_pixel` 是计数器，不是耗时。

## 31. 2026-12-30 检查点（二十一）：cell 模式的成本分解，与"降采样"这条路的纠正

计划里曾把 `gi-cells-downsample`（1080p K=12 → K=17，cell 14,400 → 约 7,200）写成能把合成端从 +6.5 ms 压到 3 ms 的手段。读完 §27 的实测与 P3 的 shader 后，这个前提是错的，先记账以免下一轮照着做无用功。

### 31.1 成本在哪

P3 的上采样是**逐像素**的（`composite_gi_bilateral`），不是逐 cell 的：

- `composite_gi_world_per_pixel` 每像素 2 个探针 × (1 normal + 3 position) = **8 次 texture load**（`composite_gi_world_per_pixel` 内两轴各一次）；
- 4 个 tap 里每个存活邻居：1 次 centre normal load + 最多 3 次 position load + 1 次 `gi[cell]` storage read；
- fallback 读数已惰性化、法线门前移到 position 之前（累计 `b1518adfca`），最坏 29 → 28。

**每个像素的 load 数与 cell 数无关**：cell 变粗只会让 `cells_x/cells_y` 变小，tap 数量、探针数量、门控数量都不变。因此降采样降低的是 **trace 射线数（57,600 → 28,800）与表大小（1 MiB / 2 MiB / 5 MiB 按 `MAX_GI_SURFACES` 定尺，不随分辨率变）**，不是合成端。

### 31.2 结论

- 降采样**不能**把 +6.5 ms 变成 3 ms；要动合成端只能减 tap 或减探针。
- 真实可选手段（尚未实施，按收益排序）：
  1. 探针只在**需要切线帽**时才测：`tangent_limit` 只在 `cell_size * world_per_pixel` 超过半 cell 时才有意义，可在 host 侧按相机/分辨率一次性判定，从而在多数帧跳过 8 次 load；
  2. 开启 denoise 时把 4-tap 双线性降为最近 cell 的单 tap（三级 à-trous 已经做过跨 cell 平滑），代价是低采样帧的边缘略硬——需要 D2 对比"边界严格零光渗"这条既有断言；
  3. 把 cell 中心的位置/法线**预烘进 cell 记录**（48 B 已有位置；补法线即可省掉 tap 内的 normal load），代价是记录变宽、`SURFACE_BYTES` 涨。
- 降采样本身仍值得做，但理由是**trace 预算**（`MAX_HOST_TRACE_RAYS = 65,536`）而不是合成耗时：它能把 1 ray/cell 提到 2 ray/cell 而总量不变。

## 32. 当前真正未完成（2026-12-31 盘点）

本节把 §8–§31 之后仍然成立的缺口收成一份可核对清单。入表判据只有两条：代码里存在可定位的位置（`文件:行` 或测试名），且该位置**今天**仍表达"未完成"。凡是早期小节写着"缺"、但后续检查点已接线的，一律挪到各节顶部的 `SUPERSEDED` 标注里，不在这里重复。

本轮按任务约束**没有执行任何 git 命令**，因此本节不引用新的 commit hash，只用文件行号、测试名与本文档自己的检查点号；引用 `§` 号均指本文件。凡标"待复核"者，表示该条只有文档自述、没取得独立行号。

### 32.1 渲染 / 光照 / GI

| 项 | 为什么仍未完成 | 可验证锚点 |
| --- | --- | --- |
| 点光 / 聚光阴影 | 阴影只有方向光级联；composite 两处 `shadow_visibility` 调用都在 directional 循环里，点/聚光仍吃发布标量 `light.visibility` | `pkg/prism_render_app/src/shadow/mod.rs:1`（"Conventional shadow mapping for directional lights."）；`pkg/prism_render_app/src/shadow/` 下 `spot` 0 命中；`pkg/prism_render_app/src/lighting_gpu.rs:2496`、`:2652` |
| GI 击点的可见性 | 命中点的区域光直射不做阴影射线，`visibility` 直接取发布值 | `pkg/prism_render_app/src/shaders/native_gi_material_evaluator.wesl:849`（`out.visibility=visibility;`） |
| 区域光解析立体角 | incident 与 composite 都是固定 4 样本求积，没有解析的矩形立体角积分 | `pkg/prism_render_app/src/shaders/native_gi_material_evaluator.wesl:828`（`native_incident_area_direct_sample`，`measure*0.25*cos_source/d²`） |
| AOV 逐灯阴影可见度 | `shadow_visibility` 是照度加权平均的**单标量**，回答不了"这盏灯被挡了多少" | `pkg/prism_render_app/src/lighting_gpu.rs:2100`（`aov_resolved_shadow_visibility()` 返回 `f32`） |
| EXR 压缩 / 多 part / deep | writer 固定 `COMPRESSION_NONE`，reader 拒绝其它压缩；deep 与 multipart 一律拒绝 | `pkg/prism_render_app/src/aov/exr.rs:229`、`:465`、`:42` |
| 区域光只发布矩形一档 | 盘形与线形没有 incident 记录，因此也进不了 GI 击点直射（待复核） | §26.5 第 3 条；同节 §26.1 的 `registered_area` 只按 28 词矩形行解码 |
| 区域光进 app 侧 light tree | 树打包只喂 `inputs.punctuals`；任何 `range <= 0` 直接整帧撤销预算 | `pkg/prism_render_app/src/lighting_trace_gpu/light_tree_upload.rs:267`、`:231` |
| cell 模式默认关 | 1080p 合成端 +6.0~6.5 ms，必须显式 `with_gi_cells()`；§27.4 明确不加"自动开"条件 | `pkg/prism_render_app/src/plugin.rs:172`；§27.1、§27.4 |
| GI 空域降噪默认关 | 三级 à-trous 需 `with_gi_denoise()`，且只在 cell 路线内生效 | `pkg/prism_render_app/src/plugin.rs:195`；§29.4 |
| 区域光半影的量化与缺面 | 形状只改 tap 位置不改数量，极细长胶囊中段仍有 1/16 阶梯；胶囊只有一张半球图，背面遮蔽是省略项 | §30.5；§28.6 第 3 条 |

### 32.2 引擎级能力

| 项 | 为什么仍未完成 | 可验证锚点 |
| --- | --- | --- |
| GBuffer 不是 compact profile | 10 张颜色平面里 3 张是独立 position 平面，外加 normal/albedo/surface_id/surface_data/material a/b/c；与设计 §6.2「禁止存储高精度 world position 作为默认冗余」相反，motion 也不在 GBuffer 内 | `pkg/prism_render_app/src/target.rs:40-44`、`:48-66`；motion 见 `:94`（`TAA_MOTION_FORMAT`） |
| SDR / HDR 协商未接 | `HdrMode`/`HdrConfig`/`supports_hdr` 只存在于窗口层，渲染 app 一次都没读；输出恒 `Rgba16Float` | `pkg/prism_window/src/capabilities.rs:35`、`:51`、`:148`；`pkg/prism_render_app` 内 `HdrConfig\|HdrMode` 0 命中 |
| DRS 未实现 | 全仓没有动态分辨率入口，resize 只有整体重建一条路 | 全仓 `dynamic_resolution\|DRS` 0 命中 |
| 虚拟 / 页化阴影只有 legacy | native 路径只有 conventional 方向光级联；`virtual_shadow` 是配置标志位，没有 page/atlas/demand 实现 | `pkg/prism_render_app/src/config.rs:93`；实现只散在 `pkg/prism_render_scene/src/shading/`（`PrismVirtualShadowSettings`） |
| baked probe / lightmap 资产无实现 | 只有 CPU 侧 `ProbeSplitSum` 与注释；没有磁盘→CPU→GPU 两级驻留、没有 brick、没有 bake 工作流 | 全仓 `lightmap\|probe_brick\|baked_probe` 只命中注释与 `pkg/prism_math/src/f16.rs` 文档 |
| 自适应质量未接进 render app | `AdaptiveQualityController` 在架构 crate 里，app 侧没有任何 `quality::` 引用；`prism_time` 另有一套 | `pkg/prism_render_architecture/src/quality/controller.rs:100`；`pkg/prism_render_app` 内 `quality::` 0 命中 |
| workload manifest 未落地 | 设计 §15.3 要求的 manifest 结构在代码里不存在，性能数字只能留在文档表格 | 全仓 `workload_manifest\|WorkloadManifest\|PerformanceManifest` 0 命中 |
| 没有 GPU 计时与 GPU 分位数 | RHI 不给时间戳，`latest_gpu_time_ms` 恒 `None`，全仓 compute pass 都写 `timestamp_writes: None`；CPU 侧只有 record/submit/wall 的分位数 | `pkg/prism_render_app/src/stats.rs:138-139`、`:159`；CPU 分位数见 `:345`(`native_latency_stats`) |
| 窗口呈现路径不导出 AOV | `AovCapture` 只接 offscreen/registered 输出 | §11.1 末段（该处记录了"窗口呈现路径不带 `AovCapture`"）；导出开关见 `pkg/prism_render_app/src/plugin.rs:140` |

### 32.3 文档与测试常态

| 项 | 为什么仍未完成 | 可验证锚点 |
| --- | --- | --- |
| 集成目标不在 CI | `--tests` 全绿只在本机成立：`.github/workflows/` 的 16 个 workflow 里 `prism_render_app` 0 命中（只有 `prism_ecs`/`prism_scene`/`prism_world` 有 `cargo test`） | `.github/workflows/*.yml`；`pkg/prism_render_app/tests/` 21 个目标 |
| 本文件仍靠 `SUPERSEDED` 拼时间线 | §8–§30 有 9 处"未完成"表述已被后续检查点推翻，现在靠每节顶部的标注纠偏；还没有合并成单一时间线，读者仍要跨节对照 | 本轮新增的 `SUPERSEDED` 标注：§8.3、§10.2、§10.5、§11.2、§11.3、§11.4、§17.5、§19.5、§28.6 |
| 设计稿结论已被推翻 | 设计 doc §14.1「验证仍待完成」与 §14.2「未构建 / `Experimental / Unverified`」已被 §9–§31 的 D2 证据推翻，本轮按现状改写 | 设计 doc §14.1、§14.2；本文 §9.1、§12.2、§14.2 |
| 模型债仍在吃容差 | GI 直射的 CPU oracle 是 Lambert，产品 BSDF 是 OpenPBR，常数 albedo 平移 ≈7.5e-4，吃掉 GI 直射 D1 容差的 ~2.5e-3 | §14.3；`pkg/prism_render_app/src/lighting_trace_gpu.rs:297` |
| 两族验证无 fixture | 设计 §15.2 的 `Scale/resources`（64/256/1024/4096 灯 + overlap sweep）与 `Product usability`（新手任务、导入、explain）都没有对应测试目标 | 设计 doc §15.2；`pkg/prism_render_app/tests/` 无对应文件 |
| `ray_scene` 被未提交改动挡住 | GI 命中点直射的落点目录有第三方未提交改动，相关任务必须避让 | §12.4 第 4 条（当时记录，本轮未复核工作区状态） |

### 32.4 复核后判定已完成、因此不入表的条目

盘点时按任务清单逐条核对，下面三条**不**算未完成，留在表外并写清理由，避免下一轮重复清算：

- **容量已经乘过 view lane**：`pkg/prism_render_app/src/lighting.rs:1113-1131` 的 `gi_frame_bytes = gi_lane_bytes * view_lanes + GI_CANDIDATE_BUFFER_BYTES + LIGHTING_SURFACE_BUFFER_BYTES`，其中 `view_lanes = GiViewBudget::default().max_views`、`gi_lane_bytes = OUTPUT_BYTES + GI_HISTORY_BYTES`；代码注释直接点名 §22.5 记的那条缺口 ⇒ 该缺陷已修，不是未完成项。
- **CPU 侧已有分位数**：`pkg/prism_render_app/src/stats.rs:345` 的 `native_latency_stats()` 给的正是 record/submit/wall 的 P50/P95/P99，所以"没有 P50/P95/P99"只在 GPU 侧成立；真正缺的是 GPU 时间戳与 GPU 分位数，已按后者入 §32.2。
- **`lighting_m1_acceptance` 已 4/4**：§11.4 记的 4 红已由 §12.2 关闭，不再单列；它留下的真问题是"集成目标不在 CI"，已入 §32.3。

盘点口径：本轮只读代码与本文档，未跑 `cargo test`，未跑 git。§32.1/§32.2 的每一行都能用 `grep`/`read` 在表内给出的位置复核；§32.3 的六条工程债要靠流程决定（CI 编排、验证族补齐），不是改一处 shader 就能关闭的项。

## §33 聚光阴影：把 spot 从"标量可见度"变成自己的 atlas 层（2026-12-31）

### 33.1 为什么先做聚光

§32.1 记的第一条缺口是"点光/聚光完全没有阴影"：composite 的 punctual 分支把
`composite_make_direct_light(..., 1.0)` 的最后一个实参写成常数，于是聚光锥穿过墙还是亮的。
两类里聚光是单张透视板（一个锥 = 一个投影），点光要先有 cube 策略与六面布局；
所以本轮先落聚光，点光 cube 另开（见 §33.6）。

### 33.2 层带与 ABI

`pkg/prism_render_app/src/shadow/composite.rs` 的 atlas 变成三带：

| 层 | 用途 | 常量 |
| --- | --- | --- |
| 0..16 | 方向光级联 | `SHADOW_CASCADE_SLOTS = 16` |
| 16..24 | 聚光 | `SHADOW_SPOT_LAYER_BASE = 16`、`SHADOW_SPOT_SLOTS = 8` |
| 24..32 | 区域光（上移） | `SHADOW_AREA_LAYER_BASE = 24`、`AREA_SHADOW_SLOTS = 8` |

`SHADOW_TOTAL_SLOTS = SHADOW_MATRIX_COUNT = 32`，uniform 块
`16 + 16*32 + 8*32 + 8*32 = 1040` 字节（聚光槽从 528 起、区域槽从 784 起）。
聚光计数放在 `flags` 的 bit 12..16，与区域计数（8..12）、PCF 位（0）、
normal-offset 位（1）互不重叠 —— `flags` 的低半字是唯一还能扩的地方，因为
header 必须保持 16 字节，否则级联数组失去 16 字节对齐。

`ShadowSpotSlot` 与另两带同 stride（32 字节）：
`{light_index, layer, enabled, cos_outer, far, texel_world_size, depth_bias, normal_bias}`。
任务书原本还要求把灯的位置/轴向和 near 存进槽里，实现时**故意没有**：
位置与轴向按 `light_index` 从 `lights.punctuals[i]` 现读，`near` 由
`point_near_plane(far)` 现算 —— 同一盏灯的几何在两处各存一份就是两个会漂移的事实，
而且 32 字节装不下这两组额外字段。这与区域光槽的约定一致，代价是采样端多一次
`lights.punctuals` 读取。

### 33.3 拟合：反解 shader 的锥形 ramp，不另立一套角度表示

shader 的锥衰减是 `cone = clamp(dot(axis, -to_light) * spot_scale + spot_offset, 0, 1)`，
两边取 1 与 0 得到 `cos_inner = (1 - spot_offset) / spot_scale`、
`cos_outer = -spot_offset / spot_scale`（`shadow_point::spot_cone_cosines`）。
第一版把 inner 写成 `-(offset + 1) / scale`，被 0.9/0.8 那条测试当场抓住 —— 这是
"同一事实在两处各写一遍"的又一次代价，所以现在只有架构侧那一个反解函数。

- `fov = 2 * acos(cos_outer)`，`far = punctual_far_plane(range)`（`range <= 0` 用 64）。
- **宽锥是合法的**：`cos_outer` 可以是负数（>90° 的锥），不 clamp。只有 `fov >= 170°`
  拒绝投影，因为没有任何透视板能覆盖半球 —— 拒绝就会让那盏灯退回标量路径，
  而不是被悄悄掐成 90°。
- 点光（`spot_scale == 0`）产生不了 cosines，`ShadowSpotLight::new` 返回 `None`，
  planner 用 `inactive()` 占住它的索引（否则后面的灯会整体错位一格），不占层。

### 33.4 门控必须在读纹素之前

`shadow_spot_visibility` 的返回顺序是：点光 → 无槽 → 退化投影 → **锥外** →
**超 range** → uv 越界，这六条都在读纹理之前 `return 1.0`。顺序不是风格问题：
如果先在锥外读图再决定返回 1.0，帧还是对的，但采样成本与"无聚光时逐位不变"这两条
保证都会失效，而且没有任何一个像素级断言能看出区别。所以镜像测试数的是**纹素读取次数**，
不是只看返回值。

通过门控之后才是 normal offset、按斜率放大的 bias
（`slope = sqrt(1 - ndotl²) / max(ndotl, 0.15)`，与级联同口径）和
3×3 `textureSampleCompareLevel`。两个 punctual arm（NPR 与 principled）都把它作为
sample 的 visibility 乘入 —— `brdf.wesl` 是线性乘，所以传 `1.0` 与改动前逐位相同。
AOV 的阴影平面按 `intensity * attenuation` 权重累加同一个可见度：被预算丢掉、
或本像素没覆盖到的聚光记 1.0（未阴影），不是记 0（黑）—— 通道的口径是
"照度加权的平均可见度"，不是"最坏情况"。

### 33.5 证据

| 证据 | 数字 |
| --- | --- |
| `PRISM_REQUIRE_GPU=1 cargo test -p prism_render_app --lib -- shadow` | **90 passed / 0 failed / 41.80s**（改动前 78） |
| `-- area` / `-- composite` | 47/0（197.5s）、58/0（39.8s） |
| `-- spot_mirror`（新增 D1 10 条） | 10/0 |
| D2 `physical_gpu_spot_light_shadow_darkens_its_receiver` | `blocked = 0.000`、`open = 0.36914`、`ratio = 0.000` |
| D2 诊断 | `spot_slots=1 spot_refused=0 layers=17 passes=1 caster_draws=2 caster_skipped=0 spot_taps=72` |
| 遮挡体移出锥外那一帧 | 四通道与无遮挡帧 `to_bits()` 逐位相同 |
| 锥外剖面（x=2.0，17 点） | 两帧都是 0.000；同位置再放一盏**点光**后该点 `> 0.02` ⇒ 锥门控只门控聚光，点光仍走标量路径 |

夹具坑（值得记）：这批 GPU 夹具的 mesh 顶点本身就是世界坐标，`publish_quad` 的
bounds 只影响剔除包围盒 —— 想"把遮挡体挪走"必须改顶点，改 bounds 是无效动作。

### 33.6 仍未完成

| 项 | 为什么 | 锚点 |
| --- | --- | --- |
| 点光 cube 阴影 | 需要六面/层预算与另一套采样；架构侧策略、面矩阵、深度双射已落库（§33.7） | task-42 在跑 |
| 聚光没有 PCSS/变核 | 只有 3×3 硬 PCF，斜射边缘仍偏硬；聚光是小发射体，软化需求低但不是零 | `SHADOW_SPOT_PCF_TAPS`、`SHADOW_SPOT_TAP_BUDGET` |
| 聚光与区域光同帧的层竞争 | 只做了"聚光先占 16..23、区域落 24..31、都满则区域被拒"的布局保证，没有混帧 D2 | `ShadowFramePlan::layer_mask` |
| `light_index` 依赖 punctual 表槽位顺序 | 重建/压缩的那一帧可能错位；与区域光通路是同一条既有限制 | `shadow_spot_light_from` |

### 33.7 点光 cube 的策略层（已落库，GPU 未接）

`pkg/prism_render_architecture/src/lighting/shadow_point.rs` 先给出不依赖 GPU 的合同：

- `CubeFace` 用硬件层序 `+X, -X, +Y, -Y, +Z, -Z`（cube map 的 face 顺序，也是
  层偏移的分配顺序），`of_direction` 按主轴选面、并列按 `ALL` 序、零/非有限返回 `None`。
- `point_face_projection` 给 `uv`（v 向下）、`axis_distance`；`axis_distance <= near`
  或 `> far` 返回 `None` 而**不是** clamp —— clamp 正是自阴影 acne 的来源。
- `point_face_matrix` = `look_at_rh` × `perspective_rh(90°)`，与解析投影共用同一个
  `point_near_plane(far)`；`point_hardware_depth` / `point_linearize_depth` 是它的双射。
- 这里抓到并修掉一个真 bug：`CubeFace::right()` 原本写 `up × forward`，但右手相机看
  `forward` 时 +X 是 `forward × up`；旧符号让矩阵把接收点投到 uv 0.7 而解析投影说 0.3，
  即阴影镜像落在接收者另一侧。新测试逐面比矩阵与解析投影（uv 与深度各 1e-4）。
- 21 条 D1：面选择/并列/退化、右手三轴、uv 覆盖 9³ 网格 702 点、near/far 拒绝、
  深度单调与往返、bias 上限、遮挡 oracle 与 bias 吸收接触遮挡体。

## §34 GI 击点直射的阴影：为什么不能"顺手接上"（2026-12-31 设计笔记）

§14.2 已经说过：击点的直射项是**解析的**（`gi_incident_diffuse_radiance`），
`visibility` 直接取发布值，没有阴影射线。想让它有阴影，需要三件互相牵制的事，
所以单独记一份设计而不是塞进某一轮：

### 34.1 数据从哪来

击点求值发生在 `shaders/native_gi_material_evaluator.wesl` 的 LIT/NPR 循环里，
**不在** trace 的 compute shader 里（trace 只有 5 个 storage buffer、没有任何光照代码）。
所以阴影只能在 evaluator 侧采样，需要：

| 需要 | 现状 | 结论 |
| --- | --- | --- |
| shadow atlas 深度图（`texture_depth_2d_array`） | atlas 只绑在 composite 的 group 3 | 新增 **1 个采样纹理**绑定；可移植下限 `max_sampled_textures_per_shader_stage = 16`，evaluator 当前只占 3（材质行纹理、bindless 数组、VT 页表），装得下 |
| 比较采样器 | composite 用 `textureSampleCompareLevel` | 新增 **1 个 `sampler_comparison`**；采样器下限同样是 16 |
| 槽位表 + 逆投影矩阵 | 在 `ShadowUniforms`（1040 B）与 `array<mat4x4, 32>` 里，属于 shadow 模块 | **不能**新增 storage（可移植 storage 已 8/8、带树 9）。走既有扩展机制：`incident_lighting.rs` 的**执行表后缀**（`MAGIC` 头 + 三张灯表），把影子槽表与矩阵按同样风格追加，header 的 reserved word 或 count 位扩一位表示"带影子" |

后缀路线的额外好处：`validate()` 已经在那里做 fail-closed 校验，加"带影子"这一个 mode
比新增绑定组更接近现有结构。

### 34.2 语义上的两个非局部后果

1. **history 必须失效**：GI 的 radiance 里现在含"被遮挡的比例"，遮挡体移动而灯不动时
   `light_scene_epoch` 不变。要么把遮挡变化并进 scene epoch（贵：任何几何变动都清历史），
   要么只对"遮挡体集合的 epoch"（每帧 shadow planner 会重建 layer_mask，可用它当签名）。
2. **成本与预算**：每个击点每盏灯一次 atlas 采样。当前 1024 灯上限下不可能全做，
   现实做法是"只对**最近 N 盏**做"，N 由按 tile 的 cull 结果给出（cull 已经把最近的灯
   排进 token 表）—— 这也是 cull 与 GI 第一次真正对接的地方。

### 34.3 为什么不与点光 cube 同轮做

点光 cube（§33.6）会把 `SHADOW_UNIFORM_BYTES` 从 1040 改到 1232、层数 32→38。
如果 GI 侧同时按今天的 1040/32 写死后缀布局与面索引，下一笔提交就要重做一遍。
所以顺序是：点光 cube 落库 → 后缀布局定稿（含点光六面）→ GI 侧接采样。

### 34.4 判定

在点光 cube 与后缀布局定稿之前，GI 击点直射的 `visibility` **保持发布值**，
本文档与 §14.2 一致地把它记成"已知缺口"，而不是当作 bug 去追。

## §35 点光 cube 与"一张 atlas 装四类灯"的账（2026-12-31）

### 35.1 层带终局

| 层 | 用途 | 常量 |
| --- | --- | --- |
| 0..16 | 方向光级联 | `SHADOW_CASCADE_SLOTS = 16` |
| 16..24 | 聚光 | `SHADOW_SPOT_LAYER_BASE = 16`、`SHADOW_SPOT_SLOTS = 8` |
| 24..32 | 区域光 | `SHADOW_AREA_LAYER_BASE = 24`、`AREA_SHADOW_SLOTS = 8` |
| 32..38 | 点光 cube（**一盏**六面） | `SHADOW_POINT_LAYER_BASE = 32`、`SHADOW_POINT_SLOTS = SHADOW_CUBE_FACES = 6` |

`SHADOW_TOTAL_SLOTS = SHADOW_MATRIX_COUNT = 38`，uniform
`16 + 16*32 + 8*32 + 8*32 + 6*32 = 1232` 字节。`layer_mask` 因 38 层超出 32 位而改成
`u64`（`pkg/prism_render_app/src/shadow/composite.rs` 的 `ShadowFramePlan::layer_mask`）。

### 35.2 内存账

atlas 是一张 `resolution² × layers` 的 D32 数组纹理，所以层数是**直接**的内存：

| 分辨率 | 24 层（本轮前） | 32 层（spot 后） | 38 层（point 后） |
| --- | --- | --- | --- |
| 512 | 24.0 MiB | 32.0 MiB | 38.0 MiB |
| 1024 | 96.0 MiB | 128.0 MiB | **152.0 MiB** |

152 MiB 里真正的观感预算分配得并不均：16 层级联是全程都在用的，6 层点光只服务
**一盏**灯。这就是下一步该做的拆分——级联留在 1024，spot/area/point 各自降到 512
需要一个"多分辨率 atlas"（一张数组纹理只能有一个尺寸，所以要拆成两张纹理或改成
分层 mip 式布局）。在此之前的取舍是：宁可让第二盏点光退回标量可见度，也不把
atlas 再翻一倍。

### 35.3 点光 cube 的证据与边界

引脚（`text/unit/shadow_point_gpu*.rs`，共 15 条）：
- 只有点光、无遮挡时：`point_slots == 1`、`point_layers == 6`、`layer_count == 38`、
  `layer_passes == 6`、`caster_draws >= 12`、`composite_bound_to_fallback == false`；
- 遮挡体进 +Y 面：接收面 `blocked = 0` vs `open = 0.369`，三个探点四通道 `to_bits()` 前后全等；
- 被拒的点光（NaN 位置）报 `point_candidates == 1` 且 `point_refused == 1`，
  而不是显示成"没有点光"；
- 24 方位顶棚环：每一方位都 `< 0.02`，任一缺面会让该方位跳回 1.0 —— 这是
  **漏面检测**，不是跨缝数值连续性测量。

边界（都在测试注释里写明）：
1. 只支持**一盏**点光 cube；第二盏按功率落选，退回标量 `visibility`。
2. `point_refused = point_candidates - point_slots` 同时包含"拟合失败"与"被更亮的灯挤掉"，
   两者靠同时上报的 `point_candidates` 区分。
3. 面间 0.01 级的台阶测不出来（整环本影的构造决定）。
4. 阴影分辨率只在 128 的真机夹具上验过；1024 只走 CPU 路径。
5. `SHADOW_POINT_PCF_RADIUS = 1`（3×3），点光没有 PCSS 变核。

### 35.4 与 GI 的关系

§34 写的 GI 击点阴影现在可以动工了：层带与 uniform 尺寸已定稿（1232 字节、38 层），
面索引与逆投影也已在架构 crate 里。仍然要解决的还是那两条非局部问题——
history 失效签名，以及"每击点每灯一次采样"的预算（只对 cull token 表里的最近 N 盏做）。

## §36 GI 击点阴影：数据层已落库，采样与失效待做（2026-12-31）

### 36.1 已落库的部分

`659cb6aa6b feat(lighting): publish the shadow tables in the incident suffix`：执行表后缀的
header word 5 变成 flags（bit0 = 带阴影块），块自描述长度后跟 308 个 uniform word 与
608 个矩阵 word（列主序 `mat4x4`，按层索引，**world-to-light-clip**，不是已求逆的矩阵）。

- 无阴影时 flags 为 0，发布字节与历史布局**逐字节相同**——由
  `incident_shadow_absent_publication_is_byte_identical_to_the_historical_layout`
  对着手写的旧布局向量钉住，而不是对着新加的 helper。
- 反向读取器 `read_shadow_block` 用与 shader `native_incident_area_base` 同一套算法
  从 header 现算块起点，所以两侧不可能对"块从哪开始"有分歧；它也拒绝更长的切片
  （后缀是执行表最后一段），不静默裁剪。
- 拒绝全部具名且 fail-closed：字节长度、layer_count、每组 base+count（点光按 **6 面**
  折算占位）、矩阵非有限、flags/块保留位非 0、截断、块自描述长度不自洽。

### 36.2 为什么必须走后缀而不是新绑定

evaluator 的 storage buffer 用量：group 0 两个（trace hits、evaluations）+ group 1 五个
（headers/parameters/texture rows/VT page table/VT config）+ group 2 一个（执行表）= **8**，
正好是可移植下限；带 light tree 时是 9（§16.6 的门控就是为这条）。
再加一个 storage buffer 会在可移植适配器上直接建不出 pipeline layout。

采样资源侧反而宽松：evaluator 目前只用 1 张采样纹理（VT 页表的 `D2Array`）与 1 个过滤
采样器，上限各 16，所以阴影 atlas 作为 `texture_depth_2d_array` + `sampler_comparison`
再加两个是可行的。深度采样要用 `textureSampleCompareLevel`（显式 LOD 0），compute
阶段不能用带隐式导数的 `textureSampleCompare`。

### 36.3 还缺的两步（都不是纯加代码）

1. **生产接线**：`ShadowFramePlan → ShadowPublication` 的转换要落在
   `lighting_trace_gpu.rs`/`systems.rs`（数据层刻意只收窄结构，不收 plan）。前置是确认
   阴影 pass 在 GI trace 之前、且 atlas 句柄能从 `systems.rs` 传到 `LightingTraceInputs`；
   如果顺序不成立，这不是"改个参数"能解决的，需要改帧图。
2. **shader 解码与采样**：`native_incident_lighting_is_valid` 目前仍要求 header word 5..7
   为 0（所以生产路径继续走无阴影发布），要先把它改成"flags 只允许 bit0"，再加
   `native_incident_shadow_block_base()` 与逐灯采样——点光要按面选层并做 6 面里的
   逆投影，聚光/区域光按各自槽位的层。
3. **history 失效**：遮挡关系变化不会改 `radiance_revision`，所以要给
   `HistoryEpochs` 加一个遮挡 epoch（阴影槽位分配变化、caster 集合变化、atlas 重建）。
   否则移动遮挡体会在若干帧里留下旧 GI（§34 就写了这条）。

## §37 击点阴影：帧图顺序与后缀发布已落地，采样仍是下一步（2026-12-31）

### 37.1 这轮修掉的真问题：caster 记在 GI trace 之后

`pkg/prism_render_app/src/frame.rs` 里阴影 caster pass 原本紧接在 composite 之前
（注释写着 "recorded immediately before the composite that samples them"）。而 GI 的
trace / temporal / denoise 全都在它**之前**，所以同一帧里 GI 只能采到上一帧的 atlas，
首帧只能采到一张空图。**这是顺序错误，不是采样器缺失**——先修顺序，采样才有意义。

`fcdf1b6366` 把整段 caster 上移到 GI 链路之前：caster 只读 CPU 队列、不读任何已渲染
输出，所以上移没有依赖代价；atlas 内容现在在同一帧里先于 GI 与 composite 存在。

### 37.2 后缀现在真的带阴影表了

同一笔提交给 `NativeGiMaterialEvaluatorInput` 加了 `frame_shadow: Option<ShadowFramePlan>`，
`systems.rs` 在 `pass.shadow_texture.is_some() && pass.shadow_plan.is_active()` 时用
`with_frame_shadow` 传入；打包时把 `ShadowFramePlan` 转成 `ShadowPublication`
（`shadow_publication()`，计 spot/area/point 时只数 `enabled > 0` 的槽）并走
`append_with_shadow`。没有活图时**不发块**：发一个空块等于宣称帧有它没有的阴影能力。

shader 侧只学会了"容忍"：word 5 的 bit0 决定块长（`select(0u,932u,(flags&1u)==1u)`），
其余位保留且必须为 0，声明了块却没带够字仍会被拒。**没有任何着色变化**，这正是它能
单独落库的原因。

### 37.3 证据

- 新 `lighting_trace_gpu::shadow_suffix_tests` 两条：① 活 plan 发布会话——内部行
  逐字不变、只有 flag 字从 0 变 1、总长 = 行 + 932，`read_shadow_block` 往返的两张表
  与 `ShadowFramePlan` 的字节相等；② shader 侧的块长表达式与主机常量
  `SHADOW_BLOCK_WORDS` 字面一致（`932` 是**对拍**而不是各写一份）。
- `PRISM_REQUIRE_GPU=1 -- shadow` = **111 passed / 0 failed（76.45s）**，含 38 层 atlas
  的全部 GPU 用例；`-- physical_gpu_offscreen_host_graph_traces_builds_gi_and_composites`
  在新顺序下仍通过。

### 37.4 采样还差什么（已核实的接口位置）

1. **采样器要暴露**：`ShadowGpuResources` 有 `array_view()`（`shadow/map.rs:377`）但
   `sampler` 是私有字段，需要一个 `pub fn sampler()`。
2. **evaluator 需要两个绑定**：`texture_depth_2d_array`（binding 9）+
   `sampler_comparison`（binding 10）。storage 仍是 8/8（带树 9），采样资源 2/16。
   绑定项要跟 `frame_shadow` 一起动态生成，否则在没有活图的帧上会声明一个没绑的纹理。
3. **`SHADOW_SAMPLING_WGSL` 不能直接复用**：它是 `const &str`，里面写死 `@group(3)` 的
   绑定号。要在 evaluator 里用，得先把它参数化成 `fn shadow_sampling_wgsl(group, ...)`
   —— 这是下一次改动的第一个动作，不参数化就得抄一份，那两份迟早漂移。
4. **采样数学**：点光按 `CubeFace::of_direction` 选面、层 = `point_base_layer + face`，
   用 `textureSampleCompareLevel`（显式 LOD 0，compute 不能用隐式导数版）；聚光/区域按
   各自槽位的层与矩阵。CPU 侧镜像已经有（`shadow_point`/`shadow_area` 两个模块与
   `text/unit/shadow_*_mirror.rs`），D2 应当对它们做对拍而不是另写一套期望值。
5. **遮挡 epoch**：仍然是 §34 那条——`radiance_revision` 不随遮挡变化，
   需要给 `HistoryEpochs` 增加遮挡项，否则移动遮挡体会留旧 GI。

## §38 击点阴影采样已落库：点光与聚光，及"GI 真的变暗"的数值证据（2026-12-31）

§37 把块发布了、shader 只学会容忍；这一节记录真正开始采样之后的样子。范围先说清楚：
**点光六面 cube 与聚光已生效**，方向光级联与区域光仍是恒 `1.0`（读图前返回），
因为它们各自缺前置（见 §38.4）。

### 38.1 绑定：为什么是无条件的两条，且是 10/11 而不是 9/10

- `NativeGiMaterialEvaluatorInput` 新增 `shadow_atlas: Option<TextureViewId>` 与
  `shadow_sampler: Option<SamplerId>`，两者必须**成对**出现（`validate` 里
  `is_some() != is_some()` 即 `InvalidMaterialEvaluator`）。成对而不合并成一个结构体，
  是因为它们来自不同对象（视图来自 pool、采样器来自 sampler），合并会让调用方多造一层。
- 绑定号是 **10（`texture_depth_2d_array`）与 11（`sampler_comparison`）**，不是方案里写的
  9/10：bindless 变体下 group 1 的 binding 9 已被当前代数表占用（`material_sample.wesl:122`）。
- **两条都在 layout 里无条件存在**。原因不是省事：pipeline layout 在设备创建时固定
  （`ensure_evaluator_pipeline` 只换 shader 模块），条件化会让"有阴影"和"无阴影"两种
  shader 无法共用同一个 layout。代价是一张 1×1 `Depth32Float` 的 dummy 图集与一个
  `LessEqual` 比较采样器——"无阴影帧逐位不变"由**后缀 flag 门控**保证，dummy 只是让
  布局成立；即便某个 gated 读取漏了门，dummy 的 1.0 深度也只会读成"全亮"而不是"全黑"。
- 采样资源账：evaluator 现在用 1 张采样纹理 + 1 个采样器（上限 16/16）；storage 不变。

### 38.2 数学：为什么必须与 composite 逐条对齐

击点阴影的乘子乘在 `registered_light()` 的点光分支的 `illuminance` 上，也就是说直射项
（`E·max(N·L,0)·visibility`）与 `gi_incident_diffuse_radiance` 用的是**同一个标量**。若任何
一步与主可见性分歧，阴影边界会正好出现在直射与间接不一致的地方：

- 锥门（聚光 `cos_outer`）、range 窗（点光与聚光的 `far`）一律**读图前**返回 1.0；
- 投影用 `world-to-light-clip`（caster 上传的就是这个方向）再翻 y 轴——`0.5 - ndc.y*0.5`，
  与 `shadow/composite.rs` 的 `world_to_uv` 同式；
- 深度 bias 沿用槽位的 `depth_bias`/`normal_bias`/`texel_world_size`，法线偏移与斜率缩放
  与 composite 同式（`normal_offset` 位一起读，所以两路对同一接收体位移一致）；
- 核是 3×3（9 tap），与 composite 相同的半径——**不同的 tap 数会让半影边界整体偏移整数纹素**；
- 只用 `textureSampleCompareLevel`（显式 LOD 0）。compute 没有导数，隐式 LOD 版本不允许。

点光的面选择：层 = `layer_base + face`，面序与 `prism_render_architecture::lighting::shadow_point`
的 `CubeFace::ALL`（+X,-X,+Y,-Y,+Z,-Z）一致；uv 的 v 向下。深度真源是
`point_hardware_depth`，mirror 测试断言 shader 与它同式而不是各写一份。

### 38.3 证据

D1（`text/unit/gi_hit_shadow_mirror.rs`，8 条）：块起点与槽位 word 偏移、矩阵按列主序 decode、
bias 上限、锥门与 range 门、以及一条**读计数**用例——它证明每条拒绝都在采样器被触达之前返回
（不是"结果看起来一样"）。

D2（`text/unit/gi_hit_shadow_gpu.rs`，2 条，真 Metal）：真比较采样器上，层 0 存 0.6、参考
0.75 时返回 0.0（被遮），空层返回 1.0；生产 evaluator 带着整套 shadow decode 在同一 layout
上链接成功。

D2 数值（`src/tests.rs::physical_gpu_gi_hit_point_loses_its_punctual_light_to_the_frame_shadow_atlas`，
53.61s）：生产 host graph 一帧内跑完 evaluator→candidate→GI recipe→composite，读
`lighting.gi_output_buffer()` 前 4 lane：

| 帧 | 内容 | 读数 | digest |
|---|---|---|---|
| 1 | 无阴影块 | `[0.03026615, 0.018916344, 0.009458172, 1.0]` | `0x82b349773c9f8e17` |
| 2 | caster 层存 0.556（近于接收体 0.833） | `[0.0, 0.0, 0.0, 1.0]` | `0x713dfec6c0f22325` |
| 3 | 同块、图集清空回 1.0 | 与帧 1 **逐位相同** | `0x82b349773c9f8e17` |

三帧只有图集内容一个变量（同块、同几何、同材质），所以差值只能来自比较采样；帧 2 证明投影
没落到面外，帧 3 证明不是恒遮蔽，且"恢复"是 `to_bits()` 级别的，不是容差内的。

### 38.4 仍缺（一条都不含糊）

1. **方向光级联的击点阴影**：块里有 16 个级联矩阵与 split 阶梯（`ShadowUniforms` 的前 16 槽），
   缺的是把 composite 的级联选择逻辑参数化后共享——今天 shader 里返回 1.0。
2. **区域光的击点阴影**：区域光的可见度是透射/面积核的结果（§28–§30），击点处需要同一套
   变核 PCSS，代价是每个击点 24 tap，得先量。
3. **`SHADOW_SAMPLING_WGSL` 没有真的被复用**：这一轮是在 evaluator 里按同一套式子重写了
   投影/PCF（点光/聚光各一段）。这是已知的漂移风险，参数化共享仍是待办（§37.4 第 3 条没解决）。
4. **遮挡 epoch 仍未做**：`HistoryEpochs` 没有遮挡项，移动遮挡体后 GI 历史会用 1/(n+1) 的
   权重慢慢退，观感是"阴影滞后"而不是错误，但顶级标准下应当显式失效。
5. **图集是夹具手写清出来的**：真 caster 队列 → atlas → 击点这条整链还缺一条用例
   （`target_graph_with_trace` 传 `shadow: None`，所以夹具里没有 caster raster pass）。
6. **聚光锥门与 PCF 的数值端到端**只在 D1 镜像里覆盖，没走 `gi_output` 读数；点光 cube 面才走了。
