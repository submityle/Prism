# Prism Native Lighting 验证与验收基线

> 状态：验证基础设施说明
>
> 范围：`pkg/prism_render_app`、`pkg/prism_render_scene` 的 lighting / shadow / area / capture-replay / CPU oracle / 真实 GPU adapter 探测。
>
> 约束：本文只记录验证、fixture、diagnostics 和文档层能力；不把测试覆盖误写成生产实现完成，也不把 software、null 或 virtual adapter 当作物理 GPU 成功。

## 1. 验收结论口径

Lighting 的证据分为四级，不能互相替代：

| 证据级别 | 能证明什么 | 不能证明什么 |
| --- | --- | --- |
| CPU oracle / 纯逻辑测试 | 输入抽取、预算选择、候选合法性、确定性 direct/GI 公式和边界条件 | GPU shader 数值、真实 adapter 执行、设备丢失后的资源重建 |
| shader / graph recording | shader 能编译，bind group、pipeline、dispatch 和 pass 顺序符合契约 | GPU 实际执行结果、跨 adapter 行为、完整帧画面 |
| 真实物理 GPU readback | 真实 adapter 上的提交、执行、buffer readback 和部分 GPU/CPU 数值一致性 | 尚未覆盖的 shadow/VSM、完整 scene-to-present 回放和多 adapter parity |
| recovery / capture-replay | 设备代际变化后资源和 replay recipe 能恢复，或录制契约能稳定重放 | 未建立 fixture 的场景级长期 golden parity |

验收报告必须分别标记 `PASS`、`SKIPPED`、`SKIP_UNVERIFIED`、`FAIL` 和 `BLOCKED`。`SKIPPED` 不是通过，`SKIP_UNVERIFIED` 更不能作为验收证据。

## 2. 当前覆盖矩阵

### 2.1 `pkg/prism_render_app/src/tests.rs`

- lighting extraction 不会凭空创建缺失的 canonical scene。
- lighting plan 会结合 host capabilities、scene stats、budget 和 tier 选择 recipe。
- host GI、software BVH GI、候选数量、workgroup、storage limit 和非法输入均有边界测试。
- deterministic direct oracle 覆盖 directional、punctual 和 area light 累加。
- area direct oracle 覆盖 rectangle、disk、capsule 三种形状。
- physical GPU area direct parity 将三种 area 输入提交到真实 GPU，并与 CPU oracle 对拍。
- deterministic GI oracle 覆盖 reservoir 选择、无效候选、背向主光线和零贡献 proposal。
- physical GPU offscreen host graph 覆盖 trace、candidate build、direct、GI、composite 的同一 host graph 路径，并将 GPU GI 与 CPU trace/candidate oracle 对拍。
- compute graph recording 检查 direct、GI、composite 以及 trace/candidate dispatch 的 pipeline、bind group、label 和 pass 结构。
- 无可用 backend 或没有 admitted recipe 时，检查不应错误地产生 compute pass；空 surface batch 必须清理输出且不 dispatch。
- 真实 GPU 测试只接受 `IntegratedGpu` 或 `DiscreteGpu`。其它 adapter 会输出 `SKIPPED`；设置 `PRISM_REQUIRE_GPU=1` 时改为失败。

### 2.2 `pkg/prism_render_scene/tests/cross_adapter_acceptance.rs`

跨 adapter gate 会枚举所有编译后 backend，只接受 distinct physical adapter，并在每个 adapter 上执行：

1. 创建设备；
2. 编译 compute shader；
3. 提交 storage 写入；
4. copy 到 readback buffer；
5. map/readback 并校验固定 magic value。

它是 adapter-local GPU 健康探针，不是完整 lighting 场景 parity。少于两个 distinct physical adapter 时：

- 普通运行：打印 `PRISM_CROSS_ADAPTER SKIP_UNVERIFIED` 并退出；
- `PRISM_REQUIRE_GPU=1`：失败，并要求在暴露两个物理 adapter 的机器上重跑。

fixture `pkg/prism_render_scene/tests/fixtures/cross_adapter_acceptance.txt` 固化了这组语义，避免后续把缺少第二 adapter 误报成成功。

### 2.3 `pkg/prism_render_app/src/recovery/hardware_tests.rs`

已有的 `gpu_recovery_rebuilds_resources_and_restores_pixels` 验证通用 render resource、material ABI、registered replay recipe 和实际画面在设备销毁后的恢复。

新增的 `gpu_recovery_rebuilds_native_lighting_bundle_and_restores_output` 是 native lighting 专项 recovery gate：

- 使用 `WgpuInstance` 请求真实物理 adapter；
- 发布最小 point-light 与 lighting surface fixture；
- 首帧确认 direct 与 composite lighting pass 已记录，并读取 direct/output storage buffer；
- 销毁真实 wgpu device，等待 runtime 报告 `DeviceLostReason::Destroyed`；
- 驱动正常 recovery，确认 generation 从 `0` 变为 `1`，生命周期回到 `Running`，且有新帧提交；
- 读取恢复后的 direct/output buffer，与恢复前字节级比较。

该测试只证明当前 native lighting bundle 在设备代际切换时可被重新建立并继续提交，不等价于完整场景 capture/replay，也不覆盖 shadow atlas 或 VSM page-table 的恢复。

## 3. Skip / fail-close 契约

### 3.1 普通运行

没有 physical GPU 时，真实 GPU 测试必须明确输出 `SKIPPED` 并提前返回；不能用 null、software、CPU 或 virtual adapter 替代真实 GPU 证据。跨 adapter 需要两个物理 adapter，缺第二个时输出 `SKIP_UNVERIFIED`。

### 3.2 强制运行

`PRISM_REQUIRE_GPU=1` 将环境要求提升为验收门禁：

- 找不到 adapter：`FAIL`；
- 找到但不是 physical GPU：`FAIL`；
- physical GPU device 创建失败：`FAIL`；
- cross-adapter 少于两个 distinct physical adapter：`FAIL`；
- shader、submit、wait、readback 或数值对拍失败：`FAIL`。

因此，CI 若要把 lighting runtime 纳入必过项，应显式设置 `PRISM_REQUIRE_GPU=1`，并把 `SKIPPED` / `SKIP_UNVERIFIED` 视为“没有证据”，而不是绿灯。

## 4. 推荐限定验证命令

先只格式化本次触及的测试文件，不对整棵工作树执行自动格式化：

```bash
rustfmt --edition 2024 pkg/prism_render_app/src/recovery/hardware_tests.rs
git diff --check
```

然后执行受限编译：

```bash
CARGO_BUILD_JOBS=1 CARGO_INCREMENTAL=0 cargo check -p prism_render_app --lib
```

在能成功完成测试编译的环境中，再运行 native lighting recovery：

```bash
cargo test -p prism_render_app gpu_recovery_rebuilds_native_lighting_bundle_and_restores_output -- --nocapture
```

要把无 GPU 明确提升为失败：

```bash
PRISM_REQUIRE_GPU=1 cargo test -p prism_render_app gpu_recovery_rebuilds_native_lighting_bundle_and_restores_output -- --nocapture
```

跨 adapter gate：

```bash
cargo test -p prism_render_scene --test cross_adapter_acceptance -- --nocapture
```

这些命令的结果必须按“真实物理 GPU runtime / CPU oracle / shader 或 graph-only / 明确 skip / fail-close / 编译阻塞”分类记录。

## 5. 当前缺口

以下项目仍不能在当前基线中宣称完成：

1. shadow runtime 的真实 GPU 深度、遮挡和过滤对拍；
2. VSM atlas / page-table 的真实 GPU readback、分页淘汰和跨代 recovery；
3. 完整 scene-to-present lighting capture/replay fixture，包含场景、材质、可见性、阴影和最终呈现；
4. 多 physical adapter 下的 lighting 专项数值 parity，而不只是通用 compute probe；
5. 可持久化的 lighting capture/replay golden 文件及版本迁移校验；
6. 真实 GPU 上的长期性能预算、P50/P95/P99、显存峰值和不同质量档位的稳定性数据；
7. 完整 area-light 阴影、遮挡和采样噪声质量验收。目前 area coverage 是 direct-light CPU/GPU 数值对拍，不是完整阴影质量验收。

## 6. 本次工作树验证边界

当前工作树存在与本任务无关的生产代码改动，并且完整构建仍可能被既有的 material、water 及 lighting/water 模块导入或私有模块错误阻断。本任务不通过修改生产核心实现绕过这些错误，也不把未完成编译下的静态检查、shader 录制或 CPU 测试写成真实 runtime 通过。

当 `cargo check -p prism_render_app --lib` 被这些既有错误阻断时，正确结论是 `BLOCKED`：验证基础设施已经补齐到可执行边界，但当前 checkout 尚未具备完成端到端 runtime 验收的构建条件。
