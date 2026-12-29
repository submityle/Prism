# Prism 原生粒子离屏示例

`native_particles.rs` 不依赖 Bevy，不需要窗口，也不修改现有 manifest。
宿主选择 `prism_render_app`：它已依赖原生 App/ECS、`prism_particle_app`、GPU renderer，
并有硬件后端 dev-dependency；放在 gpudriven 中直接消费 App 作者组件反而需要添加依赖。

这是显式固定步的原生离线 runner，直接使用生产 `ParticleGpuState` 集成点；
不是安装完整 `PrismRenderPlugin` 的窗口/交换链示例，也不是性能 benchmark。

## 运行

在仓库根目录执行，由负责统一构建的主线运行：

```sh
cargo run -p prism_render_app --example native_particles -- --strip ribbon --output /private/tmp/prism-native-ribbon
cargo run -p prism_render_app --example native_particles -- --strip beam --output /private/tmp/prism-native-beam
```

目录必须不存在，父目录必须存在；所有文件使用 create-new，不覆盖旧输出。
需要真实硬件 GPU；无设备、生产 API 错误或验收失败均返回失败，不静默跳过。
无额外 feature 要求。可使用主线的既有 `CARGO_TARGET_DIR`，不要为示例另建 target。

参数：`--strip ribbon|beam`（默认 ribbon）、`--steps 64..4096`（默认 96）、
`--size 128..2048`（默认 512）、`--output DIR`。无环境变量入口。
容量固定为真实 32 槽，不自动缩小；每步 31.25ms，出生一个，寿命 16.5 步，
约 17 个同时存活。轨迹由步号决定，不受 CPU 墙钟影响。GPU 的物理槽分配可不同，
但 strip 必须按真实 u64 birth 顺序，不按槽号或 scatter 顺序连接。

## 真正执行的路径

一个 `ParticleSimulationSource` 实体附带一个 `ParticleRendererComponent`，含两个 consumer：
自定义红色 HDR Mesh（三角形）与绿色 HDR Ribbon 或 Beam，非零 RibbonId=73。
当前 Mesh ABI 是二维局部位置/UV，不声称提供通用三维网格资产。

空 bootstrap → `FixedPreUpdate` 捕获真实出生参数 → extract →
`ParticleGpuState::prepare_gpu_snapshot` 执行 simulation →
`append_gpu_to_graph` 执行 bridge、逐 consumer cull/sort/indirect、raster → 外部 HDR/depth。
CPU 只提供作者配置与出生参数，不上传 renderer inputs 或伪造 live ranges。

每帧从真实 GPU indirect 和公开 Fabric stream/visible buffers 验证：

- 两个独立 indirect buffer、独立 visible stream、同一个 bridge 输入流。
- Fabric canonical identity 为 `(object_id, renderer_index)`：共享 emitter 的 `object_id`，
  作者顺序分别为 Mesh=0、Ribbon/Beam=1；该 `renderer_index` 对应 Fabric `history_key`，
  不要求 consumer 拥有不同的 `object_id`。
- Mesh index count=3、strip index count=6；两者 instance count 与 live birth 集合一致。
- 非零 RibbonId、有效 topology flag、每个 consumer 内唯一的真实 u64 birth，strip 按 birth 严格递增。
  空 bootstrap 的首个 birth=0 合法，不将零视为无效或未初始化；后续 birth 允许有间隔。
- 每个固定步只消费一次；实际观察到死亡、同一池槽换成新 birth，且全部出生都可观测。
- 最终像素有限；Mesh 与 strip 均有独立的 RGB>1 像素，未被夹到 LDR。

未通过公开 API 直接暴露的 simulation control/bridge route-table 不做私有字段访问，
也不把 Fabric capacity envelope 误称为 GPU exact count；live count 来自实际 indirect readback。
每帧同步读回是验收/演示开销，不是热路径优化或 GPU timestamp 性能测量。

## 输出

- `scene.pfm`：Rgba16Float 读回后的 scene-linear RGB f32，保留 >1 HDR；PFM 小端、底到顶行序。
- `preview.ppm`：Reinhard tone map + sRGB 的 P6 预览，不替代 HDR 验收。
- `frames.csv`：每帧 live/index count、累计真实 births、消失 births、槽复用事件。
- `report.txt`：固定参数与实际 GPU 验收统计。

PFM/PPM 可由支持这些格式的图像工具打开。默认仅保存最终帧，不生成大量截图。
示例中的四个纯 CPU 测试供主线运行：

```sh
cargo test -p prism_render_app --example native_particles
```

测试名：`demo_options_reject_invalid_scale_and_workload`、
`demo_authoring_shares_nonzero_strip_identity`、
`demo_birth_oracle_accepts_zero_and_u64_word_carry`、
`demo_birth_oracle_rejects_duplicate_and_reversed_strip_births`。
oracle 测试检查合法零值、u64 低位进位边界、重复值和逆序拒绝，不向 GPU 上传测试粒子。
硬件闭环由上述两个 `cargo run` 命令覆盖。
示例不代表既有 particle benchmark 已完成运行；两者独立验收。
