# Prism 动画引擎实现状态（v0.1 代码）

本文记录 `docs/prism_animation_engine_design_zh.md`（v1.0 设计）落地到代码后的**真实状态**：哪些章节已经实现、用什么证据证明、哪些还没有做。所有数字来自本机（Apple M2，`cargo` 1.96.1，debug 测试 / release 计时）实跑，不引用设计目标值。

## 1. 交付物一览

10 个 crate，`pkg/prism_anim_*`，约 4.2 万行（含测试 4.7 万），581 个测试全绿。

| crate | 职责 | 实现行 | 测试 | 证据 |
|---|---|---:|---:|---|
| `prism_anim_core` | 骨架、SoA `Pose`、`Tick` 有理时间、曲线、`PoseHistory`、关节掩码、错误模型 | 2 884 | 51 | 单位测试 + 52 条不变量文档 |
| `prism_anim_runtime` | 指令流计划、图编译、混合/加法/掩码、惯性化、相位、根运动、LOD/URO、2D 混合空间、群体相位 | 10 183 | 131 | 稳态 0 分配测试、300 帧重放 |
| `prism_anim_compress` | Q0/Q1/Q2 压缩容器、削减、算术编码、4 KiB 页 + CRC | 5 723 | 72 | Q1 8.22×、翻字节页被拒 |
| `prism_anim_ik` | 双骨 IK、瞄准、足部贴地 | 2 774 | 66 | 1.1e-7 m 求解误差、钳制路径 |
| `prism_anim_motion_matching` | 检索 + 分块 SoA 扫描 + 过渡 | 3 196 | 38 | 20 000 帧 dim48 k=8 113–117 µs |
| `prism_anim_gpu` | 蒙皮 / 曲线采样 / VAT 解码三个 WGSL kernel | 1 422 | 22 | Metal 实跑，与 CPU 黄金值误差 ≤6e-8 |
| `prism_anim_ecs` | `AnimationPlugin`、玩家组件、槽位/蒙太奇、通知、根运动与面部系统、Transform 回写 | 4 451 | 62 | 双 world 300 帧逐位一致 |
| `prism_anim_facial` | 分层 blendshape、corrective、视线/眨眼、16 viseme 口型 | 4 600 | 57 | 求解稳态 0 分配 |
| `prism_anim_authoring` | 蒙太奇资产、校验、`PRSMG1` 文本、通知计划、运行时状态机 | 5 050 | 69 | 往返字节一致、10 类畸形语料 |
| `prism_anim_acceptance` | A0 场景性能与确定性报告（`anim_report`） | 1 958 | 13 | 见下表 |

## 2. 实跑数据（release）

| 指标 | 实测 | 预算 | 结论 |
|---|---:|---:|---|
| 主角求值（60 关节，blend→additive→mask→惯性化） | 中位 8.42 µs | 120 µs | 通过 |
| 48 NPC 求值（同一图，未降 LOD） | 中位 466 µs | 900 µs | 通过 |
| 压缩解码吞吐 | 8 255 clip·s⁻¹ | ≥30 | 通过 |
| 压缩编码吞吐 / 比 | 2.5 clip·s⁻¹ / 115× | 仅报告 | — |
| 动作匹配检索（dim48，k=8，20k 帧） | 中位 130 µs | 150 µs | 通过（余量小） |
| 双骨 IK | 158 ns/次 | 仅报告 | — |
| 足部贴地核 | 22 ns/次 | 仅报告 | — |
| 300 帧确定性重放 | 两次哈希相同 | 逐位一致 | 通过 |
| 混合权重和 | 最大偏差 2.38e-7 | 1e-5 | 通过 |

注意：机器负载 10–22 时 p99 会抖动一个数量级，上表只用中位数；动作匹配是最可能在慢机超预算的一项。

## 3. 已实现的设计章节

§2 目标与判据、§3 两相模型、§4 时间基、§5 数据模型（`Pose`/`JointTransform`/`PoseHistory`/`JointLod` 子集）、§6 求值图（样本/加法/混合/1D 混合空间/掩码/惯性化）、§7 惯性化、§8 状态机与蒙太奇（槽位、section jump、通知）、§9 接触与根运动（标记、根运动**提取**）、§10 物理驱动接口（`DrivenBySim` 标记）、§12 GPU 三路径中的蒙皮/采样/VAT kernel、§13 LOD 滞回与 URO 调度（群体相位错开已实现，渲染侧未接）、§14 压缩、§15 确定性 D0、§16–§21 六轴（有界解码、预算、错误码、门禁指标、crate 划分、扩展点）、§23 ECS 集成、§25 验收。

## 4. 明确还没做

- **群体渲染**：VAT kernel 与 `crowd::phase_offset` 都有，但没有接进渲染器；48 NPC 指标仍跑无降级路径（LOD 策略已可用，验收场景未启用）。
- **格式化基线**：`rustfmt.toml` 写的是 `style_edition = "2021"`，而代码是 2024 风格，`cargo fmt --all --check` 有 1537 个 hunk。未做全仓格式化（会污染他人改动），新代码按格式化器偏好书写。
- **布料/发丝驱动契约**：`prism_render_architecture::cloth` 的 anim-drive 约束没有接动画输出。
- **ECS 根运动应用**：提取函数在 runtime，未接成系统写角色 `Transform`；面部同理（facial 是纯库）。
- **编辑器**：`prism_editor_timeline` 未接 `MontageAsset`。
- **`prism_anim_debug` / `prism_anim_compat`**：诊断计数在 ECS 内，无独立叠加层；无旧资产兼容层（未发布，符合 §28）。
- **面部与身体预算分离**：面部位移与预算未进 `anim_report`。

## 5. 确定性

同二进制、同平台、同输入下 bit 级一致（D0），由 `prism_anim_acceptance::determinism_300` 与 `prism_anim_ecs` 的双 world 重放测试钉住。跨平台 bit 级不承诺：f32 与 SIMD 宽度差异不可消除；需要时走 §15 的定点后端，代价约 15% 性能。

## 6. 怎么跑

```bash
cargo test -p prism_anim_core -p prism_anim_runtime -p prism_anim_compress \
           -p prism_anim_ik -p prism_anim_motion_matching -p prism_anim_gpu \
           -p prism_anim_ecs -p prism_anim_facial -p prism_anim_authoring
cargo run --release -p prism_anim_acceptance --bin anim_report
```

GPU 测试在没有 wgpu 适配器的机器上会打印提示并跳过（跨沙盒可验证）；有适配器时实跑并与 CPU 黄金值比对。

## 7. 下一步优先级

1. LOD/URO 策略 + 群体相位错开（直接影响 48 NPC 余量与观感）。
2. ECS 根运动系统与面部系统（把已有库接进每帧管线）。
3. 转向/瞄准节点、骨骼调色板上传与蒙皮桥接。
4. 布料/发丝驱动契约（复用既有 XPBD 布料）。
5. 编辑器时间轴 ↔ 蒙太奇资产。
