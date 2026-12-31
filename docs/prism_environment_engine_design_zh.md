# Prism 环境与天气引擎设计（v1 / 单一真相 · 确定性 · 分档可验收）

> 版本：v1.14（2026-12-31）
> 适用引擎：Prism（wgpu + WESL；`pkg/` 自研层；基础 crate `no_std + alloc`）
> 状态：**PLANNED**（`prism_environment` 已建并落地 M0–M2；`prism_environment_render`/`_authoring` 未创建）。本文严格区分两类内容：
> - **既有**：已存在的代码/文档，逐条标注 `path:line`，可直接核查；
> - **设计**：本次定义、尚未落地的契约与预算，一律标 `PLANNED`，不得在 CR/验收中当作已实现。
> 关联文档：`prism_engine_design_vs_ue_unity_godot_zh.md` 附录 E.7（边界草案，本文**取代**其"如果做"假设）、`prism_volumetric_engine_design_zh.md` §9/§13/§15、`prism_water_engine_design_zh.md`、`prism_anticheat_design_zh.md`、`docs/CODE_RULES.md` §12
> 修订记录：v1.0 初稿（§0–§17）；**v1.1** 把 weather map 从真相降为视图派生（§3.7）、重算 §9.2 的 CPU 预算并补 GPU 派生与上传口径（§9.7）、补瞬态事件（闪电）的确定性表达（§11.5）、补玩法联动验收（§11.6）、补内容成本预算（§12.6），关闭开放问题 3；**v1.2** 红队外审后的契约修正——帧 ABI 74→**72 B**（`repr(C)` 对齐算术实测，§6.4/§17.1）、claim 表进 truth 且 `revision` 拆成 `step`/`cmd_seq`（§3.3/§4.2/§5.2）、点解析收敛为 core 的 `resolve_at` 且档位不得改 truth（§3.6.1）、积分器改"dt 折进常数 + 残余累加 + 滞回"（§3.5）、闪电事件补落点且块 8→12 B（§11.5）、网络通道分"表现级/判定级"（§7.2）、`tod_1024`→`tod_ms`（1/1024 单位下 50 ms = 51.2，日漂 337 s）、附加块加长度前缀实现真前向兼容（§6.4）、上限表去量纲矛盾（§8.2）、`Tainted` 补出口 `ResetToLastGood`（§4.1）、删除 `regions` feature（§6.3）；**v1.3** M0 契约冻结落地为真实代码（`pkg/prism_environment`，1512 行 + 27 测试），并把实现期发现的三个设计级事实回填：`repr(C)` 是 ABI 契约的一部分（§6.6）、区域核在边缘量化归零（§3.6.1）、`sun_elev_q16` 命名溢出改 `centi_deg`（§17.1）；**v1.4** 提前落地 M2 的「命令 + 回放 + 校验 + 摘要」切片——`command`/`validate`/`hash`/`replay` 从 PLANNED 变已实现（§6.2/§6.6），确定性判据从"部分成立"升为"单平台成立"（§0.3），新增 18 个测试（合计 45）；**v1.5** M2 落地——`profile`/`driver`/`consumers` 三个模块 + 5 场景 × 10 万 tick 黄金哈希（合计 51 测试），并把两处「代码证明文档错了」回填：表面积分量的内部分辨率必须是 1/256 mm（§3.5/ADR-012）、混合必须按到达结算而非名义时长（§4.4）；**v1.6** 性能维度从纸面转实测——新增 §9.8（Apple M2 上的 CPU 侧数字与读法）、`examples/measure.rs` 探针、两条回落守卫（§9.2 首次出现以 ms 计且带门禁的环境项）；**v1.7** 安全与健壮性从"对策表"转为"对抗测试"——20 000 例随机字节、逐位翻转、20 000 条随机命令，抓出 **4 个真实缺陷**并修复（非规范帧、保留字节可写、`surface.flags` 与数值不一致、carry 上界误报）；**v1.8** 补上"天气会自己演化"与"区域成地形"两块——新增 `machine`（4 档加权、驻留 1200–6000 tick、产出 `BlendTo`，ADR-013）与区域梯度（`blend_m` 平台+渐变带、`temp_offset_q8`、`flags.bit0` 抑制降水，ADR-014），区域块 12→16 B/槽、最大帧 196→**228 B**、state 296→**328 B**，混合规则从"取最大"改为"归一化和上限 1.0"；**v1.9** 补齐"可靠性"里最硬的一块——存档段从纸面变代码：`ENVS` + 显式字段序列 + CRC-32，315 B，逐位翻转/截断/未来版本/非法字段全部拒绝（§7.5、§13.2 V22、ADR-015）；**v1.10** 混合目标从「引用」改为「数据」——`BlendTo` 自带已解析的 `Profile`，truth 在 tick 期不再查内容表（ADR-016），由此 state 328→**352 B**、存档 v1→**v2（335 B）** 并保留 v1 只读迁移（在途过渡按当前天气结算），摘要版本 1→2 把目标纳入哈希（否则两条「当前看起来一样、下一 tick 分叉」的真相会撞哈希）；同时补 `ProfileTable`（32 槽、保留 id、越界拒绝、内容摘要），让作者内容能进真值而不能遮蔽内置档；**v1.11** 把「降级阶梯 + 看门狗 + Tainted」从纸面变代码——`health::{Health, ViewLimits, LIMITS}` 用 1100‰/850‰ 双阈值、40 tick 观察窗、2 个回升窗口、100 tick 沉降窗把 §9.4 的每一句滞回写成常量与测试，并让 `Driver` 在 `Tainted` 下只接受 `ResetToLastGood`（`ApplyError::Tainted`）；同时用测试钉死「降档只花视图、不动真值」（两个档位的 truth digest 必须逐位相同）。；**v1.13** 把「天气能变成什么」从代码常量变成数据表——新增 `system`（32 系统 × 4 边、hazard 位、10 类校验、表摘要，§12.7/ADR-019），`WeatherMachine::tick_with` 只沿声明的边走、无边则驻留不空转；并抓出真值缺口 `weather.system_id` 从未被写入（已补在混合到达处，场景 2 摘要变化），新增 V26 与 11 个测试（合计 114 个）；**v1.14** 闪电从「场景手写」变成「风暴自己打」——新增 `hazard`（许可位 + 风暴能量阈值 + 4‰/tick 峰值 + 落点在区域内 + 同种子同落点，§11.5 / ADR-020），`Driver::enable_hazards` 只在表声明 `HAZARD_LIGHTNING` 时发声（8 个新测试，合计 120）
> 数值路线：纯经典确定性数值（定点 + 整数哈希噪声），不含 AI/ML。

一句话：**天气不是渲染的一个特性，而是一个有单一真相、可回放、可分档降级的确定性状态机；视图只能读帧，不能拥有状态。**

---

## 0. 定位：这份文档要解决什么

### 0.1 它不是

| 不是 | 原因 |
|---|---|
| 一份"怎么画云"的文档 | 云的 raymarch/多散射/AVSM 已在 `docs/prism_volumetric_engine_design_zh.md` 定义，本文不重写，只规定它**消费什么输入** |
| 一份天气效果清单 | 效果是结果，本文定义的是产生效果的**状态机与契约** |
| 一次重构提议 | 本文是**权威归属**的重新划定 + 可验收的预算与门禁，包含破坏性迁移 |

### 0.2 它是

1. **归属契约**：谁拥有 time/weather/wetness，谁只能读；用编译期门禁而不是口号保证。
2. **确定性契约**：同一 `(seed, 命令序列, tick)` 必然产出同一帧；可回放、可回滚、可跨平台对拍。
3. **预算契约**：每个档位（T0–T3）有帧预算、内存上限、降级阶梯，进 CI。
4. **失败契约**：坏 profile、坏存档、丢包、超时、显存不足时的**确定行为**，而非崩溃或静默。
5. **扩展契约**：新天气、新区域、第三方扩展如何接入而不破坏 ABI 与确定性。

### 0.3 三条判据（本文是否成立，只看这三条）

| 判据 | 判据形式 | 当前 |
|---|---|---|
| **归属** | 删掉 `prism_environment` 后，render/audio/physics/AI 四个消费者**编译失败**，而不是静默用默认值 | 不成立（消费者根本不存在） |
| **确定性** | 给定 `(seed, 命令序列)` 跑 10 万 tick，帧哈希在两个平台、两次运行完全一致 | **单平台成立**（v1.4）：`replay()` 1 万 tick 两次运行 digest 逐位相同，分歧能定位到首个 tick（`first_divergence`）；跨平台与真机对拍仍未做（需 M6） |
| **预算** | T0–T3 每档有 p99 帧成本与显存上限，CI 有门禁；不达标即降级而非掉帧 | **部分成立（v1.6）**：CPU 侧有实测与两条门禁（§9.8：tick 7.8 ns、发布 72 ns/帧，阈值 20 µs 抓结构性退化）；GPU 侧与真机 p99 仍无，降级阶梯只有设计 |

> **M0（v1.3，2026-12-31）只冻结了内存与 ABI 形状**：state 352 B（v1.10 起含混合目标）、frame 72 B、块目录与拒绝矩阵已成代码并被测试锁死。上表三条判据的成立仍要等 M1–M3（命令/回放、消费者接入、真机预算）。

---

## 1. 事实基线（2026-12-31 盘点）

> 本节是**既有**内容，用于说明"从哪里出发"。任何一条与本表不符的实现，以代码为准并回改本表。

### 1.1 可直接复用的资产

| 资产 | 位置 | 规模 | 复用方式 |
|---|---|---|---|
| 天气数值内核（CPU 金标） | `pkg/prism_render_architecture/src/volumetric/weather.rs` | 885 行 / 19 单测 | **迁出**到 `prism_environment/src/weather/`，去掉 render 类型依赖 |
| GPU 孪生 + 对拍 | `pkg/prism_volumetric_gpu/`（10 个天气 kernel，26 条天气断言） | 约 1.7k 行 | 保留；改为对 `prism_environment` 的 golden 向量做 parity |
| 宏观气候/生态耦合 | `pkg/prism_world_sim/src/weather.rs` | 569 行，`no_std`，0 个 f32 | 保留为**宏观权威**（Climate），通过适配器下行 |
| 大气/天空 LUT | `pkg/prism_render_shading/src/gi/sky_lut/`、`pkg/prism_render_scene/src/shading/sky/` | 26 文件 2359 行 | 保留，作为 `EnvironmentFrame` 的消费者 |
| froxel 体积雾 | `pkg/prism_render_shading/src/gi/volumetric_gi/` | 1399 行 | 保留，消费 frame 的 fog 通道 |
| 云体渲染 | `pkg/prism_render_scene/src/shading/volumetric_clouds/` | 13 文件 6760 行 | 保留，`settings.weather` 改为由 frame 填充，不再手填 |

### 1.2 必须修的既有缺陷

| 编号 | 缺陷 | 证据 | 影响 |
|---|---|---|---|
| D1 | 天气状态机落在 render crate，与"render 不拥有 weather"直接冲突 | `weather.rs` 在 `prism_render_architecture`；E.7 判词见 `docs/prism_engine_design_vs_ue_unity_godot_zh.md:941` | 归属不可验证，任一渲染重构都会动到玩法状态 |
| D2 | 没有生产者：`publish_weather` 只在测试里被调用 | `pkg/prism_render_scene/src/shading/volumetric_clouds/settings.rs:238`，调用点仅在 `extract.rs` 测试 | 运行时永远不会推进天气 |
| D3 | 两套同名 `WeatherField` 互不相识 | render `f32` 版 vs `prism_world_sim` 整数版；`prism_render_scene` 不依赖 `prism_world_sim` | 玩法与表现可能永远不一致 |
| D4 | 第四通道语义冲突 | `pkg/prism_render_scene/src/shading/volumetric_clouds/abi.rs:72-86` 注为 ground wetness；`pkg/prism_render_architecture/src/volumetric/weather.rs:5` 注为 wind disturbance | 接水/音频那天必然出错 |
| D5 | 消费者为零 | `SoundscapeState` 无 weather 字段（`pkg/prism_audio_procedural/src/soundscape/state.rs:33-37`）；`wetness::step_moisture` 收裸 `f32` 无来源 | "天气"目前只是渲染自嗨 |
| D6 | GPU 对拍在 CI 是假绿 | 无 adapter 时直接 return（`pkg/prism_volumetric_gpu/tests/blend_state_parity.rs:45-50`）；CI job 为 `ubuntu-latest` | 10 个孪生的通过没有 CI 证据 |
| D7 | `EnvironmentState`/`WeatherProfile`/`WeatherTimeline` 全仓 0 命中 | — | 只有类型名，没有 schema |

### 1.3 结论：需要新建多少

| 部分 | 估算 | 说明 |
|---|---|---|
| 迁移既有数值内核 | 约 900 行 | 主要是去依赖 + 定点化改造，不重写算法 |
| 新建 core（状态/命令/帧/校验/回放） | 约 4500–6000 行 | 含 `text/unit` 与 `text/integration` |
| 新建 render 绑定 | 约 1200–1800 行 | 帧 → GPU buffer、通道语义、tier 降级 |
| 新建 authoring | 约 2500–3500 行 | profile schema、曲线求值、预览、导出 |
| 门禁与基准 | 约 800 行 + CI 配置 | trybuild、golden replay、per-tier bench |

> 上表是**估算**（人日级别：core 6–9 人周，render 2–3 人周，authoring 4–6 人周），不是承诺；以 §15 里程碑的 exit criteria 为准。

---

## 2. 十条铁律（可检查，不可协商）

违反任一条即视为设计缺陷，CI 或 review 必须拒绝。

| ID | 铁律 | 检查手段 |
|---|---|---|
| **I1** | **单一真相**：`EnvironmentState` 是 time/weather/surface 的唯一可变状态；其他 crate 只能持只读 `EnvironmentFrame` | 编译期：`EnvironmentState` 的字段 `pub(crate)`，外部只能经 `EnvironmentDriver` 变更；trybuild 断言无法构造 |
| **I2** | **视图无状态**：render/audio/physics/AI/VFX 不得缓存上一帧的天气值用于推进逻辑 | review checklist + 代码搜索（禁止在视图 crate 出现 `last_*` 天气字段） |
| **I3** | **真值无浮点**：`prism_environment` 核心 0 个 `f32`/`f64`；定点/整数，溢出饱和并计数 | CI：`grep -rn "f32\|f64" pkg/prism_environment/src` 为空；`#![deny(clippy::cast_precision_loss)]` |
| **I4** | **真值无平台依赖**：core 不依赖 std/时间/随机/文件/GPU；seed 显式传入 | `no_std` + 依赖白名单（`cargo tree` 断言） |
| **I5** | **确定性可证**：同 `(seed, 命令序列)` → 同帧哈希，跨平台一致 | golden replay：10 万 tick 哈希入库；CI 双平台比对 |
| **I6** | **过渡不是效果**：blend/transition 是 truth 的一部分（有 tick、有进度），可被回放重放 | transition 字段进 `EnvironmentState`；replay 断言中间态哈希 |
| **I7** | **命令即事务**：一条命令要么整体生效，要么完全不变；失败返回原因，绝不半应用 | 实现：`validate → apply_to(copy) → commit`；单测覆盖每条拒绝路径 |
| **I8** | **禁静默降级**：任何降级（画质、精度、频率）必须通过 `EnvironmentHealth` 上报并可观测 | 计数器 + 日志；降级路径有单测 |
| **I9** | **输入皆敌**：profile/存档/网络包均视为不可信，先验长度/范围/单调性再分配 | fuzz + 上限常量表（§8） |
| **I10** | **预算先行**：新增通道/区域/扩展前先声明成本与档位矩阵，未进预算不得合入 | 设计 review：§9 表必须同步更新 |

---

## 3. 真相模型：三层与双层权威

### 3.1 三层数据流（单向）

```
            ┌──────────────── 命令（仅此一路写入）────────────────┐
            │  SetTimeOfDay / SetWeather / PushProfile / BlendTo │
            │  SetOverride(authoring) / ClimateAnchor(下行)       │
            └───────────────────────┬───────────────────────────┘
                                    ▼
        ┌──────────────────────────────────────────────┐
        │  prism_environment::EnvironmentState (truth) │  定点、可哈希、无堆
        │  clock · weather · transition · surface · media│
        └───────────────────────┬──────────────────────┘
                      固定步推进（50 ms / 20 Hz）
                                ▼
        ┌──────────────────────────────────────────────┐
        │  EnvironmentFrame（不可变、版本化、按帧发布）  │  唯一跨 crate 通道
        └───┬───────────┬───────────┬──────────┬────────┘
            ▼           ▼           ▼          ▼
         render      audio      physics      AI/VFX
       （只读消费，各自插值，不写 state）
```

**关键约束**：图中从下往上的箭头**不存在**。任何视图想改变天气，只能提交命令，由 driver 校验后写入 truth。

### 3.2 双层权威：宏观与中观，方向固定

仓库已有一套完整的宏观气候/生态链（`climate → vegetation → weather → river → route → erode → transport → ecology`，见 `pkg/prism_world_sim/src/weather.rs`）。它不是要被替换的对象，而是**上一层权威**。本文定义两层，方向严格单向：

| 层 | 权威 | 时间尺度 | 拥有 | 消费者 |
|---|---|---|---|---|
| **宏观 ClimateTruth** | `prism_world_sim`（既有） | 天～季（`tick % cycle_ticks`） | 气候带、Storm/Drought/ColdSnap 事件、生态/水文影响 | 玩法、生态、AI 战略层 |
| **中观 WeatherTruth** | `prism_environment`（本文新建） | 10 分钟～24 小时 | 天气系统、过渡、风、地表湿度/积雪/结冰、能见度、雾/霾 | render/audio/physics/AI 战术层/VFX |

**下行接口（唯一方向）**：

```rust
/// 宏观层 → 中观层的边界条件。由同时依赖两层的适配层（`prism_world_runtime`）生成，
/// 因此 `prism_world_sim` 不依赖 `prism_environment`，也不产生依赖环。
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ClimateAnchor {
    pub regime: ClimateRegime,   // 气候带：Temperate/Arid/Polar/Tropical…
    pub season_q8: u16,          // 0..=256，季节相位
    pub event: Option<ClimateEvent>, // Storm/Drought/ColdSnap + 剩余 tick
    pub temp_bias_q16: i32,      // 宏观温度偏置（摄氏 Q16.16）
}
```

**上行只走查询**：玩法问"路面是否结冰""能见度多少米"，读 `EnvironmentFrame`，不写。

`ClimateAnchor` 不是新词汇表，而是既有枚举的投影（v1.2 补：否则两套气候词汇会各自漂移）：

| `prism_world_sim` 既有 | `ClimateAnchor` 字段 | 映射 |
|---|---|---|
| `Season`（`pkg/prism_world_sim/src/climate.rs:97`） | `season_q8: u16` | `season as u16 * 64`（四季各 64，0..=256 覆盖整年） |
| `Biome`（`pkg/prism_world_sim/src/biome.rs:92`） | `regime: ClimateRegime` | 一一映射表 + **变体全覆盖单测**（新增变体必须同时改两边，否则编译不过） |
| `WeatherEventKind{Drought,ColdSnap,Storm}`（`pkg/prism_world_sim/src/weather.rs:128`） | `event: Option<ClimateEvent>` | `ClimateEvent { kind, remaining_ticks: u32 }`，剩余 tick 直接沿用宏观层 |

**为什么不是单层**：宏观层是整数 tick、天级、影响水文侵蚀；中观层需要分钟级过渡与逐帧插值，混在一起会让 `world_sim` 承担表现需求，破坏其 `no_std` 纯净度与既有测试（`text/unit/weather_river.rs` 818 行）。两层各自可测，边界只有一个 `ClimateAnchor`。

### 3.3 权威状态（草案）

```rust
// pkg/prism_environment/src/state.rs
#![forbid(unsafe_code)]

/// 时间。`tod_ms` 是"当日已过毫秒数"（0..86_400_000）。
/// 单位取毫秒而非 1/1024 秒：50 ms 固定步在 1/1024 单位下是 51.2，逐拍截断一个游戏日
/// 会漂 337 s（§5.1），而毫秒下 1× 每拍恰好 50、16× 恰好 800；86_400_000 仍 < u32::MAX。
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Clock {
    pub day: u32,
    pub tod_ms: u32,
    pub scale_q8: u16,     // 256 = 1.0×；0 表示暂停；>256 加速
    pub paused: bool,
}

/// 中观天气状态。所有 `*_q16` 都是 [0, 65535] 的 Q0.16 无量纲量，
/// 单位与量纲由访问器（`coverage()` 等）解释，禁止在结构体里塞 f32。
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct WeatherState {
    pub system_id: u16,        // 天气系统 ID（§14 注册表）
    pub phase_q16: u16,        // 系统内部相位
    pub coverage_q16: u16,     // 云量
    pub cloud_type_q16: u16,   // 层云..积雨云
    pub precip_kind: PrecipKind, // None/Rain/Snow/Sleet/Hail
    pub precip_q16: u16,       // 降水强度（Q0.16 归一化）
    pub wind_q8: [i16; 2],     // 风矢量，每轴 Q8.8 m/s（±128 m/s）
    pub temp_q16: i32,         // 气温，摄氏 Q16.16（±32768 ℃ 足够）
    pub humidity_q16: u16,
    pub visibility_m: u16,     // 0..=65535 m
    pub storm_energy_q16: u16, // 雷暴能量（驱动闪电/音频）
}

/// 过渡（I6：过渡是状态，不是效果）。
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Transition {
    pub from_profile: ProfileId,   // 16 bit
    pub to_profile: ProfileId,
    pub elapsed_ms: u32,
    pub duration_ms: u32,          // 0 表示已稳定
    pub easing: Easing,            // 枚举，无自定义曲线指针
}

/// 地表派生状态（真值，不是渲染贴图）。
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct SurfaceState {
    pub wetness_q16: u16,
    pub snow_depth_mm: u16,
    pub ice_q16: u16,
    pub puddle_q16: u16,
    pub mud_q16: u16,
    pub dust_q16: u16,
    // 积分残余：v1.2 新增。没有它们，20 Hz 下 dt 折进常数后小数部分每拍被截断，
    // 中小雨永远攒不出 wetness、小雪攒不出 1 mm（§3.5 的 S4 判据会恒为 0）。
    pub wetness_carry: u8, // 1/256 Q16 单位
    pub snow_carry: u8,    // 1/16 mm
    pub ice_carry: u8,     // 1/256 Q16 单位
}

/// 参与介质（雾/霾/云影/曝光偏置），供 render 消费。
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct MediaState {
    pub fog_density_q16: u16,
    pub fog_height_m: u16,
    pub haze_q16: u16,
    pub cloud_shadow_q16: u16,
    pub exposure_bias_ev_q8: i16,  // Q8.8 EV
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct EnvironmentState {
    pub clock: Clock,
    pub weather: WeatherState,
    pub transition: Transition,
    pub surface: SurfaceState,
    pub media: MediaState,
    pub regions: [RegionState; REGION_MAX], // §3.6
    pub claims: [ClaimSlot; CHANNEL_MAX],   // §4.2：仲裁状态属于 truth，否则回滚后分叉
    pub seed: u32,
    pub step: u64,    // 每固定步 +1，用于快照寻址与对账（不回绕）
    pub cmd_seq: u32, // 命令序号，用于同优先级 LWW
}

const _: () = assert!(core::mem::size_of::<EnvironmentState>() <= 512);
```

**规模**：`EnvironmentState` 上限 512 B（实测 352 B，v1.10 起含区域 16 B×8 与混合目标 20 B；逐字段 `offset_of!` 断言见 §13.3；快照/回滚/网络按此分配，见 §7）。`REGION_MAX = 8` 与 `CHANNEL_MAX = 8` 是**编译期常量，不做 feature gate**——v1.2 修正：feature 会改帧布局，让 golden 哈希依赖构建配置（红队 M-review 指出的 `regions` feature 已删除，见 §6.3）。

### 3.4 定点约定（为什么不用 f32 做真值）

| 规则 | 具体 | 理由 |
|---|---|---|
| 真值一律整数/定点 | `Q0.16` 用于 [0,1] 量；`Q8.8` 用于风/EV；`Q16.16` 用于温度 | 可哈希、可精确比较、跨平台位一致 |
| 乘法用宽中间量 | `(a as u64 * b as u64) >> 16`，再 `try_into().unwrap_or(saturate)` | 避免 16 位乘法溢出 |
| 累加饱和 | `saturating_add`/`saturating_sub` + 溢出计数器 | 不静默回绕（I9） |
| 除法禁止除零 | `checked_div` + 预设分母下限 | panic 在 `no_std` 里不可接受 |
| 超越函数禁用 | 概率/衰减用查表（≤256 项，线性插值）或整数近似 | 与既有 `math.rs` 的多项式近似策略一致 |
| 噪声用整数哈希 | PCG32/Wang hash + 周期表，禁止 `sin(dot)` 类浮点噪声 | 跨平台一致 |

> 既有先例：`prism_world_sim` 的 `WeatherRatio{u64,u64}` + `RATIO_SCALE=65535` 与"恒等时直接返回入参"的短路（`pkg/prism_world_sim/src/weather.rs:39`、`:68`），本设计的定点约定与之同源。

### 3.5 派生量：谁算、怎么算、谁消费

| 派生量 | 公式（离散积分，全部定点） | 写入者 | 消费者 |
|---|---|---|---|
| `wetness` | `acc: i32 = k_rain·precip − k_evap·(1−humidity) − k_runoff·w`（常数已把 50 ms 折进去，**每 tick 不再乘 dt**）；`acc` 与 `wetness_carry` 组成 24 位余数，`w += (acc + carry) >> 8`，残余写回 `carry`，钳到 [0,1] | environment | render（材质粗糙度/反射）、audio（水声）、physics（抓地力） |
| `snow_depth` | `temp < 0` 时按 `precip·snow_ratio` 累加到 `snow_carry`（1/16 mm），满 16 进 1 mm；否则按温度区间融化（正温区线性、`> 5 ℃` 全速） | environment | render（积雪遮罩/位移）、physics、AI（足迹/移动） |
| `ice` | `temp < 0 && wetness > 0.55` 时按 `ice_carry` 增长；`temp > 0` 衰减；**两个方向各带 ±2 LSB 滞回**，防阈值抖动 | environment | physics（摩擦系数）、render（高光） |
| `visibility_m` | `clamp(k_vis / (fog_density + haze·k_h), 50, 65535)`，查表实现 | environment | AI（视野半径）、audio（混响/闷化）、render（雾浓度） |
| `cloud_shadow` | 云量与太阳高度角的查表组合 | environment | render（云影 pass） |
| `exposure_bias` | 由 `sun_elevation + coverage` 查表 | environment | render（自动曝光的偏置） |

**归属明确**：这六项以前分散在 water/terrain/render 各自计算（`pkg/prism_render_architecture/src/water/wetness.rs:163-170` 收裸 `f32 rain_rate`，无来源），现在**只在 environment 里算一次**，视图只读。

### 3.6 区域化（局部天气）

AAA 的天气必须支持"这里下、那里晴"。模型：**固定网格 + 权重混合**，不是任意体积。

```rust
pub const REGION_MAX: usize = 8;
pub const REGION_CELL_M: u16 = 8; // 中心量化格：同时也是 T10 的位置泄露防护

#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct RegionState {
    pub center_cell: [u16; 2],  // 世界格索引（1 格 = 8 m，覆盖 ±524 km）
    pub radius_m: u16,          // 影响半径
    pub blend_m: u16,           // v1.8：边缘渐变带宽度（0 = 从中心二次衰减）
    pub coverage: u16,          // Q0.16，区域内覆盖度
    pub precip: u16,            // Q0.16，区域内降水
    pub temp_offset_q8: i8,     // v1.8：区域温度偏移（Q8.8 ℃，山谷更冷、城区更热）
    pub flags: u8,              // v1.8：bit0 = 区域内抑制降水（雨影/洞穴）
    pub weight: u16,            // Q0.16，0 表示槽位空闲
}
```

**v1.8 补的三件事，都是"区域从贴片变成地形"的必要条件**：

1. **渐变带 `blend_m`**：v1.7 只有二次衰减，从中心到边缘一路在变——作者无法表达"一整片高原都是雪、只有边缘过渡"。现在 `radius - blend_m` 内权重恒为 1.0（平台），带内按平方距离线性下降。权重按**平方距离**插值而不是真实距离，是为了不引入 `isqrt`（每点每区域一次开方在 `resolve_at` 热路径上不可接受），视觉差异在 8 m 格上不可见。
2. **温度偏移 `temp_offset_q8`**：没有它，"山口冷、谷地暖"只能靠两个区域硬拼，接缝处温度会跳。偏移进 `resolve_at` 后，积雪/结冰线在空间上连续。
3. **抑制位 `flags.bit0`**：雨影和洞穴里必须不下雨，但覆盖度仍是阴天。这是"局部天气"唯一一个不能靠插值表达的语义，所以它是位而不是数值。

| 规则 | 说明 |
|---|---|
| 槽位固定 | `REGION_MAX` 个槽，按 `weight` 降序稳定排序（同权重按槽位下标），保证确定性 |
| 混合 | 由 **core 的 `resolve_at()`** 计算（§3.6.1）；权重取**归一化和、上限 1.0**（v1.8 从"取最大"改过来：取最大在相邻同强度区域换位时会跳变，不限幅求和又会让"增加第三个区域"改变玩家脚下天气）；帧内 regions 块只供视图做亚像素插值，不是判定源 |
| 上限 | 超过 8 个活跃区域时拒绝新区域命令（`CommandReject::RegionCapacity`），**不静默丢弃** |
| 成本 | 每区域每 tick 常数开销；视图侧按自身分辨率调 `resolve_at` 的调用密度，**tier 不改 truth 参数** |

#### 3.6.1 点解析归 core，不归视图（v1.2 新增）

红队指出的洞：G2/G3/G5 本质是"问某一点"（能见度、积雪深度、摩擦），若每个视图各自插值，PC（8 区域）与移动端（T3，忽略区域）会对同一点给出不同答案，联机时 AI/物理/弹道全部不一致。

```rust
/// 唯一的"某点天气是什么"入口（v1.3：与 `pkg/prism_environment/src/resolve.rs` 一致）。
/// core 纯函数：无浮点、无 GPU、无视图状态、无分配。
impl EnvironmentState {
    pub fn resolve_at(&self, x_m: i32, z_m: i32) -> ScalarSet;
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct ScalarSet {
    pub coverage: u16,        // Q0.16
    pub precip: u16,          // Q0.16
    pub wind_q8: [i16; 2],    // Q8.8 m/s
    pub temp_c_q16: i32,      // Q16.16 ℃
    pub wetness_milli: u16,   // 1/1000
    pub snow_mm: u16,
    pub ice_milli: u16,       // 1/1000
    pub visibility_m: u16,
}
```

| 规则 | 说明 |
|---|---|
| 唯一性 | 同一 `(state, x, z)` 必得同一 `ScalarSet`，与档位、帧率、后端、区域块是否传输无关 |
| 权重核 | 二次衰减核 `w = (r² − d²) · 256 / r²`（**不开方**，`i64` 求距，无浮点）；多区域取**最大权重**而非归一化求和——求和会让"新增一个远处区域"改变玩家脚下的天气 |
| 边缘量化 | 权重是 `u16`，`d` 逼近 `r` 时 `(r²−d²)·256/r²` 截断为 0，即**区域边缘约 `r/256` 米内没有影响**（800 m 半径 ≈ 3 m）。这是量化而非 bug，验收时不要当成"区域没生效" |
| 进哈希 | `resolve_at` 在 3 个固定探针点（场景中心 + 两角）的结果计入帧哈希（V15），档位无关 |
| 档位只降采样 | 视图先调用 `resolve_at` 得到低分辨率标量场（如每 8/16/32 像素一次），再在屏幕空间双线性放大；T3 只是调用密度低，不是"关掉区域" |
| 门禁 | `T0` 与 `T3` 构建跑同一命令日志，truth 哈希必须逐字节相同（§13.3） |

### 3.7 高分辨率 weather map 不是状态（v1.1 修订）

v1.0 把"weather map 平流"写成 CPU 项并计入内存，这是错的。两个理由：

| 问题 | 事实 | 结论 |
|---|---|---|
| **成本不成立** | 512² 半拉格朗日平流 = 262 144 texel × 双线性 4 邻域 ≈ 2.9 M 次操作，按 3 Gops/s 估约 **0.5–1.0 ms/步**；放在 10 Hz 的 tick 上就是每 6 帧一次的尖峰 | 单帧预算里放不下，且违背 §9.4"无尖峰"；要么降分辨率，要么换位置 |
| **确定性不成立** | GPU compute 跨厂商/跨驱动不保证逐位一致；把 map 放进 truth 等于把帧哈希绑到 GPU | map 不能进 `EnvironmentState`，也不能参与回放哈希（§5.3） |

**修订后的归属**：

```text
truth（prism_environment）       标量 + 区域参数 + 事件，进哈希
        │  EnvironmentFrame（72 B 主体 + 带长度前缀的附加块）
        ▼
派生（prism_environment_render） GPU 双缓冲 weather map，从帧参数程序化生成
        │  只读、无回读、不参与任何判定
        ▼
消费（云/雾/降水 VFX/湿地反射）
```

| 规则 | 说明 |
|---|---|
| 真相只存标量 | `weather.*` + `regions[8]`，见 §3.3；map 是**函数**，不是字段 |
| 生成输入 | `(seed, tick, weather.*, regions[], wind)`，全部来自帧，天然可重放 |
| 回读禁止 | 渲染侧不得把 map 或任一 texel 回传给 core；`unsafe` 之外的 API 层直接不提供该入口（§13.3 门禁） |
| 游戏逻辑查询 | 一律走标量访问器（`coverage()/precip()/visibility_m()`），**禁止读 map** |
| 降级 | 无 GPU 或 T3：退化为 64²–128² CPU 场，仅用于视觉，不参与判定 |
| 反例（review 必拒） | 把 map 塞回 `EnvironmentState`；让 gameplay 读某个 texel；用 GPU 结果做对账 |

---

## 4. 命令与事务：唯一的写入口

### 4.1 命令集

| 命令 | 参数 | 权限 | 语义 | 幂等 |
|---|---|---|---|---|
| `SetTimeOfDay` | `day?`, `tod_ms`, `scale_q8?` | 服务器 / 编辑器 | 直接设时间；突变受 §4.4 的"最小过渡"约束 | 是 |
| `SetWeather` | `profile: ProfileId`, `blend_ms`, `priority` | 服务器 / 编辑器 | 切到指定 profile，可带过渡 | 否（带 `cmd_seq`） |
| `PushProfile` | `profile: ProfileRef`, `mode: Replace\|StackTop` | 服务器 / 编辑器 | 注册/覆盖 profile；`StackTop` 用于剧情临时覆盖 | 是 |
| `BlendTo` | `profile`, `duration_ms`, `easing`, `priority` | 服务器 / 编辑器 | 显式过渡；不可短于该 profile 的最小过渡时长 | 否 |
| `SetOverride` | `channel`, `value`, `ttl_ms` | **仅 authoring feature** | 调试/预览用通道覆盖，带 TTL，优先级最高 | 是 |
| `ClearOverride` | `channel` | 仅 authoring | 清除覆盖 | 是 |
| `ClimateAnchor` | `anchor: ClimateAnchor` | 适配层（内部） | 下行宏观边界条件；每 N tick 一次 | 是 |
| `SetPaused` | `bool` | 服务器 / 编辑器 | 暂停时间推进（天气冻结但视图可继续插值） | 是 |
| `ResetToLastGood` | 无参 | 服务器 / 编辑器 | `Tainted` 状态的唯一出口：从 ring 内最近 good 快照恢复，清空全部 claim，`step` 继续递增 | 是 |

**禁止的命令**（显式设计，不是遗漏）：`SetWetness`/`SetSnow`/`SetVisibility`。这些是派生量，只能通过天气/温度间接产生；authoring 需要预览时用 `SetOverride`，且不进存档、不进网络。

**实现状态（v1.10）**：九条命令全部落地于 `pkg/prism_environment/src/command.rs`；`PushProfile` 不进真值，改为 `profile::ProfileTable`（32 槽，见 §6.2）——命令面只保留能落到 truth 的写入。三条实现期的语义决定：

1. `ResetToLastGood` 必须经 `apply_with_snapshot(state, cmd, Some(&snapshot))`；无快照时返回 `ApplyError::NoSnapshot` 而不是"成功但什么都不做"——静默成功会让 `Tainted` 状态永远出不去。
2. 拒绝路径不推进 `cmd_seq`，且不写任何字段。这条有测试直接断言拒绝后 `state_digest` 与初始态相等，因为"拒绝了一半"是最难查的一类状态污染。
3. **`BlendTo` 携带已解析的目标**（v1.10，ADR-016）。命令不是"目标 id"，而是 `target: Profile` 全字段。理由是回放与内容补丁：若 tick 期才按 id 查表，一次 profile 编辑就会改变在途混合的落点，同一份命令日志也复现不出同一段天气。解析在命令构造时发生一次（`ProfileTable::blend_to` 或 `Command::blend_to`），真值从此自洽。

### 4.2 冲突与优先级

```rust
pub const CHANNEL_MAX: usize = 8; // Time/Coverage/Precip/Wind/Temp/Fog/Surface/Exposure

/// 每个通道**固定一个槽**，不是动态栈：栈会超 state 预算，且不进快照就会回滚分叉。
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ClaimSlot {
    pub active: bool,
    pub priority: u8,
    pub source: ClaimSource, // Server/Editor/Script/Override
    pub expires_tick: u32,   // 0 = 不过期（20 Hz 下 u32 ≈ 6.8 年）
    pub seq: u32,
}
```

| 规则 | 说明 |
|---|---|
| 通道级 LWW | 冲突按**通道**而非整条命令裁决，避免"改时间把天气顶掉" |
| 固定槽 | 每通道一个 `ClaimSlot`（12 B × 8 = 96 B），在 `EnvironmentState` 里，随快照/回滚/存档一起走 |
| 抢占规则 | `priority` 高者胜；同优先级 `seq` 大者胜；`expires_tick` 到点在 tick 边界清空槽位（不分配、不遍历栈） |
| 覆盖的存档策略 | `Override` 来源的 claim 永不进存档/网络（防作弊 + 防脏状态）；`Server`/`Script` 来源**必须进存档**，否则重启丢剧情天气 |
| 为什么不做栈 | 动态栈需 ≤64 项（≈1.5 KiB）超出 512 B state；不进快照则回滚后赢家可能变化，V10 不可能成立（红队 S2） |
| 拒绝显式化 | 容量满、权限不符、参数越界、过渡过短 → `CommandReject` 枚举，带原因，绝不静默 |

### 4.3 事务语义（I7）

```rust
pub fn apply(&mut self, cmd: EnvironmentCommand) -> CommandAck {
    let mut next = self.state;              // Copy，512 B
    let validated = validate(cmd, &next)?;  // 纯函数，无副作用
    apply_inner(&mut next, validated);      // 只读已校验值
    next.cmd_seq = self.state.cmd_seq.wrapping_add(1); // 命令序号：仅 LWW 用
    next.step = self.state.step;                       // 命令不改 step，step 只随固定步进
    self.state = next;                                 // 提交点：单次赋值
    CommandAck { accepted: true, cmd_seq: next.cmd_seq, .. }
}
```

要点：**单次整体赋值**提交，禁止逐字段写入 truth；`validate` 与 `apply` 分离，前者可被 fuzz 单独覆盖。

### 4.4 过渡：禁跳变的量化定义

v1.2 拆成两列：**truth 侧按 20 Hz 每 tick 限幅**（这是回放能断言的量），**视图侧按 60 Hz 每帧限幅**（这是观感能断言的量）。旧表单列 60 Hz，却要求 golden replay 断言——replay 里没有"帧"。

| 通道 | truth 每 tick 上限（20 Hz） | 视图每帧上限（60 Hz） | 最小过渡时长 |
|---|---|---|---|
| `coverage` | **0.02**（`MAX_COVERAGE_STEP` 1310） | 0.02 | 800 ms |
| `precip` | **0.02**（`MAX_PRECIP_STEP` 1310） | 0.05 | 500 ms |
| `humidity` | **0.0125**（`MAX_HUMIDITY_STEP` 819） | 0.04 | — |
| `storm` | **0.0125**（`MAX_STORM_STEP` 819） | 0.04 | — |
| `wind` | **0.25 m/s**（`MAX_WIND_STEP` 64 Q8.8） | 0.5 m/s | 1000 ms |
| `temp` | **0.25 ℃**（`MAX_TEMP_STEP_Q16` 16384） | 0.1 ℃ | 2000 ms |
| `fog_density` | —（`update_media` 派生，不混合） | 0.02 | 1200 ms |
| `exposure_bias` | —（同上） | 0.05 EV | 600 ms |
| `tod` | **未做限幅**（`SetTimeOfDay` 立即生效，M3 补） | 0.002 h | 1500 ms |

> **v1.5 修订**：本表 truth 列改为**以代码常量为准**。v1.4 的表（0.0066/0.0166/0.166/0.033）是未实现的估算值，与 `step.rs` 实装冲突；实测取 0.02/0.25 的依据是「到达时间」——覆盖率 0.79 的跨度在 0.02/tick 下 2.0 s 到齐，风 13 m/s 在 0.25/tick 下 2.6 s 到齐，再小会让"暴风来临"变成 20 s 的慢动作。第一版把风取 1/32 m/s（8 LSB），实测 418 tick≈21 s，是这条规则的直接反例。
>
> 另外：**最小过渡时长是产品期望，不是结算条件**。结算按"全字段到达目标"（§4.4 实现），名义时长更短时被限幅拉长、更长时提前到达即结束——否则会出现"准时停在目标 80%"的死状态。`tod` 的限幅仍是缺口，见 §17.5 开放问题 9。

`tod` 行是 v1.2 补的：`SetTimeOfDay` 从正午跳午夜会让 `sun_elev/azim` 直接跳 180°，天空 LUT、云影方向、曝光偏置全部瞬变，正是 §11.3 "云动影不动"要防的穿帮。因此 `SetTimeOfDay` 目标是**未来时刻**时走 `BlendTo` 语义，`tod_ms` 按上表速率推进；"立即设"只在 `paused` 或编辑器预览下允许。

实现：truth 按固定步推进 transition 进度并逐 tick 限幅；视图插值用**带限幅的 Hermite**（`clamp` 到上表斜率），因此"跳变"在两层都被堵死。上表是**验收标准**：golden replay 断言 truth 列，观感回归断言视图列。

### 4.5 反模式（review 必拒）

1. 视图 crate 里出现 `weather_accumulator`、`last_coverage` 之类的推进状态（I2）。
2. 直接改 `EnvironmentFrame` 的字段再往下传。
3. 用 `Instant::now()` 或帧 delta 推进天气（时间必须来自 `Clock`）。
4. 在 `no_std` core 里 `unwrap()` 一个可能失败的解析。
5. 为"临时调试"绕过命令直接写 state（用 `SetOverride` 替代）。

---

## 5. 时间、确定性与回放

### 5.1 时钟模型

| 量 | 值 | 说明 |
|---|---|---|
| 固定步长 | `DT_MS = 50`（20 Hz） | 天气不需要 60 Hz 推进；视图按 60 Hz 插值 |
| 时间倍率 | `scale_q8`：0（暂停）、256（1×）、可到 4096（16×） | 加速只影响 `tod_ms` 增量，不影响 tick 数；毫秒下每拍 = `50 × scale/256` 恒为整数（1× 50、16× 800），无累积误差 |
| 天体时间 | `tod_ms` → 太阳/月亮方位角 | 由纯函数 `sun_dir(day, tod)` 计算，查表 + 定点三角 |
| 气象时间压缩 | 天气系统推进用 `weather_dt = dt × compress_q8`，默认 64× | 让"一场雨"在 30 分钟内走完，同时玩法时钟仍是真实速率 |
| 暂停 | `paused` 只停 truth，视图继续插值到目标 | 暂停时天气不突变（不"冻住又跳"） |

**为什么 sim 是 20 Hz 而 view 是 60 Hz**：中观天气的时间常数在分钟级，20 Hz 已远超需要；降低 CPU 与网络成本，且 50 ms 的整数 dt 让定点积分精确（`dt_ms` 是整数）。

### 5.2 确定性规则清单（违反即 I5 失败）

1. 禁止 `f32/f64` 出现在 core（I3）；禁止 `std::time`、`rand`、`HashMap`、`HashSet` 迭代序。
2. 所有遍历按**索引/稳定排序**，禁止依赖指针序或哈希序。
3. 噪声/抖动一律 `hash(seed, tick, channel, region)`，无全局 RNG 状态。
4. 每固定步 `step += 1`（u64，不回绕），每接受一条命令 `cmd_seq += 1`；`step` 是快照寻址/对账键，`cmd_seq` 只用于同优先级 LWW。二者是不同字段——旧版把两者都叫 `revision`，导致"两个不同 state 共享一个 revision"与"`wrapping_add` 违反严格单调"同时成立（v1.2 修）。
5. 帧哈希：`xxh3` 或等价非加密哈希覆盖 `EnvironmentFrame` 的**规范化字节序列**——主体 + `flags` 声明的附加块（regions/flash，含各自长度前缀），含 ABI 版本与 `flags` 本身，不含 padding；块存在与否必须由哈希区分。另对 3 个固定探针点各算一次 `resolve_at` 并计入（§3.6.1 / V15）。
6. 浮点只允许出现在：视图插值、GPU 上传转换、benchmark 统计——且这些不得回流 truth。

### 5.3 帧哈希与 golden replay

```rust
pub struct FrameHash(pub u64);

/// 回放：输入 = 初始 state + 命令日志（tick, cmd）+ seed；输出 = 每 N tick 的帧哈希。
pub fn replay(initial: EnvironmentState, log: &[LoggedCommand], ticks: u64) -> Vec<(u64, FrameHash)>;
```

| 门禁 | 内容 | 频率 |
|---|---|---|
| `golden_replay` | 5 个场景 × 10 万 tick，哈希序列入库为 `.bin` | 每次改动 core 必跑 |
| `cross_platform_hash` | macOS/Metal 与 Linux/Vulkan 两侧比对 CPU 真值哈希（GPU 不参与） | CI nightly |
| `command_determinism` | 同一命令集随机顺序注入（固定 seed），断言最终 state 与 `seq` 排序一致 | 单测 |
| `transition_replay` | 过渡中途暂停/回滚再继续，哈希与直放一致 | 单测 |
| `tier_invariance` | T0 与 T3 构建跑同一命令日志，truth 哈希逐字节相同（只有视图降采样） | 每 PR |

**为什么哈希而不是快照比对**：10 万 tick × 512 B 快照不可入库；哈希序列能定位首个分歧 tick，再单独 dump 该 tick 的 state 复现。

### 5.4 快照与回滚

| 项 | 规格 |
|---|---|
| 快照 | `EnvironmentSnapshot` = `EnvironmentState`（≤512 B，**含 `claims` 槽位与三路积分残余**）；`Copy`，无分配 |
| 环形缓冲 | 默认 64 帧（约 3.2 s @20 Hz），可配到 256；每帧 512 B → 32 KiB |
| 回滚语义 | 加载快照（**含 claim 表**，否则回滚后同一命令日志的赢家可能不同）→ 重放 `step > snapshot.step` 的命令 → 强制断言哈希一致；不一致则 `EnvironmentHealth::Diverged` 并拒绝继续 |
| 用途 | 网络预测回滚、编辑器撤销、崩溃恢复 |

### 5.5 时间尺度与"一拍"的边界

| 现象 | 周期 | 由谁推进 |
|---|---|---|
| 云平流 | 秒～分钟 | environment（风场） |
| 天气系统生消/过渡 | 10 分钟～2 小时 | environment |
| 昼夜 | 24 分钟～24 小时（可配） | environment（clock） |
| 季节/气候事件 | 天～季 | world_sim（宏观） |

跨层的唯一同步点是 `ClimateAnchor`，默认每 200 tick（10 s）下行一次，带自己的 `revision`，避免宏观层每 tick 抖动中观层。

---

## 6. 架构与 crate 切分

### 6.1 依赖图（箭头 = 依赖方向，不可反向）

```
            prism_environment_authoring (std, serde 可选)
                        │  只读 core 类型 + 生成 profile
                        ▼
   prism_environment  ◀────── prism_environment_render ──────▶ prism_render_scene
   （no_std, 零依赖）             （帧 → GPU 缓冲/通道语义）        （shading 消费）
        ▲
        │ 只定义 ClimateAnchor 类型，不依赖 world_sim
        │
   prism_world_runtime（同时依赖 world_sim 与 environment 的适配层）
        ▲
        │
   prism_world_sim（既有宏观权威，不认识 environment）
```

| 规则 | 检查 |
|---|---|
| core 零外部依赖，仅 `core` + `alloc`（且 alloc 仅用于 profile 注册表） | `cargo tree -p prism_environment` 白名单断言 |
| core 不依赖任何 render/audio/网络 crate | 同上 |
| render 绑定单向依赖 core，core 不反向依赖 | `cargo tree` 环检测 |
| authoring（std）可依赖 core，core 不可依赖 authoring | 同上 |
| `prism_world_sim` 不新增对 environment 的依赖 | review + tree 断言 |

### 6.2 模块清单（core）

| 模块 | 职责 | 体量上限 | 状态（v1.11） |
|---|---|---|---|
| `fixed` | Q16/Q8.8、饱和转换、线性混合 | 100 行 | **已落地** 96 行 |
| `sun` | 日月方位（半小时间隔表 + 线性插值） | 120 行 | **已落地** 50 行 |
| `state` | `EnvironmentState` 与字段类型、尺寸/偏移断言 | 560 行 | **已落地** 463 行（v1.10 加混合目标） |
| `step` | 时钟推进、过渡混合与结算、湿度/积雪/结冰积分（含三路残余） | 550 行 | **已落地** 272 行（`clock` + `surface` 合并；v1.10 起不再查 profile 表） |
| `resolve` | `resolve_at` 点解析、区域梯度与温度偏移、能见度 | 260 行 | **已落地** 151 行（v1.8 加渐变带/温度偏移/抑制位） |
| `frame` | `EnvironmentFrame` ABI、块目录、编解码、拒绝矩阵 | 720 行 | **已落地** 692 行 |
| `machine` | 天气状态机：按种子与温度加权选择下一系统、驻留窗口、产出 `BlendTo` | 300 行 | **已落地** 149 行（v1.8；系统注册表仍 PLANNED，当前用 4 个内置档） |
| `weather/transition` | 限幅表、Hermite、进度积分 | 350 行 | PLANNED（M0 只留 `Transition` 结构与结算） |
| `weather/wind` | 风场推进、curl 扰动输入、季节风带 | 300 行 | PLANNED |
| `region` | 区域槽位、渐变、混合 | 350 行 | **已落地**（v1.8：槽位/渐变/温度偏移/抑制位分布在 `state` + `resolve`） |
| `command` | 命令类型、校验、优先级栈、事务提交 | 720 行 | **已落地** 399 行（9 条命令全部；`ApplyError` 10 变体含 `Tainted`） |
| `validate` | 不可信输入校验（范围、单调性、claim 合法性） | 450 行 | **已落地** 137 行 |
| `replay` | 命令日志、快照、回放、哈希序列 | 400 行 | **已落地** 115 行（`replay`/`digest_trace`/`first_divergence`） |
| `hash` | 整数哈希（FNV-1a）、状态与帧规范化哈希 | 220 行 | **已落地** 214 行（v1.10：摘要版本 2，含混合目标） |
| `profile` | 内置四档 + 可加载 `ProfileTable`（32 槽、id 保留区、越界拒绝、内容摘要）、过渡目标 | 420 行 | **已落地** 381 行（v1.10 加表与校验） |
| `driver` | 固定步推进、发布节奏、flash 队列、已知良好快照、天气状态机挂接、`blend_to`、`observe_cost`/`taint` | 420 行 | **已落地** 235 行 |
| `consumers` | 假消费者（render/audio 输入），证明视图只吃帧 | 200 行 | **已落地** 98 行（真实消费者在 M3/M4） |
| `snapshot` | 存档段：显式字段序列、CRC-32、版本门与迁移、范围校验 | 520 行 | **已落地** 472 行（v1.10：v2 335 B，v1 只读迁移） |
| `health` | 降级阶梯（L0–L4 限值表）、双阈值滞回、看门狗计数、`Tainted` 标志 | 320 行 | **已落地** 282 行（v1.11；遥测环仍 PLANNED） |
| `wire` | 表现级/判定级两个通道类的位打包、delta 掩码、严格解码 | 640 行 | **已落地** 618 行（v1.12：关键帧 42 B、稳态 delta 7 B、判定帧 28 B） |
| `system` | 作者拓扑：系统表、hazard 位、边校验、表摘要 | 300 行 | **已落地** 271 行（v1.13：32 槽 / 4 边 / 10 类拒绝） |
| `hazard` | 闪电调度：许可位、能量阈值、速率、落点、确定性 | 180 行 | **已落地** 146 行（v1.14：4‰/tick 峰值、区域内落点） |

> 已落地 5524 行，规划余量约 1100 行，合计与 §1.3 的 4500–6000 行估算一致；单模块超上限需在 review 里说明并拆分。

### 6.3 Feature 门控

| feature | 内容 | 默认 |
|---|---|---|
| `std` | 错误类型实现 `std::error::Error`、示例便利 | 关（引擎默认 no_std） |
| `alloc` | profile 注册表动态扩容；关时用定长槽 | 关 |
| `authoring` | `SetOverride`/`ClearOverride`、曲线求值、序列化 | 关（发布构建禁止） |
| `serde` | profile/存档序列化（仅 authoring 与 server） | 关 |

**发布构建禁止 `authoring`**：`SetOverride` 不进网络、不进存档，直接从类型层面在发布构建里不存在（而非运行时拒绝）。

**v1.2 删除 `regions` feature**：它改帧布局，会让 golden 哈希与 `cross_platform_hash` 依赖构建配置（同一份回放在不同 feature 下哈希不同），而 T 档本来就不该改 truth（§3.6.1）。区域是否随帧传输只由 `flags` bit0 决定。

### 6.4 `EnvironmentFrame` ABI

```rust
#[repr(C)]
#[derive(Clone, Copy)]
pub struct EnvironmentFrame {
    pub header: FrameHeader,     // 16 B：magic:u32, version:u8, flags:u8, _pad:u16, sim_tick:u64
    pub clock: FrameClock,       // 12 B：day:u32, tod_ms:u32, sun_elev_q16:i16, sun_azim_q16:u16
    pub weather: FrameWeather,   // 20 B
    pub surface: FrameSurface,   // 12 B
    pub media: FrameMedia,       // 10 B
    pub exposure: FrameExposure, // 2 B：EV Q8.8
    // 合计 72 B：16+12+20+12+10+2，align 8，72 是 8 的倍数故无尾部填充。
    // regions（bit0）/ flash（bit1）是主体之后的独立块，**不属于本结构体**。
}
```

> v1.2 修正（红队 S1）：v1.1 写 74 B，算术上不可能——`repr(C)` 结构体大小必须是最大对齐（8，由 `sim_tick: u64` 决定）的倍数，而 `media` 10 B + `exposure` 2 B 恰好落在 60..72，实得 **72 B**（`rustc` 实测，见下）。74 既不是 8 的倍数，也不是任何合法布局。

| 规则 | 内容 |
|---|---|
| 版本 | 帧内显式 `version: u8`（沿用 `prism_replication` 的 `MAGIC + VERSION` 惯例：`pkg/prism_replication/src/mapping.rs:28`、`pkg/prism_replication/src/replay.rs:31`） |
| 尺寸断言 | `size_of::<EnvironmentFrame>() == 72` **且**逐字段 `offset_of!` 断言（`header=0, clock=16, weather=28, surface=48, media=60, exposure=70`）——size 只是结果，offset 才是 ABI |
| 扩展块 | 主体之后按 `flags` 位升序排列；**每个块前置 `u16` 长度前缀（LE，含前缀本身）**，使旧解码器能整块跳过未知块（真前向兼容）。未知位按长度跳过；未知**版本**则拒绝 |
| 字节稳定 | 显式 `#[repr(C)]` + 全 `u8/u16/u32/u64/i16`，禁 `usize`/`bool` 裸用 |
| 尾随字节 | 先固定解码 72 B 主体，再按 `flags` 升序读块：读 `u16` 长度 → 校验 `长度 ≥ 2 && 长度 ≤ 剩余` → 按长度消费/跳过。所有已声明块消费完仍有剩余字节 → 拒绝（沿用 `pkg/prism_replication/src/mapping.rs` 的严格解码） |
| 最大帧 | `72 + (2+16×8) + (2+12×2) = 228 B`，`FRAME_MAX_BYTES = 228`（v1.8：区域块 16 B/槽）；序列化缓冲按此上界预分配 |
| 哈希 | 对版本 + 字段逐段哈希，跳过 padding；哈希算法版本独立编号 |

**附加块目录（v1.2）**

| flags 位 | 块 | 长度前缀 | 载荷 | 满载 |
|---|---|---|---|---|
| bit0 | regions | `u16 = 130` | `16 B × REGION_MAX`（§3.6 的 `RegionState`） | 130 B |
| bit1 | flash | `u16 = 26` | `12 B × FLASH_MAX_PER_TICK`（§11.5 的 `FlashEvent`） | 26 B |
| 其他 | 未知块 | 由自身前缀给出 | 整块跳过（不解析、不报错） | — |

### 6.5 与既有子系统的接缝

| 子系统 | 接缝 | 方向 |
|---|---|---|
| `prism_render_scene`（云/雾/天空） | `EnvironmentFrame → 每帧 uniform/纹理更新`；`settings.weather` 由帧填充（替换 `publish_weather` 测试路径，`pkg/prism_render_scene/src/shading/volumetric_clouds/settings.rs:238`） | env → render |
| `prism_render_shading`（sky LUT/froxel） | 读 `FrameClock.sun_*` 与 `FrameMedia` | env → render |
| `prism_audio_procedural` | `SoundscapeState` 增加 `weather/precip/wind/visibility` 字段，来源为帧 | env → audio |
| `prism_physics` | 查询 `surface.ice/wetness` 与 `wind`；不写 | env → physics |
| AI 感知 | 查询 `visibility_m` 与 `precip` 修正视野/听觉 | env → AI |
| `prism_world_sim` | `ClimateAnchor` 下行；上行只读 | 双向**分类型**单向 |
| `prism_replication` | 命令走 RPC 控制面、帧走瞬时快照通道、回滚进 ring | env ↔ net（§7） |
| `prism_scene`/persist | 环境不进 scene 内容真相；存档走独立 `EnvironmentSave` 段 | 单向 |

### 6.6 M0–M3 已落地（代码证据，v1.14 扩充）

`pkg/prism_environment/`：src **5524 行** + `text/unit` **2966 行** + `examples/` 289 行，零依赖、`no_std`。`cargo test -p prism_environment` → **120 passed + 1 ignored（黄金重生成）+ 1 doctest**；`cargo clippy --all-targets` → 0 warning；`cargo fmt --check` → 通过。

| 契约 | 代码落点 | 验证方式 |
|---|---|---|
| state 352 B / align 8（v1.10：16 B 区域 + 20 B 混合目标） | `src/state.rs`，9 个结构体全 `#[repr(C)]` | `const` offset 断言 + `text/unit/contract.rs` 逐字段 |
| 区域梯度：平台 + 渐变带 + 温度偏移 + 抑制位 | `src/resolve.rs`、`src/state.rs` | `weight_at` 三分支单测；`resolve_at(...) == base` 远处恒等；同点不同区域数不变 |
| 天气会自己变：4 档加权选择、驻留 1200–6000 tick、20–60 s 过渡 | `src/machine.rs` | 6 个测试：只用内置档、同种子同决策、驻留上下界、20 万 tick 内 ≥3 次变化且逐 tick 不跳、过渡期间不插手、接入 `Driver` 后仍逐位可回放 |
| 存档段 v2 335 B（v1 315 B 只读迁移）：逐位翻转/截断/尾随/未来版本/非法字段全部拒 | `src/snapshot.rs` | 8 个测试；**CRC 校验通过但字段非法也必须拒** |
| frame 72 B、块 130/26、最大 228 B | `src/frame.rs` | `size_of` / `offset_of!` 断言 + `const { assert!(FRAME_MAX_BYTES <= MAX_FRAME_BYTES) }` |
| 块长度前缀 + 未知位跳过（真前向兼容） | `FrameBundle::decode` | `unknown_flag_bits_are_skipped_not_fatal` |
| 坏 magic / 版本 / 块长度 / 尾随字节一律 `Err` | `DecodeError` 8 变体 | `bad_magic_version_and_length_are_rejected`、`a_lying_block_length_is_rejected`、`trailing_bytes_after_declared_blocks_are_rejected` |
| 点解析唯一且与区域数量无关 | `EnvironmentState::resolve_at` | `resolve_at_is_independent_of_region_count_elsewhere` + 中心/中段/边缘单调 |
| 积分器无地板 | `src/step.rs` 三路残余累加 | A3（60 s ≥ +0.3）、A4（5 min ≥ 8 mm、转晴降 ≥ 2 mm）、V17（可归零）、结冰生成与融尽 |
| 无浮点 | `src/{fixed,state,step,resolve,sun}.rs` | `core_has_no_floating_point` 逐行扫描（跳过 `//` 注释行） |
| 时钟进位 | `advance_clock` | 16× 倍率跨日 + 1 万 tick 不越界 |
| 混合目标随命令落库、tick 不查表 | `command.rs::apply` 写 `transition.target`；`step.rs::advance_transition` 只读它 | `an_authored_profile_can_be_a_blend_target_and_the_truth_stores_it`（目标表被丢弃后仍收敛到 52 000）、`the_digest_covers_the_resolved_blend_target`（1 LSB → digest 变） |
| 降档只花视图、不动真值 | `src/health.rs::LIMITS` + `Health::observe` | `degrading_the_view_never_changes_the_truth`（两个档位的 `state_digest` 必须逐位相同） |
| 滞回不会反复横跳 | `Health::observe` 的双阈值 + 沉降窗 | `oscillating_load_does_not_flap`（2000 个交替样本 → 0 次切换）、`recovery_needs_two_windows_and_is_slower_than_degrading`、`the_level_never_leaves_its_range` |
| 档位限值单调 | `LIMITS: [ViewLimits; 5]` | `limits_only_get_cheaper_as_the_level_rises`（分辨率/阴影/区域/粒子只减不增，布尔只可从真变假） |
| 闪电由风暴引起而非脚本 | `src/hazard.rs` + `Driver::enable_hazards` | `without_the_hazard_bit_the_sky_is_quiet`（10 万 tick 零次）、`a_drizzle_does_not_strike_even_with_permission`、`the_strike_rate_follows_the_declared_peak`（400 ±25%）、`a_strike_lands_inside_a_declared_region` |
| 机器只沿声明的边走 | `src/system.rs` + `WeatherMachine::tick_with` | `the_machine_walks_only_declared_edges`（10 万 tick 只出现声明过的两个 id）、`a_table_without_edges_proposes_nothing`（5 万 tick 零决策、不空转） |
| 系统身份进真值 | `step.rs` 到达时写 `weather.system_id` | `settling_a_blend_records_which_system_we_arrived_in` |
| 拓扑表可校验 | `SystemTable::validate_edges` | 悬挂边、自环、保留 id、越界 id、dwell/blend 区间、hazard 位共 10 类拒绝 |
| 位打包可逆且严格 | `src/wire.rs` 的 `BitWriter/BitReader` | `a_view_keyframe_round_trips_every_published_field`、`decoding_is_strict`（截断/尾随/版本/未知 kind/无基线 delta 全部拒绝）、`random_bytes_never_panic_the_decoder`（2 万例） |
| 判定级与权威同精度 | `JudgmentSample::from_state` | `the_judgment_frame_is_bit_exact_against_truth`、`a_view_frame_cannot_carry_judgment_precision`（帧的百米粒度被显式断言） |
| 带宽预算达标 | `examples/wire_sizes.rs` 实测 | `the_steady_state_stays_inside_the_bandwidth_budget`（五场景 ≤160 B/s、最坏帧 ≤72 B） |
| 一次慢 tick 不等于降档 | `Health::slow_ticks` | `a_slow_tick_is_counted_but_does_not_move_the_ladder_by_itself` |
| 污点只接受显式回滚 | `Driver::apply` 的 `Tainted` 门 + `reset_to` | `a_tainted_truth_refuses_commands_until_an_explicit_reset`（拒绝时 `paused` 仍为假、重置后恢复接受） |
| 可加载档案不能遮蔽内置档 | `profile::ProfileTable`（32 槽、id 保留区、越界拒绝、内容摘要） | `a_built_in_id_cannot_be_shadowed`、`duplicate_and_out_of_range_profiles_are_refused`、`the_table_is_bounded_and_ids_are_bounded`、`removal_keeps_the_table_compacted` |
| v1 存档可读且迁移不发明落点 | `snapshot::snapshot_from` 版本分派 | `a_v1_snapshot_is_migrated_and_settles_the_blend`（在途过渡 → `duration_ms = 0`） |
| 命令 9/9 条，拒绝时状态逐字节不变 | `src/command.rs::apply` | `rejected_commands_do_not_advance_the_command_counter`（坏时刻/坏过渡/坏通道三种拒绝后 digest 等于初始态） |
| 权威序：Server > Script > Gameplay；同优先级 LWW | `command.rs` + `state.rs::set_claim` | `authority_order_decides_who_wins`、`same_priority_writes_are_last_writer_wins` |
| TTL 按 tick 精确失效（无浮点计时） | `state.rs::expire_claims` | `ttl_expiry_releases_the_channel...`（ttl 5 → 恰好 5 个 tick 后释放并可被低优先级重新占用） |
| 回放是 `(seed, log, ticks)` 的纯函数 | `src/replay.rs::replay` | `replay_is_a_pure_function_of_seed_and_log`（换 seed 必须换 digest）、`ten_thousand_ticks_are_bit_stable` |
| 分歧定位到首个 tick | `replay::first_divergence` | `divergence_is_located_at_the_first_wrong_tick`（第 41 tick 翻一位 → 报 41） |
| 恢复不回退时间线 | `command::reset_to` | `reset_to_rolls_back_state_but_not_time`（字段回滚、`step` 前进）、`reset_via_command_requires_a_snapshot` |
| 不可信状态被拒绝而非"修一下" | `src/validate.rs` 的 8 个 `Violation` | `validate_rejects_values_the_state_type_cannot_forbid` |
| 摘要覆盖 claim 与命令序 | `hash::state_digest`（FNV-1a，固定字段序） | claim 进 digest；`trace_digest` 对顺序敏感 |
| 5 个场景各 10 万 tick 位稳定 | `text/unit/scenarios.rs` 的 `GOLDEN` | `five_scenarios_are_byte_stable`（重置即回归；改契约必须改常量并写修订记录） |
| 场景确实到达它声称的状态 | `each_scenario_actually_does_what_its_name_says` | 雨后有湿度、暴风能量到位、寒潮积雪、16× 跨日——黄金哈希只证明没变，不证明有意义 |
| 发布节奏固定 20:60 | `Driver::tick` + `PUBLISH_EVERY` | `frames_publish_on_the_declared_cadence`（300 tick → 100 帧，`sim_tick % 3 == 0`） |
| 闪电恰好投递一次 | `Driver::queue_flash` 保留到 publish | `a_flash_is_delivered_exactly_once`（第二次 publish 必须为 0；第三个事件被拒） |
| 混合无跳变且限幅胜过名义时长 | `step.rs::{approach_u16, MAX_*_STEP}` | `a_blend_never_jumps_and_the_clamp_beats_the_clock`（逐 tick ≤ 上限，1.5 s 名义 → 实际 2.0 s） |
| 视图只能读帧 | `consumers::{render_inputs, audio_inputs}(&FrameBundle)` | `consumers_are_pure_functions_of_the_frame`（签名即结构约束：多要一个输入就编译不过） |

实现期发现的三个设计级事实（已回填本文，均属"文档说了但代码说不行"）：

1. **`#[repr(C)]` 是 ABI 契约的一部分**：v1.2 只写了"72 B"，首次实现漏了 `repr(C)`，rustc 重排字段（探针实测 clock=232、claims=0），`offset_of!` 断言当场失败。跨进程/跨存档结构必须显式 `repr(C)`，这条已进 §13.3 门禁。
2. **区域核在边缘量化归零**：`(r²−d²)·256/r²` 在最后约 `r/256` 米内截断为 0（800 m 半径 ≈ 3 m）。不是 bug，但验收时会被误判成"区域没生效"，故写进 §3.6.1。
3. **`sun_elev_q16` 这个名字会溢出**：90° 用 Q16 需要 5 898 240，`i16` 装不下；改 `sun_elev_centi_deg`（度×100）。命名即契约，写错名字的字段最终会被写错的值填满。
4. **积雪需要一个可观测的分辨率**：物理上正确的暴雪速率是每 50 ms 约 **0.0015 mm**，即 1/256 mm 单位的 0.38 LSB。第一版用整毫米存放，`(p * 2) >> 16` 每 tick 截断为 0，A4 永远拿不到雪——而黄金哈希会把这个 bug **固化成正确**。故 `SurfaceState::snow_mm` 内部存 1/256 mm，ABI 仍出整毫米（§17.1），并加 `snow_depth_mm()` 访问器把单位差异收在一处。
5. **混合不能按名义时长结算**：1.5 s 名义时长配 0.02/帧 限幅，会在第 30 帧准时结束并把天气冻结在目标的 80%（覆盖率 42 577/55 000），且 transition 已 settled，重新下发 `BlendTo` 也接不上。改为**按到达结算**（`arrived` 全字段相等），限幅自然把时长拉长到 2.0 s——这也让 §4.4 的限幅优先于时长从一句承诺变成一条测试。
6. **闪电不能每 tick 清队列**：第一个实现每个 tick 清空未发布事件，落在两个 publish 之间的落雷被静默丢弃（编辑器里能看见、对局里没有）。改为**保留到 publish 才清**：Exactly-once 由清空点唯一保证，迟到最多一个发布间隔。

**未覆盖**（明确未做，不要在 CR 里当成已完成）：系统注册表（内置 4 档之外的可加载天气系统，`ProfileTable` 只解决"参数集"不解决"系统拓扑"）、运行时下发档案的网络通路、`health`/降级阶梯、authoring UI、**真实** render/audio/physics/AI 接入、跨平台哈希、真机 ms。因此 §0.3 的**归属**与**预算**两条判据仍不成立，**确定性**仅"单平台成立"。

**这一轮最值得记的一条**：`replay()` 的第一版把"命令按 step 排序"当成隐含前提。写成 `assert!(is_sorted(log))` 之后，非排序日志从"偶发不一致"变成"启动即失败"——确定性系统的前提条件必须显式断言，否则它会在半年后变成一条没人能复现的联机 bug。

---

## 7. 网络复制与存档

> 复用既有网络设计的三类复制原语（`docs/prism_network_design_zh.md` §7）：**权威 delta 事件流 / 瞬时状态快照 delta / RPC 控制面**。环境不另立第四类。

### 7.1 三条通路映射

| 环境数据 | 走哪条 | 原因 |
|---|---|---|
| `SetTimeOfDay`/`SetWeather`/`PushProfile`/`BlendTo` | **RPC 控制面**（可靠、有序、带回执） | 一次性命令、需权威确认、需拒绝原因 |
| `EnvironmentFrame` | **瞬时快照 delta**（不可靠、量化、丢旧帧） | 表现层高频状态，丢了下一帧补上 |
| `ClimateAnchor` | 不进网络（服务器内部） | 宏观层已在服务器 |
| 存档 | 独立段（§7.5） | 环境是瞬态仿真，但"当前天气 + 过渡进度"必须存 |

### 7.2 帧量化与带宽

**通道分级（v1.2 核心修正）**：v1.1 把 `wind` 压到 2×9 bit、`temp` 压到 12 bit，却要求"影响玩法时进确定性对账"——客户端用 8/9 bit 的量化值算弹道，服务器用 Q8.8/Q16.16 的全精度 truth 算，每个 tick 都在 `Diverged` 里打转。分级是唯一自洽的解法：

| 字段 | 级别 | 量化 | 位宽 |
|---|---|---|---|
| `day` / `tod_ms` | 表现 | 绝对 / Δ 1 s（相对 baseline） | 32 / 16 |
| `sun_elev/azim` | 表现 | 0.01° | 12 + 12 |
| `coverage/cloud_type/humidity` | 表现 | 1/255 | 各 8 |
| `fog_density/haze/cloud_shadow` | 表现 | 1/255 | 各 8 |
| `exposure_bias` | 表现 | 0.02 EV | 8 |
| `precip` | **判定** | 1/255（G1 浇灭判定沿用） | 8 |
| `temp` | **判定** | Q16.16 高 16 位（1/256 ℃，与 truth 同分辨率） | 16 |
| `wind` | **判定** | Q8.8 m/s，**与 truth 同宽、无损** | 2×16 |
| `wetness` / `ice` | **判定** | 1/255 | 各 8 |
| `snow_depth_mm` | **判定** | 1 mm（= truth 分辨率） | 16 |
| `visibility_m` | **判定** | 1 m（= truth 分辨率） | 16 |
| 区域块 | 表现 | 存在才发，`16 B × REGION_MAX` + 2 B 前缀 | 130 B |
| 闪电块 | 判定 | `12 B × 2` + 2 B 前缀 | 26 B |

| 规则 | 说明 |
|---|---|
| 表现级 | 可量化、可丢帧、可插值；误差不得进入任何判定 |
| 判定级 | G2–G5 的判定**只在服务端**用全精度 truth 计算，客户端收判定结果（命中/摩擦系数/视野半径）；客户端若要本地预测，只能用判定级字段的无损宽度，且预测仅用于表现，回执到达即校正 |
| 禁止 | 客户端用 8 bit `coverage` 反推 `visibility` 做视野判定；用 `fog_density` 的量化值算刹车距离 |
| 容差 | 判定级**零容差**（必须与 truth 位相等，否则对账失败）；表现级沿用 `pkg/prism_replication/src/quantize.rs:109` 的 `max_error()` 前置声明 + dead-band 2 LSB |

**预算（目标）**：稳态 delta ≤ 16 B/帧；表现级关键帧 ≤ 72 B；含区域块（130 B）与闪电块（26 B）的最坏关键帧 ≤ 228 B；10 Hz 发送 → 平均 ≤ 160 B/s/客户端，最坏 ≤ 2.28 KB/s。

**实测（v1.12，`src/wire.rs` 618 行 + `examples/wire_sizes.rs`）**：位打包已落地，实测比预算宽松得多，但实现过程推翻了表中两处规格。

| 项 | 目标 | 实测 | 结论 |
|---|---|---|---|
| 表现级关键帧 | ≤ 72 B | **42 B** | 达标（23 字段，含 32 bit tick/日与 14 bit 太阳高度） |
| 稳态 delta | ≤ 16 B/帧 | **7 B**（2 B 头 + 2 B tick Δ + 3 B 掩码；改一个 8 bit 字段 → 8 B） | 达标 |
| 判定级关键帧 | — | **28 B**（11 字段全精度） | 新增指标 |
| 五场景平均带宽（10 Hz） | ≤ 160 B/s | **48.9 / 53.0 / 51.1 / 52.9 / 62.4 B/s** | 达标（最省的是晴空，最贵的是 16× 跨日） |
| 单帧最坏 | ≤ 72 B | **42 B**（关键帧） | 达标 |

两处规格被实现推翻，均已修正：

1. **太阳方位角 12 bit 不成立**。方位角是 `0..=35999`（0.01°），12 bit 只有 4096 级；按有符号 14 bit 处理时 `18010 & 0x3FFF` 会截成 `1626`——一条断言就把「正南」读成了「东南」。改为 **16 bit 无符号**（高度角仍 14 bit 有符号，`±4500` 需要 13 bit，留 1 bit 余量）。
2. **判定级不能从 72 B 帧打包**。帧里 `visibility_hm` 是「百米」粒度（`pkg/prism_environment/src/frame.rs:100`），而 §7.2 要求判定级 1 m；`precip` 只有 Q0.16 高字节。也就是说客户端拿视图帧算 G2 视野/命中，天生就差最多 99 m。因此判定级帧**直接从 truth 打包**（`JudgmentSample::from_state`），测试断言 `visibility_m` 逐位相等——这不是优化，是"判定必须与权威同精度"的直接后果（ADR-018）。

另外两处实现细节：闪电计数不进视图样本（闪电走自己的块，重复携带会让"有闪电但块里没有"成为可构造的非法态，与 V19 的规范化要求冲突）；解码对未知 kind、版本不符、截断、尾随字节一律硬错，且 delta 无基线返回 `BadKind` 而不是被当成关键帧接受。

### 7.3 预测、回滚与对账

| 项 | 规则 |
|---|---|
| 时间可预测 | 客户端按 `(day, tod_ms, scale_q8)` 本地外推，无需逐帧流量；服务器在 RPC 回执里给 epoch 校正 |
| 天气不预测 | 离散系统与过渡进度只跟权威；客户端仅对连续通道插值，避免"预测出一场不存在的雨" |
| 回滚 | `EnvironmentState` ≤512 B，进 `prism_replication` rollback ring（默认 64 帧 = 32 KiB）；回滚后重放命令，断言哈希一致（§5.4） |
| 对账 | 帧哈希进"对端 hash audit"（`prism_replication::plugin::ecs` 既有机制）；不一致 → 请求关键帧 + 上报，**不**静默继续（I8） |
| 迟到命令 | 带 `cmd_seq` 与目标 `step`；过期命令丢弃并回执，绝不"补一次跳变" |
| 与既有 `prediction` 的关系 | `prism_replication::prediction` 以"每个权威变化恰好前进一个 revision"为步进约束（`pkg/prism_replication/src/prediction.rs:44-48` 的 `UnexpectedRevision`）。环境用 20 Hz 固定步 `step` 作键、不进该 ring 的逐步递进约束；回滚走本文 §5.4 的独立 ring 与重放断言 |

### 7.4 权威与反作弊边界

沿用 `docs/prism_anticheat_design_zh.md` 的核心不变量：**客户端只上行提议，结果只由权威仿真产生**。

- 客户端**不能**发 `SetWeather`（单机/编辑器/主机模式除外）；联机下这些命令只在服务器侧接受。
- 天气影响玩法（能见度/结冰/风）时必须进确定性对账范围，否则"改本地天气拿视野优势"就是作弊面。
- 参与权威的环境量**禁浮点**（`docs/prism_anticheat_design_zh.md:298`：浮点不收敛则对账失效）。

### 7.5 存档

```rust
/// 作为 prism_world_persist 的**一个 segment** 注册（不另立文件格式，v1.2 修正）。
#[derive(Clone, Copy)]
pub struct EnvironmentSaveV1 {
    pub magic: [u8; 4],          // b"ENVS"
    pub version: u8,             // segment 版本，走 MigrationRegistry 相邻 +1
    pub state: EnvironmentState, // 含 claims；profile 引用只在 state.transition（单一真相）
    pub profile_table_hash: u64, // 校验 profile 集合未被篡改
    pub checksum: u32,           // CRC-32 IEEE，沿用 persist::hash::checksum32
}
```

| 规则 | 内容 |
|---|---|
| 体积 | ≤ 1 KiB（state ≤512 B + 头 21 B + 余量） |
| 校验 | 先长度、再 checksum、最后解析；失败 → 拒绝并保留旧档，不覆盖 |
| 迁移 | 只接受**相邻 +1** 步（`v1→v2`），跳版拒绝、整链失败不留半迁移（沿用 `pkg/prism_world_persist/src/migration.rs:19`） |
| profile 缺失 | 保留**上一份有效 profile**（不静默换默认），首次启动无任何 profile 时才用内置兜底并上报 |
| 原子性 | 复用 `prism_world_persist` 的 generation + manifest 双文件提交，不自己写"临时文件 + rename"（那样只继承了 magic+CRC 一层，拿不到迁移链校验，v1.2 修正） |
| 迁移链 | 复用 `MigrationRegistry::validate` 的整链语义：非相邻拒绝、降级拒绝、每步 `validate`、失败不留半迁移（`pkg/prism_world_persist/src/migration.rs:19`） |
| 不进存档 | `Override` 来源的 claim、诊断计数、插值历史、profile 表本身（只存 `transition.target` 的解析结果） |
| 版本现状（v1.10） | **v2 = 335 B**：header 21 + clock 11 + weather 25 + transition 33（含 20 B 目标）+ surface 15 + media 10 + regions 128 + claims 88 + CRC 4；v1 = 315 B 仍可读 |
| v1 → v2 迁移 | v1 没有目标字段，**在途过渡按当前天气结算**（`duration_ms = 0`），不发明落点、不改变玩家所见；迁移后立刻是规范 v2 状态 |
| 必须进存档 | `Server`/`Script` 来源的 claim（否则重启即丢剧情天气，玩家可见） |

---

## 8. 安全：输入皆敌

> 只覆盖能到达本系统的攻击面：本地文件（profile/存档/模组）、网络包、以及"合法但恶意"的配置。不涉及自建密码学（复用 `prism_replication::security`）。

### 8.1 威胁与对策

| ID | 威胁 | 攻击面 | 对策 | 残余风险 |
|---|---|---|---|---|
| **T1** | 恶意 profile 导致解析崩溃/OOM | 本地文件、模组包、服务器下发 | 结构化解析 + §8.2 上限 + 两阶段提交 + fuzz | 合法但极端 profile 仍可能拖慢首帧（有上限） |
| **T2** | 时间轴求值无限循环/指数开销 | profile | 时间轴是**数据不是脚本**：有序关键帧 + 二分查找 O(log n)，无表达式求值 | 无（非图灵完备输入） |
| **T3** | NaN/Inf 污染真值 | 外部数值 | core 无浮点天然免疫；authoring 解析层 `is_finite` 拒绝 | 无 |
| **T4** | 定点溢出/回绕 | 内部 | 宽中间量（u64/u128）+ 饱和 + 溢出计数；debug `checked_*` | 无（可观测） |
| **T5** | 伪造网络命令改天气（作弊） | 客户端 → 服务器 | 服务器唯一接受者；RPC 鉴权 + 限流（§8.2 令牌桶） | 服务器被攻破则全失守（与安全根一致） |
| **T6** | 脏/篡改存档 | 本地文件 | magic + version + checksum32 + 长度 + 范围校验；失败保留旧档 | CRC-32 只防损坏，不防签名级篡改（如实标注） |
| **T7** | 热重载半应用 | 编辑器/服务器 | 解析 → 校验 → 原子替换；失败保留旧 revision（`docs/prism_asset_design_zh.md:307`） | 无 |
| **T8** | 模组/脚本越权 | 扩展 | profile 是**纯数据**；若由脚本生成，脚本走既有三档沙箱（`docs/prism_script_design_zh.md:413`：默认 Sandboxed，无 fs/网络，fuel + 内存页上限） | 宿主授予能力则越权（文档禁止） |
| **T9** | 资源耗尽 DoS | 网络/脚本 | 区域槽位上限 + 命令令牌桶（4 条/s，突发 8）+ 每 tick 命令数上限 | 无 |
| **T10** | 时序侧信道泄露玩家位置（区域跟随玩家） | 网络 | 区域中心按 AOI 粗粒度量化（≥8 m），不随玩家精确移动 | 低（可接受的观感代价） |

### 8.2 上限常量表（写进代码常量并单测）

| 常量 | 值 | 理由 |
|---|---|---|
| `MAX_PROFILE_BYTES` | 1 MiB | 单个 profile 上限，超限直接拒绝，不读入内存 |
| `MAX_REGISTRY_BYTES` | 4 MiB | **注册表总额**（v1.2 新增）：`MAX_PROFILES × MAX_PROFILE_BYTES` 若各自独立可达 512 MiB，与 T9 的"不 OOM"直接矛盾；逐条大小共享这个总额 |
| `MAX_TRACKS` | 32 | 对齐 §12.6 的"≤8 轨道 × 32 帧"；256 条轨道 × 4096 帧 ≈ 8 MiB/档，超单档上限 |
| `MAX_KEYFRAMES_PER_TRACK` | 1024 | 二分 O(10)；32×1024 才装得进 1 MiB |
| `MAX_PROFILES` | 512 | 注册表条目数上限（受 `MAX_REGISTRY_BYTES` 共同约束） |
| `MAX_REGIONS` | 8 | 编译期常量，**不可配**；区域是否随帧传输由 `flags` bit0 决定（§6.3） |
| `MAX_COMMANDS_PER_TICK` | 16 | 防命令洪泛 |
| `MAX_ACTIVE_CLAIMS` | 8 | = `CHANNEL_MAX`，每通道一个槽（§4.2） |
| `MAX_REPLAY_TICKS` | 10_000_000 | 防跑飞（约 5.8 天 @20 Hz） |
| `MAX_FRAME_BYTES` | 256 | ≥ `FRAME_MAX_BYTES`(196)；反序列化前先验长度 |
| `MAX_SAVE_BYTES` | 4 KiB | 存档上限 |

超限返回结构化错误（形如 `ResourceLimit{resource, requested, limit}`，沿用 `pkg/prism_asset_container/src/format.rs:152`），**不 panic**（`docs/CODE_RULES.md:133`：库代码不主动 panic）。

### 8.3 校验顺序（永不"先分配后校验"）

1. **长度**：字节数 ≤ 上限，否则拒（不解析）。
2. **魔数/版本**：`MAGIC + version` 在支持列表内，否则拒（fail-closed，不猜测）。
3. **校验和**：存档/整包先验 `checksum32`。
4. **结构**：计数、索引、偏移全在界内（`get()` 而非索引 panic）；拒绝尾随字节。
5. **语义**：范围、单调性（关键帧时间严格递增）、单位一致。
6. **容量**：注册表/槽位/栈未满。
7. **提交**：全过才写 state；任一步失败 → `CommandReject`/`LoadError`，状态不变。

### 8.4 fuzz 与不变量测试

| 目标 | 工具 | 断言 |
|---|---|---|
| profile 解析 | `cargo-fuzz`（nightly，≥10 分钟） | 不 panic、不 OOM、不超时；失败样本入库 |
| 存档迁移链 | proptest：任意 v1 → v2 → v3 | 迁移后字段在值域内；跳版被拒 |
| 命令注入 | proptest：随机命令序列 | 任意序列后满足 §13.2 全部不变量 |
| 回放哈希 | 固定语料 × 随机截断 | 截断点回滚重放与直放同哈希 |

**M2 已落地的对抗测试**（`pkg/prism_environment/text/unit/fuzz.rs`，确定性 xorshift，无 `rand` 依赖，失败可凭种子复现）

| 测试 | 规模 | 断言 |
|---|---|---|
| `decoder_never_panics_on_arbitrary_bytes` | 20 000 例 × 长度 0..320，一半强制写魔数 | 任意字节只返回 `Err`，不 panic（panic = 对端可打崩服务端） |
| `decoder_rejects_every_single_bit_flip_of_a_valid_frame` | 合法帧 72 B × 8 bit 全翻 | 已接受的帧必须**规范**（重编码逐字节相同）且**幂等**（再解码同状态） |
| `random_command_streams_never_break_the_invariants` | 20 000 条随机命令 + 随机 tick | 接受则 §13.2 全部不变量成立；拒绝则状态逐位不变（含 `cmd_seq`） |
| `every_channel_index_is_either_claimed_or_rejected` | 256 个线缆字节 | 0..8 生效、9..255 返 `BadChannel`，不越界索引 |
| `extreme_values_saturate_instead_of_wrapping` | 5 000 tick 满载降水 + −400 ℃ | 不变量成立、湿/冰 ≤ 1000、雪不回绕 |
| `precipitation_kind_follows_temperature_without_flapping` | −200..400 ℃ | 分类器纯函数、输出恒在 0..=3 |

**这一轮抓出的 4 个真实缺陷**（都在同一天修掉，值得记下来，因为它们都是"文档说有、代码没兜住"）

1. **同一状态有两种合法编码**：`flags=REGIONS` 配全零权重的区域块（或 0 长度的闪电块）能被解码成与 `flags=0` 等价的状态，重编码却丢掉该块 → 状态摘要/签名对不上。修：声明的块必须至少有一条有效条目，否则 `BadBlockLength`。
2. **保留字节可写**：帧与三个子块的 `reserved` 从不校验，对端可写任意值且解码通过，重编码归零 → 又一种非规范形。修：非零即拒。
3. **`surface.flags` 可与数值互相矛盾**：位 0/1 声称"有积水/有冰"，而 `puddle`/`ice_milli` 为 0，或反之。视图按位读、玩法按数值读，同一帧两种事实。修：解码时按数值重算，不一致即拒。
4. **不变量误报**：§13.2 原写"carry ≤ 200"，但 carry 是 `acc % 256`，合法值域 0..=255——随机命令测试在第 111 步就撞上，说明这条不变量会对正常状态报错（反向的"测试假阳性"，同样危险）。修：改为"饱和时 carry 必须为 0"（V20）。

> 这四条没有一条是"攻击者很聪明"，全是内部一致性没人验。**结论：对抗测试的价值不在发现漏洞，在于强迫每一条不变量都有可执行定义。**

### 8.5 `unsafe`、依赖与文档门禁

- core 与 render 绑定均 `#![forbid(unsafe_code)]`；地基层零 unsafe（`docs/CODE_RULES.md:124`）。
- core **零第三方依赖**（`core` + 可选 `alloc`）；`serde` 只在 authoring/server feature 下出现。
- 新增依赖过 `cargo-deny`（`deny.toml` + `.github/workflows/dependencies.yml` 既有强制审计）。
- crate 根 `#![deny(missing_docs)]`，`cargo doc -D warnings`（`docs/CODE_RULES.md:154`）。
- 不自建密码学；网络加密复用既有 provider。

---

## 9. 性能：分档预算与降级阶梯

> 所有数字为**设计目标（design target）**，需目标硬件校准；未校准前不得写"实测通过"。云的 raymarch 预算见 `docs/prism_volumetric_engine_design_zh.md` §15，本节只给**上层**（状态 + 演化 + 地表 + 上传）预算。

### 9.1 档位定义（T0–T3）

| 档位 | 典型目标 | 输出 | 云/雾 | 天气演化 | 区域 | 降水 VFX |
|---|---|---|---|---|---|---|
| **T0** 旗舰 PC / 主机性能档 | 4090 / PS5-level | 4K | 全量：AVSM + 3 octave + 光谱 | 512² @10 Hz | 8 | 全量粒子 + 湿地反射 |
| **T1** 主流 PC / 主机 60 fps | 3060 / Series S-level | 1440p | 1/4 res + cone 6 + 2 octave | 256² @5 Hz | 4 | 减半粒子 |
| **T2** 移动高端 | 旗舰 Android / A17 | 1080p | 1/4 res + 无 AVSM + 2 octave | 128² @2 Hz | 2 | 屏幕空间雨丝 |
| **T3** 移动低端 / XR | 中端 Android / 一体机 VR | 1080p / 2×1.8K@90 | 单层 + 静态天空盒回退 | 64² @1 Hz | 0（truth 仍 8 槽，视图忽略区域） | 贴图 + 少量粒子 |

### 9.2 预算（单帧 / 单 tick，目标值）

| 项 | T0 | T1 | T2 | T3 | 说明 |
|---|---|---|---|---|---|
| 环境 tick（20 Hz，含命令） | ≤ 0.10 ms | ≤ 0.10 ms | ≤ 0.06 ms | ≤ 0.04 ms | 纯整数、无分配（v1.1 从 0.15 收紧） |
| weather map 平流（GPU 派生） | ≤ 0.35 ms | ≤ 0.20 ms | ≤ 0.10 ms | CPU 64² ≤ 0.05 | §3.7；**不进 truth、不参与哈希** |
| 帧生成 + 上传 | ≤ 0.05 ms | 同 | 同 | 同 | 72 B 主体（含附加块 ≤228 B）+ 少量 uniform；**禁止回读** |
| 云 raymarch | 见 VOL §15（1.5–3.0 ms） | 1.0–2.0 | 0.6–1.2 | 0.2–0.4 | 不重复计 |
| 云影 | ≤ 0.5 ms | ≤ 0.3 | 关 | 关 | — |
| 体积雾 froxel | 复用共享 froxel | 复用 | 降分辨率 | 关 | — |
| 本系统 GPU 增量 | ≤ 1.2 ms | ≤ 0.8 | ≤ 0.4 | ≤ 0.15 | 含上传与云影 |
| 常驻内存 | ≤ 6 MiB | ≤ 3 MiB | ≤ 1.5 MiB | ≤ 768 KiB | §9.3 |
| 网络（每客户端） | ≤ 160 B/s 平均 / ≤ 1.96 KB/s 最坏 | 同 | 同 | 同 | §7.2；全档一致（判定级零容差，不能因档位省字节） |

### 9.3 内存构成（T0）

| 项 | 大小 |
|---|---|
| `EnvironmentState` | ≤512 B（实测 352 B，按 512 B 分配） |
| 快照 ring（64 帧） | 32 KiB（可配 256 → 128 KiB） |
| profile 注册表（512 × 平均 1 KiB） | ≤ 512 KiB（只读） |
| GPU weather map（512² RGBA8 双缓冲，VRAM） | 2 MiB **VRAM**（v1.1：从 CPU 内存移出，见 §3.7） |
| 诊断/哈希历史（1024 项） | 16 KiB |
| **合计（CPU 常驻）** | **≈ 0.56 MiB**（512 B + 32 KiB + 512 KiB + 16 KiB）；T0 上限 6 MiB 的余量留给命令日志、扩展通道与 authoring 进程；VRAM 另计 2 MiB |

> v1.2 修正：v1.1 的"≈1.6 MiB"是把已迁到 VRAM 的 512² CPU map（1 MiB）仍算在 CPU 上的残留值，与 §3.7 矛盾。

### 9.4 降级阶梯（带滞回）

| 级 | 触发 | 动作（按序） |
|---|---|---|
| L0 | 正常 | 全量 |
| L1 | GPU p99 超预算 > 10% 持续 2 s | 天气 map 10→5 Hz；云影分辨率减半 |
| L2 | 仍超持续 2 s | 区域数减半；降水粒子减半；froxel 降档 |
| L3 | 仍超或显存告警 | 关 AVSM/多 octave；云影关；区域化关 |
| L4 | 极端（VR/低端） | 静态天空盒 + 单层云；天气仅改颜色与雾 |

**滞回**：回升需连续 2 个 2 s 窗口低于预算 85%；切换后 5 s 内不反向；每次切换记 `Degraded{from,to,reason}` 进遥测。

**实现状态（v1.11）**：上表已落为 `pkg/prism_environment/src/health.rs` 的 `LIMITS: [ViewLimits; 5]` 与三组常量——`OVER_PERMILLE=1100` / `UNDER_PERMILLE=850` / `OVER_WINDOW_TICKS=40`（2 s）/ `UNDER_WINDOW_TICKS=40` / `UPGRADE_WINDOWS=2` / `SETTLE_TICKS=100`（5 s）/ `SLOW_TICK_MULTIPLE=3`。三条实现期的取舍写在这里，因为它们是"看起来可以省、省了会出事"的那类：

1. **比较用整数千分比，不用浮点**：`cost*1000 >= budget*1100`。浮点比较在不同平台/优化级别下对同一输入可能给出不同分支，而档位是会被遥测和录像引用的状态。
2. **降档快、回升慢**：降档只需 40 个样本，回升要 2×40 个；这不是"保守"，是因为降档错了只是难看、回升错了是卡顿反复——两种错误的代价不对称，策略就不该对称。
3. **沉降窗从"变化时刻"起算**（`settle_until = tick + 100`），初始状态不是沉降态。第一版把初始 `since_tick` 也当基准，结果上电后头 5 秒完全不判档——这类"把哨兵值当有效值"的错，靠测试 `sustained_overload_degrades_exactly_once_per_window` 才抓到。

### 9.5 测量与门禁

| 门禁 | 内容 | 何时 |
|---|---|---|
| `truth_tick_stays_within_the_design_budget`（v1.6 已落地） | 5 万 tick，断言 < 20 000 ns/tick；阈值取实测 2 400×，只抓结构性退化 | 每 PR（`cargo test`） |
| `publish_path_stays_within_the_design_budget`（v1.6 已落地） | tick+编码 < 20 000 ns/帧，且发布节奏必须仍是 1/3 | 每 PR（`cargo test`） |
| `bench_env_cpu` | 1 万 tick 回放，断言 p99 ≤ 预算（细化版，替代上面两条粗守卫） | M3 起每 PR |
| `bench_frame_upload` | 序列化 + 上传吞吐 | 每 PR |
| `gpu_env_gate` | T0/T1 实机 p99 | nightly（需 GPU runner） |
| `mem_ceiling` | 峰值 RSS/VRAM | nightly |
| `soak_1h` | 1 小时随机命令，无泄漏/无抖动 | nightly |

**对 D6 的处置**：CI 至少接入一台带 Vulkan 的 Linux runner；无 GPU 机器上 parity 必须显式 `skipped`，**禁止"静默 return 算通过"**（`pkg/prism_volumetric_gpu/tests/blend_state_parity.rs:45-50` 的做法必须改）。

### 9.6 挂接既有预算设施（不另造一套）

| 既有设施 | 位置 | 本文如何挂接 |
|---|---|---|
| `BudgetRegistry::declare(category, budget_nanos)` | `pkg/prism_diagnostic/src/budget.rs:144`，口径示例 `docs/prism_diagnostic_design_zh.md:350` | §9.2 每项 ms 预算登记为 `env.tick` / `env.upload` / `env.cloud_shadow` |
| `VolumetricBudget`（按工作单元计数） | `pkg/prism_render_architecture/src/volumetric/mod.rs:635`；仲裁 `pkg/prism_render_architecture/src/volumetric/budget.rs:173` | 天气 map 平流与 raymarch 共用 work-unit 准入，热路径不读毫秒 |
| `TickBudget`（相位子预算 + 超预算整相位回滚） | `pkg/prism_world_sim/src/sim.rs:50`、`:137` | 直接沿用其语义：环境 tick 超预算 → 整 tick 回滚，不发布半帧 |
| `ViewLod { max_update_hz, min_resolution_scale, history_frames }` | `pkg/prism_camera_ecs/src/lib.rs:296` | 天气更新频率与云历史帧数挂这里，不各自维护 |
| `QualityTier { Server, Mobile, Desktop }` | `pkg/prism_app/src/capability.rs:248` | 不合并：它决定主循环形态，本文 T0–T3 决定画质 |

> **登记口径（v1.2）**：`BudgetRegistry` 是 per-frame nanos（`fps_120 = 8_333_000`），而 §9.2 的 `env.tick` 是 per-tick（20 Hz，每帧 3 个 tick）。登记时必须写"每帧摊销值 = per-tick × 3"，否则少算 3 倍。§9.7 的每个 ms 都要标 `per-tick` / `per-frame`。

| `QualityTier` | 可能的 T 档 |
|---|---|
| `Desktop` | T0 或 T1（由 GPU capability 探测决定） |
| `Mobile` | T2 或 T3（由显存/带宽决定） |
| `Server`（无头） | 不渲染；只跑 M0–M2 的 truth |

> 诚实标记：仓库 `tools/ci/src/commands/bench_check.rs:15` 只做 benches 编译检查，没有阈值门禁；§9.5 的门禁属**新增**。仓库也没有 DRS（`DynamicResolution` 全仓 0 命中），§9.4 只能靠固定档位切换，不能宣称"动态分辨率"。

### 9.7 测量口径与数值标记规则（v1.1 新增）

本节的每个 ms 都是目标值。要让它们变成可比较的测量，必须带**固定条件前缀**（口径来自 `docs/prism_lighting_gi_design_v19_aaa_zh.md:560`）：

`hardware=<CPU/GPU 型号> / driver=<版本> / backend=<Vulkan|Metal|DX12> / resolution=<内部>→<输出> / tier=T0..T3 / scene=<场景名+hash> / light_count=<主光+局部光> / weather=<profile id> / power=<AC|Battery>`

| 数值标记 | 含义 | 允许出现在哪里 |
|---|---|---|
| `target` | 设计目标，未测 | 设计文档、路线图 |
| `measured` | 单次实测，条件齐全 | 技术报告、CR 描述 |
| `measured-and-gated` | 实测且有阈值门禁 | 只有这种才能在 §16 写"满足" |

**带宽账本**（T0，每帧；v1.1 补）

| 项 | 量 | 备注 |
|---|---|---|
| 帧 uniform 上传 | 主体 72 B + 区域块 130 B + 闪电块 26 B = 228 B，20 Hz ≈ 4.6 KB/s | 可忽略 |
| map 生成读写 | 512²×4 B × 2 = 2 MiB/次，10 Hz ≈ 20 MiB/s | 远低于显存带宽 |
| map 采样（云 raymarch 内） | 合并计入 VOL §15 的 raymarch | 不重复计 |
| 常驻 VRAM | 2 MiB（双缓冲） | 见 §9.3 |

**采集方式**：`BudgetRegistry` 按 category 累计 → 每 60 帧输出一行 JSON（含上述条件前缀）→ CI 汇总成表。**禁止**用平均值替代 p99，**禁止**跨分辨率比价。

### 9.8 M2 实测：CPU 侧离预算还有三个数量级（v1.6 新增）

口径：`hardware=Apple M2 (8C) / os=macOS 27.0.1 / rustc=1.96.0 / profile=release / 单位=ns per op / 同机 3 轮取最小与最大`。探针是 `pkg/prism_environment/examples/measure.rs`（example 而非 criterion：这个 crate 是零依赖 `no_std`，为一次测量引入 30 个依赖不值）。

| 项 | min | max | §9.2 目标 | 结论 |
|---|---|---|---|---|
| truth tick（`clock`+`surface`+`media`，无发布） | **7.8 ns** | 8.6 ns | ≤ 0.10 ms | 占用 **1/12800** |
| tick + 1 次 `resolve_at`（玩法/哈希探针） | 15.2 ns | 36.6 ns | 计入上项 | resolve 增量 7–29 ns，与区域数线性 |
| 发布链路（tick + 每 3 tick 编码 72 B） | 72 ns/帧 | 220 ns/帧 | ≤ 0.05 ms | 下界约占 1/700；上界是负载噪声 |
| 解码 72 B（客户端接收面） | 14 ns | 69 ns | 未列 | 低于一次 cache miss 的量级 |
| 解码满帧 184 B（8 区域 + 1 闪电） | 45 ns | 93 ns | 未列 | 与帧长近似线性 |
| 10 万 tick 端到端（5 场景之一） | 1.5 ms | 8.6 ms | — | 黄金场景全套 0.24 s |

**怎么读这张表**

1. **CPU 不是瓶颈**。20 Hz truth 合计约 **156 ns/s**，占 16.6 ms 帧预算的 **0.0009%**。§9.2 里 0.10 ms 的 tick 预算是给一套比现在重得多的实现（含 CPU 侧 weather map 平流，v1.1 已删除）留的余量，不是实测值——**保留它作为契约上限**（M3/M5 会加系统与区域），但任何用"环境 tick 耗时"解释掉帧的说法都可以直接否掉。
2. **真正的成本在视图侧**，而视图侧一个 ms 都还没测：GPU map 生成（§9.2 的 0.35 ms）、云 raymarch、云影，以及消费者（音频遮蔽、AI 视野查询）都不在这张表里。这就是 §16.1「性能」仍只能写"部分"的原因。
3. **子 100 ns 的数字不可当精确值用**：同一台机器上 decode 在 14–69 ns、发布链路在 72–220 ns 之间跳，是调度与缓存噪声（同一二进制连续四次运行即可复现这个跨度）。表中给区间而不是单值，避免下一轮 review 把噪声当回归；**下界稳定、上界漂移**，判断退化请看下界或两条守卫，不要看单次上界。

**门禁（v1.6 新增，`pkg/prism_environment/text/unit/budget.rs`）**：两条 `measured-and-gated` 的粗粒度守卫——`truth_tick_stays_within_the_design_budget`（50 000 tick，断言 < 20 000 ns/tick）与 `publish_path_stays_within_the_design_budget`（断言 < 20 000 ns/帧，且发布节奏仍是 1/3）。阈值取实测的 **2 400×**，只用来抓结构性退化（引入分配、浮点、每 tick 拷贝状态），不参与性能比较。这是本仓库第一处以 ms 计的环境门禁；`tools/ci/src/commands/bench_check.rs:15` 仍然只编译 benches。

---

## 10. 可靠性：失败是确定行为

### 10.1 失败模式表

| 失败 | 检测 | 响应 | 玩家可见 |
|---|---|---|---|
| profile 损坏 | 校验失败 | 保留上一份有效 profile；`ProfileMissing` 上报 | 天气维持原状，无跳变 |
| 存档损坏 | checksum/长度 | 拒绝该段，保留旧档 | 需重设，不丢整档 |
| 网络丢包 | 序号/超时 | 关键帧补齐；命令幂等重发 | 平滑，无跳变 |
| 命令洪泛 | 令牌桶 | 拒绝并回执；状态不变 | 无 |
| tick 超时 | 看门狗（> 3× 预算） | 跳过一次演化；`SlowTick` 计数 | 推进略慢，不冻结 |
| 显存不足 | 分配失败 | 立即降一级并重试 | 画质下降，不崩溃 |
| 回滚分歧 | 哈希比对 | 请求关键帧；`Diverged` 上报；停预测 | 一次可见校正，状态正确 |
| 热重载失败 | 两阶段提交 | 保留旧 profile/revision | 编辑器提示，运行时无感 |
| 时钟漂移 | 服务器 epoch 校正 | 限速追赶（≤ 2× 正常速率） | 无跳变 |

### 10.2 健康状态与看门狗

```rust
/// v1.11 实际形状（`src/health.rs`）：档位与污点是两个独立位，不是一个大枚举。
/// 大枚举的问题是一次只能表达一个状态——"降档了且 tick 很慢"就装不下，
/// 而看门狗要的恰恰是"同时成立"。
pub struct Health {
    level: u8,          // 0..=4，只影响 ViewLimits
    settle_until: u64,  // 沉降窗
    over_streak: u16, under_streak: u16, under_windows: u8,
    slow_ticks: u32,    // SLOW_TICK_MULTIPLE 倍预算的样本数（计数，不直接降档）
    changes: u32,
    tainted: bool,      // 校验失败后置位，只有 ResetToLastGood 能清
}
```

> v1.10 之前这里是一张 `EnvironmentHealth` 大枚举（`Ok/Degraded/Diverged/SlowTick/ProfileMissing/Tainted`）。落地时发现它只能表达单状态：降档与慢 tick 同时发生时后写覆盖先写，遥测里就只剩一个事实。改为"档位 + 计数 + 污点位"三个正交量，`Degraded` 变成 `HealthEvent{from,to,reason,tick}` 事件流。

| 规则 | 内容 |
|---|---|
| 看门狗 | 单 tick 超 3× 预算记一次 `slow_ticks`（计数）；真正降档由 §9.4 的 2 s 窗口决定——"一次慢"是症状，"持续慢"才是判决，两者混用会让一次 GC 停顿掉一档 |
| `Tainted` 语义（v1.11 已落地） | `Driver::taint()` 置位后，除 `ResetToLastGood` 外一切命令返回 `ApplyError::Tainted`，且不写任何字段；重置成功即清位 |
| 隔离 | `Tainted` 禁止应用命令，唯一出口是 `ResetToLastGood`（§4.1 第 9 条命令；v1.1 只在枚举里写了名字却没进命令集，属红队 M7 的"没有出口"缺陷） |
| 最后 good 快照 | ring 内每 200 tick 一份，故障可恢复 |
| 不 panic | core 全 `Result`；视图失败只能降级/跳过，不影响 truth |

### 10.3 可观测性

| 指标 | 用途 |
|---|---|
| `env.tick_us`（p50/p99） | 性能回归 |
| `env.cmd_accepted/rejected{reason}` | 配置错误、作弊探测 |
| `env.transition_active` | 长期过渡不结束 = bug |
| `env.degrade_level` | 画质定位 |
| `env.frame_hash`（环形 1024） | 分歧定位 |
| `env.replay_diverged_tick` | 确定性回归 |

只进本地日志/遥测，不含玩家标识。

### 10.4 测试金字塔

| 层 | 内容 | 规模 |
|---|---|---|
| 单元 | 每纯函数：边界、饱和、单调、哈希 | ~200 |
| 属性 | 状态不变量、命令序列、迁移链 | ~30 proptest |
| 集成 | driver + frame + 两个假消费者 | ~20 |
| 黄金 | 5 场景 × 10 万 tick 哈希 | 5 |
| 对拍 | CPU 金标 vs GPU 孪生（真 adapter） | 26+ |
| 模糊 | profile/存档解析 | 持续 |
| 浸泡 | 1 h / 24 h | nightly |

---

## 11. 效果：可验收

### 11.1 五个基准场景

| 场景 | truth 初值 | 观察点 |
|---|---|---|
| S1 正午晴 | `tod=12:00, coverage=0.05, temp=26 ℃` | 云量极低、影子短、能见度高 |
| S2 阴天黄昏 | `tod=18:30, coverage=0.75, wind=6 m/s` | 云层铺满、暖色散射、弱 god ray |
| S3 雷暴 | `coverage=0.95, storm_energy=0.8, precip=0.8` | 云底暗、闪电照亮云内、雨柱、湿润上升 |
| S4 暴雪 | `temp=−8 ℃, precip=0.6, snow` | 能见度下降、积雪累积、雪面高光 |
| S5 海雾黎明 | `fog_density=0.7, tod=05:30` | 雾层高度、光柱、远处褪色 |

### 11.2 可测验收项

| ID | 验收 | 判据 |
|---|---|---|
| A1 | 太阳方向与云影一致 | 云影位移与 `sun_azim` 夹角误差 ≤ 15° |
| A2 | 无跳变 | 每帧差值 ≤ §4.4；golden replay 断言 |
| A3 | 湿滑反馈 | 雨后 60 s 内 `wetness` ≥ +0.3 且材质反射同步（v1.2 补数值下限：中雨 `precip=0.5` 下必须成立，否则积分器被残余截断） |
| A4 | 积雪累积 | 暴雪 5 分钟 `snow_depth_mm` **≥ 8 mm 且单调不减**；转晴后 60 s 内下降 ≥ 2 mm。「单调增」在 1 mm 分辨率下对小雪恒为真而无意义，故给绝对值。**前提**：内部必须用 1/256 mm 存放（ADR-012），否则 50 ms 内增量 0.0015 mm 被截断为 0，本项永不可达 |
| A5 | 能见度一致 | `visibility_m` 与雾 pass 相关性 ≥ 0.9 |
| A6 | 过渡时长 | 实际时长与 `duration_ms` 误差 ≤ 1 tick |
| A7 | 区域化 | 两区域覆盖不同时混合权重连续（无硬边） |
| A8 | 可读性 | 8 人中 ≥ 7 人 2 s 内说出天气/危险程度 |

### 11.3 观感目标（季度评审）

- **一致性**：天空/云/雾/曝光/地表由同一套物理量驱动，不出现"云动影不动""地湿了天还晴"。
- **尺度感**：积雨云垂直发育与砧状顶；层云低平；雾有高度衰减。
- **性能内的美**：T2/T3 不许明显穿帮（云块化、雾硬边、雨丝断层）；降级只降精度不降结构。
- **风格可切**：PBR/NPR 共用同一 truth，只换响应（承接 VOL §5 四前端）。

### 11.4 参考对拍

| 对拍对象 | 方法 | 容差 |
|---|---|---|
| 云能量守恒 | 离线路径追踪参考（VOL §9c） | 多次散射亮度误差 ≤ 5% |
| 湿度衰减曲线 | 实测/文献 | 形状单调一致，时间常数 ±20% |
| 昼夜色温 | 黑体轨迹 | 偏差 ≤ 150 K |
| 雪的 BRDF 观感 | 参考照片盲测 | ≥ 6/8 认为"像雪" |

### 11.5 瞬态事件：闪电与阵风的确定性表达（v1.1 新增，v1.14 落地）

**实现状态（v1.14）**：`pkg/prism_environment/src/hazard.rs`（146 行）把"闪电什么时候打、打在哪"从场景脚本里拿出来，交给风暴本身。

| 规则 | 常量/实现 | 理由 |
|---|---|---|
| 许可来自作者 | `hazards & HAZARD_LIGHTNING == 0` 即不发声 | 风暴能量再高，作者没声明"这片天气会打雷"就不打——天气的"危险性"是作者意图，不是数值推论 |
| 能量阈值 | `MIN_STORM_Q16 = 32_768`（半量程） | 毛毛雨配 `storm` 高也还是毛毛雨；要闪电就得真有能量 |
| 速率 | `PEAK_PERMILLE = 4`（满能量 4‰/tick ≈ 4.8 次/分钟） | 20 Hz 下把"雷雨"的观感与"每帧都闪"的污染分开 |
| 落点 | 有区域则在区域内（`center_cell*8 m ± radius_m`），无区域则 ±2000 m 开阔地 | G1 的引燃/伤害需要一个真实坐标，而不是"某个区域的某处" |
| 时间 | `t_offset_ms < DT_MS`（50 ms），由同一哈希给出 | 音画同步靠同一字段，不靠视图猜 |
| 确定性 | `(seed, tick, storm, regions, hazards)` 纯函数 | 回放、联机对账、录像都必须能重放出同一次雷击 |

三条测试钉死语义：无许可位 10 万 tick **零**闪电；毛毛雨级能量零闪电；满能量 10 万 tick 的数量落在 `400 ±25%`（`the_strike_rate_follows_the_declared_peak`）。另有三条：同种子同落点序列、异种子必不同、落点必须在声明区域内。`Driver::enable_hazards(seed)` 是唯一入口，且它读的是**表里当前系统的** hazard 位——没有表就没有许可。

**为什么不用"每帧按概率随机"**：概率随机需要额外状态（这是真值之外的第二真相），且无法从命令日志重建；本实现只用 `(seed, tick)` 的哈希与当前风暴能量，重放天然一致。


问题：truth 20 Hz（50 ms 一拍）表达不了毫秒级闪电。若让视图各自随机，会出现音频与画面不同步、AI 反应不一致、回放分叉——这正是"有零件无链"的典型症状。

方案：**事件在 truth 里生成，表现交给视图**。

```rust
pub const FLASH_MAX_PER_TICK: usize = 2;

/// 12 B：**带落点**。v1.1 只有 region_slot（8 个区域之一，半径可达数百格），
/// G1 的"雷击引燃/伤害"没有任何输入可用——玩法自己挑落点就等于在 truth 之外造随机源。
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct FlashEvent {
    pub t_offset_ms: u16,   // 0..=49，tick 内偏移
    pub intensity_q16: u16, // 0..=65535
    pub strike_x_m: i32,    // 世界坐标（米），落在 8 m 格对齐点上
    pub strike_z_m: i32,
}
```

| 规则 | 说明 |
|---|---|
| 生成 | 每 tick 用 `hash(seed, tick, storm_energy)` 决定是否放电与参数；同输入必同输出 |
| 发布 | `EnvironmentFrame` flags bit1 → 事件块（`u16` 前缀 26 B = 2 + 2×12 B）紧跟 regions 块；无事件时位为 0、不占字节 |
| 落点 | 由 `hash(seed, tick, region_slot)` 在该区域半径内选一个 8 m 格，写进事件；单机/回放/服务端三方逐字节一致 |
| 消费 | 音频按 `t_offset_ms` 播放；VFX 在 `strike_x/z` 处发光；AI 感知闪烁；伤害/引燃按落点 + 爆炸半径求交（G1） |
| 断言 | A9：同命令日志 10 万 tick 的 flash 序列（含落点）哈希一致；A10：音频与画面偏移 ≤ 1 帧；A11：`strike_x/z` 必落在对应区域的 `radius_m` 内且格对齐 |
| 拒绝 | 视图自行生成闪电（两端必不同步）；用帧间亮度差反推闪电 |

### 11.6 玩法联动验收（回答"次时代"判据，v1.1 新增）

若天气只改画面，它是"特效"；改玩法才是"系统"。五条每条都要有消费者、场景与判据。

| ID | 联动 | 消费方 | 场景 | 判据 |
|---|---|---|---|---|
| G1 | 雷击 → 引燃/伤害 | Ember 火 + gameplay | S3 雷暴，开阔地 10 min | 按帧内 `strike_x/z` + 爆炸半径与可燃物求交，至少命中 1 次；雨天可浇灭；同回放的落点逐字节一致 |
| G2 | 能见度 → AI 视野/准星 | AI 感知 + gameplay | S5 海雾 | AI 发现距离随 `visibility_m` 单调；准星辅助阈值一致 |
| G3 | 积雪 → 移动/寻路代价 | character + nav | S4 暴雪 5 min | 移速与 `snow_depth_mm` 单调；雪痕随深度出现 |
| G4 | 风 → 弹道/滑翔 | projectile + character | S2 风 6 m/s | 抛射偏移与 `wind` 单调；滑翔下沉率可测 |
| G5 | 湿滑/结冰 → 摩擦 | physics | A3 雨后 + 结冰 | 摩擦随 `wetness/ice` 变化；刹车距离可测 |

> 判据反例：五条中任一消费者数为 0，本系统就不算环境系统，只能退回"渲染特性"。G1–G5 全部只读 `EnvironmentFrame`，不得直接读 render 内部状态。

---

## 12. 易用性与作者管线

### 12.1 三类使用者，三条路径

| 使用者 | 需要什么 | 本文提供 |
|---|---|---|
| 玩法程序 | 稳定查询 API，不关心渲染 | `EnvironmentFrame` 只读访问器 + 命令构造器 |
| 技术美术 | 做天气、调曲线、看效果 | profile schema + 预览 + 校验 CLI |
| 关卡策划 | 在剧情节点切天气 | 4 条命令 + 时间轴数据（不是代码） |

### 12.2 API 人体工学（草案）

```rust
let f = env.frame();                  // &EnvironmentFrame，零成本
if f.surface().is_icy() { ... }       // 语义化判定，不让调用方比阈值
let vis = f.weather().visibility_m(); // 带单位的访问器

let ack = driver.apply(EnvironmentCommand::SetWeather {
    profile: ProfileId::RAIN_HEAVY,
    blend: Millis(30_000),
    priority: 0,
})?;                                   // 显式、可失败、带回执
```

| 原则 | 做法 |
|---|---|
| 合理默认 | 零配置可跑：内置 5 个 profile（晴/阴/雨/雪/雾），对应 §11.1 |
| 单位进类型 | `Millis`/`Meters`/`Celsius` newtype，禁止裸 `u32` 混用 |
| 错误可行动 | `BlendTooShort { min_ms }`、`ProfileNotRegistered { id }` 带修复线索 |
| 不暴露内部 | 不 `pub` 字段；不提供 `set_wetness`（派生量不可写，§4.1） |
| 可发现 | crate 根 `prelude` + `examples/weather_playground` |

### 12.3 profile schema（数据，不是脚本）

```toml
[profile]
id = "rain_heavy"
label = "暴雨"
min_blend_ms = 20000
climate_affinity = ["temperate", "tropical"]

[[track]]
channel = "coverage"
easing = "smoothstep"

[[track.key]]
t_ms = 0
value = 0.15

[[track.key]]
t_ms = 30000
value = 0.95
```

| 校验规则（`env-authoring validate` 执行） | 错误码 |
|---|---|
| 关键帧时间严格递增、首帧 `t_ms = 0` | `E_KEY_ORDER` |
| 值在通道值域内 | `E_RANGE` |
| 轨道/关键帧数 ≤ 上限（§8.2） | `E_LIMIT` |
| `min_blend_ms ≥` 通道最小过渡（§4.4） | `E_BLEND_TOO_SHORT` |
| `climate_affinity` 在注册表内 | `E_UNKNOWN_CLIMATE` |

校验器输出 JSON（`{"ok":false,"errors":[{"code","path","line","hint"}]}`），编辑器与 CI 共用。

### 12.4 预览与工作流

```text
改 TOML ─▶ validate ─▶ 预览(离线 5 场景 / 实时 scrub) ─▶ 导出二进制 ─▶ 热重载
              │                                            │
              └─ 失败：行号 + 修复建议，不加载、不改运行时 ─┘
```

| 能力 | 说明 |
|---|---|
| 离线预览 | 无 GPU 也能出曲线图 + 关键帧表（CI 可用） |
| 实时 scrub | 编辑器拖时间轴直接改 truth 的 `tod`（authoring feature） |
| 对比模式 | 两个 profile 并排 diff 每通道 |
| 热重载 | 原子替换 + 失败保留旧版（§8 T7） |

### 12.5 易用性验收

| ID | 验收 | 判据 |
|---|---|---|
| U1 | 新人 15 分钟改一场雨 | 从零写 profile → 预览 → 热重载看到变化 |
| U2 | 无配置可运行 | 不改任何文件即跑通 example |
| U3 | 错误可自解释 | 故意写错 10 个用例，≥8 个能直接定位 |

### 12.6 内容与作者成本预算（v1.1 新增）

AAA 的成本结构里，代码是小头，内容与调参是大头。给出可核算的预算，避免"引擎做完没内容"。

| 项 | 预算 | 说明 |
|---|---|---|
| profile 数 | 基础 12（4 气候 × 3 强度）+ 剧情 8 | 每个都能被场景直接引用 |
| 单 profile 作者工时 | ≤ 4 h（含校验器一次通过） | 超过说明 schema 太难用 |
| 区域预设 | ≤ 24 个，单场景同时激活 ≤ 8 | 受 §3.6 固定槽约束 |
| 曲线规模 | ≤ 8 轨道 × 32 关键帧 | 超过用多个 profile 组合 |
| 模板派生率 | ≥ 70% 的 profile 由模板派生 | 手写全量说明抽象失败 |
| 预览迭代 | 单次"改—看"循环 ≤ 30 s | 超过则美术不会用，等于没有管线 |
| 回归集 | 5 场景 × 8 张参考图，随 PR 更新 | 观感漂移可被发现 |

> 核算方式：`M5` 结束时统计"小时/profile"，若中位数 > 4 h，先改工具再继续加内容。

### 12.7 系统注册表：拓扑是数据（v1.13 新增）

**问题**：v1.12 之前，"天气能变成什么"硬编码在 `WeatherMachine::weights()` 里——四档固定权重、按温度二选一。两张图想要不同气候（岛图只有晴/雾/雨、高原图有暴雪）只能改代码；作者也无法表达"这场雨只能转阴，不能直接放晴"——这类约束在 3A 里由美术/关卡定，不是程序员定。

**解法**：`pkg/prism_environment/src/system.rs` 把拓扑做成数据表。

| 字段 | 类型 | 含义 |
|---|---|---|
| `id` | `u16` | **0–3 保留给内置档**，作者档 4–4095 |
| `profile` | `Profile` | 到达该系统时的目标数值（9 字段，同 §12.3） |
| `dwell_min/max` | `u16` ticks | 驻留区间（20 Hz 下 60 tick = 3 s） |
| `blend_min/max_ms` | `u32` | 进入该系统的混合时长区间（受 §4.4 全局上下限夹紧） |
| `hazards` | `u8` 位 | bit0 雷击 / bit1 冰雹 / bit2 雾堤 / bit3 阵风 / bit4 结冰 |
| `successors` | `[u16; 4]` + `count` | 允许的下一跳，**必须存在于同表**，禁止自环 |

规模上限 32 系统 × 4 边（`SYSTEM_MAX` / `SYSTEM_MAX_SUCCESSORS`）。4 条边覆盖"变好/变坏/换类型/回稳"四种走向，再多就该拆中间系统——边多不是表达力强，是状态爆炸。

**机器语义**：有表时机器**只沿声明的边**走（`WeatherMachine::tick_with`），当前系统取 `state.weather.system_id`；边为空时**驻留**（`dwell_left = MIN_DWELL_TICKS` 后返回 `None`），不空转、不重试同一个决策——"无路可走"是合法且必须安静的状态；目标在命令构造时就解析成完整 `Profile`（ADR-016 延续），编辑表不会重定向在途混合；无表时退回 v1.8 的权重机器，旧图不需要表也能跑。

**这一步抓到的真实缺陷**：`weather.system_id` 在代码里**只有定义与初始化，从未被写入**——机器永远读到 0，`edges_from(0)` 为空，注册表接上去等于没接。修法是把"落进哪个系统"写进真值：`step.rs` 在混合到达时执行 `weather.system_id = target.id`。身份和数值一样是 truth 的一部分，否则"当前在哪"这种最基础的问题都答不了。该改动使场景 2 的 state 摘要变为 `14_271_955_150_066_199_016`，帧 ABI 与其余四个场景摘要不变。

**校验**（`validate_system` / `validate_edges`）：保留 id 拒绝、id ≤ 4095、`dwell_min > 0 && dwell_min ≤ dwell_max`、blend 落在全局上下限内、hazard 位不越界、边必须同表存在、禁止自环；不满足则拒绝且旧表保留（"拒绝即无副作用"）。

**局限（进 §17.5）**：单表是全局拓扑，表达不了"雪线以上才有暴雪、海边只有雾"的按区域分支；目前用 `RegionState` 的区域覆盖去压，属近似。按区域子图需要 `u32` 边索引与运行时切换，等 M3 的真实消费落地后再做。

---

## 13. 易维护：不变量与门禁

### 13.1 类型即约束

```rust
/// [0,1] 定点量。私有字段 + 只有饱和运算，使非法值不可表示。
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Q16(u16);

impl Q16 {
    pub const ZERO: Self = Q16(0);
    /// 65535/65536 ≈ 0.99998；判满用 `is_full()`，不追求精确 1.0。
    pub const MAX: Self = Q16(u16::MAX);
    pub const fn from_raw(raw: u16) -> Self { Q16(raw) }
    pub const fn raw(self) -> u16 { self.0 }
    pub const fn saturating_add(self, rhs: Self) -> Self { Q16(self.0.saturating_add(rhs.0)) }
    pub const fn mul(self, rhs: Self) -> Self { Q16(((self.0 as u64 * rhs.0 as u64) >> 16) as u16) }
}
```

`wetness`/`coverage`/`weight` 一律 `Q16`，无 `pub u16` 裸字段；范围校验从运行时挪到类型层。

### 13.2 不变量清单（每条都有测试或门禁）

| ID | 不变量 | 强制方式 |
|---|---|---|
| V1 | `step` 严格单调且不回绕（u64）；`cmd_seq` 单调 | 单测 + `debug_assert` |
| V2 | `duration_ms == 0` ⇒ 已稳定；否则 `elapsed_ms ≤ duration_ms` | 单测（含回放中间态） |
| V3 | 所有 `Q16` 天然在值域内 | 类型（§13.1） |
| V4 | `regions` 仅在 flags 位开启时有效，`weight` 降序稳定 | 单测 + 序列化测试 |
| V5 | 派生量有来源：`wetness > 0` 必须近期有降水或高湿 | 诊断断言（release 只计数） |
| V6 | 无命令时两次 tick 之间只有 `clock`/`weather.phase` 变化 | 单测 |
| V7 | `tod_ms < 86_400_000` 恒成立（跨日进位） | 边界单测（86_399.999 s，及 16× 倍率下的进位） |
| V8 | 暂停时 `tod_ms` 不变、视图插值仍收敛 | 单测 |
| V9 | 拒绝的命令不改变 state（逐字节比对） | proptest |
| V10 | 同 `(seed, 命令日志)` 回放哈希一致 | 黄金回放 |
| V11 | `active_profile` 已注册，或处于显式 fallback 并上报 | 单测 |
| V12 | 帧哈希覆盖全部字段 | 元测试：逐字段扰动必改哈希 |
| V13 | 派生场不回流：GPU map 只读、不回写 truth | 依赖方向门禁 + trybuild（见 13.3） |
| V14 | 无 GPU 时 truth 与玩法仍全功能（只降表现） | CI 无 adapter 跑一遍全量测试 |
| V15 | `resolve_at` 同输入同输出，且与档位/后端/区域块是否传输无关 | 3 个探针点进帧哈希 + T0/T3 构建对跑 |
| V16 | 快照恢复后 claim 表一致（含 `Script` 来源） | 快照往返单测 |
| V17 | 积分器无"湿地板"：零降水 + 低湿时 `wetness` 能降到 0；雪能积累到 ≥8 mm | 单测（1000 tick 单调降/升） |
| V18 | 单位只在 ABI 边界转换一次：truth 内部积雪存 1/256 mm，帧出整毫米，转换点唯一（`SurfaceState::snow_depth_mm`） | `grep -rn "snow_mm" pkg/prism_environment/src` 只允许出现在 `state.rs`（存储+访问器）、`frame.rs`（出帧）、`resolve.rs`（点解析）、`step.rs`（积分） |
| V19 | 解码结果必为**规范形**：重编码逐字节相同、再解码同状态（未知 flag 位除外，按设计丢弃但不得改变语义） | `text/unit/fuzz.rs` 逐位翻转 + `text_frame` 往返 |
| V22 | 存档解码必为规范形：魔法/版本/长度/CRC/字段范围全部通过才返回，且"解码再编码"逐字节相同 | `snapshot::{snapshot_from, snapshot_into}` + `text/unit/snapshot.rs` |
| V21 | 区域梯度自洽：`blend_m <= radius_m`、`flags & !1 == 0`、`weight != 0 => radius_m != 0`；`resolve_at` 在区域外必须逐位等于全局值 | `validate_state` + `text/unit/resolve_step.rs` |
| V27 | 危险只在许可下发生：无 `HAZARD_LIGHTNING` 或风暴能量 < `MIN_STORM_Q16` 时，任何 tick 都不得产生闪电；同 `(seed, tick)` 必产生同落点；每 tick 至多一次调度 | `text/unit/hazard.rs` |
| V26 | 拓扑闭合：机器只能沿 `successors` 声明过的边走；表内所有边必须存在于同表且非自环；`weather.system_id` 在每次混合到达后必须等于 `transition.to` | `text/unit/system.rs` |
| V25 | 判定级只能从 truth 打包：任何视图帧字段都不得进入判定路径；wire 解码必须严格（未知 kind/版本不符/截断/尾随/无基线 delta 全部拒绝） | `text/unit/wire.rs` |
| V24 | 降级只改视图：任意档位下，同一命令日志的 `state_digest` 逐位相同；`LIMITS` 随档位单调变便宜 | `text/unit/health.rs`（`degrading_the_view_never_changes_the_truth`） |
| V23 | 混合目标随命令落库：`transition.target` 在 `BlendTo` 被接受时写入，tick 期不得查 profile 表；两条只差目标的真相摘要必须不同 | `text/unit/profile.rs`（`an_authored_profile_can_be_a_blend_target...`）+ `text/unit/replay.rs`（`the_digest_covers_the_resolved_blend_target`） |
| V20 | 派生量的饱和与分量自洽：`wetness/ice == 1000` 时 carry 必须为 0；`surface.flags` 必须等于 `(puddle>0) \| ((ice>0)<<1)` | `validate_state` + 解码校验 |

### 13.3 编译期门禁（让错误无法编译）

| 门禁 | 工具 | 断言 |
|---|---|---|
| 视图无法构造 truth | `trybuild` | 外部 crate 构造 `EnvironmentState {}` 失败 |
| 视图无法写字段 | `trybuild` | `state.weather = ..` 失败 |
| 删除字段即断链 | `trybuild` | 消费者自建副本失败 |
| 尺寸不漂移 | `const_assert` + `offset_of!` | `size_of::<EnvironmentState>() ≤ 512`、帧主体 == 72、`FRAME_MAX_BYTES == 196`、帧内 6 个字段 offset 逐一断言 |
| 档位不改 truth | CI | T0 与 T3 构建跑同一命令日志，truth 哈希逐字节相同 |
| core 无浮点 | CI 脚本 | `grep -rn "f32\|f64" pkg/prism_environment/src` 为空 |
| core 无 std | `cargo` | `--no-default-features` 构建通过 |
| 依赖方向 | `cargo tree` 脚本 | core 依赖白名单 |
| 派生场不回读 | CI grep + `trybuild` | `pkg/prism_environment_render/src` 无 `copy_texture_to_buffer`/`map_async` 回读；`prism_environment` 无 `apply_frame`/`set_map` 这类反向写入口 |
| 帧块边界不自洽即拒绝 | 单测 | 截断 flash 块、超 `REGION_MAX`、flags 位与块数不符 → `Err`，不 panic |
| 派生量单位转换点唯一 | CI grep | V18：`snow_mm` 的读写只出现在 §13.2 白名单文件；新增读写点必须在 review 说明 |
| 解码输出规范且幂等 | `cargo test`（fuzz） | V19：20 000 例随机字节不 panic；合法帧逐位翻转后，被接受的必须重编码一致且幂等 |
| 保留字节与派生位不得自由 | 解码校验 | 非零 `reserved` 即 `BadBlockLength`；`surface.flags` 与数值不一致即拒 |
| tick 期不查内容表 | 代码结构 + 单测 | `step.rs` 不引用 `profile` 模块；`ProfileTable::blend_to` 是唯一 id→命令入口 |
| 摘要覆盖全部真值字段 | 单测 | 只改 `transition.target` 的一个 LSB，`state_digest` 必须改变（V23） |

### 13.4 Review checklist（10 条）

1. 新状态进了 `EnvironmentState` 而非视图？（I1/I2）
2. 新通道声明了量化、预算、降级档？（I10）
3. 有浮点进 core 吗？（I3）
4. 外部输入先验长度/版本再解析？（I9）
5. 失败路径返回 `Result` 而非 panic/静默？（§10）
6. 新增不变量加测试了吗？（§13.2）
7. 改动帧 ABI 版本号 +1 了吗？（§6.4）
8. 改了确定性顺序/哈希输入吗？（§5.2）
9. 文档同步了吗（本文 + `docs/version/`）？（CODE_RULES §5.2）
10. 性能表更新且标注目标值/实测了吗？（§9）

### 13.5 体量与重复

| 规则 | 值 |
|---|---|
| 单文件 | ≤ 1000 行（迁移期对 `weather/*` 豁免一个版本） |
| 单函数 | ≤ 60 行 |
| core 总量 | ≤ 6000 行（不含测试；与 §1.3 的 4500–6000 估算对齐，v1.2 从 5000 上调） |
| 重复阈值 | 同逻辑 3 次即抽象；禁止复制天气分支 |
| 测试比 | `text/` 行数 ≥ `src/` 的 1.2 倍 |

### 13.6 破坏性变更与迁移

| 变更 | 要求 |
|---|---|
| 帧字段增删 | ABI +1；旧消费者编译失败（好）或按 flags 忽略新块 |
| profile 字段删除 | `.bak` 迁移，Rename/Drop/Convert 原子（沿用 `docs/prism_settings_design_zh.md:31`） |
| 命令语义变更 | 旧名保留一个周期并 `#[deprecated]`，写进 `docs/version/v*.md` |
| 存档格式 | 只允许相邻 +1；跳版拒绝（§7.5） |
| 迁移 `weather.rs` 旧位置 | 保留 `pub use` 转发一个版本，之后删除并在此记录 |

---

## 14. 易拓展：扩展点与版本化

### 14.1 五类扩展点

| 扩展点 | 扩展什么 | 形态 | 约束 |
|---|---|---|---|
| `WeatherSystem` | 新天气形态（雷暴/沙尘/极光） | 静态注册表（id → 纯函数），无 `dyn`/无 alloc | 推进函数禁 IO |
| `Modifier` | 帧发布前改通道（剧情/区域/群系覆盖） | 有序列表，声明写哪些通道 | 注册期检测冲突；顺序确定 |
| `Channel` | 新数据通道（花粉/能见度分级） | 帧扩展块（flags 位） | 声明量化/预算/降级档；未知位忽略 |
| `ProfileSource` | 从哪读 profile（内置/文件/网络/模组） | `std` 侧 trait | core 只认已解析数据 |
| `SurfaceEffect` | 新地表响应（泥泞/沙尘/落叶） | 派生量注册 | 必须有来源通道 |

### 14.2 ID 分区（避免模组冲突）

| 区间 | 归属 | 示例 |
|---|---|---|
| `0..=255` | 引擎内置 | 晴/阴/雨/雪/雾/雷暴 |
| `256..=1023` | 项目保留 | 游戏自定义 |
| `1024..=65535` | 模组/第三方 | 需命名空间声明 |

冲突：id 被占且 `label` 不同 → `E_ID_CONFLICT`，不静默覆盖。

### 14.3 前向/后向兼容

| 场景 | 规则 |
|---|---|
| 旧客户端收新帧 | 未知 flags 位忽略；未知 ABI 版本拒绝（fail-closed） |
| 新客户端收旧帧 | 缺失字段填默认并置 `PartialFrame`，不报错 |
| 旧存档被新版本读 | 相邻 +1 迁移；超出拒绝 |
| 模组被移除 | 保留上一份有效 profile（§7.5），不崩 |
| 第三方扩展 | 只走 `ProfileSource` 纯数据；脚本化走既有三档沙箱（默认 Sandboxed） |

### 14.4 扩展成本契约

新增一个天气系统必须：

1. 不改 core 主循环（只注册）；
2. ≤ 300 行（含测试）；
3. 自带 2 个单测 + 1 条黄金回放增量；
4. 在 §9.2 占一行预算（可为 0）；
5. 更新 §14.2 的 ID 表。

---

## 15. 路线图与验收（每个里程碑都有可执行的 exit criteria）

**v1.14 进度**：M0 完成；M2 完成（`profile`/`driver`/`consumers` + 5 场景 × 10 万 tick 黄金哈希）；M3 的**系统层**完成——天气状态机（`machine`）、区域梯度、**存档段**（`snapshot` v2 335 B，v1 只读迁移）、**可加载档案表**（`ProfileTable`，32 槽）、**降级阶梯与看门狗**（`health`，L0–L4 + 双阈值滞回 + `Tainted` 门）、**两个通道类的网络位打包**（`wire`，关键帧 42 B / 稳态 delta 7 B / 判定帧 28 B，五场景 49–62 B/s）、**作者拓扑表**（`system`，32 槽/4 边/10 类拒绝，机器只沿声明的边走）、**风暴驱动的闪电调度**（`hazard`：许可位 + 能量阈值 + 4‰/tick + 区域内落点）均已落地（120 测试 + 1 doctest，§6.6）；M3 的**真实 render 接线未做**（需改 `pkg/prism_render_scene`，待批）；M1 的内核迁移（把 `pkg/prism_render_architecture/src/volumetric/weather.rs` 的数值内核搬进来）同样未做。下面表格中未标注的里程碑一律 `PLANNED`。

| 里程碑 | 交付 | Exit criteria（可用命令验证） | 估算 |
|---|---|---|---|
| **M0 契约冻结** | 本文 + 类型骨架 + 尺寸断言 + trybuild 骨架 | `cargo check -p prism_environment --no-default-features` 通过；`size_of` 断言测试绿；4 个 trybuild 失败用例生效 | 2 周 |
| **M1 内核迁移** | `weather.rs` 数值内核迁入并定点化 | 19 个原单测迁入通过；`grep f32/f64` 为空；`cargo test -p prism_environment` 绿 | 3 周 |
| **M2 driver + 帧 + 假消费者** | 固定步推进、命令、帧发布、两个假消费者 | **v1.5 完成**：命令与回放（v1.4）、5 场景 × 10 万 tick 黄金哈希、无跳变断言（§4.4）、flash 恰好一次、两个假消费者只吃帧 | 3 周（已抵） |
| **M3 真 render 接线** | 太阳/云/雾/曝光消费帧；修 D2/D4 | 5 场景截图集；`publish_weather` 测试路径删除；第四通道统一为 wetness；GPU runner 上 parity 真跑 | 3 周 |
| **M4 跨系统联动** | audio/physics/AI 三消费者 | §11.6 的 G1–G5 逐条通过；去掉 environment 后三个 crate 编译失败 | 3 周 |
| **M5 作者管线** | schema + 校验 CLI + 预览 + 热重载 | U1/U2/U3 通过；10 个错误用例给出正确错误码 | 4 周 |
| **M6 网络与存档** | 命令 RPC、帧快照 delta、回滚、迁移 | 双端回放哈希一致；断线 30 s 恢复无跳变；v1→v2 迁移测试绿 | 4 周 |
| **M7 性能分档** | T0–T3 降级 + 预算登记 + GPU 门禁 | `bench_env_cpu` p99 达标；T0/T1 实机 p99 达标；浸泡 1 h 无抖动 | 3 周 |
| **M8 效果验收** | A1–A8 + 观感评审 | A1–A8 全过；季度观感评审通过；本文状态改为分项标注 | 2 周 |

**可交付切片**：M0–M2 后可演示"一条链"（无渲染也能看数值）；M3 后能看画面；M5 后美术可自助。合计约 27 周（单人估算，不含云渲染既有工作）。

---

## 16. 多维质量评估（CODE_RULES §12）

### 16.1 八维现状

| 维度 | 现状 | 依据 | 结论 |
|---|---|---|---|
| **性能** | 部分 | §9 有分档预算与降级阶梯；**v1.11 起降级阶梯是代码**（L0–L4 限值表、双阈值滞回、沉降窗、看门狗计数，测试钉死 2000 个交替样本 0 次切换）；**v1.6 起 CPU 侧有实测**（§9.8：truth tick 7.8 ns、发布 72 ns/帧，离 0.10 ms 预算三个数量级）并有两条回落守卫；GPU 侧（map 生成、raymarch、云影）与消费者仍全是目标值，仓库无真机门禁、无 DRS、bench 仅编译 | CPU 侧 measured-and-gated；降级策略已测；**GPU/真机未测、DRS 未做** |
| **效果** | 部分 | v1.14 起闪电由系统 hazard 位与风暴能量共同驱动（不再是场景脚本），落点可被 G1 消费； 云算法与 LUT 已在 VOL 定义；本文补 A1–A10 与 G1–G5；**v1.8 起天气能自己演化**（4 档加权 + 驻留窗口 + 20–60 s 过渡，20 万 tick 内 ≥3 次变化且逐 tick 不跳，A9 序列哈希一致） | 演化与过渡已测；**真实消费者接入（M3）与实机观感未做** |
| **易用性** | 部分 | API/工作流已定义（§12），无代码 | 待 M5 验证 |
| **易维护性** | 满足 | 单向依赖、类型即约束、**22 条不变量**、编译期门禁（`offset_of!`、no-float 扫描、档位不变性、单位转换点唯一、解码规范形）、体量上限；M0–M3 已按此结构落地 4347 行 + 2344 行测试，`clippy --all-targets` 0 warning | 本文最强项，**M0–M3 已验证** |
| **易拓展性** | 满足 | 5 类扩展点 + ID 分区 + 前向兼容 + 成本契约；v1.8 区域梯度与状态机，v1.10 可加载档案表，**v1.13 拓扑表**（`system`：32 系统 × 4 边、hazard 位、10 类校验），三者都按「加数据不改 ABI」落位（区域 16 B 带 `_reserved`，机器只产命令，表不进真值） | 满足；新增气候只需加表项，不再改代码 |
| **易迭代性** | 满足 | feature 门控、里程碑切片、破坏性变更留迁移 | 满足 |
| **健壮性** | 部分 | 失败模式表；**v1.11 起看门狗计数与 `Tainted` 门是代码**（污点下只接受 `ResetToLastGood`，拒绝不写字段）；M0 解码拒绝矩阵、M1 `validate_state` 与三类拒绝语义、M2 起 20 000 条随机命令证明"接受即不变量成立、拒绝即逐位不变"；v1.7 修掉一条会误报的 carry 不变量；**v1.9/v1.10 存档段可读写**：v2 335 B 显式字段 + CRC-32，v1 同轴只读迁移，逐位翻转/截断/尾随/未来版本/非法字段全部拒绝，且拒绝时调用方 truth 一字节未动 | 解码/命令/存档/降级/位流五层已验证；1 h 浸泡与真机恢复演练待 M6 |
| **安全** | 部分 | T1–T10 + 上限表 + 校验顺序；**v1.7 起有对抗测试**（20 000 例随机字节不 panic、逐位翻转必拒或规范、256 个通道字节不越界），并据此修掉 4 个真实缺陷（非规范帧 ×2、派生位自相矛盾、不变量误报） | 解码/命令/网络位流三层已测（wire 严格解码 + 2 万例随机字节不 panic）；**协议层签名与反作弊对账仍待 M6** |

### 16.2 关键取舍

| 取舍 | 偏向 | 牺牲 | 为何可接受 |
|---|---|---|---|
| 双层权威（world_sim + environment） | 保留既有宏观链 | 多一个适配层 + `ClimateAnchor` 类型 | 单层会让 `world_sim` 承担表现需求，破坏其 `no_std` 与 818 行既有测试 |
| 20 Hz 固定步 | 确定性、CPU/带宽 | 极快变天气（龙卷）分辨率不足 | 中观时间常数在分钟级；龙卷属 VFX，不需 60 Hz truth |
| 定点而非浮点 | 可哈希、跨平台、可对账 | 范围受限、需手工饱和 | 与 network §21 / anticheat §298 的"权威禁浮点"硬约束一致 |
| profile 是数据不是脚本 | 安全、可校验 | 表现力（不能用循环生成天气） | 复杂逻辑应进 gameplay，天气本体只需曲线 |
| 区域固定槽（8） | 帧大小确定、无分配、可序列化 | 不能任意多区域 | 8 个局部天气源对单场景足够；超出走分区世界 |
| 不合并 `QualityTier` | 避免主循环形态与画质耦合 | 多一层映射 | 两者变化频率不同，合并会互相绑架 |

### 16.3 已知未覆盖（明确列出，不假装做了）

1. **VR 双视图**：左右眼一致性与每眼重投影成本未设计。
2. **跨服/服务器网格**：`server_mesh` 权威移交时天气归属与迁移未定义。
3. **流体耦合**：风对布料/植被的力只给参数，无求解器耦合验证。
4. **AI 驱动天气**：明确排除（全仓禁 AI/ML 路线）。
5. **真实气象数据**（METAR/卫星）：只留 `ProfileSource` 接缝。
6. **音频空间化细节**：只给字段与联动点。
7. **主机认证条款**（TRC/TCR）：未核对。

---

## 17. 附录

### 17.1 A：`EnvironmentFrame` 逐字段 ABI

| offset | 字段 | 类型 | 说明 |
|---|---|---|---|
| 0 | `magic` | `[u8;4]` | `b"ENVF"` |
| 4 | `version` | `u8` | 1 |
| 5 | `flags` | `u8` | bit0 = 含 regions，bit1 = 含 flash 事件（§11.5） |
| 6 | `_pad` | `u16` | 显式保留，写 0 |
| 8 | `sim_tick` | `u64` | 固定步计数 |
| 16 | `day` | `u32` | 游戏内日 |
| 20 | `tod_ms` | `u32` | 当日毫秒数（< 86_400_000） |
| 24 | `sun_elev_centi_deg` | `i16` | 度 × 100（−9000..=9000）；**不能用 Q16**：90° 的 Q16 是 5 898 240，`i16` 装不下 |
| 26 | `sun_azim_centi_deg` | `u16` | 度 × 100（0..=35999） |
| 28 | `weather.*` | `WeatherFrame` 20 B | 见下表 |
| 48 | `surface.*` | `SurfaceFrame` 12 B | 见下表 |
| 60 | `media.*` | `MediaFrame` 10 B | 见下表 |
| 70 | `exposure_ev_q8` | `i16` | Q8.8 EV |

> 主体到此结束：**72 B**，`align = 8`（`sim_tick: u64` 决定），72 是 8 的倍数故无尾部填充。v1.1 的"74 B + 尾部 `_pad`"不可能成立——`repr(C)` 的 size 必为 align 的倍数。
>
> 子块逐字段（v1.3：与 `pkg/prism_environment/src/frame.rs` 实测一致，全部 `#[repr(C)]`，偏移为块内偏移）：
>
> | 块 | 字段（块内偏移） | 大小 |
> |---|---|---|
> | `WeatherFrame` | coverage 0、cloud_type 1、precip_kind 2、precip 3、wind_q8 4..8、temp_q8 8..10、humidity 10、visibility_hm 11、storm 12..14、storm_energy 14..16、_reserved 16..20 | 20 B |
> | `SurfaceFrame` | wetness_milli 0..2、snow_mm 2..4、ice_milli 4..6、puddle 6、mud 7、dust 8、flags 9、_reserved 10..12 | 12 B |
>
> `SurfaceFrame::snow_mm` 是**整毫米**（对外单位）；truth 内部 `SurfaceState.snow_mm` 存 1/256 mm，`SurfaceState::snow_depth_mm()` 做转换，哈希对内部值取（ADR-012）。
> | `MediaFrame` | fog 0、fog_height_hm 1、haze 2、cloud_shadow 3、sun_transmittance 4、ambient_boost 5、exposure_bias_q8 6..8、_reserved 8..10 | 10 B |
> | `RegionFrame`（块内） | center_cell 0..4、radius_m 4..6、blend_m 6..8、coverage 8、precip 9、temp_offset_q8 10、flags 11、weight 12..14、_reserved 14..16 | 16 B（v1.8） |
> | `FlashFrame`（块内） | t_offset_ms 0..2、intensity_q16 2..4、strike_x_m 4..8、strike_z_m 8..12 | 12 B |
>
> 窄字段的口径：单字节的是 `u8` 高位截断（Q0.16 的高 8 位、`1/1000` 的高 8 位），成对的是 `u16`；`WeatherFrame.temp_q8` 是 **Q8.8 ℃**（±128 ℃，1/256 ℃），与 §7.2 判定级的 16 bit 温度同分辨率，但一个走帧、一个走网络编码，不要混用。所有 `_reserved` 必须写 0，版本号不升就不得使用（`contract.rs` 有断言）。

> 主体固定 72 B（`size_of::<EnvironmentFrame>()` 断言 + 逐字段 `offset_of!`）。
>
> 附加块（v1.2：每块带 `u16` 长度前缀，LE，含前缀本身）：
>
> | 位 | 块 | 前缀 | 载荷 | 合计 |
> |---|---|---|---|---|
> | bit0 | regions | 130 | 16 B × 8 = 128 | 130 B |
> | bit1 | flash | 26 | 12 B × 2 = 24 | 26 B |
>
> **最大帧 228 B**（72 + 130 + 26），`FRAME_MAX_BYTES` 与序列化缓冲按此值断言。
>
> 解码顺序：主体 → 按 flags 位升序读块（读前缀 → 校验 `2 ≤ len ≤ 剩余` → 按 len 消费或整块跳过）→ 全部声明块消费完仍有剩余字节即 `Err`。未知位按前缀跳过而**不报错**，这样新增块对旧解码器真前向兼容（v1.1 的"未知位忽略" + "尾随字节一律拒绝"互相矛盾，等于新增块必然解析失败）。解码器不得依赖块外字节。

### 17.2 B：决策记录（ADR）

| ID | 决策 | 理由 | 备选与否决原因 |
|---|---|---|---|
| ADR-001 | 双层权威 | 保留既有宏观链 | 单层要重构 `world_sim`，破坏 818 行测试与 `no_std` |
| ADR-002 | truth 20 Hz | 确定性 + 成本 | 60 Hz truth 成本 3×，中观天气无此需求 |
| ADR-003 | 全定点 | 可哈希/可对账/跨平台 | 浮点 truth 在 rollback 下不收敛 |
| ADR-004 | 状态机迁出 render | 归属正确 | 留在 render 则渲染重构会动玩法状态（D1） |
| ADR-005 | profile 为数据 | 安全 + 可校验 | 脚本化天气引入图灵完备攻击面与不确定性 |
| ADR-006 | 区域固定槽 | 帧大小确定 | 动态数组破坏 `Copy` 与无分配快照 |
| ADR-007 | 复用 `prism_replication` 三通路 | 不造第二套网络 | 自建通道接不进既有对账/回滚/审计 |
| ADR-008 | 附加块带 `u16` 长度前缀 | 真前向兼容 | 无长度前缀时"未知位跳过"与"尾随字节拒绝"互斥，新块必然解析失败 |
| ADR-009 | claim 表进 truth（固定 8 槽） | 回滚/存档可复现 | 动态栈 ≈1.5 KiB 超 512 B 预算；不进快照则回滚后赢家漂移，V10 不成立 |
| ADR-010 | 点解析归 core（`resolve_at`） | 判定与档位无关 | 视图各自插值会让 PC 与移动端对同一点给出不同天气，联机必分叉 |
| ADR-011 | 时钟单位取毫秒 | 步进恒为整数 | 1/1024 单位下 50 ms = 51.2，逐拍截断日漂 337 s |
| ADR-013 | 天气状态机放在 `Driver` 层，不进 `EnvironmentState` | 决策即命令，回放只认日志 | 机器若持有自己的步进/计时，就必须进存档与哈希，等于第二个真相源；放在 driver 后，它的每次决定都经过 `apply()`，被拒即无效，回放不需要知道机器存在 |
| ADR-020 | 闪电的许可来自作者拓扑的 hazard 位，而不是风暴能量的阈值推论 | 作者能决定"这片天气是否危险"；能量只决定"多频繁"；两者混在一起会让调参变成猜谜 | 若只按能量阈值，任何雪山/雷云图的调参都会意外触发 G1 伤害；若只按位，又失去"雨小不闪"的直觉 |
| ADR-019 | 天气拓扑是数据表（`SystemTable`），不是代码里的权重常量 | 不同地图可有不同气候图；作者可表达"直达/不可直达"；补丁改数据不改二进制 | 硬编码权重无法表达图上约束，每加一种气候都要重编译；拓扑做成数据后回放只依赖命令日志，表变化可被摘要检测 |
| ADR-018 | 判定级帧从 truth 打包，而不是从 72 B 视图帧再量化一次 | 判定与权威同精度；视图帧的量化误差不会渗进 AI 视野/命中/摩擦 | 视图帧 `visibility_hm` 是百米粒度，反推 1 m 判定天生错 99 m；二次量化还会引入不可对账的偏差 |
| ADR-017 | 档位、看门狗计数、污点位三者正交，不用一个大健康枚举 | 能同时表达"降了档且 tick 慢且被污染"；遥测与录像可分段引用 | 大枚举一次只能有一个状态，后写覆盖先写；正交量还能各自被测试单独驱动 |
| ADR-016 | `BlendTo` 携带已解析的 `Profile`，而不是目标 id | 内容补丁不改变在途混合的落点；命令日志本身足以复现同一段天气 | 若存 id，tick 期查表会让"同日志 + 改过的 profile 表"产生不同天气，回放对账失真；代价是命令变大约 20 B、存档 +20 B、摘要版本升到 2 |
| ADR-015 | 存档用显式字段序列，不做 `repr(C)` 结构体直出 | 换编译器/换端序不毁档 | 直出会把 align 8 填充、`_reserved` 空洞和端序写进文件格式；335 B 显式字段比 352 B 结构体还小 17 B，等于免费的版本自由度 |
| ADR-014 | 区域混合用归一化和（≤1.0），不用取最大 | 相邻同强度区域换位不跳变 | 取最大在权重接近时会突变；不限幅求和又会让"增加第三个区域"改变玩家脚下天气（区域数依赖） |
| ADR-012 | 积雪内部存 1/256 mm | 使亚毫米增量可观测 | 整毫米存放时 0.0015 mm/tick 截断为 0，A4 不可达；把分数塞进 `snow_carry` 高字节同样每 tick 归零（低位被丢） |

### 17.3 C：与既有文档的关系（谁改了谁）

| 文档 | 关系 |
|---|---|
| `prism_engine_design_vs_ue_unity_godot_zh.md` E.7 | 本文**取代**其"如果做"假设边界；其判词保留为历史决策，`crate 切法` 与 `写入只走命令` 被细化为可执行契约 |
| `prism_volumetric_engine_design_zh.md` §9 | 其"天气演化 sim"降级为**视图内数值内核 + GPU 孪生**；权威状态归本文；`weather.rs` 迁出（§1.1） |
| 同上 §13 | "全局风参数可来自 gameplay/天气" → 明确为 `EnvironmentFrame.wind`，单向 |
| 同上 §15 | 其帧预算成为 §9.2 子项（云 raymarch 不重复计） |
| `prism_water_engine_design_zh.md` | `wetness` 来源改为 `EnvironmentFrame.surface`，删除裸 `f32 rain_rate` |
| `prism_network_design_zh.md` | 本文是其环境子系统落地：命令=RPC、帧=快照、回滚=ring |
| `prism_anticheat_design_zh.md` | 天气进入"权威禁浮点 + 确定性对账"范围；客户端不得命令天气 |
| audio 设计 | `SoundscapeState` 扩展 weather 字段，来源为帧 |

### 17.4 D：术语表

| 术语 | 含义 |
|---|---|
| truth | `EnvironmentState`，唯一可变权威状态 |
| frame | 每固定步发布的不可变快照，跨 crate 唯一通道 |
| view | render/audio/physics/AI/VFX，只读 |
| claim | 某来源对某通道的临时控制权（§4.2） |
| transition | 带 tick 与进度的状态，属 truth |
| tier | T0–T3 画质档，与 `QualityTier` 正交 |
| degrade | 按 §9.4 阶梯降精度，必须上报 |

### 17.5 E：开放问题（下一轮决策）

1. 开放世界区域化如何随流式加载迁移（固定槽 vs 分区重映射）。
2. `ClimateAnchor` 10 s 降频是否让冷锋在中观层"迟到"——需实测。
3. ~~闪电如何表达~~ → **v1.1 已定**：事件由 truth 哈希生成并随帧发布（§11.5），视图不得自行生成。残留问题：单 tick 内多于 2 次放电是否要提频事件通道。
4. 存档存 profile 全文（防模组更新语义漂移）还是只存 id + hash。
5. T3 档"静态天空盒回退"是否违背"降级只降精度不降结构"（§11.3）——可能应改为"极简结构"。
6. **闪电落点的 `y` 未进事件**：truth 不查地形（避免依赖 `prism_terrain`，也避免把体素 LOD 的不确定性带进哈希）。当前约定消费端按 `(x,z)` 查地形高度；若地形查询本身随 LOD 变化，A11 需要补一条"落点高度 = 查询到的最高实体面"。
7. **单槽 claim 的"回退"语义**：`Server` 与 `Script` 同时持同一通道时，高优先级覆盖后无法回退到次优先（只有清空）。是否需要 2 槽/通道，要拿"剧情天气 + 服务器修正同时存在"的实际用例实测。
8. **判定级通道的无损下发在移动端（T2/T3）是否可行**：`wind` 2×16 bit + `temp` 16 bit 是 §7.2 的零容差要求，但移动端带宽敏感，可能要退化为"只下发判定结果、不下发字段"。这是产品取舍，不是技术障碍。
9. **`SetTimeOfDay` 的 tod 限幅未实现**（v1.5 如实记录）：§4.4 要求未来时刻走混合语义，但当前 `command.rs` 是立即写 `Clock`，state 里也没有"目标时刻"字段。补齐需要 `Transition` 增加 `tod_target_ms`/`tod_rate`，或把 tod 也纳入通道式 claim。在此之前，`SetTimeOfDay` 只能被当作编辑器/暂停态接口使用，游戏内调用必须由调用方自建节奏——这正是"文档承诺了但代码没兜住"的典型形态，故留号不藏。

### 17.6 F：红队外审处置表（v1.2）

2026-12-31 由独立评审代理按"设计完整性 / 与既有系统一致性 / 六维兜底 / 次时代判据"四视角外审，共 **17 条**（5 严重 + 8 中等 + 4 可选）；另有 2 条我方自查补充（C1/C2）。处置：**17 条全部采纳**，其中 2 条留残留项（S5 的落点高度、M2 的移动端带宽），已记入 §17.5 开放问题 6/8。

| # | 级别 | 问题（摘要） | 处置 | 落点 |
|---|---|---|---|---|
| S1 | 严重 | 帧 74 B 在 `repr(C)` 下不可实现 | **采纳且更强**：实测 72 B（非评审建议的 80 B），并为每个字段加 `offset_of!` 断言 | §6.4、§17.1 |
| S2 | 严重 | claim 栈不在 truth，回滚/存档后赢家漂移 | 改为每通道固定 1 槽（96 B 进 state），`Override` 不入档、`Server`/`Script` 必入档 | §3.3、§4.2、§5.4、§7.5 |
| S3 | 严重 | 点采样归属未定，而 T 档又要改区域数 | 新增 core 纯函数 `resolve_at` + V15 + 档位不变性门禁；删除 `regions` feature | §3.6.1、§6.3、§13.2、§13.3 |
| S4 | 严重 | Q16 截断积分器撑不起 A3/A4 | dt 折进常数 + 舍入 + 三路残余累加器 + 冰的 ±2 LSB 滞回；A3/A4 改带单位的绝对值 | §3.5、§11.2 |
| S5 | 严重 | `FlashEvent` 无落点，G1 无输入 | 事件改 12 B 并带 `strike_x/z`；G1 改为落点求交 | §11.5、§11.6（`y` 未定 → 开放问题 6） |
| M1 | 中等 | 区域块按 Q8.8 全精度发 `center`，T10 防泄露失效且 ±128 格上限 | `center_cell: [u16;2]`（8 m 格量化，±524 km），未量化不发 | §3.6、§8.1 |
| M2 | 中等 | 判定级通道被量化到低于判定精度 | 通道分"表现级/判定级"；判定级零容差 + 服务端判定 | §7.2、§7.4（移动端取舍 → 开放问题 8） |
| M3 | 中等 | 区域块 48/96/384 B 三套互斥数字 | 统一为 98→130 B 块、196→228 B 最大帧 | §6.4、§7.2、§9.7 |
| M4 | 中等 | 过渡表缺 `tod` 通道，`SetTimeOfDay` 可跳 180° | 增 `tod` 行（21.6 s/tick、最小过渡 1500 ms），并要求走 `BlendTo` 语义 | §4.4 |
| M5 | 中等 | 上限表量纲矛盾（512 MiB 注册表 vs 6 MiB 预算） | 新增 `MAX_REGISTRY_BYTES = 4 MiB`、tracks 32、keyframes 1024 | §8.2 |
| M6 | 中等 | `Tainted` 没有出口（`ResetToLastGood` 不在命令集） | 进命令集第 9 条，幂等、清 claim、`step` 继续 | §4.1、§10.2 |
| M7 | 中等 | "未知 flags 忽略"与"尾随字节拒绝"互斥 | 附加块加 `u16` 长度前缀，未知块整块跳过 | §6.4、§17.1、ADR-008 |
| M8 | 中等 | `revision` 四处语义冲突，与 `prediction` 不同源 | 拆 `step: u64`（寻址/对账）与 `cmd_seq: u32`（LWW），写明与 `prediction` 的边界 | §3.3、§5.2、§7.3 |
| O1 | 可选 | `ClimateAnchor` 与 `world_sim` 三套枚举无映射 | 加映射表 + 变体全覆盖单测 | §3.2 |
| O2 | 可选 | `tod_1024` 步进非整数，日漂 337 s | 改 `tod_ms`（1× 50、16× 800 恒整） | §3.3、§5.1、V7 |
| O3 | 可选 | 存档绕开 `prism_world_persist` 的 generation/manifest | 改为 persist 的一个 segment，复用迁移链 | §7.5 |
| O4 | 可选 | `weather` 模块 900 行上限贴着单文件上限 | 拆 `machine/transition/wind` 三文件；core 总量 5000→6000 | §6.2、§13.5 |
| C1 | 自查 | 单槽 claim 缺"回退到次优先"语义 | 记录为开放问题，不臆造 2 槽 | §17.5 #7 |
| C2 | 自查 | `MAX_FRAME_BYTES` 与真实最大帧不匹配 | 196 → `MAX_FRAME_BYTES = 256` | §8.2 |

**评审同时确认成立的既有事实**（本文 §1 的缺陷表因此未被推翻）：`publish_weather`（`pkg/prism_render_scene/src/shading/volumetric_clouds/settings.rs:238`）仅测试调用、两个 `WeatherField` 不相识、`pkg/prism_render_scene/src/shading/volumetric_clouds/abi.rs:72-86` 的第四通道与 `pkg/prism_render_architecture/src/volumetric/weather.rs:5` 语义冲突、`pkg/prism_world_persist/src/migration.rs:19` 相邻迁移语义、§9.6 的预算设施挂接点、§5.4 的 ring 账（64×512 B）。

---
