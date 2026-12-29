# Prism 输入设备闭环验证记录

日期：2026-10-21

本文记录 `prism_audio_device` 输入控制面与 `prism_audio_ecs` 输入接线的可验证边界；纯逻辑测试、默认跳过的 smoke test 与真实硬件验收分开统计。

## 已验证

- `CpalInputCatalog`：输入端点按稳定 CPAL ID 排序；首次成功轮询只建立 baseline；后续轮询报告 added/removed/default-route delta；枚举失败不提交半成品 baseline。路由通知是显式 polling，不是 OS push notification。
- lifecycle：paused open、`start`、`stop`、重复 start/stop 的状态错误；`Stopped -> Running -> Recovering -> Running/Failed`。每个 stream generation 使用独立 fault latch，状态迁移不依赖 event-log 是否成功入队或是否已消费。
- recovery：固定 ID 与 follow-default 均只在 reopen 时解析；健康 stream 不会因 catalog polling 自动迁移。route lookup、配置、build、play 失败共用固定 3 次预算，耗尽立即进入 terminal `Failed`；recovering 时 stop 会退休旧 stream 并取消恢复意图。旧 generation 的 fault 不会污染新 generation。
- event-log：固定 64 个槽位；满时丢弃新诊断记录并累计 `dropped`。`sequence` 是唯一发号票据，不是时间戳；并发 producer 的入队顺序不保证等于票据顺序。诊断日志不承担状态 replay。捕获环溢出事件只交付一次。
- RT 边界：输入 callback 只做 native PCM 转换、整帧入 ring、原子 fault/error 记录和有界诊断入队；不枚举、不 reopen、不分配、不阻塞。sink 必须保持单一活跃 producer，否则并发 per-sample push 可能交错帧。

## 可复现命令与结果

在低磁盘条件下使用 `CARGO_INCREMENTAL=0` 与测试 debug 信息关闭配置，并串行执行：

```text
CARGO_INCREMENTAL=0 CARGO_PROFILE_TEST_DEBUG=0 \
  cargo test -j1 -p prism_audio_device --lib --tests --no-fail-fast
```

结果：33 个 library tests、11 个 integration tests 通过。`physical_device.rs` 与 `physical_input_device.rs` 在未设置 `PRISM_AUDIO_REQUIRE_DEVICE=1` 时是明确 skip；这种 `ok` 不构成硬件证据。

特性检查：

```text
CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 cargo check -j1 -p prism_audio_device --no-default-features
CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 cargo check -j1 -p prism_audio_device --all-features
CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 cargo check -j1 -p prism_audio_ecs --no-default-features
CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 cargo check -j1 -p prism_audio_ecs --all-features
```

结果：设备 crate 两项和 ECS crate 两项均通过。`cargo fmt -p prism_audio_device -p prism_audio_ecs -- --check` 通过。

## ECS 输入控制面接线（2026-10-21）

`prism_audio_ecs::input` 在设备层契约之上提供独立、业务中立的输入插件，不依赖项目组件，也不要求安装输出插件：

- `AudioInputPlugin<F>` 注册 non-send `AudioInputRuntimeHost` 和 `Last` 阶段的 `audio_input_frame`；`AudioInputBackendFactory` / `AudioInputBackend` / `AudioInputStream` 可注入测试或平台后端。默认特性的 `CpalAudioInputPlugin` 使用真实设备层；`--no-default-features` 保留通用接口，不链接 CPAL。
- `AudioInputConfig` 指定 ring 声道/容量及按 app frame 计数的 polling 间隔，间隔为零禁用自动 polling；`AudioInputCommands` FIFO 接受 `PollCatalog`、`Select(Default/Device(id))`、`Start`、`Stop`、`Recover`。`Select` 只开 paused stream；成功后才替换旧流和 ring，失败保留当前流、选择与已有样本。非法 ring 维度返回错误而非 panic；零帧容量按一帧分配。
- `AudioInputCatalog` 保存最后一次成功快照；CPAL adapter 每次仅枚举一次，ECS 从同一快照计算 added/removed/default delta，并发送 `AudioInputCatalogChanged`。首次成功只建立 baseline，枚举失败不覆盖 baseline，无变化不发事件。默认路由改变不会迁移健康流。
- `AudioInputStatus` 投影 state、协商格式、generation、恢复次数、溢出样本数、缓存帧数及最后错误/事件。`AudioInputEventRecord` 保留设备层 sequence/generation；每 tick 最多投影 64 条生命周期记录。sequence/generation 作用域是当前成功选择，重新 `Select` 会重置，不能当作全局单调时钟；控制错误通过 `AudioInputError` 事件同步暴露。
- 恢复必须显式发送 `Recover`，普通 tick 不自动重试；CPAL 的三次恢复预算和 terminal `Failed` 语义由设备层执行。恢复保留 ring 旧样本；重新选择成功则换新 ring。插件 shutdown 退休 host/stream 并清空 capture、status、待处理命令，后续 tick 不自行重建 host。
- `AudioInputCapture::drain_into(&mut AudioBuffer)` 由应用在非 RT 系统消费；控制系统仅更新统计，不抢先 drain。`Last` 前的消费者会看到上一 tick 的控制结果；需要本帧控制结果时须显式安排在 `audio_input_frame` 之后。输入样本不会自动接入播放图、录音或语音业务。`capture_channels` 必须匹配 endpoint；开流不做重采样或声道转换。drain 到引擎 buffer 时可丢弃多余声道或补零，不是空间下混。

验证命令复用同一个独立 target，串行执行，避免重复构建和清理共享 target：

```sh
export CARGO_TARGET_DIR=/private/tmp/prism-audio-ecs-target
export CARGO_INCREMENTAL=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_PROFILE_DEV_DEBUG=0
cargo test -j1 -p prism_audio_ecs --no-default-features --tests
cargo test -j1 -p prism_audio_ecs --tests
cargo test -j1 -p prism_audio_ecs --all-features --tests
```

输入专用的 12 个 deterministic tests 覆盖 baseline/delta、periodic polling/失败保留/无变化、选择/start/stop/FIFO、切换失败保留旧流、成功替换/退休、默认路由与显式恢复、三次恢复失败、capture drain/overflow 统计、非法 ring 维度与 shutdown。它们验证 ECS 接线，不验证物理 callback 或平台 recovery。

## 严格硬件证据与未完成项

严格命令：

```text
PRISM_AUDIO_REQUIRE_DEVICE=1 CARGO_INCREMENTAL=0 CARGO_PROFILE_TEST_DEBUG=0 \
  cargo test -j1 -p prism_audio_device --test physical_input_device -- --nocapture
```

当前受限执行环境中的原始结果：在输入枚举阶段失败，错误为：

```text
input enumeration is required: device configuration query failed: An error unknown to the coreaudio-rs API occurred, OSStatus: 560947818
```

随后请求沙箱外复核时，审批服务两次返回 `stream disconnected before completion: The service is busy`，命令未执行。因此当前没有可宣称的真实 callback frame、拔插恢复或默认路由切换证据；该错误也不能单独证明主机没有麦克风。

仍未完成的真实主机 gate：

1. 真实输入 endpoint 的 enumerate/open/play 与 callback frame arrival。
2. 真实 unplug/replug 后的 CPAL error callback、reopen、generation 轮换和 bounded recovery。
3. 真实默认输入切换/设备消失/设备恢复，以及跨平台后端矩阵。
4. OS 原生 push notification；当前契约是显式 polling。
5. recovery 后的时间戳、跨 generation 样本标记、无缝 gap compensation 与 sample-rate conversion；当前仅保留 ring 中已有样本并重新协商 endpoint。

ECS 输入 catalog/capture/recovery 接线已实现；设备开流与恢复仍由 `prism_audio_device` 拥有。上述真实主机 gate 未因此变为完成。

输出设备 recovery 的 fake 测试、默认 skip 的物理测试和输入纯状态测试都不能替代上述真实输入硬件 gate。
