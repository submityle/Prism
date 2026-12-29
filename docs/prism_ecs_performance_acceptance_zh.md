# ECS 受控性能门禁：协议、操作与本机证据

核查日期：2026-10-22。本文收口性能验收工具和工作流，不修改 ECS 核心或 `prism_ecs_design_zh.md`。**当前 portable 已真实重采并独立验证 13/13 通过，Python 全测试 114/114 通过；Linux 受保护独占 runner 的真实性能验收仍未取得。** 本次只新增原预算锁定/旧源码哈希拒绝回归、同步真实采集基线及本文；保留现有 `gate.py`，不修改 `scale.rs`。复用已有 target，未清理/新建 target、未 add/commit。§5、§7、§8 保留此前历史检查点，当前证据以 §9 为准。ECS 正确性矩阵及核心并行改动由主线程负责，不计入本次通过项。

## 1. 对照设计要求的完成状态

设计主文档 §17.1 明确历史本机耗时不能替代当前受控证据；§21 要求正确性与受控性能基线、回归阻断；§22 仍保留受控 P50/P95/P99、更多变化分布及完整性能目标未验收的边界。本次不将这些目标标成已完成。

| 范围 | 本次结果 | 不能据此宣称 |
| --- | --- | --- |
| `.github/workflows/ecs-performance.yml` | 保持 PR / merge_group / push 的 portable complexity 与正确性检查；补充真实 Rust emitter → collector smoke，复用同一 release target | 本轮未运行 workflow；共享 `ubuntu-latest` 的计时不是硬件验收；required-check 配置未验证 |
| `.github/workflows/ecs-performance-controlled.yml` | 保留手动触发、environment、专用 runner 标签、CPU 集及显式基线操作；采样/录制/比较使用同一版本化政策，采集 5 个独立进程 | YAML 的 environment/label/concurrency 不证明服务器已配置审核保护，也不能隔离其他 workflow 或主机进程 |
| `tools/ecs-perf/gate.py` | V1 producer 配置声明、V2 样本行、schema 3 容器；5 × 101 样本、逐进程及跨运行统计、各分位最坏进程阻断，严格类型/字段、指纹与政策兼容校验 | 比较器自测和诊断自比较不证明 ECS 性能达标 |
| 基线 | controlled 基线只允许从真实受控测量显式建立；portable-baseline 已从 §9 真实 measurement 重新录制，13 项计数预算及零容差完全保留 | 不手改哈希冒充已重采，不创建虚构 Linux 性能基线，不自动升级旧数据 |
| 本机证据 | §5、§7、§8 保留历史证据；§9 是当前 Python 全绿及两轮真实 portable 结果 | 不把合成协议、portable 计时或旧证据当成受控验收 |

## 2. 可重复的采样及输出契约

受控及诊断通路运行同一个 `scale` 测试 `perf_gate::controlled_samples`：`--locked --release`、features `multi_thread,simd`、`--exact --ignored --nocapture --test-threads=1`。只有受控通路要求 Linux CPU affinity、明确独占确认和干净工作树。

一次 measurement 串行执行 **5 次独立 Cargo/test 进程启动**。每次重新运行完整测试，各指标重新执行 5 次预热，再保留 101 次原始计时；预热不进入统计。只共享编译 target 缓存，不复用 World/allocator/线程池状态。逐次等待进程结束后才启动下一次，不并发、不中途重试、不剔除慢运行、不自动延长采样或挑选通过的子集。Cargo 检查/编译成本不进入 producer 输出的计时。每进程先输出一次配置声明，再输出带前缀的样本单行 JSON：

```text
PRISM_ECS_PERF_CONTRACT_V1 {"protocol":"PRISM_ECS_PERF_V2","samples":101,"warmups":5,"dirty_writes_per_sample":10000,"dirty_writes_per_window":5000,"dirty_queries_per_sample":2,"dirty_rows_per_chunk":32,"column_change_log_capacity":8192,"dirty_gap_writes_per_window":10000,"dirty_gap_queries_per_sample":1}
PRISM_ECS_PERF_V2 {"metric":"dirty_idle","sample":0,"ns":3753292,"units":10000}
```

声明必须唯一、位于全部样本之前，且与采集器固定配置逐字段/类型一致；缺失、重复、延后、未知版本、额外/重复 JSON 字段均拒绝。workload contract 同时绑定声明协议与配置，旧 schema 3 若没有该 producer 契约仍不兼容。声明与源码指纹不是运行行为的密码学证明；工作流先以真实 Rust 的 `emit_controlled_contract` / `emit_samples` 执行合成 smoke，再由 `validate-controlled-output` 验证实际 stdout，补上 producer/consumer 联调。smoke 仅返回固定的合成 100 ns，不建立 ECS 性能证据；验证命令不生成 measurement，始终报告 `acceptance_eligible=false`。

上例使用历史本机诊断 P50 数值说明字段形状，不冒充原始第 0 个样本。原始样本现在保存在 `runs[0..4].metrics.<name>.samples_ns[0..100]`。每个 run 有连续有序且唯一的 `run_index` 和 `launcher_pid`；后者是采集器直接启动的 **Cargo PID**，不是 Rust 测试 PID，也不是独占或进程独立性的密码学证明。独立性来自每轮新的进程启动；操作系统允许 PID 重用，不能只凭 PID 是否不同判断独立性。

任一进程缺失/重复样本、未知指标、错误 workload units、零/负/非整数/超出 u64 的耗时，或进程数、run_index 不符合契约，均拒绝。Cargo 非零退出时，即使该轮已经输出全部合法样本，也放弃整次 measurement，不发布部分文件。成功的前几轮不能单独成为基线。

measurement/baseline/report 容器 schema 为 **3**（样本行协议仍为 V2）。measurement/baseline 包含 kind、时间、完整命令、source、原始 runs、machine/build/contract/policy 及四个 SHA-256。原始纳秒值不裁剪、不剔除离群值。旧 schema 2、旧 policy schema 1 或只有顶层 `metrics` 的单进程数据均 fail closed；不能改 schema 数字或把旧数组切分/复制成多进程数据来升级。

report 的 `metrics.<name>.baseline/candidate.runs` 记录每进程样本数、min/max、mean、MAD、P50/P95/P99。`across_runs.p50/p95/p99` 分别保留 5 个进程分位值、min/median/max/mean/MAD、极差、`极差 / 中位数 × 100` 和最坏 run 索引；`gate_ns` 取每分位跨进程最大值。`statistics` 明确 `process_runs=5`、`samples_per_process=101`、总样本数 505，绝不把它报告成一个进程的 505 样本 P99。

每进程分位算法为 nearest-rank：将 101 个样本升序排序，取 `ceil(q * 101)` 的一基位置，即 P50 第 51、P95 第 96、P99 第 100。101 样本让 P95/P99 不再都退化成 9 样本的最大值；5 进程统计提供重复运行差异的可见证据，但 P99 仍是经验分位，不是长期尾延迟 SLA 或置信区间。全新进程也不等于重启机器、清空操作系统页缓存或消除温度/时间序列相关性。

| 指标 | 每次采样工作量与计时口径 |
| --- | --- |
| `spawn_batch` | 新 World 中创建 1,000,000 个实体；销毁不计时 |
| `serial_propagate` | 对 1,000,000 个实体执行可变串行传播 |
| `parallel_propagate_1` / `parallel_propagate_4` | 同规模传播，显式建立 1/4 线程池，batch size 1024 |
| `query_cache_idle` | 1024 次建立查询迭代器，不遍历全部行 |
| `dirty_idle` | 同一空变化窗口，一批 10,000 次查询；每次报告的 len 累加及逐次销毁在计时区，最终正确性断言在区间外；报告为整批 ns，不是单次 ns |
| `dirty_clustered` / `dirty_scattered` | 每次预热/样本推进两个新的前向窗口，每窗 5,000 写、1 次查询；样本共 10,000 写、2 次查询，耗时为两个查询区间之和，units=2（query_calls），不除以 2 或 10,000 |
| `dirty_gap_fallback` | 独立的新单窗 10,000 写，超过 journal 容量 8192；强制 gap 恢复，1 次查询，units=1（query_calls）；不与前向指标合并 |
| `changed_scan` | 单独建立 10,000 行散布变化窗口，在相同百万行 world 上执行 Changed 行扫描；不宣称消费前向 journal |
| `simd_add` | 1,000,000 个 f32 元素相加 |

当前 producer 的 dirty world 使用 512 字节 `DirtyCell`、每 chunk 32 行，共百万行；在 spawn 后先用空窗建立 cursor。聚集 stride=1、散布/gap stride=100；每窗须命中至少 9 个不同 chunk，越过 small-candidate inline 路径，实际计时 `dirty_chunks_with_stats`。写入、期望集合构造、正确性断言和返回报告销毁均在上述三个非空 dirty 指标的计时区外。

前向每窗断言 `journal_gap=false`，journal records/candidate marks 均为 5,000，summaries 和 archetype index entries 均为 0；gap 每窗断言 `journal_gap=true`，journal records 为 0，summaries/index entries 均大于 0。两条路径都核对输出集合、排序、基数及匹配 archetype 数；producer 的负向 Rust 契约拒绝将 overflow 伪装成 forward 或将 retained window 伪装成 gap。当前源码包含这些断言；本次只实际运行 portable Rust workload，没有运行上述百万行 controlled workload 或对应的 `perf_contract_` 测试，不代替主线程的正确性矩阵。

所有 controlled 指标的原始 `ns` 都是每样本总耗时（`duration_unit=ns_per_sample_total`）。dirty/query-cache 的单位为查询次数，SIMD 为 f32 元素数，其余为实体数；比较器保留原值，不做隐式归一化。上述覆盖仍不证明所有变化比例、结构变更、写入成本、下游消费或严格 `O(change)`。§5/§7 的旧计时区、旧 metric 集和历史重放结果不与当前量具混用。

## 3. 指纹、兼容性及失败边界

Linux 机器指纹记录 managed ID、hostname、OS/kernel、架构、逻辑 CPU 数、CPU 型号/vendor/family/model/stepping/microcode/flags、有效 affinity、总内存、cpufreq governor/boost 与可读取的 cgroup CPU/内存限制。受控采样要求 `sched_setaffinity` 成功，并至少固定 4 个允许的逻辑 CPU；子进程及新工作线程继承 affinity。这不是线程与物理核一一绑定或 NUMA/内存页绑定证明，具体拓扑选择由 runner 管理员审核。

构建指纹记录 `rustc -Vv`、Cargo 版本、release profile、features、相关 Rust/Cargo/动态库/allocator 环境覆盖、Cargo 配置文件及 workspace manifest 哈希；workload contract 记录进程次数、每进程样本/预热数、串行新进程执行方式、nearest-rank、最坏进程聚合、指标 units 及单位名称、完整 `scale.rs` 和 `gate.py` 哈希。`dirty_layout` 与 `dirty_timing` 固定布局、indexed forward/gap 路径、查询与写入次数、计时边界和预期遍历计数；修改或遗漏此语义即使重算 checksum 也拒绝。source 记录起始 Git revision、dirty 状态、Cargo.lock 哈希，以及 `workspace_content` 的文件数和内容摘要。后者按源码后缀、manifest/构建配置覆盖工作区源码的保守超集，包含 ignored/untracked 源码输入，排除 target、输出和凭据目录；不是完整工作树快照。所有配置在采样开始读取，每个受控/诊断进程前复查 source，结束后复查机器、构建、量具/采集器、source 内容/revision/dirty/lockfile 及 policy；任何漂移均放弃整次结果。受控入口拒绝起始 dirty checkout。哈希是运行时计算，不是预先写死的 producer 常量。

portable contract 同样绑定完整 `scale.rs`、`gate.py` 哈希及精确的 13 个 workload 点/changed_units/比较方式；旧 contract 即使手工重算 checksum 也不能通过。13 项包含成本上限与正确性基数：`dirty_chunks_output`、`changed_scan_rows`、`dirty_merged_candidates`、`dirty_reported_chunks` 必须精确相等且零容差，少报也失败；其余为工作计数上限，仓库旧基线容差仍全部为 0。四组各 9 个计时只作诊断，不能覆盖计数失败，也不提供 controlled 资格。portable 在 Cargo 前快照/校验基线并检查已有输出；采集前后复查 contract 和 source revision/dirty/lockfile，失败不发布测量。录制基线记录测量摘要、时间、命令与 source provenance；这些不是签名，不能证明手工输入是真实采集。

wire 与持久化 JSON 统一拒绝重复字段和所有非有限数字，包括 `NaN`、`Infinity` 与溢出的 `1e999`；浮点/布尔值不能冒充整数契约。

比较要求两端 machine/build/contract 内容及其校验和一致，contract 必须符合当前工具和量具；两端嵌入的 policy 还必须与显式比较 policy 完全匹配。重复次数、样本/预热、执行方式、分位或聚合配置改变，即使重算 checksum 也不能绕过固定契约校验；JSON 浮点/布尔值也不能冒充整数配置。source revision、Cargo.lock 和 workspace 内容可以跨候选版本不同，作为 provenance 保留而非跨版本强制相等，允许比较实现/依赖更新造成的性能变化；同一次采集内的源码漂移则拒绝。修改量具/采集器、工具链、构建或政策不能混用旧基线；必须解释变更并显式重新接受。指纹校验不是签名，也不检测排除范围之外的文件变化、背景进程、热降频或外部资源争抢；runner 应为冻结源码的独占环境。

macOS 仅支持 `diagnostic-measure`：读取可用系统字段，受限硬件查询保留 null，不能以缺失硬件信息推断型号或内存。诊断文件使用 `diagnostic-measurement` / `diagnostic-baseline` / `diagnostic-report`，始终 `acceptance_eligible=false`；受控 `record-baseline`、`compare` 拒绝这些 kind，不能自动提升资格。

## 4. 阈值及基线生命周期

政策由 `tools/ecs-perf/controlled-policy.json` 版本化管理，当前 **policy schema 2**，精确声明 `sampling` 六项配置及 P50/P95/P99 预算（10% / 15% / 20%）。不是仅声明最低样本数；采样前、录制基线和比较时都必须合法且匹配。`measure` / `diagnostic-measure` / 两种 `record-*-baseline` 的 `--policy` 默认指向仓库文件，workflow 显式传入；比较强制指定 `--policy`。文件与 Python dict 入口均验证，未知/缺失字段和不合法阈值均拒绝。这是工程策略，不是设计主文档给出的绝对性能保证，也不由共享主机噪声反向拟合。

每指标、每分位独立比较 `max(candidate_process_quantiles) <= max(baseline_process_quantiles) * (1 + budget/100)`，任一超限即失败。两端使用完全相同的最坏进程聚合，不按进程序号强行配对，也不合并原始样本。边界包含等号，用 decimal 判定，避免 `100 * 1.15` 的二进制浮点误差误拒 115 ns。不能用中位数通过覆盖 P95/P99 回退；例如仅一个进程出现两条慢样本，也会参与该进程 P99 判断而不会消失在 pooled 505 样本里。

最坏进程策略不是统计显著性检验；异常偏慢的旧基线仍可能放宽比较上限。必须审阅基线的跨运行离散度和独占条件，本轮不编造稳定性阈值或宣称 5 次运行足以证明稳定。任意政策变更（包括预算）都导致 policy mismatch，需审阅后以新政策重新采样并显式接受基线，不能只放宽命令行阈值。

- 退出码 0：指定比较通过；诊断仍无受控资格。
- 退出码 1：数据兼容但至少一个门槛回退。
- 退出码 2：参数、文件、协议、指纹、受控资格或 Cargo 执行无效。

测量/报告不覆盖已有文件；基线创建默认 no-clobber，只有显式 `--replace` 才替换。JSON 经同目录临时文件、flush/fsync 后原子发布；此处不宣称文件系统断电耐久性。禁止把报告路径或便携输出指向输入基线/测量。

受控 workflow 的 operation 明确分为 `compare`、`create-baseline`、`replace-baseline`；默认 compare，缺基线直接失败，不隐式录制新基线。compare 先快照实际基线输入，后续比较及 artifact 使用此快照；measurement、report、baseline、policy 均可随运行保留。创建/替换只有成功后才复制接受结果，失败不把旧基线冒充为新接受结果。

## 5. 历史本机执行证据（单进程 schema 2，非本轮验收）

本节保留先前实际执行的记录、数值与哈希，不代表当前 schema 3 的运行。本轮未重跑这些命令；新版门禁会拒绝这些旧 measurement/baseline。它们不得自动升级或替代 5 次独立进程的正式采样。

沿用现有 session `40535`，轮询确认退出码 0 后才进行比较；没有重启量具或清理 target。量具测试 1 passed，正式执行 96.27 s，输出 10 × 101 条样本。

该次历史采样环境为 Darwin 27.0.0、arm64、8 个逻辑 CPU，Rust/Cargo 1.96.1、LLVM 22.1.2、release、features `multi_thread,simd`。`sysctl` 受到运行权限限制，CPU 型号、机型、物理核数及内存等硬件字段为 null；未猜测或补造。未绑定 Linux CPU 集，也没有证明独占或背景负载稳定。

采样 source revision 为 `12994a95fbf540ae1708e32f093d3cef043efe94`，`dirty=true`；它只记录采样起始 revision，不能复现所有并行工作的未提交内容，不能冒充本次最终 commit 的干净快照。Cargo.lock SHA-256 为 `ad037a257382b8510e4a220b7f9b9fb3adbc994dfab40f8a3fb6dfa40039b10c`。量具 SHA-256 为 `60e8e7177bdb3b8b719f50a3ab96626b216310beac10291314f9dd0cc6b756f5`。

| 本机诊断指标 | P50 ns | P95 ns | P99 ns |
| --- | ---: | ---: | ---: |
| `spawn_batch` | 87350166 | 1237818291 | 1601393375 |
| `serial_propagate` | 66299500 | 149826792 | 189193041 |
| `parallel_propagate_1` | 167405167 | 240119750 | 324151333 |
| `parallel_propagate_4` | 382972291 | 551380583 | 652718708 |
| `query_cache_idle` | 15625 | 123916 | 314625 |
| `dirty_idle` | 3753292 | 15094292 | 24669208 |
| `dirty_clustered` | 2000 | 2209 | 3333 |
| `dirty_scattered` | 96666 | 262083 | 409708 |
| `changed_scan` | 4048584 | 14891417 | 20483334 |
| `simd_add` | 313041 | 3637625 | 9056166 |

上述尾部波动及四线程耗时不构成受控收益/退化结论。只作为真实诊断输出留证。

证据目录：`/private/tmp/prism-ecs-perf-final.VREMqf`；沿用 target：`/private/tmp/prism-ecs-perf-final.VREMqf/target`。原始文件保留在本机临时目录，可能被系统回收，本文中的结果表、环境、命令及 SHA-256 是提交内的持久记录，不声称临时文件已上传 GitHub。

| 文件 | SHA-256 |
| --- | --- |
| `diagnostic-measurement.json` | `1e33cb7c034f758f9a3c48b76d92d44f5663fde3ce6644092900983f88f88ef9` |
| `diagnostic-baseline.json` | `a02c7cbcf6043ff2679c16a10b9261452791644ca8119f31c8262069168ae3eb` |
| `diagnostic-report.json` | `3678dacbf1e8de632d079d1abe5b1e0d0b2a5052fcc30394926ade03c7753649` |
| `portable-recheck-measurement.json` | `902fa8526ec6e9c9fe4869483f1b370d7e4f8991c2e31b5558d066cb93d4af7c` |
| `portable-recheck-report.json` | `cff0a4ac8fcfa985f8f3e9e5c2fc63ce50d98b0287139379b503db178d798934` |

已执行的诊断记录/比较命令如下，不重新构建：

```bash
python3 tools/ecs-perf/gate.py record-diagnostic-baseline \
  --measurement /private/tmp/prism-ecs-perf-final.VREMqf/diagnostic-measurement.json \
  --baseline /private/tmp/prism-ecs-perf-final.VREMqf/diagnostic-baseline.json
python3 tools/ecs-perf/gate.py diagnostic-compare \
  --measurement /private/tmp/prism-ecs-perf-final.VREMqf/diagnostic-measurement.json \
  --baseline /private/tmp/prism-ecs-perf-final.VREMqf/diagnostic-baseline.json \
  --policy tools/ecs-perf/controlled-policy.json \
  --report /private/tmp/prism-ecs-perf-final.VREMqf/diagnostic-report.json
```

两条退出码均为 0。这里基线直接来自同一份 measurement，**是自比较**：30 个分位判断通过，只验证持久化与比较链路，不是两轮独立采样，不证明任何跨版本回退目标。

其他本机验证：

- `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tools/ecs-perf -p 'test_*.py' -v`：16/16 通过。包含合成回退的退出码 1、无效输入的退出码 2、P50/P95/P99 独立阻断与等号边界、资格隔离、缺失/重复/损坏协议、指纹、no-clobber、失败 Cargo 不发布文件等；合成输入不是硬件证据。
- `cargo test --locked --offline --release --target-dir /private/tmp/prism-ecs-perf-final.VREMqf/target --manifest-path pkg/prism_ecs/Cargo.toml -p prism_ecs --features multi_thread,simd --test scale perf_contract_ -- --test-threads=1`：2/2 通过，使用已有 target。
- `portable --baseline tools/ecs-perf/portable-baseline.json --target-dir /private/tmp/prism-ecs-perf-final.VREMqf/target --output /private/tmp/prism-ecs-perf-final.VREMqf/portable-recheck-measurement.json --report /private/tmp/prism-ecs-perf-final.VREMqf/portable-recheck-report.json`：实际以 `python3 tools/ecs-perf/gate.py` 调用，退出码 0，13/13 工作计数通过，容差全部为 0。portable 的 9 样本计时仅诊断，不参与该通过判定。
- 本机 `measure --controlled-machine --cpu-set 0-3` 退出码 2：`controlled CPU pinning requires Linux sched_setaffinity`，没有生成受控 measurement。
- 对真实诊断文件调用 `record-baseline` 退出码 2：`record-baseline requires an acceptance-eligible measurement`，没有生成受控 baseline。

## 6. 外部 Linux runner 的实际验收流程

管理员需在 GitHub 配置带审核/分支限制的 `ecs-performance` environment，维护标签为 `[self-hosted, linux, x64, ecs-perf-exclusive]` 的专用 runner，并设定四个 environment vars：`ECS_PERF_MACHINE_ID`、`ECS_PERF_BASELINE_PATH`、`ECS_PERF_TARGET_DIR`、`ECS_PERF_CPU_SET`。两个路径必须绝对；persistent baseline 位于 checkout 及会被清理的临时目录之外；CPU 集至少 4 个允许逻辑 CPU，需按物理拓扑、SMT/NUMA 和主机保留核安排审核。

固定机器、内核、工具链、功耗/governor/boost 和构建配置；停止其他 workload，限制该 runner 不被其他作业复用。workflow concurrency 只串行化同组运行，不能代替主机独占管理。§9 已完成本机 portable 真实重采和独立比较；仍须由主线程完成 ECS 正确性回归、确认最终量具，再建立正式受控基线。后续任何 `scale.rs` 或 `gate.py` 编辑都会改变指纹并使当前 portable 基线失效，必须重新验证并同步，不能视为现在已永久冻结。目标 checkout 必须已提交且干净，先通过比较器自测、确定性契约及真实 emitter 的合成 wire 验证，再采样。每次 measurement 需要完整 5 进程的时间及内存/磁盘预算；保留现有共享 target，不要求清理或创建五份编译产物。

首次在经过审阅的代码上手动 dispatch `create-baseline`，审核并保存原始 artifact；之后在同硬件配置、相同量具下 dispatch `compare`。任一分位超预算或指纹不兼容都失败并保留证据。只有明确接受新的基准契约/配置时才使用 `replace-baseline`，不能为掩盖回退自动重录。

本机没有验证 environment 审核设置、runner 在线/独占状态、Linux 绑核及完整机器指纹采集、持久基线权限、真实 artifact 上传、真实基线建立与后续候选比较成功。手动 workflow 的失败也不会自行成为所有 PR 的 required check；若要声称 §21 的受控回归已阻断合入，还需由仓库管理员接入发布/合入治理并提供实际记录。上述外部状态以及更多 workload 的性能目标继续保持“未证明”，不由本次工具收口替代。

## 7. 历史 independent-process repeats 验证（旧 producer，非当前结果）

本节记录此前实际运行，不代表 §2 当前 forward/gap 契约；以下“当前 producer”只指该历史采集时点。其 53 项 Python、3 项 Rust 契约和 10 指标 smoke 均不是本轮结果。旧基线绑定 `7c29fb44…`，当前工具明确拒绝复用它，不能以本节的 13/13 通过声称现在已经对齐。

执行：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tools/ecs-perf -p 'test_*.py' -v
```

53/53 通过（1.724 秒）。新增回归覆盖逐进程原始样本及跨运行统计、双端最坏分位聚合、单个进程尾部回退、旧 schema 拒绝、精确进程数/索引/采样配置、重算 checksum 仍不兼容、dirty 计时边界语义及其篡改/遗漏拒绝、policy 文件与 dict 入口、policy 指纹绑定、进程中途非零/输出损坏/启动失败不发布也不重试，以及逐进程边界的机器/构建/source/量具/采集器/policy 漂移。还验证进程必须等待退出后再启动下一轮、已有输出不覆盖、错误政策的 `--replace` 不破坏旧基线，以及 CLI 不允许临时修改采样/重复次数。新增 producer 声明不匹配/缺失/重复/顺序、JSON 重复或额外字段、portable schema/kind/类型混淆、逐项计数回退、changed_units 差异、缺失/重复计数点、容差边界、诊断计时不掩盖计数回退、CLI 退出码及失败报告保存、仓库基线与当前 producer 绑定等用例。

其中一个集成测试真实启动 5 个轻量 **Python 合成 producer**，验证独立子进程、管道、等待退出及分离的样本保留；其余测试使用合成数据和受控 mock。测试没有启动 Cargo、不写 ECS target、不更新 producer 常量或正式基线，不构成真实 ECS 多进程性能证据。

另行执行以下小型 Rust/portable 验证，全部复用 `/private/tmp/prism-ecs-perf-final.VREMqf/target`，未运行百万实体的 ignored 受控测试：

```bash
cargo test --offline --locked --release --jobs 1 \
  --target-dir /private/tmp/prism-ecs-perf-final.VREMqf/target \
  --manifest-path pkg/prism_ecs/Cargo.toml -p prism_ecs \
  --features multi_thread,simd --test scale perf_contract_ -- --test-threads=1
```

3/3 通过，增量编译 26.13 秒、测试 0.00 秒。随后用相同构建配置精确运行 `perf_gate::perf_contract_controlled_protocol_smoke -- --exact --nocapture --test-threads=1`，将 stdout 保存到 `/private/tmp/prism-ecs-protocol-check.lhFFAJ/producer.txt`，再执行：

```bash
python3 tools/ecs-perf/gate.py validate-controlled-output \
  --input /private/tmp/prism-ecs-protocol-check.lhFFAJ/producer.txt
```

退出码 0，得到 `kind=protocol-validation`、10 指标、每指标 101 样本、`acceptance_eligible=false`。合成 smoke 使用真实 producer 发射器并验证每指标实际调用 `5+101` 次；不运行 ECS workload、不量测硬件。

另以 `CARGO_BUILD_JOBS=1` 执行 `portable-measure` 获取当前真实输出，再同步 portable-baseline；对照旧文件，13 项工作计数、world_units、changed_units 和所有零容差均不变，只更新完整 `scale.rs` 哈希、契约 checksum 及实际的 4 × 9 条诊断计时。随后再次独立执行：

```bash
PYTHONDONTWRITEBYTECODE=1 CARGO_BUILD_JOBS=1 python3 tools/ecs-perf/gate.py portable \
  --baseline tools/ecs-perf/portable-baseline.json \
  --target-dir /private/tmp/prism-ecs-perf-final.VREMqf/target \
  --output /private/tmp/prism-ecs-protocol-check.lhFFAJ/portable-recheck.json \
  --report /private/tmp/prism-ecs-protocol-check.lhFFAJ/portable-report.json
```

退出码 0，13/13 工作计数通过；Rust portable 测试每次耗时 0.02 秒。当前 producer SHA-256 为 `7c29fb44b46dfe3d4d2f09a025dafd9ae7c93cc3339c1c96cac6478eda9de7ba`，portable contract checksum 为 `7815a9ebd0011d6d03e6fa2f21cb5062932c0cccde4582c0d87b380803599fdc`。该测量起始 revision `67d5fa8bed5bb823121d82a09ef2bea365459c81`、`dirty=true`，只作本地可移植计数回归；不提供受控验收资格或完整共享工作树复现承诺。

本轮证据目录 `/private/tmp/prism-ecs-protocol-check.lhFFAJ`（临时文件未承诺长期保存）：

| 文件 | SHA-256 |
| --- | --- |
| `producer.txt` | `f709e26022895f0a4c11ef68a5cee533bef52c83c137216bb248fe26cdcf28c8` |
| `portable-measurement.json` | `fdbaaf6246039fb26e61abbbdd564a7f3a3e09768d8a5c65e258cadf83e0b3c7` |
| `portable-recheck.json` | `26ad3e3c720c909f79094f839e9b3bb60872d33837b1197b5dabae7d75cad9e6` |
| `portable-report.json` | `7c42d584e8be9d6eafdeb995d5d3f9f32442c889e334891947dbb036feb99c85` |

`rustfmt --edition 2024 --check pkg/prism_ecs/tests/scale.rs` 及范围内 `git diff --check` 通过。结束时本任务无 live Cargo；未清理 target，磁盘可用约 1.7 GiB。该证据不包含主线程负责的 `dirty_window_matrix` 或 ECS 全量回归结果。

## 8. 重采前历史检查点（2026-10-22，非当前结果）

本节保留此前工具收紧后的失败与待办记录；下文“本轮”指该历史检查点。此后已按 §9 完成真实重采及独立验证，不应再用本节的 68 项/旧基线状态判断当前结果。

本轮实际执行：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tools/ecs-perf -p 'test_*.py'
```

结果：68 项，67 项通过、1 项 ERROR，1.951 秒，退出码 1。唯一错误是 `PortableComparisonTests.test_repository_baseline_binds_current_producer_and_zero_tolerances`：`incompatible portable workload contract`。该用例保留且未跳过；不报告完整测试通过。范围内 `git diff --check` 退出码 0。

新增负向回归覆盖：producer 的全部 dirty 配置逐项/类型/缺失检查及旧 1-query/10,000-window 拒绝；独立 gap 指标遗漏/混用和单位错误；forward/gap 任一路径回退独立阻断；原始 sample total 不被除以查询次数；少报结果基数不能通过；两端同时篡改 changed_units 仍拒绝；wire/持久化重复 JSON 与非有限数字；portable 采集中量具/采集器/source/lockfile 漂移；失败或不完整 producer 不发布；预检失败不启动采集；比较使用预检快照；基线 provenance 和 no-clobber。Python fixture 中的数值仅为协议测试，不写入仓库性能基线。

当前 `portable-baseline.json` 仍是 §7 旧 producer 的真实记录，benchmark 哈希为 `7c29fb44b46dfe3d4d2f09a025dafd9ae7c93cc3339c1c96cac6478eda9de7ba`。本轮未改其计数、计时、容差或指纹；当前 contract 新增精确 workload/比较语义、collector 哈希以及 portable 非受控资格约束。不能仅重算 checksum、添加字段就冒充新采集。该阻塞会使 PR/controlled 工作流自测失败，**目前不宜作为已全绿状态提交**。

主线程完成其他串行 Cargo 验证、冻结 `scale.rs` / `gate.py` 并协调好现有共享 target 后，才执行真实采集，例如（target 占位符须替换，输出必须为新路径）：

```bash
PYTHONDONTWRITEBYTECODE=1 CARGO_BUILD_JOBS=1 CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_DEBUG=0 \
  python3 tools/ecs-perf/gate.py portable-measure \
  --target-dir /absolute/existing/shared-target \
  --output /private/tmp/ecs-portable-current-measurement.json
python3 tools/ecs-perf/gate.py record-portable-baseline \
  --measurement /private/tmp/ecs-portable-current-measurement.json \
  --baseline /private/tmp/ecs-portable-current-baseline.json
```

先审阅真实 13 项计数与旧基线的差异，保持全部零容差，不为掩盖回退接受更高预算；再以 `apply_patch` 同步实际生成的基线及 provenance，重新运行完整 Python 测试和一次独立 `portable` 比较。上述是待执行步骤，不是已取得的证据。若 producer 或 collector 再变，旧测量按指纹失效，应重新采集。

本轮未运行任何 Cargo/Rust 测试或远端 workflow，未新建/清理 target，未修改 `scale.rs`、ECS 核心或主设计文档，未 add/commit；保留并行 dirty 改动。当前完成的是工具/测试/配置实现，不是 portable 当前基线接受，更不是受控硬件 P50/P95/P99 验收。

## 9. 当前性能 gate 收口结果（2026-10-22）

本次在共享工作树直接编辑，写入仅限 `tools/ecs-perf/test_gate.py`、`tools/ecs-perf/portable-baseline.json` 及本文。`gate.py` 沿用已有修改，未再改动；`scale.rs`、ECS 核心、工作流和 controlled policy 均未修改。未 add/commit，未清理任何 target。主线程使用独立 ECS target 的正确性矩阵不属于本次证据。

### 9.1 真实错误及基线接受依据

先运行完整 Python 测试：113 项、112 通过、1 ERROR，5.950 秒，退出码 1。唯一错误仍是 `test_repository_baseline_binds_current_producer_and_zero_tolerances` 的 `incompatible portable workload contract`。但进入本次任务时的实际基线已不是 §8 的 `7c29fb44…` 版本：

- 当前 `scale.rs` 与进入时基线一致：`7b53fbe338510fb9dcb2a24f3f2aa1df332e74f945401b5df8da7824c32273a1`。
- 失配字段仅为 `collector_sha256`：进入时基线 `a8a95145cd3da35c7d6017fa5d0de94407a7ddc0affa173e442e31d926f12c28`，实际 `gate.py` 为 `c27d2745417b21ab05679469dc3bdd505ec823577fd65132952d1724cd611d83`。
- 门禁正确拒绝旧采集器契约；不放宽校验、不跳过仓库基线测试，也不为通过测试修改哈希。

补充回归后冻结本次 gate 源码，真实运行 `portable-measure`，再使用 `record-portable-baseline` 将 measurement 录制到新临时文件。逐字段核对新旧全部 13 个 `(metric, world_units, changed_units, value)` 完全一致，原 `tolerance_abs` 全为 0；契约差异仅为 collector 哈希。最后以 `apply_patch` 同步生成文件，`cmp` 确认仓库基线与生成文件逐字节一致。未修改任何计数预算/比较方向，保留 4 组各 9 个真实原始计时及新的 provenance。

测试新增旧 benchmark/collector 哈希即使重算 checksum 和 provenance 关联仍拒绝的用例；原仓库基线用例还锁定全部 13 个原始预算，防止重采静默接受更高计数。没有发现需要另行修改 `gate.py` 的运行逻辑错误。

### 9.2 实际执行命令与结果

证据目录由 `mktemp -d /private/tmp/prism-ecs-gate-closeout.XXXXXX` 创建为 `/private/tmp/prism-ecs-gate-closeout.suLYtr`，只保存小型 JSON，未创建新 target。两次采集都使用 `CARGO_BUILD_JOBS=1 CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_DEBUG=0`；Cargo 内部命令均为 `--locked --offline --release`、features `multi_thread,simd`、精确 portable 测试、单测试线程。

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tools/ecs-perf -p 'test_*.py' -v

PYTHONDONTWRITEBYTECODE=1 CARGO_BUILD_JOBS=1 CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_DEBUG=0 \
  python3 tools/ecs-perf/gate.py portable-measure \
  --target-dir /private/tmp/prism-ecs-perf-final.VREMqf/target \
  --output /private/tmp/prism-ecs-gate-closeout.suLYtr/portable-measurement.json

PYTHONDONTWRITEBYTECODE=1 python3 tools/ecs-perf/gate.py record-portable-baseline \
  --measurement /private/tmp/prism-ecs-gate-closeout.suLYtr/portable-measurement.json \
  --baseline /private/tmp/prism-ecs-gate-closeout.suLYtr/portable-baseline.json

# 审核原预算并同步生成文件后，重新启动 Cargo/test，非同份 measurement 自比较。
PYTHONDONTWRITEBYTECODE=1 CARGO_BUILD_JOBS=1 CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_DEBUG=0 \
  python3 tools/ecs-perf/gate.py portable \
  --baseline tools/ecs-perf/portable-baseline.json \
  --target-dir /private/tmp/prism-ecs-perf-final.VREMqf/target \
  --output /private/tmp/prism-ecs-gate-closeout.suLYtr/portable-recheck.json \
  --report /private/tmp/prism-ecs-gate-closeout.suLYtr/portable-report.json

PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tools/ecs-perf -p 'test_*.py' -v
```

首条是上述失败的进入检查；重采、录制、独立 portable 以及末尾 Python 命令均退出 0。两次 Cargo 均复用 `scale-03b1ad56cdd0c5fe` release 产物，准备阶段分别 0.49/0.62 秒，Rust portable 测试分别 1/1 通过、0.04/0.03 秒；独立比较 **13/13 通过、全部零容差**，`acceptance_eligible=false`。末尾 Python **114/114 通过，3.825 秒**，没有跳过或预期失败。全测试含合成 producer/mock，不等同于真实 controlled workload 性能采样。

当前 portable contract SHA-256 为 `04a6fd84a38795cc811b1158343375ddebe126e55a03b49058912c44d9c94b5c`。基线记录真实测量时间 `2026-10-21T18:50:36.333392+00:00`（上海时间 10 月 22 日 02:50），source revision `80d38fea0a62f7ff9b79f62072aa25b08f9321a7`、`dirty=true`；Cargo.lock 为 `d332770a77dbbb61d0e9e385e781f16090274ce48778866192553228aea27a6e`，workspace_content 记录 10,351 个输入、摘要 `606226d08e44ee29c79319c475fafc8e7b5e9493f0cca76a640bd9795b9b45ab`。这是采集时的 provenance，不表示共享工作树已经提交或之后不会变化。

| 本次实际文件 | 文件字节 SHA-256 |
| --- | --- |
| `portable-measurement.json` | `5e7cfce1a1c6ab0665b90defe4df798afd09d2d59a1d6651538646735b8f6e64` |
| `portable-baseline.json`（与仓库文件一致） | `16e2fe461bf9f0257cd3acf8b4d2acfb383d1629ae7bd11ee6ca797d33fea8b9` |
| `portable-recheck.json` | `edbbb883c5da15d0406b61d0b0b4408428c338c3f812f568acf60981594aa2fd` |
| `portable-report.json` | `90754822a5ff6713ed578dfa4d0c4d4af20bc9706c206d57d67af7ed30448206` |

以上是文件原始字节摘要；baseline provenance 的 `measurement_sha256=ee899c67994c01be362e6b8beb2b7df89e745e601376f5010bd34982696eb3b7` 则是 gate 对 measurement JSON 规范化后的摘要，二者算法输入不同，不应混淆。临时文件仅本机留存，未上传 artifact，不承诺永久存在。

### 9.3 资源、拒绝边界及剩余缺口

已有 `/private/tmp/prism-ecs-perf-final.VREMqf/target` 检查及两轮运行后均约 150 MiB，未清理/替换 target。开始磁盘约 3.1 GiB 可用，验证后约 2.6 GiB；共享机器同时有其他工作，不能将全盘变化归因于本次采集。没有遇到依赖缺失、网络下载或沙箱拒绝，未请求绕过限制。

实际执行资格探测：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 tools/ecs-perf/gate.py measure \
  --controlled-machine --machine-id local-closeout-not-exclusive --cpu-set 0-3 \
  --target-dir /private/tmp/prism-ecs-perf-final.VREMqf/target \
  --output /private/tmp/prism-ecs-gate-closeout.suLYtr/controlled-ineligible.json
```

退出码 2，准确原因为 `controlled CPU pinning requires Linux sched_setaffinity`，在启动 Cargo 前拒绝，未生成受控 measurement。这是 macOS 平台不满足 Linux 门禁条件，不是依赖/网络或沙箱失败，也不代表在本机进行了受控采样。

§6 的真实独占 Linux runner、environment 审核/分支限制、CPU affinity/完整机器与 cgroup 指纹实采、冻结且干净的最终 checkout、5 × 101 原始真实 workload 样本、正式基线建立与独立候选 P50/P95/P99 比较、artifact 持久化和 required-check 合入治理仍未验收。源码指纹与 cgroup 负向自测通过不证明服务器已配置正确。本次 portable 通过只关闭当前计数契约/采集器失配；共享 macOS 计时不是受控性能收益证据，不能标记“完整 ECS 性能目标已完成”。

### 9.4 最终交接复核

文档同步后再次执行 §9.2 的完整 Python 命令：114/114 通过，4.458 秒，退出码 0。`git diff --check` 通过；`cmp` 再次确认仓库基线与真实录制文件逐字节一致，collector/benchmark 源码摘要保持上述值。最终只读进程检查最初被沙箱拒绝（`ps: operation not permitted`），随后按审批流程重试成功：未发现本次 gate、portable Cargo/test 或 Python 全测试遗留进程，匹配项仅检查命令自身。该进程检查限制不影响此前采集/验证，未清理或终止其他线程的进程。主线程另行报告 rollover 两组矩阵 10+10 通过，不合并为本次性能验收证据。
