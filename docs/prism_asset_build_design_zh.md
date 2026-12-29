# Prism Asset Build：顶级次世代 AAA 资产构建系统设计

> **产品名：Prism Asset Build**。名称中不使用 `Framework`；但产品本质是可扩展的资产构建基础设施，而不是一条写死的线性流水线。
>
> 本文设计从外部源资产进入项目开始，覆盖导入、规范化、派生数据烘焙、平台 Cook、质量验证、内容寻址缓存、打包、签名、Patch/DLC 和运行时交付。`Prism Asset Build` 生成制品；`prism_asset` 运行时负责解析、挂载、异步加载、流送、热重载和回收。

- 文档状态：开发期目标规格（Draft，允许破坏性调整；不是已交付能力声明）
- 变更记录：本轮补充本地 DDC 显式容量驱逐、构建 artifact/Manifest 字节预算、确定性 BuildManifest Patch 规划（新增/变更/删除、内容哈希复用、下载与安装增长字节核算）、真实容器级 Runtime Patch vertical slice（增量容器、tombstone、descriptor、target manifest 和事务性应用校验）、运行时同步与锁外异步 range I/O、有限异步主资产/labeled 输出装配、异步短读拒绝、异步 streaming gate 终态清理、容器单请求 range 预算门禁、确定性 range batching、显式 bounded range-backed assembly、GDeflate stored/fixed/dynamic/mixed 全 GPU 解码路径和统一 CPU fallback 报告，以及 Runtime AssetServer→RenderAsset 窄桥接；CPU fixed-page key 已绑定 source revision，页范围校验覆盖末端溢出，终态诊断记录受预算约束；`prism_render_app` 现已把固定页请求、CPU residency、owned extraction、稳定 slot revision 替换与迟到旧 revision 拒绝、CPU 驱逐后的 deferred release、驱逐元数据保留、render prepare 上传、completion-safe deferred replacement/reclaim、按 revision 提取去重和每帧诊断接成可验证链路；新增 release descriptor 的 Ed25519 域分离签名、内容派生 key-id、严格 envelope 解码与验签回归；新增 `provenance.bin` 本地规范化发布审计 descriptor，绑定 Build Manifest、Artifact、Runtime Publication 与 Container 的 revision/hash/长度/依赖事实，并由 `package`/`validate` 写入和逐字节复核；新增有界 `ImporterPlugin`/`ImporterRegistry`，按规范化扩展名/MIME 唯一选择处理器并保持稳定身份顺序；新增真实有界进程内 `BakeService`（确定性 request key、取消发布竞态、kernel error/panic 隔离、RAII in-flight gate、owned descriptor/result、caller-owned kernel registry、重复请求合并和有界 runtime cache）；新增 BuildGraph dirty-set 的 DAG 校验、后继闭包传播、稳定拓扑计划、BuildExecutor 的串行/并行/资源预算/确定性增量执行入口，以及 `BakeService::submit_dirty` 的有界进程内 dirty 请求提交；这些已进一步接入 ECS 和 opt-in Image 消费，通用材质/场景消费者、编辑器与外部发布仍独立验收；新增 Runtime Patch 对目标 provenance 的重建、绑定校验和 CLI 篡改拒绝；容器侧新增可选只读 mmap range source，运行时另有 opt-in 的容器到 world cell provider 同步桥；密钥托管、远程信任根、加密、DLC 发行闭包、远程发布与实际 VT/VG 页流送仍保持独立验收项。
- 当前基线：本地确定性 build/CAS/DDC/revision、ready-wave 并行执行、PNG 完整语义 mip 导入、虚拟几何 canonical processor 和本地打包/Patch 已有实现；编辑包支持工作区恢复事务、保存载荷 Cook、类型化设置迁移、语义 diff 及稳定 ID 三方合并。schema 3 的 Inline/External 载荷、本地编辑态 CAS、租约、持久历史 pin 和显式 GC 已有源码实现，CAS 增量的已验证路径和待验专项见本节最新记录。CLI 除 PNG source 链外，已有 `editable-plan`/`editable-build`、只读 `editable-diff` 和 `package`/`validate --workspace`，内置 image cooker 与 caller-owned 核心 cooker 仍不代表通用平台 Cook。运行时已有有限异步装配、CPU fixed-page residency、GPU pool 与 completion-safe reclaim；固定 buffer 页另有 opt-in GPU feedback/page-table/consumer，Bake 已有 ECS 和 opt-in Image 消费者。压缩容器 resident 到实际 VT/VG 页、完整 EDL、编辑器工作流、完整格式生态、远程构建与发行安全链仍未完成；具体证据及验收范围见下方实施状态和矩阵。
- 运行时异步 I/O 验收边界：`AsyncStreamIoExecutor` 的请求 gate 已在成功、取消、失败等终态回收，并对重复执行/重复取消返回明确错误；CPU `PageResidency` 已证明固定页 `read_range`、source revision 隔离、范围末端溢出拒绝、终态元数据有界、预算、背压和确定性 eviction；`prism_render_app` 的 fixed-page bridge 已证明 owned bytes 经 extract 进入 render prepare、真实 buffer 写入并按 runtime completion value 延迟回收，注册测试覆盖 Null backend，已有 GPU pool 测试覆盖 wgpu 上传/替换读回；固定 buffer 页已有独立的 feedback/page-table 接线，实际 VT/VG 页消费、通用解码、DirectStorage 发行链和完整 Build/Cook 仍独立验收。
- 兼容策略：开发期不承诺旧 API/格式兼容；发行前冻结 Artifact Key、Schema、Container、Manifest 与签名策略，并建立兼容矩阵及迁移/拒绝规则。
- 目标：顶级次世代 AAA 内容规模，同时兼顾中小项目的渐进采用
- 核心取向：效果不被工具链限制、离线换运行时性能、增量优先、确定性优先、可诊断优先
- 参考形态：Unreal Asset Registry / Cook / DDC / IoStore、Unity Importer / Addressables、Bazel/Nix 内容寻址、DirectStorage/GDeflate、现代虚拟纹理与虚拟几何流水线
- 关联文档：`docs/prism_asset_design_zh.md`、`docs/prism_material_pipeline_design_zh.md`、`docs/prism_rendering_architecture_zh.md`、`docs/prism_platform_design_zh.md`、`docs/prism_derived_data_contract_zh.md`（派生数据契约登记表）

## 实施状态（2026-10-21）

### DAG 观察、CLI 日志与编辑器协议：当前源码及验收边界

`BuildExecutor::execute_observed` 与普通执行复用同一路径，
`BuildObservationOptions` 统一配置并行度、资源、dirty/input snapshot 与确定性双跑。
`executor/observation.rs` 在 coordinator 上顺序报告事件；`GraphReady` 确立节点集合后，
每节点恰有一个 `Accepted` / `Failed` / `Abandoned` / `NotRun` 终态。
`Accepted` 与 prepared descriptor 不是 Revision 发布证明；只有成功发布才报告
`PublicationCommitted`。报告区分 cache hit/miss/invalid_blob/bypass（以及尚未验证状态）、
真实 processor 调用次数、双跑比较结果、phase、key 和输出 descriptor，不从错误字符串猜取消。
sink error/unwind panic 只记录首错并停用 sink，不改变构建主结果，回调不持发布锁；
`UnknownCommit { .. }` 对应 `CommitUncertain`，不承诺失败回滚。最新 core/CLI/container
分批回归中已执行套件通过；首次联合命令因 editor Git 子进程被 sandbox 拒绝而退出 101，
故不记作同一联合全量通过。

CLI `--json --event-log PATH COMMAND ...` 已接入这些真实事件，协议仍为 **JSONL v1**，
不是新的 v2：invocation `sequence` 与 payload 的 `execution_sequence` 分开。
日志以 `create_new` 创建，先 append + sync 再写 stdout；stdout 失败后健康日志继续接收，
不会重执行已提交构建。日志自身失败后停止追加，不截断重写。
`replay-events --log PATH [--after-sequence N]` 仅重放打开时冻结长度内的完整记录，
不执行构建、不恢复事务；追加不纳入本次重放，冻结端点前截断报错，
仅允许忽略有界的末尾不完整记录。跳过的记录也校验 schema、连续序号、命令与终态边界。
单条含换行最多 1 MiB、整次日志最多 64 MiB；拒绝最终符号链接和非普通文件，
普通路径检查不构成抗恶意 TOCTOU 的 fd-safe 沙箱。日志与 CURRENT 不是原子事务：
publication 可已提交而 stdout/日志交付失败，非零进程退出不能直接推断回滚。

`prism_editor_content/src/pipeline.rs` 已有类型化 `ExecutionEventKind`、`NodeCompletion`、
`PipelineProgress` 与命令结果解析，区分 published/failed/commit_uncertain；
保留失败/取消后的已校验事件前缀，不伪造百分比或把 dispatch 算作 processor 调用。
完成还须匹配 CLI 终态与真实进程退出，checked poll/`ensure_current` 校验 catalog snapshot，
该门禁只约束 editor 接受，不撤销 CLI 已写 store。editor Git 专项 **12/12 通过**；随后
设置 `PRISM_ASSET_BUILD_CLI=/private/tmp/prism-asset-sdk-verify.JcuQJ2/debug/prism_asset_build_cli`
运行 `cargo test -p prism_editor_content` **exit 0**，包含 uncertainty 协议和真实 CLI 流程。
随后将 `cancellation_reaps` fixture 从 1 秒硬轮询调整为 10 秒 startup deadline，
editor 全套 **105 项通过、0 失败**（测试组计数 23+8+28+12+7+3+4+14+6），doc tests 0，
完整 editor 命令 exit 0。core/CLI/container 与 editor 分批记录，不合并宣称为同一联合回归全通过；仍不等同于完整
Build Monitor UI、预览或命令历史交付。

证据按批次记录，不混加：SDK 批次全量 **719 项**是历史基线；CLI-only
`/private/tmp/prism-asset-cli-events-20261021.log` 记录 **121 项通过、0 失败**，
包含 `tests/node_events.rs` 9 项。最新 core/CLI/container/editor 联合命令首次以 exit 101
结束，原因仅为 editor Git 子进程遭 sandbox 拒绝；日志
`/private/tmp/prism-asset-full-regression-20261021.log` 中其余已执行 suites 通过，
不能称该命令全量通过。随后 editor Git 专项 12/12 与 editor 全包（含新 uncertainty
协议测试及真实 CLI 流程）分别通过。core/CLI/container 与 editor 是分批通过，
不拼成同一联合全量通过。最新 editor 完整回归采用 `cancellation_reaps` 10 秒 startup
deadline 后为 105 项通过、doc tests 0、命令 exit 0；此前 12/12 Git 专项是其独立前序证据。
事务专项权威日志 `/private/tmp/prism-asset-durability-20261021.log` 已记录
**13 项通过、0 失败**。未决事务越过与 Abort 目录 resync 两项修复已落盘并定向通过：
preopened writer 测试覆盖 6 个场景，确认新事务追加前稳定不确定的前序事务，保留历史与包；
Abort parent resync 测试覆盖 3 个场景，确认即使子路径已删除，重试仍先同步父目录再记录 Abort。
这 9 个场景包含在 13 项测试内，不能重复加总，也不等于完整磁盘故障矩阵或全量通过。
首次联合命令日志 `/private/tmp/prism-asset-full-regression-20261021.log` 以 exit 101
结束，唯一阻断项是 editor Git 子进程被 sandbox 拒绝；日志中其余已执行 suites 通过，
但不构成联合全量通过。此前观察回归中的 corruption fixture 边界断言已修正：CURRENT
绑定 payload 损坏应 fail-closed，非 current DDC 损坏条目另行验证重建；journal 短读与
phase 诊断修复也已纳入随后验证。editor Git 12/12 及 editor 全包 exit 0 已分批通过，
包含 uncertainty 协议和真实 CLI 流程。
状态查询只是观察，不提供恢复持久性；`UnknownCommit` 后即使读到 Commit marker，
仍须按 TransactionId reconcile 或通过明确恢复流程完成必要同步，不能据查询直接安全重试。

### SDK 批次历史基线

2026-10-21 进程内 Processor SDK 增量：`processor.rs` 已实现显式
`ProcessorDescriptor`、`ProcessRequest`、`ProcessPlan` 和
`Processor::descriptor/analyze/execute`。分析上下文仅从 caller 提供的
`InputCatalog` 读取经过 CAS hash/长度验证的输入，并记录额外命名依赖；
冻结后的执行上下文只允许访问这些名称。命名别名保留独立 reader cursor，
同名重开延续 cursor。设置、profile、工具链、环境和按名称排序的完整输入槽位
进入 ArtifactKey；输入顺序及重复次数保留在 key 中，发布 descriptor 的直接
依赖则按首次出现顺序去重，不能混用两种语义。

`ArtifactWriter` 提供私有有界流式输出；API 失败具有 sticky 语义，忽略未声明
输入、读写失败或错误输出计数均不能发布。资源声明、输出类型、settings 和
上游 descriptor 在执行前冻结，warm DDC 不能绕过校验或抬高输出限额；
不可缓存计划跳过 DDC 读写。分析/执行 panic 隔离，协作取消在 SDK I/O、缓存
复用和接受输出前检查；它不提供 OS 沙箱、插件 heap 配额、CPU 抢占或与最终
Manifest commit 线性化的取消。分析 reader 的借用生命周期禁止逃出 callback。
SDK 批次历史完整默认 core/CLI/container 回归日志
`/private/tmp/prism-asset-sdk-integration-20261021.log` 已核验退出码为 0：
49 个测试套件、719 项通过、0 失败、0 忽略（套件数包含两个 doctest suite，
其中 container doctest 为 0 项）。其中包含 SDK 19 项、PNG SDK 15 项、
streaming 9 项及 reader 逃逸的 compile-fail doctest 1 项；这些是同一回归的
子集，不能再次相加。隔离/远程 Worker、格式生态和通用平台 Cook 仍须交付，
这不代表 GPU、跨平台、规模性能或整个系统验收完成。

CLI 的 PNG 生产链已通过 ImporterRegistry 与 InputCatalog 使用相同冻结 SDK
计划；plan 在 RAII 临时 store 中调用同一规划路径，不初始化持久 store。
源捕获先检查普通文件和 32 MiB 上限，再有界读取；PNG 按显式 MIME 选择，
逻辑资产路径允许没有扩展名。分析阶段 PNG 错误仍使用 build_error，输入
文件 admission 错误为 invalid_input。CLI 对并发 CPU 声明最多 64、内存
512 MiB、读 64 MiB、写 64 MiB 的 wave admission，不等于进程 heap 沙箱。
`/private/tmp/prism-asset-source-admission-20261021.log` 另记录 4 项通过：
稀疏超大文件/目录在建库前拒绝、plan 与真实发布 key/CAS 一致、伪造超大
IHDR 在冷/已有 Revision 时均拒绝发布；该专项不在上述 719 项中。

取消接受边界在 transaction 的两个发布锁获取及纯验证之后、journal Prepare
之前再次检查全部 Processor；锁等待期间取消拒绝候选且不推进 CURRENT。
接受后事务继续完成，不能把这描述为与 CURRENT 替换线性化的取消。
executor/transaction 的两个锁等待专项已在
`/private/tmp/prism-asset-acceptance-20261021.log` 验证，也包含于本轮默认回归。

2026-10-21 streaming executor 增量（本地执行切片已有默认与定向回归证据）：
`job.rs::BuildJob::streaming` 与 `job/stream.rs::StreamingProcessor::execute`
已提供原生输入流/输出流接口。输入按声明的 dependency slot 顺序传入
`ProcessorInput`（hash、长度、受限 `Read + Seek`）；`cas.rs::open_verified`
先以固定 64 KiB 缓冲核验完整 BLAKE3 与实际长度，再回绕并交出同一文件句柄，
执行器另核对 descriptor 的精确长度。reader 要求 CAS 内容在使用期间不可变，
不提供文件快照或抗恶意并发路径替换的沙箱保证。

持久化 `BuildExecutor` 的 job 间只交换 `ArtifactDescriptor`，协调器不保留
载荷 Vec；原生节点直接向受 `max_output_bytes` 限制的私有 `CasWriter` 写出。
旧 `Processor::process -> Vec<u8>` 通过 buffered adapter 保留：先按唯一 hash
聚合 admission，再物化共享输入，默认 512 MiB，可用
`with_max_materialized_input_bytes` 配置。该上限不改变 ArtifactKey，也不限制
processor 自行分配的 heap、输出 Vec 或整个进程峰值。返回内存结果的直接
`BuildGraph` API 仍缓冲输出，不能套用持久执行器的 descriptor-only 内存结论。

双跑路径将两次结果留在私有临时输出中，`executor/determinism.rs::verify_streams`
以有界缓冲逐字节比较；通过后才对第一份输出调用 `finish` 并登记 descriptor，
失败或 panic 丢弃未发布候选。已经成功的其他节点仍可留下有效 CAS/DDC，
不是全图缓存回滚。`BuildOutputMemoryStats` 当前只计协调器载荷且为零，
不代表 worker/adapter/processor 内存为零。以下 output frontier 与低层 CAS writer
记录保留为此前实现的历史边界。父任务已核验迁移后的完整默认
core/CLI/container 日志 `/private/tmp/prism-asset-full-streaming-20261021.log`：
46 suites、667 passed、0 failed、0 ignored；当前定向日志
`/private/tmp/prism-asset-streaming-20261021.log`：5 suites、238 passed、
0 failed、0 ignored。定向范围为 core 单元测试、`cas_read_stream`、
`determinism_gate`、`output_lifetime` 和 `parallel_executor`；与默认回归
有重叠，不合计为新的通过总数。这是 SDK 增量前的历史回归，不包含 storage
专项；streaming 与 SDK 后续专项证据见本节首段。这些结果不代表 GPU、
全 workspace、跨平台或性能验收。隔离/远程 worker 与通用平台 Cook 仍未交付。

2026-10-21 编辑态 CAS 外载荷增量（默认回归已由父任务核验，专项边界见下）：
`EditableAsset` 升至 schema 3，`EditablePayload` 区分 `Inline(Vec<u8>)` 与
`External(EditablePayloadRef { content_hash, byte_len })`；inline 最多 32 MiB，
单个 external 最多 4 GiB。外载荷属于工作区 `.prism-editable-payloads`，
不是原始导入源，也不是 RevisionStore 的构建制品 CAS。严格解码只验证包和
引用结构；保存/变更/重导入发布前在工作区锁下复核对象长度与 hash，消费前再
按预算解析。schema 3 不隐式升级旧包；事务恢复清单仍为独立的 schema 2。

`EditableWorkspaceSnapshot` 和 `store_payload` 返回的 writer lease 保护活跃
快照及未发布对象；仅复制引用值不会保留保护。`retain_snapshot` /
`retain_payloads` 写入持久历史 pin，`release_payloads` 显式释放；调用方须在
丢弃最后一个 snapshot/writer lease 前 pin 住仍需撤销的数据。`collect_payloads`
与发布使用同一工作区锁，先恢复事务，再以当前包和历史 pin 为根；遇到活跃
lease 非阻塞延期整次 sweep，损坏包/pin 在删除前拒绝。它提供历史载荷保留
基础，不提供完整命令历史、编辑器 Undo/Redo 或自动后台 GC。

Cook 在读取外载荷前检查所选 hard 闭包的聚合物化预算，默认 512 MiB、最多
4 GiB；inline 逐资产计数，external 按 hash 共享，随后冻结为 `Arc<[u8]>`。
重导入默认同为 512 MiB，可显式指定正数且不超过 4 GiB；旧输入按内容身份
去重，回调输出单独使用同额聚合预算。原为 External 的结果保持外置，超过
32 MiB 的新载荷自动外置；这些限制不约束 importer/cooker 内部 heap。
同内容的 Inline↔External 变化是非空 diff，`editor_import=true`、`cook=false`；
完整包 hash 会改变，Cook key 仍由物化字节决定。merge 借用 enum 证据并按
精确编码长度计预算，CLI 载荷摘要为 hash/逻辑长度/storage，不读取 CAS。
详细接口、生命周期与限额见 §5.2、§10.4、§11.3；源码入口为
`editable_payload.rs`、`editable_storage.rs`、`editable.rs`、`editable_build.rs`。
回归入口包括 `tests/editable_payload_build.rs`、`editable_payload_reimport.rs`、
`editable_diff.rs`、`editable_merge.rs` 和 CLI `tests/editable_semantic_diff.rs`；
父任务核验 `/private/tmp/prism-asset-cas-full-20261021.log`，确认 core/CLI/container
默认回归包含 Cook/reimport/diff/merge 的 CAS 迁移；此处不追加新的通过总数。
该默认回归记录不包含后来补入的 storage 专项。2026-10-21 独立执行
`cargo test --offline -j 1 -p prism_asset_build_core --test editable_payload_storage`
退出码 0，21 项通过、0 失败、0 忽略；覆盖短读/中断/失败清理、跨 handle
lease、当前包及持久 pin roots、pin 替换/释放、损坏与矛盾长度 fail-closed、
发布前对象复核、物化预算、保留路径/符号链接拒绝和大于 inline 上限的外载荷。
这 21 项单列，不与上述 719 项或历史回归重复合计，也不证明跨平台持久化。
父任务另确认 CLI `tests/editable_workflow.rs` 最新 11 项全部通过，包含最新
materialization flag 测试；这是单独的专项证据，不与默认回归合计，历史数量
也不作为本轮结果。远程 CAS、编辑器接线、
跨平台持久化故障矩阵仍须独立验收；进程内流式 SDK 的后续交付见本节首段。

2026-10-21 三方合并与 CLI 语义 diff 增量（CAS 迁移前的历史验收记录）：`plan_editable_merge` 按稳定
子资产 ID 和规范依赖目标规划三方合并；同一子资产的名称与 kind 可独立合并，
设置、载荷、SourceRecord 和预览作为完整值处理，不猜测不透明格式。冲突证据
借用三个输入，必须为全部冲突显式选择 Base/Local/Incoming，未知或过期地址
拒绝；合并集合数量、精确编码长度和重复名称在复制大块载荷前检查。结果仍须
通过工作区 expected-hash save 发布，引用失效或并发保存不会被静默覆盖。
CLI `editable-diff --before FILE --after FILE [--max-input-bytes N]` 调用同一
core diff，提供文本和 JSON 输出；每个输入最多 8 MiB、集合变化最多 65536 项、
转义后输出最多 8 MiB，不透明字节只显示长度与 BLAKE3。文件类型、严格解码
和完整输出预算在成功输出前验证；普通路径 API 不提供抵御恶意路径替换的
文件描述符级保证。回归入口为 `tests/editable_merge.rs` 与 CLI
`tests/editable_semantic_diff.rs`。本轮 core/CLI/container 默认配置共 43 个
套件、619 项通过，0 失败、0 忽略；不包含完整 workspace、GPU 或性能验收。
三方合并核心与 CLI diff 在该阶段已交付；当时未交付的 CAS 外载荷由本节首段
更新，编辑器冲突界面和完整工作流仍待实现。历史数量不覆盖本轮 CAS 迁移。

2026-10-21 较早一轮 core/container 默认配置回归合计 532 项通过，0 失败、0 忽略（33 个
测试套件，包含空文档套件）；CLI 增量独立验收，不计入本次数量。
查询命令并发测试已改用系统独占临时目录，避免时间戳重名导致夹具创建失败。

2026-10-21 语义差异与图演进增量（历史阶段记录，先于本节三方合并与 CLI 增量）：`diff_editable_assets` 校验两个快照后，
按稳定子资产 ID 和有序依赖集合比较，借用设置、载荷、源和预览，不复制大块
字节。Cook 影响严格对应 `EditableCookInput`：源、预览和 editor-only 边不影响
Cook，其余可见字段参与判断；外部 hard Artifact 的变化仍由构建依赖 key 传播，
不能用空的本地 diff 推断不重建。`tests/editable_diff.rs` 四项集成回归覆盖
全部字段类别、保存/重开、真实执行、持久 DDC、hard/soft 外部依赖边界。
执行器修复了历史快照含已删除 JobId 时错误拒绝新图的问题：仅将经过 journal、
事务和 Manifest 绑定校验的历史输入投影到当前图，原始历史记录保留；当前输入
仍严格拒绝未知 JobId。`tests/invalidation_plan.rs` 十六项全部通过，覆盖
根集合缩小、扩张、恢复、缓存复用、真实变化与历史解释。三方 merge 核心及
CLI diff 的后续交付见上方历史记录；CAS 外载荷的当前边界见本节首段，编辑器工作流仍独立验收。

2026-10-21 类型化设置增量：`EditableSettingsCodec` 将 `prism_reflect` 类型注册、
Schema 历史和连续迁移链接入 `EditableAsset`。保存前执行显式语义规范化、
业务校验和嵌套 metadata 校验；PRVB 版本信封内采用 canonical PRB1，map/set
按编码排序，负零归零，拒绝非有限浮点和 canonical 重复键。路径规范化只作用于
调用方明确标为路径的字段，不改写普通字符串。Schema writer 按目标字段名递归
重排动态结构，覆盖嵌套集合和 enum，避免重命名迁移把同类型字段静默交换。
读取严格复核源版本的 canonical bytes，每步迁移后验证目标 shape/metadata，
最终重建当前具体类型并规范化；旧版本只返回待保存的新字节，显式采用后仍需
工作区 save，任一步失败不替换原设置。默认上限为总编码 1 MiB、64 层、
单集合 4096 项、65536 节点和 64 步迁移，可进一步收紧。字节/树限额不等于
解码峰值 heap 沙箱，也不约束可信业务回调的任意分配。
`tests/editable_settings.rs` 九项专项已通过，包含保存/重开、真实 Cook、DDC
复用、语义变更失效和双跑发布；反射默认配置 227 项单元与 6 项文档测试、
仅 std 配置 224 项单元与 6 项文档测试均通过。以上为该阶段历史证据；CAS
外载荷当前边界见本节首段，编辑器接线和通用平台 Cook 仍独立验收。

2026-10-21 编辑包事务增量：`EditableWorkspace::mutate` 在同一工作区锁下
批量创建、替换、移动和删除包，支持路径交换及删除后复用路径；身份始终由包内
`AssetId` 决定。已有包必须匹配完整旧包 hash。发布前统一检查最终路径唯一性、
普通 hard/editor-only 目标、显式子资产引用、hard 依赖环和旧/新编码预算；soft
目标可缺失。收据按身份排序，只返回变更前后路径与 hash，不保留载荷副本；
调用方可用保留的旧数据和新 hash 构造受冲突保护的显式撤销。父目录由调用方
预建，拒绝符号链接、保留事务路径和非普通目标。
内部恢复清单升级为 schema 2，以缺席状态表示创建/删除，每个物理路径只有一条
before/after 记录。应用前检查全部旧状态；恢复前检查全部恢复镜像与当前状态，
损坏的后序记录不会先恢复前序包。prepare/commit 标记先同步临时文件再原子发布；
提交标记同步失败时先持久化撤销标记，才能回滚。清理先持久化移除 prepare，再删
恢复文件，清理中断可重复打开。验证冲突在写入前拒绝；磁盘 I/O 错误可能留下
待恢复事务，调用方应重新打开工作区取得权威状态，不能把所有错误解释为旧字节
必定保留。该协议要求读写者合作使用锁，不承诺直接文件读取者的多文件原子视图。
`tests/editable_mutation.rs` 覆盖七组批量操作，`editable` 单元回归覆盖每个部分
应用前缀、提交/回滚、损坏镜像、提交标记冲突和中断清理。该增量当轮 core/CLI/container
默认配置回归合计 574 项通过，0 失败、0 忽略。

构建输出预算现贯穿直接 BuildGraph、BuildExecutor、缓存命中和确定性第二次
执行。缓存读取先检查 descriptor 与已打开文件的实际长度，再有界读取并复核
hash；超限拒绝，损坏缓存重建。新输出在进入 CAS 前检查，第二次执行的超限
输出不会作为确定性比较候选发布。`BuildJob::with_max_output_bytes` 的通用运行
限额不改变语义 key，缓存命中仍服从当前限额；EditableCooker 声明的输出契约
则参与 Cook key。`tests/output_limits.rs` 七项与 `editable_mutation.rs` 七项
专项全部通过。编码输出长度门禁不限制 Processor 内部 heap 或所有输出的聚合
峰值；流式 SDK 与实际资源治理仍独立验收。

当前渲染消费边界：`prism_render_app/src/baked_image.rs` 已实现 opt-in 的
Bake→Image 发布，复用正常 GpuImage 上传，专项测试使用 Null backend；真实
GPU 采样、材质/场景 Bake 和编辑器预览仍需验收。`render_asset/page_feedback.rs`
已有 opt-in 的固定 buffer 页 GPU feedback/page-table/consumer 接线和硬件测试
入口，不能再整体归为未实现；它不填充材质 atlas，压缩容器 resident 到实际
VT/VG 纹理/几何页的流送生产链仍未交付。下文早期无 ECS/Image 消费、无任何
GPU feedback/page-table 的描述应按本段边界理解。

2026-10-21 编辑态保存与 Cook 增量：`editable_identity` 按资产身份、importer
协议命名空间与持久 key 派生稳定子资产 ID，名称、顺序和内容不参与身份。
`EditableWorkspace::save` 按完整包 hash 比较全部旧快照，校验候选引用图与
工作区编码字节预算，再通过可恢复的多包事务发布；冲突拒绝整批。收据提供新
hash，调用方可用它提交显式撤销。合作式 snapshot 读取者获得一致视图，直接
文件读取者可能看到替换过程；编码预算不代表进程 heap 上限。
`EditableBuildPlan` 从冻结的保存载荷构图，不重新读取或导入源文件；hard 依赖
进入 Cook 闭包，缺失 soft 目标允许保留，editor-only 信息不进入 Cook key。
内置 image cooker 严格消费保存的 mip artifact，输出上限参与 key，工具链和
环境指纹先分别归约一次。`package_manifest` 在打包前核对已提交 Manifest 与
计划的 key、kind、schema、alignment、依赖和输出长度，并保留 optional metadata。
回归入口为 `tests/editable_asset.rs`、`editable_build.rs`、`editable_save.rs`
和 `patch_optional_dependencies.rs`；批量保存专项 7 项已通过。CLI 的
`editable-plan`/`editable-build` 与 `package`/`validate --workspace` 已调用同一
冻结计划；支持显式 roots、快照/执行预算、环境指纹和双跑确定性检查。本轮
core、CLI、container 默认配置合计 549 项测试通过，0 失败、0 忽略；另将
六项 editable CLI 集成测试并行重复 20 轮，120 次执行全部通过。修复了测试
夹具的时间戳碰撞，使用进程内唯一编号与排他目录创建隔离并行测试。类型化设置、
Schema 迁移、语义 diff、三方 merge 核心和 CLI diff 已由本节后续增量交付；
CAS 外载荷当前边界见本节首段；以上数量为该阶段历史证据，编辑器冲突界面
及接线和通用平台 Cook 仍独立验收。

本节按能力边界验收；下方日期较早的记录保留为历史证据，同一能力以本段最新边界
为准。新增的本地实现不代表本文全部目标已经交付。

- **构建输出生命周期（streaming executor 之前的历史实现）**：当时 `BuildExecutor` 在消费者 wave 全部退出后释放不再需要的
  DAG 输入，叶节点输出落 CAS 后不再保留到事务提交；事务通过 `stage_existing`
  仅保存 descriptor，提交时流式复核完整 CAS hash 和精确长度。跨进程共享输出
  lease 覆盖候选 CAS 写入到发布/失败，GC 先尝试独占 lease，遇到活跃 build
  立即延期，避免与 publication lock 形成等待环。`BuildOutputMemoryStats` 只计
  完成 wave 后的协调器输出 frontier，排除 worker 缓冲和 processor heap，不能
  据此声称满足进程峰值内存预算。回归入口为 `tests/output_lifetime.rs` 和
  `tests/cas_reference_publication.rs`。最新持久执行器已改为 descriptor-only
  协调器，见本节首条 streaming executor 增量；旧 frontier 统计不能作为当前
  worker 缓冲或进程峰值内存证据。
- **CAS 流式输出（早期低层 API 记录）**：`ContentAddressedStore::begin_write(max_bytes)` 返回实现
  `Write` 的 `CasWriter`；只按实际写入字节更新 BLAKE3/长度，越界、溢出和写入
  失败使 writer 永久失败并释放临时文件；`finish` 同步文件、原子发布、校验去重
  或修复损坏同名 blob，并同步目录。`tests/cas_streaming.rs` 覆盖分块、空输出、
  中止、失败和并发发布。当时尚无原生 streaming processor；最新源码已接入
  `StreamingProcessor`，本地执行切片已有本节首条所列默认与定向回归证据，
  原生 streaming 与进程内 SDK 专项已在历史 SDK 批次回归通过；最新 observer/core/CLI/container
  与 editor 按分批日志验收，首次联合命令的 sandbox Git 子进程阻断见本节开头，不声称联合全量通过；
  独立使用低层 writer 的调用方仍负责与 GC 协调。
- **RuntimeDerived ECS**：可选 `ecs` feature 的 `BakeEcsPlugin` 已将生命周期
  hook、有限队列、每帧 admission/completion 配额和非阻塞结果消费接入 App。
  请求实例独立于语义 revision；替换、取消、移除和 despawn 拒绝迟到结果，失败
  保留最后成功输出。服务同时限制全部 live handles 和单次共享执行的订阅数，
  已完成/已取消但尚未 drop 的 handle 仍占配额。回归入口为 `tests/bake_ecs.rs`
  和 `tests/bake_subscriptions.rs`。这交付了 ECS 结果消费，实际 Image/材质/场景
  等消费者、渲染采样和编辑器预览仍须分别验收。
- **只读图查询与差异**：CLI 已增加 `graph`/`diff`，与 `why` 共用持久化
  Prepare/Commit 绑定读取；历史查询不依赖 CURRENT，不初始化 store/DDC，
  不恢复或截断 journal。Manifest admission 为 64 MiB、冻结 journal prefix
  为 256 MiB；损坏、非 canonical、孤立或错配记录拒绝读取。graph 保留有序
  dependency slot，diff 复用核心 Patch 规划并保留原 revision 身份。它们不是
  通用 Cook、图形化 Build Monitor 或逐节点事件流。
- **本地缓存巡检与显式回收**：CLI 新增 `cache status`、`cache verify` 和
  `cache prune`。前两者只读取现有 store，不初始化、恢复、加锁或写入；它们
  受完整 DDC index 字节上限约束，并拒绝符号链接和非普通 DDC/CAS 路径。
  `verify` 逐一复核可发现 CAS blob、DDC descriptor 和当前 Revision descriptor。
  `prune` 必须显式给出 DDC 容量，先确定性驱逐 DDC metadata，再按已提交
  Revision roots 和宽限期 sweep CAS；DDC 不作为 CAS GC root，完成 sweep 后
  仅移除已缺失 blob 的可重建 descriptor。活跃 build lease 或 pending transaction
  会使 CAS sweep 延期。它不是 L0-L3 DDC、磁盘配额管理、远程缓存或抗恶意
  路径替换的文件描述符级实现。回归入口为
  `prism_asset_build_cli/tests/cache_commands.rs`。
- **`.prism` 编辑态包协议**：`prism_asset_build_core::editable` 已提供
  schema 3 canonical 二进制编解码边界：包内固定记录 `AssetId`、kind、flags、规范设置、
  SourceRecord、稳定子资产目录、强/软/editor-only 依赖、显式子资产引用、编辑载荷与可选预览。
  解码受 schema、总长度和字段长度上限约束，拒绝截断、尾随字节、非 UTF-8/NUL 文本、
  非 canonical 子资产/依赖排序、自依赖及内嵌源哈希不符；内嵌源可显式转换为
  `SourceSnapshot`，外部源不会被误当作可重放快照。外部源可由调用方实现
  `EditableSourceProvider`；内置 `LocalFileSourceProvider` 只读取 content root 内、
  有界的普通文件，`resolve_source_snapshot` 会复核捕获字节与 `SourceRecord` 的 hash。
  `read_from_path`/`write_to_path`
  仅接受普通 `.prism` 文件，读取前有界，写入在同目录临时文件同步后原子替换并同步目录；
  API 不创建父目录，也不提供多写者锁或冲突解决。回归入口为
  `tests/editable_asset.rs`。其 `plan_subasset_reimport` 以 importer 提供的稳定
  `SubAssetId` 做纯规划：相同 ID 保留，名字变化报告为重命名，ID 改变只接受显式
  redirect，且删除被引用的子资产会拒绝计划；它不按枚举顺序或名称猜测身份。
  `EditableWorkspace` 在本地排他锁下扫描非符号链接包、拒绝重复 `AssetId`，调用
  caller-owned importer 和不透明载荷引用改写器，验证候选显式引用图，并通过带 prepare/commit
  标记的可恢复多包事务发布；未完成 prepare 的暂存目录会在下次 open 时清理，未 commit
  的事务回滚，已 commit 的事务保留新包并清理暂存。类型化设置、语义 diff、
  三方 merge 核心及 CLI diff 已由本节后续增量交付；Inline/External 载荷、工作区
  CAS 与租约/pin/GC 的本轮边界见本节首段和 §5.2。网络/凭据 source provider、
  编辑器冲突界面及其他 UI 和完整 runtime consumer 接线仍独立验收。

完整 EDL、实际纹理/VT/VG 流送消费者、编辑态资产的编辑器接线、
隔离/远程 Processor、目录级动态文件发现、通用平台 Cook、远程 CAS/Worker、发行服务和
规模性能验收仍未完成。

2026-10-21 运行时发布入口：`prism_asset::AssetServer` 已提供
`insert_runtime`/`replace_runtime`，保持 typed arena、事件与 RenderAsset
消费入口一致；同 server ownership、类型、强依赖和 cycle 在发布前校验，
替换保留原 handle，失败保持旧值/旧图/旧事件。14 项专项回归全部通过；
`cargo test -j 1 -p prism_asset --quiet` 完整默认配置共 336 项通过
（258 单元、77 集成、1 文档），0 失败、0 忽略。
这不是实际 Bake 资产消费者或 GPU 采样已经交付的声明。

2026-10-21 本地回归：`cargo test -j 1 -p prism_asset_build_core --features ecs
--quiet` 共 299 项通过（162 项单元、137 项集成），0 失败、0 忽略；CLI
`cargo test -j 1 -p prism_asset_build_cli --quiet` 共 51 项通过，0 失败、0 忽略。
核心包含 ECS 16 项、订阅容量 9 项、CAS 流式输出 13 项、CAS 引用发布 8 项和
输出生命周期 5 项；CLI 包含 graph/diff 10 项。命令使用单独临时 target、关闭
debug info 和 incremental；这些是本地正确性证据，不是全 workspace、硬件
流送或跨平台规模验收。

运行时共享加载的等待图已补齐独立根请求间的 cycle gate，覆盖普通依赖、直接
label → source 和 labeled 输出依赖；flight 结束按双向索引清理边。五项有界、
无 sleep 的受控并发回归通过，完整 `prism_asset` 默认配置共 322 项测试通过
（258 单元、63 集成、1 文档），0 失败、0 忽略。这是运行时死锁正确性修复，
不代表增量解码、完整 EDL、Build Cook 或规模性能验收完成。

2026-10-20 Profile 规划增量：`ImportRecipe::plan_with_profile` 在 DDC 查询前通过
`ProfileReader` 配置 owned processor，自动把实际读取字段的同一投影写入 ArtifactKey
和 `BuildInputSnapshot`；条件分支选择字段、缺失的可选字段同样计入依赖，未读取字段
变化不使节点失效。非 Profile 的 processor/设置/工具链/环境/输出契约与路由身份也
一起记录，规划失败不修改快照。`tests/profiled_recipe.rs` 的四项回归覆盖真实
BuildExecutor/DDC/CAS/Revision 发布、缓存复用、变更后继重建、已提交字段解释、
条件/缺失字段及失败原子性。完整默认配置核心测试共 244 项通过，0 失败、0 忽略。
该路径追踪的是规划工厂显式经过 reader 的访问，不自动拦截 Processor 的任意环境读取；
动态文件依赖、通用设置字段追踪和所有内置 importer 的接入仍需独立完成。

2026-10-20 DAG 执行增量：`BuildGraph::execute_parallel_with_limit` 在启动任何
Processor 前完成整图校验，避免存在环时先执行无关 ready prefix；作用域线程直接
借用依赖输出，fan-out 消费者不再逐个复制完整输入。线程 panic 保留实际 JobId，
同 wave 的失败仍按稳定 JobId 选择。`tests/graph_admission.rs` 的四项回归覆盖
共享输入指针、panic 身份、无效图零执行，以及十万节点深链的非递归规划和后继
失效传播。`cargo test -j 1 -p prism_asset_build_core --quiet` 共 240 项通过，
0 失败、0 忽略；十万节点测试是结构正确性证据，不是吞吐、峰值内存或时延达标证据。

2026-10-20 容器读取 SHIPPED 增量：`ContainerReadLimits`/`ContainerReadBudget`
覆盖声明元数据、条目数、stored/raw 大小、展开比例、累计挂载解码、输出与共享
活跃字节缓冲门禁；v2 挂载仅保留单个解码 Chunk，压缩 batch 对同一单元去重。
Manifest/VFS owned-range 在分配前复用同一预算。容器测试覆盖 v1/v2、BlockDeflate
block index、range-backed 命中 block、外层表篡改、布局重叠和预算拒绝。这不是跨包
驻留总预算、完整进程 heap 计量或远程/GPU 交付完成声明。

容器消费现统一遵循 `RangeSource::maximum_read_bytes` 的物理读取上限，包含
挂载校验、元数据/hash、全部已实现 codec 和运行时范围读取；远程 adapter 不再
因其单请求上限小于 header 或校验缓冲而无法挂载。Deflate 挂载校验同时修复了
64 KiB 流式输出缓冲的 Finish 使用错误。2026-10-20 实跑
`cargo test -j 1 -p prism_asset_container --all-targets --all-features --quiet`：
87 项单元、13 项 `block_format` 集成、10 项 `read_budget` 集成测试全部通过，共 110 项，0 失败、0 忽略。该结果不证明 HTTP/CDN
服务、GPU 交付或完整构建系统已经完成。

同一轮回归还证明 v2 writer 会在每个 chunk 编码完成后重新计算物理位置：压缩膨胀
不会破坏 RAW 计划的逻辑放置和对齐，编码后 raw/stored 两种物理范围均不重叠；伪造
Chunk Table 物理重叠会被 memory reader 和 range reader 拒绝。RAW、Deflate、
BlockDeflate 以及混合对齐组合均覆盖，恶意 RAW plan 仍会被 writer 拒绝。

`prism_gdeflate_gpu` 现已接入 GDF1 raw-DEFLATE tile 的 stored/fixed/dynamic/mixed 全 GPU
解码路径，统一 decoder 在 GPU 拒绝或完整性失败时回退 CPU golden，并输出明确
`DecodeReport`。2026-10-20 沙盒外以 `PRISM_REQUIRE_GPU=1` 执行直接 raw-DEFLATE
专项回归，7 项通过，覆盖 stored/fixed/dynamic/mixed、空流、末字节 padding、截断、
尾随字节、长度/预算拒绝及超过 64 KiB kernel 输出上限后的结构化 CPU fallback。
BlockDeflate 容器桥也有真实 GPU 且零 fallback 的证据。底层 GPU 常驻/批处理
现已交付；容器到 resident buffer 的完整性绑定也已交付，GPU feedback/page-table
与 runtime 解码消费接线仍未完成。
随后 hardened 回归移除了未发出的旧 decoder 路径枚举与错误变体，限制不可信输出预分配，并将
GPU submission/readback/map/poll 失败改为结构化错误和有界等待；隔离 checkout 的
`cargo check -p prism_gdeflate_gpu --locked` 已通过。早期主树缺失 compression 函数的
阻断已修复；本节仅报告明确执行的包级验证，不宣称完整 workspace 已全绿。

2026-10-20 沙盒外完整回归：
`PRISM_REQUIRE_GPU=1 cargo test -j 1 -p prism_gdeflate_gpu --quiet -- --test-threads=1`
通过 53 项单元和 25 项集成测试，共 78 项，0 失败、0 忽略。
`GpuDeflate::decompress_batch_resident` 与 fixed-only API 在分配前校验 tile 数、
累计设备字节和设备限制，一次 compute pass/submission 处理独立 tile，只回读 packed
status，全部成功后才一起返回 owned GPU buffer 与精确逻辑长度。失败不暴露部分输出；
回归覆盖跨 instance、同 instance 不同 device 的拒绝，以及同设备 clone 的接受。
该 API 仍同步等待状态，不证明容器 hash 的 GPU 校验、DirectStorage 或页流送闭环。
同一工作树 `cargo test -j 1 -p prism_render_architecture --lib compression --quiet`
通过 85 项压缩契约测试，覆盖 bounded inflate、严格流终止和 GDF1 边界。

2026-10-20 后续实现进展：`BuildInputSnapshot::invalidation_plan` 已将源身份、规范化设置
字节和 Profile 投影字段差异映射为直接 dirty jobs，并复用 DAG 后继闭包。构建前冻结
已提交基线，执行时使用该计划；不可变输入记录在发布前持久化，以内容派生 TransactionId
绑定 journal 的 Prepare/Commit、准确 Manifest hash 和基线 Revision。`why` 只读查询
这些已提交记录，不初始化 store/DDC、不执行恢复或截断 journal，拒绝孤立、损坏或错配记录。
CAS 基线元数据在执行前校验，候选可修复损坏 blob，提交时仍完整校验所有基线 payload；
未修复的损坏不能发布。显式 dirty job 在读取基线前校验。设置目前按完整规范化字节
跟踪；Profile 读取记录与字段投影已由上述 `plan_with_profile` 接入 Recipe 规划、
缓存键和已提交重建解释，任意执行期环境/文件读取的自动依赖发现仍未交付。
`prism_asset_build_cli` 的 JSONL protocol v1 已实现顶层构建、查询、发行和缓存命令的稳定启动/终态
事件、结构化成功结果/错误、确定性退出码和 stdout/stderr 分离。
历史批次 `cargo test -j 1 -p prism_asset_build_core -p prism_asset_build_cli --quiet`：
核心 236 项（含 14 项 `invalidation_plan`）、CLI 41 项（含 15 项 JSONL 集成测试）全部
通过，0 失败、0 忽略。测试覆盖跨进程发布竞争、失败基线保留、只读查询与篡改拒绝。
该批次当时仅含命令级事件；当前逐 DAG 节点事件、日志重放及类型化 editor 桥已在 core/CLI/container 与 editor 分批测试中通过，首次联合命令因 sandbox 拒绝 editor Git 子进程而退出 101（细节见本节开头），仍不代表通用 Cook、完整 Build Monitor UI 或规模验收完成。

容器 GPU 解码桥已从通用 `BlockDecodeBackend` 接入：CPU 是默认后端；启用
`prism_asset_container/gpu` 后可用 `GpuBlockDecodeBackend`，在 mount 校验、整块与
范围读取时对独立 raw-DEFLATE block 调用真实 GPU kernel，容器仍负责预算和 BLAKE3
校验。`BlockDecodeReport`/`BlockDecodeSummary` 显式区分 Raw、CPU、GPU 与 fallback，
容器先校验报告的 codec、attempt 标志和精确字节数，再校验解码 hash。2026-10-20
沙盒外强制 GPU 的两个 `block_format::gpu_backend` 测试通过：独立 block 的全量/跨块
范围解码，以及真实 writer→ChunkPlanner→memory/range mount→完整/范围读取均断言
GPU 路径且零 fallback，并验证预算释放。独立的容器 resident API 现已提供
GPU 常驻范围输出和批量 dispatch，feedback/page-table 闭环仍未完成。

容器常驻 API 为 `GpuBlockDecodeBackend::bind_validated_reader_chunk(reader, chunk_id)`：
只从已验证 reader 自取其持有的不可变 memory `Arc<[u8]>` 或可选 mmap backing，复用
同一 `ContainerReadBudget`；不接收调用方另传 bytes、chunk metadata 或第二套预算。
普通 range/remote reader 明确返回 `ResidentBackingUnsupported`，不隐式全读复制。
绑定解析/校验 BlockIndex 并核对内外层 payload hash；完整性来自普通挂载 CPU hash 校验
与同一 immutable backing 绑定，不是 GPU hash。
`ManifestReader::bind_gpu_resident_asset` 先验证 logical GUID 对应的命名 mount、winning
overlay、priority、container-local GUID 和容器长度/hash/generation，再授权 v2
BlockDeflate entry 的 route snapshot。remount 不撤销已有 capability，选择新 revision
需重新 bind；mmap backing 在 capability 整个生命周期（reader drop 后亦然）必须不可变。
请求按 asset-relative entry 边界校验，但输出 buffer 含完整 decoded block，不构成共享
chunk 中 entry 之间的访问控制边界。
`GpuResidentBlockPayload::read_range_resident` 在提交前完成整批主机/设备预算检查，
对命中 block 进行 GPU-only 解码，返回 owned buffer、精确范围与输出偏移，仅回读
状态，不回读 decoded payload、不执行 CPU fallback；设备预算是每批 admission，
不是累计 live VRAM 配额。GPU gather→原设备/队列 RHI fixed buffer pool 的代码及
六项真实 RenderApp GPU 验收见下段，不等于完整 VT/VG 或 DirectStorage。
2026-10-20 历史记录：沙盒外以 `PRISM_REQUIRE_GPU=1` 运行
`cargo test -j 1 -p prism_asset_container --all-targets --all-features --quiet --
--test-threads=1`，87 项单元、13 项 `block_format`、10 项 `read_budget` 和
7 项 `resident_blocks` 共 117 项全部通过，0 失败、0 忽略；强制环境缺少设备会失败。

**RenderApp resident fixed-buffer 窄桥与 fresh evidence**：
`pkg/prism_render_app/src/resident_instance.rs` 保留原始 native device/queue 与 RHI
resource tables；`ResidentRenderDevice::from_runtime` 验证 runtime 已提交 tuple，不以
adapter metadata 或不同 table 中相等的 ID 认证。factory creation snapshot 可能领先于
失败的 recovery replay，此时保留旧 runtime snapshot。
`render_asset/page_resident.rs::ResidentPagePool::upload_range` 已将 Manifest 授权输出
通过 GPU gather 拼接非 word 对齐字节，再 GPU→GPU copy 到该原设备/队列上的 RHI
fixed STORAGE buffer pool。旧 consumer 必须在同一 native queue 上、release/replace
之前提交 LAST use；retirement 不覆盖未来或未提交工作。回收只依据真实
`queue.on_submitted_work_done` callback，不接受调用方 completion proof 或假定帧延迟。
native submit 失败/panic 保留旧 publication，新 reservation 隔离至 pool 销毁且不再复用，
提交失败后重建 pool；设备恢复 commit 后重新取得 snapshot 并重建 pool/相关 GPU
capability，旧 device/table generation 资源不能迁移。pool backing 与每次 assembly
admission 预算不覆盖保留 source tiles、pipeline、driver overhead 或全局 live VRAM。

主代理提供、已核对实际日志的 fresh evidence：本轮沙盒外
`PRISM_REQUIRE_GPU=1 cargo test -j1 --locked -p prism_render_app --features resident-page-streaming --test resident_page_pool_gpu --quiet -- --test-threads=1 --nocapture`
运行 exit 0（session 90848），**6 passed / 0 failed / 0 ignored**，
Apple M2 / Metal Hardware，1.29s；权威日志
`/private/tmp/prism-asset-resident-evidence.2FUzTT/integration.log`。
本轮记录替代此前 1.73s 的六项结果，不计为额外六项；编译通过与实际运行通过分开认定。
`tests/resident_page_pool_gpu.rs` 确含真实 `PrismRenderPlugin` RenderApp，覆盖跨块/奇数
边界 compute 消费、替换回收、release/stale handle、跨设备/池拒绝、admission 失败
原子性与零 padding 复用；只验收固定 STORAGE buffer 和 compute consumer，不等于
实际 VT/VG feedback 完整链、DirectStorage/NVMe 零拷贝、全局 VRAM quota 或完整
GPU 失败注入/恢复矩阵。编译成功与运行成功是两个独立记录，不与旧容器数量相加。
**本轮集成与生产 lib 的可复核环境、命令和结果**：运行时 base HEAD 为
`1ad844451`，resident 改动尚未提交，运行对象来自混合 dirty 共享工作区（含并发修改）；
以下结果不代表该 HEAD 提交本身已包含 resident 改动。三次运行均使用生产
`prism_render_app` 的 `resident-page-streaming` feature；两个 lib 筛选使用同一版本
lib executable，集成测试使用独立 integration executable，共用环境：

```sh
export PRISM_REQUIRE_GPU=1
export CARGO_TARGET_DIR=/private/tmp/prism-asset-resident.OxKyTX
export CARGO_INCREMENTAL=0
export CARGO_PROFILE_TEST_DEBUG=0
export CARGO_PROFILE_DEV_DEBUG=0
cargo test -j1 --locked -p prism_render_app --features resident-page-streaming --test resident_page_pool_gpu --quiet -- --test-threads=1 --nocapture
cargo test -j1 --locked -p prism_render_app --features resident-page-streaming --lib resident_instance:: --quiet -- --test-threads=1 --nocapture
/private/tmp/prism-asset-resident.OxKyTX/debug/deps/prism_render_app-edc29ccc76ed9ddf render_asset:: --test-threads=1 --nocapture
```

- `resident_page_pool_gpu`：session 90848 已收取 exit 0，
  **6 passed / 0 failed / 0 ignored / 0 filtered out**，1.29s，Apple M2 / Metal Hardware；
  权威日志 `/private/tmp/prism-asset-resident-evidence.2FUzTT/integration.log`。
- `resident_instance::`：exit 0，**7 passed / 0 failed / 0 ignored / 676 filtered out**，0.11s；
  权威日志 `/private/tmp/prism-asset-resident-evidence.2FUzTT/resident-instance.log`。
- `render_asset::`：直接运行上述同版本实际 lib executable（不是另一次 Cargo 命令），
  exit 0，**58 passed / 0 failed / 0 ignored / 625 filtered out**，0.13s；
  权威日志 `/private/tmp/prism-asset-resident-evidence.2FUzTT/render-asset.log`。
  包含 5 项 `page_pool::resident_copy` 事务/边界测试：中止替换保留旧发布、精确完成值后
  回收、奇数长度 padding、提交错误保留旧页并隔离新区间、提交 panic 不复用可能已提交的
  区间。日志中的 expected caught panic 最终为 `ok`，不计失败；还包括
  `page_resident::tests::submit_validation_is_captured_before_publication_even_with_an_outer_scope`
  GPU scope 校验及固定页池真实 GPU 上传/替换、queue completion 和反馈/重建测试；
  日志明确记录 Apple M2 / Metal 硬件。

以上为本轮六项 RenderApp 集成与独立 lib/页池专项记录，不与此前六项或旧日期容器
记录重复累加为新全量通过数。集成验收仍限固定 STORAGE buffer 与 compute consumer；
上述通过不证明真实纹理消费、实际 VT/VG feedback→解码→上传→材质/几何 consumer
生产闭环、DirectStorage/NVMe 零拷贝、全局 live VRAM 配额或完整设备故障/恢复矩阵完成。

运行时 ready-wave 边界：`pkg/prism_asset/src/scheduler.rs::resolve_dependency_batch`
已为普通首次异步 load 按容量调度 sibling dependency、增量 poll 完成并补位；reload 的
`decode_reload_batch` 同样按 scheduler limit 有界并行并保持计划顺序输出，候选闭包最后
一次 revision-local commit。两者均已有 bounded ready-wave，不再是依赖逐项串行推进；
这不是完整 EDL、同步 loader 的执行中抢占或生产级 GPU feed，源码同步不新增测试计数。

当前仓库已交付一个可验证的 M0 垂直切片，但距离本文定义的 AAA 构建系统仍有明确缺口：

- **已完成（核心切片）**：`pkg/prism_asset_build_core` 已实现显式输入的确定性 `ArtifactKey`、内容哈希、BLAKE3 本地 CAS、确定性串行 `BuildGraph`/`Processor` 契约（节点依赖、拓扑、环/缺失依赖诊断、失败传播）；`BuildGraph::execute_parallel` 还提供按稳定 JobId 分波、线程安全 Processor、默认受主机并行度限制且可由 `execute_parallel_with_limit` 显式限流、确定性失败选择的真实独立 DAG wave 执行路径，以及本地 revision 事务。`BuildExecutor` 将这些组件接成单机串行/有界并行闭环：按显式 Processor/设置/Profile/工具链/环境/输出契约生成 key，校验 DDC descriptor 与 CAS 字节，缓存损坏时失效并重建，全部节点成功后才发布新 Revision；可选 `execute_verified_with_limit` 绕过 DDC，对每节点两次 fresh 输出逐字节比较，通过后才落该节点 CAS/DDC，结构化报告首个差异位置、长度与 hash。发布前现验证 Artifact dependency closure（缺失、自依赖、重复边、环）且拒绝重复 AssetId；Unix 和 Windows 使用 `fs4` advisory whole-file lock（分别映射 `flock`/`LockFileEx`）串行化独立 store handle，并在替换 `CURRENT` 前再次核对期望 Revision。虚拟几何 v1 资产已有 `CanonicalVirtualGeometryProcessor`，可验证、确定性重编码并生成 CAS/Manifest descriptor。
- **部分完成**：本地 DDC 已提供持久化 `ArtifactKey -> ArtifactDescriptor` 索引、确定性编码/校验和原子文件替换，与 CAS 分离；Unix/Windows DDC 索引已用 `fs4` advisory whole-file lock 保护跨进程 read-modify-write，避免独立句柄互相覆盖更新。新增公开的 `DdcCapacity`/`DerivedDataCache::evict_to_capacity` 提供显式 `max_entries`/编码索引字节上限，按 `ArtifactKey` 升序确定性驱逐并原子发布；它不是隐式 LRU，也不是完整 L0–L3 分层策略。BuildExecutor 已有受限的 ready-wave 并行 DDC/CAS 路径，并按稳定 JobId 顺序应用结果；串并行等价、限流、DDC/CAS 命中和并行失败不发布已有回归测试。仍无完整字段级失效分析、远程 worker/CAS、跨机器协调和大规模性能证据。发布事务已接入 Unix/Windows 跨进程锁、带持久化 `TransactionId` 的 append-only journal（兼容读取旧 payload frame）、Prepare/Commit/Abort marker、可选 RuntimePackage 的 descriptor/hash 绑定、启动恢复、孤儿 manifest/runtime 输出清理、部分 journal 尾帧截断恢复、`UnknownCommit` 状态识别、事务状态查询、按 transaction id 的显式 reconcile 和提交 Revision 重放；RevisionStore 已提供基于已提交 Manifest roots、带宽限期并在 pending transaction 时延期的本地 CAS 可达性 sweep，但完整磁盘故障注入、远程幂等重试协议、跨机器协调和事务级持久化 registry 仍未完成。已加入并在本地通过 8 项真实独立进程验收，覆盖 DDC 合并、不可变键冲突、Revision 竞争、Trust Policy stale writer，以及锁持有进程被强制终止后的锁释放和已提交状态保留；该证据仍不等于 Windows 原生运行、磁盘故障注入或远程协调已完成。`release.rs` 现提供本地 Manifest/CAS/publication hash 复核、单调 Revision gate，以及由 caller-owned Ed25519 seed 生成的域分离签名、内容派生 key-id、严格 signed envelope 和验签；持久 trust policy 的 stale-writer 检查与原子替换在 Unix/Windows 均处于同一跨进程排他窗口，本地 key 轮换/撤销和 Provenance 已接入，但它不提供密钥托管、跨机器信任根、外部 Worker 证明或完整 anti-rollback 发布服务。
- **部分完成**：`pkg/prism_asset_container` 已实现 v1 raw/per-payload raw-DEFLATE 容器和 v2 独立 Chunk Table 容器；v2 支持每 Chunk 独立 Raw/Deflate/`BlockDeflate`。BlockDeflate 采用独立 `PRBLKDF2` header/index、逐 block Raw/raw-DEFLATE、block hash 与完整 payload hash，支持 range-backed reader 只读取命中 block，并在 metadata、stored/raw budget、外层 Chunk Table 和压缩后 chunk overlap 上 fail-closed。v2 仍执行严格 ToC/Chunk Table/范围/哈希/对齐/零填充校验；Raw Chunk 支持确定性物理范围合并读取，整 Chunk Deflate 仍完整解码后切片。文件 `RangeSource`（positional I/O、短读/截断门禁、并发 range read）、overlay、确定性 Runtime Manifest v3（容器身份以及 route 级硬/可选依赖、初始驻留/streaming 层级、codec/schema、安装能力位图）均已有测试；`prism_asset_build_core::package_runtime` 已把 Build Manifest 的 artifact 依赖和 schema 映射到 Runtime Manifest v3，并将 `ChunkPlanner` 接入 v1/v2 实际容器布局。`package_runtime_patch` 现在能只读取新增/变更或 mapping 变化的 CAS payload，生成带 patch namespace 的容器、tombstone 和 canonical descriptor，并由 `RuntimePatchPackage::apply_to_manifest` 校验 base/patch/target manifest 绑定后返回目标路由快照；它还会重建并绑定 target `ReleaseProvenance`，拒绝 provenance 对象、字节、revision、manifest 或 container facts 不一致。当前仍不是完整发行协议：项目级驻留/streaming/install policy 仅有本地路由门禁，BlockDeflate 已有可注入且带执行报告的 GPU 解码桥，容器级 GPU 常驻/批处理范围输出已交付，GPU gather→原设备/队列 RHI fixed buffer 窄桥已有本节六项真实 RenderApp GPU 通过证据，实际 VT/VG 页生产链仍未完成；加密、签名信任根、跨包/远程 provenance 证明、DLC 闭包、远程发布和发布回滚尚未实现。容器层和 `prism_asset` 现在都有真实按范围读取接线；容器提供确定性有界 range batching，`AssetLoader::read_plan` 已允许声明完整输入或可拼接的有限物理 ranges，并在同步、初次异步和异步 reload 中，以 metadata/范围/预算/短读校验后装配连续 loader 输入；这仍不是 CDN/DirectStorage 按 Chunk 流送调度、任意格式的部分解码或完整 EDL。
- **部分完成的构建主链**：SourceSnapshot/ImportRecipe 的显式身份、`ImportRecipe::plan` 对处理器身份的绑定、source-root → recipe processor → BuildExecutor 的真实垂直链、基于成熟 `png` crate 的 PNG→规范 RGBA8 artifact importer，以及调用同一核心的 `prism_asset_build_cli`（`plan/import/build/inspect`）已落地并有测试；`build/import --verify-determinism` 接入同一双跑发布门禁，冷/热缓存均重新执行，普通构建仍可命中 DDC。CLI 还提供受限的 `package`/`validate`：从当前 Revision 运行 `ArtifactQualityGate`，调用 `package_runtime` 生成 canonical Runtime Manifest/raw container/publication descriptor，并对已有发行目录做逐字节复核。除兼容旧 PNG 参数外，`package`/`validate` 现在接受严格的 `version=1` 显式 mapping 文件，要求完整覆盖当前 Manifest、拒绝重复/未知/缺失 AssetId、非法路径和不安全容器名；这仍只覆盖当前 PNG 垂直切片，不代表通用 Cook。BuildExecutor 现在还可接收已验证 `DirtySet`，强制重算受影响闭包、复用未受影响的 DDC/CAS，并在串行、并行、资源预算和双跑确定性入口中保持原子 Revision 发布；`BakeService::submit_dirty` 也能按同一稳定拓扑选择并有界提交 RuntimeDerived 请求。`prism_asset_build_core::BakeService` 覆盖有界并发、确定性 key、协作取消、失败/panic 隔离、结果 descriptor 和无外部发布副作用；调度现复用有界 `prism_tasks::TaskPool`，并限制 worker 数量为 64；这些能力已进一步接入 ECS 和 opt-in Image 消费切片，但通用材质/场景消费者、编辑器与外部发布仍独立验收。完整 Source/Importer 插件体系、IR、字段级失效、DDC L0–L3、远程 CAS/worker、跨进程/跨机器确定性隔离、完整崩溃恢复与质量报告仍未完成。当前 executor 仍不是完整生产 Cook 系统。
- **新增的导入器注册切片**：`ImporterPlugin`/`ImporterRegistry` 已把处理器身份、扩展名、MIME 和 profile 依赖字段纳入显式 descriptor；注册时规范化元数据、拒绝重复 `ProcessorIdentity`，注册表按身份稳定排序，选择时要求唯一匹配并对缺失、无匹配、歧义返回结构化错误。内置 PNG importer 已接入该协议，测试覆盖扩展名/MIME 归一化、路径选择、注册顺序确定性和歧义拒绝。它是进程内注册/选择契约，不是完整 importer 插件生态、动态加载、隔离 worker、格式覆盖或准入/签名系统。
- **未完成的发行链**：构建侧 Runtime Manifest v3 和容器级 Patch vertical slice 已能持久化/校验 route 级依赖、tombstone、容器身份、descriptor 以及 target manifest 绑定；CLI 现已能读取已发布 base package 与 base/target mapping，生成确定性的本地 Patch descriptor、增量 manifest、target manifest、新增容器和 target `provenance.bin`，并拒绝 base route/container/mapping、provenance 或输出目录不一致；`patch` 的回归还会篡改 provenance 并确认应用失败。核心库和 CLI 现在能对 release descriptor 生成和验证 Ed25519 signed envelope：`package --signing-key-file` 写出 `release.sig`，`validate --verification-key-file` 在签名包上强制验签；`validate --trust-policy-file` 现在能读取持久化 `ReleaseTrustStore`，执行 key-id、撤销状态、最低 revision 和 anti-rollback 校验；`package`/`validate` 还写入并严格复核绑定 Build Manifest、Artifact、Runtime Publication 与 Container 事实的 `provenance.bin`；key file 仍是 caller-owned 原始 32 字节材料，不等于密钥托管或跨机器信任根。运行时容器安装另有基于 Runtime Manifest v3 元数据的本地 `RuntimeInstallPolicy`，并新增有界的本地 rollback/recovery handle，在 staged overlay 发布后可按 fingerprint、Manifest/container identity 和 provenance 复核后回滚或重启恢复。上述切片尚未形成远程信任根、密钥托管、DLC 独立闭包、平台 profile/能力矩阵和远程发布；CLI 仍只覆盖当前 PNG 垂直切片，release gate 已能在本地复核已提交 Revision 的 Manifest/CAS/publication 完整性并拒绝回退候选。
- **未完成的 AAA 规模能力**：VT/HLOD/World Partition/长音频分块、遥测回灌、Build Farm、百万资产 Registry、插件隔离/准入和多项目 Artifact 治理；虚拟几何已有 canonical processor，但尚未完成运行时 VT/VG page streaming 的全链路验收。

此前资产切片的历史边界：`prism_image` 对 v1 单 mip artifact 保持兼容，同时提供 v2 完整 mip artifact 的确定性编码/解码、语义与 alpha metadata round-trip、截断/尾随/尺寸/预算拒绝；该阶段 `CanonicalPngProcessor` 的 importer version 为 2，当前 SDK 冻结计划和限额契约已将其提升为 3，不能复用旧版本的 key。该阶段回归命令为 `cargo test -p prism_image`、`cargo test -p prism_render_driver`、`cargo test -p prism_asset_build_core`、`cargo test -p prism_asset_build_cli` 和 `cargo test -p prism_asset`；当前 SDK 验收见本节首段。这些记录证明对应切片的功能与失败门禁，不等于完整平台 Cook、压缩纹理、VT 或远程构建已完成。

本文的 M0/M1…路线图是验收目标，不代表这些能力已经存在；只有有代码、测试和运行时对接的切片才可标为完成。

### 可执行验收矩阵（2026-10-21）

补充状态（2026-10-16）：`prism_asset_build_core::release` 已增加持久化 `TrustPolicy`/`ReleaseTrustStore`，包含公钥派生 key-id、严格 canonical 编解码与校验和、key 添加/轮换/撤销、最低 revision、防止撤销 key 恢复、原子替换和 stale-writer 拒绝；CLI `validate --trust-policy-file` 已接入该持久化策略，并覆盖成功、撤销 key 和互斥参数回归。`provenance.rs` 与 CLI `provenance.bin` 已绑定并复核当前本地可见的 Manifest/Artifact/Publication/Container 事实。远程信任根、密钥托管、外部源码/工具链/Worker 证明和完整发行服务仍未完成。

矩阵中的“已实现”仅表示表列出的本地切片有实现路径及回归测试，不代表 AAA 生产成熟度、跨平台保证或性能达标。`部分实现` 表示存在可验证子集；`未实现` 表示当前没有可作为产品能力验收的端到端实现。代码/测试路径是复核入口，不把本节设计要求当成证据。

| 能力边界 | 状态 | 当前实现与可复核证据 | 尚未满足的验收条件 |
| --- | --- | --- | --- |
| Artifact 身份、确定性 DAG 规划与处理器执行 | 已实现（本地核心切片） | `prism_asset_build_core/src/hash.rs`、`graph.rs`；测试 `recipe_key_is_deterministic_and_all_declared_inputs_matter`、`topological_order_is_stable_across_insertion_orders`、`reports_missing_dependencies`、`reports_cycles_with_stable_job_ids`、`executes_real_transforms_and_preserves_declared_input_order` | 完整导入插件协议、字段级失效分析、超大图/百万资产规模证据未完成 |
| DAG wave 并行 | 已实现（BuildGraph 层） | `graph.rs`；`parallel_execution_matches_serial_outputs`、`parallel_execution_reports_smallest_failed_job_in_wave`、`parallel_execution_rejects_zero_concurrency`、`parallel_execution_with_limit_matches_serial_outputs` | 该 API 只执行 DAG processor，不负责 DDC/CAS/Revision 发布 |
| 原生 streaming executor 与 descriptor 协调器 | 已实现（本地切片） | `job.rs::BuildJob::streaming`、`job/stream.rs`、`cas.rs::open_verified`、`executor.rs::run_processor` / `prepare_job`、`executor/determinism.rs::verify_streams`；声明顺序输入、完整验证的 CAS reader、私有有界 writer、descriptor-only 持久协调器、唯一输入聚合 admission 的 buffered adapter、双跑逐字节比较后才 finish；`tests/streaming_executor.rs` 9 项包含在历史 SDK 批次 719 项默认回归中；最新回归分批结果见本节开头 | 零协调器载荷统计不代表 worker/processor heap 或进程峰值有界；隔离/远程 worker 和规模性能仍待实现/验收 |
| 进程内 Processor SDK 与冻结分析计划 | 已实现（可信进程内切片） | `processor.rs`、`tests/processor_sdk.rs` 19 项；显式 InputCatalog、分析期命名依赖、冻结 settings/profile/toolchain/environment/input/resource/output 契约、私有有界 ArtifactWriter、sticky I/O 失败、panic/协作取消、非缓存输出、warm DDC 重验证；PNG SDK 15 项与 CLI 同一规划链另有证据，均见本节首条 | 动态文件系统发现需 caller 建立 catalog；没有 OS 隔离、插件 heap 硬限制或 CPU 抢占；隔离/远程 Worker、插件准入与多格式平台 Cook 仍须交付 |
| BuildExecutor 并行执行 | 已实现（本地 ready-wave 切片） | `executor.rs` 的 `execute_parallel` / `execute_parallel_with_limit`；`tests/parallel_executor.rs` 的 7 项专项测试覆盖混合 DAG 串并行 Manifest/CAS/descriptor 等价、两种处理器放行顺序、真实并发峰值限流、重开 DDC 命中、损坏 CAS 选择性重建、错误/panic 不发布、按 JobId 选错及零并发无副作用；`executor/wave_results.rs` 对三个结果的全部六种完成顺序排列独立验证按 JobId 归约 | 不代表跨进程/远程调度、十万节点内存有界或大规模吞吐/延迟达标；处理器放行顺序不等同于线程实际完成顺序 |
| RuntimeDerived 进程内 BakeService | 已实现（本地调度与 ECS 结果消费切片） | `src/bake.rs`、可选 `ecs` 的 `src/bake_ecs.rs`；`tests/bake.rs`、`dirty_bake.rs`、`bake_subscriptions.rs`、`bake_ecs.rs` 覆盖 admission、确定性 key、共享执行、订阅容量、取消、失败、缓存、每帧消费配额、独立请求实例、替换/移除/despawn 和 last-good 保留 | 已有 opt-in Bake→Image 消费与 Null backend 验证；真实 GPU 采样、材质/场景消费者和编辑器预览仍待验收；RuntimeDerived 不进入离线 CAS/DDC/Manifest |
| DirtySet 增量 BuildExecutor | 已实现（本地增量执行切片） | `pkg/prism_asset_build_core/src/executor.rs`；`tests/incremental_executor.rs` 的 8 项测试覆盖串行/并行/资源预算/双跑入口、直接变更的后继闭包、未受影响 DDC/CAS 复用、未知 job 拒绝、空 dirty set、失败不发布和串并行等价；`BakeService::submit_dirty` 另有 `tests/dirty_bake.rs` 的 3 项测试覆盖稳定选择、重复请求合并、缓存、失败与取消；commit `19f3980c7` | BuildExecutor 仍是离线构建侧入口；远程调度和大规模性能基准未完成，Bake 的 ECS/Image 消费切片与它保持独立验收边界 |
| 双跑确定性发布门禁 | 已实现（本机同进程切片） | `executor/determinism.rs`、`BuildExecutor::execute_verified_with_limit`；`tests/determinism_gate.rs` 的 7 项测试证明冷/持久 warm DDC 均逐节点执行两次、不记 cache hit、相同有序依赖、串并行等价、差异位置/长度/hash 诊断、第二次错误/panic 拒绝且不发布、失败候选不提前落 CAS/DDC；`prism_asset_build_cli/tests/determinism.rs` 对 `build/import --verify-determinism` 各有冷/普通 warm/强制 warm 完整命令回归 | 不隔离处理器外部状态；不证明跨进程/跨机器/跨工具链可复现，也不把历史 DDC 内容当作本次对照。成功节点可留下有效缓存，不承诺全图缓存回滚 |
| 本地 CAS、DDC 与 BuildExecutor 缓存校验 | 部分实现 | `cas.rs`、`ddc.rs`、`executor.rs`；`detects_corruption_on_read`、`persists_and_restores_across_multiple_opens`、`ddc_hit_skips_processor_and_publishes_next_revision`、`corrupt_cas_blob_is_rebuilt_instead_of_returned_as_a_hit`、`concurrent_threads_merge_distinct_writes_without_lost_updates`、`readers_only_observe_complete_published_indexes` 和 DDC 容量驱逐回归测试；CLI `cache status`/`verify` 在不初始化 store 的前提下枚举并复核 CAS、DDC 与 current Revision，`cache prune` 显式驱逐 DDC metadata 并按 Revision root sweep CAS，`tests/cache_commands.rs` 覆盖只读、损坏、lease/pending transaction 延期、容量与非普通路径拒绝；DDC 稳定锁文件通过 `fs4` 在 Unix/Windows 提供排他 read-modify-write 窗口 | 分层 DDC/L0–L3、隐式 recency policy、磁盘配额管理、远端 CAS、跨机器协调、网络文件系统一致性和大规模性能证据未完成；普通 path API 对恶意并发路径替换仍有 TOCTOU 边界 |
| Artifact 与 Manifest 字节预算 | 已实现（质量门切片） | `validation.rs`；`max_artifact_bytes`、`max_total_manifest_bytes`、唯一 `ContentHash` 确定性计数、CAS 实际字节复核；默认策略保持兼容，单 artifact/总预算在预读阶段拒绝 | 尚未覆盖压缩后/平台 Cook 后预算、跨包聚合预算和远程发布服务 |
| SourceSnapshot / Recipe / PNG 导入垂直链 | 部分实现 | `source.rs`、`recipe.rs`、`import/image.rs`、`executor.rs`、`prism_image::artifact`；除 v1 兼容外，PNG importer 现在发布 schema v2 完整语义 RGBA8 mip 链，覆盖 odd-size ceil-halving、metadata round-trip、确定性编码及严格异常拒绝 | 仍不代表通用 importer、BCn/ASTC/ETC2 压缩、平台 Cook、VT/page artifact 或完整远程 runtime texture delivery 已完成 |
| `.prism` Editable Asset canonical 包 | 部分实现（schema 3 本地协议、工作区事务、保存载荷 Cook 与类型化设置） | `prism_asset_build_core/src/editable.rs`、`editable_payload.rs`；身份、设置、SourceRecord、稳定子资产、依赖/引用、Inline/External 载荷和预览采用 canonical 编码，严格 decoder 拒绝旧 schema、未知 tag、长度/排序/源 hash 错误。`EditableWorkspace` 在 `fs4` 排他锁下检查候选路径、引用图和外载荷对象，再通过可恢复事务发布；恢复清单 schema 2 独立演进。既有 `tests/editable_asset.rs`、`editable_identity.rs`、`editable_settings.rs`、`editable_save.rs`、`editable_mutation.rs` 记录协议、身份、设置及发布/恢复边界 | 外载荷生命周期和物化见下两行；编辑器冲突界面及其他 UI、远程 source provider、跨主机协调和运行时完整资产消费仍未完成 |
| 编辑态工作区 CAS、leases 与 durable history pins/GC | 已实现（本地切片，storage 专项 21 项通过） | `editable_storage.rs` 的 `store_payload`、`EditablePayloadLease`、`EditableWorkspaceSnapshot`、`retain_snapshot` / `retain_payloads` / `release_payloads`、`collect_payloads`；当前包与 pin 为 roots，恢复后扫描，活跃 lease 非阻塞延期，损坏包/pin 删除前拒绝；`tests/editable_payload_storage.rs` 独立 21 项通过，另有 `tests/editable_payload_build.rs` 的快照到冻结计划消费回归 | durable pin 仅保留载荷根，调用方仍持有历史包/命令；完整编辑器历史接线、远程租约、后台配额 GC、跨平台故障矩阵仍未完成；21 项专项单列，不计入既有 719 项默认回归 |
| 外载荷 Cook 与重导入物化预算 | 已实现（本地聚合 admission 与自动外置切片） | `editable_build.rs`、`editable.rs::reimport_with_payload_budget`；`tests/editable_payload_build.rs`、`editable_payload_reimport.rs` 记录 hard 闭包、去重、损坏拒绝、预算前置、回调输出预算及大于 32 MiB 自动外置；父任务已核验本次默认回归包含这些 CAS 迁移路径，另确认 CLI `tests/editable_workflow.rs` 最新 11 项全部通过（含 materialization flag），未在此追加总数 | 冻结/回调载荷限额不等于 heap 或峰值内存保证；作者态聚合物化与流式 Processor SDK 是不同边界；storage 专项证据见上一行 |
| 编辑态稳定 ID 三方 semantic merge | 已实现（核心规划、显式冲突选择与受保护保存切片） | `prism_asset_build_core/src/editable_merge.rs` 的 `plan_editable_merge`、借用冲突证据及 `EditableMergePlan::resolve`；`tests/editable_merge.rs` 覆盖独立修改合并后保存/重开/真实 Cook、源与预览变化的持久 DDC 复用、不透明载荷显式选择、未完整选择拒绝、引用失效、编码预算、身份不符、重复名称及并发保存后旧 hash 拒绝；CAS 迁移借用 `&EditablePayload`，按 `encoded_len()` 精确预算，包含混合 storage 冲突和 storage-only 保存/DDC 场景 | 设置、载荷 enum、源和预览仍按完整值解决冲突；存储迁移与并发内容修改不隐式拼接；格式内部细粒度合并、编辑器冲突界面、完整命令历史和跨主机协作未完成 |
| 编辑态快照 CLI semantic diff | 已实现（只读、有界文本与 JSONL 切片） | `prism_asset_build_cli/src/editable_diff.rs` 直接调用 core `diff_editable_assets`；`tests/editable_semantic_diff.rs` 的迁移前十项历史回归覆盖相同快照、metadata-only/Cook 分类、稳定 ID 子资产及依赖/引用变化、缺席与空预览、严格解码、每文件预算、非普通文件/符号链接拒绝、集合及转义后输出预算与输入无副作用；CAS 增量报告载荷 hash/逻辑长度/storage，不读对象。core `tests/editable_diff.rs` 另记录 storage-only 非空 editor/import 差异与保存/重开后的 key/DDC 复用 | 仅比较两个本地保存快照，摘要不证明外载荷存在；外部依赖 artifact 变化不由本地 diff 判定；不包含编辑器差异界面、自动 merge 发布或文件描述符级抗恶意路径替换保证 |
| ImporterPlugin / ImporterRegistry | 已实现（进程内注册选择切片） | `prism_asset_build_core/src/import/mod.rs`、`import/image.rs`；`tests/import_registry.rs` 的 `built_in_registry_normalizes_and_selects_by_extension_or_mime`、`selection_has_explicit_missing_and_no_match_errors`、`registration_and_selection_are_deterministic_and_ambiguity_is_explicit`；覆盖扩展名/MIME 归一化、内置 PNG 注册、稳定身份排序、重复身份/歧义拒绝和 profile 字段元数据 | 动态插件加载、隔离 worker、更多格式、插件准入/签名和完整 Source/IR/Recipe 生态未完成 |
| 本地 Revision 事务与恢复 | 部分实现，最新耐久性专项 13 项通过 | `transaction.rs`、`journal.rs`、`tests/cross_process.rs`；已有 journal 恢复、尾帧截断、损坏拒绝及真实子进程发布竞争测试；`fs4` 提供 Unix/Windows 本地锁后端，`NamedTempFile::persist` 覆盖已有 CURRENT；`transaction/durability_tests.rs` 的权威日志记录 13 passed / 0 failed，含 preopened writer 6 场景及 Abort parent resync 3 场景 | UnknownCommit 非失败回滚，状态查询非持久性屏障；两项耐久修复定向通过。首次联合命令因 editor Git 子进程被 sandbox 拒绝退出 101，其余已执行 suites 通过但不构成全量通过；观察边界断言、journal 短读与 phase 诊断已进入后续验证批次。完整磁盘故障矩阵、Windows 原生验证、远程幂等协议、跨机器协调及网络文件系统一致性仍未完成；锁 I/O 失败不无锁降级 |
| 本地发布完整性与单调 Revision gate | 部分实现（含 CLI 持久化 trust policy 与本地 Provenance 接线） | `release.rs`、`provenance.rs`；`release_descriptor_is_deterministic_and_strictly_decodable`、`ed25519_release_signatures_are_deterministic_and_verifiable`、`ed25519_release_signatures_reject_tampering_and_wrong_keys`、`accepts_only_integral_current_manifest_and_cas`、`rejects_rollback_before_any_release_side_effect`、`failed_accept_does_not_advance_floor`、`stale_trust_store_cannot_overwrite_a_newer_policy`、`trust_store_file_lock_blocks_until_guard_is_released`；`ReleaseSigner`/`ReleaseVerifier` 使用域分离 canonical descriptor、内容派生 `ReleaseKeyId` 和严格 signed envelope；`ReleaseProvenance` 绑定 Build Manifest、Artifact、Runtime Publication 与 Container 的 revision/hash/长度/依赖事实；持久 trust policy 的跨进程锁在 Unix/Windows 覆盖 stale-writer 检查和原子替换；`package`/`validate` 写入并逐字节复核 `provenance.bin`；`prism_asset_build_cli` 的 `validate --trust-policy-file` 通过 `ReleaseTrustStore::open` 验证持久化策略，`package_validate.rs` 覆盖成功、撤销 key 和互斥参数 | 密钥托管、跨机器 anti-rollback、远程发布服务、外部源码/工具链/Worker 证明和审计服务仍未完成 |
| Runtime Manifest / raw/chunk 容器打包桥接 | 部分实现（含 Patch vertical slice、本地原子安装事务与本地 Provenance） | `package.rs`、`runtime_patch.rs`、`provenance.rs`、`prism_asset_container::install_runtime_package`；除既有 package/patch/安装事务测试外，`package_runtime_can_emit_independently_block_compressed_chunks` 已覆盖 `PackageOptions::chunk_codec = Some(BlockDeflate)` 的运行时包接线，容器侧另覆盖 block range、预算、外层表篡改和 overlap 门禁；`ReleaseProvenance` canonical round-trip/ordering 和 `patch_emits_canonical_target_provenance_and_rejects_tampering` 测试仍有效 | 尚未冻结完整发行协议；远程分发/自动发现/加密、签名信任根、DLC 独立闭包和远程 package-level 发布回滚仍未实现；已有本地安装 rollback/recovery handle；236 项是历史 core 包级记录，最新 worker/editor 验收须另行执行 |
| DAG observer / editor typed bridge | 实现与分批测试通过 | `executor/observation.rs`、`execute_observed`、`tests/build_observation.rs`；共享串并行/资源/dirty/verify 路径，coordinator 顺序与完整节点终态，真实 cache/call count/determinism/descriptor 证据；editor 全套 105 项通过、doc tests 0，真实 CLI 流程及 uncertainty 协议在内 | 首次联合命令因 sandbox 拒绝 editor Git 子进程退出 101；后续 core/CLI/container 与 editor 分批通过，不等同完整 Build Monitor UI、预览或命令历史 |
| CLI | 部分实现（本地构建/查询/缓存/Patch、逐节点事件与日志重放） | `pipeline.rs`、`mapping.rs`、`patch.rs`、`editable.rs`、`query.rs`、`cache.rs` 维持 source/工作区、package/validate/provenance 与缓存链；`execution_events.rs`、`output.rs`、`event_log.rs` 接入真实 observer、JSONL v1、sync-before-stdout 日志及 frozen-prefix replay。最新 CLI 日志 121 项通过，包含 `tests/node_events.rs` 9 项，证据范围见本节开头 | 内置 image Cook 与 caller-owned 核心 cooker 不代表完整格式/通用平台 Cook；完整 Build Monitor UI、目标平台 Cook、加密/远程签名信任根和完整发行闭包仍未完成；日志不是事务恢复或自动续跑，输出失败不证明 publication 回滚 |
| GPU runtime 解压桥、远程 Build Farm、完整 Cook/发行链 | 部分实现（kernel、reader-owned 容器/Manifest resident 与 RHI fixed buffer 窄桥已实现；本轮六项真实 RenderApp GPU 已通过并有日志） | `prism_gdeflate_gpu::GDeflateDecoder` 覆盖 stored/fixed/dynamic/mixed raw-DEFLATE 的 GPU 解码、结构化 CPU fallback 和 `DecodeReport`；`PRISM_REQUIRE_GPU=1 cargo test -p prism_gdeflate_gpu --test decoder_gpu` 通过并断言 `DecodePath::GpuDeflate`。`prism_asset_container/gpu` 将独立 BlockDeflate block 接到该 decoder；`block_format::gpu_backend_decodes_blockdeflate_mount_and_ranges` 在强制 GPU 环境通过完整校验及跨 block range 回归。容器 backend 已返回逐块 GPU/fallback 报告及操作汇总；真实 memory/range 容器读取和混合 block 测试均已在强制 GPU 环境断言零 fallback | 已有 reader-owned memory/mmap+budget resident、Manifest route snapshot、GPU gather→原设备/队列 RHI fixed STORAGE buffer 与独立 feedback/page-table；本节新增生产 lib `resident_instance::` 7 项、`render_asset::` 58 项独立通过证据，含页池事务/失败/panic 与 GPU scope 校验，本轮 `integration.log` 已记录六项 fixed-buffer/compute consumer 集成通过（1.29s），不与此前六项或旧日期记录重复累加；预算不是全局 live VRAM，压缩容器到实际 VT/VG 页的 feedback→解码→上传→消费闭环仍未接通，完整 GPU 失败注入/恢复矩阵，以及端到端 GPU Cook、远程调度、通用平台 Cook 和完整发行链仍未完成；强制硬件测试需在可获得 GPU 的 runner 验收 |

运行时桥接的新增边界：`prism_asset_container` 的 `mmap` feature 只增加不可变本地文件的只读 `MmapRangeSource`，不改变 v1/v2 容器校验或默认 positional-I/O 路径；`prism_world_runtime` 的 `asset_container` feature 提供同步 `AssetContainerCellProvider`，通过 Runtime Manifest/OverlaySet 路由完整 cell payload，分配前检查长度并在读前/读后检查取消、偏移、checksum、header 和 range-source 错误。两者都没有把容器消费升级成异步可抢占读取、GPU-direct I/O 或完整场景解析；对应测试也只证明边界和正确性，不证明吞吐目标。

失败原子性采用精确定义：Processor 失败后不得发布新 Revision；`processor_failure_does_not_publish_revision` 与集成测试 `tests/publication_atomicity.rs::failed_later_job_does_not_publish_a_new_revision` 覆盖串行执行；`tests/parallel_executor.rs` 另覆盖并行后续 wave 错误/panic 后 `CURRENT`、旧 Manifest 和旧 CAS 保持可用，失败节点的后代不执行。缓存写入不是事务回滚，也不得描述成所有磁盘字节均回滚：成功的早期 wave/同 wave 节点可能已留下有效 CAS/DDC。限流测试用有超时的条件变量 rendezvous 证明真实重叠，不把执行耗时或 sleep 当作并发证据。

历史本地验证命令：`cargo test -j 1 -p prism_asset_build_core --quiet`、`cargo test -j 1 -p prism_asset_build_cli --quiet`、`cargo test -j 1 -p prism_asset_container --features mmap --quiet`、`cargo test -j 1 -p prism_world_runtime --features asset_container --lib --quiet`；当时覆盖 importer registry、Patch provenance、容器 mmap 和 world cell provider，以及既有 build/CAS/DDC/revision 门禁。它们不验证当前未提交 worker/editor/事务修复，也不是规模或性能达标声明；最新证据范围以本节开头分批记录为准。

运行时资产内核的加载、热重载、流送和容器消费状态以 [`prism_asset_design_zh.md`](prism_asset_design_zh.md) 的“实施状态”为准；本矩阵只判定 Asset Build 与其运行时交付边界，不将两侧目标规格合并成已交付能力。

---

## 1. 定位与核心结论

> **读者门槛**：本文件把“验收规格”与“仓库当前垂直切片”并列描述。看到“应/必须/目标”时，必须同时查阅 §实施状态与对应测试；没有实现路径、失败测试和可重放产物的条目，不得进入“已完成”清单。

### 1.1 一句话定位

**Prism Asset Build 是 Prism 的内容编译器与制品生产系统**：它把不可控、面向创作的源数据，转换为确定、可缓存、可验证、可流送、面向目标平台的运行时数据。

```text
Source Assets
    ↓ Import / Normalize
Editable Assets + Intermediate Representation
    ↓ Build Graph / Bake
Immutable Artifacts
    ↓ Cook / Validate / Chunk / Package
Runtime Manifest + Containers + Patch Metadata
    ↓
prism_asset Runtime
```

### 1.2 为什么不能只做一条 Pipeline

AAA 资产不存在统一的线性处理过程。一个角色源文件可能同时产生渲染网格、虚拟几何页、骨架、动画、布料代理、碰撞体、材质、缩略图和编辑器预览；其中每项又受平台、质量档位和项目策略影响。因此系统的真实模型必须是 **Artifact DAG（制品有向无环图）**：

```text
                                     ┌─ Skeleton ─ Animation Segments
                                     ├─ Skin Binding ─ GPU Skin Data
FBX/USD ─ Scene IR ─ Mesh IR ────────┼─ Render Mesh ─ Meshlets ─ VG Pages
                 │                   ├─ Collision Mesh
                 │                   └─ Preview Mesh
                 └─ Material IR ─ Material Bake ─ Shader/Pipeline Requests
                                      └─ Texture IR ─ Mips ─ Platform Texture
```

导入、烘焙、Cook、验证、打包和发布只是 DAG 上的标准 Recipe。系统核心负责“怎样规划、执行、缓存、追踪和提交”；插件负责“怎样理解和转换某种内容”。

### 1.3 硬目标

1. **效果**：不因构建系统能力不足而限制材质、几何、动画、毛发、布料、地形、体积、音频和电影级内容。
2. **性能**：将能离线完成的工作全部离线化；运行时只做必要的解析、解压、上传和驻留决策。
3. **易用性**：拖入即用、默认正确、错误可修复；高级选项按需展开，而不是把底层格式细节暴露给普通美术。
4. **易扩展**：增加资产类型、处理器、平台和发布目标时，不修改核心调度与制品模型。
5. **易维护**：稳定协议、小型 crate、显式版本、结构化诊断、可重放构建和端到端追溯。
6. **规模化**：支持百万级资产记录、十万级构建节点、多人共享 DDC、构建农场和多平台并发 Cook。
7. **确定性**：相同输入、工具链、Profile 和依赖得到逐字节一致的制品。
8. **可靠性**：构建失败不污染有效制品；编辑器和运行时始终可以继续使用最后一次成功版本。

### 1.4 非目标

- 运行时不解析 FBX、USD、PSD、EXR 等创作格式。
- 不把目录结构等同于加载边界、打包分组或资产身份。
- 不允许处理器绕过制品接口直接改写 Registry 或发布目录。
- 不以“支持所有格式”为第一目标；优先保证核心格式链路达到生产质量。
- 初期不自研所有编解码器；第三方工具通过受控适配器接入，并锁定版本与许可证信息。
- 不让远程缓存成为正确性依赖；远程服务不可用时可退回本地构建。

---

## 2. 设计原则

### 2.1 Asset 与 Artifact 必须分离

- **Asset**：用户认知中的逻辑资产，有稳定 `AssetId`，允许移动、重命名和修改。
- **Artifact**：某次确定性构建产生的不可变制品，以内容寻址，可缓存、去重、打包和分发。
- **Blob**：Artifact 的二进制载荷，可被多个 Artifact 引用。
- **Manifest**：某次成功构建中，从 Asset/逻辑路径到 Artifact/Chunk 的不可变映射快照。

同一个 `AssetId` 可以在不同 Platform Profile 下映射到不同 Artifact；相同 Artifact 内容也可以被多个 Asset 复用。

### 2.2 路径不是身份

路径只用于组织和发现，不能作为引用稳定性的根。资产身份采用内嵌的稳定 `AssetId`；源数据、导入设置与处理器版本分别参与内容键计算。

### 2.3 默认增量，完整重建只是校验手段

所有节点必须声明输入、版本和配置。系统根据键判断复用、失效与重建，不依赖修改时间。完整重建用于发行验证、缓存审计和确定性校验，而不是日常工作流。

### 2.4 结果事务化

处理器输出先进入临时区；只有全部验证成功后才原子提交 Artifact、Registry Revision 和 Manifest。失败、取消或崩溃不能留下“半个新版本”。

### 2.5 编辑体验与发行正确性使用同一内核

编辑器、CLI、CI 和 Build Farm 共用图规划、处理器、缓存键和验证逻辑。编辑器可以使用更快的 Preview Recipe，但不能另写一条行为不一致的隐式导入链。

### 2.6 策略与机制分离

- 机制：DAG、缓存、调度、事务、诊断、内容存储。
- 策略：纹理质量、LOD 误差、平台格式、包分组、验证严重度。

策略由 Profile 和 Recipe 声明，不散落在处理器的 `if platform == ...` 分支中。

### 2.7 离线制品与进程内派生：一条内核，两种调度

“烘焙”不是一种资产类型，而是把可离线化的计算换成运行时成本。一份派生数据是否进入本系统，由 `DerivationClass`（§4.6）判定，而不是由“它是不是烘焙”判定：

- **离线制品（`OfflineShipped` / `OfflineEditorOnly`）**：输出只由 `源字节 + ImportSettings + Profile/平台 + Schema + 工具链指纹` 决定，可字节复现、可共享 DDC、可进发行包——必须作为本系统的 Recipe/Processor，其 DAG、缓存键、CAS、DDC、Revision、事务与 Provenance 全部由本系统持有。
- **进程内派生（`RuntimeDerived`）**：输出依赖运行时/会话状态（视点、破坏、编辑脏区），或必须在交互时延内重算——不进 DDC、不进 Manifest，由编辑器/运行时的进程内调度器执行，但必须复用同一 Bake Kernel（§6.6）。
- **驱动本地缓存（`DriverLocal`）**：键含驱动/GPU/设备信息，非内容寻址，永不进 DDC/Manifest（如 PSO/Pipeline Cache）。

边界两侧共享同一内核与同一确定性纪律（§18.1）：编辑器预览烘焙与发行烘焙必须是同一份算法代码的两种调度，不允许“编辑器专用近似分支”。这是 §2.5 在烘焙场景下的具体化，也是 `prism_asset` 只做消费、`prism_bake_*` 只做算法内核的职责依据。

每一种派生数据都必须在本系统与 `docs/prism_derived_data_contract_zh.md` 登记五元组：输入集合 / 键材料 / 失效触发 / `DerivationClass` / 确定性等级。

---

## 3. 总体架构

```text
┌──────────────────────────────────────────────────────────────────┐
│ Frontends                                                        │
│ Prism Editor · CLI · CI · Build Farm · Project Automation        │
├──────────────────────────────────────────────────────────────────┤
│ Workflow                                                         │
│ Build Request · Recipe · Platform Profile · Quality Policy       │
├──────────────────────────────────────────────────────────────────┤
│ Planner / Orchestrator                                           │
│ Asset Graph · Artifact DAG · Invalidation · Scheduler · Retry    │
├──────────────────────────────────────────────────────────────────┤
│ Processor SDK                                                    │
│ Importer · Transformer · Baker · Compiler · Validator · Packager │
├──────────────────────────────────────────────────────────────────┤
│ Artifact Services                                                │
│ CAS · DDC · Registry · Manifest · Provenance · Transaction       │
├──────────────────────────────────────────────────────────────────┤
│ Platform Services                                                │
│ prism_tasks · prism_platform · VFS · Process · Crypto · Network  │
└──────────────────────────────────────────────────────────────────┘
                                  │ published contract
                                  ▼
┌──────────────────────────────────────────────────────────────────┐
│ prism_asset Runtime                                              │
│ Mount · Resolve · Async Load · Stream · Residency · Evict        │
└──────────────────────────────────────────────────────────────────┘
```

### 3.1 建议 crate 划分

```text
pkg/prism_asset_build_core/       # ID、键、Artifact、协议、事件、错误
pkg/prism_asset_registry/         # Asset Registry、Revision、依赖/反向依赖
pkg/prism_asset_graph/            # DAG 规划、失效传播、循环诊断
pkg/prism_asset_processor/        # Processor SDK、注册表、Schema 与上下文
pkg/prism_asset_build/            # Orchestrator、调度、事务、重试、取消
pkg/prism_asset_cas/              # Blob CAS、去重、完整性校验、GC
pkg/prism_asset_ddc/              # 本地/共享/远程派生数据缓存
pkg/prism_asset_profile/          # Platform/Quality/Profile 合并与验证
pkg/prism_asset_validation/       # 规则引擎、预算、基线和报告
pkg/prism_asset_package/          # Chunk、容器、Manifest、Patch/DLC
pkg/prism_asset_build_cli/        # import/build/cook/package/inspect/diff
pkg/prism_asset_build_editor/     # 编辑器适配，不持有业务真相

pkg/prism_import_image/           # 具体插件；以下同类可独立演进
pkg/prism_import_gltf/
pkg/prism_import_usd/
pkg/prism_bake_texture/
pkg/prism_bake_mesh/
pkg/prism_bake_animation/
pkg/prism_bake_audio/
pkg/prism_bake_shader/
```

`prism_asset_build_core` 不依赖具体格式、GUI 或网络；构建服务依赖 `std`，而 `prism_asset` 的运行时身份/句柄核心仍可保持 `no_std + alloc` 边界。

### 3.2 与 `prism_asset` 的职责边界

| 能力 | Prism Asset Build | `prism_asset` Runtime |
|---|---:|---:|
| 源格式解析、导入设置 | 是 | 否 |
| 资产构建图与 DDC | 是 | 否 |
| Mesh/纹理/动画离线烘焙 | 是 | 否 |
| Cook、打包、签名、Patch | 是 | 否 |
| 运行时容器挂载 | 产出协议 | 执行 |
| `AssetId`/依赖契约 | 共同协议 | 共同协议 |
| 异步加载、流送、驻留 | 生成流送数据 | 执行 |
| 编辑期热重载 | 触发增量重建 | 原子接收新制品 |

构建侧和运行时侧共享**版本化协议 crate**，但不能直接共享包含编辑器依赖的实现 crate。

---

## 4. 领域模型与稳定身份

### 4.1 核心类型

```rust
pub struct AssetId(pub u128);             // 用户逻辑资产身份
pub struct SubAssetId(pub u64);           // 一个源包内的稳定子资产身份
pub struct ProcessorId(pub u128);         // 处理器身份，不以类型名隐式推导
pub struct ArtifactKey(pub [u8; 32]);      // 构建语义键
pub struct ContentHash(pub [u8; 32]);      // 实际字节内容哈希
pub struct BuildRevision(pub u64);         // Registry 的单调修订号
pub struct SchemaVersion(pub u32);
pub struct ProfileHash(pub [u8; 32]);
```

### 4.2 三种不同的哈希

不可混淆：

1. **Source Hash**：规范化源输入的内容哈希。
2. **Artifact Key**：预测某个节点语义输出的缓存键。
3. **Content Hash**：节点实际输出字节的哈希，用于完整性验证和 Blob 去重。

```text
ArtifactKey = H(
    protocol_version,
    processor_id,
    processor_version,
    ordered_input_artifact_keys,
    canonical_settings,
    effective_profile_hash,
    toolchain_fingerprint,
    declared_environment_fingerprint
)
```

不允许把机器绝对路径、时间戳、线程数、随机种子或本地用户名隐式加入键。确实影响输出的环境必须显式声明并规范化。

### 4.3 `AssetRecord`

```rust
pub struct AssetRecord {
    pub id: AssetId,
    pub kind: AssetKindId,
    pub display_name: String,
    pub logical_path: LogicalAssetPath,
    pub source: SourceDescriptor,
    pub import_settings: SettingsBlob,
    pub labels: Vec<LabelId>,
    pub hard_dependencies: Vec<AssetRef>,
    pub soft_dependencies: Vec<AssetRef>,
    pub editor_only: bool,
    pub revision: BuildRevision,
}
```

硬依赖进入就绪闭包；软依赖只进入预取、可选内容或运行时按需解析。构建规划必须区分二者，避免“引用了一个皮肤列表就把所有皮肤打进启动包”。

### 4.4 `ArtifactDescriptor`

```rust
pub struct ArtifactDescriptor {
    pub key: ArtifactKey,
    pub kind: ArtifactKindId,
    pub schema: SchemaVersion,
    pub content_hash: ContentHash,
    pub blob: BlobRef,
    pub byte_len: u64,
    pub alignment: u32,
    pub platform: Option<PlatformId>,
    pub dependencies: Vec<ArtifactDependency>,
    pub chunks: Vec<ChunkDescriptor>,
    pub provenance: Provenance,
}
```

Artifact 一经提交不可原地修改。任何修改产生新键/新内容并通过新 Manifest 指向它。

### 4.5 子资产稳定性

FBX/USD/glTF 内部的 Mesh、Skeleton、Animation 等子资产不能只按数组下标寻址。Importer 需要构造稳定 `SubAssetId`：

- 优先使用源格式的持久对象 ID。
- 其次使用规范化层级路径 + 类型 + 作者标识。
- 同名冲突必须报诊断，不允许依赖枚举顺序。
- 重导入时输出子资产匹配报告：保留、增加、删除、疑似重命名。
- 删除仍被引用的子资产时阻断提交，或要求显式重定向。

> **当前实现边界**：`EditableAsset::plan_subasset_reimport` 提供无副作用的稳定 ID
> 对账切片：输入与输出目录必须严格排序；同 ID 的 kind 变化被拒绝，名字变化被记录
> 为确认重命名；ID 变化不做启发式匹配，只接受 caller 给出的 kind 相同 redirect。
> `EditableWorkspace::reimport` 已将该计划接入本地工作区：它捕获嵌入或 caller-owned
> external source snapshot，调用 caller-owned `EditableReimporter`，用显式
> `EditableSubAssetReference` 找出被引用的删除，按 redirect 更新显式引用并通过
> caller-owned `EditablePayloadReferenceRewriter` 更新不透明载荷；整个候选图验证后以
> 有锁、可恢复的多包事务发布。稳定 ID 派生策略、远程源和语义合并仍由上层实现。

### 4.6 `DerivationClass`

每一份派生数据（烘焙产物、缓存、代理、预计算场）都必须在 Recipe/Processor 描述符与 `docs/prism_derived_data_contract_zh.md` 中声明其调度与持久化等级：

```rust
pub enum DerivationClass {
    /// 离线构建、进发行包、可共享 DDC；必须字节可复现。
    OfflineShipped,
    /// 离线构建、仅编辑期消费；可缓存，不随包发行。
    OfflineEditorOnly,
    /// 进程内重算（脏区/dirty-set 驱动）；可持久化为本地 cache，不进 DDC/Manifest。
    RuntimeDerived,
    /// 键含驱动/GPU/设备，非内容寻址；永不进 DDC/Manifest。
    DriverLocal,
}
```

判定顺序即 §2.7 的三条：纯函数性 → 是否值得发行/共享 → 时延容忍。任一不满足就不得标记为 `OfflineShipped`；误标会让非确定或会话相关的产物污染共享 DDC，是 §1.3 确定性与 §26 可靠性风险的直接来源。

---

## 5. Source、Editable Asset 与中间表示

### 5.1 四层内容形态

| 层次 | 用途 | 可变性 | 是否进入发行包 |
|---|---|---|---:|
| Source Asset | DCC/外部工具创作真相 | 外部可变 | 否 |
| Editable Asset | Prism 编辑语义、身份与设置 | 可事务修改 | 否 |
| Intermediate Artifact | 跨处理器、高保真 IR | 不可变 | 通常否 |
| Runtime Artifact | 平台与质量档位优化数据 | 不可变 | 是 |

### 5.2 `.prism` 编辑态资产包

一个 `.prism` 文件是一个自描述编辑资产，不依赖旁车 `.meta`：

```text
Header
  magic / schema / AssetId / kind / feature flags
Import Settings
  typed canonical settings blob
Source Record
  source URI / source format / source hash / optional embedded source
Sub-asset Directory
  stable SubAssetId / name / kind
Dependency Records
  hard / soft / editor-only dependencies
Explicit Sub-asset References
  target AssetId / stable SubAssetId / hard | soft | editor-only
Editable Payload
  schema 3: Inline(tag 0 / u32 length / bytes)
          | External(tag 1 / ContentHash[32] / u64 byte_len)
Optional Preview
  thumbnail / bounds / waveform / summary
```

它不是运行时格式，也不是 DDC。schema 3 的编辑载荷可内联或引用工作区 CAS；
External 段固定为 41 字节（含 tag），其逻辑长度不计作包内字节。仅复制外载荷
包不能带走其内容；可迁移/归档的完整快照还需相应 CAS 对象。`SourceRecord`
的外部源/内嵌源与此载荷存储选择互相独立。严格 decoder 拒绝旧 schema、未知
tag 与超限引用，不隐式迁移或解析外载荷。

当前源码的预算边界如下；父任务核验的默认回归与尚待验证的专项范围见实施状态：

| 层次 | 上限或默认值 | 计数与含义 |
| --- | --- | --- |
| Inline 载荷 | 32 MiB | 包内作者态字节 |
| External 对象 | 4 GiB | 单对象逻辑字节，引用本身不授权读取全部内容 |
| 单包 / 工作区编码快照 | 64 MiB / 512 MiB | 编码长度；与外载荷物化预算分开 |
| Cook 物化 | 默认 512 MiB，显式正数最多 4 GiB | 所选 roots 与 hard 闭包；inline 逐资产计，external 按 hash 计一次且长度必须一致 |
| 重导入物化 | 默认 512 MiB，显式正数最多 4 GiB | 旧输入按 hash+length 去重；回调输出另有同额聚合预算，两者不是共享总额 |

`editable_storage.rs` 提供工作区所属的 `.prism-editable-payloads` CAS、
`.prism-editable-history` pin 目录及 `.prism-editable-payloads.lock` 租约文件；
扫描和 mutation 路径校验将其保留，不把它们当作内容包。`store_payload(reader,
max_bytes)` 在工作区锁下分块写入不可变对象，返回 `EditablePayloadLease`；
调用方保留该 lease，直到包发布或 durable pin 接管。`snapshot` 返回只读、
可 clone 的 `EditableWorkspaceSnapshot`，最后一个 clone drop 才释放共享租约。
只取出 `EditablePayloadRef` 不会延长保护。save/mutate/reimport 在相同工作区
锁下校验候选包的对象长度与完整 hash，再进入可恢复的多包发布事务；失败候选
可能留下尚未引用的有效 CAS 对象，后续显式 GC 回收，不承诺 CAS 字节随事务回滚。

Cook 从带租约的 workspace snapshot 解析所选载荷；聚合 admission 完成后才读
外载荷，读取复核普通文件、已打开长度、实际长度和内容 hash。同 hash 的外载荷
共用 `Arc<[u8]>`，计划完成后 job 持有冻结字节，执行不再访问源文件或工作区。
普通 `BTreeMap` 形式的 `from_snapshot` 没有 resolver，若选中 External 则拒绝。
预算只计冻结载荷，不覆盖元数据、解析临时缓冲、cooker heap 或输出总峰值；
4 GiB 是协议/配置限额，不是任意平台可成功分配的保证，也不是流式 Cook SDK。

当前已有 core 语义 diff、只读 `editable-diff` CLI 和稳定 ID 三方合并；二进制
包不要求逐行文本合并。`semantic_eq` 对涉及 External 的比较使用 hash+length，
不读 CAS；Inline↔External 同内容时 diff 非空，仅标记 editor/import 影响。
保存用的完整包 hash 包含存储标签，因而会变；Cook key 哈希物化内容而不含
存储标签，其他输入不变时保持 key 和 DDC 复用。源、预览及 editor-only 信息
同样不进入 Cook key；外部 hard artifact 变化仍由 DAG key 传播，空本地 diff
不能证明不重建。merge 将 `&EditablePayload` 作为完整冲突证据，预算使用
精确 `encoded_len()`；存储迁移与并发内容修改仍须显式解决冲突，不猜测载荷格式。
确定性文本旁视图、编辑器冲突 UI 与远程载荷协作仍是后续目标。

### 5.3 IR 设计原则

- Importer 只负责将外部格式转换为规范 IR，不直接生成所有平台制品。
- IR 保留效果相关的高精度信息，量化和有损压缩由后续 Baker 决定。
- IR Schema 独立版本化，并提供显式迁移器。
- IR 不泄露第三方 SDK 内存布局或生命周期。
- 常见资产使用共享 IR；特殊资产允许注册专用 IR，但必须可序列化、可哈希、可验证。

---

## 6. Processor SDK

当前实现边界（2026-10-21）：`processor.rs::Processor` 已交付进程内
`descriptor/analyze/execute`、命名动态依赖记录、冻结输入/资源/输出契约、
协作取消和私有 `ArtifactWriter`，由 `prepare_process` 生成 DAG 节点及匹配
`ArtifactSpec`。底层另有 `StreamingProcessor::execute` 和有界输入物化的
buffered Processor。SDK 的命名输入来自 caller 的显式 `InputCatalog`；它不
解析任意源格式、不执行 OS 隔离，也不抢占第三方 CPU 工作。下列设计中
隔离/远程 Worker、完整插件注册/准入和多格式生产链仍为目标；已交付接口、
限制及测试证据见本文最新实施状态。

### 6.1 统一处理器，而非五套相互割裂接口

Importer、Baker、Compiler、Validator、Packager 在执行层统一为 `Processor`，通过类别与权限区分能力：

```rust
pub trait Processor: Send + Sync {
    fn descriptor(&self) -> &ProcessorDescriptor;

    fn analyze(
        &self,
        ctx: &AnalyzeContext,
        request: &ProcessRequest,
    ) -> Result<ProcessPlan, ProcessError>;

    fn execute(
        &self,
        ctx: &ExecuteContext,
        plan: &ProcessPlan,
        output: &mut ArtifactWriter,
    ) -> Result<ProcessReport, ProcessError>;
}
```

`analyze` 必须无副作用，用于：

- 动态发现显式依赖。
- 选择输出 Artifact 类型。
- 计算规范设置和缓存键材料。
- 声明 CPU、内存、I/O、GPU、外部进程需求。
- 声明是否允许远程执行、是否可缓存、是否可重试。

`execute` 只能读取计划声明的输入和能力；未声明访问被视为可重复性违规。

### 6.2 描述符与能力声明

```rust
pub struct ProcessorDescriptor {
    pub id: ProcessorId,
    pub name: &'static str,
    pub semantic_version: Version,
    pub category: ProcessorCategory,
    pub input_kinds: Vec<ArtifactKindId>,
    pub output_kinds: Vec<ArtifactKindId>,
    pub settings_schema: SchemaId,
    pub deterministic: bool,
    pub remote_capable: bool,
    pub supports_cancellation: bool,
    pub resource_class: ResourceClass,
}
```

任何会影响输出语义的处理器变更都必须提升版本。只修改日志或性能且逐字节输出不变时，可不使缓存失效，但需通过双跑证明。

### 6.3 类型安全的设置和输出

- 设置经 `prism_reflect` 注册，自动生成 Inspector、CLI Schema、默认值、范围和文档。
- 序列化前做 canonicalization：字段排序、浮点规范、路径规范、默认值展开。
- Processor 声明输入/输出 kind，规划期检查连接合法性。
- 禁止以字符串约定隐藏输出；所有 Artifact 都有注册 Kind 和 Schema。

### 6.4 原子 Artifact Writer

```text
begin_output
  → write metadata
  → stream payload/chunks
  → finalize hashes
  → run output validators
  → prepare commit
  → commit transaction
```

- 临时输出与 CAS 位于同文件系统时优先原子 rename。
- 大制品必须支持流式写入，禁止要求整块驻留内存。
- 写入时同步计算哈希，不进行额外全文件扫描。
- 取消和失败自动回滚临时文件。
- 只有完整验证通过的输出才能对其他构建可见。

### 6.5 插件兼容与隔离

插件分三级：

1. **In-process trusted**：Prism 官方、经过审核；最低 IPC 成本。
2. **Worker process**：第三方 SDK、可能崩溃或泄漏；通过版本化 IPC 隔离。
3. **Remote worker**：高成本烘焙或 Build Farm；只接触声明的输入 Blob。

第三方格式解析默认建议 Worker Process，避免恶意/损坏资产破坏编辑器主进程。插件必须声明许可证、工具链指纹、目标架构与可用平台。

### 6.6 Bake Kernel 与两种调度

状态补记（2026-10-21）：`7a8b26eed` 已补齐 BakeService 的 caller-owned stable kernel registry、成功结果的有界 process-local runtime cache、重复请求合并和确定性容量驱逐；`06da84996` 把经过 DAG 校验的 `DirtySet` 后继闭包接入 BuildExecutor，`19f3980c7` 补齐 `BakeService::submit_dirty` 的稳定选择与有界提交。新增 `BakeEcsPlugin` 交付实体生命周期驱动的有限队列和非阻塞结果消费，并已有 opt-in Bake→Image 消费切片；通用材质/场景消费者、真实 GPU 采样、编辑器预览、远程调度和大规模性能基准仍需独立验收。

算法与调度分离，是“源资产烘焙”与“场景派生烘焙”收敛为一条线的关键：

- **Bake Kernel**：`prism_bake_*` crate，纯算法核心——无 I/O、无调度、无全局状态；输入为 IR/结构化参数，输出为字节或结构化产物。必须存在 CPU 金标准，GPU 实现（若有）与之逐元素对拍（范式见 `pkg/prism_micromap_gpu/tests/gpu_parity.rs`）。
- **离线调度**：进程内 SDK 已通过 `analyze` 记录命名输入与键材料、选择输出 kind/schema，并经 `ArtifactWriter` 流式写入私有候选，再由执行器验证与提交。buffered 适配和低层 `StreamingProcessor::execute` 同样保留；隔离/远程 Worker 和通用格式 Cook 仍须实现。
- **进程内调度**：目标形态是编辑器/运行时的 `BakeService`（由 `prism_tasks` 承载）以 dirty-set 驱动同一个 Kernel，产物进本地 runtime cache，不写 CAS/DDC（见 `prism_asset_design_zh.md` §13.2）。当前仓库已交付 `prism_asset_build_core::BakeService` 的独立本地切片：它以有界 `prism_tasks::TaskPool` 执行 caller-supplied Kernel，最多使用 64 个 worker，提供有界 in-flight、确定性 request key、协作取消、panic/error 隔离、RAII 配额释放、owned result descriptor、caller-owned kernel registry、有界 runtime cache、重复请求合并和确定性驱逐；`BakeService::submit_dirty` 现在以同一稳定拓扑顺序选择 dirty 请求并保持有界提交，`BuildExecutor` 另提供面向 OfflineShipped 图的 DirtySet 增量入口，强制重算受影响节点并复用未受影响缓存。Bake 已有 ECS 结果消费和 opt-in Image 消费切片；通用材质/场景消费者、编辑器预览、远程调度和外部发布仍待验收。

禁止在 Kernel 之外复制算法：任何“编辑器专用”或“运行时专用”的第二实现，都属于 §2.5 所禁止的行为不一致链，也是 `docs/prism_derived_data_contract_zh.md` 中 `OfflineShipped` 与 `RuntimeDerived` 必须指出同一内核的原因。

---

## 7. Recipe、Profile 与策略组合

### 7.1 Recipe 是“要什么”

Recipe 声明构建目标和所需输出，不硬编码执行顺序：

```text
EditorPreview   快、可降质、强调反馈速度
Development     接近运行时，保留诊断和调试元数据
Test            固定输入、严格验证、便于自动化
Shipping        最高质量门禁、裁剪编辑数据、签名
DedicatedServer 无渲染/音频内容，仅保留逻辑、碰撞、导航
Patch           相对于指定 Base Manifest 生成增量
DLC             独立内容闭包与挂载边界
```

项目可组合标准 Recipe，而不是复制整份配置。

### 7.2 Profile 是“按什么约束做”

```text
EffectiveProfile =
    Engine Baseline
  + Project Defaults
  + Platform Capabilities
  + Device/Quality Tier
  + Build Configuration
  + Asset Group Override
  + Asset Override
```

合并必须具有固定优先级和字段语义：标量覆盖、集合并/替换必须在 Schema 中声明；最终 Profile 规范化后计算 `ProfileHash`。

Profile 至少包含：

- GPU/CPU/内存/存储能力。
- 纹理格式与质量策略。
- Mesh/LOD/虚拟几何策略。
- Shader Feature 与 Variant 策略。
- 动画和音频压缩误差。
- 流送页尺寸、首驻留层级和预取策略。
- 包分组、压缩、加密、签名策略。
- 验证规则与严重级别。

### 7.3 能力选择，不散落平台名字

处理器根据能力选择实现，例如 `supports_bc7`、`supports_astc_hdr`、`supports_gpu_gdeflate`，而非直接判断 `Windows`/`iOS`。平台适配层负责产生能力集合。这使新设备档位和兼容层无需修改所有处理器。

---

## 8. Artifact DAG 与失效模型

### 8.1 两张图

系统维护两张相关但不同的图：

- **Asset Graph**：逻辑资产之间的硬/软/编辑器依赖。
- **Build Graph**：具体构建请求展开后的 Processor Node 与 Artifact 边。

Asset Graph 长期存储在 Registry；Build Graph 按 Recipe/Profile/目标 Manifest 规划，可以持久化为调试快照。

### 8.2 节点状态机

```text
Unknown → Planned → WaitingInputs → Ready → Running
                                ├→ CacheHit ───────────┐
                                ├→ Succeeded ──────────┤
                                ├→ Failed              ├→ Committed
                                └→ Cancelled            └→ Superseded
```

`Succeeded` 表示节点得到有效临时输出；只有所属事务提交后才成为 `Committed`。编辑器产生新修改时，旧构建可以进入 `Superseded`，其结果不得覆盖更新版本。

### 8.3 精确失效

失效由键变化驱动：

- 源内容变化：失效读取该源的后继节点。
- 设置字段变化：只失效声明依赖该字段的节点；初版可退化为整个设置 Blob。
- 处理器版本变化：失效该处理器输出及后继。
- Profile 变化：只失效读取变化能力/策略的节点。
- 依赖 Artifact 变化：沿 Build Graph 后继传播。

通过记录节点读取的配置字段，实现字段级依赖可显著减少大型项目重建范围；该能力应作为 M3 优化，而不是 M0 前置复杂度。

### 8.4 循环与动态依赖

- Build Graph 必须无环，规划期输出最短可解释环路径。
- 逻辑软引用可成环，但不能进入强构建依赖闭包。
- 动态依赖只能在 `analyze` 阶段发现；`execute` 不得新增未声明输入。
- 分析结果本身可缓存，其键由源目录/元数据输入决定。

### 8.5 构建去重

相同 `ArtifactKey` 的并发请求合并为一个 Shared Job：

- 多个调用者独立持有订阅和取消令牌。
- 单个调用者取消不终止仍被其他请求需要的作业。
- 最后一个订阅者取消后，调度器才尝试取消 Processor。
- 完成结果通过 CAS 广播复用，避免重复压缩、Shader 编译和网格处理。

---

## 9. 调度、并发与资源治理

### 9.1 调度目标

构建系统追求的是总吞吐、交互延迟和稳定资源占用之间的平衡，不是简单“线程全部跑满”。调度基于 `prism_tasks`，增加内容构建所需的资源令牌：

```text
CPU threads
Peak memory
Disk read/write bandwidth
Network bandwidth
External process slots
GPU compute/VRAM budget
License-limited tool seats
```

### 9.2 优先级

```text
Interactive   编辑器当前选中资产和视口预览
HotReload     当前关卡受影响资产
Foreground    用户显式 Build/Cook
Background    索引、缩略图和预热
CI            批量吞吐优先
Maintenance   CAS GC、校验和压缩整理
```

采用优先级老化避免后台任务永久饥饿；已运行的大内存节点一般不抢占，只在安全取消点让出。

### 9.3 内存感知调度

Processor 在分析期提供 `estimated_peak_memory`。调度器只有在预算允许时启动；实际超过声明时记录违规并动态限流。大型贴图、几何和视频必须使用流式/分块算法，避免多个节点同时形成内存峰值。

建议保证：

- 构建服务默认峰值不超过配置内存的 70%。
- 交互编辑时保留系统和编辑器安全余量。
- OOM 风险前主动暂停可暂停节点，而不是让 OS 杀死进程。
- 节点峰值估算和实际值进入历史模型，后续规划使用滑动分位数修正。

### 9.4 外部进程与远程 Worker

- Worker 使用租约；心跳超时后节点回到可重试状态。
- 输出在 Worker 侧完成哈希，服务端复验元数据和随机抽样/完整哈希。
- 只传输 CAS 中缺失的 Blob，避免重复上传源数据。
- Worker 能力包含 OS、架构、GPU、工具版本和插件集合。
- 非幂等或不可重试处理器禁止远程执行。
- 构建日志按 Node ID 汇聚，保持全局时间线和因果关系。

---

## 10. CAS 与 DDC

### 10.1 职责分离

- **CAS**：按 `ContentHash` 保存不可变 Blob，负责完整性、去重、租约与 GC。
- **DDC**：从 `ArtifactKey` 查询 `ArtifactDescriptor`，决定语义构建结果是否可复用。

```text
ArtifactKey ──DDC──▶ ArtifactDescriptor ──▶ ContentHash ──CAS──▶ bytes
```

仅有 CAS 不能判断处理器语义复用，仅有 DDC 不能保证 Blob 完整性。

### 10.2 分层缓存

```text
L0 Memory metadata cache
L1 Local NVMe CAS/DDC
L2 Team shared cache
L3 CI/Release immutable cache
```

查询优先近端，回填异步进行。远端超时应快速退回本地执行，不阻塞交互。Shipping 制品可提升到不可变发布命名空间，普通开发缓存不得覆盖它。

### 10.3 负缓存与失败缓存

- 可对确定性、输入相关的失败短期缓存，避免损坏资产被每帧热重载重复处理。
- 工具崩溃、网络失败、磁盘满等环境失败不能作为长期负缓存。
- 失败条目包含 Processor 版本、输入键和诊断摘要，任一变化立即失效。

### 10.4 CAS GC

构建制品与编辑态载荷分别管理根和生命周期。`RevisionStore::sweep_unreachable_cas(grace)`
以已提交 journal revision/CURRENT 的 Manifest content hash 为 roots；存在未完成
Prepare 或活跃 build lease 时延期整次 sweep，删除后同步 shard 与 CAS 根目录。

编辑态工作区另有 `retain_snapshot(history, snapshot)` / `retain_payloads(history,
refs)`、`release_payloads(history)` 和 `collect_payloads(grace)`。history 为调用方
持有的非零 `u128`，pin 记录规范排序的 hash/length 集合及校验和，经对象复核、
临时文件同步与原子替换持久化。限额为 65536 条 pin、每条 65536 个引用、
全部 pin 合计 1048576 个引用；应在放弃最后一个 snapshot/writer lease 前保留，
并在历史记录不再需要时显式释放。API 只保存载荷根，不保存完整撤销命令或资产
历史快照，调用方仍负责历史内容。

编辑态 GC 在工作区发布锁内先恢复事务、扫描当前包和 durable history pins，
以其外载荷 hash 为 roots；损坏包/pin、限额或矛盾长度使删除前检查失败。
collector 尝试非阻塞独占 GC 租约，任意活跃 snapshot/writer lease 都使
`deferred_due_to_active_readers=true`，整次 sweep 延期；不在持有工作区锁时
等待 reader。取得独占租约后才对不可达对象按 grace period sweep。两类 CAS
不能相互代用 roots；构建 store 的 `cache prune` 不负责工作区作者态载荷。
这些是本地合作式锁协议；普通路径检查不防恶意并发替换，不保护绕开 API 的
文件读取者，Windows 不承诺 Unix 目录 fsync 的等价持久化。独立 storage
专项 21 项已通过，覆盖租约/pin/GC 和损坏拒绝；数量不并入既有默认回归。完整
编辑器历史接线、远程租约、后台 I/O/配额策略仍未完成。
以下为更完整 GC 调度的目标，不能视为已全部实现：

1. 活跃编辑器 Revision、已发布 Manifest、正在执行事务和用户 Pin 构成根集合。
2. 标记可达 Artifact 与 Blob。
3. 未标记对象经过宽限期后清理。
4. 清理按 I/O 预算后台进行，支持容量上限和 LRU 快速回收。

严禁仅按文件最后访问时间删除，因为已发布但近期未读取的制品仍必须保留。

### 10.5 性能设计

- 小 Blob 聚合存储，减少百万小文件对文件系统的压力。
- 大 Blob 分块并支持范围获取、断点续传和并行校验。
- 元数据索引与载荷分离，常规查询不读取大 Blob。
- 本地索引使用崩溃一致的事务数据库或 append-only log + checkpoint。
- 对压缩后数据再压缩前先估算收益，低收益数据直存以节省 CPU。

---

## 11. 导入体验与源数据治理

### 11.1 标准导入流程

```text
Discover → Detect → Inspect → Propose Settings → Import → Validate
         → Preview → Commit Asset Revision → Schedule Derived Builds
```

导入器先执行轻量 `inspect`，在解析完整载荷前返回尺寸、色彩空间、节点、材质槽、动画片段等摘要，从而让用户确认设置并快速看到风险。

### 11.2 默认正确与渐进复杂度

- 初次导入基于资产语义、项目规则和目标平台给出安全默认值。
- UI 首屏只显示语义选项，如“法线贴图”“角色网格”“电影级”；高级页再显示误差阈值、编码器和页大小。
- 自动推断必须可解释：展示“为何选择 sRGB/BC7/ASTC/流送”。
- 文件名规则只能作为建议，不能静默覆盖明确设置。
- 批量编辑显示将触发的重建范围和预计成本。

### 11.3 重导入

当前 `EditableWorkspace::reimport_with_payload_budget` 在同一工作区锁下恢复、
捕获旧包、物化旧载荷、调用 importer/引用改写器、校验并事务发布。默认
`reimport` 使用 512 MiB；显式预算须为正且不超过 4 GiB。初始所选旧输入先
按 hash+length 去重并完成预算预检，再读取并校验字节；改写过程中新增的输入
也逐项检查后才物化。importer 与引用改写输出仍为 `Vec<u8>`，各次回调返回后
累计到独立的同额输出预算；不限制回调内部预先分配。旧载荷为 External 时
结果继续外置，其他结果大于 32 MiB 时自动写入工作区 CAS，较小结果保持 Inline。
发布前复核全部候选外载荷；校验失败不发布包，I/O 失败仍服从恢复协议，已写
入的未引用对象留待 GC。该预算不提升 SourceProvider 的源读取限额，不代表
完整流式导入或编辑器自动重导入体验。回归入口为 `tests/editable_payload_reimport.rs`，
本轮默认回归中的 CAS 重导入路径已由父任务核验，范围见实施状态。以下为完整重导入体验目标：

- 源未变：零工作。
- 设置变：复用 Source/IR，只重建相关后继。
- 源变：保留 `AssetId`，执行子资产匹配。
- 导入失败：保留最后成功 Revision，错误版本仅作为诊断草稿。
- 用户手工编辑过的 Prism 属性通过明确 Merge Policy 保留；冲突进入可视化解决，不做隐式覆盖。

### 11.4 Source Provider

统一支持工作区文件、Perforce/Git LFS、对象存储和受控远程源。`SourceUri` 必须可重定位，不将本机绝对路径写入 Asset。Source Provider 提供：读取、内容哈希、变更通知、权限/锁定信息和可选版本标识。

---

## 12. 专项资产 Recipe

### 12.1 纹理

```text
Image Source → Decode → Color/Channel IR → Semantic Validation
             → Mip Generation → Channel Packing → Platform Encode
             → Optional VT Tiling → Runtime Texture Header + Pages
```

效果要求：

- 显式语义：Color、Normal、Mask、HDR、UI、Lightmap、Cube、Volume、Virtual Texture。
- 颜色管理记录源 Profile、工作空间与输出变换；禁止靠扩展名猜 Gamma。
- Mip 使用语义感知滤波：法线重归一化、粗糙度能量修正、Alpha Coverage 保持、HDR 防萤火。
- 压缩前生成可视化误差、PSNR/SSIM 或语义指标；法线使用角误差。
- 支持每 Mip/Page 独立校验、哈希和流送优先级。

性能要求：

- 平台格式离线确定：BCn、ASTC、ETC2 或平台专用格式。
- Mip Tail 合并，减少小块 I/O。
- VT 页按局部性重新排列，边界和 gutter 在 Bake 阶段生成。
- 编码器支持 CPU/GPU 后端，但相同后端版本必须满足确定性契约。

### 12.2 静态/蒙皮网格与虚拟几何

```text
Scene Source → Mesh IR → Repair/Validate → Vertex/Index Optimize
             → LOD/Simplify → Meshlet/Cluster → Hierarchy/BVH
             → Quantize → Page Layout → Runtime Mesh/VG Artifacts
```

效果要求：

- 保留硬边、UV seam、材质边界、蒙皮和 Morph 约束。
- LOD 以屏幕空间误差和语义权重驱动，不只按三角形比例。
- 支持手工 LOD、自动 LOD 和混合策略；报告几何/轮廓/蒙皮误差。
- 碰撞、导航、阴影和光追几何是独立输出，可使用不同精度。

性能要求：

- Vertex Cache、Vertex Fetch、Overdraw 优化按渲染路径选择。
- 顶点格式按属性和误差预算量化，避免所有网格固定宽格式。
- Meshlet 约束、BVH 分支度、页大小与 `prism_virtual_geometry_gpu` ABI 对齐。
- 产生低成本 Fallback Mesh，供不支持虚拟几何的平台和加载早期使用。

### 12.3 材质与 Shader

材质 Artifact 保存稳定的材质域、着色模型、参数布局、资源绑定和静态特性，不直接等同于某次临时 GPU Pipeline。

```text
Material Graph → Semantic IR → Optimization → Permutation Reduction
               → WESL Modules → Backend Compilation/Validation
               → Material Record + Shader Artifacts + Pipeline Hints
```

- 静态开关只用于影响资源布局或主要控制流的特性；普通差异走动态参数。
- 构建时统计 Variant 来源、组合数、重复率、编译耗时和运行时命中率。
- Shipping Recipe 根据关卡/内容 Manifest 裁剪不可达 Variant。
- Shader 编译键包含编译器、WESL/naga 版本、能力集、优化级别和 ABI。
- 为 PBR、NPR、Hair、Skin、Eye、Cloth、Water、Terrain、Volume 提供域级验证。

### 12.4 骨骼与动画

```text
Animation Source → Skeleton Mapping → Resample/Cleanup → Root Motion
                 → Segment → Error-bounded Compression → Runtime Clips
                 → Optional Motion Matching Features
```

- Root Motion、面部、手指和远景骨骼使用不同误差策略。
- 压缩器以最终蒙皮空间误差评估，不只比较局部曲线误差。
- 长动画按时间段分块流送，关键同步点不得跨不可用块。
- 骨架重映射和 Retarget 配置是显式 Artifact，便于缓存和审计。
- Motion Matching 特征生成独立成节点，避免修改数据库配置重压缩所有动画。

### 12.5 音频

- 短、延迟敏感音效生成低启动成本 Artifact。
- 长音乐/环境音生成分块流送 Artifact，含 seek table、loop 和预取头。
- 编码前执行响度、真峰值、静音、爆音和声道布局验证。
- 语言与地区资源作为发布维度，不迫使基础包携带全部本地化音频。
- 波形缩略图和编辑器分析数据为 Editor-only Artifact。

### 12.6 Scene、Prefab 与 World Partition

大型世界不得输出一个巨型场景 Blob。Recipe 至少拆分：

- Scene Header 和全局依赖。
- World Partition Cell。
- ECS Archetype/Component Chunk。
- Render Instance/HLOD。
- Navigation、Physics、Audio Zone、Lighting 和 Reflection 数据。
- Runtime Spawn Bundle 与 Editor-only 数据。

Cell 边界构建需要依赖提升规则：跨 Cell 强依赖提升到共享组或转为软引用；防止一个小对象把整张世界图拉入启动闭包。

### 12.7 毛发、布料、地形、体积与电影内容

这些高级资产通过专用 Processor/Artifact Kind 接入，但复用统一 DAG、DDC、Profile、验证和发布机制：

- 毛发：Guide/Strand/Card/LOD、插值、Cluster、流送块。
- 布料：高模到模拟网格映射、约束、碰撞代理、平台 Solver Profile。
- 地形：高度/材质/植被页、Clipmap、HLOD、物理与导航数据。
- 体积：稀疏体素砖、压缩、mip、光照缓存和流送目录。
- 电影：高码率序列、代理、镜头依赖、预缓存和可选独立内容包。

### 12.8 派生场景数据（GI / 导航 / SDF / HLOD / PCG / 地形）

场景与世界派生的数据不是“资产导入”的附属，而是同一 Artifact DAG 上的一等 Recipe。它们此前分散在 `prism_world_system_design_zh.md`、`prism_scene_design_zh.md`、`prism_terrain_world_design_zh.md`、`prism_gi_lumen_design_zh.md` 中各自定义为“烘焙期”，本节给出统一归属：

| 派生数据 | 键材料（除源内容外） | DerivationClass | 说明 |
|---|---|---|---|
| 烘焙 GI / 光照缓存 | scene 内容 + 种子 + 光照规则 + schema | `OfflineShipped` | GI 主路径为实时无烘焙；此项为可选离线缓存 |
| 导航网格 | scene 内容 + 代理半径/高度 + 区域代价 + schema | `OfflineShipped`（按流送分块） | 运行时破坏/编辑触发的局部重烘为 `RuntimeDerived` |
| 全局/局部 SDF | scene 内容 + 体素尺寸 + 带宽 + schema | `OfflineShipped` | 运行时动态物体的场更新为 `RuntimeDerived` |
| HLOD 代理 | scene 内容 + 成簇规则 + 种子 + 屏幕误差 | `OfflineShipped` | 编辑器预览代理为 `OfflineEditorOnly` |
| PCG 散布 proxy 列 | scene 内容 + 节点图 + 种子 + 规则版本 | `OfflineShipped` | 运行时局部重算为 `RuntimeDerived` |
| 地形侵蚀 / 远景底图 / RVT 烘底 | 高度/掩码 + 迭代参数 + 种子 + schema | `OfflineShipped` | 编辑器局部编辑与破坏触发的重烘为 `RuntimeDerived` |

硬约束：

- 每一项必须在 `docs/prism_derived_data_contract_zh.md` 填写完整五元组，并声明确定性等级（Byte Reproducible / Deterministic-not-byte / Best-effort）。
- 同一内核两种调度（§2.7、§6.6）：`OfflineShipped` 项与其对应的 `RuntimeDerived` 重烘必须调用同一 Bake Kernel，且在同一输入上产出一致；声明为 Deterministic-not-byte 者，差异必须显式列出并落在声明的容差内。
- 成簇/散布/侵蚀等所用“种子”必须是内容派生种子（§18.1），禁止时间戳、未排序并行序或机器状态进入键材料。
- `OfflineShipped` 的场景派生节点与资产节点共用同一失效传播（§8.3）、同一 DDC（§10）与同一事务提交（§17.1）；不得为“场景烘焙”另建一条绕过事务的写入路径。

---

## 13. 验证、预算与效果回归

### 13.1 结构化诊断

```rust
pub struct Diagnostic {
    pub code: DiagnosticCode,
    pub severity: Severity,
    pub message: LocalizedMessage,
    pub asset: Option<AssetId>,
    pub sub_asset: Option<SubAssetId>,
    pub source_span: Option<SourceSpan>,
    pub processor: Option<ProcessorId>,
    pub help: Option<FixSuggestion>,
    pub attachments: Vec<DiagnosticAttachment>,
}
```

稳定错误码用于 CI 规则、文档链接、忽略清单和趋势统计；用户可从诊断直接定位源节点、材质槽、纹理通道或动画区间。

### 13.2 三类门禁

1. **正确性**：损坏、缺依赖、Schema 不兼容、循环、NaN/Inf、越界等。
2. **效果质量**：LOD/压缩误差、颜色偏差、法线角误差、动画蒙皮误差、音频失真等。
3. **性能预算**：CPU/GPU 内存、I/O、解压、Draw/Dispatch、Variant、页数、启动闭包大小等。

严重度随 Recipe 改变：Preview 可允许部分 Warning；Shipping 对关键错误和预算回归直接失败。

### 13.3 预算采用层级聚合

预算不仅针对单资产，还针对：

```text
Asset → Prefab → Streaming Cell → Level → Game Mode → Platform Build
```

单个纹理不过限不代表整个关卡不过限。Build 报告必须支持按类型、标签、Owner、目录、关卡和包分组聚合，并展示最大的增量贡献者。

### 13.4 Golden 与感知回归

- 关键资产保存 Golden 渲染/几何/动画/音频指标。
- 纹理和渲染图执行容差感知 Diff，不只做二进制比较。
- Mesh 比较包围盒、轮廓、Hausdorff/屏幕误差、材质边界和蒙皮结果。
- Shader/材质用固定场景与视角做跨后端图像回归。
- 性能基线采用有方差带的统计门槛，避免机器噪声导致随机红灯。

### 13.5 自动修复的边界

安全、无歧义的修复可一键执行，如法线重归一化、非法名称替换建议；会改变视觉或拓扑的修复必须预览并由用户确认。所有修复作为设置变化或独立 Processor，保证可重放，不允许直接隐式改写源文件。

---

## 14. Cook、Chunk、Package 与 Publish

### 14.1 Cook

Cook 从明确入口集合计算可达闭包，生成目标 Profile 的 Runtime Artifact：

```text
Entry Assets + Recipe + Effective Profile + Build Version
    → reachable asset closure
    → platform artifacts
    → validation
    → runtime manifest
```

编辑器数据、未引用内容和不可用 Feature 在此裁剪。动态加载内容必须通过 Label、Addressable Group 或显式目录列入，不能依赖“碰巧在某目录”。

### 14.2 Chunk 规划

Chunk 不是任意定长切片；它同时服务 I/O、压缩、流送和 Patch：

- 首帧必需数据放入高优先级启动 Chunk。
- 经常共同加载的制品按访问相关性共置。
- 高频变化内容与稳定内容分离，降低 Patch 放大。
- 已压缩纹理/音频避免与高可压缩数据混装。
- VT/VG/音频按天然页/段作为可独立读取单元。
- Chunk 边界满足对齐、Direct I/O、GPU 解压和加密块要求。

规划器输入静态依赖、运行时遥测和项目约束；输出规划理由及预计读放大，不做不可解释的黑盒布局。

### 14.3 容器布局

> **当前实现边界**：以下布局是目标协议的扩展形态。当前实现同时产出并消费 v1 raw/Deflate 与 v2 独立 Chunk Table 容器；v2 已实现 Chunk Table、entry 的 `chunk_id`/`raw_offset`、每 Chunk Raw/Deflate/BlockDeflate、BlockDeflate 的独立 block header/index 与命中 block range 读取、Chunk hash、严格目录/表/范围/哈希/对齐/零填充验证，以及构建选项 `PackageOptions::chunk_codec` 的实际接线。它还不是完整冻结的发行 wire contract：Dependency/Streaming 完整元数据、加密、签名信任根、Merkle/anti-rollback、实际 VT/VG 页/texture 生产接线、直通 I/O 和远程发布仍未实现；resident→原设备/队列 RHI fixed buffer 窄桥的源码与六项真实 GPU 通过证据见实施状态。

```text
Container Header
  magic / format version / platform / build id / flags
Signed Manifest Reference
Asset Directory
  AssetId + SubAssetId → Artifact/Chunk ranges
Chunk Table
  id / offset / compressed size / raw size / codec / hash / alignment
Dependency/Streaming Tables
Payload Chunks
Signature / Merkle root
```

要求：

- 元数据可先读，载荷支持 range read。
- Chunk 独立校验、解压和重试。
- ToC 防篡改，偏移/长度严格界限校验。
- 支持 CPU 解压与 `prism_gdeflate_gpu` 等 GPU 路径。
- 格式支持向后兼容窗口；不兼容时明确拒绝挂载。

### 14.4 分组

标准分组可包含 Boot、Core、Startup、Level、Character、Cinematic、Audio、Localization、Optional、DLC。分组由运行时可达性、安装优先级、更新频率和产品策略驱动，目录和标签仅是输入之一。

### 14.5 Patch 与 DLC

```text
Patch = New Manifest
      + Added Chunks
      + Changed Chunks
      + Tombstones
      + Redirects
```

- 以指定 Base Manifest 为基准，不以开发目录当前状态猜测。
- 相同 ContentHash 的 Chunk 不重发。
- 输出下载大小、安装后增长、重压缩放大和回滚信息。
- DLC 有独立闭包、授权元数据和挂载点，不允许隐式依赖未声明 DLC。
- Base → DLC → Patch → Hotfix 按优先级叠挂；冲突在构建期报告。

### 14.6 发布与供应链

发布阶段执行：Manifest 签名、容器签名/哈希、SBOM/第三方许可证清单、Build Provenance、符号和调试内容分离、CDN 上传、可用性探测和分阶段发布。私钥不进入普通 Processor；签名通过隔离服务或平台安全存储完成。

---

## 15. 运行时交付契约

### 15.1 Runtime Manifest

> **当前实现边界**：当前 Runtime Manifest v3 已是稳定身份到容器名、优先级、容器内 GUID、容器内容身份（长度、BLAKE3 hash、稳定 generation token）和 route 元数据的路由索引，并在运行时拒绝同名换包；v2 可只读解码为默认元数据。运行时已有本地 `RuntimeInstallPolicy`，在 staged overlay 发布前约束 capability、初始驻留、streaming 等级和已实现 codec；项目级策略编排、加密与运行时密码学信任根仍未完成；Raw/Deflate/BlockDeflate 已实现；当前 BLAKE3 摘要也不等同于认证签名。

Manifest 至少回答：

- `AssetId + SubAssetId` 映射到哪个 Artifact。
- 需要哪些硬依赖和可选依赖。
- 初始驻留 Chunk 与可流送层级。
- Artifact Schema、压缩、对齐和完整性信息。
- 所属容器、安装组、语言、DLC 和能力条件。

Manifest 不包含编辑器导入设置和源路径。

### 15.2 首帧与渐进质量

Build 为每类资产生成最小可用表示和增量增强层：

```text
Texture: mip tail → higher mips
Mesh: fallback/low LOD → high LOD/VG pages
Scene: critical cell → nearby/background cells
Audio: prefetch head → stream segments
Animation: header + first segment → later segments
Shader: boot set → deferred variants
```

`prism_asset` 只等待 `Immediate` 闭包即可进入可玩状态，其余由预算驱动流入。构建期验证最小闭包是否自洽，避免运行时才发现缺少低 LOD 或基础材质。

### 15.3 热重载握手

编辑器修改触发增量 Build，成功后发布新开发 Manifest Revision：

1. Build 在后台生成并验证全部受影响 Artifact。
2. `prism_asset` 预取新 Artifact 的最小闭包。
3. 在安全帧边界原子切换 Revision。
4. GPU/音频资源完成 fence 后回收旧版本。
5. 失败则保留旧 Revision，编辑器展示诊断。

不允许运行时观察到新材质配旧参数布局、或新场景配缺失依赖的混合状态。

---

## 16. 编辑器与 CLI 易用性

### 16.1 资产浏览器

支持按类型、标签、Owner、状态、平台、质量风险、内存、包归属、DDC 状态和最近修改筛选；提供依赖/反向依赖、构建制品、发布去向和历史 Revision 查询。

### 16.2 Import Inspector

- 基础/高级两级设置。
- PC/主机/移动等平台效果和成本并排预览。
- 设置变更前显示失效节点、预计耗时、缓存命中和包体变化。
- 提供 Before/After、Mip/LOD/压缩误差、骨骼权重和通道检查视图。
- 多选批改通过规则层覆盖，避免把重复配置写入每个资产。

### 16.3 Build Monitor

展示 DAG 总进度和关键路径，而非简单节点计数：

- 当前阶段、关键路径剩余估计和各资源池占用。
- Cache Hit/Miss 及 Miss 原因。
- 正在运行/排队/阻塞节点。
- 单节点 CPU、内存、I/O、输出大小与日志。
- 取消、重试、降低优先级、定位资产。
- “为什么重建”因果链。

### 16.4 CLI

```text
prism asset scan
prism asset import [--changed] [--dry-run]
prism asset build --recipe editor-preview
prism asset cook --platform <id> --profile <name>
prism asset validate --baseline <manifest>
prism asset package --manifest <id>
prism asset patch --base <id> --target <id>
prism asset inspect <asset-id|path|artifact-key>
prism asset graph <asset-id> [--why] [--reverse]
prism asset diff <revision-a> <revision-b>
prism asset cache status|verify|prune
prism asset doctor
```

当前可复核的本地 PNG 发行命令是：

```text
prism_asset_build_cli build --source <png> --logical-path <project-relative-path> --asset-id <u128> --store <store>
prism_asset_build_cli package --store <store> --output <runtime-package-dir> --asset-id <u128> --logical-path <project-relative-path>
prism_asset_build_cli validate --store <store> --package <runtime-package-dir> --asset-id <u128> --logical-path <project-relative-path>
prism_asset_build_cli patch --store <store> --base-revision <u64> --base-package <runtime-package-dir> --base-mapping <mapping-file> --mapping <mapping-file> --output <patch-dir>
```

`package` 从当前已提交 Revision 读取 Manifest/CAS，先运行 `ArtifactQualityGate`，再调用 `package_runtime` 写出 canonical `manifest.bin`、`publication.bin` 和 raw container；`validate` 重新计算同一 package 并逐字节校验发行目录。核心库和 CLI 已提供 `ReleaseSigner`/`ReleaseVerifier`：`package --signing-key-file` 写出 `release.sig`，`validate --verification-key-file` 对 signed package 强制验签；也可使用 `validate --trust-policy-file <persisted-policy>` 打开 canonical `ReleaseTrustStore`，按持久化信任策略验证签名并执行最低 revision/撤销 key 门禁。两个验证参数互斥；key file 仍是 caller-owned 原始 32 字节材料，不等于密钥托管或完整信任根服务。旧参数仍覆盖当前 PNG 纵切片的 source/image 映射（`source AssetId = image AssetId - 1`）；严格 `version=1` mapping 可显式列出每个 Manifest AssetId 的 GUID、容器和优先级，并由 `package`/`validate` 共用同一解析/覆盖校验。该命令组仍不代表通用 Cook、平台 Profile、压缩/加密或完整签名发行链。
`patch` 读取 base Revision 的已提交 Build Manifest、已发布 base package、base mapping 和 target mapping，调用与库侧相同的 `package_runtime_patch`，写出 `descriptor.bin`、`patch_manifest.bin`、`target_manifest.bin` 和仅包含新增/变更/mapping 变化 payload 的 `containers/`；增量 manifest 可携带无 payload 的依赖上下文 route，以保证目标依赖元数据可完整验证。输出目录采用不可变写入并拒绝不一致的旧文件。该命令组仍不代表通用 Cook、平台 Profile、压缩/加密、签名或运行时自动安装发行链。

当前编辑态快照语义比较命令为：

```text
prism_asset_build_cli [--json] editable-diff --before <before.prism> --after <after.prism> [--max-input-bytes <N>]
```

该命令直接调用 `diff_editable_assets`，只读两个严格解码的普通 `.prism` 文件，
不创建 store/workspace，不解析外部源或读取 External CAS 对象。输入预算默认每文件 8 MiB 且仅可收紧；
集合变化最多 65536 项，转义后输出最多 8 MiB。结果区分 Cook 与 editor/import
影响，按稳定 ID 报告子资产增删改及依赖/引用变化；设置、载荷、源内嵌字节和
预览只显示长度与 BLAKE3，不输出原始内容；载荷另报告 `storage=inline|external`，
长度为逻辑字节数，输入预算计编码包大小。storage-only 变化为非空 editor/import
差异，不改变同内容的 Cook key；摘要不证明外载荷对象可用。已提供文本输出及 JSONL 的
started/succeeded/failed 协议；它与查询已提交构建 Revision 的 `diff`
属于不同输入边界，空的本地快照 diff 不证明外部依赖 artifact 未变化。

CLI 已提供人类文本和 JSONL v1 命令/执行事件；CI 应依赖结构化结果与错误码，不解析诊断字符串。可用 `--event-log PATH` 持久记录并用 `replay-events --log PATH [--after-sequence N]` 原序号重放；它不是执行续跑，日志终态也不能替代事务 reconcile。`--dry-run` 给出预计重建范围、DDC 命中、输出大小和门禁风险仍是目标要求，不因事件流实现而宣称全部交付。

### 16.5 可解释性

每个 Artifact 可追溯到：源版本、Asset Revision、设置、Profile、Processor/工具链版本、输入 Artifact 和 Build Request。用户应能回答：

- 为什么它被重建？
- 为什么它这么大？
- 为什么它在这个包中？
- 为什么选择这个压缩格式？
- 哪个资产把它带入依赖闭包？
- 这个结果由哪台 Worker、哪个工具版本产生？

---

## 17. 事务、一致性与崩溃恢复

### 17.1 两阶段提交

> **当前实现边界**：这里描述的是目标两阶段提交与恢复协议。当前已有本地带 `TransactionId` 的 append-only journal、Prepare/Commit/Abort marker、Build-only 与 RuntimePackage 发布边界、publication descriptor/hash 绑定、启动恢复扫描、孤儿输出清理、状态查询、按 transaction id 的显式 reconcile 和 Revision 通知重放；历史回归覆盖“CURRENT 已替换但 commit marker 丢失”和 journal 尾帧截断恢复，另有带 grace period 的本地 CAS 可达性 GC。`fs4` 提供 Unix/Windows 本地排他锁实现，且已有真实本机子进程竞争及杀进程释放锁测试；这不是 Windows 原生验证或跨机器闭环。CAS blob 不随事务即时回滚。
>
> `CURRENT` 替换后目录同步失败可能已使候选可见，返回 `PublishError::UnknownCommit { .. }`，observer 报告 `CommitUncertain`，不能称作失败回滚。`transaction_state` 只观察可读 journal，即使报告 Committed 也不是持久性屏障；须经按 TransactionId 的 `reconcile_transaction` 或明确的重新打开恢复流程补齐同步。未决事务越过与 Abort 目录 resync 两项修复的权威 durability 日志记录 13 项通过、0 失败（含 preopened writer 6 场景、Abort parent resync 3 场景）。此前联合命令因 editor Git 子进程遭 sandbox 拒绝退出 101；其余已执行 suites 通过但不构成联合全量通过。随后 core/CLI/container 与 editor 分批通过，editor Git 专项 12/12、editor 全包 exit 0（含 uncertainty 协议与真实 CLI 流程）；corruption fixture 边界、journal 短读及 phase 诊断均已进入最新验证批次。完整磁盘故障矩阵、跨机器协调、网络文件系统一致性、远程幂等重试协议和事务级持久化 registry 仍未完成；Windows 不承诺 Unix 等价的目录 fsync。

```text
Prepare
  build artifacts → validate → prepare registry delta → prepare manifest
Commit
  commit CAS blobs → commit descriptors → append registry revision
  → atomically publish manifest pointer → emit BuildCommitted
```

事务日志为 append-only，带校验和与提交标记。启动恢复时：

- 无提交标记的 Prepare 事务回滚。
- Artifact Blob 可留为不可达对象，交由 GC。
- 已提交但前端未收到事件的事务可重放通知。
- Registry Revision 与 Manifest 指针不能指向缺失 Blob。

### 17.2 乐观并发

构建请求捕获输入 Revision。提交前若资产被再次修改，则旧构建标记 `Superseded`，不得覆盖新 Revision；其 Artifact 仍可进入 CAS，若新构建键相同可立即复用。

### 17.3 幂等与重试

同一个 Node Plan 重跑必须得到同一输出或明确的 Non-deterministic 错误。外部副作用（上传、签名、商店发布）放在 Publish 阶段，通过幂等请求键和审计日志管理，不作为普通可重试 Processor。

---

## 18. 确定性、可复现与审计

### 18.1 确定性纪律

- 使用稳定哈希和稳定排序。
- Map/Set 序列化前按规范键排序。
- 规范化 NaN、`-0`、浮点精度和舍入模式。
- 随机算法使用由输入键派生的显式种子。
- 时间、机器名、绝对路径、线程调度不得进入输出。
- 并行归约必须采用确定顺序或可证明等价算法。
- 外部工具版本、参数和运行环境进入工具链指纹。

### 18.2 Provenance

每次发布保存：源码/内容修订、Recipe、ProfileHash、引擎版本、插件版本、工具链、输入 Manifest、Worker 能力、Artifact/Chunk 哈希、验证报告和签名信息。Provenance 与大型调试数据分离，但发布索引必须能定位它。

### 18.3 复现级别

1. **Semantic reproducible**：运行时语义一致，字节可不同；仅用于明确标注的非发布工具。
2. **Byte reproducible**：Artifact 逐字节一致；普通缓存和 Shipping 的默认要求。
3. **Cross-host reproducible**：不同合规主机一致；官方发布门槛。

不满足 Byte Reproducible 的 Processor 不得进入共享发布 DDC，除非它的输出在后续确定性规范化节点被完全消除差异。

---

## 19. 安全与不可信输入

- 源文件、插件输出、远程缓存、容器和网络响应全部视为不可信。
- 解析前检查长度、偏移、数量、递归深度和整数溢出。
- 解压前检查声明尺寸与全局/节点内存上限，防止解压炸弹。
- Worker 默认最小权限、隔离临时目录、禁止访问未声明工作区内容。
- 远程 CAS 使用传输认证、内容哈希复验和命名空间授权。
- Container/Manifest 采用签名和防回滚版本策略。
- Secret 不进入日志、Artifact、缓存键或 Worker 环境快照。
- Processor 插件启用前验证来源、签名、ABI、许可证和允许能力。
- Fuzz 常驻覆盖源解析器、IR/Artifact 反序列化、ToC、Patch 和解压入口。

---

## 20. 可观测性与成本模型

### 20.1 Trace

统一关联 ID：`BuildRequestId → GraphId → NodeId → ArtifactKey → BlobHash`。每个节点产生规划、排队、缓存查询、输入下载、执行、输出上传、验证和提交 Span，可跨本地与远程 Worker 拼接。

### 20.2 指标

- 图规划时间、关键路径、并行效率。
- 各 Processor p50/p95/p99 时延、失败率、重试率。
- CPU 时间、峰值内存、磁盘/网络字节、GPU 时间。
- DDC 各层命中率、命中延迟、回填量、错误率。
- 每种 Artifact 大小、压缩比、去重率、Patch 放大。
- 每资产“变更到可预览”和“变更到运行时生效”延迟。
- 发布闭包大小、首帧闭包大小、运行时读放大和页局部性预测。

### 20.3 成本归因

Artifact 与包体成本可归因到 Asset、关卡、团队 Owner、功能和变更列表。共享 Artifact 按“唯一成本”和“摊销成本”分别展示，避免多个团队重复背锅或无人承担共享内容成本。

---

## 21. 性能目标（尚非已验证门槛）

以下是第一阶段待测工程目标，不是当前性能承诺或 CI 阻断条件。只有提交可复现 benchmark、固定数据集、硬件/OS/编译配置、预热与采样方法、统计分位和方差带后，才可将对应切片升级为门槛；最终按工作站、构建机和平台基线分别校准：

| 维度 | 指标 | 初始目标 |
|---|---|---:|
| Registry | 百万资产按 ID 查询 p99 | < 100 µs（含本地索引访问） |
| 规划 | 10 万节点增量图规划 | < 2 s |
| 交互导入 | 普通纹理变更到 Preview 可见 | p95 < 500 ms（缓存热） |
| 热重载 | 小资产变更到运行时 Revision 切换 | p95 < 1 s |
| DDC | 团队日常构建命中率 | > 90% |
| DDC | 本地命中元数据查询 p95 | < 2 ms |
| 调度 | 可运行节点调度开销 | < 20 µs/节点均值 |
| 内存 | 构建服务峰值 | 配置预算内，默认物理内存 70% 以下 |
| CAS | 大 Blob 本地读 | 接近顺序磁盘带宽的 85% 以上 |
| Cook | 单资产修改 | 仅重建精确后继闭包 |
| Package | 运行时有效读放大 | < 1.1× 目标内容字节 |
| Patch | 未改大型内容重发 | 0 字节 |
| 运行时 | Build 产物引入主线程流送开销 | < 0.5 ms/frame |
| 确定性 | Shipping 双跑字节一致率 | 100% |

目标数据集候选包括：十万小资产、8K/16K 纹理、电影级角色、开放世界 Cell、百万 Shader 请求、长音频和恶意损坏语料。数据集、运行脚本及固定硬件基线尚需落地；建立重复运行方差与趋势告警后，再决定哪些指标可阻断合入。

**当前验收门槛（可执行，而非性能承诺）**：任何新 Processor 必须通过输入声明完整性、确定性双跑、输出 descriptor/CAS hash 复验、失败不发布和重启恢复测试；任何并行 BuildGraph 实现必须证明同一 DAG 在至少两种 worker 执行顺序下产生相同 Manifest/Artifact bytes，并验证并发上限为正且不会因调度器创建无限线程；任何 RuntimePackage 发布必须验证来源 Build Manifest 身份、Container 长度和 BLAKE3 内容绑定。Unix/Windows 本地锁后端必须证明争用时阻塞、guard 释放后恢复，锁获取或持久化 I/O 失败必须中止且不得静默降级为无锁发布；跨机器协调仍需独立协议和验收。

### 21.1 首次全量与增量分别优化

- 全量构建重视吞吐、并行效率和远程执行。
- 增量构建重视规划延迟、精确失效和交互优先级。
- 不允许用全量吞吐优化破坏编辑器交互，例如一次扫描整个 Registry 才处理单张纹理。
- 不允许只优化热缓存；冷缓存和灾难恢复构建必须有明确容量规划。

---

## 22. 易维护性与演进规则

### 22.1 稳定边界

必须明确版本化：

- Processor Protocol/IPC。
- Asset、IR、Artifact Schema。
- Artifact Key 规范。
- Runtime Manifest 与 Container 格式。
- Shader/Material/Geometry Runtime ABI。
- Profile Schema 和 Recipe Schema。

格式版本与引擎版本解耦，支持有限窗口内的旧格式读取和显式迁移；禁止“尝试猜测”未知版本。

### 22.2 Schema 迁移

- 编辑态资产允许链式迁移，并保留备份/预览 Diff。
- DDC Artifact 通常不迁移，旧键自然失效后重建。
- 已发布 Runtime Artifact 在兼容窗口内由运行时读取，或通过重新 Cook 升级。
- 迁移器本身版本化、可测试、可重复运行。

### 22.3 代码组织纪律

- 核心 crate 不依赖具体资产插件。
- Processor 不直接依赖编辑器 UI。
- GUI 不复制构建规则，只消费 Schema、事件和查询 API。
- 运行时协议类型不引用构建服务类型。
- 每个插件拥有最小明确写域、测试夹具和基准。
- 外部工具适配器集中管理，不把命令行拼接散落在节点代码中。

### 22.4 弃用策略

Processor、Schema 或 Profile 字段弃用时，先提供诊断和自动迁移，再经过至少一个兼容窗口移除。构建报告列出仍使用旧版本的资产和插件，避免升级时一次性爆炸。

---

## 23. 测试策略

### 23.1 测试金字塔

- **单元/属性测试**：ID、键规范化、Profile 合并、图算法、Schema。
- **Processor Golden**：固定输入和逐字节/感知输出。
- **契约测试**：第三方 Processor SDK、IPC、取消、资源声明。
- **集成测试**：导入→Build→Cook→Package→Runtime Load 全链。
- **并发模型测试**：作业合并、取消/完成竞态、事务提交与 Revision 冲突。
- **崩溃恢复**：在每个事务步骤注入进程退出和磁盘错误。
- **Fuzz**：解析器、序列化、容器、Patch 和缓存元数据。
- **Soak**：持续编辑、重导、GC、远程 Worker 上下线和网络抖动。
- **跨平台确定性**：不同 OS/架构/Worker 对拍。
- **运行时联测**：最小驻留闭包、热切换、流送和旧资源回收。

### 23.2 故障注入矩阵

至少覆盖：源文件半写、磁盘满、权限变化、远程 404/超时/损坏、Worker 崩溃、插件死锁、缓存元数据存在但 Blob 缺失、签名失败、Manifest 提交前崩溃、提交后通知前崩溃。目标是返回结构化错误、保持最后有效 Revision，且不泄漏租约或临时文件。

### 23.3 Processor 准入门槛

新增 Processor 必须具备：

1. 固定身份、语义版本和 Schema。
2. 最小成功/失败测试资产。
3. 确定性双跑。
4. 不可信输入或上游验证边界。
5. 取消与临时输出清理测试。
6. 峰值内存和吞吐基准。
7. 缓存键变化/不变化契约测试。
8. 诊断错误码和用户修复建议。

---

## 24. API 草案

### 24.1 构建请求

```rust
pub struct BuildRequest {
    pub roots: Vec<AssetSelector>,
    pub recipe: RecipeId,
    pub profile: ProfileId,
    pub expected_revision: Option<BuildRevision>,
    pub priority: BuildPriority,
    pub mode: BuildMode,
}

pub enum BuildMode {
    PlanOnly,
    Build,
    BuildAndPublish,
    VerifyReproducibility,
}
```

### 24.2 事件流

```rust
pub enum BuildEvent {
    GraphPlanned(GraphSummary),
    NodeQueued(NodeId),
    NodeStarted(NodeId),
    CacheHit(NodeId, CacheTier),
    NodeProgress(NodeId, Progress),
    Diagnostic(Diagnostic),
    ArtifactPrepared(NodeId, ArtifactDescriptor),
    NodeCompleted(NodeId, NodeStats),
    TransactionCommitted(BuildRevision),
    BuildFailed(BuildFailure),
    BuildCompleted(BuildSummary),
}
```

事件具有序号，支持断线续读；高频进度允许合并，诊断、状态迁移和提交事件不可丢失。

### 24.3 查询 API

```rust
trait AssetBuildQuery {
    fn explain_rebuild(&self, asset: AssetId, target: BuildTarget) -> RebuildExplanation;
    fn reverse_dependencies(&self, asset: AssetId) -> DependencyPage;
    fn artifacts(&self, asset: AssetId, profile: ProfileId) -> ArtifactSet;
    fn estimate(&self, request: &BuildRequest) -> BuildEstimate;
    fn diff(&self, a: BuildRevision, b: BuildRevision) -> RevisionDiff;
}
```

`estimate` 返回节点数、关键路径估算、Cache Hit、CPU/内存/I/O、输出大小和风险；这是编辑器易用性与 CI 容量规划的共同基础。

---

## 25. 实施路线

### 25.0 当前实现补记（2026-10-16）

本地构建内核已经把“执行 artifact”和“发布 revision”分成两个明确阶段：执行阶段可在下一次副作用边界前取消，失败或取消不会发布部分 manifest；成功路径仍通过原有事务提交。对应的 `prism_asset_build_core` 测试覆盖取消前置、并行执行、确定性双跑、DDC/CAS 和 publication atomicity。

运行时 package install 另有有界 recovery contract：安装前绑定 manifest、容器 identity 和 caller provenance，安装后可生成版本化 recovery record；进程内 rollback 与重启恢复都校验 live/previous overlay fingerprint，任何 tamper 或 binding mismatch 都不修改当前 overlay。

### M0：协议与垂直切片

- 建立 `AssetId`、Artifact、Processor、Profile、Build Event 契约。
- 本地 Registry、CAS/DDC、单机 DAG 调度和两阶段提交。
- 以“PNG/EXR → Texture IR → Mip → 平台纹理 → Runtime Load”贯通全链。
- CLI 支持 plan/import/build/inspect；完成确定性双跑与崩溃恢复测试。

**验收**：单张纹理变更只重建自身闭包；失败保留旧 Revision；第二次 Build 命中 DDC；运行时可加载发布 Artifact。

### M1：核心内容生产

- Mesh、材质、Shader、动画、音频 Processor。
- `.prism` 编辑资产、重导入和稳定子资产匹配。
- Editor Import Inspector、Build Monitor、依赖查询和可视化 Diff。
- Profile 合并、预算验证和结构化报告。

### M2：Cook 与发布

- Runtime Manifest、Chunk Planner、Container Writer。
- Shipping/Server/Localization Recipe。
- 签名、Provenance、Patch/DLC 和运行时叠挂。
- 首帧最小闭包验证和发布包成本归因。

### M3：AAA 流送内容

- VT/VG 页、World Partition、HLOD、长动画/音频分块。
- I/O 局部性规划、运行时遥测回灌和 GPU 解压制品。
- 热重载 Revision 原子切换与 GPU fence 回收闭环。

### M4：团队规模化

- 团队/CI 远程 DDC、Remote Worker、租约与能力匹配。
- Build Farm、分布式调度、跨主机确定性。
- 百万资产 Registry、十万节点规划和容量治理。

### M5：生产成熟度

- 自动质量/性能回归、构建成本趋势、异常检测。
- 多项目共享 Artifact、插件生态与版本治理。
- CDN 分阶段发布、回滚、在线内容目录与商店适配。

### 路线纪律

每个里程碑必须完成一条真实运行时垂直链，禁止先堆大量抽象再等待整合。远程服务、Build Farm 和智能布局都不能早于本地确定性、事务和可诊断性。

---

## 26. 关键风险与取舍

| 风险 | 后果 | 设计应对 |
|---|---|---|
| 过度抽象 Processor | 简单导入开发成本过高 | 提供类型化模板、默认实现和脚手架 |
| Artifact 粒度过细 | 图/元数据/调度开销过大 | 小输出可聚合；以独立缓存和流送价值决定粒度 |
| Artifact 粒度过粗 | 小修改导致大范围重建 | 拆分高频变化与稳定数据，按依赖语义切分 |
| Profile 组合爆炸 | 多平台缓存和测试失控 | 能力驱动、继承组合、只对实际目标实例化 |
| Shader Variant 爆炸 | 编译时间、包体和运行时缓存恶化 | 域约束、静动态分离、可达性裁剪和预算门禁 |
| DDC 污染 | 全团队复用错误输出 | 强键、内容复验、命名空间、确定性审计和隔离发布缓存 |
| 插件崩溃/不安全 | 编辑器不稳定或供应链风险 | Worker 隔离、能力最小化、签名和准入测试 |
| 构建与运行时 ABI 漂移 | 发布后无法加载 | 共享协议、兼容矩阵、端到端测试和 Manifest 门禁 |
| 只优化热缓存 | 冷构建不可接受 | 冷/热基准分开，规划构建农场和灾难恢复 |
| 自动优化不可解释 | 美术无法控制效果 | 输出理由、误差预览、预算归因和可覆盖策略 |

---

## 27. 最终决策摘要

Prism 应将本产品正式命名为 **Prism Asset Build**，并采用以下术语：

```text
Prism Asset Build  产品与系统总称
Recipe             对构建目标的声明
Processor          可插拔转换/验证节点
Artifact DAG       实际执行模型
Artifact           不可变构建制品
CAS                 按内容保存 Blob
DDC                 ArtifactKey 到制品的派生数据缓存
Profile             平台、能力、质量和预算策略
Manifest            一次成功构建的运行时映射快照
prism_asset         运行时消费者
```

最重要的架构约束是：

1. Asset 与 Artifact 分离，路径与身份分离。
2. 系统执行 Artifact DAG，而不是固定线性流水线。
3. 所有输出不可变、内容寻址、确定性且事务提交。
4. Recipe/Profile 描述策略，Processor 实现机制，核心负责调度与治理。
5. 编辑器、CLI、CI 和 Build Farm 使用同一个构建内核。
6. Source、Editable、Intermediate、Runtime 四层数据严格分离。
7. 运行时不承担可离线完成的高成本处理。
8. 效果、性能和包体全部量化，并进入验证、基准与发布门禁。
9. 第三方扩展通过稳定 SDK 接入，但不能改变身份、缓存和事务语义。
10. 本地闭环和真实垂直切片优先于远程服务与宏大抽象。

最终目标不是“可以导入资产”，而是让数百人的内容团队在多个平台上持续生产高质量内容时，仍然做到：**修改反馈快、构建结果稳、运行时成本低、问题可解释、发布可复现、系统可演进。**
