# Asset Build Core 文件协调切片

## 状态

截至 2026-10-21，本切片已实现本地文件协调及 Unix/Windows 锁后端；不等同于跨平台耐久性验收完成。范围覆盖：

- `pkg/prism_asset_build_core/src/transaction.rs`
- `pkg/prism_asset_build_core/src/ddc.rs`
- `pkg/prism_asset_build_core/src/release.rs`
- 对应并发、替换与 stale-writer 回归测试

三个持久化 read-modify-write 边界现在统一使用稳定锁文件和 `fs4` 排他锁：Unix 映射到 `flock`，Windows 映射到 `LockFileEx`。

- `RevisionStore` 的恢复、CAS sweep 和 compare-and-publish 窗口跨进程序列化；
- `DerivedDataCache` 的打开、写入、驱逐和失效会在锁内重读最新索引，防止丢失更新；
- `ReleaseTrustStore` 不再在 Windows 使用空锁，stale writer 检查与策略替换处于同一排他窗口；
- `CURRENT`、DDC index 和 trust policy 使用 `NamedTempFile::persist` 覆盖已存在目标；该路径在 Windows 使用 replace-existing 语义。

边界仍然是单机、本地文件系统上的 advisory whole-file lock；不提供跨机器协调、锁超时/租约、网络文件系统一致性承诺或目录 fsync 的 Windows 等价保证。锁竞争采用阻塞等待，锁获取 I/O 错误会直接中止操作，不会无锁降级。

## 真实子进程与事务恢复边界

`pkg/prism_asset_build_core/tests/cross_process.rs` 已有独立子进程测试，覆盖 stale DDC writer 合并、同基线仅一个 Revision 发布成功、不可变 DDC key、trust policy stale writer 拒绝，以及杀掉持锁进程后锁释放并保留已提交数据。CLI 也通过真实二进制进行冷/热缓存与重开测试；不能再称“没有真实跨进程测试”，但这不证明跨主机、Windows 原生、网络文件系统或性能目标。

`CURRENT` 替换后目录同步失败可能已使候选可见，返回 `PublishError::UnknownCommit { .. }`，不能当作失败回滚。`transaction_state` 仅观察可读 journal，不是持久性屏障；即使完整 Commit marker 可读，UnknownCommit 后仍须按 `TransactionId` 调用 `reconcile_transaction` 或执行明确的重新打开恢复流程，补齐必要同步后再决定重试。

未决事务越过与 Abort 目录 resync 两项修复已落盘并定向通过。权威日志 `/private/tmp/prism-asset-durability-20261021.log` 记录 `transaction/durability_tests.rs` **13 passed / 0 failed**，涉及 Prepare/Commit 写入与同步、CURRENT 替换、目录同步、损坏候选和不确定发布。其中 preopened writer 覆盖 6 个场景，确认新事务追加前稳定前序不确定事务且保留历史与包；Abort parent resync 覆盖 3 个场景，确认子路径已删除后重试仍先同步父目录再记录 Abort。场景包含在 13 项测试内，不重复计数，也不代表完整故障矩阵或联合回归通过。

## DAG observer、CLI event log 与 editor typed protocol

`BuildExecutor::execute_observed` / `BuildObservationOptions` 复用普通构建路径，统一并行、resources、dirty/input snapshot 和 verify。coordinator 顺序事件在 `GraphReady` 后覆盖所有节点唯一终态：Accepted/Failed/Abandoned/NotRun；cache hit/miss/invalid_blob/bypass、processor_calls、phase、key、descriptor 与 determinism 都是实际执行证据。节点 accepted 不等于 Revision 发布，`UnknownCommit` 显式报告 CommitUncertain。sink error/unwind panic 仅记录首错后停用，不改变主结果，回调不持发布锁。core/CLI/container 与 editor 分批验证通过；首次联合命令因 editor Git 子进程被 sandbox 拒绝退出 101，不能记作同一联合全量通过。

CLI 仍用 JSONL v1 envelope，外层 invocation sequence 与内层 execution_sequence 分离。`--event-log PATH` 以 create_new 建立新日志，每条先 append + sync 后 stdout；stdout 失败后健康日志继续记录，不重执行已提交操作。日志自身失败则停写，不截断/重试。`replay-events --log PATH [--after-sequence N]` 只重放同一已打开文件的冻结长度前缀，保留原序号，验证包括被跳过的完整记录；只忽略有界末尾半条，冻结端点前提前 EOF 报错，后续追加留待下次重放。单条含换行最多 1 MiB、整次最多 64 MiB，拒绝最终符号链接/非普通文件；这不是抗恶意 TOCTOU 的 fd-safe 沙箱。日志与 CURRENT 非原子事务，输出失败或日志缺少确认不证明 publication 回滚。

`prism_editor_content/src/pipeline.rs` 已有类型化执行事件、命令结果和有界 `PipelineProgress`，失败/取消后保留校验前缀；成功须匹配命令终态与真实进程退出。checked poll/`ensure_current` 校验 editor catalog snapshot，不撤销 CLI 已提交 store 写入。editor Git 专项 **12/12 通过**；将 `cancellation_reaps` fixture 从 1 秒硬轮询改为 10 秒 startup deadline 后，editor 全套 **105 项通过、0 失败**（测试组 23+8+28+12+7+3+4+14+6），doc tests 0，完整命令 exit 0，包含 uncertainty 协议和真实 CLI 流程。此为分批验证，不与 core/CLI/container 拼作同一联合全量通过；完整 UI、预览或命令历史仍未交付。

## 证据与完整目标

- 历史 SDK 全量：`/private/tmp/prism-asset-sdk-integration-20261021.log`，49 suites / 719 passed，0 failed / ignored；不是最新 core/editor 验收。
- 最新 CLI-only：`/private/tmp/prism-asset-cli-events-20261021.log`，121 passed，0 failed，包含 node_events 9 项；不与历史全量累加。
- 最新事务定向专项：`/private/tmp/prism-asset-durability-20261021.log`，13 passed / 0 failed；上述两项修复已定向通过，不与其他批次累加。
- 首次 core/CLI/container/editor 联合命令以 **exit 101** 终止，日志 `/private/tmp/prism-asset-full-regression-20261021.log`；唯一阻断是 editor Git 子进程被 sandbox 拒绝，其余已执行 suites 通过，但不构成联合全量通过。随后 core/CLI/container 回归通过；观察测试边界断言已修复（CURRENT 绑定 payload 损坏 fail-closed，非 current DDC 损坏条目另测修复），journal 短读与 phase 诊断也已验证。
- 后续 editor Git 专项 **12/12 通过**；调整 `cancellation_reaps` fixture 为 10 秒 startup deadline 后 editor 全套 **105 项通过、0 失败**（23+8+28+12+7+3+4+14+6），doc tests 0，完整命令 exit 0，包含 uncertainty 协议及真实 CLI 流程。core/CLI/container 与 editor 分批记录为通过，不拼成同一联合全通过。

容器级 GPU resident 范围输出已有独立实现，不能再列为全无；但压缩容器到实际 VT/VG 页的反馈/解码/上传/消费尚未闭环。完整 Cook/EDL、远程 Worker/CAS、发行安全链、Windows 原生及故障矩阵、规模性能和完整编辑器工作流仍独立验收。
