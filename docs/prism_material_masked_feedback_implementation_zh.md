# Native Masked 材质细页反馈自启动

状态（2026-12-03）：有界 stream owner、轮转准入、缓存和默认主帧接线已实现；本接线提交依赖 `fed7719acf` 的 UV footprint 内核。它关闭所测 Native Masked 细页需求自启动切片，不代表 GI 续追踪、完整覆盖或 L0–L3 已完成。

缓存策略增量：既有两槽 compute cache 先填满再淘汰，并只在已空闲的槽中替换最久未使用者。一个 stream 轮转后再做材质/图片换代时，固定替换第零槽会留下永远匹配不到的旧槽，并在每帧重建 bind group；新增回归同时覆盖轮转、publication 更新和两个槽仍在飞行时的背压。缓存和异步 readback 上限仍为二，没有以扩容或覆盖未完成 owner 消除问题。

工作树证据：严格 Metal 的五项 Masked 默认主帧测试最终 **5/0**，包括两种图像版本各连续八帧的 `allocations` 不增加、`reuses/completed` 增加及原逐像素误差要求。接线重编后默认主帧全 target **25/0**，VT feedback（包含新增缓存回归）**33/0**，stream/准入/程序身份 **4/0**，frame/view graph **18/0**，producer **15/0**，draw 筛选 **7/0**。初轮日志为 `/private/tmp/prism-masked-demand-evidence.T4Xzpp`，接线重编日志为 `/private/tmp/prism-masked-wiring-evidence.nIp2rL`。验证对应共享工作树，干净 HEAD、完整材质矩阵和第二后端仍须单独验收。

## 问题与生产路径

反馈若只读取 alpha test 之后的最终 GBuffer，粗 mip 可能把整个 Masked 表面裁掉，使细页请求永远无法产生。写入最终材质附件的需求预填充也会被后面的可见背景覆盖，不能解决重叠冷材质。

采用 discard 前的片元采集：只给实际使用多 mip VT 的 Masked/MaskedTwoSided 绘制项选择生产者变体。普通 Opaque 保留既有布局和路径。每项有独立分区，输出真实 UV、footprint、方向导数和 material index/generation/revision，再由同队列 compute 按材质快照与采样策略产生既有页请求；不由 CPU 推测像素或注入需求。

## 有界预算和所有权

- 每帧最多入选 32 个绘制项，每项 32 条、每条 48 bytes，总 stream 为 48 KiB；uniform arena 为 8 KiB。当前同代 pool 最多四个 owner，arena 上界 224 KiB，不包含已有反馈 output/readback、driver 对象及恢复/布局切换后仍在飞行的旧 owner。
- 每帧选择 4×4 像素格中的一相，只在选中像素做一次非自旋 atomic claim；绘制项之间不会竞争同一分区。同一绘制项内的重叠原语允许选取一个合法 footprint。
- 一个入选 cohort 保持 16 帧完成像素相位扫描，然后轮转绘制项；超预算不会永久固定为最先遍历到的材质。它是有界需求采样，不承诺每帧完整覆盖每个原语或像素。
- pool 只复用唯一强引用的 owner。camera queue、实际 GPU submission、异步 compute/readback 消费所需 lease 都必须持有强引用；仍有使用者时背压，不能覆盖旧帧。闲置 compute bind-group cache 使用弱引用，避免永久锁住 stream。
- device/generation/layout 改变时移除 pool 的旧引用，销毁仍由创建它的 RHI 执行；其他使用者持有的旧 owner 继续有效。能力准入检查 group、storage slot、绑定长度和 uniform 对齐。

## 接线验收

必须走真实作者图片、主世界 publication、visibility/queue、默认 Native 图和异步 feedback→scheduler→upload→后续主帧，不 seed GBuffer 或注入页需求。

图像矩阵包含：4×4 base 只有一个 alpha 高值、所有粗 mip 低于 cutoff；可见不透明背景位于其后；两个具有独立图片源的冷 Masked 表面重叠；同 Image identity 更新后孔洞移动。两张三 mip 图片都精确细化需要六个驻留槽，四槽只能证明预算回退，不能要求不可能的同时全细化。

程序身份必须区分新增 entry point/绑定契约与普通生产者。原冻结 selection 仍先验证，再使用显式声明的 renderer recipe；不能伪造固定功能差异或绕过原 package 校验。数值和贴图驻留不进入 shader executable 身份。

## 边界

以上是 Masked VT 自启动，不代表 GI 穿洞续追踪、逐命中阴影、光学根覆盖写入 depth/shadow、透明/介质传输或完整 L0–L3 已完成。额外原子、buffer reset、compute 调度、PSO 和 CPU 准入成本需要测量；字节上界与局部 Metal 通过不等于 P50/P95/P99 生产预算签发。
