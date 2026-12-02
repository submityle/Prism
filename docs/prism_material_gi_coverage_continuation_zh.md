# GI 几何覆盖遍历与空洞续追踪

状态（2026-12-03）：最近有覆盖交点的 CPU 参考和 Native GPU accept-before-commit 均已接入。
GPU 在同一次 BVH walk 中跳过合法空洞，最后才运行完整材质响应与 candidate；三份整数
scene texture 支持原 split 场景范围。recorder/图 owner 已保留 trace 对象及 host output
到实际完成或取消。trace 自有上传与几何已按 reader pin 做提交前 COW，host output 独占
复用；外部 material/VT/candidate/quality 内容的完整快照与 retirement、
分数覆盖估计器和生产预算仍开放，不能据此宣布完整 L2 或材质重构完成。当前实现与证据见
材质设计 §17.7.32–34、核验 §8.51–53。

## 已落地的 GPU 资源前置

`lighting_trace_gpu/scene_layout.rs` 定义16-word内部 prefix 和三个对齐区间。节点、三角形、
secondary attributes 无额外几何副本；区域保留增长空间，整块不再二次取整。GPU 三绑定
kernel 从 prefix 取实际长度，在遍历前验证包络及区域，非法包络输出 state2。原相交/插值/
hit 输出由访问器共享，避免两份几何数学漂移。candidate 的两个子区间保留精确 offset/size。

超过单 storage binding 的 scene 仍使用分区绑定；max_buffer_size 与单绑定上限分别校验。
近总量上限时先去掉容量预留，仍放不下才明确拒绝；不截断几何。缩小 live scene 时，即便
保留的大 allocation 仍超单绑定上限，也可以绑定有界前缀恢复三绑定路径。复用条件同时包含
真实 view 范围；同 BufferId 下的区域迁移不能复用旧 candidate descriptor。

这一步释放了后续融合覆盖判断所需的两个 storage binding，但目前 kernel 仍只判断几何。
该前置之后，Native covered traversal 已改用整数 sampled scene，避免增加 evaluator 的
storage 数量；它与 canonical buffer 同时驻留，有真实字节统计而非零成本声明。完整
外部 scene/state publication 和廉价 alpha-only sampling 仍需完成。trace 自有状态使用
独立上传 slot，几何 snapshot 独立共享；可以多次 prepare 后再反序录制/提交。slot 只有
在所有 recorder/graph reader 释放后才能改写，图 pin 仍不能独自当作 GPU completion。
低层外部可写 output 必须由调用者版本化。资源前置历史见 §8.46，快照增量见 §8.53。

## 可执行的可见性语义

后续前置已补齐独立 optical coverage 源码：覆盖函数不接收 lighting，返回独立的
coverage/valid，两份源码按精确二元组共享并原子发布。实测零覆盖可与缺入口、stale owner
及未知纹理足印区分，详见设计 §17.7.30、验证 §8.49。它已接到 Native BVH 提交最近
交点之前；独立诊断查询与真实 covered-hit 调度分别验收，后者见 §8.51。

`lighting_trace_gpu::trace_covered_reference` 与几何查询共享同一个 packed-BVH 遍历、相交和插值代码，但覆盖判定发生在提交最近边界之前。输入保持原始射线 origin、direction 和闭区间，跳过空洞时不移动 origin、不增加 t_min，也不累计新距离。

| 经过身份/资源校验后的判定 | 遍历处理 | 最终输出 |
|---|---|---|
| Covered | 缩短最近距离，记录完整交点 | 最近确定边界为 `Hit` |
| Hole | 不缩短区间，继续检查候选 | 没有其他边界时为 `Miss` |
| Invalid | 作为阻挡的不确定边界，继续寻找严格更近的确定表面 | 不确定边界最终最近时为 `InvalidMaterial`，不能着色或当作透明洞 |

无效数据不是全局立刻终止：若 BVH 先访问远处无效材质，再访问更近的不透明表面，近表面仍应胜出。两者共面时保守保留 Invalid，避免遍历顺序决定是否泄漏背景。Hole 与 Covered 共面则必须保留 Covered。任意相交后将 t_min 推进一个 epsilon，甚至只推进一个浮点间隔，都无法同时满足这些共面规则。

callback 接收真实 hit 的 instance/geometry/material generation/revision/epoch、执行绑定、UV、切线帧、位置和 winding normal；由它继续证明当前材质与纹理 publication。完整三角形记录先验证，插值失败的候选不会进入 callback，而作为 Invalid 阻挡。独立顶点合法不意味着插值一定非退化。

现有 `trace_reference` 保持几何查询意义；新增查询返回类型强制区分 Hit、Miss 与 InvalidMaterial，没有用一个 bool 隐藏失效。此 CPU oracle 不求 BSDF 或照明，不是 layered PT 图像 reference。

## 已落地的行为门禁

- 多个空洞后的覆盖表面保留全部原始 hit proof、位置/UV/法线和射线 t。
- 全空洞、原闭区间 t_max 外的表面及真正 miss 区分正确。
- 空洞之后的无效材质阻止读取更后面的有效表面；更近的不透明表面能够遮住远处无效材质。
- 两种排列下的共面 Hole/Covered 与 Invalid/Covered；只隔一个 f32 间隔的两表面。
- 79个空洞后的第80个表面，没有用小层数上限把它当作 miss。
- 缺少 secondary proof 在采样前拒绝；有效顶点法线在 hit 处抵消的退化插值不能变成洞。
- 调用共用 `evaluate_material_coverage` 的 Masked、全 dissolve、optical 零覆盖和 NaN 输入，分别进入 Hole、Covered 或 Invalid。

历史 CPU 前置的11项参考测试及当时 trace/evaluator/candidate 严格 Metal **67/0**，只对应
该截点的 evaluator ABI3、36-word hit 和材质 ABI10；日志见
`/private/tmp/prism-masked-wiring-evidence.nIp2rL/covered-final.log`、`trace-covered-metal.log`。
当前使用 evaluator ABI4、28-word ray/44-word hit。后续完整 trace 筛选严格 Metal
**105/0**、默认 Native 非空主帧 **26/0**；含 CPU/Null 门禁，详见核验 §8.51。

## 当前 GPU 接线与剩余成本约束

Native 采用与 CPU oracle 相同的 accept-before-commit：候选交点执行 coverage/资源验证，最近确定交点才进入完整 BRDF/照明。光学根通过独立静态 coverage 源码求值，不从响应 RGB、透射率或 alpha 猜测可见性。当前 coverage 仍共享完整 sampled-material fold/法线准备，裁剪不相关纹理/BSDF字段和降低逐候选读取成本仍需实现与测量。

当前 Portable evaluator 已使用8个 storage binding，不能直接再绑定 nodes/triangles/attributes/rays。
普通几何查询保留单 allocation/三 storage 路径和必要的分区视图。融合覆盖已把 nodes/
triangles/attributes 放入 `Rgba32Uint` D2Array，由 textureLoad 精确取回 words；实际
shader/layout 的 storage 数量为 non-bindless 8、bindless 9。超过单绑定的场景不静默
退回几何最近命中；整数纹理 extent/layers 按能力校验，真机收紧 limits 的用例已覆盖。
每个 offset/count/stride、对齐、别名和实际绑定容量都需要双侧校验；candidate 描述符缓存已
包含真实 offset/range，后续新增资源同样不能只比较 BufferId。

合并布局不能造成每帧复制整个 BVH：静态几何只在 scene revision、allocation 或区域迁移时上传，普通帧只更新执行/光源前缀、ray 和逻辑计数。每区域区分实际数量与保留容量，新增容量不能使旧尾部成为合法候选。区域移动时重绑所有受影响的 trace/candidate 视图；旧 frame 的 allocation 与材质/VT lease 保留到真实 completion，不能以当前帧号推测 GPU 已完成。

合并后的总 binding 上限、临时驻留、更新时旧新并存及最大场景能力必须一起准入；不得静默截掉几何以适配新布局。普通不透明场景应保留快路径，复杂 covered traversal 需要明确 shader/绑定身份及独立性能证据。是否采用一个 scene 区域还是拆分 scene/state，仍需按绑定上限与完整场景容量决定，不能仅凭局部场景可编译冻结设计。

畸形拓扑/越界/纹理失效/代际失配与真正 miss 分开；若 GPU 工作预算耗尽，应报告显式未决结果并进入准入或降级策略，不能把未遍历区域当成空白背景。CPU oracle 没有小层数截断，能够测量预算策略的误差与未决范围。

分数 coverage 还需要独立估计器与采样维度；不能直接复用 RIS selection_u01 或将“非零”永久当成全覆盖。透明/折射/介质传输和不透明边界之外的多反弹是独立契约，均不由这个 cutout oracle 宣称完成。

## 下一步验收

已验证真实 BVH/材质的多个孔洞、共面/ULP、无效数据遮挡、全部孔洞 miss、后方 evaluator/
candidate 身份，以及 producer 移除后 Native 图仍可执行。动态图片/参数、VT 发布与恢复
已有各自切片；本次补齐 trace 自有状态的多帧提交前隔离、同地址几何修改和取消后复用。
自动逐像素 receiver/完整场景与外部 publication 的快照/中途退休仍须各自闭合。后续
继续记录候选访问、纹理 miss/采样数、冷/热 PSO、上传/显存与 GPU 尾延迟；历史 CPU11项
和 GPU67项不能替代各新增路径的独立证据，更不能充当完整分层 PT 或生产预算验收。

## 2026-12-03 次级边界 raw 页需求与空闲 lease 退休

既有世界空间receiver的Native相机投影已见设计§17.7.35/核验§8.54。后续§17.7.37在同一次
covered walk的合法coverage之后、hole continue之前写每ray一个轮转raw12样本；几何
hit44 ABI保持。反馈来自实际candidate而非最终hit专有，冷Masked空洞因此也能请求细页。
camera/Masked/GI共用原记录预算、pending队列、origin与TTL；完整范围和精确材质快照双侧
认证，unknown足印仍不猜LOD0。低层调用显式选择反馈与完整尾部容量。

真实默认App已覆盖屏幕外材质的VT/HDR变化、冷空洞变为前景，以及completion/source替换。
扩大生命周期门禁发现空闲trace slot保留当前VT lease会阻止需求消失后的尾页回收；已改为
只在无recorder/graph/readback reader时释放该lease，保留暖upload和descriptor配方。
实际通过、初始失败与清理记录见核验§8.56；逐像素receiver、所有材质/semantic组合、完整
外部producer退休、分数覆盖与多事件传输、独立PT和生产GPU预算继续开放。
