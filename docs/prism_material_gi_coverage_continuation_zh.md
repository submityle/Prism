# GI 几何覆盖遍历与空洞续追踪

状态（2026-12-03）：最近有覆盖交点的 CPU 参考及11项行为门禁已实现，既有 trace/evaluator/candidate 组严格 Metal **67/0**。GPU 目前仍取几何最近交点后求材质，空洞清除 candidate，尚未寻找后面的交点。本节不将参考实现写成 GPU 或 L2 完成。

## 可执行的可见性语义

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

11项参考测试通过；包含既有 GPU 几何 CPU golden 的 trace/evaluator/candidate 全组严格 Metal **67/0**，没有因此修改当前 evaluator ABI3、36-word hit 或材质 ABI10。日志见 `/private/tmp/prism-masked-wiring-evidence.nIp2rL/covered-final.log`、`trace-covered-metal.log`。

## GPU 接线方向与成本约束（待实现）

优先采用与 CPU oracle 相同的 accept-before-commit：在候选交点处只做有界的 coverage/资源验证，最近确定交点才进入完整 BRDF/照明。避免对已知空洞重复解析灯、层间光学响应或提交完整 shading pass。几何 alpha 与光学根 coverage 的计算需要共享采样/参数规律及静态拓扑降低，不能从最终响应 RGB、透射率或 alpha 猜测可见性。

当前 Portable evaluator 已使用8个 storage binding，不能直接再绑定 nodes/triangles/attributes/rays。实施前必须明确物理视图布局：在同一个受 owner 管理的 allocation 中为执行表、BVH 和 ray 数据建立有界区域，或合并可写 hit/evaluation 状态以释放 binding。每个 offset/count/stride、对齐、别名和实际绑定容量都需要 CPU/GPU 双侧检查；描述符缓存身份包含真实 offset/range，不能只比较 BufferId。

合并布局不能造成每帧复制整个 BVH：静态几何只在 scene revision、allocation 或区域迁移时上传，普通帧只更新执行/光源前缀、ray 和逻辑计数。每区域区分实际数量与保留容量，新增容量不能使旧尾部成为合法候选。区域移动时重绑所有受影响的 trace/candidate 视图；旧 frame 的 allocation 与材质/VT lease 保留到真实 completion，不能以当前帧号推测 GPU 已完成。

合并后的总 binding 上限、临时驻留、更新时旧新并存及最大场景能力必须一起准入；不得静默截掉几何以适配新布局。普通不透明场景应保留快路径，复杂 covered traversal 需要明确 shader/绑定身份及独立性能证据。是否采用一个 scene 区域还是拆分 scene/state，仍需按绑定上限与完整场景容量决定，不能仅凭局部场景可编译冻结设计。

畸形拓扑/越界/纹理失效/代际失配与真正 miss 分开；若 GPU 工作预算耗尽，应报告显式未决结果并进入准入或降级策略，不能把未遍历区域当成空白背景。CPU oracle 没有小层数截断，能够测量预算策略的误差与未决范围。

分数 coverage 还需要独立估计器与采样维度；不能直接复用 RIS selection_u01 或将“非零”永久当成全覆盖。透明/折射/介质传输和不透明边界之外的多反弹是独立契约，均不由这个 cutout oracle 宣称完成。

## 下一步验收

GPU 必须走同代材质/VT 与真实场景 BVH，在同一生产图中输出最终交点和 candidate：覆盖至少两次孔洞、共面、ULP 间隔、前后无效数据、动态参数/图片、设备恢复与飞行中更新。与此 CPU oracle 对比距离、身份、几何及 outcome，再验证独立照明结果。额外记录候选访问次数、纹理 miss/采样数、PSO/上传/显存与 GPU 尾延迟。CPU11项和既有 GPU67项不能代替这些新路径证据。
