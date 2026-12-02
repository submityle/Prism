# 材质光线微分与足印传播

当前范围（2026-12-03）：相机/三角形/镜面事件的解析微分已实现；后续已将显式 receiver
位置/法线导数接入 Native host cosine raygen、真实 BVH trace、材质纹理和 candidate。现有
世界空间 receiver 也可由 NativeView 使用真实相机/目标尺寸和匹配三角形自动投影出足印。
输入未知时保持未知，需要纹理的 hit 拒绝求值。自动逐像素 raster receiver 提取、完整
多事件传输、GI 页需求与完整帧生命周期仍须独立闭合，不表述为完整 GI 或 L0–L3 完成。

## 输入与传播

`prism_render_architecture::ray_scene::ray_differential` 持有检查后的值类型：

- `PathRayDifferential` 保存 origin、单位 direction 及各自对两个连续采样轴的导数。
  构造器用归一化的完整 Jacobian 转换输入方向导数；后续 distance 是世界长度。
- `SurfaceRayDifferential` 保存真实命中位置、独立 winding normal、归一化插值 shading
  normal、UV 及三者导数。几何平面决定交点微分，shading normal 不改变相交边界。
- `at_triangle` 验证距离与三角形归属；通过世界边的对偶基求 barycentric 导数，再投影到
  UV。它不反演 UV，因此常量 UV 和单轴 UV 是合法的已知退化足印。几何缩放用相对边尺度，
  不通过固定世界面积阈值把微小但合法的三角形丢掉。
- `reflected` 对 `d - 2 dot(d,n)n` 求导，包含插值法线变化；`refracted` 对 Snell 方向
  求导，明确使用 incident/transmitted IOR 比。全反射、精确临界奇点和非法输入区分返回。
  eta=1 保留原方向及导数，不产生虚假的临界角奇点。

折射判别从切向分量计算 `s = eta * length(d + cos_i * n)`，用 `s>1` / `s==1`
区分全反射与临界奇点，再以 `(1-s)*(1+s)` 求透射余弦平方。透射方向也用切向形式，避免
`1-eta²*(1-cos²)` 的消减及后端 FMA 改变临界分支。shading normal 恰好切向且 eta<1 时
face-forward 的两侧没有唯一透射方向，显式返回 `AmbiguousRefractionSide`；已知 eta=1
和全反射情形仍按各自契约处理。

已知零导数与未知足印不同。构造器不把 NaN、Infinity、数值溢出或退化方向钳成零；调用方
须显式保存未知状态，不能拿错误值请求 LOD0。平行相交返回错误，有限近掠射足印不做经验
钳位。传播不移动射线 origin，自相交排除由 trace interval 的契约处理。

相机 `primary_ray_differential` 对真实 film 尺寸及像素位置解析求导；针孔与薄透镜共用已有
坐标映射。`primary_ray_lens_differential` 在固定 lens sample 下对 screen 求导，保留焦平面
会聚及离焦行为。它不是镜头随机变量本身的导数，也不以相邻整像素光线代替微分。

`RayDifferential::from(surface)` 将相同的 UV 两轴传给现有材质采样器。已有采样器继续按
实际纹理尺寸选择 mip、各向异性 taps 和页请求。`uv_area` 使用 Jacobian 行列式，而非
两个轴长度的乘积，保留 shear 对面积和 glint cell 足印的影响。

## GPU 核心与性能边界

`prism_render_material/src/shaders/material_ray_differential.wesl` 是无资源、无 entry point 的
对应核心；状态编号与 CPU `RayDifferentialError` 对齐，错误不能冒充有效零足印。组件门禁
直接链接该源码及已有 `material_texture_footprint.wesl`，不维护测试专用微分算法。

CPU 值类型使用固定数组，无堆分配、图遍历或运行时派发；两个采样轴的工作量固定。三角形
投影只在命中时需要，反射/折射不引入材质程序置换。该模块本身不增加 MRT、storage binding
或图 pass。实际 GI 集成仍需度量 ray/hit stride、寄存器压力、带宽和保留帧的内存成本，
不能把组件零分配当作生产帧零成本或性能预算通过。

这些公式精确描述当前连续方向函数的一阶导数；粗糙 BSDF 随机采样、normal-map 的变化、
介质事件和新采样维度需要对各自函数求导，不能套用理想镜面公式并声称完整传播。相机
和独立组件通过也不证明生产多反弹 integrator 或完整材质 GPU 图像对照。

## 当前证据

本轮使用独立 target `/private/tmp/prism-ray-differential-target.AY57KFGC`，offline、
incremental=0、test debug=0、jobs2。日志保留于
`/private/tmp/prism-ray-differential-evidence.VmE5spYs`。

| 范围 | 已执行结果 |
|---|---|
| reference camera 全组 | 16 passed / 0 failed；含7项新增相机微分与非法输入门禁 |
| 独立 ray differential integration target | 22 passed / 0 failed；f64 标量追踪、双步长中心差分 |
| material 全 targets | 1103 passed / 0 failed；含反射后第二表面足印进入实际 CPU sampler |
| material ray differential GPU target，严格 Metal | 3 passed / 0 failed / 0 ignored；CPU fixture、Naga 及1项真实942组 compute/readback |

独立组覆盖原点变化、非单位输入方向、平滑法线、UV shear/反向/退化、两跳反射及透射、
几何尺度 `1e-12..1e12`、全反射/临界角、掠射、失效输入和数值溢出。此处的“独立”指
期望导数由 f64 标量追踪的数值差分获得，不是复制待测一阶公式。

GPU 在 Apple M2/Metal 上运行，`PRISM_REQUIRE_GPU=1`，无物理设备即失败。942组逐条验证
constructor、首交点、反射、折射及两种下一表面这六个阶段；对三个 hit 分别执行 cap1/2/4/16
共12种实际足印计划。覆盖几何尺度、透视/正交/斜入射、非单位法线、UV 剪切/退化、已知零
微分、调用方法线导数、所有可达错误状态及临界角相邻1 ULP。Naga 验证实际 input/output
storage stride；未知输出或错误状态不能只靠一个 valid=false 混过去。

初轮 `gpu-initial-metal.log` 为 **2 passed / 1 failed**：4组最小矩阵中，精确临界角的 GPU
状态为0而CPU为11；相邻透射的方向导数及第二表面 LOD 也有真实差异。生产公式改为上述
切向形式后，`gpu-tangential-metal.log` 的940组及 `gpu-final-metal.log` 的最终942组均为
**3/0**。保留原始失败，没有改 expected、拓宽临界区间、删除相邻 ULP 或放宽数值门限。

本节初版组件来源是共享工作树，父提交为 `59f1fb9f8e`，不声明干净 HEAD 或整个 workspace 验证。
组件不采真实纹理；实际 mip/tap/page 的 CPU sampler 接线有独立门禁，而默认 Native GI
生产缓冲和纹理消费者在此截点仍未接入，后续实现见下节。该结果不覆盖整图 PT、粗糙事件传播、第二 backend/adapter
或 GPU 帧时间预算。独立 target 归档后清理，原始日志保留。

## Native GI 显式 receiver 足印接线（2026-12-03）

`LightingReceiverFootprints::Explicit` 将每个 receiver 的已知/未知导数按
stable-ID 顺序发布；尺寸和有限性在发布/准备阶段验证。默认构造器显式创建 unknown 条目，
不从 triangle UV、ray PDF 或渲染尺寸猜测一个已知足印。CPU publication 使用 Arc，稳定帧
借用已有足印数组，保持既有BVH的上传缓存。

`SurfaceRayGenInput` 的已知位置及输入法线导数经过当前 cosine sampling map：法线、
tangent、bitangent 和最终 direction 的 normalization Jacobian 均参与。采样维度固定，
PDF 和 primal ray 序列保持；least-cardinal frame 图表的真实不连续 seam 显式拒绝。
零位置导数、rank-one 及零法线导数不等同于缺失。`from_unit_ray` 校验单位方向与切向
方向导数后保留 producer 的 base bits，不再归一化一次导致 ray/proof 不一致。

Native evaluator 仅支持 ABI4，ray stride 为28 words/112B，hit stride为44 words/176B：

| 记录 | 字段 |
|---|---|
| ray 0..10 | 原点、方向、闭区间、PDF和RIS随机数 |
| ray 10..12 | known标记、reserved0 |
| ray 12..24 | dOrigin/dx、dOrigin/dy、dDirection/dx、dDirection/dy |
| ray 24..28 | reserved0 |
| hit 0..36 | 既有身份、真实几何、UV、帧和输入方向 |
| hit 36..40 | dUV/dx和dUV/dy |
| hit 40..44 | abs(det UV Jacobian)、known标记、两个reserved0 |

unknown 的附加 payload 必须全为正零；known 的零导数是合法 point footprint。非法标记、
reserved、非有限值、不一致单位/切向数据和无法表示的面积输出 fault，而非 miss/零足印。
packed 与 split storage-view 共享同一 trace 核心；距离、world edges、每顶点 UV/normal
用于真实投影，固定36-word旧读者全部删除。candidate 从原ray/triangle重新核对足印，
evaluator 再核对面积与同代材质/纹理身份。

base fold、optical terminal、RegisteredGeometry、texture/region mask 和 glint UV area
使用同一hit数据。真正读取纹理时调用既有 strict gradient sampler：cap1使用既有scalar
规则，cap2..16使用真实两轴；寻址、mip clamp、颜色线性光过滤和VT/direct契约保持。
unknown 的无纹理材质可求值，有纹理的材质不再默认为LOD0。完整glint与normal-map采样
函数的导数不由字段接线自动宣布完成。

新增记录没有增加storage binding、MRT或图pass，也不按每次参数更新重建pipeline。以
65536条host rays计算，逻辑GPU ray增加4MiB、hit增加2MiB；保留容量、退休分配和帧飞行
峰值须另测。raygen及trace CPU scratch增大但复用容量；candidate的重新投影增加ALU，
实际GPU寄存器/带宽/尾延迟不由“无新binding”推断为零成本。此路径仍消费既有VT publication，
没有新增GI专用page-demand producer，也不证明完整immutable submission owner。

该接线使用独立 `/private/tmp/prism-gi-footprint-target.BF81zZVF`，证据保留于
`/private/tmp/prism-gi-footprint-evidence.LljKCxgr`。执行期间HEAD为`4a08e1cd99`，对应共享
dirty树，含并行coverage等改动；不声明干净HEAD或全workspace通过。

| 门禁 | 实际结果 |
|---|---|
| cosine raygen | 13/0，独立f64重追踪、normalization、seam、追加回滚 |
| 独立ray differential | 23/0，含unit producer保留base及切向约束 |
| evaluator ABI | 6/0 |
| material全targets | 1107/0，含并行coverage增量 |
| app完整trace/evaluator/candidate筛选，严格Metal | 87/0，无ignored；CPU/Null及真实GPU混合 |
| 完整默认Native非空主帧，严格Metal | 25/0，无ignored/filtered；含4项既有CPU oracle |

新GPU门禁包含host真实cosine生成到trace、131 rays跨工作组、packed/split、批次缩放、
反射后第二次trace、reserved/unknown污染/nonfinite/有限非切向输入拒绝。真实材质采样
用相同命中的mip0红与mip2蓝验证已知point/非零足印，unknown材质求值无效。没有seed
GBuffer/hit或将脚本化输出当作shader执行。Native主帧结果仍是所测材质矩阵。

首轮完整trace筛选81/4，保留旧buffer长度/miss尾部断言与斜面/垂直面切线失败。新fixture
提供合法world tangent，GPU投影规则收敛到现有CPU hit插值契约，未放宽数值门限。最终
`trace-final-metadata-metal.log`87/0，`native-complete-metal.log`25/0；完整命令、失败和
剩余边界见材质核验§8.48。独立target归档后清理，`target-clean.log`保留实际回收量。

## NativeView 自动投影既有世界空间 receiver（2026-12-03）

构造 `LightingTraceSceneInput` 必须选择 Explicit 或 NativeView；checked
`with_receiver_footprints` 可替换 producer，旧字段/setter 已删除。显式 unknown 不由相机
自动补齐。NativeView 使用本帧成功 reconcile 的精确相机 Entity、真实 GBuffer extent、
clip matrix 与匹配 BVH 三角形，解析求 position 和未扰动 vertex-normal 的每像素微分。
camera ambiguity、缺失/过期 context 拒绝准备；几何/法线不符、投影奇异或候选导数冲突
保持 unknown。extent 是 camera-local 尺寸，不将 viewport offset 当成额外像素尺度。

projection 使用 f64 中间量与 checked f32 输出，不猜测相机种类、世界半径或 LOD。缓存
持有强 scene Arc，并按 view/extent/camera/device 与 receiver 几何身份失效，暖帧及颜色
改动不重查 BVH。注册 Texture 输出也提交真实 trace/evaluator/candidate。

实际门禁：投影数学28/0；完整 trace128/0（含16项 cache 与1项自动投影 mip硬件门禁）；
view6/0、candidate8/0、producer1/0；严格 Metal 默认非空主帧30/0，含4项既有CPU oracle，
新增4项是真实默认App/GPU。没有提供receiver导数或seed hit/candidate，实际HDR相对自身
发光基线增加GI；同几何在不同extent下读取红mip0/蓝粗mip。详见材质核验§8.54和设计
§17.7.35。该结果不代表逐像素receiver提取、normal-map/粗糙/介质多事件、GI页需求、
完整全帧、独立PT、跨设备或生产性能预算完成。

## 真实次级足印到 VT 页需求（2026-12-03）

后续 GI raw12 producer 在独立 coverage 合法后、零覆盖 continue 之前保存真实命中UV与
同一canonical梯度/scalar。每ray一个随phase轮转的候选，不改变hit44/ray28或最终可见性。
原反馈shader新增有界GI输入，和camera/Masked共用sampler、页转换与异步聚合；未知仍
不请求LOD0，已知零足印可请求mip0。精确尾部offset/count/creator/material snapshot与
同帧Native提交认证后才捕获。停止GI后的完成期lease释放已有生产修正，详见材质设计
§17.7.37、核验§8.56。该接线不关闭完整材质/semantic矩阵、normal-map/粗糙/介质多事件、
逐像素receiver或完整GI/独立PT/跨设备预算。
