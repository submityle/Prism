# prism_world_gpu 版本变更

按时间倒序。新增版本追加在顶部，历史条目不改写（`docs/CODE_RULES.md` §5.2.4）。

- [v0.1.0](./v0.1.0.md) — 2026-12-31 — 水面着色属性（`water_shading`）：整数 ABI v1（格记录 40 B / 输出记录 32 B / 分派 uniform 32 B），每格一次 compute invocation，预放大 + 截断倒平方根级数求单位法线（单分量实测 2.296 ulp / 界 6，长度 2.569 / 12）、Schlick 菲涅尔「半量平方」链（全域 13.488 ulp / 界 16），主机 / i64 孪生 / WGSL 三者逐字节相同，Apple M2 实卡 3 项；顺带修掉 `(!presence)` → `(~presence)` 这个让 shader 从未编译成功过的 WGSL 缺陷
- [v0.1.0](./v0.1.0.md) — 2026-12-31 — 水文河网 → 水面几何与 GPU 记录（`water_surface`）：整数水位/柱高/半宽换算、逐格四边形 + lattice 角点按值焊接（共享顶点索引相同、接缝差实测 0 mm）、ABI v1（顶点 16 B / strip 16 B / cell 记录 64 B / uniform 16 B）、workgroup 64 展开 256 顶点、四项预算差一即拒、Apple M2 实卡读回与主机孪生逐字节相同
- [v0.1.0](./v0.1.0.md) — 2026-12-31 — 水面几何接进可执行渲染图（`water_render_graph`）：单 raster pass `"water surface"` + `PassFlags::NEVER_CULL`，命令流恒为 `4 + N`（每条 strip 一条 `DrawIndexed`，顶点/索引绑定是帧不变量、按 `BufferId` 去重），颜色与深度一律 `Load`（叠加层不抹前序 pass），四维预算（draw / 唯一缓冲 / 顶点字节 / strip 字节）在建图前差一即拒，空水面 0 pass 的合法空图；null driver 10 项 + Apple M2 实卡读回 2 项（中心 `[0,0,255,255]`、四角仍是前序红、遮挡左半 `[255,0,0,255]` 而右侧照画）
- [v0.1.0](./v0.1.0.md) — 2026-12-31 — 帧级绘制计划驱动地形 indirect 绘制（`planet_terrain_plan_graph`）：一条 `MultiDrawIndirect` 直接读计划记录缓冲（`plan_counts[0]` 计数、offset 0、stride 20）、5 条命令与幸存者数无关、`INDIRECT_FIRST_INSTANCE`/`MULTI_DRAW_INDIRECT_COUNT` 能力门禁显式拒绝而非 fallback、零 host 回读（`staged_bytes = 0`）、空计划零 pass / 空清空计划一 pass 零命令、三项预算差一即拒、Apple M2 实卡逐 tile 与计划两条路径 0 差异像素
- [v0.1.0](./v0.1.0.md) — 2026-12-31 — 地形散布实例 GPU 剔除与 indirect 记录生成（`scatter_cull`）：两趟整数核（候选 64 线程 / 单线程组主序压缩）、两平面槽缓冲消除原地压缩别名、保守性半径余量 0.3751 与 -102/-102.3751 反例、四项预算差一即拒、Apple M2 实卡读回与金标孪生逐字节相同
- [v0.1.0](./v0.1.0.md) — 2026-12-30 — 风场姿态 GPU side-band（`scatter_wind_placement`）、行星地形 indexed draw 渲染图（`planet_terrain_render_graph`）、地形 LOD 过渡顶点 morph（`terrain_lod_morph`）
