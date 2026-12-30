# prism_scene 版本变更索引

按时间倒序列出 `docs/version/` 的版本变更文档，最新在上（CODE_RULES §5.2）。

| 版本 | 摘要 | 文档 |
|---|---|---|
| v0.10.0 | 交互选取层（消费空间索引，不重写 BVH）：`Picker` 提供 `pick_ray` / `pick_rect` / `drag_candidates`；射线复用 `SpatialIndex::raycast_where` 在遍历内过滤，返回精确有理参数、AABB 面法线、入射点与局部点（平局按 `InstanceRef` 全序）；框选把 4~6 个半空间组成的保守凸体与 AABB 判定，区分 `FullyInside` / `Partial` 且声明「可能多报、绝不漏报」（`Plane3` 全 `i128` 符号判定）；拖拽按精确平方距离升序、同距按全序、`snap_radius_mm` 闭区间；`PickFilter` = 实例路径前缀 + 调用方 `InstanceMasks` 位掩码（required/any/forbidden 取交集，实例本无层/标签）；候选/返回/工作量三预算 fail-closed 返回 `PickError` 而不截断；同输入两遍逐位相同 | [v0.10.0.md](v0.10.0.md) |
| v0.9.0 | 场景实例空间索引：以场景树（或子树）为单位对全部实例的世界 AABB 建确定性扁平 BVH（中位切分、排序键 `(centroid, InstanceRef)`），`query_aabb` / `query_sphere` / `interaction_range` / `raycast` 全整数裁决（射线用精确有理数参数，同距按 `InstanceRef` 全序），结果升序返回；与插入序无关（`same_index` 逐位比较）；`refresh` 规范重建（与从零 build 逐位相同）、`refresh_incremental` 集合不变时只 refit（`work == nodes`）；实例/节点/构建 work/查询结果四项预算超限即拒绝且不产部分索引，失败刷新保旧索引；`WorldBounds` 由调用方注入包围盒，不复制 transform 真相；`build_tree_index` / `build_instance_index` 接 `SceneTreeSpawn` / `SceneSpawn` | [v0.9.0.md](v0.9.0.md) |
| v0.8.0 | 稳定实体原地更新与 typed component 迁移：`update_instance_in_place` / `migrate_instance` / `update_scene_tree`；prepare(纯读)→apply(构造上不失败) 两段，迁移函数失败即世界零改动；`InPlace` / `Migrated` / `Rebuilt` 三类结果计数与逐树明细；结构不匹配一律显式拒绝，重建只在调用方声明 `CandidateKind::Rebuild` 时发生；prepare/apply 两段另作为独立入口暴露（`prepare_scene_tree` / `apply_prepared_scene_tree` / `PreparedSceneTree` / `UpdateRequest::candidates`），供上层事务在写第一列之前零写入地验证整批、再统一落地（两段之间不得插入可重入世界改动） | [v0.8.0.md](v0.8.0.md) |
| v0.7.0 | 实例变体级联刷新：`ResolvedTemplate` / `NestedResolver` 一次解析、多棵同模板树复用；`CascadeScope` 三级判定；`variant_targets` 只挑出实例状态偏离的树；`refresh_cascade_tree(s)` 批量原子发布、跨树共享 budget 并在 stage 前 fail-closed | [v0.7.0.md](v0.7.0.md) |
| v0.6.0 | stage-only 嵌套树原语：`stage_nested_tree` / `stage_nested_replacement` + `NestedTreeStage::commit` / `discard`；`replace_nested_typed` 与 `reload_invalidated_nested_trees` 改为内部复用该原语；`SceneTreeSpawn::instance_count`、`abandoned_nested_stage_leaks` 泄漏计数 | [v0.6.0.md](v0.6.0.md) |
| v0.5.0 | PRST 模板列借用视图：`TemplateView` / `decode_template_view` / `spawn_from_view`；`decode_template` 与 `decode_plan` 退化为视图的 owned 物化薄封装；`InstantiateError` 新增 `InvalidTemplate` | [v0.5.0.md](v0.5.0.md) |
| v0.4.0 | crate-local 可执行契约：事务化 typed 实例化、override replay、nested typed scene、residency 调度、PRST/PMNF codec、reload plan、PRSI v1 scene snapshot | [v0.4.0.md](v0.4.0.md) |
| v0.2.0 | 历史快照：M0+M1+M2 垂直切片（plan 校验、确定性 remap、列物化、override 校验） | [v0.2.0.md](v0.2.0.md) |
