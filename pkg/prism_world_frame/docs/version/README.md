# prism_world_frame 版本变更

按时间倒序。新增版本追加在顶部，历史条目不改写（`docs/CODE_RULES.md` §5.2.4）。

- [v0.1.0](./v0.1.0.md) — 2026-12-31 — 世界帧编排器：七位置固定次序、五维预算逐维先检后做、结构化失败策略（stage/cause/rollback/recovery）、确定性报告；模拟/物理/驻留三个适配器
- [v0.1.0](./v0.1.0.md) — 追加 — 地形写回与重建阶段（`WorldFrameStage::Region`，第 4 位置）：侵蚀 delta → `prepare`/`apply` → `rebuild_regions`，申报即真实的三源 work 记账、首变更前 fail-closed 预算、`pending` 续跑一帧收敛、帧级回执与诚实的 rollback 取值
