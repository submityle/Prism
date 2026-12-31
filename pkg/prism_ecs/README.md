# prism_ecs

确定性、可落的 ECS 核心 crate（`no_std + alloc`，默认 `std`）。工作区成员，见仓库根
`docs/ARCHITECTURE.md` 与 `docs/CODE_RULES.md`。

## 组成

| 模块 | 职责 |
|---|---|
| `archetype` / `world` | 表式与稀疏集式存储、实体分配、结构变更 |
| `component` | `Component` trait、`ComponentId`、`Components` 类型注册表 |
| `component_hooks` | 组件生命周期钩子（插入 / 移除 / 覆盖） |
| `component_codec` | 组件的规范化编码钩子与类型擦除编解码表（唯一编码，见 `docs/component_codec_design_zh.md`） |
| `bundle` / `query` / `change` | 批量生成、查询迭代、变更检测 |
| `reflect_bridge` | 反射注册桥（`feature = "reflect"`，注册即自动获得编解码） |
| `reflect_archive` | 反射归档（`feature = "serialize"`） |

## 测试

测试体一律在 `text/unit/`，由 `src/lib.rs` 末尾的 `#[path]` 声明挂载（`CODE_RULES` §8.3）。
本 crate 的 `src/` 下仍存有历史遗留的内联 `#[cfg(test)] mod xxx_tests;`，属既有状态。

```text
cargo test -p prism_ecs                       # 1140 passed / 0 failed / 11 ignored（26 binary）
cargo test -p prism_ecs --features reflect    # 1177 passed / 0 failed / 12 ignored
```

## 文档

- 设计文档：`docs/component_codec_design_zh.md`
- 版本变更：`docs/version/README.md`（最新 `v0.1.0`）
