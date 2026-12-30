# 场景模板桥接：从 owned 解码切到借用列视图

日期：2026-12-31。状态：**SHIPPED**（`scene_templates` 桥接的借用直达、显式 owned 回退计数、端到端 mmap 列零拷贝证据）。

本页补上 `docs/prism_scene_design_zh.md` M4 条目「runtime bridge 仍解码为 owned columns，不能宣称端到端 mmap 列零拷贝」的缺口。`prism_scene` 侧的 `TemplateView<'a>` / `decode_template_view` 未曾改动，本次只改 `prism_world_runtime` 的桥接取字节方式与交付形状。

## 为什么需要闭包作用域

`prism_asset_container::CellPayload::as_bytes(&self) -> &[u8]` 是**借用**接口：映射窗口的自引用由 `MappedRangeSource`（`Arc` 持有 mmap）在容器 reader 内维持，桥接层拿不到能把 `&[u8]` 提升成 `'static` 的所有权。因此借用视图的生命周期上界是「一次加载调用」，表现为：

```text
manifest + overlays ──▶ entry_payload ──▶ CellPayload
                                              │  as_bytes()
                                              ▼
                                   decode_template_view → TemplateView<'_>
                                              │  FnOnce(SceneTemplateBody<'_>)
                                              ▼
                                    调用方在闭包内完成实例化
```

桥接因此提供 `with_scene_template_body(manifest, overlays, route, migrations, stats, visit)`：`visit` 是 `FnOnce(SceneTemplateBody<'_>) -> Result<R, E>`，借用只活在闭包体内。**没有任何 unsafe**：`CellPayload`、`MmapRangeSource::mapped_bytes`、`decode_template_view` 全部是安全 API，`SceneTemplateMappedSpan` 里的地址来自 `source.mapped_bytes().as_ptr() as usize`（取地址转整数，不解引用）。

需要跨加载持有结果时只有一条路：`SceneTemplateBody::into_owned()`（借用分支即 `TemplateView::to_template()`，每列恰好拷一次），或直接调用既有的 owned API `load_scene_template` / `load_scene_template_with_migrations`。

## 借用与回退的分界

一次成功的路由加载**恰好**记入 `borrowed_hits` 或 `owned_fallbacks` 之一：

| 条件 | 交付形状 | 计数 |
| --- | --- | --- |
| 载荷是 `CellPayload::Mapped`（raw entry 或恒等窗口的块压缩）**且** `metadata.schema == SCENE_TEMPLATE_SCHEMA` | `SceneTemplateBody::Borrowed(&TemplateView)` | `borrowed_hits += 1` |
| 映射窗口存在但 schema 需要语义迁移（`metadata.schema < SCENE_TEMPLATE_SCHEMA`） | `Borrowed` 不可能：迁移要改列内容 | `owned_fallbacks`/`migration_fallbacks += 1` |
| 载荷是 `CellPayload::Shared`（真正解码过的压缩 chunk） | `Owned(SceneTemplate)` | `owned_fallbacks`/`compressed_fallbacks += 1` |
| 后端无映射能力（memory reader、range reader、v1 容器） | `Owned(SceneTemplate)` | `owned_fallbacks`/`memory_fallbacks += 1` |

回退原因按 `Migration > Compressed > Memory` 优先级判定，三者互斥且**划分** `owned_fallbacks`（单元测试里逐条断言分区和等于总数），所以「静默变成 owned」不存在：调用方拿到的一定是显式枚举分支，`stats` 里一定有一笔对应计数。

`SceneTemplateBody` 另外暴露 `is_borrowed/guid/schema/entity_count/column_byte_len/into_owned`；`SceneTemplateBodyError<E>` 把路由错误 `Load(SceneTemplateLoadError)` 与访问者错误 `Visit(E)` 分开，访问者失败不会污染级联语义。

## 校验保留清单

零拷贝只改了「字节怎么到手」，一条校验都没有跳过（`verify_routed_identity` 对两条路径共用）：

1. `manifest.metadata(guid)` 取路由元数据；
2. `kind == SCENE_TEMPLATE_KIND`，否则 `Kind { expected, actual }`；
3. `0 < metadata.schema <= SCENE_TEMPLATE_SCHEMA`，否则 `Schema { expected, actual }`；
4. `reader.entry_info(guid)` 的 `raw_len <= max_payload_bytes`，否则 `PayloadTooLarge { actual, limit }`（预算检查在取字节**之前**）；
5. `entry_payload` 内部自带路由解析与 blake3 校验（owned/mapped 两条后端路径都校验）；
6. `payload.len() == raw_len`，否则 `TemplateCodecError::Truncated`（映射窗口恒等于 raw 长度，压缩 chunk 解码后亦然）；
7. 解码器自身校验：magic/version/尾随字节 + `TemplateView::validate()` 的全量结构/语义校验（借用分支由 `decode_template_view` 在结尾调用，owned 分支由 `decode_template` 调用）；
8. 载荷 schema 与路由 schema 一致，否则 `PayloadSchemaMismatch { route, payload }`；
9. 载荷 guid 与路由 guid 一致，否则 `GuidMismatch { route, template }`；
10. 依赖闭包：路由 `hard_dependencies ∪ optional_dependencies`（排序去重）与模板 `deps` 逐项相等，否则 `DependencyMismatch`；
11. 迁移（仅 owned 分支）：`SchemaMigrationRegistry::migrate`，错误保留 `Migration(SchemaMigrationError)`。

## 可观察统计

`SceneTemplateLoadStats`（`Copy`，可跨批累计，`reset()` 清零点）：

- `borrowed_hits` / `owned_fallbacks` —— 交付形状；
- `compressed_fallbacks` / `memory_fallbacks` / `migration_fallbacks` —— 回退原因分区；
- `decoded_bytes` —— 交给解码器的载荷字节；
- `column_bytes` —— 解码器产出的列字节（借用与 owned 都记，等于 owned 路径的列总长）；
- `last_mapped_span: Option<SceneTemplateMappedSpan>` —— 最近一次**碰过映射载荷**的窗口（借用或迁移都记），字段 `base/offset/len` 与 `start()/end()/contains(address)`，全部安全整数运算。

`is_zero_copy()` 定义为 `borrowed_hits > 0 && owned_fallbacks == 0`，故意不接受「零回退但也没借用」的空跑。

## 端到端证据

`text/unit/scene_template_borrow.rs`（`scene_templates`，6 个测试）覆盖非映射后端与错误面：memory reader 一次加载 = `borrowed 0 / owned 1 / memory 1`、`decoded_bytes == payload.len()`、`column_bytes == 16`、`last_mapped_span == None`；访问者拿到 `Owned` 且 `into_owned()` 往返一致；访问者报错变成 `BodyError::Visit`；kind/schema/预算/依赖/guid 五种校验各自仍显式报错且 `stats` 不被写脏；`b"NOPE"`、截断尾字节、空载荷三种乱码 fail-closed 返回 `Template(_)` 且不 panic；`reset()` 与 span 的 `start/end/contains` 边界（`0x1040..0x10C0` 半开区间）。

`text/unit/scene_template_mmap_borrow.rs`（`scene_templates + asset_container_mmap`，4 个测试）是真容器证据：`ChunkPlanner` + `ContainerWriter::finish_with_chunk_compression(Codec::Raw)` 写临时 `.prism`，`ContainerReader::from_mmap_file` 映射后

- `borrowed_hits == 1`、`owned_fallbacks == 0`、`is_zero_copy()`；
- `last_mapped_span.base % 4096 == 0`（页对齐）、`span.len == payload.len()`；
- `column.bytes.as_ptr() as usize - span.start()` **等于**该列 blob 在载荷里的编码偏移（`payload.windows(len).position(..)`），即列字节落在映射窗口内而不是副本；
- 同一容器第二次借用加载得到**同一指针**（同一映射），而 owned API 的 `blob.as_ptr()` 不同 —— 恰好一次拷贝；
- `TemplateView::plan.to_plan() == 既有的 owned SceneTemplate.plan`（`InstantiationPlan` 派生 `PartialEq/Eq`），并逐位比较列字节与按 8 字节行布局解出的字段值（`[11, 22]`）。

压缩与迁移两条回退各有独立证据：`Codec::Deflate` chunk → `compressed_fallbacks == 1`、`borrowed 0`、`span None`；payload schema 1 + `metadata.schema` 1 + 注册 v1→v2 迁移 → `migration_fallbacks == 1`、`borrowed 0`、且 `last_mapped_span.is_some()`（映射确实被触碰，只是必须落 owned）。

> 说明：组件值的最终落盘（`materialize_plan` / `world.get::<T>`）在本 crate 的单测里不可达——`prism_reflect` 不是 `prism_world_runtime` 的 dev-dependency，而 `Cargo.toml` 不在本次写集。列字节逐位相等 + `InstantiationPlan` 相等即等价证明（`spawn_*_view` 对任何带列的计划都会返回 `InstantiateError::TypedSpawnRequired`，列字节本来只能经 materializer 消费）。

## feature 基线（同一隔离 target，`--offline`）

| 命令 | 结果 |
| --- | --- |
| `cargo test -p prism_world_runtime` | 205 passed |
| `... --features tasks` | 224 passed |
| `... --features asset_container_mmap` | 218 passed（lib）+ 5 passed（`cell_payload_zero_copy`） |
| `... --features scene_templates` | 240 passed（234 既有 + 6 新增） |
| `... --features asset_container_mmap,scene_templates` | 245 passed（lib）+ 5 passed |

`cargo fmt -p prism_world_runtime -- --check` 干净。`cargo clippy ... -D warnings` 仍有 7 处**既有**诊断（`decoded_scene_host_tests.rs:15` 的 `unusual_byte_groupings`、`scene_template_provider.rs:373/374` 的 `collapsible_if`、`:404` 与 `:893`/`:916` 的 `result_large_err`、`lib.rs:1412` 的 `too_many_arguments`），本次未修；新增函数对既有 `SceneTemplateLoadError` 的 `result_large_err` 以函数级 `#[allow]` 显式标注原因。

## 未完成边界

- 跨 crate 文档仍写着「bridge 尚未切到借用路径」：`docs/prism_scene_design_zh.md:929/937/1133/1158/1168`、`pkg/prism_scene/docs/version/v0.5.0.md:47`、`docs/prism_engine_design_vs_ue_unity_godot_zh.md:576`。这些文件不在本次写集，需由对应所有者更新。
- `SceneTemplateCache` 的缓存槽仍存放 owned `SceneTemplate`（缓存是跨调用状态，借用无法存活）；借用收益体现在「每次加载少一次载荷 Vec 拷贝 + 少一次列拷贝」，而不是缓存本身零拷贝。
- 迁移路径必须 owned：`SchemaMigration` 契约是改 `SceneTemplate`，未提供零拷贝迁移视图。
