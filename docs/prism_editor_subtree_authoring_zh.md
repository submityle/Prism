# Editor 显式 Outliner 子树复制与移动

本切片在通用 controller 结构事务上提供显式 row 的复制/重设父级入口。不把对象 Selection 等同于 row selection，不引入 gameplay、变换父子关系或自动引用猜测，也不代表完整 Editor 已验收。

## Controller API 与调用链

```rust,ignore
controller.object_supports_duplication(&item)?; // Result<bool, ControllerError>
controller.duplicate_rows(&[source_row])?;
controller.reparent_rows(&[source_row], Some(destination_row))?;
controller.reparent_rows(&[source_row], None)?; // 追加到根列表
```

完整公开入口包括：

- `object_supports_duplication(&self, item: &SelectionItem) -> Result<bool, ControllerError>`：借用指定对象自己的 root 和 registry，按 root schema name 查询 `ControllerObjectDuplicator`；typed 和 codec dynamic root 使用同一规则。缺失对象返回 `MissingObject`，缺少 policy 返回 `false`。不遍历全文档、不克隆根、不读反射字段、不调用复制回调，也不改变 revision、history 或 selection。这只是 schema capability，不保证 identity 分配、容量、预算、回调或最终候选准入成功。
- `duplicate_rows(&mut self, rows: &[OutlinerId]) -> Result<ControllerOutcome, ControllerError>`：以 Entity 身份分配规则复制显式子树并集。
- `duplicate_rows_with_identities(&mut self, rows: &[OutlinerId], identities: &BTreeMap<SelectionItem, SelectionItem>) -> Result<ControllerOutcome, ControllerError>`：宿主提供完整对象身份映射；Asset/SubObject 应使用此入口而非猜测身份。
- `reparent_rows(&mut self, rows: &[OutlinerId], parent: Option<OutlinerId>) -> Result<ControllerOutcome, ControllerError>`：只修改 row 拓扑及同级顺序。
- `ControllerAuthoringCommand::Duplicate(Vec<OutlinerId>)`、`Reparent { rows, parent }` 可用于宿主的结构命令工厂。当前 UI 直接调用上述 rows API，不额外注册命令 ID。

代码路径：`src/desktop_ui.rs` 接 retained hit/行事件和刷新；`src/desktop_ui/outliner_authoring.rs` 保存显式行来源、两步目的地状态和围栏；`src/controller/structure/duplicate.rs` 提供复制 policy/能力查询/事务；`src/controller/structure/reparent.rs` 提供移动事务；`src/controller/structure.rs` 负责最终候选、预算、原子发布及逆历史。上述路径均相对于 `pkg/prism_editor_app/`。

## 显式行交互

操作条位于既有 toolbar，以截短标签和完整 row ID 区分同名 alias，不占用虚拟化 Outliner 行。

1. 点击对象行或 group 行，建立明确的当前操作行。对象行仍遵循 Replace/Add/Toggle/Extend 的全局对象选择规则；group 行只改变本地行焦点，不修改全局 Selection 或 range anchor。点击 disclosure 仅折叠/展开，不取得操作行。
2. `Duplicate subtree` 复制该行及全部后代；不会将其他被选对象、同一对象的其他 alias 或 range 自动扩为操作范围。
3. `Move subtree` 固定源行，进入目的地选择模式。此时点击对象或 group 行只改变目的地，不重选全局对象、不替换源行；状态栏显示源和目的地 row ID。
4. `Move subtree here` 追加源子树到所选目的地末尾；自身/后代目的地禁用。`To root` 追加到根列表末尾。`Cancel` 或 Escape 取消移动并恢复已知源行焦点，不写文档历史。

没有显式行时禁用结构按钮；不以 `selected_outliner()` 返回的第一个 alias，也不以全局 Selection/anchor 猜测操作行。控制器 `outliner_anchor()` 表示 range anchor，不是选中行集合。当前 UI 一次只操作一个显式源子树；多源 API 不等于已有多行创作 UI。

复制成功后 controller 选中新对象，UI 清除本地行来源，因为 API 不返回复制 row map，不能据此猜测新的 alias。移动成功保留已知源行焦点。Undo/Redo 后清除本地行来源，要求重新显式选行；controller 自己仍恢复对应选择/primary/anchor 快照。

## 复制的真实语义

范围包含隐藏及折叠后代和纯 group 行。显式多源中祖先/后代重叠只复制一次；重复请求 ID 或不存在的 row 拒绝。每个不同对象只复制一次，范围内多个 alias 指向同一个新对象；范围外 alias 保持原样，不因对象相同而被复制。新源根追加到原 parent 的同级末尾，内部 parent 指向新 row，标签、expanded/visible 状态保留。

对象 root 必须显式注册 `ControllerObjectDuplicator::new(callback)`。回调接收源身份、借用 root 和完整 `ControllerDuplicationMap`，其 `object/row/objects/rows` 查询支持前向引用。映射外引用属于外部引用，应保留。回调须纯、受限、返回相同 schema 的独立根，不能产生外部副作用；controller 不解释普通数字字段是否为对象引用。policy 是宿主代码，不序列化为文件可执行内容。

`editor_scene_mesh_registry()` 已注册 mesh policy，克隆 positions、indices、matrix、visible；该 schema 没有需要重映射的对象引用。这是实际复制时有意发生的几何克隆，不是 capability 查询成本。不会自动平移副本，因此副本可与原网格完全重叠。通用复制 policy 不自动赋予其他 schema 场景渲染能力。

复制作为一个结构 history entry 发布。row/object/selection/history/revision 容量检查、schema/object validator 和已安装的文档预算任一失败，模型、选择、历史、revision 均不发布部分结果。成功分配使用会话身份高水位；失败不消耗高水位。复制将源 primary/anchor 在范围内的部分映射到新身份，其他情况由 controller 采用确定性遍历回退。

`scene.geometry_bytes` 是宿主 mesh profile/scene session 安装的 64 MiB 当前几何 payload 预算，包括隐藏网格。复制候选在发布前准入，但预算检查在复制回调生成候选根之后，不承诺避免超预算候选的临时几何分配；也不涵盖历史、候选或 GPU 的总内存。

## 移动、原子性与 no-op

`reparent_rows` 将多源请求归并为最上层子树，按原始树顺序追加到目的地末尾，不按请求顺序重排；隐藏/折叠后代一起移动。保留 row/object ID、root 内容、Selection、primary 和 range anchor，范围外 alias 不动。

这是 **row hierarchy only**：不修改 matrix，不产生变换继承，不换算 local/world transform，不赋予 group 变换、骨骼或 gameplay 含义。Outliner row 的可见性也不等同于 `EditorSceneMesh.visible`。

不存在/重复 row、不存在 parent、环或最终深度超限均原子拒绝。空 rows 仍验证目的地，再返回 no-op。已经位于相同 parent 末尾的请求也是 no-op，不增加 history/revision、不丢弃 redo。结束两步移动仍可能返回本地 UI changed，不表示 controller 模型发生变化。实际改变拓扑的事务及 Undo/Redo 使用正常结构历史。

## 输入与 stale 围栏

- 字段焦点/draft、IME、活动 controller gesture、panel pointer capture，以及 collection/panel 待发布写入都会阻止复制/移动及目的地选择。禁用的结构按钮仍消耗点击，拒绝时保留 draft/IME，不穿透为背景失焦。普通行导航仍沿用已有取消字段焦点语义，不能据此宣称所有导航都保留 draft。
- 目的地选择不更改对象 Selection；失败保留本地源/目的地及 controller 状态，允许取消或另选目的地。
- `controller_mut()` 清除本地行来源并标记旧绑定失效。shape 变化清除来源；两步移动期间 model revision 变化也取消待移动状态。Undo/Redo 清除来源，不自动套用恢复的 controller anchor。
- 旧 retained row、disclosure 或结构按钮坐标在 controller revision/绑定失效后只触发刷新并被消耗，不重新解释为新位置的行或新启用命令；用户需再次点击。结构事件自身也检查 stale 状态，不能只依赖按钮外观。

直接使用 controller 的宿主仍需自行处理其 UI draft/IME。controller 的能力查询是只读的，不代替编辑阶段围栏或最终事务校验。

## 性能边界

UI 的 `row_duplicate_supported` 只通过 children 遍历源子树，将 `SelectionItem` 借用去重，再对每个唯一对象调用 `object_supports_duplication`。不再调用 `document_objects()` 扫描全库，不克隆几何、不读取字段、不执行复制回调。当前 UI 便捷身份分配仅支持 Entity；包含其他身份的子树禁用复制，宿主可使用显式身份映射 API。

这不是无分配或常数时间检查：它分配临时遍历栈/去重集合，保留 Outliner、集合、对象及 registry 索引查找成本；不同 refresh 可以重复查询。相同 schema 不同对象可有不同 registry/policy，不能仅按 type name 全局缓存结果。

上述优化只约束 UI capability 查询。实际 duplicate/reparent 的候选构建、顺序恢复、完整树准入及历史仍可遍历全场景 row 元数据。结构事务推进 shape revision、清除字段增量日志；scene session 可走完整投影/资源同步，不承诺子树结构操作复用所有 GPU 资源。没有修改 scene session、GPU 或持久化格式。

## 验证状态与仍缺少的交互

`src/desktop_ui/outliner_authoring_tests.rs` 当前编写 15 项 retained-layout/API 回归（其中活动 controller gesture 用例需要 `desktop` feature），包括：

- 同名 alias 的精确行复制；group 的隐藏/折叠后代；Add/Extend 对象选择不扩大创作范围；复制 Undo/Redo。
- 两步移动到 group、移至根、选择/root 保持、移动 Undo/Redo；cycle 禁用、取消/Escape、深度失败原子性、no-op 保留 redo。
- 缺少 policy/来源的按钮状态、复制回调失败快照保持、draft/IME、gesture、stale 坐标和中途字段/结构变更围栏。
- 新增 typed/dynamic capability 查询：回调计数保持零、缺失身份报错、revision/history 不变。
- 新增同 schema 不同对象 policy：无关对象不支持不阻止当前 alias；包含不支持后代的另一 alias/group（含折叠状态）禁用；纯 group 无对象无需 policy。

本次只运行指定文件 rustfmt 和 diff whitespace 检查；**未运行 Cargo、测试、Clippy 或原生输入 E2E**，上述用例待主线统一编译/验证。既往 native smoke 仅呈现 3 帧，没有 input E2E，不能替代本切片的桌面交互验收，也不能将较早测试总数计作这些新增测试通过。

仍不包含多行源创作选择、拖放、插入到指定同级位置、复制自动位移、键盘快捷键/上下文菜单、任意 mesh 导入或项目引用编辑 UI。窄窗口、长 row ID、缩放和 native 输入路径仍待验收；操作条当前固定宽度，不承诺任意窗口尺寸可用。保存/重载沿用已有 document codec/session，宿主仍须提供 schema/policy，不能从文件推导可执行复制规则。
