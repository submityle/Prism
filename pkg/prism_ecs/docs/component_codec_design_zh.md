# 组件规范化编码钩子设计（prism_ecs）

- 版本：v0.1.0
- 适用引擎：`prism_ecs`（默认 features 即含核心部分；反射派生路径需 `feature = "reflect"`）
- 状态：SHIPPED（`pkg/prism_ecs/text/unit/component_codec.rs` 21 项测试、`pkg/prism_scene/text/unit/edit_log_world_replay.rs` 17 项测试全绿）

本文讲一件事：怎么让一个 ECS 组件值拥有**唯一**的字节表示，从而让 `prism_scene` 的编辑记录（`edit_log`）里的 `EditOp::Value` 载荷可以真正写进一个活的 `World`，并在重放之后与原世界**逐组件逐字节**比对。

入口在 `pkg/prism_ecs/src/component_codec.rs`；钩子是 `Component` trait 上带默认实现的一个方法。**既有行为与 ABI 一律不变**：没有实现钩子的组件，编码能力与加入本模块之前完全相同。

## 1. 问题

在本次切片之前，`prism_ecs::Component` 只有两个项：`const STORAGE` 和 `fn install_storage_glue`。这两者描述的是「值放在哪、怎么搬」，不是「值是什么」。后果直接落在 `prism_scene` 侧：

- `edit_log` 的 `EditOp::Value` 只能把组件值当**不透明字节**（`forward: Option<Vec<u8>>`），因为记录层没有资格假设任何组件的线格式——它甚至不知道某个类型是否有线格式。
- 于是「重放等价」只能在**纯数据层**证明：`replay(基线, 记录) == 终态` 里的终态是一个 `SceneEditState`（四个 `BTreeMap`），不是 `World`。这条证明很强（逐字节相等、且解码时反向校验唯一性），但它绕过了 ECS：它没有证明「同一份记录重放到真实世界之后，世界里的组件值与我手上的字节一致」。
- 用 `World` 当重放目标的障碍是**类型擦除**：`World::insert` 需要 `T: Component`，而记录里只有 `u64` 组件 id 与一串字节。缺的正是一张「id → 能把这些字节变成值 / 能把这个值变成字节」的表。

`ComponentCodec` 就是这张表，`encode_canonical` 就是让类型可选地进入这张表的那一个钩子。

## 2. 钩子形态：值级、可选、默认关闭

```rust
pub trait Component: Send + Sync + 'static {
    const STORAGE: StorageType = StorageType::Table;

    #[inline]
    fn install_storage_glue(_components: &mut Components, _id: ComponentId) {}

    /// 该值的规范化编码；`None` 表示「本类型不声明可编码」。
    #[inline]
    fn encode_canonical(&self) -> Option<Vec<u8>> {
        None
    }
}
```

三个决定：

1. **默认实现返回 `None`，不是返回空 `Vec` 也不是 panic。** 现有 `Component` 实现（全仓数百个）一行不改即编译通过、行为不变。空 `Vec` 会被读成「这个值是零字节」，是一个合法的、会被写进记录的答案，灾难性的错；`None` 才是「没有答案」。这与既有 type-erased 钩子（`snapshot_hash: Option<SnapshotHashFn>`、`shared_box: Option<SharedBoxFn>`）同一套约定：能力是**可选字段**，不是必选动作。
2. **签名是值级 `&self`，不是类型级。** 编码只依赖值本身，不依赖世界、实体或上下文。这一点是唯一性的前提：同一个值在任何世界、任何时刻、任何调用顺序下都必须给出同样的字节。任何需要上下文的编码（例如把实体句柄写进步长）都必须留在记录层做映射（见 `prism_scene::edit_log_world_replay::WorldBindings`），不能混进组件编码。
3. **未声明状态是「不在记录的定义域内」，不是错误。** `encode_entity` 对「该实体没有这个组件」返回 `Ok(None)`，对「有组件但无法编码」返回 `Err(NotEncodable)`。两者严格区分：前者的语义是「这个槽位不存在」，后者是「这个槽位存在但我给不出唯一表示」。若把后者也返回 `Ok(None)`，重放侧会把一个存在且重要的槽位读成「该删掉」，静默丢失数据。

`Components` 上新增 `pub(crate) codecs: Vec<(ComponentId, ComponentCodec)>` 字段（结构体字面量只有 `Components::new()` 一处，同步初始化 `Vec::new()`，零分配、零尺寸敏感路径）。

## 3. 唯一编码规则

一条铁律：**同一值只有一种字节表示**。它不是靠解码器宽容实现的，而是靠一次反向检查**强制**出来的：

```
decode(bytes) -> value
encode(value) -> candidate
candidate == bytes  ?  Ok : Err(NonCanonical { offset: first_difference(bytes, candidate) })
```

具体规则：

1. **编码是值的纯函数。** 不含 padding、不含未初始化字节、不含指针/时间戳/哈希种子/遍历序。反射派生路径因此只接受 `to_canonical_binary`（见 §4），不接受「结构体内存按 `size_of` 直接搬」——后者会把 padding 泄漏进记录，同一个值在两个编译单元里就可能出现两种字节。
2. **解码必须复原原值。** `decode(encode(v)) == v`，逐字段相等（由反射层的 `from_reflect` 保证；手写解码器由测试固化）。
3. **不信赖解码器的严格度，只信赖重编码比较。** 解码器可以宽容（例如手写 4 字节解码器只读前 4 字节，忽略尾巴），此时多余字节会在重编码比较里暴露成 `NonCanonical { offset: 4 }`；解码器也可以严格（`prism_reflect::from_binary` 拒尾随字节），此时同一份输入直接报 `Malformed`。两种拒绝都是拒绝，**没有任何路径把非规范输入变成值**。这个差别是两条真实测试固化下来的行为，写在这里以免读者以为是二选一。
4. **拒绝要有位置。** `NonCanonical` 带 `offset`（`first_difference`：公共前缀长度，前缀关系时取较短长度），`Malformed` 与 `TypeMismatch` 带组件 id。调用方能报「第 21 字节不对」，而不是「解析失败」。
5. **不做版本协商、不做兼容解析。** 格式演进只能在解码器里显式处理旧字节，不能靠「先猜一版」——否则同一串字节会有两个合法解释，唯一性立刻失效。

错误类型（手写 enum + `Display` + `core::error::Error`，沿用 crate 既有风格，不引入 `thiserror`）：

```rust
pub enum CanonicalCodecError {
    Unregistered { component: ComponentId },
    NotEncodable { component: ComponentId },
    TypeMismatch { component: ComponentId },
    Malformed { component: ComponentId },
    NonCanonical { component: ComponentId, offset: usize },
    DeadEntity { entity: Entity },
}

pub enum CanonicalDecodeError { Malformed, NotEncodable }
```

`CanonicalDecodeError` 不带组件 id，因为解码器是**每个类型一份**、天然知道自己在解什么；id 由 `ComponentCodec` 在包装层补上，避免每个手写解码器重复搬运一个它不关心的数字。

## 4. 与模板列编码的同源性

模板列（`prism_scene` 的 `TemplateEncoderRegistry::register_reflect_binary`）把组件值写成 `prism_reflect::to_binary(value)`；对应的读侧 `MaterializerRegistry::register_reflect_binary` 用 `from_binary` 解析。本模块的反射派生路径用的是**同一个格式的同一个解析器**：

| | 模板列 | 本模块（反射派生） |
|---|---|---|
| 写 | `to_binary(&dyn Reflect)` | `to_canonical_binary(&dyn Reflect, CanonicalLimits::default())` |
| 读 | `from_binary(bytes, &types, type_info)` | `from_binary(bytes, &types, type_info)` |
| 格式 | PRB1（magic `PRB1` + version 1 + root stable id + 节点树） | 同左，逐字节相同 |

两者只在**规范化强度**上不同，而 `to_canonical_binary` 是 `to_binary` 的严格化：

- map 的键、set 的元素按 canonical 节点字节排序，排序后出现碰撞直接拒绝（`DuplicateMapKey` / `DuplicateSetElement`），因此「先用后加」与「先加后用」写出同一串字节；
- 负零归一为正零（`-0.0` → `0.0`），否则同一个数学值有两种位模式；
- 非有限浮点（NaN / ±∞）拒绝（`NonFiniteFloat`），否则「一个值」本身没有稳定字节。

因此对**不含 map/set、不含负零、不含非有限浮点**的值，两条路径的字节**完全相同**——这就是「同源」的可执行含义，由两条测试固化：

- `pkg/prism_ecs/text/unit/component_codec.rs::reflect_derived::reflect_registration_derives_a_codec`：`to_binary(v) == to_canonical_binary(v)`；
- `pkg/prism_scene/text/unit/edit_log_world_replay.rs::component_payload_matches_the_template_column_spelling`：世界编码出来的记录载荷逐字节等于 `to_binary(v)`。

对**含 map/set** 的值，两条路径会分叉，而且这是刻意的：模板行由调用方按自己的字段序写，行内不保证「同值一种写法」（`to_binary` 保留插入序）；记录载荷必须是唯一的。文档层面必须说清这一条，否则「记录载荷等于模板行」会被误当成对任意值成立的不变量。

还差一维：模板行**有固定宽度**（`RowLayout`），记录载荷**没有**。记录侧因此不存行宽，也不要求载荷填满某个宽度；`RowFailure::Width` 那一类错误在记录侧不存在。这也是为什么本模块不把 `RowLayout` 搬进 `prism_ecs`：行宽是物化/导出的 ABI，不是组件值的属性。

## 5. 反射派生路径：注册即得到编解码

`World::register_reflect_component::<T>()` 的 bound 是 `T: Component + Reflect + FromReflect + GetTypeRegistration + Clone`，本次**一个字都没加**：`GetTypeRegistration::type_info()` 已经给出 `&'static TypeInfo`，`from_binary` + `T::from_reflect` 就够解码，不需要 `Typed`。

```rust
// pkg/prism_ecs/src/reflect_bridge.rs，register_reflect_component 末尾
crate::component_codec::install_reflect_codec::<T>(self.components_mut(), component);
```

`install_reflect_codec` 的语义：

- 若该组件**已有** codec（手写注册过），**直接返回 `false` 并保留手写的**。理由：手写编解码是作者对该类型线格式的显式决定（可能是模板正在用的紧凑布局），反射派生是兜底；兜底覆盖显式决定会让「模板能读、记录读不了」变成「两边都变了」。
- 否则构造一份**局部** `TypeRegistry`（`TypeRegistry::new()` + `register::<T>()`），包进 `Arc`，`encode` / `verify` / `apply` 三个闭包各持一份 `Arc::clone`。代价是每个已注册反射组件一个 `TypeRegistry`（只含这一个类型，几十字节级 + `T` 的 `TypeInfo`）；收益是解码不依赖 `World` 的可变借用，且不可能因为「后来注册了别的类型」而改变已有组件的解码结果。`feature = "serialize"` 下 `ReflectRegistry` 里已有共享 `TypeRegistry`，但 `reflect` 而无 `serialize` 时那个字段根本不存在，故不共享——一致性比省几十字节重要。

反射派生路径的两个现实限制（已写进模块文档）：`to_canonical_binary` 的默认限额是 1 MiB / 64 层 / 65536 元素 / 65536 节点，超限映射成 `NotEncodable`（记录层不区分「太大」与「无表示」，因为两者对重放都是「这个值进不了记录」）；浮点组件只要可能取 NaN，就必须自己实现钩子决定策略，否则运行时才在编码那一刻失败。

## 6. 类型擦除与注册表

`ComponentCodec` 是 `Clone` 的（5 个 `Arc<dyn Fn … + Send + Sync>`），公开方法与内部闭包同名：

```rust
impl ComponentCodec {
    pub fn component(&self) -> ComponentId;
    pub fn encode_value(&self, value: &dyn Any) -> Result<Vec<u8>, CanonicalCodecError>;
    pub fn encode_entity(&self, world: &World, entity: Entity)
        -> Result<Option<Vec<u8>>, CanonicalCodecError>;
    pub fn verify(&self, bytes: &[u8]) -> Result<(), CanonicalCodecError>;
    pub fn apply(&self, world: &mut World, entity: Entity, bytes: &[u8])
        -> Result<(), CanonicalCodecError>;
    pub fn remove(&self, world: &mut World, entity: Entity) -> bool;
}

impl Components {
    pub fn register_canonical_codec<T: Component>(
        &mut self, decode: CanonicalDecodeFn<T>,
    ) -> Result<ComponentId, CanonicalCodecError>;
    pub fn canonical_codec(&self, id: ComponentId) -> Option<&ComponentCodec>;
    pub fn canonical_codecs(&self) -> impl Iterator<Item = &ComponentCodec> + '_;
    pub fn canonical_codec_count(&self) -> usize;
}

pub type CanonicalDecodeFn<T> = fn(&[u8]) -> Result<T, CanonicalDecodeError>;
```

设计要点：

- **解码器是 `fn`（函数指针），不是 `dyn Fn`。** 它必须在 `no_std + alloc` 下可存、可比较、无分配、无捕获——捕获上下文会让「同一个 codec 在不同实例上行为不同」，唯一性就没了。需要常量参数的解码器请用 `fn` + 常量，或用反射派生路径。
- **`apply` = `verify` + `insert`，顺序固定。** 只有重编码比较通过后才 `world.insert`，所以被拒的载荷零写入（`rejected_apply_leaves_the_world_untouched` 固化）。`DeadEntity` 是 `insert` 返回 `false` 的唯一来源，显式报出而不是静默丢弃。
- **注册表有序、无哈希。** 追加后按 `ComponentId` 排序，查询二分。迭代顺序是 id 升序，因此「按世界编码出的记录载荷顺序」是确定性的——`prism_scene` 侧的 `state_from_world` 直接依赖这一点。
- **后注册覆盖先注册。** 同一类型重复注册（例如先手写、后想换实现）是显式替换，不是错误；返回的 `ComponentId` 不变。

## 7. 失败路径与零改动

| 失败 | 时机 | 世界状态 |
|---|---|---|
| `NotEncodable`（反射层拒绝 NaN/超限） | `encode_*` | 未触碰（只读） |
| `Malformed` / `NonCanonical` | `verify`，`insert` 之前 | 零写入 |
| `TypeMismatch`（codec 与载荷类型不符） | `decode` | 零写入 |
| `DeadEntity` | `apply` 的 `insert` 返回 `false` | 零写入（实体本就不在） |
| `Unregistered` | 查表 | 未触碰 |

`prism_scene` 侧把这条纪律再推一层：`prepare_state_apply` 在 `&World` 上把绑定、组件 id、预算、规范性和**全部**写入验证完，返回 `PreparedStateApply`；只有 `apply(self, &mut World)` 才拿可变借用。因此「构造失败后 `World::entity_count()` 复原」在类型层面成立，测试只是把这条事实钉住（`unbound_instance_is_refused_before_any_write`、`dead_entity_is_refused`、`budget_refusal_leaves_the_world_untouched`、`noncanonical_payload_is_refused_at_its_first_differing_byte`）。

## 8. 未完成边界

1. **`ComponentId` 不跨运行稳定。** 它是注册顺序的稠密下标。记录里的 `component: u64` 只在「写记录与读记录用的是同一份注册表」时有效；跨进程/跨版本需要一层名字或 `StableTypeId` 映射，本切片**没有做**（`prism_scene` 侧因此把组件 id 当不透明数字搬运，从不反查名字）。
2. **解码器看不到 `World`。** 这是刻意的（见 §6），代价是「需要世界才能解码的值」（例如指向实体的句柄需要重映射）无法直接进记录。这类值要么在记录层存 id 再在重放时查 `WorldBindings`，要么不声明可编码。
3. **只覆盖组件值。** override 集合、实例结构增量、变体锚点都不是组件字节，`edit_log_world_replay` 把它们计进 `ApplyReport::skipped_entries` 交给场景层，不静默丢弃也不越权写世界。
4. **不做实体生命周期。** 重放不会 `spawn` 一个未绑定的 `instance` id；`WorldBindings` 只回答「这个 id 在这里叫哪个实体」，缺绑定就报 `UnboundInstance`。
5. **不是通用序列化层。** 没有稳定性承诺之外的版本号、没有自描述 schema、没有向后兼容承诺。记录层自己的帧（`PWED`）才有版本号。
6. **`prism_ecs` 缺 `docs/` 与 `README.md` 的历史欠账，本切片只补了 `docs/`（设计文档 + version）与 `README.md` 骨架**；`src/` 下大量内联 `#[cfg(test)] mod xxx_tests;` 仍违反 `CODE_RULES` §8.3，属既有状态，本切片新增测试一律放 `text/unit/`。

## 9. 可执行证据

全部命令在仓库根执行，环境 `CARGO_TARGET_DIR=/private/tmp/prism-t-ecc CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2`，一律 `--offline`：

| 命令 | 结果 |
|---|---|
| `cargo test -p prism_ecs` | **1140 passed / 0 failed / 11 ignored**（26 个 test binary），基线 1123 ⇒ **+17** |
| `cargo test -p prism_ecs --features reflect` | **1177 passed / 0 failed / 12 ignored**（含 `component_codec::tests` 21 项 = 17 核心 + 4 反射派生） |
| `cargo test -p prism_scene --features materialize` | **419 passed / 0 failed / 1 ignored**（lib）+ doctest **2 passed**，基线 402 ⇒ **+17** |

`cargo fmt -p prism_ecs -p prism_reflect -p prism_scene -- --check` 退出 0。

## 10. 多维质量评估（§12）

| 维度 | 结论 | 依据 |
|---|---|---|
| 性能 | 编码一次分配（`Vec`）；注册表是排序 `Vec` + 二分，零哈希；解码路径多一次重编码（唯一性的代价，显式选择） | `canonical_codec` 二分；反射路径的 `TypeRegistry` 每组件一份、构造期一次 |
| 效果 | 同值同字节、异值异字节、非规范输入必拒；真实 `World` 往返逐字节相等 | `same_value_encodes_to_same_bytes` / `different_values_encode_to_different_bytes` / `padded_input_is_rejected_as_non_canonical` / `reflect_derived::derived_codec_round_trips_across_worlds` |
| 易用性 | 一个默认 `None` 的钩子 + 一个 `register_canonical_codec` 调用；反射类型注册即得编解码，无需额外动作 | 全 `pub` 项带 `///`；`CanonicalCodecError` 每个变体文档写明触发条件 |
| 易维护性 | 与模板列共用 PRB1 与 `from_binary`；`no_std + alloc`；错误手写 enum 与 crate 既有风格一致 | 零新依赖；`Component` trait 只加一个带默认实现的项 |
| 易拓展性 | 新类型 = 一次 `register_canonical_codec` 或一次 `register_reflect_component`；want 换实现 = 重复注册（后者胜） | `install_reflect_codec` 手写优先 |
| 易迭代性 | 既有 5 个文件全部是**纯追加**（`git diff --stat`：71 insertions, 0 deletions），既有 1123 + 402 项测试一字未改 | `git diff --stat` |
| 健壮性 | 全 `Result`；`apply` 先验证后写；退化路径（无编码器/坏字节/死实体/超预算）全部显式错误，零静默丢数据 | §7 表 |
| 安全 | 生产代码零 `unsafe`、零 `unwrap/expect/panic!/todo!/unimplemented!/println!`；解码器不捕获上下文 | `grep` 检查；测试内亦不用 `panic!` |

### 10.1 取舍记录

- **值级钩子 vs 类型级注册函数**：选值级。类型级注册会让「同一个类型在不同世界注册不同编码」成为可能，唯一性就不再是类型的性质，而是调用顺序的性质。
- **默认 `None` vs 默认「按内存字节」**：选 `None`。按内存字节会把 padding 与未初始化字节写进记录，同一个值在不同编译单元可以有两种字节，且这种 bug 只在跨模块比对时才暴露。
- **反射派生用 `to_canonical_binary` vs `to_binary`**：选 canonical。模板行用 `to_binary` 是因为它的读者是同一个二进制里的物化器；记录要跨进程重放，必须对 map/set 序与负零有唯一答案。
- **解码器 `fn` vs `Box<dyn Fn>`**：选 `fn`。可捕获上下文的解码器能让「同一个 codec 两次调用给出不同值」，而这条不变量是整个模块存在的理由。
- **反射 codec 共享 `ReflectRegistry` 的 `TypeRegistry` vs 每组件一份**：选每组件一份。共享在 `reflect` 而无 `serialize` 时不可用，且会让「后注册类型」影响已有组件的解码；一致性优先。
- **`prism_scene` 侧改 `edit_log.rs` 内部 vs 新模块**：选新模块（`edit_log_world_replay.rs`）。`edit_log.rs` 只追加了一个 `SceneEditState::values()` 只读迭代器，既有 23 项测试一字未改；记录层不该知道 `World` 的存在。
