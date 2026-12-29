# Prism Editor CLI 启动与退出语义

本文仅说明 `pkg/prism_editor_app/src/main.rs` 的 CLI 合约与本次启动限制修正，不代表整个 Editor、场景适配器或项目工作流已完成验收。

## 默认模式与显式限制

不传 `--desktop` 时仍运行 headless；仅添加编译 feature 不会改变 CLI 默认模式。desktop 运行要求二进制已启用 `desktop` feature，否则返回失败，不会静默回退到 headless。

| 参数组合 | 帧目标 | desktop 时间上限 | 行为 |
| --- | --- | --- | --- |
| 无参数 | headless 1 帧 | 不适用 | 保留原有的一帧 headless 默认 |
| `--frames N` | headless N 帧 | 不适用 | 保留显式 headless 帧数 |
| `--desktop` | 无 | 无 | 持续交互，按正常关闭流程退出 |
| `--desktop --frames N` | 成功呈现 N 帧 | 默认 30 秒 | bounded smoke；达帧数退出，否则超时失败 |
| `--desktop --time-limit-seconds S` | 无 | 显式 S 秒 | 限时交互；到期是失败，不是 smoke 成功 |
| `--desktop --frames N --time-limit-seconds S` | 成功呈现 N 帧 | 显式 S 秒 | 用 S 覆盖默认 smoke 超时 |

desktop 不再默认一帧退出，也不再固定五秒退出。无帧目标的交互模式保持原有事件驱动调度，空闲时等待事件，不要求连续渲染。只有显式 `--frames N` 才启用按帧结束的 desktop smoke；只传时间限制不会隐式生成帧目标。

## 参数校验

参数顺序不影响模式及限制选择。所有参数仍采用独立 token，不接受位置参数、未知参数、`--name=value`、`--` 或 `--help`；本次未扩大原有命令语法。

- `--desktop`：最多出现一次。
- `--frames N`：最多出现一次，CLI 数值范围为 `1..=u64::MAX`。不接受零、负数、非整数、非 Unicode 数值或整数溢出；headless 运行仍受现有应用配置的运行帧数上限约束。
- `--time-limit-seconds S`：最多出现一次，必须同时指定 `--desktop`，范围为 `1..=86400` 整秒。一天的上限避免接受无法合理形成 native 时间截止点的超大值；超范围与整数溢出均拒绝。传零不是关闭限制的方法；交互模式应直接省略该参数。
- `--width W` / `--height H`：各最多一次，必须指定 `--desktop`，各自范围仍为 `1..=32768`；默认仍为 `1280 × 800`。
- `--create-project PATH` / `--open-project PATH`：必须指定 `--desktop`，两者互斥且不可重复。不改动原有创建、打开及文档会话绑定行为。路径保留 `OsString` 语义，不要求 Unicode；空路径或以 `--` 开头的值会被视为缺失参数值。

所有带值参数都拒绝缺值、空值或将后续 `--option` 当作值；重复、非法值和作用域错误返回失败，不会静默忽略。

## 成功、失败与 CI 边界

desktop 的帧计数取自 `DesktopReport.presented_frames`，不是 redraw 请求次数。无 native 错误且存在显式帧目标时，只有实际呈现帧数达到目标才能成功。提前正常关窗也不能让未完成的 smoke 成功；会返回 `frame limit not reached: expected … frames, completed …` 并以非零退出码结束。

原有窗口、GPU、UI、项目及 `TimeLimit` 错误继续返回失败，不因帧数已达到而被覆盖。没有帧目标时，正常关闭仍可成功；显式时间上限到期仍按 native `TimeLimit` 失败处理。headless 报告也检查完成帧数。

自动化 desktop 验证应显式传 `--frames N`，不要在 CI 中直接使用交互启动命令。即使窗口被遮挡或没有可呈现帧，smoke 仍配置默认 30 秒的事件循环超时，必要时可显式调整。

这里的时间限制由现有 desktop 事件循环实施，其计时从 native host 初始化时开始，不覆盖此前的项目创建/打开或其他同步初始化；它不是进程级强制终止器。CI 仍应设置独立的作业/进程超时，覆盖驱动调用、同步初始化或线程卡死等事件循环无法处理的情况。不要把本参数当作整条启动链路的硬实时保证。

## 使用示例

以下假设 PATH 中已有构建完成的 `prism_editor_app`；仅为调用示例，本次未运行这些命令。

```sh
# 默认 headless 一帧
prism_editor_app

# 无项目的生产交互入口：保留空 scene，不生成示例数据
prism_editor_app --desktop

# 创建或打开项目，持续交互
prism_editor_app --desktop --create-project /path/to/new-project
prism_editor_app --desktop --open-project /path/to/existing-project

# 三帧 smoke，默认 30 秒 watchdog
prism_editor_app --desktop --frames 3

# 三帧 smoke，显式扩大时间上限
prism_editor_app --desktop --frames 3 --time-limit-seconds 60
```

## 本切片验证状态

`main.rs` 内已补充测试源码，覆盖 headless/desktop 默认值、smoke 默认 watchdog、显式超时覆盖及参数顺序、重复/缺失/空值、零/非法值/溢出/边界、desktop 作用域、项目参数与严格语法回归、非 Unicode 输入，以及提前退出未达帧数的失败判定。

本次只进行定向 rustfmt 和静态差异核对；按要求未运行 cargo、编译、单测或 native 窗口验收。因此测试已编写不等于已通过，持续交互、实际超时和 create/open 的运行回归仍待主线验收。本切片未修改 catalog 或 scene adapter 装配，也不引入示例场景数据。
