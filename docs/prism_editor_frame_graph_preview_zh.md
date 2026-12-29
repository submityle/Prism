# Frame Graph 真实纹理预览面板

本切片实现 Loom 面板、异步结果发布围栏及实际像素到共享图像 compositor 的适配。报告描述符不会生成预览像素。生产 GPU 捕获由 `prism_editor_profiler::gpu_preview` 提供；本切片不修改 producer 或 native app。

## Feature 与根导出

UI 的 `frame-graph-preview` feature 启用 profiler 的 `runtime-preview`（传递启用 `gpu`、`render-graph`）。`gpu-tests` 包含该 feature；硬件测试另以 `gpu-tests` 围栏启用，单独打开面板 feature 可以运行不需要 GPU adapter 的交互测试。未打开 feature 时，原 Frame Graph 面板不增加预览控件。

根导出为 `BoundFrameGraphPreview`、`FrameGraphPreviewAction`、`FrameGraphPreviewController`、`FrameGraphPreviewError`、`FrameGraphPreviewImage`、`FrameGraphPreviewLimits`、`FrameGraphPreviewReservation`、`FrameGraphPreviewRequest`、`FrameGraphPreviewState`、`MAX_FRAME_GRAPH_PREVIEW_PIXELS`。无需新增 normal dependency；使用已有 profiler、viewport、Loom 依赖。实际 runtime 测试另需 dev-dependency `prism_render_driver_wgpu`。UI 根文件由主代理接线。

## 精确选择和异步协议

1. `FrameGraphPanelController::publish` 接受真实 `Arc<GraphCaptureReport>`。可见 access 行的 `FrameGraphPanelAction::Preview { pass, resource }` 创建真实 `TexturePreviewBinding`，验证该资源确实被该 pass 使用。默认 mip/layer 为 0；单采样 D2 纹理及其有效子资源可被选择，具体格式支持仍由 producer 权威检查。
2. `panel.build().preview()` 提供 `BoundFrameGraphPreview`。宿主用实际布局矩形注册其 `bindings()`，通过 `panel.handle_preview_event` 分派。它与外层 `BoundFrameGraphPanel::bindings()` 是两套显式绑定，宿主须注册二者。通道、曝光、Reinhard、诊断范围、缩放、平移和 mip/layer 控件更新真实状态；Capture 返回宿主动作。RGBA 模式只显示曝光和 Reinhard；单通道模式只显示诊断范围，符合 producer 的实际像素转换规则。
3. `panel.begin_preview(&mut producer)` 返回不可伪造的请求 token，包含 handle、binding、mip、layer accessor；同一面板只允许一个 Pending 请求。宿主取得真实纹理，在选定 pass 结束后、后续写入或别名复用前调用 producer 的 `copy_texture`，然后 submit。报告本身没有活纹理，不能只凭资源索引猜测当前 GPU 对象。
4. 宿主推进设备/producer 的非阻塞轮询，将完成结果传给 `panel.publish_preview(&request, result)`。只接受当前请求身份、handle、同一报告 **Arc 指针身份**、pass/resource、mip/layer 全部匹配的结果。相同 frame 数字、等值报告的新 Arc、同 Arc 同 pair 的重新选择均不能绕过围栏。报告重发及其他选择会清空旧图像并作废未完成请求。
5. 手动 producer 路径用 `panel.cancel_preview`，旧选择也可以按原 token 取消。录制中的取消若原 producer 已空闲，立即回收；提交后取消进入隔离，宿主继续 poll 原 producer，再调用 `panel.preview_mut().reap_cancelled(&original_producer, &request)`。这个手动适配器保守等原 producer 的全部 slots/bytes 归零，要求宿主传原 producer。UI 作废 token 不等于 GPU 自动回收。

生产 runtime 自持 producer，使用下节的预留和实际 submission 持有协议，无需另造 producer。手动外部录制也须先 reserve，再 `track_capture(&reservation, binding, handle, mip, layer)`（panel 对应 `track_preview`），producer 必须遵守 reservation 的 capture limits。`finish_preview_cancel` 只标记隔离，不能释放预算。

异步失败保留先前成功图像，状态成为 `Failed(error)`；重复结果被拒绝。容量失败也结束 Pending，允许重试。错误 handle 或错误子资源不污染图像。非法 display 参数与非法选择不改变原有效状态。外层报告/导航 stamp 和内层 display/request stamp 一起拒绝过期控件事件。

## 跨帧总预算和实际 submission

每个 RuntimePreviewFrame 自持 producer，单 producer 限额不能限制跨帧总量。宿主通过 `panel.preview_mut()` 操作同一控制器，依次执行：

1. 读取当前 `binding()` / `subresource()`，在 GPU submit **之前** `reserve(texture_limits)`。reservation 提供 `binding()`、`subresource()`、`capture_limits()`；后者限制一个 slot，保守预留完整 `max_bytes_per_texture`（包含行 padding），UI 不复制格式或 padding 计算规则。
2. `frame.submit(reservation.binding().clone(), mip, layer, reservation.capture_limits())`。未提交即失败时，runtime 返回原 frame 可重试；`abandon(&reservation)` 只撤销自己的预留。token 被丢弃不会自动归还容量。
3. `bind_submission(&reservation, actual_submission)` 将实际 submission 移交给 controller。绑定验证 controller/reservation 身份、精确 report Arc、pass/resource、实际 mip/layer、占用 slot 和 staging 字节。拒绝返回 `Box<(error, original_submission)>`，预留仍计费，宿主须处理仍运行的原 submission。若 submit 后切换选择再 bind，同一原预留仍可接管它，自动取消发布并隔离。
4. 非阻塞 `poll_submission(&request)`：未完成返回 None；poll 错误保留实际 submission 和全部占用。只有实际 `occupied_slots()==0 && allocated_bytes()==0` 才归还预算，返回 `(drained_submission, publication_result)`。旧选择的正常结果回收自己的容量并返回 StaleRequest，不污染当前图像或新请求。公开 publish 不能伪造 owned runtime 完成。
5. `cancel_submission(&request)` 可取消旧选择的实际 submission；取消后完整 staging 和 slot 继续计费，持续 poll 直到真实 map 回调处理、buffer unmap。`is_complete()` 只代表图执行完成，不能证明 readback 已回收。

`occupied_requests()`、`quarantined_requests()`、`reserved_staging_bytes()` 可供宿主展示状态。默认最多 3 请求、128MiB padded staging，硬上限 64 请求、512MiB。预留、运行和取消未排空共用总预算；更换选择、重新 publish report 和 clear 都不抹掉账本。清空后仍须按 token 完成取消/轮询。abandon 拒绝已绑定请求；旧/其他 controller 的 receipt 不会回收新请求。手动 `begin_preview` 也先按 producer 权威 `limits()` 在同一账本预留，producer begin 失败会撤销自己的预留。

预算范围为一个控制器。多控制器共用更大宿主预算时须由宿主统一分配；图 transient/imported 纹理内存仍由 renderer/host 管理，staging 预算不代表全部 GPU 内存。完成后返回的 submission 交回宿主，图最终 completion 可以继续由宿主 poll。Imports 始终由原宿主持有，此处没有 persistent-history 转移 API。

## 实际图像与 native 挂接边界

`FrameGraphPreviewImage` 持有不可变的原始 `Arc<TexturePreview>` 和实际转换的 sRGB straight-alpha RGBA8 数据。`source()` 的 `binding()/width()/height()/format()/mip()/layer()/bytes()` 均使用 producer 的只读 accessor；`pixel()` 保留 `[f64; 4]` 数值，包括完整 u32 ID。显示变换只更换 RGBA8，保留同一原始 source Arc。

`image.visual_key()` 对应真实 Loom custom 图像节点，按实际宽高保持纵横比并限制逻辑尺寸。节点本身不绘制图片。宿主须：

- 按该 key 解析 retained layout、有效 dock clip 与 DPI；
- 使用 `bound.sync_image(&mut renderer, &mut resident)` 注册/更新真实像素，`resident` 为与该 renderer 配对的 `Option<(Arc<FrameGraphPreviewImage>, ImageHandle)>`；
- 使用 `bound.image_quad(handle, logical_canvas_rect, logical_effective_clip, dpi)` 取得真实物理 `ImageQuad`，包含缩放、平移、canvas 与 dock clip 交集；两个 rect 都是逻辑坐标，DPI 只在此处乘一次；
- 调用已有 viewport `ImageRenderer::prepare/encode` 合成至实际目标；
- 每次 reconcile 对当前 bound 调用 sync；按 **显示 image Arc** 判断上传，不能只按原始 source Arc。通道、曝光等变换保留 source Arc，但改变显示 image Arc。几何变化复用同一纹理；关闭/清空后的 bound 会移除旧 handle。

`sync_image` 先上传新图像再移除旧 handle，上传失败保留旧 residency 和已有 preparation。compositor 因而须提供临时两图容量与两份 RGBA8 字节预算；正常替换结束后只保留一图。上传失败时宿主应继续使用旧 bound/geometry 或报告失败，不能拿旧像素冒充新图像。renderer clear/替换后要同时清空其 residency tuple。对于超过 512 边长的完整捕获，应显式配置 `ImageLimits::max_image_edge`（默认只有 512），并遵守设备上限；此处不会偷偷缩小或裁剪源数据来绕过容量拒绝。

`controller.transform()` 返回 `(zoom, pan)`，缩放相对 canvas 内适配图像，范围为 1/64..64；平移是逻辑像素，每轴绝对值至多 1,000,000。`set_transform` 仅改变绘制几何。宿主可对当前 bound 使用 `pan_by(&bound, logical_delta)`、`zoom_at(&bound, factor, logical_pointer, logical_canvas_rect)`；后者固定鼠标下的图像点。轮询/交互/reconcile 改变 view stamp 后必须重建 bound，旧手势被 StaleView 拒绝。非法指针、非有限参数、越界几何不改变状态。canvas 图像 anchor 的布局保持固定，放大图像在其内裁剪；Fit/center 控件恢复 zoom=1、pan=0，选择新子资源也重置变换。

这复用 content 图片的共享 compositor，不另造格式或占位纹理。测试覆盖从 GPU capture、Loom layout、图像 upload/encode 到目标像素读回的真实路径；本切片报告只把实际运行记录视为通过证据，不把 profiler 的硬件结果代称为 UI 结果。当前宿主接线位于 `prism_editor_app/src/desktop_ui/runtime_preview.rs`、`desktop_images.rs` 和 `desktop.rs`：它注册 preview 控件、把生产 runtime frame 按稳定 pass/resource 身份映射到当前报告、维护跨帧 flight/retiring 账本，并在 `prepare_with_preview` 中走同一 `ImageRenderer`。本 UI 切片不拥有 native 设备事件循环或 live resource provider；剩余缺口是宿主必须提供真实的 `DesktopRuntimePreviewSource`，在目标 pass 的有效 copy 点提交对应 imported/transient 纹理，并继续驱动非阻塞 poll。没有该 provider 时，UI 会明确报告“没有生产 runtime preview source”，不会生成占位图像。

## 成本边界

面板只有一个 CPU 发布槽。默认最多 1,048,576 pixels、32MiB 原始加显示字节、4096 源边长；硬上限分别为 4,194,304 pixels、128MiB、16384。显示逻辑边长默认 512，配置允许 32..1024；显示缩小不减少源像素预算。控件数量至多 20，创建成本与整张图的节点数无关；access 选择按钮只为已有可见分页行创建。平移/缩放不复制原始像素、重新转换 RGBA8 或重新上传源纹理。

选择时检查 geometry/显示字节，发布时在 RGBA 转换前检查实际原始字节加 `width * height * 4`。staging/在途数量同时受 producer 独立限额及 controller 跨帧账本限制。一次颜色转换会短暂共存旧/新 RGBA 缓冲；替换捕获时也可能同时持有旧图像和新 producer 结果。宿主保存旧 bound view/image/source Arc 所占内存不由该单槽预算覆盖，须在 reconcile/关闭后释放。此实现不作全程零分配或总峰值等于单槽上限的声明。

## 验证

定向测试文件为 `pkg/prism_editor_ui/tests/frame_graph_preview.rs`：CPU 测试覆盖真实 retained 控件布局、选择、非法输入和同 frame 新 Arc 的事件围栏；硬件测试使用实际 Metal adapter，无法获取 adapter 时失败而不会静默跳过。GPU 路径覆盖异步纹理拷贝、原始/显示像素、实际 compositor 目标读回、同 Arc 重选、错误 handle/子资源、失败保留旧图像、字节容量拒绝及较小 mip/layer 重试、录制和提交后取消。

额外 CPU 测试覆盖跨选择预留、字节/slot 总量、旧/跨 controller receipt。真实 runtime 测试录制多个独立 fabric frame，覆盖总 admission、取消隔离、旧帧结果只回收自己、当前帧真实红像素、晚绑定隔离、原 frame 容量拒绝后重试，以及错误 controller、同 frame 新 report Arc、错误子资源绑定归还实际 submission。GPUMap 保留旧图像的失败分支用错误结果注入验证，不声称制造了真实设备 mapping fault。

新增交互验收以同一个常驻 ImageRenderer 逐次执行实际目标读回，覆盖 pan/zoom 后红绿 texel 移动与固定 canvas 裁剪、通道/曝光/Reinhard/诊断范围改变目标像素、source Arc 不变而显示纹理替换、idle 不重复上传几何、替换后只保留一个 texture、容量拒绝保留旧 residency 及 clear 回收。另以 CPU 用例验证指针锚点缩放、不合法输入和过期 bound 围栏；这些用例的通过状态同样以执行记录为准。

验证命令（共享 target，jobs=2，debug=0，incremental=0）：

`CARGO_TARGET_DIR=/private/tmp/prism-editor-joint-cr1ODK CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2 cargo test -p prism_editor_ui --features gpu-tests --test frame_graph_preview --test frame_graph_panel --offline -- --nocapture`

硬件测试需要在可访问 Metal 的执行环境运行；沙盒内曾明确返回 `NotFound(METAL)`，不能作为 GPU 功能失败或通过的证据。最终计数和定向 Clippy 结果以本切片提交报告记录为准。
