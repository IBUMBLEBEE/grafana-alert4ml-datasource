# Rust 错误处理约定

[rsod-core](../rsod/crates/rsod-core/src/error.rs) 定义领域错误和原因链。[rsod-backend](../rsod/crates/rsod-backend/src/error.rs) 负责 Grafana 状态码、公开提示和查询 refId。算法和存储层无需依赖 Grafana SDK。

## 添加一条错误路径

1. 函数返回 `rsod_core::Result<T>`。参数校验使用 `RsodError::Validation` 提供静态、可执行的修正建议。需要携带数值时优先使用已有结构化变体，例如 `InsufficientData { need, got }`。
2. 在第三方调用处用 `.classify(kind, operation)` 标记错误类别并保留原始错误。HTTP 错误需要先识别超时和状态码，参见 [client.rs](../rsod/crates/rsod-backend/src/client.rs)。
3. 已经是领域错误的结果用 `?` 传播。需要标明执行阶段时加 `.context(operation)`。重复分类会覆盖原来的分类。
4. 分支判断使用 `err.kind()` 或匹配 `err.root()`。排查底层原因使用 `std::error::Error::source()`。禁止根据报错文本判断是否重试或降级。

```rust
use rsod_core::{ErrorKind, ExternalResultExt, Result, ResultExt, RsodError};

fn interval(raw: &str) -> Result<u64> {
    let ms = raw.parse::<u64>()
        .classify(ErrorKind::InvalidConfig, "Invalid detectIntervalMs")?;
    if ms == 0 {
        return Err(RsodError::Validation("detectIntervalMs must be positive"));
    }
    Ok(ms)
}

fn plan(raw: &str) -> Result<u64> {
    interval(raw).context("Plan detection query")
}
```

## Grafana 输出

查询错误按 refId 返回，例如 `query A failed: [UPSTREAM] detection history query: Upstream rate limit reached (upstream status 429)`。下表是 SDK 每个查询结果的状态值。健康检查使用相同的错误码和安全提示，通过健康检查自己的失败状态返回。

| 公开错误码                                 | 查询状态                | 含义                                            |
| ------------------------------------------ | ----------------------- | ----------------------------------------------- |
| INVALID_CONFIG                             | 400                     | 查询、算法参数或数据源配置错误                  |
| INVALID_DATA                               | 400                     | 时间序列格式、样本数或缺失率不满足要求          |
| BUDGET_EXCEEDED                            | 400                     | 查询超出点数或单次缓冲大小限制                  |
| QUERY_MEMORY_BUSY                          | 429                     | 并发查询占满共享预算，稍后重试或降低并发        |
| UPSTREAM                                   | 400、401、403、404、429 | 保留这些上游状态对应的语义                      |
| UPSTREAM                                   | 504                     | 上游返回 408 或 504                             |
| UPSTREAM                                   | 502                     | 其他上游失败、连接错误或响应无法解码            |
| TIMEOUT                                    | 504                     | 本地客户端或等待操作超时                        |
| CANCELLED                                  | 499                     | 检测任务显式返回取消，采用非标准状态码 499      |
| STORAGE、MODEL、DETECTION、PANIC、INTERNAL | 500                     | 存储、模型、检测、已捕获的 panic 或其他内部故障 |

- `operation` 和 `Validation` 的静态文本可能直接展示。禁止放入令牌、连接串、原始查询或用户数据。驱动错误、panic 内容及上游错误正文不直接回显。查询日志使用 refId、错误码和类别。
- 上游返回错误时在写入缓存前拒绝该结果。正常空帧继续走 NoData，预热中的无效检测点保留 null。可选缓存和模型持久化沿用原有降级策略。
- 增加错误类别时同时更新核心分类、Grafana 映射与测试。覆盖嵌套上下文、底层错误类型、状态值、refId 以及公开文本脱敏。

## Rust 接口迁移

- 已移除 `From<String>`、`From<&str>` 和 `RsodError::other`。旧的字符串转换需要改成明确的领域变体或 `.classify(...)`。
- 原始错误可以包含任意实现 `Error + Send + Sync + 'static` 的类型。`RsodError` 不再实现 `PartialEq`，测试可以比较 `ErrorKind` 或使用 `matches!`。
- 已移除全局数据库初始化与 `get_backend()`。使用 `rsod_storage::Storage::new(namespace, config)`，通过 `DetectRequest.storage` 注入 `Option<&dyn ModelStorage>`。自定义实现需提供实例独有的 `namespace()`。同步存储调用应放到阻塞线程。
- 独立调用 `forecast` 时不再跨调用持久化模型。需要复用模型时使用 `forecast_with_storage` 并传入实例存储。

在 `rsod/` 中执行 `cargo test --locked -p rsod-core -p rsod-backend` 和 `cargo check --locked --release -p rsod-backend`。全工作区验证结果见 [优化跟踪](optimization-tracker.md)。
