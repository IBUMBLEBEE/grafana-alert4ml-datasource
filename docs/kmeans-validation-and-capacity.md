# K-means 验证、回放与容量验收手册

本文定义 Funnel 替换交付时必须留下的证据。它区分三类结论：仓库自动化通过、
生产代表性回放通过、生产容量实测通过。前一类不能替代后两类。

## 当前实现的硬边界

以下数值来自当前代码常量或默认配置，不是性能测量结果：

| 边界                    |                当前值 | 实现语义                                             |
| ----------------------- | --------------------: | ---------------------------------------------------- |
| 默认检测步长            |                 60 秒 | 固定训练/评分网格，不随 Grafana 缩放                 |
| 默认历史                |               60 小时 | 从首个重训边界向前取，另需重放边界至可见起点的数据   |
| 特征上下文              |            8 个原始点 | 九个连续原始点产生首个特征                           |
| 上游单分片              |        最多 10,000 点 | 相邻 inclusive 分片共享边界，合并时按时间去重        |
| 原始点                  |     最多 1,000,000 点 | 单序列全范围规划，每块按全部序列和数值列复核         |
| 结果行                  | 每组最多 1,000,000 行 | 跨分块累计，观测和检测帧分别计数                     |
| 分段检测结果缓存        |           总计 32 MiB | 单项估算最多 8 MiB，按输入指纹复用，末段重算         |
| K-means blocking worker |                     2 | 进程内 semaphore；额外任务等待 permit                |
| 上游请求并发            |                     4 | 进程级 semaphore；所有 history/current proxy 共用    |
| 查询内存预算            |               128 MiB | 全进程共享，按响应正文及保留的输入帧估算             |
| 历史内存缓存            |     64 条、TTL 120 秒 | 进程总估算 64 MiB，单条 16 MiB，按实例和取数模式隔离 |
| 进程模型缓存            |          1,024 个槽位 | 每槽位 16 KiB，优先移除旧清单                        |
| PostgreSQL              |   每实例最多 2 个连接 | 等待队列上限 4，历史缓存读写另有进程级并发上限 2     |
| 模型数                  |        默认 18/series | 默认达到 18 个才允许 AlertSignal 给出有效 0/1        |
| 训练向量                |    默认每窗 120–1,440 | 粗粒度按 90% 覆盖要求下调最小值，确定性抽样          |

历史分片在一次 fetch 内顺序执行；全插件的 history/current proxy 请求共用 4 permit
的进程级 semaphore。等待 permit 的请求仍受 Grafana 请求取消约束。容量测试仍须覆盖
并发 Dashboard/告警请求，以验证目标数据源、超时和排队延迟，而不能只根据 permit
数量推断生产吞吐。

[显示聚合](detection-intervals.md)发生在检测之后。面板显示 5 分钟点时，`detectIntervalMs: 60000` 仍先按
一分钟完成取数、特征和评分，再聚合显示；`alert_signal` 始终绕过显示聚合。

## 仓库自动化基线

在仓库根目录执行：

```bash
cargo test --manifest-path rsod/Cargo.toml -p rsod-kmeans
cargo test --manifest-path rsod/Cargo.toml -p rsod-backend
cargo test --manifest-path rsod/Cargo.toml --workspace
npm run typecheck
npm run test:ci
npm run build
GRAFANA_URL=http://127.0.0.1:3003 npm run e2e -- \
  tests/kmeans.integration.spec.ts \
  tests/queryEditor.spec.ts \
  tests/alerting.integration.spec.ts \
  --project=chromium --reporter=line
```

每次交付记录提交 SHA、Rust/Node/Grafana 版本、数据库模式、命令、开始/结束时间、
通过数和完整失败原因。不能只记录“通过”。

2026-12-15 本地复测见[当前验证结果](optimization-tracker.md#当前验证结果)和[多面板并发](optimization-tracker.md#p5-多面板并发)。下列记录保留作历史对照，生产验收表仍需用目标环境和独立样本填写。

### 自动回归检查

[质量工作流](../.github/workflows/checks.yml)在 PR 和发布前运行。下表中的限值用于捕获明显退化，生产时延要求需按业务另行验收。

| 测试                                                               | 验收条件                                                                                                                                                                                                                      |
| ------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [K-means 质量](../rsod/crates/rsod-backend/tests/kmeans_noise.rs)  | 逐条检查 7 条真实序列的有效点数、异常点命中数及已命中事件的首报上限。Balanced / Seasonal 汇总异常点召回率至少 10.80% / 13.14%。各自保留关闭过滤时至少 60% 的异常命中点，误报点至少减少 25%，误报次数下降。另有 8 条合成序列。 |
| [异常点对齐](../tests/kmeans.integration.spec.ts)                  | K-means、Baseline 和 Forecast 在 30 天面板上按 1 分钟检测并自动降采样。逐点核对异常标记、实际观测曲线和原始样本。另用带 2 毫秒和 500 毫秒偏移的输入验证 Baseline 和 Forecast 在原始及降采样视图中保留时间精度。               |
| [滑窗驻留内存](../rsod/crates/rsod-kmeans/tests/sliding_memory.rs) | 独立 Linux 进程内，8 条序列各滑动 2,048 次，每次前进 30 分钟。第 128 轮记录预热 RSS，最终增幅不超过 8 MiB，峰值增幅不超过 16 MiB 且峰值低于 96 MiB。另检查有效性和训练、复用计数。                                            |
| [数据库断连](../rsod/crates/rsod-storage/tests/outage.rs)          | 本地中继中断已有连接，接受新连接但暂不应答，再持续断开新连接。总计 30 秒，覆盖多轮重连退避。8 个并发检查各自须在 7 秒内失败，恢复后原连接池须在重试期限内读到旧值并完成新写入。                                               |
| [多数据源隔离](../tests/load.integration.spec.ts)                  | 两个数据源共用上游、凭据与查询键，并发首次查询应各自未命中并训练。数据库探针检查同一模型键确实存在两份不同命名空间的非空归档。接着 16 个并发查询全部复用。                                                                    |
| [Grafana 负载](../tests/load.integration.spec.ts)                  | 32 并发，每请求 100 条序列，8 个面板，预热 32 次后计时 320 次。插件进程峰值 RSS 低于 256 MiB，预热后 RSS 增幅低于 96 MiB。历史完整命中率和模型复用率均至少 98%，吞吐超过 10 请求/秒，P95 低于 3 秒，P99 低于 5 秒。           |

历史命中率只计算实际执行查找的请求，等待相同请求完成的跟随者单独计数。百分位采用最近秩，计时从 Playwright 发出 HTTP 请求到收到响应。吞吐量包含响应校验。RSS 取插件子进程的 Linux `VmRSS` 和 `VmHWM`，不包含浏览器、Grafana 主进程和数据库。滑窗测试在短时间内回放约 42.7 天数据，不能代替持续数周的在线运行。

30 天面板回归中，Forecast 使用 7 天训练历史、1 分钟检测步长和 255 个分箱。另有[双并发训练测试](../rsod/crates/rsod-forecaster/tests/training_memory.rs)在独立 Linux 进程中检查两个训练任务的结果一致性与 256 MiB 峰值上限。

Forecast 为每个 Perpetual 训练任务设置 0.128 GB 工作内存预算。训练器用它估算直方图容量，复杂模型可能提前停止分裂或训练。特征矩阵、上游响应和缓存另计，进程实际峰值仍需实测。预算加入模型指纹，升级后旧模型在下次使用时重新训练并覆盖原有存储槽。

#### 完整复现

使用 Linux x86_64、独立工作副本和两个可丢弃的 PostgreSQL 数据库。设置 `RSOD_TEST_PG_A`、`RSOD_TEST_PG_B` 连接串，并让 `PGHOST`、`PGPORT`、`PGUSER`、`PGPASSWORD`、`PGDATABASE` 指向 B 库。工作流使用 PostgreSQL 17 服务。避免指向业务数据库或已有 Grafana 实例。

```bash
(cd rsod && cargo test --locked --workspace --no-fail-fast -- --include-ignored)
(cd rsod && cargo build --locked --release -p rsod-backend)
(cd rsod && cargo build --locked -p rsod-storage --example grafana_scopes)
npm ci
npm run build
node_modules/.bin/playwright install --with-deps chromium
bash scripts/grafana-e2e.sh
```

脚本校验 [Grafana OSS 13.4.0](https://grafana.com/grafana/download/13.4.0?edition=oss) Linux amd64 压缩包的 SHA-256，在本机回环地址启动临时实例，通过健康接口确认版本，结束时关闭实例并清理临时目录。可指定 `GRAFANA_ARCHIVE` 复用同版本压缩包。脚本禁止跳过用例。单独运行 Playwright 时，缺少数据库探针会使用试用模式，缺少本机 Grafana PID 会跳过 RSS 测试。

#### 本地结果

2026-12-16，在 Linux x86_64、Grafana OSS 13.4.0 和 Chromium 下对比 `d5c0a96` 与 `b986654`。Forecast 使用上述 30 天面板的 TestData 分钟波形，训练历史 7 天，周期 1 小时，单线程、5 轮、种子 42。两个版本各自启动独立实例。记录首个面板查询后的插件峰值，再依次用 5 个新的仪表盘 UID 请求相同数据，每次立即刷新一次。耗时为 Playwright 发送查询到解析完成的中位数，冷查询指模型未命中，上游数据可能已缓存。最后同时请求两个新 UID，读取进程累计峰值。

| Forecast 指标                  |    优化前 |    优化后 |
| ------------------------------ | --------: | --------: |
| 首次面板查询峰值 RSS           | 379.0 MiB |  93.9 MiB |
| 双并发查询后峰值 RSS           | 762.5 MiB | 194.7 MiB |
| 冷查询中位数                   |  1,302 ms |    717 ms |
| 刷新中位数                     |    226 ms |     59 ms |
| 同一面板首次刷新时新增训练次数 |         5 |         0 |

两版共 28 次响应的数值列逐点一致，每次返回 1,108 行。首次查询仍训练 35 次，跨分块的 UTC 日可能重复训练。刷新时命中 34 个历史分段，并复用末段模型。上述结果只覆盖这组参数和数据，长周期、高基数序列及更高迭代上限仍需按实际数据验证。

本次 Rust 工作区 251 项通过，含 PostgreSQL 和双并发训练检查。Grafana 20 项通过，含登录和初始化。独立的 K-means 32 并发负载场景为 56.1 请求/秒，P95 为 581 ms，P99 为 634 ms，59 次历史查找全部命中，模型复用 32,000 次。

2026-12-15，提交 `953476a` 使用 Grafana SDK 13.4.0、React 19 和 `@grafana/plugin-e2e` 4.2.0。Grafana OSS 13.4.0 与 Chromium 共 15 项通过，含侧栏创建面板、内嵌 TestData 编辑器、告警状态恢复和缩放一致性。本次热缓存负载测试为 137.4 请求/秒，P95 为 240.3 ms，P99 为 253.3 ms，插件峰值 RSS 为 100,000 KiB。仅供本地回归参考。

#### Grafana 11.5.3 上的分段检测结果

2026-12-15，提交 `441306e` 对应的构建通过 Rust 工作区 245 项（含 4 项 PostgreSQL 测试）、前端 Jest 12 项和本机 Grafana 11.5.3 与 Chromium 15 项测试。K-means 在真实面板上改变宽度和时间范围，7 天返回 10,080 个一分钟信号，24 小时与 1 小时的重叠信号逐点一致。Baseline 和 Forecast 通过 Grafana 查询接口验证 5 分钟检测步长下的跨日缩放和显示上下界。

最新一次本机负载测试吞吐 110.4 请求/秒，P95 为 299.9 ms，P99 为 310.8 ms，插件峰值 RSS 为 93,116 KiB。255 次历史查找全部命中，32,000 次模型复用。TestData 的随机数据每次取数都会变化，本轮复用测试将一小时查询对齐到整点，重训周期设为一小时，避免随机输入跨越训练边界。此结果只覆盖单一模型段的热缓存负载，与下面旧配置的数字不能直接比较。

#### 分段检测之前的结果

2026-12-15，提交 `7991ed0` 对应的测试代码，Rust 1.93.0-nightly、Node 26.13.0、PostgreSQL 19。08:57:33 至 08:58:52 工作区 237 项全部通过，含 4 项数据库测试。滑窗独立运行 16,384 次检测，预热、结束和峰值 RSS 均为 4,100 KiB。

09:00:35 至 09:01:56，临时 Grafana OSS 11.5.3 与 Chromium 共 12 项通过。隔离测试使用同一 PostgreSQL 数据库。负载测试使用试用模式和 TestData，吞吐 115.3 请求/秒，P95 为 292.7 ms，P99 为 299.7 ms。插件预热后 RSS 为 49,056 KiB，峰值为 70,976 KiB。218 次历史查找全部命中，32,000 次模型复用。GitHub 托管运行结果待实际工作流执行后确认。

### 2026-09-27 已有记录

以下是实施计划中已经记录的结果，尚未包含本文要求的生产回放或容量实测：

- `cargo check --workspace`：通过。
- `cargo test -p rsod-kmeans`：23/23 通过（20 unit + 3 Netdata contract integration）。
- `cargo test -p rsod-backend`：66/66 通过。
- `npm run typecheck`：通过。
- `npm run test:ci`：1 suite、8/8 通过。
- `npm run build`：通过。
- Grafana E2E：`kmeans.integration.spec.ts`、`queryEditor.spec.ts`、
  `alerting.integration.spec.ts` 合计 8/8 通过（记录环境为
  `GRAFANA_URL=http://127.0.0.1:3003`，耗时 1.3 分钟）；增加 K-means
  `no_data_points` 断言后定向复测 4/4 通过。
- `cargo test --workspace`：未全绿。既存 `rsod-baseline` daily/weekly 精度测试分别以
  F1=0.2017 和 F1=0.3250 失败；不得把它们记为 K-means 回归，也不得为使工作区变绿
  而放宽断言。

这些计数可能随新增测试变化。发布记录必须重新运行命令，而不是复制本节。

## 标注数据回放协议

### 1. 固定数据集和标签

为每个数据集保存不可变 manifest，至少包含：

```text
dataset_id, source_snapshot, timezone, series_identity,
from, to, detect_interval_ms, raw_point_count,
missing_point_count, label_version, label_owner
```

标签使用事件区间而不是只标一个截图。每个事件至少记录 series identity、开始、结束、
类别、严重度、标签来源和复核人。另设“未知/不可判定”区间，评估时不能把它强行当作
正常。训练、调参和最终验收数据按时间切分，不能随机打散相邻点。

### 2. 构建隔离

分别从基线 `a1e5cbb` 和候选提交构建插件，使用相同 Grafana、上游快照、查询表达式、
时区、评估区间和检测步长。两个构建使用独立数据库/schema 和独立缓存；每轮冷启动
测量前重建隔离环境，不能让候选实现读取另一轮生成的模型或历史缓存。

Funnel 和 K-means 的输出字段不同，比较层统一转换成：

```text
series_identity, timestamp, prediction(0|1|null), score(optional), readiness
```

`null` 不计入 TP/FP/TN/FN，但必须单独报告覆盖率。把 null 当 0 会虚增真阴性，并
掩盖冷启动和数据质量问题。

### 3. 严格因果执行

按事件时间升序回放。评分时刻 `t` 只能使用结束时间不晚于 `t` 且不包含 `t` 的训练
窗口。不得先用整个数据集训练再回算历史。至少执行以下两种轮次：

- 冷启动：空模型库、空历史缓存，从数据集起点开始。
- 热启动：只加载在该评分时刻按因果规则已经生成的模型快照。

同一输入、配置、anchor 和 seed 重跑两次，逐点比较 timestamp、prediction、score、
validity 和 readiness。改变分片大小或缓存冷热状态后再比较一次；有差异即为重现性
失败。

### 4. 指标定义

点级指标只在“有标注且 prediction 非 null”的点上计算：

```text
precision = TP / (TP + FP)
recall    = TP / (TP + FN)
F1        = 2 * precision * recall / (precision + recall)
FPR       = FP / (FP + TN)
coverage  = valid_scored_points / expected_labeled_points
```

同时报告事件级指标：事件命中率、每个正常小时/天的误报事件数、首次有效异常到事件
开始的检测延迟（p50/p95/max）、冷启动到 Ready 的时间。事件命中的容忍窗口必须在
查看候选结果前定义。持续多个点的同一异常不得被当成多个独立事件美化召回率。

结果按指标族、步长、标签基数、缺失率和事件类型分层；宏平均与微平均同时给出。
不得只挑选成功序列，不得把 Netdata 文档中的理论数字当作本项目实测。

### 5. 验收门槛

准确率门槛必须由规则所有者在看到最终验收集结果前填写：

| 指标                         | 门槛         | 实测   | 结论   |
| ---------------------------- | ------------ | ------ | ------ |
| 点级 precision / recall / F1 | 待业务方确定 | 待回放 | 未验收 |
| 事件命中率                   | 待业务方确定 | 待回放 | 未验收 |
| 正常时间误报事件率           | 待业务方确定 | 待回放 | 未验收 |
| 检测延迟 p95                 | 待业务方确定 | 待回放 | 未验收 |
| 有效覆盖率                   | 待业务方确定 | 待回放 | 未验收 |
| 冷启动到 Ready               | 待业务方确定 | 待回放 | 未验收 |

仓库当前没有可证明生产准确率的标注数据和基线/候选 replay 报告，因此 P6 的准确率
验收仍未完成。

## 高基数和长范围容量验收

### 资源估算

历史长度需计入训练窗口最低要求和可选的 Seasonal 额外 24 小时。对 `S` 条序列、历史长度 `H_ms`、评估长度 `R_ms` 和固定步长 `Δ_ms`，请求前的
近似原始点数为：

```text
prefix_ms = aligned_from_ms - first_anchor_ms
points_per_series = ceil(H_ms / Δ_ms) + ceil(R_ms / Δ_ms) + ceil(prefix_ms / Δ_ms) + 8
total_raw_points  = S * points_per_series
```

实际返回值还要乘以每个 frame 的数值列数。代码在计划阶段只用
`points_per_series` 与 1,000,000 比较；每块上游返回后再对该块的全部 frame、series 和数值列
检查历史和当前输入总量。高基数请求可能已经产生上游流量后才收到 `BudgetExceeded`，因此调用方
需要在发起请求前使用上式估算，不能依赖后端拒绝来做日常限流。

默认 60 小时历史、60 秒步长时，每条序列仅历史部分约 3,600 点，另加评估范围和
8 点上下文和最多约 180 个重放点。这里是公式计算，不是容量结论；能安全承载多少序列必须以目标环境实测。

### 测试矩阵

每种目标数据源至少覆盖：

- series 数：1、10、50、100，以及预期生产峰值；
- 评估范围：1 小时、24 小时、7 天，以及最大允许范围；
- 固定步长：60 秒、300 秒，以及生产实际值；
- 数据状态：完整、1%/10% 随机缺失、连续缺口、系统性 5 倍降采样；
- 缓存状态：冷缓存、内存命中、TTL 后、Postgres 重启恢复；
- 并发：单面板、多个面板、Dashboard 与告警同时查询；
- 模型状态：空库首次训练、部分模型、18 模型 Ready、重启加载；
- 结果：正常、`WarmingUp`、`ResolutionMismatch`、`BudgetExceeded`、请求取消。

接近 1,000,000 点边界时分别测试边界内、等于边界和超出边界。验证失败是显式错误，
而不是静默增加步长、截断历史或返回部分结果。

### 每轮必须采集

```text
commit/build, Grafana/Rust/Node version, datasource/backend version,
series_count, numeric_columns, from/to, detect_interval_ms,
planned_points, actual_returned_points, upstream_request_count,
chunk_count, cache_hit/miss, model_count/readiness,
wall_time p50/p95/max, CPU time, process RSS peak,
upstream bytes, timeout/cancel count, error type,
model table rows/bytes before and after
```

资源测量使用目标部署的容器/cgroup 指标和上游请求日志。重复至少一次冷缓存轮次和多次
热缓存轮次，报告样本数与波动，不能只取最佳一次。[模型归档](kmeans-v2.md)按序列保存去重的窗口，
容量测试还必须覆盖标签变化、失活序列、长时间运行后的数据库增长率和备份/恢复时间。

### 容量结论模板

| 场景     | series | 范围/步长 | raw points | p95 延迟 |  CPU | RSS 峰值 | 上游请求/字节 | DB 增量 | 结论   |
| -------- | -----: | --------- | ---------: | -------: | ---: | -------: | ------------: | ------: | ------ |
| 冷启动   |   待测 | 待测      |       待测 |     待测 | 待测 |     待测 |          待测 |    待测 | 未验收 |
| 热缓存   |   待测 | 待测      |       待测 |     待测 | 待测 |     待测 |          待测 |    待测 | 未验收 |
| 并发峰值 |   待测 | 待测      |       待测 |     待测 | 待测 |     待测 |          待测 |    待测 | 未验收 |
| 预算边界 |   待测 | 待测      |       待测 |     待测 | 待测 |     待测 |          待测 |    待测 | 未验收 |

仓库目前只有预算、分片、缓存合并、worker 和取消的功能测试，没有目标环境的 CPU、
RSS、上游字节、长时间数据库增长及高并发实测。填写本表并由服务所有者签字前，不能
声称 P6 容量验收完成。

## 发布判定

只有以下条件同时满足才可把交付状态标为完成：

1. 定向 Rust、前端和 Grafana E2E 通过；工作区非绿项有归属和不放宽断言的记录。
2. 固定数据集 replay 可重现，候选和基线报告包含误报、漏报、覆盖率、事件延迟和
   冷启动，不只包含截图。
3. 目标环境容量矩阵完成，预算边界、并发、缓存、取消和存储增长均有原始证据。
4. 每个保存的 Funnel 查询都有迁移或保留/回滚决定；告警规则明确 NoData/Error/
   `for` 策略。
5. 迁移和回滚演练通过，旧 JSON、旧插件构建和数据库备份可用。
