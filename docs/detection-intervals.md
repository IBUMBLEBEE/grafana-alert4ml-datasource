# Grafana 缩放与异常检测步长

Grafana 的 Auto interval 会随时间范围、面板宽度和 Max data points 改变。Alert4ML 让它控制图表密度。K-means、Baseline（`dynamics`）和 Forecast 都按查询保存的 **Detect Interval** 取数、训练和评分。

## 旧面板升级

- 三个算法都默认使用 1 分钟。已有正值保持不变。Baseline 和 Forecast 旧查询的缺省值或 `detectIntervalMs: 0` 按 1 分钟处理。K-means 显式传 0 仍报错。后端不会重写仪表盘。
- 请按上游实际分辨率选择步长。每 5 分钟才有一条数据时，设置 `detectIntervalMs: 300000`。先前依赖 Auto 的长范围面板可能增加取数和计算量。改变步长会重新训练。
- [查询计划](../rsod/crates/rsod-backend/src/detection_query_plan.rs)以 Unix 时间为基准，将起点向上、终点向下对齐到检测步长，只评估左闭右开的完整区间。如果范围内没有完整步长，查询会返回配置错误。告警查询要给对齐留出余量。
- **AlertSignal** 保留检测粒度。**Visualization** 在评分后聚合，显示步长取面板间隔、检测步长、时间跨度除以显示点数预算三者的最大值，再向上取整为检测步长的整数倍。点数预算缺省为 1,500。图表点数、边缘桶和代表点可随缩放变化。对照历史告警时按时间戳比较信号。
- **K-means** 在每个显示时间桶内选取评分最高的有效异常点，折线和异常标记共用该点的原始时间戳和观测值。没有有效异常点时，折线显示桶内有限观测值的均值。
- **Baseline 和 Forecast** 将异常标记画在实际观测曲线上。异常点、对应的基线或预测值及上下界共用该观测点的毫秒时间戳。降采样后仍保留所选异常点的原始时间和观测值。
- **[Baseline timeStack](dynamics/time-stack.md)** 对普通桶也保留原始行，优先选择靠近桶中点的有效判定。有异常的桶保留越界幅度最大的一条。显示步长是桶宽，选中的原始时间戳之间可能不等距。编辑器分别列出显示点数和原始异常点数，并在观测覆盖不足时提示检查采样周期或缺测。

## Prometheus 窗口

[后端宏解析](../rsod/crates/rsod-backend/src/intervals.rs)同时用于仪表盘和服务端告警。设检测步长为 Δ，抓取间隔为 S。使用 [Grafana 的 rate 窗口公式](https://grafana.com/docs/grafana/latest/datasources/prometheus/template-variables/)，其中 Δ 使用固定检测步长。

| 宏                    | 计算方式            | Δ 为 1 分钟、S 为 15 秒 |
| --------------------- | ------------------- | ----------------------- |
| `$__interval`         | Δ                   | `60000ms`               |
| `$__interval_ms`      | Δ 的毫秒数          | `60000`                 |
| `$__rate_interval`    | `max(Δ + S, 4 × S)` | `75000ms`               |
| `$__rate_interval_ms` | 同上，以毫秒计      | `75000`                 |

也支持 `${__interval}` 等带花括号的写法。手写的 `rate(x[5m])` 保持原样。S 依次取目标查询的 Min step、编辑器的 Scrape interval（`scrapeIntervalMs`）、Grafana 数据源的 `jsonData.timeInterval`。缺省使用 15 秒。仅在使用 rate 宏且前两项均未指定时，才按 UID 获取数据源配置，每次查询同一 UID 最多读取一次。读取失败会返回错误，可以检查读取权限或显式配置抓取间隔。切换上游数据源会清除旧覆盖值。

## 同一时间点使用相同训练历史

[时间分段](../rsod/crates/rsod-backend/src/windows.rs)按固定边界选择训练数据。K-means 使用 `retrainEverySecs`（默认 3 小时），Baseline 和 Forecast 使用 UTC 零点。每段只用边界之前的历史训练。若面板起点落在段内，后端从边界开始重放到可见范围，再丢弃隐藏点。例如默认 K-means 查询 UTC 10:15 开始的一小时，会从 09:00 重放，确认和平滑状态可以继承 10:15 之前的输入。新模型段重新建立状态。

一致性要求查询、算法参数、检测步长及上游返回的时间戳和值相同。数据回填、随机源、与面板范围有关的其他模板变量、上游自行降采样都可能改变结果。历史原始数据缓存有 120 秒有效期，回填可能在缓存过期后才被发现。

## 长范围与缓存

- [分块执行](../rsod/crates/rsod-backend/src/blocks.rs)只保留下一块需要的历史和重放数据。每个上游请求按最多 10,000 个时间点规划。可视化分块按显示桶切分，单个大桶可以跨多个请求。告警分块始终按检测步长切分。
- 单序列查询计划和每块全部数值列的实际输入各限 100 万点。每组输出合计最多 100 万行。每块单序列重叠训练和评估累计最多 6,400 万点。超限会报错，请缩短范围、减少序列或调大检测步长。
- 历史检测结果使用进程共享的 LRU 缓存，估算总预算 32 MiB、单项 8 MiB。复用前校验数据源命名空间、算法、序列标识、参数、步长、边界及输入时间戳和值。Forecast 仅在整个查询的末段读写持久化模型。中间分块在 UTC 日内结束时，缓存键包含该段实际输入的完整前缀。相同请求可复用，延长范围或回填数据会重新计算受影响的分段。其他算法仍会重新计算每块末段。当前范围仍会向上游取数。指标 `alert4ml_detection_window_hits_total` 记录节省的分段计算次数。
- [回归测试](../tests/kmeans.integration.spec.ts)在 Grafana 面板改变时间范围和宽度，比较 7 天、24 小时、1 小时的 K-means 信号和图表异常桶。另验证 Baseline、Forecast 在 UTC 跨日缩放时的信号与上下界。[执行方法和容量限制](kmeans-validation-and-capacity.md)包含隔离数据库与浏览器配置。
