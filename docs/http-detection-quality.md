# 用 HTTP 回放验证检测质量

在仓库根目录运行。需要 Python 3.10 或更高版本、项目指定的 Rust 工具链和后端构建依赖。首次编译可能下载 Cargo 依赖。测试数据已随仓库提供，离线评估无需 Grafana、数据库或账号。

```bash
python3 scripts/quality/evaluate.py
```

打开 `artifacts/http-eval/report.md`。比较参数时先看按时间留出的结果，再用下表定位某一类故障。可用 `--output` 指定其他目录，保留旧版本的结果。

| 文件 | 可回答的问题 |
| --- | --- |
| `candidates.csv` | 前 2/3 时段选出的配置在最后 1/3 时段能多发现多少事件，告警负担是否增加 |
| `injections.csv` | 各数据源、指标、配置、场景和时段下，检出、延迟、恢复、原始告警数量和有效覆盖率如何 |
| `features.csv` | 选参时能看到多少零值、相邻持平值、变异系数和中位绝对偏差，是否存在日或周相关性 |
| `labeled.csv` | 在有人工标签的数据上，误报次数、精确率、召回率和 F1 如何 |
| `trials.jsonl` | 指定小时的实际参数、每个点的原始信号和各注入场景信号是什么 |

## 在 Grafana 复现

先构建包含新开关的前后端并更新 mock-metrics。按[回放说明](../scripts/mock-metrics/REPLAY.md)设置本地 Grafana 地址、管理员登录和 Infinity。执行以下命令会在开发实例创建缺少的回放数据源和面板，保留同 UID 的已有对象。只验证查询时去掉 `--install`。

```bash
python3 scripts/mock-metrics/grafana_replay.py --install --compare artifacts/http-eval
```

打开 `/d/http-replay-sparse/http`。固定展示 Apache 留出集的第一个小时，即 2015-05-20 01:00 至 02:00 UTC。上排为原始流量，下排从 01:10 起连续 6 个五分钟区间各增加 100 次请求。左列看输入，中列和右列对照开关。脚本会将四条告警信号的每个时间戳和判定与离线结果核对。固定时段用于复现，另外两个 [实时回放面板](../scripts/mock-metrics/REPLAY.md)会随时间刷新。

在已有面板上试用时复制查询，选择 **K-means V2 → Balanced → Sparse request counts**。两个面板分别保存可视化和告警信号时要同步参数。完整定义见 [K-means V2](kmeans-v2.md)。复现右列需使用 5 分钟检测步长，`hyperParams` 如下。对照组仅把 `sparseCounts` 改为 `false`。

```json
{
  "trainWindowSecs": 86400,
  "retrainEverySecs": 3600,
  "minTrainVectors": 20,
  "maxTrainVectors": 1440,
  "maxModels": 1,
  "minModelsForAlert": 1,
  "seed": 42,
  "persistModel": false,
  "anomalyThreshold": 99,
  "v2": {
    "profile": "balanced",
    "scoring": "percentile",
    "noiseFilter": false,
    "sparseCounts": true,
    "confirmPoints": 2,
    "windowPoints": 3
  }
}
```

## 怎么判断是否改进

[Rust 评估程序](../rsod/crates/rsod-backend/examples/http_eval.rs)调用实际检测器。HTTP 日志按原始顺序逐小时回放，不循环拼接。K-means 每小时只取起点之前的训练历史和 8 个特征上下文点，同一小时的每个场景独立注入。不会把模拟故障写入下一小时的训练集。适用于短时检测和恢复测试，不能评估长时间故障被模型学入基线的影响。

- Zanbil 和世界杯请求量分别注入归零、下降 80%、变为三倍、单点三倍尖峰、逐步下降至一半、上移 40% 和持平。Apache 稀疏请求量及三个来源的 5xx 计数分别加 100。5xx 只修改该指标。所有场景从每小时第 10 分钟开始，尖峰持续一个点，其他场景持续六个点。未改变输入的场景跳过。另测缺失数据，要求对应判定无效，单独检查注入前信号保持一致。
- `raw_hits` 统计注入期间至少有一次报警的事件。`hits` 要求至少一个时间点在注入后报警且原始对照未报警。原始告警小时数和告警点数反映负担。原始日志没有事故标签，无法直接认定误报。
- 配置名由策略、训练窗口和阈值组成。比较 Legacy、Balanced 单点、Balanced 三点中两点确认、在此基础上启用稀疏计数及逐指标单点五组。阈值 95、99，训练窗 6、24 小时。世界杯只有一天，使用 6 小时。各配置仅比较共同可用的完整小时。报告中的固定开关对照使用 99 阈值，独立于自动选参。
- 前 2/3 时段以 Legacy 99 的原始告警小时数为预算，优先选取覆盖完整且预算内各类平均检出率最高的配置。平分时优先告警小时更少、首个点检出更多、保留参考配置或无需额外稀疏处理的方案。最后 1/3 只用于验证，参数不会写回 Grafana。历史逐小时更新，窗口重叠，事件不能当作独立样本。相关性至少需要两个周期，数据不足或方差为零时留空。
- 有标签的 NYC Taxi 测试段共 607 个半小时点，只有一个连续异常事件。K-means、Dynamics 和 Forecast 用各自固定参数对同一段评分。按点统计只使用有标签且有判定的点，事件命中要求异常段内至少一次报警。误报次数只统计在已确认正常点开始的报警段，按有效标注时长折算每天次数。不能用一个事件选出通用最佳模型。
- 首报从事件开始算到首个命中区间结束。恢复从事件结束算到首个无告警区间结束。只对命中且能观察到恢复的数据统计恢复时间，需结合 `recovered` 查看。时间不含 Grafana Pending、通知路由与投递延迟。

## 逐指标对照

在编辑器点击 **Apply 24h Balanced**，设置 5 分钟检测步长，复制查询后只把 **Feature profile** 改为 **Per metric (auto)**。世界杯数据较短，两组都改为 6 小时训练窗。保留单模型、每小时重训、阈值 99、单点确认和关闭误报过滤。运行本页的评估命令，在报告的“K-means 逐指标对照”查看结果，逐场景数据见 `injections.csv`。

| 原始数据 | 指标 | 新增命中 / 注入，Balanced → 逐指标 | 原始告警点 | 原始告警段 |
| --- | --- | ---: | ---: | ---: |
| Zanbil | 请求量 | 475 → 530 / 609 | 38 → 26 | 17 → 20 |
| Zanbil | 5xx | 84 → 85 / 87 | 75 → 72 | 27 → 23 |
| World Cup 98 | 请求量 | 95 → 100 / 119 | 51 → 47 | 12 → 11 |
| World Cup 98 | 5xx | 16 → 17 / 17 | 25 → 11 | 5 → 7 |
| Apache | 请求量 | 36 → 58 / 58 | 6 → 0 | 6 → 0 |
| Apache | 5xx | 57 → 58 / 58 | 12 → 0 | 2 → 0 |

948 次注入中新增命中从 763 次增至 848 次。3,888 个原始点中告警点从 207 个降至 156 个，告警段从 69 段降至 61 段。Zanbil 请求量和世界杯 5xx 的告警段反而增加。原始日志没有事故标签，不能把告警点当成误报点。

只计命中事件，平均首报从 6.64 分钟变为 7.15 分钟，P95 均为 15 分钟。首个采样桶内命中从 630 次降至 593 次。稀疏序列使用连续计数，Apache 5xx 平均首报从 5.18 分钟变为 10 分钟。按时间取最后 1/3 的相同窗口，新增命中从 273/320 变为 290/320，原始告警点从 120 个降至 67 个。窗口参与过开发，不能视作独立验证。18 模型的标注序列对照见 [K-means V2](kmeans-v2.md#逐指标回放)。

### 在其他请求量上复测

可用自己的五分钟请求量 CSV 对照 `balanced-24h-99` 和 `metric-24h-99`。首行须为 `timestamp_ms,value` 或 `timestamp_ms,requests`。时间戳严格递增并对齐五分钟，第二列为非负区间计数。跳过历史、特征上下文或当前小时有缺口的窗口。下方命令从仓库根目录运行，输出逐小时 JSONL 和每类故障的新增命中数。

```bash
input="$HOME/Downloads/alert4ml-nasa-replay/data/nasa-requests-5m.csv"
mkdir -p artifacts/http-eval
(cd rsod && cargo run --locked -p rsod-backend --example http_eval -- \
  ../artifacts/http-eval/external.jsonl --kmeans-requests "$input")
PYTHONPATH=scripts/quality python3 - <<'PY'
import json
from metrics import paired
with open("artifacts/http-eval/external.jsonl") as f:
    rows = list(map(json.loads, f))
for config in sorted({r["config"] for r in rows}):
    trials = [r for r in rows if r["config"] == config]
    print(config, "原始告警点", sum(r["control"].count(1) for r in trials))
    for r in paired(trials):
        print(r["kind"], r["hits"], "/", r["events"])
PY
```

固定策略后，另用本地 NASA 请求量复测 1,106 个完整小时。7,742 次注入的新增命中从 5,137 次增至 5,762 次，原始告警点从 330 个降至 268 个。下降 80% 的命中从 609 次升至 1,062 次，单点三倍尖峰从 817 次升至 979 次。**缓慢下降的命中从 151 次降到 112 次**，上移 40% 从 338 次降到 336 次。侧重缓慢漂移的指标建议保留 Balanced 对照。NASA 文件未随仓库提供，也不参与 CI 基线。

## Forecast 误报与持续告警回归

[Forecast Adaptive 评估](forecast-quality.md)补充了 8 组真实标注序列及成对合成序列的点级指标、首报时延和复现命令。

`python3 scripts/quality/evaluate.py` 同时运行 [Adaptive counts](detector-readiness.md) 的固定参数测试。Zanbil 在每个 UTC 日起点截取最多 7 天真实历史，每次注入都保留当日开始到注入前的观测，不参与 K-means 排名。每类 89 个事件，共 623 次。基准文件逐类规定命中下限，合计至少 561 次，检出率需达到 90%。各场景共用原始信号，不能重复累加告警数。

- `episodes` 合并连续的告警点。`two_plus` 和 `three_plus` 统计至少连续两个、三个告警点的段数，可跨小时，缺失点会中断。五分钟一步，原动态区间基准为 143 个告警点，至少两个点的段数为 27，至少三个点的段数为 9。三项均设置上限。实际通知还受 Grafana 评估频率和 Pending 配置影响。
- `false_positive_rate` 的分母为有判定且标为正常的点数。NYC Taxi 标注窗口共 400 个正常点和 207 个异常点，要求全覆盖、误报为零、命中至少 6 个异常点且命中唯一事件。另取正常历史最后 21 天，每 48 个半小时点重新使用前 7 天训练，要求 1,008 点全部有效，误报点不超过 314，误报段不超过 155。这些上限来自同窗口的动态区间。固定样本的误报点数和覆盖率同时受限，可阻止靠空值降低误报率。
- 以上约束位于 [baseline.csv](../scripts/quality/baseline.csv)。HTTP 回放和出租车标注采用不同采样间隔和指标，分别解读。未标注的 HTTP 告警不能直接换算成误报。

如需在相同时间窗口比较 Adaptive 和 Conformal，使用[HTTP 配对注入脚本](forecast-conformal.md#复现-http-配对注入)。它默认使用 Zanbil，可额外加载 NASA 五分钟请求量。该专项独立于上述回归检查。

## 加入人工复核结果

CSV 每行标记原始日志中的一个五分钟区间，使用起点的 Unix 毫秒时间戳。以下为格式示例，标签仅作示意。

```csv
source,metric,timestamp_ms,is_anomaly
elastic-apache,requests,1432083600000,0
elastic-apache,requests,1432083900000,1
```

```bash
python3 scripts/quality/evaluate.py --feedback reviews.csv --output artifacts/http-reviewed
```

使用 `zanbil`、`worldcup98` 或 `elastic-apache`，指标为 `requests` 或 `5xx`。0 表示已确认正常，1 表示已确认异常。未审核点省略。时间应落在对应数据源和指标至少一个算法的评估时段内。Zanbil 请求量允许单独标注 Forecast 覆盖的前两小时，K-means 仅使用各配置共同覆盖的时段。重复、错位和超界记录会报错。尽量连续标记事故前后，抽样标注的每日误报次数可能偏离实际。复核结果进入有标签评估，独立于注入选参。

## 回归检查

```bash
python3 -m unittest discover -s scripts/quality
python3 scripts/quality/evaluate.py
```

CI 在后端测试中执行上述命令，发布摘要和 `detector-quality` 产物。检查[固定基线](../scripts/quality/baseline.csv)所列全时段组合。事件数量要求相同，命中、有效点和真阳性有下限，原始告警小时、告警点、误报次数、假阳性和首报时间有上限，空白字段跳过。评估缺失、数据覆盖下降或越界时返回非零。数据源、评估时间范围或算法变化后，先检查逐点差异和告警负担，再决定是否调整基线。
