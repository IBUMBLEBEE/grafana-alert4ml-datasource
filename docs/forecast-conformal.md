# Forecast P0～P2 优化与验证

2026-12-19。本轮只修改 Forecast。新模式在 NAB 上减少了误报，合成稀有异常的检出率也有提高。NASA 和 Zanbil 注入测试中，单点尖峰漏检增加，原始告警量上升。建议线上 HTTP 监控继续用 Adaptive，先复制面板查询对照运行 Conformal。

## Grafana 使用方法

在 Forecast 的 **Hyperparameter Settings → Prediction interval** 中选择 **Conformal (experimental)**。打开 **Automatic lag selection**，保持检测间隔与数据采样间隔一致。**Target coverage** 默认 95%，对应查询的 `hyperParams.coverage`，后端接受 0.80 至 0.99。编辑器提供五档常用值。标准差倍数在此模式下不生效。以下是完整查询中可使用的一组 Forecast 参数。

```json
{
  "intervalMode": "conformal",
  "autoLags": true,
  "periods": "24h,7d",
  "nLags": 5,
  "coverage": 0.95,
  "detectShifts": true,
  "detectFreezes": true,
  "numThreads": 1,
  "seed": 0
}
```

编辑器单独管理区间、覆盖率、特征开关和模式检测。高级 JSON 仅编辑其中的高级参数。原有面板无需迁移，新查询仍默认使用 Standard deviation。关闭持续偏移检测会停用多尺度告警，保留均值预测和在线修正。冻结检测只支持高流量序列。

## 算法与边界

- **P0 特征工程**沿用[自动滞后选择](forecast-model.md)，只在训练段搜索近期均值、中位数或重复周期。树模型预测相对于参考值的残差。缺口按时间戳处理。
- **P1 自动调参**按时间顺序切分历史。最后 20% 用于校准，限制为 100～2,048 点。在此之前取总历史的 12.5% 用于验证，限制为 32～1,024 点。其余历史训练一份 Perpetual Booster。在验证段比较全部树、前半数和前四分之一的树，分别试用 0.01、0.08、0.25 三档在线学习率，以逐步预测的 MAE 选择组合。候选共用同一份训练结果。没有搜索所有树模型超参数。
- **P1 保形预测**把校准段每一步的绝对误差排序，取从 1 开始的第 `ceil((m+1) × coverage)` 个误差作为半径，m 是有效误差的数量。当前值只在预测后参与学习。缺少足够分数时不外推分位数。漂移、序列相关和重叠窗口会影响覆盖率，目标值没有无条件保证。
- **P1 漂移识别与 P2 在线学习**使用验证段误差尺度归一化残差。双侧 CUSUM 对单步贡献限幅，累计偏移越过阈值时，接下来的更新进入快速适应期。在线更新用 Huber 损失的随机梯度修正预测偏差，树结构保持不变。数据缺失或时间不连续会重置在线状态。漂移事件本身不会直接触发告警。
- **恒定序列的在线修正**只在验证段所有残差都处于浮点容差内时启用。容差为 `64 × f64::EPSILON × max(1, |预测值|)`。连续 5 次同向超出容差后，取这 5 个残差的中位数修正后续预测。单个尖峰不会改变基线。回归测试中，288 点的恒定序列插入一个尖峰后，告警由 288 点降至 1 点。持续偏移测试覆盖从 100 降到 60 或升到 140、夹杂一个极端值、再恢复到 100 的过程。
- **P2 多时间尺度**对单桶值及连续 4、16 桶均值分别预测和校准。5 分钟采样对应 5、20、80 分钟。周期参考来自窗口之前的同相位历史，周期证据不足时使用前一个等长、不重叠的均值窗口。仅在整个窗口结束后判定，缺口打断窗口。多桶均值越界还需同向变化和偏移证据。对缺少完整周期的平稳计数，使用近期稳定水平识别故障恢复，减少恢复后的反向误报。
- **模型复用**以 UTC 日为边界，缓存该日开始前训练好的树、学习率、校准误差和在线状态。刷新时从该状态重放当天已知前缀，避免重复学习、并发查询相互污染及回看时使用未来状态。相同历史的刷新不重训树，仍要计算当前前缀。历史纠正或训练配置变更时重建快照。

训练段至少需要 100 个有效点且不低于配置滞后数，验证段至少 32 点，校准段至少 100 个有效误差。默认非负模式下，短历史和稀疏计数回退至 Adaptive，少于 21 个有效历史点时仍处于预热。开启 `allowNegativeBounds` 后，历史不足以校准时回退到标准区间（预测值 ± 2σ），允许下界为负。回归测试中，168 个负值小时样本后的 24 点由全部无效变为全部有效。原始半径和回退状态见 `meta.custom.alert4ml.forecast.conformal`。状态对应最后一个日窗口，可能包含图表左侧隐藏的前缀。

**校准半径和告警边界分别统计。** 状态区展示各尺度最近一个完整窗口的预测与原始半径。图上的单步上下界还会应用噪声下限、计数相对幅度限制和周期保护。默认单点判定时越过图上边界会告警。启用[连续确认](forecast-filters.md)后需达到设定点数。连续偏移、冻结或多桶均值异常也可以在界内告警。目标覆盖率不能直接换算成告警误报率。

## 同样本对比

比较 Adaptive 和 Conformal，两组都开启自动滞后。已核对 30 条序列的输入摘要和标签一致。NAB 有 8 条序列、8,968 点，含 3,237 个窗口内异常标签。11 个标注事件都检出，标签窗口可能早于实际故障。P95 按命中事件从窗口起点至首个告警桶结束的时间统计。少量事件的 P95 易受单个事件影响。

| NAB 指标 | Adaptive | Conformal |
| --- | ---: | ---: |
| Recall | 50.66% | 50.54% |
| Precision | 89.47% | 90.39% |
| Accuracy | 80.04% | 80.21% |
| F1 | 64.69% | 64.83% |
| 真阳性 / 误报点 | 1,640 / 193 | 1,636 / 174 |
| 误报率 / 误报段 | 3.37% / 117 | 3.04% / 104 |
| 首报 P95 | 2,040 分钟 | 1,380 分钟 |
| 平均 WAPE / MASE | 10.42% / 0.762 | 9.99% / 0.750 |

- **合成测试**采用 6 小时、24 小时、7 天三种周期和三组种子。纯正常数据各有 15/24,192 个误报点。稀有异常场景的真阳性从 215/225 增至 219/225，误报点从 24 降至 15，F1 从 92.67% 增至 95.42%，均命中 36/36 个事件。额外两组新种子命中 24/24 个事件，150 个真阳性、11 个误报点，F1 为 96.46%。合成结果不能直接推断生产精度。
- **原始覆盖率**以 95% 为目标。NAB 中 1,285 点回退，剩下 7,683 点有 93.34% 落入原始区间。其中 4,771 个正常点覆盖 94.84%。同一批正常点使用图上最终边界时，Adaptive 覆盖 98.16%，Conformal 覆盖 98.70%。纯正常合成数据的原始覆盖率为 96.01%。回退点参与分类统计，排除在原始保形覆盖率之外。
- **HTTP 请求量**包括 NASA、Zanbil、Elastic Apache 和世界杯，共 16,558 点。各序列等权平均 WAPE 从 12.82% 降至 12.45%，MASE 从 1.254 降至 1.231。NASA 与 Zanbil 共 15,464 个保形预测点，原始覆盖率 94.78%。Apache 和世界杯的 1,094 点使用回退路径。
- **HTTP 故障注入**另用原有 NASA 和 Zanbil 配对注入回放。只计注入后新增告警，事件命中从 2,134/2,303 降至 2,116/2,303，即 92.66% 降至 91.88%，首报 P95 从 20 增至 25 分钟。单点尖峰从 296 降至 280 次命中。原始 3,948 点中告警从 405 点、307 段增至 494 点、358 段。这些原始点没有人工标签，无法据此计算误报率。详见[配对注入结果](forecast-injections.csv)。

[逐序列 CSV](forecast-conformal.csv) 中汇总行的 WAPE、MASE 为各序列等权均值，分类与区间覆盖率按点汇总。原始分数用 raw 表示，图上边界用 display 表示。新种子单列为 conformal-new-seeds。

## 训练与 Grafana 刷新

本地 release 构建、单线程、五轮交替测试，每轮五次刷新和五次追加。引擎单并发冷查询中位耗时如下。命中回退分支的序列不适用训练次数减半的结论。

| 数据 | Adaptive | Conformal |
| --- | ---: | ---: |
| Zanbil | 227.58 ms | 72.79 ms |
| NASA | 428.27 ms | 280.98 ms |
| 1 分钟合成数据 | 713.82 ms | 257.40 ms |

独立 Grafana 11.5.3 实例通过查询 API 验证了图表标记、告警信号、重复刷新和逐点追加。Zanbil 单并发冷查询每轮从两次训练减少为一次。重复刷新和追加均未重训，信号逐点匹配本地引擎。端到端耗时包含数据源和传输成本，五轮不足以推断稳定的线上加速比。

| Grafana 单并发 | Adaptive P50 / P95 | Conformal P50 / P95 |
| --- | ---: | ---: |
| 冷查询 | 238.97 / 259.55 ms | 85.19 / 98.38 ms |
| 重复刷新 | 15.69 / 46.19 ms | 45.33 / 46.52 ms |
| 逐点追加 | 44.68 / 46.03 ms | 45.06 / 46.08 ms |
| 固定面板持续刷新 | 45.06 / 46.45 ms | 44.78 / 46.38 ms |

完整记录见[引擎性能](forecast-performance/conformal-engine.csv)和[Grafana 性能](forecast-performance/conformal-grafana.csv)。

## 复测

从仓库根目录运行。NASA 文件可选，省略对应参数会减少一条 HTTP 序列。输出目录必须尚不存在。性能命令追加 `--grafana` 时需先按[性能测试说明](forecast-performance.md)配置隔离实例和 HTTP 回放数据源。

```bash
python3 scripts/quality/forecast_quality.py --check --output artifacts/check-adaptive --nasa "$HOME/Downloads/alert4ml-nasa-replay/data/nasa-requests-5m.csv"
python3 scripts/quality/forecast_quality.py --check --conformal --output artifacts/check-conformal --nasa "$HOME/Downloads/alert4ml-nasa-replay/data/nasa-requests-5m.csv"
python3 scripts/quality/forecast_quality.py --check --conformal --suite synthetic --seed 292184 --seed 715863 --output artifacts/check-unseen
python3 scripts/quality/forecast_injections.py --nasa "$HOME/Downloads/alert4ml-nasa-replay/data/nasa-requests-5m.csv" --output artifacts/check-injections
python3 scripts/quality/forecast_perf.py --auto-lags --conformal --repeats 5 --refreshes 5 --nasa "$HOME/Downloads/alert4ml-nasa-replay/data/nasa-requests-5m.csv" --output artifacts/check-speed
```

### 复现 HTTP 配对注入

`forecast_injections.py` 对两个模式使用相同的历史、注入时间和故障类型。每小时独立注入归零、下降 80%、变为三倍、单点三倍尖峰、逐步下降至一半、上移 40% 和持平。尖峰持续一个 5 分钟桶，其余场景持续六个桶。每次都用未修改的当日前缀，跳过没有改变原值的事件。

| 数据 | 评估小时数 | UTC 日起点之前的历史 | 每小时注入时刻 |
| --- | ---: | --- | --- |
| Zanbil | 89 | 最多 7 天 | 第 10 分钟 |
| NASA | 168 | 连续 7 天 | 第 10 分钟 |
| NASA 后段（`nasa-late`） | 72 | 连续 3 天，自 1995-08-28 UTC 起评估 | 第 20 分钟 |

省略 `--nasa` 时只运行仓库内的 Zanbil。NASA 要求历史和整个评估日连续，不填补缺失点。输出包括 `inputs.json` 中的输入文件 SHA-256、`trials.jsonl` 中的原始和注入信号，以及 `metrics.csv` 中的汇总。同一数据源各故障行共用原始告警点和告警段，统计总量时直接看 `source=all, kind=all`，避免重复累加。
