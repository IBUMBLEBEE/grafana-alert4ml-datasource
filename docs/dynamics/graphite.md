# UTC 分桶与 Graphite 对照

默认保留精确时间匹配。采样存在抖动时，可在 **Graphite timeStack → Timestamp matching** 选择 **UTC interval**。生产切换前建议同时比较正常点误报率、误报点数、误报段数和原有事件是否漏报。分桶会改变可判定点的集合。

## 39 条序列的原始观测

沿用[持续故障评测](incidents.md)的 NAB 数据、标注窗口、预热和逐日回放。下表均为 7 天同期中位数、2 倍区间、98% 残差校准和只减少报警模式，未设置业务范围。每个时间戳均保留，空缺不插值。[逐序列指标](graphite-metrics.csv)中的 `raw` 还包括对称区间和逐点校准。

| 时间匹配 | 有效点 / 247,862 | 误报率 | 误报点 | 误报段 | 命中事件 | 有效异常点召回率 | 全部异常点召回率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 精确 | 234,732 (94.70%) | 2.107% | 4,428 | 2,343 | 75/90 | 9.39% | 8.82% |
| UTC 分桶 | 244,526 (98.65%) | 2.064% | 4,513 | 2,393 | 86/90 | 9.36% | 9.23% |

[逐点配对](graphite-paired.csv)显示分桶保留了原有的全部判定。在原可判定点上，21 个误报消失，2 个正常判定变为误报。新增 9,794 个判定中，8,531 个标注正常，104 个误报，新增点误报率为 1.22%。因此总误报点增加 85 个，误报段增加 50 个。两种模式的首报 P95 均为 1,990 分钟，统计范围仅含命中事件。误报段按连续信号统计，通知数还受外部策略影响。

这批数据上三种区间的逐序列总体误报率均未升高。只减少报警模式下，每条序列在共同可判定点上的误报数也未增加。这个结论有范围限制。例如逐点校准模式在 `occupancy_6005` 的共同可判定点中，误报从 1 个变为 2 个。

## 交通序列的区间倍数

单独查看全部 7 条 realTraffic 序列，共 13,128 个点。下面是对上述只减少报警模式的参数试验。倍数在同一批数据上比较，需用独立数据复核。

| 时间匹配与倍数 | 判定覆盖率 | 误报率 | 误报点 | 误报段 | 命中事件 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 精确 2 | 4.65% | 4.65% | 24 | 22 | 3/14 |
| UTC 2 | 79.24% | 1.21% | 109 | 72 | 14/14 |
| UTC 2.5 | 79.24% | 0.78% | 71 | 50 | 14/14 |
| UTC 3 | 79.24% | 0.48% | 43 | 27 | 12/14 |
| UTC 3.5 | 79.24% | 0.33% | 30 | 20 | 12/14 |
| UTC 4 | 79.24% | 0.24% | 22 | 14 | 12/14 |

4 倍区间的误报点总数较低，仍有 3 条序列误报点增加。它漏掉了 `occupancy_6005` 原来命中的事件，以及 `occupancy_t4013` 在 2 倍分桶下命中的一个事件。插件不会自动选择倍数。复现实验可使用以下 `hyperParams`，将 Detect Interval 设为采样时间差的众数。

```json
{
  "stdDevMultiplier": 4,
  "timeStack": {
    "alignToInterval": true,
    "residualCoverage": 0.98,
    "adaptHighLevel": true,
    "reduceOnly": true
  }
}
```

## Graphite 原生函数

使用 graphite-web 1.1.10 的 [timeStack](https://github.com/graphite-project/graphite-web/blob/1.1.10/webapp/graphite/render/functions.py#L4426-L4473)、[aggregate](https://github.com/graphite-project/graphite-web/blob/1.1.10/webapp/graphite/render/functions.py#L199-L253) 和 [Holt-Winters](https://github.com/graphite-project/graphite-web/blob/1.1.10/webapp/graphite/render/functions.py#L3983-L4234)。离线替换数据读取层，未经过 Carbon、Whisper 或 HTTP。按 UTC 天重新查询，向前取 7 天，缺少的槽位传入 None。每个有观测的区间只比较最后一条记录及其标签，避免对同一时间桶重复计分。

在 247,748 个有观测的区间上，插件中心线与 `aggregate(timeStack(s,"1d",1,8),"median",0)` 逐点一致，含空值位置，绝对与相对容差均为 1e-12。timeStack 本身仅提供历史数据。插件的三种告警区间独立计算。Graphite 使用默认日周期和 delta 3，按 `holtWintersAberration` 非零判为异常。上下界缺失时，即使函数返回 0 也计为不可判定。

[明细](graphite-metrics.csv)中 `last` 为各自可判定结果，`common` 保留双方都有有效上下界的 241,973 个点。下表采用共同点，保留原标注窗口计算事件。

| 方法 | 误报率 | 有效异常点召回率 | 命中事件 | 首报 P95（分钟） |
| --- | ---: | ---: | ---: | ---: |
| Graphite Holt-Winters | 17.515% | 28.89% | 87/90 | 840 |
| 插件对称区间 | 3.661% | 14.49% | 86/90 | 1,560 |
| 插件逐点校准 | 2.364% | 10.24% | 86/90 | 1,990 |
| 插件只减少报警 | 2.076% | 9.35% | 86/90 | 1,990 |

Graphite 默认参数在这批序列上更早检出异常，同时误报更多。尚未在相同误报预算下优化两侧参数，不能据此判断算法的最佳表现。

## 历史保护与性能

[注入实验](graphite-injected.csv)沿用 20 条序列的连续 9 天负数错误码场景，采用提前报警模式。开启 UTC 分桶后，保护组命中 32,826 / 33,923 个注入点，余下 1,097 个不可判定。相较[精确匹配保护组](time-stack-injected.csv)多判定 351 个注入点。恢复期可判定正常点从 6,113 增至 6,144，误报均为 94 个。分桶后保护组比未保护组少判定 619 个注入点。实验只检验已知业务范围。

[隔离 Grafana 11.5.3](graphite-grafana.csv) 使用规则的 1 分钟 TestData，历史缓存预热，每种查询 50 轮。7 天新查询 P95 为精确 24.73 ms、分桶 24.17 ms。该测试用于检查插件接入开销，未测生产数据源延迟。

## 复现

[脚本](../../scripts/quality/dynamics_graphite.py)默认只依赖本地 Rust worker 和 [NAB 固定版本](https://github.com/numenta/NAB/tree/ea702d75cc2258d9d7dd35ca8e5e2539d71f3140)。输出路径须为新目录。

```sh
(cd rsod && cargo build --release --locked -p rsod-backend --example dynamics_eval)
python3 scripts/quality/dynamics_graphite.py --nab dataset/NAB --output artifacts/grid-check
```

带 `--native` 时在隔离环境使用 graphite-web 1.1.10 源码。无需启动服务。以下命令使用 Python 3.11。此次实测为 Python 3.12 加载 CPython 3.11.11 的 imp 和 configparser 兼容模块。

```sh
work=$(mktemp -d)
python3.11 -m venv "$work/venv"
"$work/venv/bin/python" -m pip install 'Django==3.0.14' 'django-tagging==0.5.0' 'pyparsing==2.4.7' 'whisper==1.1.10' pytz six urllib3 'setuptools<81'
git clone --depth 1 --branch 1.1.10 https://github.com/graphite-project/graphite-web.git "$work/graphite-web"
mkdir -p "$work/storage/log/webapp" "$work/conf"
GRAPHITE_ROOT="$work/graphite-web" GRAPHITE_STORAGE_DIR="$work/storage" GRAPHITE_CONF_DIR="$work/conf" \
PYTHONPATH="$work/graphite-web/webapp" "$work/venv/bin/python" scripts/quality/dynamics_graphite.py \
  --native --nab dataset/NAB --output artifacts/grid-native
```
