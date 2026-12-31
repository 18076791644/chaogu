# 腿 1 随机选股对照

2026-12-31。父版 [V6 G75P0T0R2](leg1-r6.md) 与 [V8 strict](allocation-v8.md)。沿用已反复观察的 20250701 至 20261225 共 364 个交易日。只作历史诊断，无新训练、选优或实盘变更。前序 [Day5_chips](leg1-r3.md) 四头及 [uniform LambdaRank](leg1-r5.md) 月度折、特征、标签与参数沿用父版。数据来自 audit_free 下冻结的 bridge/state、leg1_r3/validation 和 leg1_r6_final/validation，不读新增行情。

## 抽样与账户

初筛池采用前日首板、当日有完整早盘特征的免费四头全量打分行，共 16998 个股日。原策略保留 Rank 前半，先验大于 0.2%、溢价大于零，封板高于、炸板低于训练均值。先验前五再查 09:35 涨幅至少 7.5%，不递补。逐行复现 133 天 179 个信号，143 个观察时已封板，36 个未封板分布在 33 天。抽样不用后续成交结果。

每组 500 次，NumPy default_rng(20261231)，当天无放回等概率抽取。固定日期的四组共用同一序号的随机数。每天信号数含封板拒单。各组用同一份抽样分别跑独立腿 1、三腿原版、三腿严格版及常规和压力情景，共 15000 次随机账户，另核对六个原策略基准。5 万初始现金，保留动态权重、风险闸门、费用、整手、退出预测和跨日持仓。组合固定腿 2、3 计划，腿 1 优先同股去重，按现金和名额重新撮合。V6 原版有同窗资金复用限制，另报冻结同窗资金的 strict。常规参与率 0.5%、滑点 0.1%，压力延迟一分钟、参与率 0.1%、滑点 0.3%。仅打乱入场，保留策略卖出逻辑。

|组别|随机对象|独立常规均值 / 压力均值|原策略百分位 常规 / 压力|单侧 p 常规 / 压力|
|---|---|---|---|---|
|calendar|附加诊断，打乱全部 364 日的每日信号数含零，再抽股票|-13.78% / -16.81%|100 / 100|.0020 / .0020|
|raw|固定原日期和每日数量，从 6987 行抽股|-14.04% / -18.42%|100 / 100|.0020 / .0020|
|gain|同日同数量，仅保留涨幅门槛，共 1053 行|4.56% / -1.45%|95.0 / 92.2|.0519 / .0798|
|matched|同 gain，逐个信号再匹配 09:35 封板状态|14.84% / 3.17%|88.4 / 85.4|.1178 / .1477|
|priority|固定原信号日、Rank 和四头门槛，随机取前五再筛涨幅，数量可变|30.55% / 11.66%|49.2 / 49.2|.5090 / .5090|

原策略腿 1 常规 30.91%，压力 11.86%，分别成交 25 和 22 笔。raw 平均 114.53 / 106.19 笔，matched 平均 23.84 / 20.21 笔。后者匹配了原策略选择的时机和封板状态，专门检查同等条件下挑股的增量。33 个有未封板信号的日期中，28 个有额外未封板候选。匹配后原策略超过均值，但证据不足以确认稳定优势。priority 只有 3 天在四头过滤后超过 5 只，独立账户仅两种收益，254 次打平，无一次更高，检验区分力有限。此处只打乱最后的先验顺序，没有消融 LambdaRank。

百分位为严格低于实测的比例，p=(达到或超过实测的次数+1)/501。非多重试验校正，不能解释为未来胜率。原版与 matched 独立账户均无缺价或期末持仓。独立 calendar 常规 / 压力分别有 180 / 162 次期末未清仓，raw 为 45 / 26 次，均按期末权益计算。期间持仓缺价沿用引擎上次估值，未剔除。详细见[分布及分位](leg1-placebo-stats.csv)和[逐次回放](leg1-placebo-draws.csv)，收益为小数，percentile 为百分数。读取 CSV 复核平局请使用 pandas float_precision="round_trip"。

## 复现

使用仓库根目录和上述外部归档。原输出 ../audit_free/leg1_placebo。合并 draws.csv 时保留一次真实基准，stats.csv 两次直接合并。相关测试 21 项通过。

~~~powershell
$env:PYTHONPATH='src;scripts'
$out='../audit_free/leg1_placebo_repeat'
New-Item -ItemType Directory $out -ErrorAction Stop
New-Item -ItemType Directory "$out/calendar"
python scripts/leg1_placebo.py $out
python scripts/leg1_placebo.py "$out/calendar" --calendar
python -m pytest -q tests/test_leg1_placebo.py tests/test_leg1_thresholds.py tests/test_allocation_v8.py tests/test_leg2_placebo.py tests/test_leg1_rank.py tests/test_leg1_v7.py
~~~
