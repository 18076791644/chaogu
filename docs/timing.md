# 亏损归因和买卖时点复核

在工程根目录运行。先按 [账户回测](account.md) 生成原账户结果。需要本地股票分钟、日线、涨跌停价、交易日历、复权因子和原始信号。无需动态竞价文件。研究结果写入本地 data/derived/timing_v1。

```powershell
$env:PYTHONPATH = 'src'
python -m dh.research.attribution
python -m dh.research.timing
python -m dh.research.confirmation
python -m dh.research.intraday_model
python -m dh.research.timing_report
python -m pytest tests -q
```

- attribution 按买卖日期和代码连接模拟订单，拆分持有期价差、滑点取整和交易费用，核对每笔平仓结果和期末权益。跨多日交易的隔夜项包括中间日期。
- timing 固定原信号，取 7 个五分钟窗口。2025 年按有交易量门槛的最高期末权益选组合，2026 年独立重置本金并分别替换买点和卖点。不同买卖窗口预留现金和仓位，卖出资金当天不复用，订单行顺序不代表盘中时间顺序。
- confirmation 用首五分钟观察结果，下一窗口才可买入。以随机等量信号作为事后比较，未按行业和日期配对。
- intraday_model 重新按各窗口的成交价生成训练标签，只使用上月末前已平仓样本。模型特征为前日首板特征及已完成的盘中窗口。续持仅根据前收盘决定。2026 年已被研究过，不代表独立盲测。
- timing_report 生成本地中文报告。CSV、原始快照、训练模型和账户流水不提交到 Git。

windows.parquet 只缓存信号日后第一个交易日起的 16 个交易日。分钟源或候选池更新后，先将旧 timing_v1 目录另存，再运行完整流程。分钟时间以本地标签为准，缺一分钟或带重复标记的窗口不成交。固定 2025-02-06 至 2026-12-25，不连接自动下单或每日任务。
