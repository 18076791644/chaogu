# 账户回测与每日增量

在项目根目录用 PowerShell 执行以下命令。研究模块使用本地历史表，动态竞价下载可以独立运行。

```powershell
$env:PYTHONPATH = 'src'
python -m pytest tests -q
python src/dh/build.py events
python -m dh.research.walk_account
```

报告保存在 data/derived/account_v1。summary.csv 为 12 组账户结果，folds.csv 为每月训练截止日，signals.parquet 为信号及事后标签。每组账户分别生成 orders.csv 和 nav.csv。last_fold.txt 仅对应最后一个月的研究模型。

本轮固定使用 20240729 至 20261225 的历史窗口和 open_vwap_202407_202612.parquet 缓存。原始分钟源变更后需要重新生成缓存。首板盘后排名，次日开盘五分钟模拟买入，再下一交易日同窗口卖出。每次预留五分之一账户权益，封板不补单。股数按百股取整，分红送转用复权因子近似。结果用于检验基线，不能用于自动下单。

## 数据发布

计划任务仍调用 src/dh/live/daily_sync.py。历史数据优先，增量仅补缺少的整日。覆盖已有交易日的校验使用独立历史源。日线快照只允许当日 15:30 后写入，节假日自动跳过。检查 data/incremental/heartbeat.json 的 ok 及 derived_error。四表分别原子写入，日线与涨跌停池都成功才刷新事件和情绪。未成功发布的日子须补齐后再研究。

增量源不提供复权因子、涨跌停价格、竞价成交、筹码及分钟线。现有交易日历到 20261231，过期后自动同步报错。新增历史源需更新本地 clean 表，勿用旧的股票池代替历史成分。DH_INC_DIR 和 DH_DERIVED_DIR 可用于隔离试验。
