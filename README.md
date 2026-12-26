# TigerBoard 猎龙台 PC 版

A 股沪深主板超短/捉妖量化作战 App（PC 本地 Web 看板）。
框架定稿见 [docs/FRAMEWORK.md](docs/FRAMEWORK.md)。

## 公开源码快照

仅含研究代码、测试、脚本与设计文档。历史行情、模型、运行记录和接口参数需在本地准备。
使用 Python 3.13 运行 `python -m pip install -r requirements.txt`，可用 `python -m pytest tests -q` 执行离线测试。
东财涨跌停池使用环境变量 DH_EM_UT。运行计划任务前请核对本地路径和数据权限。
下文记录原开发环境的进度。竞价数据源待交易时段验证，增量合并及账户回测见 [研究说明](docs/account.md)。
分钟回测使用简化成交假设，尚未模拟账户持仓与资金约束。

## 环境

- Python 3.13：`D:\conda\python`（已装 duckdb 2.0.1、lightgbm 4.7.0、pyarrow、pandas、requests、pytest）
- 数据：`E:\tigerboard_data\parquet`（Tushare 拉取，91 张表）
- 本地输出：`D:\vibecoding_project\p1\dragon_hunter_pc\data\`

## P0 进度

- [x] 竞价录盘器（`src/dh/live/auction_recorder.py`）—— 09:15–09:25 全市场沪深主板逐档录盘，腾讯主 / 新浪备
- [x] 注册 Windows 计划任务 `DragonHunter_AuctionRecorder`（周一至周五 09:14 自动启动，首次 12/28 09:14）
- [x] L0 数据底座（`src/dh/data/duck.py` + `coverage.py`）+ 覆盖质量报告（91 表，0 错误）→ `data/derived/coverage.md`
- [x] 涨停事件表 `limit_events`（2019-11-28 ~ 2026-12-25，173,044 行 × 40 列）→ `data/derived/limit_events.parquet`
- [x] L1 情绪周期 `regime_daily`（2019-11-28 ~ 2026-12-25，1,717 天 × 36 列）→ `data/derived/regime_daily.parquet`
- [x] L3 候选池 v0（`src/dh/candidates/pools.py`：首板捉妖池 / 二板定龙头池 / 首板评分）+ 妖股召回测试 → `data/derived/recall_test.md`
- [x] 免费日增量同步（`src/dh/live/free_daily.py` + `daily_sync.py`；计划任务 `DragonHunter_DailySync` 周一至周五 15:35）→ `data/incremental/`
- [x] P1 规则基线回测（真尺子，29 个月 1 分钟 VWAP 撮合 + 真实 `stk_limit` + 最低 5 元佣金）→ `data/derived/backtest_1m_baseline.md`

## 免费日增量同步（2026-12-26 完成）

- 数据源：腾讯批量行情（daily）+ 东财涨停/炸板/跌停池（limit_list_d）+ 东财龙虎榜（top_list / top_inst）
- 12/25 与 Tushare 对账：daily 5576/5576 匹配（价格 0 误差；2 只北交所 ~2% 口径差；1 只新股首日漏抓）；limit_list_d 105/105；top_list 85/85；top_inst 845 行 0 误差
- 用法：`python src/dh/live/daily_sync.py --date 20261225 [--reconcile]`；默认自动选最近已收盘交易日

## 妖股召回测试 v0（2026-12-26）

- 样本：2020-01-01 ~ 2026-12-25 主板 4 连板+ 妖股段 **2,226** 个（基线晋级率 3.25%）
- AND 硬筛漏斗（pool_0→pool_3）：召回 100% → 55.7% → 13.2% → 12.2%（日均候选 40.2 → 3.6）——**硬筛不可取**
- 评分排序（每日 Top-K，首板日均 39.9 只）：Top 10 **49.4%**｜Top 20 **71.7%**｜Top 30 **84.0%**｜Top 40 **91.4%**

## 构建（P1 数据）

```powershell
D:\conda\python.exe src\dh\build.py all       # coverage + events + regime
D:\conda\python.exe src\dh\build.py events    # 只建涨停事件表
D:\conda\python.exe src\dh\build.py regime    # 只建情绪周期
D:\conda\python.exe src\dh\build.py coverage  # 只出覆盖报告（约 2.5 分钟）
```

## 竞价录盘器

```powershell
# 立刻抓一轮（测试）
D:\conda\python.exe src\dh\live\auction_recorder.py --now

# 等到今天 09:14:50 自动开始（12/28 周一首次实战）
D:\conda\python.exe src\dh\live\auction_recorder.py --wait

# 注册计划任务（周一至周五 09:14 自动启动）
powershell -ExecutionPolicy Bypass -File scripts\install_auction_task.ps1
```

轮询节奏：09:15–09:20 每 30s ｜ 09:20–09:24 每 10s ｜ 09:24–09:25 每 3s ｜ 09:25:00–09:25:06 每 2s（共 58 轮）。

落盘：
- `data/auction/raw/<date>/<HHMMSS>.txt.gz` 原始文本
- `data/auction/snapshots/<date>/<HHMMSS>.parquet` 解析后的快照
- `data/auction/heartbeat.json` 心跳
- `data/auction/logs/<date>.log`

## 测试

```powershell
D:\conda\python.exe -m pytest tests -q
```

