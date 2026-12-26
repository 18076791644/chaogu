# 四模型研究与竞价数据审计

先执行 [账户回测](account.md) 和 [买卖点实验](timing.md) 的步骤，生成 account_v1/signals.parquet、timing_v1/windows.parquet 和 timing_v1/research_936.parquet。在项目根目录执行以下命令。

```powershell
$env:PYTHONPATH='src'
python -m dh.research.four_models
python -m dh.research.four_stress
python -m dh.research.four_validation
python -m dh.research.four_report
python -m pytest tests -q
```

结果位于 data/derived/four_models。四个 last_fold.txt 仅保存最后研究折的模型。folds.csv 记录各月的样本和标签最后可见日期。entry_eval 和 exit_eval 含事后观测，不能整表用于预测。

## 时间边界

- 09:35 观察完首五分钟，用 ENTRY 白名单训练收盘封板分类、触板后收盘未封的条件分类，以及当日收盘到下一交易日开盘的复权溢价回归。炸板分类只在触板样本上评估。09:35 已涨停也包括在封板分类中，预测成功不代表可以买到。
- 先比较预测概率与每折训练均值，再要求预测隔夜溢价为正。three 按封板概率乘以一减炸板条件概率排序，仅为排序指标。combined 还要求上一版早盘模型预测净收益为正，按原分数排前五，09:36 至 09:40 模拟买入。
- 每日收盘训练样本涵盖首板后六个交易日。第四个模型用 EXIT 白名单估计多持有一天相对次日退出时的复权卖价变化，须两个开盘窗口都可交易才有标签。预测增量为正才延迟。最多五个交易日主动持有，已挂起的不可成交卖单继续顺延。
- 按月扩展训练，只用月初之前可确认的标签。2026 年和回溯复核的 2025 年下半年分别初始化本金。两个区间此前都做过其他研究，不是独立盲测。未启用自动交易。
- four_stress 额外测试只在封板时采用动态判断、排除 09:35 已涨停、限制买入窗口触板等情景。后验成交约束不可作买入信号。报告内的抽样结果不代表真实排队成交。

## 竞价快照审计

```powershell
python -m dh.research.auction_audit
```

可传 --folder 指向按 YYYYMMDD.parquet 存放的提取文件，--manifest 指向四列清单（日期、预期股票数、字节数、地址）。程序只读本地文件，输出 auction_audit.csv，不访问清单中的地址。no_late 统计 09:24 至 09:25 前无快照的股票数，稀疏更新不能直接判为漏下载。compare 函数用双向 EXCEPT ALL 核对同日两份同列文件并保留重复行差异。实测仅覆盖抽样日期和指定的 14 列，不含逐笔委托或完整十档。
