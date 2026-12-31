# 模型研发索引

日期 2026-12-30，分支 dragon-hunter-free-windows。下次从本页进入，不要覆盖 ../audit_free 下的归档。以下为模拟净收益，初始 5 万元，共 364 个交易日。均未切换生产。

|版本与父版|训练及决策记录|本地相对路径与结果|
|---|---|---|
|付费 hold，154d924 对照|[重建](hold-rebuild.md)、[逐笔](hold-129-autopsy.md)，月滚动四头，季度综合确认，10 点突破，续持上限五天|autopsy/full，102.70%|
|hold 去动态 L2|同一四头和附加腿，用 scripts/hold_cached_controls.py 的 neutral_auction 将七项确认中的盘口项置 0.5，保留首板日静态竞价比。只重排早盘并重放账户，无新模型|autopsy/cached/ref，91.54%，压力 64.04%，回撤 −7.51%，128 笔，见 [CSV](hold-129-cached-controls.csv) 中 first_enabled=1|
|免费早期实验|[Route B](route-b.md) 含自算筹码生成及时间审计，固定龙虎榜权重和 Step 4 均未采用|route_b，保留 chips.parquet 和东财披露归档|
|V2，a354df7|[构建步骤与逐项消融](bridge-61-to-free.md)，冻结 33.16%，加确认 48.22%，分腿且突破从 20250206 起训 58.41%|bridge/state，后两版对应 policy_breakout_0_1 和 policy_feb_1_1|
|V3，父版 V2|[训练、对照与完整命令](free-vs-paid-final.md)，a865c81 锁定，3efa55f 验收。b643434 仅增加推理适配器，提交标题重复|free_v3/dev 与 validation。D116 Free_Max 65.38%，D000 Free_Balanced 48.22%，D150 Only23 61.82%|

## 如何查历史训练记录

2026-12-31 补录，数据来自提交 5b83f51。按下表的目录前缀过滤模型表的 artifact 或训练折表的 source。路径相对于仓库外的 ../audit_free/。

|研究阶段|目录前缀|模型文件数|训练折记录数|
|---|---|---:|---:|
|[付费原版与消融](hold-129-autopsy.md)|autopsy/|9|102|
|[原架构免费特征消融](free-hold-ablation.md)|hold_free/|216|216|
|[Route B](route-b.md)|route_b/|180|186|
|[V2 桥接与消融](bridge-61-to-free.md)|bridge/|188|192|
|[V3 开发与验收](free-vs-paid-final.md)|free_v3/|192|192|
|[首板逆向第一轮](leg1-reverse.md)|leg1_r1/|420|1440|
|历史重训|newfit/|72|20|
|历史重拟合|refit/|4|0|
|轻量模型|lite-models/|14|0|

1. 在[模型清单](training/models.csv)查找文件名，记录 recipe、实际树数及文件 SHA-256。用 recipe 在[参数和特征表](training/recipes.csv)查训练目标、超参数和有序特征。1,295 个文件共用 66 种配置。
2. 在[训练折表](training/folds.csv)按来源、变体、预测头和时间定位样本数及标签边界。boundary_type 中 training_cut 表示训练切点，prediction_start 表示预测起点，session_index 表示交易日序号。period 为空时结合原始记录与边界核对。2,348 行记录与模型文件并非一一对应，0 表示未归档该类记录。
3. 季度确认模型另查[岭回归系数表](training/ridge.csv)，按 source 和 period 筛选每期各项权重，共 126 行。

例如，查 Free_Max 的 2025 年 7 月首板先验模型，模型清单中 `free_v3/validation/chips/202507_prior.txt` 对应配置 `33b33fb1b71c700d`，实际 80 棵树。训练折表中 `free_v3/validation/folds.csv` 的 chips、prior、20250701 这一行有 3,810 个样本，标签最晚于 20250630 可知。

本地归档齐全时，在仓库根目录运行 `python scripts/archive_model_history.py ../audit_free/history_export_20261231` 可重新导出四张表。每次使用尚不存在的新目录。脚本读取已有产物，不重新训练。复现实验还需各阶段文档所列的数据、源码与锁定配置。

## V3 训练细节

仓库根目录设置 PYTHONPATH=src。Python 3.13.5、LightGBM 4.7.0、pandas 2.2.3、DuckDB 2.0.1。先按 V2 文档建立白名单面板，再按 V3 文档依次执行 model、replay lock、replay validate。模型在本地按年月和头存储。Git 保留 [候选表](free-v3-development.csv)、[锁](free-v3-lock.json)、[训练折](free-v3-folds.csv)、[情景表](free-v3-validation.csv) 和实现。

- src/dh/free_hold/fit.py 的 fields(False) 为 QQ 输入。首板从 20250201 起，前收封板高度一，09:35 完成五根分钟线。先验回归模拟买卖净收益，封板与触板条件下炸板做分类，溢价回归次日开盘收益。按标签成熟日严格早于预测月切分。LightGBM 80 树、12 叶、叶下限 100、学习率 0.04、L2 正则 5、种子 42，四线程确定性列采样实现。
- src/dh/free_v3/model.py 提供口径、质量、筹码变体。policy.py 交叉阈值、闸门及否决。replay.py 依开发段常规和压力排序。D116 采用 chips、收紧、分腿、trap。D000 沿用 V2 首板与统一闸门。共用 V2 退出、季度岭确认和 2 月起训突破。质量与筹码全加在普通分腿无新增否决时仅 1.28%，不采用。
- 2025H2 用于开发，2026 曾在此前研究中观察过。Free_Max 首板仅 3 笔，亏 44.40 元。后续重点是提高首板有效成交与压力下的净损益，记录失败分支。


## 首板逆向第一轮

[付费消融、代理替换、纯免费对照及复现](leg1-reverse.md)。父版 3efa55f，锁定 0003274，归档 leg1_r1。free_v4 为研究模块，round_cost 全期 59.12%、首板亏 2,727.47 元。拒绝替换 Free_Max。下一轮优先实测开板次数、收盘买一量和先验标签。

## 首板逆向第二轮

[重构先验标签、开发锁与复验](leg1-r2.md)。父版 V3 D116，锁定 4262c3f，本地 leg1_r2。day5 全期模拟收益 83.14%，腿1净赚 6287.58 元，压力回撤 −9.66%。收益集中在两笔，保留研究候选，未替换 Free_Max。

## 首板逆向第三轮

[筹码与首次触板时间双基准消融](leg1-r3.md)。父版 Free_Max 与 Day5，锁定 431b618，本地 leg1_r3。四头同时加入首次触板时间后，两组全期模拟收益分别为 62.71% 与 65.15%。未改善常规收益及腿1扣最大赢家后的表现，均不采用。

## 首板逆向第四轮

[分头实验与炸板概率诊断](leg1-r4.md)。父版 Day5，开发锁 6425f7f，本地 leg1_r4。仅给炸板模型加入首次触板时间后常规收益 73.11%，压力收益 41.50%，但盈利更集中。双周期等权先验常规 70.40%，压力 32.90%。均未替换现有版本。

## 首板逆向第五轮

[LambdaRank 排序和筛选、统一剔除赢家对照](leg1-r5.md)。父版 Day5，锁定 8d89826，本地 leg1_r5。等权 LambdaRank 前半筛选 uniform_gate 全期模拟收益 89.90%，压力 45.84%，两版共同排除六笔大赢家后为 12.25%。单纯重排没有提高收益，筛选版保留为研究候选。

## 首板逆向第六轮

[冻结模型后调整腿1规则及已知赢家敏感性](leg1-r6.md)。父版 uniform_gate，62774f2 锁定，31052c4 更新注释及摘要，归档 leg1_r6_final。开发段四组并列，G75P0T0R2 全期历史模拟收益 118.78%，同时剔除两笔已知漏选交易后 95.04%。未切换生产。

## 腿1 V7 六种决策

[六种决策、标签、训练记录与组合归因](leg1-v7.md)。父版 V6，51ddb16 锁定，68f88b6 完成长持仓回放修正，归档 leg1_v7_full。开发段 F 相对表现最好，完整复验中 C 常规 44.57%、压力 23.67%，六组都未超过 V6。保留原研究基准，后续应独立比较交易频率和共享仓位占用。

## V8 三腿资金分配与优先级

[19 组规则、95 个情景及子集归因](allocation-v8.md)。冻结 V6 信号，锁定 970616a，归档 v8。严格委托下腿1优先常规 95.34%，腿2优先 98.54%，压力约 56.8%。腿2平均贡献最大，腿3保留补位。未切换生产。

## V7 × V8 资金交叉复验

[六版信号与 19 组账户配置](v7-allocation.md)。锁定 1e84d8f，归档 v7_allocation。开发首位中 V7-C 严格腿2优先全期 77.38%，压力 40.40%；事后最高 V7-B 双窗口预留 91.67%，压力 25.38%。未替换 V6。

## 腿 2 排序随机对照

[500 次随机、五档名次、确认消融与分钟敏感性](leg2-placebo.md)。V6 及 V8 strict 冻结回放，归档 leg2_placebo。腿 2 独立 46.13% / 35.58%，均超过全部随机，名次不严格单调，时点敏感。保留原配置。

## 腿 1 随机对照

[五组各 500 次回放](leg1-placebo.md)，归档 leg1_placebo。固定信号日和每日数量随机选股，腿 1 常规与压力均超过全部随机账户。进一步匹配涨幅门槛与封板状态后为 88.4 和 85.4 百分位。维持原配置。

## 新低位首板腿 1

[三段隔离、时点与四项验收](leg1-low-v1/README.md)。V8 strict 冻结腿 2、3，7dc0ee4 锁定 book_strict。归档 leg1_low_v1，独立收益 −10.07% / −10.59%，四项均失败，建议采用 no1 双腿研究基线。生产未变。

## 超短捉妖腿 1

[dragon_v1 训练解剖、成交和验收](leg1-dragon-v1/README.md)。af89b49 冻结训练期画像，fd44c8a 唯一锁定 09:32 dragon_ml。独立 10.71% / 7.41%，组合 72.12% / 42.24%。压力下仍有四板盈利，但邻域不稳、组合收益回撤比下降。保留 no1 研究基线，线上未改。
