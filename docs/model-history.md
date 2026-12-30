# 模型研发索引

日期 2026-12-30，分支 dragon-hunter-free-windows。下次从本页进入，不要覆盖 ../audit_free 下的归档。以下为模拟净收益，初始 5 万元，共 364 个交易日。均未切换生产。

|版本与父版|训练及决策记录|本地相对路径与结果|
|---|---|---|
|付费 hold，154d924 对照|[重建](hold-rebuild.md)、[逐笔](hold-129-autopsy.md)，月滚动四头，季度综合确认，10 点突破，续持上限五天|autopsy/full，102.70%|
|hold 去动态 L2|同一四头和附加腿，用 scripts/hold_cached_controls.py 的 neutral_auction 将七项确认中的盘口项置 0.5，保留首板日静态竞价比。只重排早盘并重放账户，无新模型|autopsy/cached/ref，91.54%，压力 64.04%，回撤 −7.51%，128 笔，见 [CSV](hold-129-cached-controls.csv) 中 first_enabled=1|
|免费早期实验|[Route B](route-b.md) 含自算筹码生成及时间审计，固定龙虎榜权重和 Step 4 均未采用|route_b，保留 chips.parquet 和东财披露归档|
|V2，a354df7|[构建步骤与逐项消融](bridge-61-to-free.md)，冻结 33.16%，加确认 48.22%，分腿且突破从 20250206 起训 58.41%|bridge/state，后两版对应 policy_breakout_0_1 和 policy_feb_1_1|
|V3，父版 V2|[训练、对照与完整命令](free-vs-paid-final.md)，a865c81 锁定，3efa55f 验收。b643434 仅增加推理适配器，提交标题重复|free_v3/dev 与 validation。D116 Free_Max 65.38%，D000 Free_Balanced 48.22%，D150 Only23 61.82%|

## V3 训练细节

仓库根目录设置 PYTHONPATH=src。Python 3.13.5、LightGBM 4.7.0、pandas 2.2.3、DuckDB 2.0.1。先按 V2 文档建立白名单面板，再按 V3 文档依次执行 model、replay lock、replay validate。模型在本地按年月和头存储。Git 保留 [候选表](free-v3-development.csv)、[锁](free-v3-lock.json)、[训练折](free-v3-folds.csv)、[情景表](free-v3-validation.csv) 和实现。

- src/dh/free_hold/fit.py 的 fields(False) 为 QQ 输入。首板从 20250201 起，前收封板高度一，09:35 完成五根分钟线。先验回归模拟买卖净收益，封板与触板条件下炸板做分类，溢价回归次日开盘收益。按标签成熟日严格早于预测月切分。LightGBM 80 树、12 叶、叶下限 100、学习率 0.04、L2 正则 5、种子 42，四线程确定性列采样实现。
- src/dh/free_v3/model.py 提供口径、质量、筹码变体。policy.py 交叉阈值、闸门及否决。replay.py 依开发段常规和压力排序。D116 采用 chips、收紧、分腿、trap。D000 沿用 V2 首板与统一闸门。共用 V2 退出、季度岭确认和 2 月起训突破。质量与筹码全加在普通分腿无新增否决时仅 1.28%，不采用。
- 2025H2 用于开发，2026 曾在此前研究中观察过。Free_Max 首板仅 3 笔，亏 44.40 元。后续重点是提高首板有效成交与压力下的净损益，记录失败分支。


## 首板逆向第一轮

[付费消融、代理替换、纯免费对照及复现](leg1-reverse.md)。父版 3efa55f，锁定 0003274，归档 leg1_r1。free_v4 为研究模块，round_cost 全期 59.12%、首板亏 2,727.47 元。拒绝替换 Free_Max。下一轮优先实测开板次数、收盘买一量和先验标签。
