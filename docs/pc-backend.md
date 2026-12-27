# 猎龙台 PC 后端 v1

Windows 实际项目在 D:/vibecoding_project/p1/dragon_hunter_pc。默认历史文件在 E:/tigerboard_data，衍生数据在项目 data/derived。Git 仓库只包含代码和文档。单独使用 Git 工作副本时将 DH_DERIVED_DIR 指向实际项目的 data/derived。新装机器仅安装 requirements.txt 无法还原上游研究缓存。

## PC 集成

启动常驻子进程，使用 UTF-8、独立 stderr、管道逐行读写。前端按顺序发送请求，收到完整一行再发下一条。关闭 stdin 即退出。不要把命令交给 shell 拼接。耗时研究重建和主动行情采集可单开进程，避免阻塞行情。

~~~powershell
D:/conda/python.exe -u D:/vibecoding_project/p1/dragon_hunter_pc/scripts/backend.py stdio
~~~

~~~jsonl
{"cmd":"health"}
{"cmd":"calendar"}
{"cmd":"catalog"}
{"cmd":"research"}
{"cmd":"session","dt":"20261225"}
{"cmd":"replay","strategy":"breadth20","condition":"normal"}
{"cmd":"replay","strategy":"filtered","condition":"stress","dt":"20250701"}
{"cmd":"quotes","codes":["600000.SH","000001.SZ"]}
{"cmd":"forward","dt":"20261225"}
{"cmd":"marks","dt":"20261225"}
~~~

返回固定信封 version、command、ok、data、error。失败时 data 为空，error 有 type 和 message。日历使用上海日期 YYYYMMDD。缺失值显示为未知，不能填零。支持单次调用 python scripts/backend.py session --date 20261225。前端进程无需启动 HTTP 服务。

|请求|用途|
|---|---|
|health|上海时间、交易日状态、关键表末日、上游缺口、执行权限。open_day 只指交易日。|
|calendar|history 为研究日期列表，recorded 为前向留档日期。两个时间轴分开展示。|
|catalog|按表列出原始分片、清洗文件、用途。check_clean_age 依据目录变更时间提示复核，不保证时效。unassigned 表示本接口未分配用途。|
|session|历史截面。context 是前一交易日市场，market 为缓存情绪。morning 是 09:35 候选，watch 是 09:40 三榜各前五。无记录不代表市场无机会。名称来自股票基础表，可能是现名。|
|research|16 套组合、各两种成交条件。ret 累计收益，dd 最大回撤，win 胜率，exposure 平均仓位，h1 至 h3 依次为 2025 下半年及 2026 两个半年，omit 表示事后删除最赚钱交易重放。|
|replay|默认 filtered 和 normal。strategy、condition 从 research 选取。summary 总是全期，nav 和 orders 可按 dt 查单日。qty 为股，金额为元，first 是小时 09 起的分钟编号。status 可查拒单、部分成交。|
|quotes|主动获取 1 至 60 只主板腾讯五档。fresh 只校验同日、非未来、20 秒内。missing 和 failed 单独展示。pct 为百分点，gain、ret、dd、win 为小数。|
|capture|只在上海时间交易日 09:35 采集一次。前端可在 09:35:08 调起。拒绝未来报价、跨日、过期、重复、基础池少于 2000 或覆盖不足九成的快照。落盘原始筛后行情与观察榜。|
|forward|指定日各次已保存观察榜。complete 是数据及条件检查，qty 恒为零。warnings 为稀疏事件，risk_notes 为排雷缓存结果。缺 L2、风险或关键资金字段不可视为通过。|
|marks|以当天最早成功留档锁定排名，按后续第 1、3、5 个交易日复权收盘计算相对观察价涨跌。缺数据保持空。未扣费用，不代表成交或账户收益。|
|rebuild|从已存在的研究缓存重建实验，约十秒。发布中拒绝混合读取。如文件占用导致发布中断，确认没有重建进程后移走 integrated/publishing 并立即重建，成功前不启动客户端。|

## 运行边界

前端默认进入研究模式，历史榜单和当前行情必须分区。当前只支持观察和历史模拟，不连券商。前向扫描使用当时的上个交易日、现成的最近季度模型系数和盘中报价，行业与分钟口径和历史缓存存在差异。没有今日风险表或动态竞价特征时不生成有效仓位。旧 daily_signal 仅用于研究模板。capture 需要客户端或其他调用方在指定窗口运行，本次没有安装后台常驻任务。

日线增量沿用 dh.live.daily_sync。它只补日线、涨跌停池、龙虎榜及机构信息。每日要由上游数据源继续维护复权、日度指标、交易日历、行业、资金流、竞价特征及风险缓存。交易日历当前截至 20261231。rebuild 不会重新下载行情、重训 V9、重做 V12 计划或三赛道预测。首次运行测试前先在已有数据的项目执行 python scripts/backend.py rebuild。

## 研究验收

20250701 至 20261225 共 364 个交易日。基准复用原始基本仓及 V12 附加计划，排雷后不补位。早盘按 80% 龙头分、20% 学习分的分位得到基础分。confirmation20 把基础分与多源确认分按 80% 和 20% 加权，多源项包括竞价、基本面、筹码、资金、行业、机构及人气。基本面用前一交易日已披露的 ROE、负债率、经营现金流、业绩预告。财报可能有事后更正，未验证逐版本历史。营收、总资产和股东人数只供展示。部分跨市场序列存在空缺，沪深港通前十净额在本区间全空。

breadth20 在前一交易日申万、中信、东财、同花顺、通达信五组指数中各算上涨比例，再取中位数。至少三组有效且中位数达到 20% 才保留附加仓，基础仓不变。压力情形延迟 1 分钟、参与率 0.1%、滑点 0.3%。5 万元纯股票共享现金账户。

|实验|累计|最大回撤|压力累计|2026 下半年|
|---|---:|---:|---:|---:|
|filtered|72.24%|-7.47%|50.98%|0.59%|
|confirmation20|85.44%|-10.25%|56.59%|5.02%|
|breadth20|90.41%|-7.58%|62.44%|5.46%|
|breadth30|86.48%|-7.61%|64.27%|5.63%|
|breadth40|61.09%|-7.10%|50.47%|4.33%|

最优历史配置有 130 笔，胜率 42.31%，平均仓位 17.95%。同一门槛下权重从 20% 改为 10% 或 30% 后累计分别为 82.20%、75.34%。剔除前五盈利交易只剩 36.79%。这些对照使用同一历史区间，存在选择偏差。未通过完整新交易日前向验收，不自动切换到最高收益配置。
