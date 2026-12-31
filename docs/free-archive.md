# 主板免费收盘归档

独立于交易进程。服务器按北京时间工作日 15:20、18:20、21:20 运行，依赖 Linux 的 flock、timeout 与现有 Python 环境。用单独的锁防止重复采集。交易日收盘快照缺失时检查日历并尝试读取腾讯最新行情。只有当日行情可以归档，休市或无法确认日期时查看日志。首次需将经核验的新浪申万二级旧映射作为 cloud/archive_sector_seed.parquet 私下放置，并把 src/dh/free_v2/sector.py 部署为 cloud/sector.py。禁止提交映射、行情或密钥。

- 运行命令为 /usr/bin/flock -n logs/archive.lock /bin/sh cloud/free_archive.sh。日志在 logs/archive.log。服务器输出 data/cloud/free_archive/YYYYMMDD.tar 和同名 .sha256。
- 本机执行 python scripts/free_sync.py。Windows 任务 DragonFreeArchiveSync 每天 17:40、20:40、22:40 运行，错过后补跑。只通过已固定主机指纹的 SSH 读取。下载到 E 盘 tigerboard_data/free_archive，先校验摘要、成员名及日期，再替换文件。清单与同步日志在同一目录。
- 免费日线沿用腾讯字段。volume 单位为手，amount 为千元，float_mv、total_mv 为亿元。基础指标、涨跌停价和 ST 名称识别是免费代理，范围受已有主板股票清单影响。指数仅覆盖上证、深成指、创业板指。附交易日历、可用竞价快照和新浪申万二级快照。行业实际日期见 industry_date。
- 分钟表只收录 09:30 至 11:30 与 13:01 至 15:00。腾讯 m1 给出开高低收和手数，手数乘 100 转股，整手精度。成交额由分时累计元差分。两源均须为当天且收盘价一致。缺 K 线、缺累计额或累计额回退时留缺口，不插值。存在分钟切分和量额精度差异，不能直接替换会员库。核对 expected、complete、partial、failed 和 rows。
- 东方财富大宗交易和股东增减持覆盖最近 7 个自然日，多个包会重叠。使用时按实际抓取时间和公告时间隔离，禁止把后补记录提前用于决策。risk 字段记录行数或错误类型，retained 标明复查时沿用的文件。未覆盖全部风险事件。
- 缓存按天分开，复跑重试缺失与部分股票。无自动删除原始归档，需关注服务器余量，低于 2 GB 停止打包。交易日历和主板清单需要持续维护。收盘后免费接口有可用时间限制，跨日补拉无法保证。

验证命令为 python -m pytest tests/test_free_archive.py -q。部署不会触发交易、生成新模型或改写历史训练数据。

## 盘中快照

服务器按北京时间工作日 09:14 启动 cloud/realtime_free.sh，交易日历确认休市即退出。每分钟由 cron 与 flock 检查进程，已存在的快照不覆盖。时间表为 09:15 至 09:25、09:29、09:30 至 11:30、13:00 至 15:00，每日计划 254 轮。每轮目标在该分钟第 2 秒发起，跨分钟响应丢弃。整批采集失败可在原分钟重试。部分返回保留原始缺口。股票范围由现有主板清单和上日快照取并集，另取三个指数。

服务器路径为 data/cloud/free_archive/realtime/YYYYMMDD。日包内 realtime_HHMM.parquet 保存腾讯行情、五档、累计成交量额、报价时间和采集起止时间，realtime.json 给出各轮缺失和新鲜度。未返回的股票保留空行。fresh 仅表示同日且报价距接收时间在 0 至 20 秒内，不保证全部字段有效。推理须按 received_at 截止，禁止用整分钟结束后才到的数据模拟整分钟开始的决策。竞价时行情字段含义需单独核验。首次部署前没有采集的时点无法补造。

盘后可用 sh cloud/realtime_free.sh --probe 测试，结果仅保存在 checks。按单轮约 508 KiB 估算，快照和日包合计每天约增加 250 MiB，另有原有行情和缓存。需监控磁盘并定期迁移已验证归档，剩余空间低于 2 GB 会停止新快照写入。
