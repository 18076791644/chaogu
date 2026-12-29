# 猎龙台统一版

PC 启动 desktop/start.cmd，安卓使用原私网地址。根路径展示统一实时榜和提醒，/desk/ 提供九个研究页面，两种屏幕使用同一套网页、同一个鉴权服务和账号。/api/desk 只允许清单内的查询与个人自选、笔记写入。付费增量缺失时现有免费观察数据仍可查看，完整历史账本不计入实时业绩。原 PC 本地操作通过 desktop/offline.cmd 保留。

在有历史训练成果的 PC 上运行 python cloud/export_workspace.py 新目录。两个压缩包均为私人数据，不提交。校验后将 archive.zip 和 tape.zip 解压到 DRAGON_HOME/research 的同级临时目录，检查后替换研究目录，保留旧版本备份，重启 API 使缓存更新。在 research/derived/pulse 下建立 forward 到 ../../../derived/pulse/forward 的目录链接以访问历史运行快照。保留原有 data/cloud/tables、derived 与 lite-models 以便独立盘中调度。历史研究包按发布版本更新，日常实时任务不会修改历史回测。部署需包含 desktop 的网页资源和 terminal.py。

## 免费观察模式

普通用户在 ~/tiger 下放置代码、依赖和初始 data/cloud/tables，另将 PC 上用 cloud/train_free.py 从 pool35、pool40 训练的专用模型放入 data/cloud/lite-models。此模式使用 DRAGON_MODE=free，无需 DataAPI。执行 sh cloud/guard.sh，并将以下任务加入该用户的 crontab 保活。

    * * * * * /bin/sh /home/dragon/tiger/cloud/guard.sh

API 仅监听回环地址 8787。首次启动生成私密 .access，使用 SSH 本地转发访问。守护脚本仅启动行情和网页，手机外网访问与 Web Push 需要单独配置。不要把 .access、数据目录或模型提交到 Git。

07:30 起核对盘前数据，15:10 起采集当日腾讯收盘行情。交易日历通过深交所接口延伸，种子证券名录暂不自动扩充。缺失交易日需要补齐后才能继续排名。竞价取免费盘口代理，无法等同交易所历史 L2。资金流、热度、题材及事件风控数据不全，观察榜与完整模型不等价，禁止模型买入提醒。

## 私密访问与配对

将 Tailscale 官方 Linux 独立二进制 tailscale、tailscaled 放到服务器 ~/tiger/private，设为仅本人可执行。guard.sh 在用户态维护节点。个人电脑安装 qrcode、Pillow，准备已核对服务器指纹的 ~/.ssh/dragon-ecs-known 和专用 SSH 密钥 ~/.ssh/dragon-ecs-guangzhou。运行 python cloud/android_pair.py 服务器地址，批准 dragon-mobile。安卓开启同一私人网络，用系统相机扫描一次性二维码并在浏览器打开。仅在本人的私人网络使用，切勿转发。二维码有效期五分钟，可重新生成。登录保存在当前浏览器，退出后需重新配对。

私有入口使用 Tailscale Serve 的 TCP 80 端口转发，流量经加密隧道传输。网页只绑定回环地址，未开公网入口。该入口不提供依赖 HTTPS 的 Web Push。若手机无法连接，先检查两端节点在线状态和授权有效期。重新配对不会撤销已登录设备，丢失设备应移除节点并轮换 .access 后重启 API。

## 交易日调度

- 07:30 开始检查上一交易日，09:15 至 09:25:06 采集 58 轮竞价。09:25:07 起尝试按盘口强度排序。新鲜报价须覆盖盘前池九成。竞价有效因子覆盖低于一半停止发布，低于九成显示警告。仅保留通过分桶、时点与开盘价核验的记录。
- 全天榜在连续交易时段每次处理后等待 30 秒，拒绝超过 90 秒或跨日的报价。分数按各因子的横截面百分位加权，展示上涨股前 30 名，权重见 ranking.py。09:35 与 09:40 保留独立模型。所有排名均为研究观察，不保证收益。
- 15:10 开始采集收盘数据，异常重试。付费代码仅用于兼容旧版，免费分支默认使用 free。服务器无需模型训练和 PC 常驻。模型更新仍需从训练机发布。

## 验收

在项目根目录设置 PYTHONPATH=src。运行 python cloud/checks.py 和 python -m pytest tests -q。交易时段核查竞价轮次、排名时间、覆盖率和模型快照。历史回放无法验证实时接口时延。
