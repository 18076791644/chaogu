# 猎龙台 Android

Android 8 以上。先连入私人 Tailscale 网络，从同一服务器的 /download/dragon.apk 下载安装。已登录的 PC 或手机浏览器在「消息 → 配对安卓 App」生成一次性配对码，5 分钟过期。也可在应用登录页使用个人访问密钥。应用和浏览器各自保存登录状态，退出应用登录不会注销浏览器。

实时选股和研究复盘使用同一服务器上的 / 和 /desk/，分别加载实时榜和 PC 工作台。更新服务端页面无需重新安装。客户端只允许配置的私人地址，禁止文件访问。服务器仍需仅绑定回环地址并通过 Tailscale 私有转发，禁止公开 HTTP 接入。

顶部闹钟开启或停止 Android 前台服务。每 15 秒拉取经过认证的近期消息，每次最长 170 分钟，下午需重新开启。熄屏、省电、断网、系统限制都可能使通知延迟或丢失。不要依赖此服务自动交易。

## 打包

Windows，Python 3.11+，JDK 21，Android 35。SDK 目录下应有 android-15（解压后的 build-tools 35）和 android-35（含 android.jar）。将 DRAGON_SIGN_PASS 设为本机安全保存的签名密码，再运行

```
python android/build.py SDK_DIR JDK_DIR KEYSTORE_PATH OUTPUT_APK TAILNET_IPV4
```

首次打包自动创建签名库。保留签名库及密码，更新时递增 AndroidManifest.xml 的 versionCode。不要提交签名材料、访问密钥、安装包或用户数据。

## 云端运行与验证

guard.sh 使用 unified 模式。配置了 private/dataapi.token 时由 runner 尝试完整日增量更新，失败或未授权时使用观察数据。不同模式不共用盘前特征。消息页显示数据状态。09:25 和全天为观察榜。09:35 和 09:40 按实际同步结果选择模型。数据、盘口或竞价不满足条件时不会发出模型买入观察提醒。

cloud/account_replay.py pack INPUTS_GZ RELEASE_DIR 在有完整历史数据的工作站导出固定实验使用的行情、候选计划和风控输入。将压缩文件通过私有连接传至云端，运行 cloud/account_replay.py verify INPUTS_GZ RELEASE_DIR，在临时目录重算常规和压力情景并核对发布的 CSV。此流程只支持固定的实验范围，不训练模型，不产生当天信号。新增实验需重新导出所需的输入。
