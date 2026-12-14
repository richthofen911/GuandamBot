# GuandamBot Android 控制台

该 Android 应用使用相同 Rust 核心提供 `/health`、`/decide` 和 `/v1/chat/completions`，内置打包时的冠军模型。支持 Android 8.0（API 26）及以上的 arm64 设备，也包含 x86_64 模拟器版本。服务运行且界面可见时保持屏幕常亮，停止服务后恢复正常熄屏。保持应用在前台；系统可能在退到后台或手动锁屏时暂停或终止服务。

安装 APK 后打开：默认选择内置冠军，可在停止服务后选择包含 belief_net.gbnn、value_net.gbnn 和 policy_net.gbnn 的文件夹导入。应用会复制模型到自己的私有存储，不修改原文件；重复导入会占用额外存储。设置端口、最长思考时间与局域网开关，再启动。游戏服务将界面显示的地址作为 OpenAI 兼容 Base URL，模型名称任填（例如 guandambot-champion），超时建议 30 秒或以上。局域网模式没有认证或加密，仅在可信网络使用。

Windows 构建：安装 JDK 17 或 21、Android SDK（API 35）、NDK r27c、Rust 与 `aarch64-linux-android` / `x86_64-linux-android` 目标。设置 `ANDROID_HOME` 和 `ANDROID_NDK_HOME`，然后运行 `./build-windows.ps1`。APK 位于 `app/build/outputs/apk/debug/app-debug.apk`。Debug APK 使用本机构建的调试签名，非正式发布签名。
