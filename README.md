# GuandamBot

GuandamBot 是使用 Rust 搜索和神经网络推理的掼蛋 AI，提供原生 HTTP 接口以及用于 guandancomp 外部 AI 的兼容接口。

- `crates/`：规则引擎、AI、HTTP 服务及 Android 原生桥接。
- `weights/`：当前冠军的三个模型文件；候选模型和历史备份不纳入仓库。
- `android-app/`：Android 控制台源码和构建说明。
- `play-package/`：Windows 控制台及启动脚本。
- `training/`、`colab-trainer/`：训练脚本和训练管理界面。

## Windows 本地运行

安装 Rust 后，在仓库根目录运行：

```powershell
cargo build --release -p guandan-server
Copy-Item target/release/guandan-server.exe play-package/guandan-server.exe
New-Item -ItemType Directory -Force play-package/weights | Out-Null
Copy-Item weights/*.gbnn play-package/weights/
```

然后打开 `play-package/启动Bot控制台.bat`，或在命令行运行 `play-package/start-bot.bat`。详细接入方式见 `play-package/README.md`。Windows 可执行文件和 `play-package/weights/` 是本地生成的副本，不提交到 Git。

## Android

构建前需要 Android SDK、NDK 和 Rust Android 目标；运行 `android-app/build-windows.ps1` 生成原生库和测试版 APK。具体步骤见 `android-app/README.md`。编译出的原生库和 APK 不提交到 Git；Android 的内置冠军模型随源码保留。

训练数据、回放、虚拟环境、依赖目录和本地凭据均不包含在仓库中。Colab 集成需要单独配置 OAuth 文件；不要将凭据提交到 Git。
