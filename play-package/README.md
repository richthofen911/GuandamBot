# GuandamBot 冠军实战包（Windows x64）

Rust 独立服务包含原生和 OpenAI 兼容接口；Bot 电脑不需要安装 Node.js。本包的 `weights/` 是正式冠军的快照。

## 启动及停止

双击 `启动Bot控制台.bat` 打开 Windows 图形控制台：选择包含三个 `.gbnn` 文件的模型目录，设置端口、局域网访问和思考时间，再点击“启动服务”。切换模型前先点击“停止服务”；关闭窗口也会停止该窗口启动的服务。控制台使用 Windows 自带的 Windows PowerShell 和 Windows Forms，不需要 Node.js。

双击 `start-bot.bat`，或在 PowerShell 中运行 `./start-bot.ps1`。程序在前台运行，按 Ctrl+C 停止。启动脚本默认监听所有 IPv4 网卡的 8788 端口。如遇端口冲突，请先关闭占用它的程序。

也可以直接运行 `guandan-server.exe --weights-dir <权重目录>`；直接运行时默认监听 `127.0.0.1:8787`。环境变量 `PORT` 可设端口，`GUANDAM_BIND_HOST` 可设监听 IP（例如 `0.0.0.0`），`GUANDAM_BUDGET_MS` 设置兼容接口搜索预算（默认 18000，搜索引擎上限 18000 毫秒）。原生 `/decide` 的默认预算仍为 3000 毫秒，可在请求中用 `budgetMs` 设置。

## 接入 guandancomp

在游戏中配置外部 AI，选择 OpenAI 兼容接口：同机 Base URL 填 `http://127.0.0.1:8788/v1`；其他局域网机器填 `http://<Bot电脑的局域网IP>:8788/v1`。模型名称填写 `guandambot-champion`，超时设为 30 秒或更长，密钥留空。游戏服务器发送的实际用户消息须包含游戏的 `view` 和 `choices`；这不是通用大语言模型接口。

`GET /health` 显示模型加载状态；`POST /decide` 是原生接口；`POST /v1/chat/completions` 是游戏兼容接口。检查健康状态时三个 `...NetLoaded` 应为 true。搜索时间不是严格的响应时限，若请求失败或超时，游戏会回退到内置初级 AI。

接口目前没有认证或加密，只供可信局域网使用，不要暴露到公网。其他机器无法连接时，检查 Windows 防火墙是否允许可信局域网访问 TCP 8788。要限制为本机访问，可在启动前把 `GUANDAM_BIND_HOST` 设为 `127.0.0.1`。
