Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
[System.Windows.Forms.Application]::EnableVisualStyles()
$packageDir = $PSScriptRoot
$script:bot = $null
$script:startedAt = $null
$script:ready = $false

$form = New-Object Windows.Forms.Form
$form.Text = 'GuandamBot 控制台'
$iconPath = Join-Path $packageDir 'guandambot.ico'
if (Test-Path -LiteralPath $iconPath -PathType Leaf) { $form.Icon = New-Object System.Drawing.Icon($iconPath) }
$form.StartPosition = 'CenterScreen'
$form.ClientSize = New-Object Drawing.Size(680, 500)
$form.MinimumSize = New-Object Drawing.Size(696, 539)
$form.Font = New-Object Drawing.Font('Microsoft YaHei UI', 10)
$form.BackColor = [Drawing.Color]::FromArgb(246, 248, 252)

function Add-Label($text, $x, $y, $w, $h) {
  $label = New-Object Windows.Forms.Label
  $label.Text = $text; $label.SetBounds($x, $y, $w, $h)
  $form.Controls.Add($label); return $label
}
function Add-Button($text, $x, $y, $w) {
  $button = New-Object Windows.Forms.Button
  $button.Text = $text; $button.SetBounds($x, $y, $w, 38)
  $form.Controls.Add($button); return $button
}
$title = Add-Label 'GuandamBot' 25 20 400 36
$title.Font = New-Object Drawing.Font('Microsoft YaHei UI', 20, [Drawing.FontStyle]::Bold)
$subtitle = Add-Label '选择模型，启动你的掼蛋 AI 服务' 27 59 570 27
$subtitle.ForeColor = [Drawing.Color]::DimGray
$status = Add-Label '●  服务未启动' 27 102 590 30
$status.ForeColor = [Drawing.Color]::DimGray
$modelLabel = Add-Label '模型目录（包含三个 .gbnn 文件）' 27 148 590 26
$modelPath = New-Object Windows.Forms.TextBox
$modelPath.SetBounds(27, 179, 490, 30); $modelPath.Text = Join-Path $packageDir 'weights'
$form.Controls.Add($modelPath)
$browse = Add-Button '选择…' 527 176 120
$portLabel = Add-Label '端口' 27 230 60 25
$port = New-Object Windows.Forms.NumericUpDown
$port.SetBounds(27, 260, 120, 30); $port.Minimum = 1; $port.Maximum = 65535; $port.Value = 8788
$form.Controls.Add($port)
$lan = New-Object Windows.Forms.CheckBox
$lan.Text = '允许局域网访问'; $lan.Checked = $true; $lan.SetBounds(190, 260, 180, 30)
$form.Controls.Add($lan)
$budgetLabel = Add-Label '最长思考时间（秒）' 390 230 230 25
$budget = New-Object Windows.Forms.NumericUpDown
$budget.SetBounds(390, 260, 120, 30); $budget.Minimum = 1; $budget.Maximum = 18; $budget.Value = 18
$form.Controls.Add($budget)
$start = Add-Button '启动服务' 27 320 150
$stop = Add-Button '停止服务' 190 320 150
$stop.Enabled = $false
$url = Add-Label '接口地址：启动后显示' 27 385 620 25
$hint = Add-Label '局域网模式无认证，仅在可信网络使用。关闭窗口会停止本窗口启动的服务。' 27 425 620 55
$hint.ForeColor = [Drawing.Color]::DimGray

function Set-Controls($running) {
  $start.Enabled = -not $running; $stop.Enabled = $running
  $browse.Enabled = -not $running; $modelPath.Enabled = -not $running
  $port.Enabled = -not $running; $lan.Enabled = -not $running; $budget.Enabled = -not $running
}
function Stop-Bot {
  if ($script:bot -and -not $script:bot.HasExited) { Stop-Process -Id $script:bot.Id -ErrorAction SilentlyContinue }
  $script:bot = $null; $script:ready = $false; Set-Controls $false
  $status.Text = '●  服务已停止'; $status.ForeColor = [Drawing.Color]::DimGray
  $url.Text = '接口地址：启动后显示'
}
$browse.Add_Click({
  $dialog = New-Object Windows.Forms.FolderBrowserDialog
  $dialog.Description = '选择包含 belief_net.gbnn、value_net.gbnn 和 policy_net.gbnn 的目录'
  if (Test-Path -LiteralPath $modelPath.Text -PathType Container) { $dialog.SelectedPath = $modelPath.Text }
  if ($dialog.ShowDialog($form) -eq [Windows.Forms.DialogResult]::OK) { $modelPath.Text = $dialog.SelectedPath }
  $dialog.Dispose()
})
$start.Add_Click({
  $path = $modelPath.Text.Trim()
  foreach ($name in @('belief_net.gbnn', 'value_net.gbnn', 'policy_net.gbnn')) {
    if (-not (Test-Path -LiteralPath (Join-Path $path $name) -PathType Leaf)) {
      [Windows.Forms.MessageBox]::Show($form, "模型目录缺少 $name。请选择包含三个模型文件的目录。", '无法启动') | Out-Null; return
    }
  }
  $portNumber = [int]$port.Value
  $listener = $null
  try {
    $listener = New-Object Net.Sockets.TcpListener([Net.IPAddress]::Any, $portNumber)
    $listener.Start(); $listener.Stop(); $listener = $null
  } catch {
    if ($listener) { $listener.Stop() }
    [Windows.Forms.MessageBox]::Show($form, "端口 $portNumber 已被占用或不可用，请更换端口。", '无法启动') | Out-Null; return
  }
  try {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = Join-Path $packageDir 'guandan-server.exe'
    $psi.WorkingDirectory = $packageDir
    $psi.Arguments = '--weights-dir "' + $path.Replace('"','') + '"'
    $psi.UseShellExecute = $false; $psi.CreateNoWindow = $true
    $psi.EnvironmentVariables['PORT'] = "$portNumber"
    $psi.EnvironmentVariables['GUANDAM_BIND_HOST'] = if ($lan.Checked) { '0.0.0.0' } else { '127.0.0.1' }
    $psi.EnvironmentVariables['GUANDAM_BUDGET_MS'] = [string]([int]$budget.Value * 1000)
    $script:bot = [System.Diagnostics.Process]::Start($psi)
    $script:startedAt = Get-Date; $script:ready = $false; Set-Controls $true
    $status.Text = '●  正在启动并加载模型…'; $status.ForeColor = [Drawing.Color]::DarkOrange
  } catch { [Windows.Forms.MessageBox]::Show($form, "启动失败：$($_.Exception.Message)", '无法启动') | Out-Null }
})
$stop.Add_Click({ Stop-Bot })
$timer = New-Object Windows.Forms.Timer
$timer.Interval = 1000
$timer.Add_Tick({
  if (-not $script:bot) { return }
  if ($script:bot.HasExited) {
    Stop-Bot; $status.Text = '●  服务已退出'; $status.ForeColor = [Drawing.Color]::Firebrick; return
  }
  if (-not $script:ready) {
    try {
      $health = Invoke-RestMethod -Uri "http://127.0.0.1:$([int]$port.Value)/health" -TimeoutSec 1 -UseBasicParsing
      if ($health.engine -eq 'guandam-bot' -and $health.beliefNetLoaded -and $health.valueNetLoaded -and $health.policyNetLoaded) {
        $script:ready = $true; $status.Text = '●  服务运行中 · 三个模型已加载'; $status.ForeColor = [Drawing.Color]::ForestGreen
        $ip = '127.0.0.1'
        if ($lan.Checked) {
          $addresses = @(Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue | Where-Object { $_.IPAddress -notmatch '^(127\.|169\.254\.)' -and $_.PrefixOrigin -ne 'WellKnown' } | Select-Object -ExpandProperty IPAddress)
          $candidate = $addresses | Where-Object { $_ -match '^192\.168\.' } | Select-Object -First 1
          if (-not $candidate) { $candidate = $addresses | Select-Object -First 1 }
          if ($candidate) { $ip = $candidate }
        }
        $url.Text = "接口地址：http://${ip}:$([int]$port.Value)/v1"
      }
    } catch {}
    if (-not $script:ready -and ((Get-Date) - $script:startedAt).TotalSeconds -gt 15) {
      Stop-Bot; $status.Text = '●  启动失败，请检查模型文件'; $status.ForeColor = [Drawing.Color]::Firebrick
      [Windows.Forms.MessageBox]::Show($form, '服务未在 15 秒内加载全部三个模型。请检查模型文件格式及端口。', '启动失败') | Out-Null
    }
  }
})
$form.Add_FormClosing({ $timer.Stop(); Stop-Bot })
$timer.Start()
[void]$form.ShowDialog()
