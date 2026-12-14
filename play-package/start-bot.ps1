$ErrorActionPreference = 'Stop'
if (-not $env:GUANDAM_BIND_HOST) { $env:GUANDAM_BIND_HOST = '0.0.0.0' }
if (-not $env:PORT) { $env:PORT = '8788' }
& (Join-Path $PSScriptRoot 'guandan-server.exe') --weights-dir (Join-Path $PSScriptRoot 'weights')
exit $LASTEXITCODE
