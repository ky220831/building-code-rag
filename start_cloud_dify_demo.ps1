$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$cloudflared = @(
    "C:\Program Files\cloudflared\cloudflared.exe",
    "C:\Program Files (x86)\cloudflared\cloudflared.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $cloudflared) {
    $cmd = Get-Command cloudflared -ErrorAction SilentlyContinue
    if ($cmd) { $cloudflared = $cmd.Source }
    else { throw "未找到 cloudflared.exe，请先安装 Cloudflare.cloudflared" }
}

Write-Host "1. 启动 FastAPI 后端 (0.0.0.0:8000)..." -ForegroundColor Cyan
$apiProc = Start-Process -FilePath "python" -ArgumentList "-m", "uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000" -WorkingDirectory $PSScriptRoot -PassThru

$ready = $false
for ($i = 0; $i -lt 45; $i++) {
    try {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -TimeoutSec 2
        if ($resp.status -eq "ok") {
            $ready = $true
            break
        }
    } catch {
        Start-Sleep -Seconds 1
    }
}

if (-not $ready) {
    Write-Host "FastAPI 8000 端口启动超时，请检查日志。" -ForegroundColor Red
    exit 1
}

Write-Host "   FastAPI 已就绪！本地文档接口：http://127.0.0.1:8000/docs" -ForegroundColor Green
Write-Host "2. 启动 Cloudflare Tunnel 暴露公网 HTTPS 给云端 Dify..." -ForegroundColor Cyan

$logFile = Join-Path $PSScriptRoot "data\processed\cloudflared.log"
if (Test-Path $logFile) { Remove-Item $logFile -Force }

$cfProc = Start-Process -FilePath $cloudflared -ArgumentList "tunnel", "--url", "http://127.0.0.1:8000", "--no-autoupdate", "--logfile", $logFile -PassThru

$tunnelUrl = $null
for ($i = 0; $i -lt 30; $i++) {
    if (Test-Path $logFile) {
        $logText = Get-Content $logFile -Raw -ErrorAction SilentlyContinue
        if ($logText -match 'https://[a-zA-Z0-9-]+\.trycloudflare\.com') {
            $tunnelUrl = $Matches[0]
            break
        }
    }
    Start-Sleep -Seconds 1
}

if ($tunnelUrl) {
    Write-Host ""
    Write-Host "============================================================" -ForegroundColor Green
    Write-Host " 云端 Dify 联调已就绪！请把以下信息填入 https://cloud.dify.ai" -ForegroundColor Green
    Write-Host "============================================================" -ForegroundColor Green
    Write-Host "公网地址 (RAG_BASE_URL) : $tunnelUrl"
    Write-Host "外部知识库 Endpoint      : $tunnelUrl/dify"
    Write-Host "API Key (RAG_API_KEY)    : demo-123456"
    Write-Host "Knowledge ID (权限测试)  : public_codes  (或 admin_codes)"
    Write-Host "本地 Swagger 界面        : http://127.0.0.1:8000/docs"
    Write-Host "============================================================" -ForegroundColor Green
    Write-Host "按 Ctrl+C 停止服务和穿透隧道..."
} else {
    Write-Host "暂未从日志匹配到 trycloudflare.com 地址，请查看：$logFile" -ForegroundColor Yellow
}

try {
    Wait-Process -Id $apiProc.Id
} finally {
    if ($cfProc -and -not $cfProc.HasExited) { Stop-Process -Id $cfProc.Id -Force }
    if ($apiProc -and -not $apiProc.HasExited) { Stop-Process -Id $apiProc.Id -Force }
}
