param(
    [int]$IdleMemoryMiB = 2500,
    [int]$IdleUtilization = 15,
    [int]$StableSamples = 6
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot

$pythonExe = 'E:\emoji\emoji-compressor\.venv\Scripts\python.exe'
$runRoot = Join-Path $projectRoot 'artifacts\distillation-v5'
$cacheDir = Join-Path $projectRoot 'artifacts\model-cache'
$searchDir = Join-Path $projectRoot 'artifacts\multi-repo\search'
$qwenDocuments = Join-Path $projectRoot 'artifacts\qwen4-multi-repo\qwen-documents-f16.npy'
$baseStudent = Join-Path $projectRoot 'artifacts\distilled-bge-repaired\best'
$stageOne = Join-Path $projectRoot 'artifacts\distilled-bge-v5-all'
$stageTwo = Join-Path $projectRoot 'artifacts\distilled-bge-v5-curated'

New-Item -ItemType Directory -Force -Path $runRoot | Out-Null

function Write-Stage([string]$message) {
    $stamp = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
    Write-Output "[$stamp] $message"
}

function Invoke-Python([string[]]$arguments) {
    & $pythonExe @arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed with exit code ${LASTEXITCODE}: $($arguments -join ' ')"
    }
}

Write-Stage '等待GPU空闲，避免与五仓库批处理争抢显存'
$stable = 0
while ($stable -lt $StableSamples) {
    $state = (& nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | Select-Object -First 1).Split(',')
    $memory = [int]$state[0].Trim()
    $utilization = [int]$state[1].Trim()
    if ($memory -le $IdleMemoryMiB -and $utilization -le $IdleUtilization) {
        $stable++
    } else {
        $stable = 0
    }
    Write-Stage "GPU memory=${memory}MiB utilization=${utilization}% stable=${stable}/${StableSamples}"
    if ($stable -lt $StableSamples) { Start-Sleep -Seconds 10 }
}

Write-Stage '构建3347条完整Qwen困难候选监督'
Invoke-Python @(
    'scripts\build_distillation_supervision_local.py',
    '--search-dir', $searchDir,
    '--queries', (Join-Path $runRoot 'train-queries.json'),
    '--qwen-documents', $qwenDocuments,
    '--cache-dir', $cacheDir,
    '--output', (Join-Path $runRoot 'supervision.npz'),
    '--metadata', (Join-Path $runRoot 'supervision-metadata.json'),
    '--candidates', '8', '--batch-size', '16', '--max-length', '128'
)

Write-Stage '构建147条人工锚点的定向困难候选监督'
Invoke-Python @(
    'scripts\build_distillation_supervision_local.py',
    '--search-dir', $searchDir,
    '--queries', 'artifacts\distillation\curated-positive-queries.json',
    '--qwen-documents', $qwenDocuments,
    '--cache-dir', $cacheDir,
    '--output', (Join-Path $runRoot 'curated-supervision.npz'),
    '--metadata', (Join-Path $runRoot 'curated-supervision-metadata.json'),
    '--candidates', '8', '--batch-size', '16', '--max-length', '128'
)

Write-Stage '阶段一：完整监督低学习率训练'
Invoke-Python @(
    'scripts\train_distilled_bge.py',
    '--supervision', (Join-Path $runRoot 'supervision.npz'),
    '--cache-dir', $cacheDir,
    '--output-dir', $stageOne,
    '--model', $baseStudent,
    '--epochs', '1', '--batch-size', '8', '--learning-rate', '0.000002',
    '--max-length', '128', '--last-layers', '2', '--positive-info-weight', '0.05',
    '--sample-buckets', 'general', 'positive', 'negative', 'contrast',
    '--temperature', '0.05', '--seed', '20260802'
)

Write-Stage '阶段二：人工锚点定向校准'
Invoke-Python @(
    'scripts\train_distilled_bge.py',
    '--supervision', (Join-Path $runRoot 'curated-supervision.npz'),
    '--cache-dir', $cacheDir,
    '--output-dir', $stageTwo,
    '--model', (Join-Path $stageOne 'best'),
    '--epochs', '2', '--batch-size', '8', '--learning-rate', '0.000001',
    '--max-length', '128', '--last-layers', '2', '--positive-info-weight', '0.10',
    '--sample-buckets', 'general', 'positive', 'negative', 'contrast',
    '--temperature', '0.05', '--seed', '20260802'
)

Write-Stage '训练完成，等待主流程评估，不自动覆盖当前模型'
[IO.File]::WriteAllText((Join-Path $runRoot "training.done"), (Get-Date).ToString("o"), [Text.UTF8Encoding]::new($false))

