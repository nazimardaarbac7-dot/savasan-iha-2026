param(
    [switch]$Headless,
    [switch]$Build,
    [ValidateSet(2, 4, 6, 8)]
    [int]$Rivals = 2
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$headlessVal = if ($Headless) { "1" } else { "0" }

$composeArgs = @("-f", "docker/docker-compose.yml")
$hasNvidia = $false
try {
    & nvidia-smi -L *> $null
    if ($LASTEXITCODE -eq 0) { $hasNvidia = $true }
} catch {}

if ($hasNvidia -and (Test-Path (Join-Path $repoRoot "docker\docker-compose.wsl-nvidia.yml"))) {
    $composeArgs += @("-f", "docker/docker-compose.wsl-nvidia.yml")
    Write-Host "NVIDIA GPU hardware acceleration (WSL2 D3D12 + CUDA) enabled."
}

$env:SIM_HEADLESS = $headlessVal
$env:RIVAL_COUNT = "$Rivals"

Write-Host "Starting TEKNOFEST Savasan IHA simulation stack (SIM_HEADLESS=$headlessVal, RIVAL_COUNT=$Rivals)..."
Push-Location $repoRoot
try {
    if ($Build) {
        & docker compose @composeArgs build
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    & docker compose @composeArgs up -d --force-recreate
    if ($LASTEXITCODE -ne 0 -and $hasNvidia) {
        Write-Warning "NVIDIA compose override failed; retrying with CPU/Software GL..."
        & docker compose -f docker/docker-compose.yml up -d --force-recreate
    }
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}
Write-Host "Stack started. Web YKI: http://127.0.0.1:8080 | Mock server: http://localhost:8000/api/scoreboard | Stop: .\scripts\stop_sim.ps1"
