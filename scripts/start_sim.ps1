param(
    [switch]$Headless,
    [switch]$Build,
    [ValidateSet(2, 4)]
    [int]$Rivals = 2
)

$ErrorActionPreference = "Stop"
$env:WSL_UTF8 = "1"
$headlessVal = if ($Headless) { "1" } else { "0" }

$cmd = "cd /mnt/c/savasan_iha && export SIM_HEADLESS=$headlessVal RIVAL_COUNT=$Rivals && "
$cmd += "COMPOSE_FILES='-f docker/docker-compose.yml'; "
$cmd += "if nvidia-smi -L >/dev/null 2>&1 && docker info --format '{{.Runtimes}}' | grep -qi nvidia; then "
$cmd += "COMPOSE_FILES='-f docker/docker-compose.yml -f docker/docker-compose.nvidia.yml'; echo 'NVIDIA GPU hardware acceleration enabled.'; fi; "
if ($Build) {
    $cmd += "docker compose `$COMPOSE_FILES build && "
}
$cmd += "docker compose `$COMPOSE_FILES up -d --force-recreate"

Write-Host "Starting TEKNOFEST Savasan IHA simulation stack (SIM_HEADLESS=$headlessVal, RIVAL_COUNT=$Rivals)..."
wsl -d Ubuntu-24.04 -- bash -lc $cmd
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
Write-Host "Stack started. Web YKI: http://127.0.0.1:8080 | Mock server: http://localhost:8000/api/scoreboard | Stop: .\scripts\stop_sim.ps1"
