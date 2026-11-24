$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot

Write-Host "Stopping TEKNOFEST Savasan IHA simulation stack..."
Push-Location $repoRoot
try {
    & docker compose -f docker/docker-compose.yml down --remove-orphans
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
