$ErrorActionPreference = "Stop"
$env:WSL_UTF8 = "1"

Write-Host "Stopping TEKNOFEST Savasan IHA simulation stack..."
wsl -d Ubuntu-24.04 -- bash -lc "cd /mnt/c/savasan_iha && docker compose -f docker/docker-compose.yml down --remove-orphans"
exit $LASTEXITCODE
