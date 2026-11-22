param(
    [ValidateSet("hybrid", "gazebo", "openvino")]
    [string]$Detector = "hybrid",
    [switch]$NoRivals
)

$ErrorActionPreference = "Stop"
$extra = if ($NoRivals) { "--no-rivals" } else { "" }

Write-Host "Running TEKNOFEST 2026 Savasan IHA full autonomous sortie (--demo --detector $Detector $extra)..."
wsl -d Ubuntu-24.04 -- docker exec savasan-sim bash -lc "source /opt/ros/jazzy/setup.bash && python3 /workspace/src/mission_runner.py --demo --detector $Detector $extra"
