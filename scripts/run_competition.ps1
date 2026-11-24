param(
    [ValidateSet("auto", "hybrid", "gazebo", "openvino", "onnx", "tensorrt")]
    [string]$Detector = "auto",
    [ValidateSet("competition", "demo")]
    [string]$Mode = "demo",
    [ValidateSet(2, 4, 6, 8)]
    [int]$Rivals = 2,
    [switch]$NoRivals
)

$ErrorActionPreference = "Stop"
$extra = if ($NoRivals) { "--no-rivals" } else { "" }

Write-Host "Running TEKNOFEST 2026 Savasan IHA autonomous sortie (--mode $Mode --rivals $Rivals --detector $Detector $extra)..."
& docker exec savasan-sim bash -lc "source /opt/ros/jazzy/setup.bash && RIVAL_COUNT=$Rivals python3 /workspace/src/mission_runner.py --mode $Mode --rivals $Rivals --detector $Detector $extra"
exit $LASTEXITCODE
