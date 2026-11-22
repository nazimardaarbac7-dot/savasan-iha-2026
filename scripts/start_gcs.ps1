param(
    [int]$Port = 8080,
    [switch]$StartCamBridge
)

$ErrorActionPreference = "Stop"

if ($StartCamBridge) {
    Write-Host "Starting ROS 2 camera bridge inside savasan-sim on port 8081..."
    Start-Process -NoNewWindow -FilePath "wsl" -ArgumentList @(
        "-d", "Ubuntu-24.04", "--", "docker", "exec", "savasan-sim",
        "bash", "-lc", "source /opt/ros/jazzy/setup.bash && python3 /workspace/src/gcs/cam_bridge.py"
    )
}

Write-Host "Starting TEKNOFEST Savasan IHA Web GCS on http://127.0.0.1:$Port ..."
uv run --python 3.12 --with fastapi --with "uvicorn[standard]" --with httpx --with pymavlink --with opencv-contrib-python-headless --with numpy `
    uvicorn src.gcs.server:app --host 127.0.0.1 --port $Port
