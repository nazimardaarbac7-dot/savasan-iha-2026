#!/usr/bin/env bash
set -euo pipefail

set +u
source /opt/ros/jazzy/setup.bash
set -u

sed -i 's/\r$//' /workspace/sim/scripts/launch_multi_sitl.sh

QR_TEX="/workspace/sim/models/qr_kamikaze_target/materials/textures/qr_code.png"
if [ ! -f "$QR_TEX" ]; then
    python3 /workspace/sim/scripts/generate_qr_texture.py
fi

RIVAL_COUNT="${RIVAL_COUNT:-2}"
MAX_TEAMS=$(( RIVAL_COUNT + 1 ))
if [ "${RIVAL_COUNT}" -ge 4 ]; then
    WORLD_FILE="/workspace/sim/worlds/savasan_arena_5uav.sdf"
else
    WORLD_FILE="/workspace/sim/worlds/savasan_arena.sdf"
fi
GZ_ARGS=(-v 3 -r)
if [ "${SIM_HEADLESS:-0}" = "1" ]; then
    GZ_ARGS+=(-s)
fi

echo "[entrypoint] Starting Gazebo Harmonic (SIM_HEADLESS=${SIM_HEADLESS:-0}, RIVAL_COUNT=${RIVAL_COUNT})..."
gz sim "${GZ_ARGS[@]}" "${WORLD_FILE}" &
GZ_PID=$!

cleanup() {
    echo "[entrypoint] Shutting down processes..."
    kill "${CAM_BRIDGE_PID:-}" "${BRIDGE_PID:-}" "${SITL_PID:-}" "${ROS_BRIDGE_PID:-}" "${GZ_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# Wait for Gazebo FDM port 9002 (ownship) before starting ArduPlane SITL
echo "[entrypoint] Waiting for Gazebo FDM socket / world startup..."
for _ in $(seq 1 45); do
    if gz topic -l 2>/dev/null | grep -q "/clock"; then
        break
    fi
    sleep 1
done

echo "[entrypoint] Starting ros_gz_bridge for /clock and /uav_0/camera/*..."
ros2 run ros_gz_bridge parameter_bridge \
    /clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock \
    /uav_0/camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image \
    /uav_0/camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo \
    > /tmp/ros_gz_bridge.log 2>&1 &
ROS_BRIDGE_PID=$!

echo "[entrypoint] Starting Live Camera MJPEG Bridge on :8081..."
python3 /workspace/src/gcs/cam_bridge.py > /tmp/cam_bridge.log 2>&1 &
CAM_BRIDGE_PID=$!

echo "[entrypoint] Starting ${MAX_TEAMS}x ArduPlane Multi-SITL..."
bash /workspace/sim/scripts/launch_multi_sitl.sh &
SITL_PID=$!

SERVER_URL="${MOCK_SERVER_URL:-http://mock-server:8000}"
echo "[entrypoint] Waiting for mock-server ${SERVER_URL}/api/health..."
for _ in $(seq 1 30); do
    if curl -fsS "${SERVER_URL}/api/health" >/dev/null 2>&1; then
        break
    fi
    sleep 1
done

echo "[entrypoint] Starting sitl_to_server_bridge.py (max_teams=${MAX_TEAMS})..."
python3 /workspace/sim/scripts/sitl_to_server_bridge.py \
    --server "${SERVER_URL}" \
    --config /workspace/mock_server/arena_config.json \
    --base-port 5762 \
    --max-teams "${MAX_TEAMS}" \
    > /tmp/sitl_bridge.log 2>&1 &
BRIDGE_PID=$!

wait "${GZ_PID}"
