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
if [ "${RIVAL_COUNT}" -ge 8 ]; then
    WORLD_FILE="/workspace/sim/worlds/savasan_arena_9uav.sdf"
elif [ "${RIVAL_COUNT}" -ge 6 ]; then
    WORLD_FILE="/workspace/sim/worlds/savasan_arena_7uav.sdf"
elif [ "${RIVAL_COUNT}" -ge 4 ]; then
    WORLD_FILE="/workspace/sim/worlds/savasan_arena_5uav.sdf"
else
    WORLD_FILE="/workspace/sim/worlds/savasan_arena.sdf"
fi

EFFECTIVE_HEADLESS="${SIM_HEADLESS:-0}"
if [ "${EFFECTIVE_HEADLESS}" = "0" ] && [ ! -S /tmp/.X11-unix/X0 ]; then
    echo "[entrypoint][WARN] X11/WSLg socket (/tmp/.X11-unix/X0) missing; switching to Headless (-s) so camera & SITLs stay online."
    EFFECTIVE_HEADLESS=1
fi

if [ "${LIBGL_ALWAYS_SOFTWARE:-1}" = "0" ] && [ "${GALLIUM_DRIVER:-}" = "d3d12" ]; then
    if [ ! -e /dev/dxg ] || [ ! -f /usr/lib/wsl/lib/libd3d12.so ]; then
        echo "[entrypoint][WARN] WSLg D3D12 device/lib missing; falling back to Software GL (llvmpipe)."
        export LIBGL_ALWAYS_SOFTWARE=1
        export GALLIUM_DRIVER=llvmpipe
    fi
fi

launch_gazebo() {
    local headless_flag="$1"
    local -a gz_args=(-v 3 -r)
    if [ "${headless_flag}" = "1" ]; then
        gz_args+=(-s)
    fi
    echo "[entrypoint] Starting Gazebo Harmonic (headless=${headless_flag}, gl_sw=${LIBGL_ALWAYS_SOFTWARE:-1}, gallium=${GALLIUM_DRIVER:-default}, RIVAL_COUNT=${RIVAL_COUNT})..."
    gz sim "${gz_args[@]}" "${WORLD_FILE}" > /tmp/gz_sim.log 2>&1 &
    GZ_PID=$!
}

cleanup() {
    echo "[entrypoint] Shutting down processes..."
    kill "${CAM_BRIDGE_PID:-}" "${BRIDGE_PID:-}" "${SITL_PID:-}" "${ROS_BRIDGE_PID:-}" "${GZ_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

launch_gazebo "${EFFECTIVE_HEADLESS}"
RETRIED_SAFE=0

# Wait for Gazebo FDM/clock readiness; self-heal with Software GL + Headless if hardware GL/WSLg crashes early
echo "[entrypoint] Waiting for Gazebo FDM socket / world startup..."
for _ in $(seq 1 45); do
    if gz topic -l 2>/dev/null | grep -q "/clock"; then
        break
    fi
    if ! kill -0 "${GZ_PID}" 2>/dev/null; then
        echo "[entrypoint][WARN] Gazebo process exited early (see /tmp/gz_sim.log):"
        tail -n 15 /tmp/gz_sim.log || true
        if [ "${RETRIED_SAFE}" = "0" ] && { [ "${LIBGL_ALWAYS_SOFTWARE:-1}" = "0" ] || [ "${EFFECTIVE_HEADLESS}" = "0" ]; }; then
            echo "[entrypoint][WARN] Retrying automatically with Software GL (llvmpipe) + Headless (-s)..."
            export LIBGL_ALWAYS_SOFTWARE=1
            export GALLIUM_DRIVER=llvmpipe
            EFFECTIVE_HEADLESS=1
            RETRIED_SAFE=1
            launch_gazebo 1
            continue
        fi
        echo "[entrypoint][ERROR] Gazebo failed even in safe Software GL + Headless mode."
        exit 1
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
