#!/usr/bin/env bash
set -euo pipefail

CONFIG_PATH="${ARENA_CONFIG_PATH:-/workspace/mock_server/arena_config.json}"
RIVAL_COUNT="${RIVAL_COUNT:-2}"
MAX_TEAMS=$(( RIVAL_COUNT + 1 ))
BASE_PARM="/opt/ardupilot/gazebo-zephyr.parm"
CUSTOM_PARM="/workspace/sim/params/savasan_zephyr.parm"
LOG_DIR="/tmp/sitl/logs"
mkdir -p "${LOG_DIR}"

readarray -t TEAMS < <(python3 - <<PY
import json
with open("${CONFIG_PATH}", "r", encoding="utf-8") as fh:
    cfg = json.load(fh)
orig = cfg["origin"]
for t in cfg["teams"][:${MAX_TEAMS}]:
    # Gazebo ArduPilotPlugin adds each model's ENU displacement relative to world origin
    print(f"{t['sitl_instance']} {t['takim_numarasi']} {orig['lat']} {orig['lon']} {orig['alt']} 0.0")
PY
)

PIDS=()
cleanup() {
    for p in "${PIDS[@]:-}"; do
        kill "$p" 2>/dev/null || true
    done
}
trap cleanup EXIT INT TERM

for row in "${TEAMS[@]}"; do
    read -r inst tid lat lon alt hdg <<<"$row"
    workdir="/tmp/sitl/uav_${inst}"
    rm -rf "$workdir"
    mkdir -p "$workdir"
    echo "SYSID_THISMAV ${tid}" > "${workdir}/team.parm"

    extra_args=()
    if [ "$inst" = "0" ]; then
        extra_args+=(--serial4 "udpclient:${QGC_HOST:-host.docker.internal}:14550")
    fi

    echo "[multi-sitl] Starting ArduPlane instance=${inst} sysid=${tid} origin=${lat},${lon},${alt},${hdg}"
    (
        cd "$workdir"
        exec /opt/ardupilot/arduplane \
            -w \
            --model JSON \
            -I "${inst}" \
            --sysid "${tid}" \
            --home "${lat},${lon},${alt},${hdg}" \
            --defaults "${BASE_PARM},${CUSTOM_PARM},${workdir}/team.parm" \
            --serial0 "tcp:0" \
            --serial1 "tcp:2" \
            --serial2 "tcp:3" \
            "${extra_args[@]}" \
            > "${LOG_DIR}/uav_${inst}.log" 2>&1
    ) &
    PIDS+=($!)
done

wait -n "${PIDS[@]}"
