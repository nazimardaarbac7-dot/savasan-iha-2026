"""Cross-platform (Windows/WSL2 & Linux) simulation and mission lifecycle manager for Web YKI."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import os
from pathlib import Path
import platform
import shutil
import subprocess
import threading
from typing import Any, Deque, Dict, List, Optional

from src.vision.detector import detect_hardware_accelerators

VALID_MODES = {"competition", "demo"}
VALID_RIVAL_COUNTS = {2, 4, 6, 8}
VALID_DETECTORS = {"auto", "hybrid", "gazebo", "openvino", "onnx", "tensorrt"}


@dataclass
class _CommandResult:
    ok: bool
    returncode: int
    stdout: str
    stderr: str


def _wsl_path(win_path: Path) -> str:
    s = str(win_path.resolve())
    if len(s) >= 2 and s[1] == ":":
        drive = s[0].lower()
        rest = s[2:].replace("\\", "/")
        return f"/mnt/{drive}{rest}"
    return s.replace("\\", "/")


def _find_docker_bin() -> Optional[str]:
    """Locate native docker CLI on host PATH or standard Docker Desktop location."""
    found = shutil.which("docker")
    if found:
        return found
    if platform.system().lower() == "windows":
        prog_files = os.environ.get("ProgramFiles", r"C:\Program Files")
        candidate = Path(prog_files) / "Docker" / "Docker" / "resources" / "bin" / "docker.exe"
        if candidate.exists():
            return str(candidate)
    return None


def _resolve_wsl_distro() -> Optional[str]:
    """Resolve user's Linux WSL distro dynamically for teammates with varying setups."""
    env_distro = os.environ.get("WSL_DISTRO", "").strip()
    if env_distro:
        return env_distro
    try:
        proc = subprocess.run(["wsl", "-l", "-q"], capture_output=True, timeout=4.0)
        raw = proc.stdout.decode("utf-16-le", errors="ignore").replace("\x00", "")
        distros = [ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.strip().lower().startswith("docker-desktop")]
        if "Ubuntu-24.04" in distros:
            return "Ubuntu-24.04"
        for d in distros:
            if "ubuntu" in d.lower():
                return d
        return distros[0] if distros else None
    except Exception:
        return None


class SimulationProcessManager:
    """Controls Docker Compose simulation stack and MissionRunner from Web YKI."""

    def __init__(self, repo_root: Path, artifacts_dir: Path, wsl_distro: Optional[str] = None) -> None:
        self.repo_root = Path(repo_root)
        self.artifacts_dir = Path(artifacts_dir)
        self.is_windows = platform.system().lower() == "windows"
        self._docker_bin = _find_docker_bin()
        self._use_native_docker = bool(self.is_windows and self._docker_bin is not None)
        self.wsl_distro = wsl_distro if wsl_distro is not None else (_resolve_wsl_distro() if self.is_windows else None)
        self._lock = threading.Lock()
        self._mission_proc: Optional[subprocess.Popen] = None
        self._mission_mode: Optional[str] = None
        self._mission_rivals: Optional[int] = None
        self._logs: Deque[str] = deque(maxlen=250)
        self._last_sim_headless: Optional[bool] = None
        self._last_rival_count: Optional[int] = None
        self._env_cache: Optional[Dict[str, Any]] = None

    def _append_log(self, line: str) -> None:
        clean = line.rstrip("\r\n")
        if clean:
            with self._lock:
                self._logs.append(clean)

    def _wrap_shell(self, bash_cmd: str) -> List[str]:
        if self.is_windows:
            if self.wsl_distro:
                return ["wsl", "-d", self.wsl_distro, "--", "bash", "-lc", bash_cmd]
            return ["wsl", "--", "bash", "-lc", bash_cmd]
        return ["bash", "-lc", bash_cmd]

    def _run_cmd(
        self,
        cmd_args: List[str],
        cwd: Optional[Path] = None,
        extra_env: Optional[Dict[str, str]] = None,
        timeout_s: float = 45.0,
    ) -> _CommandResult:
        env = None
        if extra_env:
            env = dict(os.environ)
            env.update(extra_env)
        try:
            proc = subprocess.run(
                cmd_args,
                cwd=str(cwd) if cwd is not None else None,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                encoding="utf-8",
                errors="replace",
            )
            return _CommandResult(
                ok=proc.returncode == 0,
                returncode=proc.returncode,
                stdout=proc.stdout.strip(),
                stderr=proc.stderr.strip(),
            )
        except Exception as exc:
            return _CommandResult(ok=False, returncode=-1, stdout="", stderr=str(exc))

    def _run_bash(self, bash_cmd: str, timeout_s: float = 45.0) -> _CommandResult:
        return self._run_cmd(self._wrap_shell(bash_cmd), timeout_s=timeout_s)

    def _run_native_docker(
        self,
        docker_args: List[str],
        cwd: Optional[Path] = None,
        extra_env: Optional[Dict[str, str]] = None,
        timeout_s: float = 45.0,
    ) -> _CommandResult:
        assert self._docker_bin is not None
        return self._run_cmd([self._docker_bin, *docker_args], cwd=cwd, extra_env=extra_env, timeout_s=timeout_s)

    def detect_environment(self, force: bool = False) -> Dict[str, Any]:
        """Detect host OS, Docker Engine, NVIDIA GPU availability, and AI runtimes."""
        if self._env_cache is not None and not force:
            return dict(self._env_cache)
        accel = detect_hardware_accelerators()
        nvidia_host = bool(accel.get("nvidia_gpu"))

        if self._use_native_docker:
            probe_info = self._run_native_docker(
                ["info", "--format", "{{.OperatingSystem}} {{.Runtimes}}"],
                timeout_s=6.0,
            )
            docker_ok = probe_info.ok
            out_l = probe_info.stdout.lower()
            nvidia_docker = bool(nvidia_host and docker_ok and ("nvidia" in out_l or "docker desktop" in out_l))
        else:
            if not nvidia_host and self.is_windows:
                probe = self._run_bash(
                    "nvidia-smi -L >/dev/null 2>&1 && docker info --format '{{.Runtimes}}' | grep -qi nvidia",
                    timeout_s=6.0,
                )
                nvidia_host = probe.ok
            elif nvidia_host:
                probe_rt = self._run_bash("docker info --format '{{.Runtimes}}' | grep -qi nvidia", timeout_s=6.0)
                if not probe_rt.ok:
                    nvidia_host = False
            docker_ok = self._docker_bin is not None or self._run_bash("command -v docker >/dev/null 2>&1", timeout_s=6.0).ok
            nvidia_docker = nvidia_host

        info = {
            "os": platform.system(),
            "docker_available": docker_ok,
            "nvidia_docker": nvidia_docker,
            "gpu_mode": "NVIDIA Hardware GL + CUDA" if nvidia_docker else "CPU / WSLg Software GL",
            "accelerators": accel,
        }
        self._env_cache = info
        return dict(info)

    def _compose_args_list(self, env_info: Dict[str, Any]) -> List[str]:
        args = ["-f", "docker/docker-compose.yml"]
        if env_info.get("nvidia_docker"):
            if self.is_windows and (self.repo_root / "docker" / "docker-compose.wsl-nvidia.yml").exists():
                args.extend(["-f", "docker/docker-compose.wsl-nvidia.yml"])
            elif (self.repo_root / "docker" / "docker-compose.nvidia.yml").exists():
                args.extend(["-f", "docker/docker-compose.nvidia.yml"])
        return args

    def _compose_files_flag(self, env_info: Dict[str, Any]) -> str:
        return " ".join(self._compose_args_list(env_info))

    def _repo_posix(self) -> str:
        return _wsl_path(self.repo_root) if self.is_windows else str(self.repo_root.resolve())

    def _inspect_containers(self) -> Dict[str, Any]:
        sim_running = False
        mock_running = False
        headless = self._last_sim_headless
        rival_count = self._last_rival_count or 2

        if self._use_native_docker:
            ps_res = self._run_native_docker(
                ["ps", "--filter", "name=savasan-", "--format", "{{.Names}}|{{.Status}}"],
                timeout_s=8.0,
            )
            env_res = self._run_native_docker(
                ["inspect", "-f", "{{range .Config.Env}}{{println .}}{{end}}", "savasan-sim"],
                timeout_s=8.0,
            )
            ps_text = ps_res.stdout if ps_res.ok else ""
            env_text = env_res.stdout if env_res.ok else ""
        else:
            res = self._run_bash(
                "docker ps --filter 'name=savasan-' --format '{{.Names}}|{{.Status}}' ; "
                "echo '---ENV---' ; "
                "docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' savasan-sim 2>/dev/null || true",
                timeout_s=8.0,
            )
            if res.ok and res.stdout:
                ps_text, _, env_text = res.stdout.partition("---ENV---")
            else:
                ps_text, env_text = "", ""

        for line in ps_text.splitlines():
            if line.startswith("savasan-sim|"):
                sim_running = True
            elif line.startswith("savasan-mock-server|"):
                mock_running = True
        for eline in env_text.splitlines():
            if eline.startswith("SIM_HEADLESS="):
                headless = eline.split("=", 1)[1].strip() == "1"
            elif eline.startswith("RIVAL_COUNT="):
                try:
                    rival_count = int(eline.split("=", 1)[1].strip())
                except ValueError:
                    pass

        return {
            "sim_running": sim_running,
            "mock_server_running": mock_running,
            "headless": headless,
            "rival_count": rival_count,
        }

    def start_sim(self, headless: bool = False, rival_count: int = 2) -> Dict[str, Any]:
        if rival_count not in VALID_RIVAL_COUNTS:
            raise ValueError(f"rival_count must be one of {sorted(VALID_RIVAL_COUNTS)}")
        env_info = self.detect_environment()
        headless_val = 1 if headless else 0
        self._append_log(f"[YKI] Starting simulation (headless={headless_val}, rivals={rival_count}, gpu={env_info['nvidia_docker']})...")

        # On Windows, launching 3D Gazebo GUI needs real /mnt/wslg/.X11-unix/X0 from Linux WSL distro.
        use_wsl_for_gui = bool(self.is_windows and not headless and self.wsl_distro)
        if self._use_native_docker and not use_wsl_for_gui:
            if self.is_windows and not headless and not self.wsl_distro:
                self._append_log(
                    "[YKI][BILGI] 3B Gazebo masaustu penceresi icin WSL2 Ubuntu/WSLg gerekli; Web YKI kamerasi icin Headless mod otomatik aciliyor."
                )
                headless = True
                headless_val = 1
            compose_args = self._compose_args_list(env_info)
            res = self._run_native_docker(
                ["compose", *compose_args, "up", "-d", "--force-recreate"],
                cwd=self.repo_root,
                extra_env={"SIM_HEADLESS": str(headless_val), "RIVAL_COUNT": str(rival_count)},
                timeout_s=90.0,
            )
            if not res.ok and env_info.get("nvidia_docker"):
                self._append_log(
                    f"[YKI][WARN] NVIDIA Docker katmani baslatilamadi ({res.stderr or res.stdout}); CPU/Software GL ile yeniden deneniyor..."
                )
                res = self._run_native_docker(
                    ["compose", "-f", "docker/docker-compose.yml", "up", "-d", "--force-recreate"],
                    cwd=self.repo_root,
                    extra_env={"SIM_HEADLESS": str(headless_val), "RIVAL_COUNT": str(rival_count)},
                    timeout_s=90.0,
                )
        else:
            compose_flags = self._compose_files_flag(env_info)
            repo = self._repo_posix()
            cmd = (
                f"cd '{repo}' && export SIM_HEADLESS={headless_val} RIVAL_COUNT={rival_count} && "
                f"docker compose {compose_flags} up -d --force-recreate"
            )
            res = self._run_bash(cmd, timeout_s=90.0)
            if not res.ok and env_info.get("nvidia_docker"):
                self._append_log(
                    f"[YKI][WARN] NVIDIA Docker katmani baslatilamadi ({res.stderr or res.stdout}); CPU/Software GL ile yeniden deneniyor..."
                )
                fallback_cmd = (
                    f"cd '{repo}' && export SIM_HEADLESS={headless_val} RIVAL_COUNT={rival_count} && "
                    "docker compose -f docker/docker-compose.yml up -d --force-recreate"
                )
                res = self._run_bash(fallback_cmd, timeout_s=90.0)

        if not res.ok:
            self._append_log(f"[YKI] ERROR starting sim: {res.stderr or res.stdout}")
            raise RuntimeError(res.stderr or res.stdout or "Failed to start simulation containers")
        self._last_sim_headless = headless
        self._last_rival_count = rival_count
        self._append_log("[YKI] Simulation containers started. Wait ~15s for ArduPlane SITLs & Gazebo EKF alignment.")
        return {"status": "started", "headless": headless, "rival_count": rival_count, "gpu_mode": env_info["gpu_mode"]}

    def stop_sim(self) -> Dict[str, Any]:
        self.stop_mission()
        env_info = self.detect_environment()
        self._append_log("[YKI] Stopping simulation containers...")
        if self._use_native_docker:
            compose_args = self._compose_args_list(env_info)
            res = self._run_native_docker(
                ["compose", *compose_args, "down"],
                cwd=self.repo_root,
                timeout_s=45.0,
            )
        else:
            compose_flags = self._compose_files_flag(env_info)
            repo = self._repo_posix()
            res = self._run_bash(f"cd '{repo}' && docker compose {compose_flags} down", timeout_s=45.0)
        if not res.ok:
            raise RuntimeError(res.stderr or res.stdout or "Failed to stop simulation containers")
        self._last_sim_headless = None
        self._append_log("[YKI] Simulation stopped cleanly.")
        return {"status": "stopped"}

    def _stream_pipe(self, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                self._append_log(line)
        except Exception:
            pass

    def start_mission(self, mode: str = "competition", rival_count: int = 2, detector: str = "auto") -> Dict[str, Any]:
        mode_l = mode.strip().lower()
        det_l = detector.strip().lower()
        if mode_l not in VALID_MODES:
            raise ValueError(f"Unsupported mode: {mode}")
        if rival_count not in VALID_RIVAL_COUNTS:
            raise ValueError(f"Unsupported rival_count: {rival_count}")
        if det_l not in VALID_DETECTORS:
            raise ValueError(f"Unsupported detector: {detector}")

        c_status = self._inspect_containers()
        if not c_status["sim_running"]:
            raise RuntimeError("Simulasyon konteyneri (savasan-sim) calismiyor. Once Gazebo/Headless baslatin.")

        self.stop_mission()
        self._append_log(f"[YKI] Launching MissionRunner (mode={mode_l}, rivals={rival_count}, detector={det_l})...")

        inner_cmd = (
            f"source /opt/ros/jazzy/setup.bash && RIVAL_COUNT={rival_count} "
            f"python3 /workspace/src/mission_runner.py --mode {mode_l} --rivals {rival_count} --detector {det_l}"
        )
        if self._use_native_docker:
            assert self._docker_bin is not None
            spawn_args = [self._docker_bin, "exec", "savasan-sim", "bash", "-lc", inner_cmd]
        else:
            spawn_args = self._wrap_shell(f"docker exec savasan-sim bash -lc '{inner_cmd}'")

        proc = subprocess.Popen(
            spawn_args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        with self._lock:
            self._mission_proc = proc
            self._mission_mode = mode_l
            self._mission_rivals = rival_count

        t = threading.Thread(target=self._stream_pipe, args=(proc,), daemon=True, name="mission-log-reader")
        t.start()
        return {"status": "started", "mode": mode_l, "rival_count": rival_count, "detector": det_l, "pid": proc.pid}

    def stop_mission(self) -> Dict[str, Any]:
        with self._lock:
            proc = self._mission_proc
        if self._use_native_docker:
            self._run_native_docker(["exec", "savasan-sim", "pkill", "-INT", "-f", "mission_runner.py"], timeout_s=6.0)
        else:
            self._run_bash("docker exec savasan-sim pkill -INT -f mission_runner.py >/dev/null 2>&1 || true", timeout_s=6.0)
        if proc is not None and proc.poll() is None:
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
        with self._lock:
            self._mission_proc = None
        self._append_log("[YKI] MissionRunner stopped.")
        return {"status": "stopped"}

    def list_videos(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        if self.artifacts_dir.exists():
            for p in sorted(self.artifacts_dir.glob("*.mp4"), key=lambda x: x.stat().st_mtime, reverse=True):
                st = p.stat()
                out.append(
                    {
                        "name": p.name,
                        "size_mb": round(st.st_size / (1024 * 1024), 2),
                        "updated_at": round(st.st_mtime, 1),
                        "url": f"/api/artifacts/video/{p.name}",
                    }
                )
        return out

    def get_status(self) -> Dict[str, Any]:
        env_info = self.detect_environment()
        containers = self._inspect_containers()
        with self._lock:
            proc = self._mission_proc
            running = proc is not None and proc.poll() is None
            exit_code = None if proc is None else proc.poll()
            logs = list(self._logs)
            m_mode = self._mission_mode
            m_rivals = self._mission_rivals
        return {
            "environment": env_info,
            "containers": containers,
            "mission_process": {
                "running": running,
                "exit_code": exit_code,
                "mode": m_mode,
                "rival_count": m_rivals,
            },
            "videos": self.list_videos(),
            "logs": logs[-80:],
        }
