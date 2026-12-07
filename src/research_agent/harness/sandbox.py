"""Sandbox execution wrapper (ARCHITECTURE 7, Invariant I4)."""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, TypeVar

from research_agent.models import SandboxConfig

logger = logging.getLogger(__name__)
T = TypeVar("T")


@dataclass
class SandboxRunOutcome:
    ok: bool
    sandbox_mode: str  # "docker" | "none"
    runtime_s: float
    stdout: str = ""
    stderr: str = ""
    error: str | None = None


def is_docker_available() -> bool:
    """Check whether Docker CLI and daemon are responsive."""
    if shutil.which("docker") is None:
        return False
    try:
        proc = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


def docker_image_exists(image: str) -> bool:
    try:
        proc = subprocess.run(
            ["docker", "image", "inspect", image],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


class SandboxRunner:
    """Executes experiment and verification tasks in Docker or loud in-process fallback."""

    def __init__(self, config: SandboxConfig) -> None:
        self.config = config
        self._docker_ready = (
            config.use_docker
            and is_docker_available()
            and docker_image_exists(config.image)
        )
        if not self._docker_ready:
            logger.warning(
                "sandbox: none — Docker daemon or image '%s' unavailable; running in-process fallback.",
                config.image,
            )

    @property
    def mode(self) -> str:
        return "docker" if self._docker_ready else "none"

    def run_python_script(
        self,
        script_path: Path,
        data_dir: Path,
        out_dir: Path,
        timeout_s: int,
        extra_ro_mounts: dict[Path, str] | None = None,
    ) -> SandboxRunOutcome:
        """Run a Python script in the Docker sandbox (or subprocess fallback)."""
        t0 = time.perf_counter()
        if self._docker_ready:
            cmd = [
                "docker", "run", "--rm",
                "--network", "none",
                "--read-only",
                "--tmpfs", "/tmp:rw,noexec,nosuid,size=512m",
                "--cpus", str(self.config.cpus),
                "--memory", self.config.memory,
                "--pids-limit", str(self.config.pids),
                "-v", f"{data_dir.resolve()}:/data:ro",
                "-v", f"{out_dir.resolve()}:/out:rw",
                "-v", f"{script_path.resolve()}:/app/task.py:ro",
            ]
            if extra_ro_mounts:
                for host_p, cont_p in extra_ro_mounts.items():
                    cmd.extend(["-v", f"{host_p.resolve()}:{cont_p}:ro"])
            cmd.extend([self.config.image, "python", "/app/task.py"])
            sandbox_mode = "docker"
        else:
            logger.warning("sandbox: none — executing %s in local subprocess", script_path.name)
            cmd = [sys.executable, str(script_path)]
            sandbox_mode = "none"

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            dt = time.perf_counter() - t0
            if proc.returncode != 0:
                return SandboxRunOutcome(
                    ok=False,
                    sandbox_mode=sandbox_mode,
                    runtime_s=dt,
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                    error=f"Process exited with code {proc.returncode}",
                )
            return SandboxRunOutcome(
                ok=True,
                sandbox_mode=sandbox_mode,
                runtime_s=dt,
                stdout=proc.stdout,
                stderr=proc.stderr,
            )
        except subprocess.TimeoutExpired as exc:
            dt = time.perf_counter() - t0
            return SandboxRunOutcome(
                ok=False,
                sandbox_mode=sandbox_mode,
                runtime_s=dt,
                stdout=str(exc.stdout or ""),
                stderr=str(exc.stderr or ""),
                error=f"Timeout after {timeout_s}s",
            )
        except Exception as exc:
            dt = time.perf_counter() - t0
            return SandboxRunOutcome(
                ok=False,
                sandbox_mode=sandbox_mode,
                runtime_s=dt,
                error=str(exc),
            )

    def run_in_process(self, fn: Callable[[], T]) -> tuple[T | None, SandboxRunOutcome]:
        """Run a callable directly (used when sandbox: none or for unit-level harness calls)."""
        t0 = time.perf_counter()
        if not self._docker_ready:
            logger.warning("sandbox: none — running callable in-process")
        try:
            res = fn()
            return res, SandboxRunOutcome(
                ok=True,
                sandbox_mode=self.mode,
                runtime_s=time.perf_counter() - t0,
            )
        except Exception as exc:
            return None, SandboxRunOutcome(
                ok=False,
                sandbox_mode=self.mode,
                runtime_s=time.perf_counter() - t0,
                error=str(exc),
            )
