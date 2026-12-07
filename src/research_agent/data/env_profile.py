"""Auto-detect hardware, OS, Docker, and LLM environment profile (ARCHITECTURE 7)."""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from research_agent.harness.audit import canonical_json, sha256_bytes
from research_agent.harness.sandbox import is_docker_available
from research_agent.models import EnvProfile


def _detect_ram_gb() -> float:
    try:
        import psutil  # type: ignore

        return round(psutil.virtual_memory().total / (1024**3), 2)
    except Exception:
        pass
    if os.name == "nt":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return round(stat.ullTotalPhys / (1024**3), 2)
        except Exception:
            return 8.0
    try:
        mem_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        return round(mem_bytes / (1024**3), 2)
    except Exception:
        return 8.0


def _detect_gpu() -> tuple[str | None, float | None]:
    if shutil.which("nvidia-smi") is None:
        return None, None
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            name = parts[0]
            vram_gb = round(float(parts[1]) / 1024.0, 2) if len(parts) > 1 else None
            return name, vram_gb
    except Exception:
        pass
    return None, None


def detect_env_profile(llm_tokens_per_sec: dict[str, float] | None = None) -> EnvProfile:
    """Detect local environment capabilities."""
    shell = os.environ.get("SHELL") or os.environ.get("ComSpec") or "unknown"
    gpu, vram_gb = _detect_gpu()
    return EnvProfile(
        os=f"{platform.system()} {platform.release()}",
        shell=Path(shell).name,
        python=platform.python_version(),
        cpu_count=os.cpu_count() or 1,
        ram_gb=_detect_ram_gb(),
        gpu=gpu,
        vram_gb=vram_gb,
        docker_ok=is_docker_available(),
        llm_tokens_per_sec=llm_tokens_per_sec or {},
    )


def env_profile_hash(profile: EnvProfile) -> str:
    return sha256_bytes(canonical_json(profile.model_dump(mode="json")))


def deps_lock_hash(lock_path: str | Path = "pyproject.toml") -> str:
    p = Path(lock_path)
    if p.exists():
        return sha256_bytes(p.read_bytes())
    return sha256_bytes(sys.version.encode("utf-8"))
