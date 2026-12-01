"""Small helpers shared by run scripts: logging, provenance."""

import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def memory_status() -> dict | None:
    """Memory of the machine and of this process, in GB.

    ``available_physical``: memory the system can hand out without paging (free plus file cache it can drop).
    ``available_commit``: what can still be committed (Windows only; None elsewhere). ``process_working_set``: the
    process's pages in physical memory, memory-mapped file pages included. ``process_private``: what the process
    has committed. None where none of this can be read (only Windows and Linux are handled).
    """
    gb = float(2**30)
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Status(ctypes.Structure):
            _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
                (name, ctypes.c_ulonglong) for name in ("total_phys", "avail_phys", "total_page", "avail_page", "total_virtual", "avail_virtual", "extended")
            ]  # fmt: skip

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("page_faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t)
                for name in ("peak_working_set", "working_set", "peak_paged_pool", "paged_pool", "peak_nonpaged_pool", "nonpaged_pool", "pagefile", "peak_pagefile", "private")
            ]  # fmt: skip

        kernel = ctypes.windll.kernel32
        status = Status(length=ctypes.sizeof(Status))
        counters = Counters(cb=ctypes.sizeof(Counters))
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if not kernel.GlobalMemoryStatusEx(ctypes.byref(status)) or not kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return None
        return {
            "available_physical": status.avail_phys / gb,
            "available_commit": status.avail_page / gb,
            "process_working_set": counters.working_set / gb,
            "process_private": counters.private / gb,
        }
    try:
        info = {line.split(":")[0]: int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()}
        own = {line.split(":")[0]: int(line.split()[1]) * 1024 for line in Path("/proc/self/status").read_text().splitlines() if line.startswith(("VmRSS", "RssAnon"))}
    except (OSError, ValueError, IndexError):
        return None
    return {
        "available_physical": info["MemAvailable"] / gb,
        "available_commit": None,
        "process_working_set": own.get("VmRSS", 0) / gb,
        "process_private": own.get("RssAnon", 0) / gb,
    }


def memory_line() -> str:
    """The same as one line for a log."""
    m = memory_status()
    if m is None:
        return "memory: not readable on this system"
    commit = "" if m["available_commit"] is None else f", {m['available_commit']:.1f} GB of commit"
    return (
        f"memory: process {m['process_private']:.1f} GB private, {m['process_working_set']:.1f} GB working set; "
        f"machine has {m['available_physical']:.1f} GB physical{commit} available"
    )


def require_memory(floor_gb: float) -> None:
    """End the run (exit code 3) when the machine has less than ``floor_gb`` of physical memory or of commit left.

    A run that stops itself between two units of work leaves complete files and can be resumed. One that is stopped
    from outside when the machine runs short does not choose where (NOTES/decisions.md, D52, D56)."""
    m = memory_status()
    if not floor_gb or m is None:
        return
    lowest = min(v for v in (m["available_physical"], m["available_commit"]) if v is not None)
    if lowest < floor_gb:
        log(f"stopping: {lowest:.1f} GB of memory left, below the floor of {floor_gb} GB. {memory_line()}")
        raise SystemExit(3)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit() -> str:
    """The commit of the working tree. A cloud job runs from an archive of a commit, with no repository around it,
    and is told which one through ``LOOPMEM_GIT_COMMIT`` (cloud/job.py)."""
    if os.environ.get("LOOPMEM_GIT_COMMIT"):
        return os.environ["LOOPMEM_GIT_COMMIT"]
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
        return out + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"
