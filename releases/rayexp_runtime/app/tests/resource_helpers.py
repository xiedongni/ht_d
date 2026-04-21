from __future__ import annotations

import os
import shutil

import pytest


def total_memory_gib() -> float:
    if hasattr(os, "sysconf"):
        try:
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
            if page_size > 0 and phys_pages > 0:
                return (page_size * phys_pages) / float(1024 ** 3)
        except (OSError, ValueError):
            pass
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return (int(parts[1]) * 1024) / float(1024 ** 3)
    except OSError:
        pass
    return 0.0


def cpu_count() -> int:
    return int(os.cpu_count() or 1)


def require_min_resources(*, min_memory_gib: float = 0.0, min_cpus: int = 1, reason: str) -> None:
    current_memory_gib = total_memory_gib()
    current_cpus = cpu_count()
    if current_memory_gib >= float(min_memory_gib) and current_cpus >= int(min_cpus):
        return
    pytest.skip(
        f"{reason} (requires >= {min_memory_gib:.1f} GiB RAM and >= {min_cpus} CPU(s); "
        f"found {current_memory_gib:.1f} GiB RAM and {current_cpus} CPU(s))"
    )


def require_gcc(reason: str) -> None:
    if shutil.which("gcc"):
        return
    pytest.skip(f"{reason} (gcc not available)")
