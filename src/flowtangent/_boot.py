# src/flowtangent/utils/backend.py
## NO 3RD PARTY PACKAGE IMPORTS - SETS UP JAX/EQUINOX FLAGS AND MUST RUN BEFORE OTHER IMPORTS

import contextlib
import importlib
import os
import sys
import time
from typing import Any, Callable


def boot_environment(
    cache_dir: str = "~/.flowtangent/jax_cache",
    max_size_gb: float = 2.0,
    max_age_days: int = 30,
) -> None:
    """Configure JAX/XLA environment variables and prune the cache without importing JAX."""
    cache_path = os.path.expanduser(cache_dir)
    os.makedirs(cache_path, exist_ok=True)

    # Set defaults via setdefault/assignment before JAX initializes
    os.environ["JAX_ENABLE_X64"] = "True"
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    os.environ["JAX_COMPILATION_CACHE_DIR"] = cache_path

    # If the user already imported `jax` before `flowtangent`, sync live config directly
    if "jax" in sys.modules:
        jax_mod = sys.modules["jax"]
        jax_mod.config.update("jax_enable_x64", True)
        jax_mod.config.update("jax_compilation_cache_dir", cache_path)

    try:
        _prune_cache(cache_path, max_size_gb=max_size_gb, max_age_days=max_age_days)
    except Exception as e:
        print(f"FlowTangent Warning: Failed to prune JAX compilation cache - {e}")


def _prune_cache(
    cache_path: str,
    max_size_gb: float,
    max_age_days: int,
    min_prune_interval_hours: float = 24,
) -> None:
    """Delete expired cache files and trim remaining files by age (throttled)."""
    if not os.path.exists(cache_path):
        return

    stamp_path = os.path.join(cache_path, ".last_pruned")
    current_time = time.time()
    min_interval_seconds = min_prune_interval_hours * 3600

    try:
        if os.path.exists(stamp_path):
            last_pruned = os.path.getmtime(stamp_path)
            if (current_time - last_pruned) < min_interval_seconds:
                return
    except OSError:
        pass

    max_age_seconds = max_age_days * 86400
    max_size_bytes = max_size_gb * (1024**3)
    total_size = 0
    files: list[tuple[str, float, int]] = []

    try:
        filenames = os.listdir(cache_path)
    except OSError:
        return

    for filename in filenames:
        if filename == ".last_pruned":
            continue
        filepath = os.path.join(cache_path, filename)
        if not os.path.isfile(filepath):
            continue
        try:
            file_stat = os.stat(filepath)
        except FileNotFoundError:
            continue

        if (current_time - file_stat.st_mtime) > max_age_seconds:
            with contextlib.suppress(FileNotFoundError):
                os.remove(filepath)
        else:
            files.append((filepath, file_stat.st_mtime, file_stat.st_size))
            total_size += file_stat.st_size

    if total_size > max_size_bytes:
        files.sort(key=lambda x: x[1])
        for filepath, _, size in files:
            with contextlib.suppress(FileNotFoundError):
                os.remove(filepath)
            total_size -= size
            if total_size <= max_size_bytes:
                break

    try:
        with open(stamp_path, "a"):
            os.utime(stamp_path, (current_time, current_time))
    except OSError:
        pass


def bind_lazy_exports(
    module_name: str,
    module_globals: dict[str, Any],
    exports: dict[str, tuple[str, str | None]],
) -> tuple[Callable[[str], Any], Callable[[], list[str]]]:
    """Build PEP 562 __getattr__ and __dir__ functions for lazy package exports.

    Args:
        module_name: Pass `__name__` of the calling `__init__.py`.
        module_globals: Pass `globals()` of the calling `__init__.py`.
        exports: Mapping of `public_name -> (relative_module_path, attr_name_or_None)`.
            Use `None` for `attr_name` when exporting a submodule itself.
    """

    def __getattr__(name: str) -> Any:  # noqa: N807
        target = exports.get(name)
        if target is None:
            raise AttributeError(f"module {module_name!r} has no attribute {name!r}")

        rel_mod, attr = target
        mod = importlib.import_module(rel_mod, module_name)
        value = mod if attr is None else getattr(mod, attr)
        module_globals[name] = value  # Cache in module dict so repeat lookups cost 0 ns
        return value

    def __dir__() -> list[str]:  # noqa: N807
        return sorted(set(module_globals) | set(exports))

    return __getattr__, __dir__
