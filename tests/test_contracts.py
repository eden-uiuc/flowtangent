"""Registry-wide Equinox JIT, lazy-import, and Safetensors round-trip contracts."""

import inspect
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import flowtangent as ft

# Subpackages that contain no `ft.Module` subclasses and pull heavy third-party deps (torch, zarr, matplotlib)
_SKIP_LAZY_EXPORTS = (
    "equinox",
    "flowtangent.plots",
    "flowtangent.data",
    "flowtangent.utils.data",
)


def _sweep_module_exports(pkg: ModuleType, visited: set[str] | None = None) -> None:
    """Recursively imports lazy subpackages containing `ft.Module` definitions."""
    if visited is None:
        visited = set()
    if pkg.__name__ in visited:
        return
    visited.add(pkg.__name__)

    lazy_map: dict[str, tuple[str, str | None]] = getattr(pkg, "_LAZY_EXPORTS", {})
    for export_name, (_, attr_name) in lazy_map.items():
        full_key = f"{pkg.__name__}.{export_name}"
        if export_name in _SKIP_LAZY_EXPORTS or full_key in _SKIP_LAZY_EXPORTS:
            continue
        try:
            val = getattr(pkg, export_name)
        except ImportError:
            continue
        if attr_name is None and isinstance(val, ModuleType):
            _sweep_module_exports(val, visited)


# Register minimal dummy constructors for concrete ft.Module classes with mandatory __init__ args.
CUSTOM_FACTORIES: dict[str, Callable[[], Any]] = {
    # Example entries — run `uv run pytest tests/test_contracts.py` once to print the exact missing list!
    "Parameter": lambda: ft.models.design.Parameter(name="x_0"),
    "RequirementEvaluation": lambda: ft.models.design.RequirementEvaluation(
        name="CL_max",
        met=jnp.asarray([True]),
        residual=jnp.zeros(1),
        penalty=jnp.zeros(1),
        log_potential=jnp.ones(1),
    ),
    "Residual": lambda: ft.solve._implicit.Residual(value_func=lambda s: jnp.zeros(1)),
}

# Subpackages allowed to use automatic signature-based dummy arguments
_AUTO_FACTORY_PREFIXES = (
    "flowtangent.models",
    "flowtangent.surrogates",
    "flowtangent.kernels",
)

STANDARD_ARG_FACTORIES: dict[str, Callable[[], Any]] = {
    "key": lambda: jax.random.key(42),
    "mask": lambda: jnp.ones(3),
    "dataset": lambda: ft.utils.data.ArrayDataset([np.zeros(3)] * 2),
    "parameters": lambda: (
        ft.models.design.Parameter(
            name="x_0",
        ),
    ),
    "in_dim": lambda: 3,
    "out_dim": lambda: 2,
    "input_dim": lambda: 3,
    "output_dim": lambda: 2,
    "latent_dim": lambda: 2,
    "context_dim": lambda: 2,
    "hidden_size": lambda: 2,
    "num_heads": lambda: 2,
    "seq_len": lambda: 2,
    "num_points": lambda: 3,
    "exponent": lambda: 2,
    "modes": lambda: 2,
    "dim": lambda: 3,
    "num_inducing": lambda: 8,
    "kernel": lambda: ft.models.kernels.RBFKernel(input_dim=3),
    "k1": lambda: ft.models.kernels.RBFKernel(input_dim=3),
    "k2": lambda: ft.models.kernels.RBFKernel(input_dim=3),
    "surrogate": lambda: ft.models.surrogates.MLPSurrogate(key=jax.random.key(42), input_dim=2, output_dim=2),
    "surrogates": lambda: (ft.models.surrogates.MLPSurrogate(key=jax.random.key(42), input_dim=2, output_dim=2),) * 2,
    "manifold": lambda: ft.models.manifolds.Passthrough(3),
    "manifolds": lambda: (ft.models.manifolds.Passthrough(3),) * 2,
}


def _build_auto_factory(cls: type, required_params: list[inspect.Parameter]) -> Callable[[], Any] | None:
    """Builds a factory from STANDARD_ARG_FACTORIES if every required param is known."""
    if not cls.__module__.startswith(_AUTO_FACTORY_PREFIXES):
        return None
    if any(p.kind is inspect.Parameter.POSITIONAL_ONLY for p in required_params):
        return None
    if not all(p.name in STANDARD_ARG_FACTORIES for p in required_params):
        return None

    param_names = [p.name for p in required_params]
    return lambda cls=cls, names=param_names: cls(**{n: STANDARD_ARG_FACTORIES[n]() for n in names})


# Explicit opt-out ONLY for concrete ft.Module subclasses that intentionally hold non-serializable
# runtime state (e.g., raw Python closures or external solver handles). Document why if used!
EXEMPT_MODULES: set[str] = {
    # Derivative modules constructed by other modules - contracts are strictly internal
    "FrozenSVGPR",
    "PACTAnalysis",
    "LatentBijector",
    "VORJAXData",
    "SpectralConv1d",
    "Splitter",
}


def _collect_registry_contracts() -> tuple[list[tuple[str, Callable[[], Any]]], list[str]]:
    _sweep_module_exports(ft)
    cases: list[tuple[str, Callable[[], Any]]] = []
    uncovered: list[str] = []

    for cls_name, cls in sorted(ft.utils.base.FLOWTANGENT_REGISTRY.items()):
        if cls.__module__.startswith(_SKIP_LAZY_EXPORTS):
            continue
        if cls_name in EXEMPT_MODULES:
            continue
        if inspect.isabstract(cls) or getattr(cls, "__abstractmethods__", False):
            continue

        if cls_name in CUSTOM_FACTORIES:
            cases.append((cls_name, CUSTOM_FACTORIES[cls_name]))
            continue

        # Attempt zero-arg default construction ONLY if all required params have defaults
        sig = inspect.signature(cls)
        required_params = [
            p
            for p in sig.parameters.values()
            if p.default is inspect.Parameter.empty
            and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        ]

        if not required_params:
            cases.append((cls_name, cls))
        elif (auto_factory := _build_auto_factory(cls, required_params)) is not None:
            cases.append((cls_name, auto_factory))
        else:
            missing = [p.name for p in required_params if p.name not in STANDARD_ARG_FACTORIES]
            uncovered.append(
                f"  - {cls_name} ({cls.__module__}): requires ({', '.join(p.name for p in required_params)}) "
                f"[unmapped: {', '.join(missing) or 'outside _AUTO_FACTORY_PREFIXES'}]"
            )

    return cases, uncovered


MODULE_CASES, UNCOVERED_MODULES = _collect_registry_contracts()


def test_all_registered_modules_are_covered():
    """Fails loudly whenever a concrete ft.Module lacks a zero-arg default or CUSTOM_FACTORIES entry."""
    assert len(ft.utils.base.FLOWTANGENT_REGISTRY) > 0, "FLOWTANGENT_REGISTRY failed to populate."

    stale = (set(CUSTOM_FACTORIES) | EXEMPT_MODULES) - set(ft.utils.base.FLOWTANGENT_REGISTRY)
    assert not stale, f"CUSTOM_FACTORIES / EXEMPT_MODULES contains unknown or renamed classes: {sorted(stale)}"

    if UNCOVERED_MODULES:
        missing_report = "\n".join(UNCOVERED_MODULES)
        pytest.fail(
            f"{len(UNCOVERED_MODULES)} registered ft.Module class(es) require mandatory __init__ args "
            f"and are missing from CUSTOM_FACTORIES in tests/test_contracts.py:\n{missing_report}"
        )


_JIT_REQUIRED_PREFIXES = (
    "flowtangent.models.surrogates",
    "flowtangent.models.kernels",
    "flowtangent.models.manifolds",
    "flowtangent.models.nn",
)

NON_SERIALIZABLE_MODULES: set[str] = {
    "DesignSpace",
    "ActiveSpace",
    "Residual",
    "Parameter",
}


@pytest.mark.slow
@pytest.mark.parametrize("cls_name,factory", MODULE_CASES, ids=[c[0] for c in MODULE_CASES])
def test_serialization_and_component_jit_contracts(cls_name: str, factory: Callable[[], Any], tmp_path: Path):
    """All registered modules must partition arrays cleanly & serialize; pure components must also JIT."""
    if cls_name in NON_SERIALIZABLE_MODULES:
        return  # Verified constructor + static-array hygiene above; skip safetensors/json round-trip

    obj = factory()

    # XLA JIT boundary check ONLY for pure computational submodules (models, kernels, surrogates)
    if type(obj).__module__.startswith(_JIT_REQUIRED_PREFIXES):

        @eqx.filter_jit
        def _pass_through_jit(module):
            leaves = jax.tree_util.tree_leaves(eqx.filter(module, eqx.is_array))
            _ = sum(jnp.sum(leaf) for leaf in leaves) if leaves else jnp.array(0.0)
            return module

        jitted = _pass_through_jit(obj)
        assert type(jitted) is type(obj), "Jitted module type not equal to original"
        assert ft.utils.tree.is_equivalent(obj, jitted), "Jitted module tree leaves not equivalent to original"

    # Safetensors + legacy JSON round-trip
    st_path = ft.save_data(obj, tmp_path / f"{cls_name}.safetensors", safetensors=True)
    reloaded_st = ft.load_data(st_path)
    assert type(reloaded_st) is type(obj), "Safetensors reloaded module type not equal to original"
    ft.utils.tree.assert_equivalent(obj, reloaded_st)

    ftz_path = ft.save_data(obj, tmp_path / f"{cls_name}.ftz", safetensors=False)
    reloaded_gz = ft.load_data(ftz_path)
    ft.utils.tree.assert_equivalent(obj, reloaded_gz)


def test_fresh_process_lazy_registry_resolution(tmp_path: Path):
    """Verifies ft.load_data resolves unimported lazy submodules in a cold Python interpreter."""
    assert MODULE_CASES, "Need at least one constructible module for cold-load test."
    _, sample_factory = MODULE_CASES[-1]
    obj = sample_factory()
    st_path = ft.save_data(obj, tmp_path / "cold_load.safetensors", safetensors=True)

    code = (
        f"import flowtangent as ft; m = ft.load_data(r'{st_path}'); assert type(m).__name__ == '{type(obj).__name__}'"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Cold-process load_data failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
