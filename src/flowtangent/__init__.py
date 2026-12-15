# flowtangent/__init__.py

"""FlowTangent Package Setup."""

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------

import importlib
from typing import TYPE_CHECKING, Any

# 1. Early Boot (Must happen first)
from ._boot import boot_environment, bind_lazy_exports

boot_environment()

# Framework Hoists
from .core._state import State  # griffe: no-alias
from .core._component import Component  # griffe: no-alias
from .core._systems import System, Aircraft  # griffe: no-alias
from .core._processes import Process, ProcessStep, array_barrier  # griffe: no-alias

if TYPE_CHECKING:
    # Utility Hoists
    from .utils import (
        update,
        TreePath,
        ArraySlice,
        field,
        static_field,
        method_field,
        null_step,
        configure_environment,
        Module,
    )

    # Data Hoists
    from .data import units
    from .components.airfoils import _data as airfoils, load_foil as load_airfoil  # griffe: no-alias
    from .components.energy.maps import _data as turbo_maps, load_map as load_turbo_map  # griffe: no-alias
    from .data import gases

    # Analysis hoists
    from .solve import (
        BatchedAnalysis,
        ImplicitAnalysis,
        PACTAnalysis,
        JacobianMap,
        NumericalSettings,
        AnalysisSettings,
    )

    from .opt import _funcs as opt_funcs  # griffe: no-alias

    from .components import Wing, Fuselage

    from .utils.io import save_data, load_data

    # 4. Short-Name Namespace Routing
    from . import functional as F  # noqa: N812
    from . import components as comp
    from . import data
    from . import solve as solve
    from . import sim as sim
    from . import utils as utils
    from . import plots as plots
    from . import geo as geo
    from . import models

    from .core._settings import Settings

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    # Submodule aliases
    "F": (".functional", None),
    "comp": (".components", None),
    "data": (".data", None),
    "solve": (".solve", None),
    "sim": (".sim", None),
    "utils": (".utils", None),
    "plots": (".plots", None),
    "models": (".models", None),
    "opt_funcs": (".opt._funcs", None),
    "airfoils": (".components.airfoils._data", None),
    "turbo_maps": (".components.energy.maps._data", None),
    # Core & Settings
    "State": (".core._state", "State"),
    "Component": (".core._component", "Component"),
    "System": (".core._systems", "System"),
    "Aircraft": (".core._systems", "Aircraft"),
    "Process": (".core._processes", "Process"),
    "ProcessStep": (".core._processes", "ProcessStep"),
    "array_barrier": (".core._processes", "array_barrier"),
    "Settings": (".core._settings", "Settings"),
    # Utils
    "update": (".utils", "update"),
    "TreePath": (".utils", "TreePath"),
    "ArraySlice": (".utils", "ArraySlice"),
    "field": (".utils", "field"),
    "static_field": (".utils", "static_field"),
    "method_field": (".utils", "method_field"),
    "null_step": (".utils", "null_step"),
    "Module": (".utils", "Module"),
    "configure_environment": (".utils", "configure_environment"),
    "save_data": (".utils.io", "save_data"),
    "load_data": (".utils.io", "load_data"),
    # Data & Components
    "units": (".data", "units"),
    "gases": (".data", "gases"),
    "load_airfoil": (".components.airfoils", "load_foil"),
    "load_turbo_map": (".components.energy.maps", "load_map"),
    "Wing": (".components", "Wing"),
    "Fuselage": (".components", "Fuselage"),
    # Analysis
    "BatchedAnalysis": (".solve", "BatchedAnalysis"),
    "ImplicitAnalysis": (".solve", "ImplicitAnalysis"),
    "PACTAnalysis": (".solve", "PACTAnalysis"),
    "JacobianMap": (".solve", "JacobianMap"),
    "NumericalSettings": (".solve", "NumericalSettings"),
    "AnalysisSettings": (".solve", "AnalysisSettings"),
}

__getattr__, __dir__ = bind_lazy_exports(__name__, globals(), _LAZY_EXPORTS)
