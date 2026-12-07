# flowtangent/__init__.py

"""FlowTangent Package Setup"""

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------

# 1. Early Boot (Must happen first)
from .utils.backend import numerical_environment, initialize_jax_cache

numerical_environment()
initialize_jax_cache()

# Framework Hoists
from .core._state import State  # griffe: no-alias
from .core._component import Component  # griffe: no-alias
from .core._systems import System, Aircraft  # griffe: no-alias
from .core._processes import Process, ProcessStep, array_barrier  # griffe: no-alias

# Utility Hoists
from .utils import (
    update,
    TreePath,
    ArraySlice,
    field,
    static_field,
    method_field,
    null_step,
    Module,
    configure_environment,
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

# 4. Short-Name Namespace Routing
from . import functional as F  # noqa: N812
from . import components as comp
from . import data
from . import solve as solve
from . import sim as sim
from . import utils as utils
from . import plots as plots
from . import geo as geo

from .core._settings import Settings

__all__ = [
    # FlowTangent Classes
    "Module",
    "State",
    "System",
    "Settings",
    "Aircraft",
    "Settings",
    "Component",
    "Process",
    "ProcessStep",
    "TreePath",
    "ArraySlice",
    "JacobianMap",
    "NumericalSettings",
    "AnalysisSettings",
    # Key utilities
    "update",
    "field",
    "static_field",
    "method_field",
    "null_step",
    "array_barrier",
    "configure_environment",
    "opt_funcs",
    # Data sources
    "units",
    "airfoils",
    "load_airfoil",
    "turbo_maps",
    "load_turbo_map",
    "gases",
    # Analyses
    "BatchedAnalysis",
    "ImplicitAnalysis",
    "PACTAnalysis",
    # Components
    "Wing",
    "Fuselage",
    # Submodules
    "F",
    "comp",
    "data",
    "solve",
    "sim",
    "utils",
    "plots",
    "geo",
]
