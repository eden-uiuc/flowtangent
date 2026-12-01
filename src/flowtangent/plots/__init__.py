from .airfoils import plot_airfoil as airfoil
from .VORJAX import plot_panels as VORJAX_panels
from . import diagnostics
from . import themes

__all__ = [
    "airfoil",
    "VORJAX_panels",
    "diagnostics",
    "themes",
]
