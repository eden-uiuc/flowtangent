# flowtangent/Framework/Missions/Initialize/controls.py
# (c) Copyright 2026 Aerospace Research Community LLC
#
# Created: Jun 2026, J.
# Modified: Jun 2026, J.

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass

from typing import TYPE_CHECKING

# --- Framework Imports (Strictly for Type Hinting to avoid Circular Imports) ---
if TYPE_CHECKING:
    from flowtangent import Component
    from flowtangent.core._settings import Settings
    from flowtangent.core._state import State
    from flowtangent.core._systems import System


from flowtangent.components import Wing
from flowtangent.core.state_data._controls import Control, SurfaceControl

from ...utils import update

# ----------------------------------------------------------------------------------------------------------------------
# Initialize
# ----------------------------------------------------------------------------------------------------------------------


def build_controls_from_system(state: State, system: System | Component, settings: Settings):

    new_controls = state.controls
    surface_controls = []
    direct_controls = []
    unbound_controls = []

    if settings.DEBUG_MODE:
        print(f"Building controls from {system.name}...")

    for component in system.subcomponents:
        state, component, settings = build_controls_from_system(state, component, settings)

        if component.is_control_component:
            if isinstance(component, Wing):
                new_controls = state.controls.add_control_variable(
                    SurfaceControl(
                        name=component.name + "_deflection",
                        surfaces=(system,),
                    )
                )
                surface_controls.append(component.name + "_deflection")

            else:
                unbound = False
                if hasattr(component, "control_path"):
                    path = component.control_path
                else:
                    path = ()
                    unbound = True

                if hasattr(component, "control_path_indices"):
                    indices = component.control_path_indices
                else:
                    indices = (slice(None), 0)
                    unbound = True

                if unbound:
                    unbound_controls.append(component.name)

                new_controls = state.controls.add_control_variable(
                    Control(
                        name=component.name,
                        state_path=path,
                        path_indices=indices,
                    )
                )
                if not unbound:
                    direct_controls.append(component.name)

            if settings.DEBUG_MODE:
                if surface_controls:
                    print("Added the following aerodynamic surface controls:" + "\n\t- ".join(surface_controls))
                if direct_controls:
                    print("Added the following direct controls:" + "\n\t- ".join(direct_controls))
                if unbound_controls:
                    print(
                        "The following control components were found, but without path information."
                        "They may not function as intended:"
                        "\n\t- ".join(unbound_controls)
                    )

    if settings.DEBUG_MODE:
        print(
            f"Completed building controls from {system.name}.\n"
            f"Controls may be activated for mission segments by setting "
            f"segment.active_controls = ('control_variable', ...)"
        )

    return update(state, "controls", new_controls), system, settings
