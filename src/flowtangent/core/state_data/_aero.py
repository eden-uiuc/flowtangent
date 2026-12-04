# flowtangent/Framework/Missions/Conditions/Aerodynamics.py
# (c) Copyright 2024 Aerospace Research Community LLC
#
# Created: Aug 2024, FlowTangent Team

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------

# package imports

from flowtangent.core.state_data import StateData

# FlowTangent imports
from ...utils import field
from ...utils.typing import TimeScalar

# ----------------------------------------------------------------------------------------------------------------------
#  Aerodynamics
# ----------------------------------------------------------------------------------------------------------------------

# ----------------------------------------------------------
#  Coefficients
# ----------------------------------------------------------

# Component-Level Bookkeeping ------------------------------


class ComponentCoeffs(StateData):
    total: TimeScalar

    wings: TimeScalar
    fuselages: TimeScalar
    nacelles: TimeScalar


# Lift Coefficients ----------------------------------------


class LiftCoeffs(StateData):
    total: TimeScalar

    inviscid: ComponentCoeffs = field(lambda: ComponentCoeffs(name="Inviscid Lift"))
    compressible: ComponentCoeffs = field(lambda: ComponentCoeffs(name="Compressible Lift"))


# Drag Coefficients ----------------------------------------


class InducedDrag(StateData):
    total: TimeScalar

    inviscid: ComponentCoeffs = field(lambda: ComponentCoeffs(name="Inviscid Induced Drag"))
    viscous: ComponentCoeffs = field(lambda: ComponentCoeffs(name="Viscous Induced Drag"))
    near_field: ComponentCoeffs = field(lambda: ComponentCoeffs(name="Near-Field Induced Drag"))
    far_field: ComponentCoeffs = field(lambda: ComponentCoeffs(name="Far-Field Induced Drag"))


class DragCoeffs(StateData):
    total: TimeScalar

    parasite: ComponentCoeffs = field(lambda: ComponentCoeffs(name="Parasite Drag"))
    compressible: ComponentCoeffs = field(lambda: ComponentCoeffs(name="Compressible Drag"))
    miscellaneous: ComponentCoeffs = field(lambda: ComponentCoeffs(name="Miscellaneous Drag"))
    spoiler: ComponentCoeffs = field(lambda: ComponentCoeffs(name="Spoiler Drag"))

    induced: InducedDrag = field(InducedDrag)


# Moment Coefficients --------------------------------------


class MomentCoeffs(StateData):
    pitch: TimeScalar
    roll: TimeScalar
    yaw: TimeScalar


# All Coefficients -----------------------------------------


class AeroCoefficients(StateData):
    lift: LiftCoeffs = field(LiftCoeffs)
    drag: DragCoeffs = field(DragCoeffs)

    moments: MomentCoeffs = field(MomentCoeffs)

    X: TimeScalar
    Y: TimeScalar
    Z: TimeScalar


# ----------------------------------------------------------
#  Aerodynamic Angles
# ----------------------------------------------------------


class AeroAngles(StateData):
    alpha: TimeScalar  # Y-axis / angle of attack
    beta: TimeScalar  # Z-axis / sideslip angle
    phi: TimeScalar  # X-axis / roll angle


# ----------------------------------------------------------
#  Full Aerodynamic Conditions
# ----------------------------------------------------------


class Aerodynamics(StateData):
    # Attribute     Type                    Default Value

    angles: AeroAngles = field(AeroAngles)
    coefficients: AeroCoefficients = field(AeroCoefficients)
