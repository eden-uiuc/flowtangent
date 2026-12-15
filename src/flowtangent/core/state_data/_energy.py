# ruff: noqa: N815
# flowtangent/Framework/Missions/Conditions/Energy.py
# (c) Copyright 2024 Aerospace Research Community LLC
#
# Created: Aug 2024, FlowTangent Team

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------

import jax

# package imports
from flowtangent.core.state_data import StateData
from flowtangent.data.gases import Air, Gas

# FlowTangent imports
from ...utils import field, static_field
from ...utils.typing import TimeScalar, TimeVector3

# ----------------------------------------------------------------------------------------------------------------------
#  Energy Interfaces
# ----------------------------------------------------------------------------------------------------------------------


class MechanicalOutputs(StateData):
    name: str | None = field("Mechanical Outputs", static=True)

    work: TimeScalar
    power: TimeScalar


class ElectricalOutputs(StateData):
    name: str | None = field("Electrical Outputs", static=True)

    power: TimeScalar
    voltage: TimeScalar
    current: TimeScalar


class FuelOutputs(StateData):
    name: str | None = field("Fuel Outputs", static=True)

    TSFC: TimeScalar
    flow_rate: TimeScalar


class FlowOutputs(StateData):
    name: str | None = field("Flow Outputs", static=True)
    fluid: Gas = field(Air)

    speed: TimeScalar
    speed_of_sound: TimeScalar
    mach_number: TimeScalar
    reynolds_number: TimeScalar

    pressure: TimeScalar
    temperature: TimeScalar
    enthalpy: TimeScalar

    stagnation_pressure: TimeScalar
    stagnation_temperature: TimeScalar
    stagnation_enthalpy: TimeScalar

    area: TimeScalar
    density: TimeScalar
    mass_flow_rate: TimeScalar
    fuel_air_ratio: TimeScalar

    dynamic_viscosity: TimeScalar
    dynamic_pressure: TimeScalar

    gamma: TimeScalar
    Cp: TimeScalar
    R: TimeScalar


class ResidualOutputs(StateData):
    name: str | None = field("Residual Outputs", static=True)

    mass: TimeScalar
    mass_flow_rate: TimeScalar

    work: TimeScalar
    power: TimeScalar

    thrust: TimeScalar
    area: TimeScalar

    # Single Spool Turbojet Residuals
    compressor_Wc: TimeScalar
    turbine_Wp: TimeScalar

    # Dual Spool Turbofan Residuals
    fan_Wc: TimeScalar
    lpc_Wc: TimeScalar
    hpc_Wc: TimeScalar

    lpt_Wp: TimeScalar
    hpt_Wp: TimeScalar


class ForceOutputs(StateData):
    name: str | None = field("Force Outputs", static=True)

    thrust: TimeScalar
    nondimensional_thrust: TimeScalar
    specific_impulse: TimeScalar

    torque: TimeScalar


class NodeState(StateData):
    name: str | None = field("Node Outputs", static=True)

    mechanical: MechanicalOutputs = field(MechanicalOutputs)
    electrical: ElectricalOutputs = field(ElectricalOutputs)
    fuel: FuelOutputs = field(FuelOutputs)
    flow: FlowOutputs = field(FlowOutputs)
    force: ForceOutputs = field(ForceOutputs)
    residual: ResidualOutputs = field(ResidualOutputs)

    mass: TimeScalar


# ----------------------------------------------------------------------------------------------------------------------
#  Energy Stores
# ----------------------------------------------------------------------------------------------------------------------


class BatteryCellConditions(NodeState):
    # Attribute                 Type        Default Value
    name: str | None = field("Battery Cell", static=True)

    cycle_in_day: int = field(0, static=True)
    resistance_growth_factor: float = field(0.0, static=True)
    capacity_fade_factor: float = field(0.0, static=True)

    temperature: TimeScalar
    charge_throughput: TimeScalar
    state_of_charge: TimeScalar


class BatteryPackConditions(NodeState):
    # Attribute             Type                    Default Value
    name: str | None = field("Battery Pack", static=True)

    maximum_total_energy: float = field(0.0, static=True)

    cell: BatteryCellConditions = field(BatteryCellConditions)

    temperature: TimeScalar


# ----------------------------------------------------------------------------------------------------------------------
#  Energy Networks
# ----------------------------------------------------------------------------------------------------------------------


class NetworkState(NodeState):
    name: str | None = field("Energy Network", static=True)

    nodes: dict = field(dict)

    total_energy: TimeScalar
    total_efficiency: TimeScalar

    throttle: TimeScalar
    total_power: TimeScalar

    total_force_vector: TimeVector3
    total_moment_vector: TimeVector3


class TurbojetState(NetworkState):
    name: str | None = field("Turbojet Network", static=True)

    # Variable hooks
    fuel_air_ratio: TimeScalar
    mass_flow_rate: TimeScalar
    rotation_speed: TimeScalar
    compressor_Rline: TimeScalar
    turbine_PR: TimeScalar

    target_thrust: TimeScalar
    target_temperature: TimeScalar


class TurbofanState(NetworkState):
    name: str | None = field("Turbofan Network", static=True)

    # Variable hooks
    fuel_air_ratio: TimeScalar
    mass_flow_rate: TimeScalar

    LP_speed: TimeScalar
    HP_speed: TimeScalar

    fan_Rline: TimeScalar
    lpc_Rline: TimeScalar
    hpc_Rline: TimeScalar

    lpt_PR: TimeScalar
    hpt_PR: TimeScalar

    bypass_ratio: TimeScalar
    target_thrust: TimeScalar
    target_temperature: TimeScalar


class RotorState(NetworkState):
    name: str | None = static_field("Rotor Network")

    # Variable Hooks
    omega: TimeScalar
    phi: jax.Array
