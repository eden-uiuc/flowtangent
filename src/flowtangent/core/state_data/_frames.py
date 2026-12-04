# flowtangent/Framework/Missions/Conditions/Frames.py
# (c) Copyright 2024 Aerospace Research Community LLC
#
# Created: Jul 2024, FlowTangent Team

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------


# package imports
import jax.numpy as jnp

from flowtangent.core.state_data import StateData

# FlowTangent imports
from ...utils import field
from ...utils.typing import TimeScalar, TimeVector3

# ----------------------------------------------------------------------------------------------------------------------
#  Frames
# ----------------------------------------------------------------------------------------------------------------------


class Frame(StateData):
    transform_to_inertial: TimeVector3

    total_force_vector: TimeVector3
    total_moment_vector: TimeVector3


class Inertial(Frame):
    position_vector: TimeVector3

    velocity_vector: TimeVector3
    acceleration_vector: TimeVector3

    angular_velocity_vector: TimeVector3
    angular_acceleration_vector: TimeVector3

    gravity_force_vector: TimeVector3

    time: TimeScalar
    system_range: TimeScalar


class Body(Frame):
    inertial_rotations: TimeVector3
    thrust_force_vector: TimeVector3
    moment_vector: TimeVector3


class Wind(Frame):
    body_rotations: TimeVector3
    transform_to_body: TimeVector3

    velocity_vector: TimeVector3
    force_vector: TimeVector3
    moment_vector: TimeVector3


class Planetary(Frame):
    start_time: TimeScalar

    # Default to takeoff at JFK
    latitude: TimeScalar = field(jnp.array([40.6446]))
    longitude: TimeScalar = field(jnp.array([73.7797]))

    true_course: TimeScalar


class FrameData(StateData):
    inertial: Inertial = field(Inertial)
    body: Body = field(Body)
    wind: Wind = field(Wind)
    planet: Planetary = field(Planetary)
