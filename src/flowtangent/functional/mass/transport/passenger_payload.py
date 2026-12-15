# passenger_payload.py
#
# Created:  Apr 2024, J. Smart
# Modified:

# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .... import Component, Settings, State, System

from flowtangent.data import units

# -----------------------------------------------------------------------
# Functional/Library Version
# -----------------------------------------------------------------------


def func_passenger_payload(n_passengers, m_passenger=195.0 * units.lbm, m_baggage=30.0 * units.lbm):
    """
    Calculate the total mass of passengers and their baggage.

    Parameters:
    - n_passengers (int): Number of passengers.
    - wt_passenger (float): Weight of a single passenger, defaults to 195 lbm.
    - wt_baggage (float): Weight of the baggage per passenger, defaults to 30 lbm.
    - *args: Variable length argument list.
    - **kwargs: Arbitrary keyword arguments.

    Returns:
    - tuple: (passenger_mass, baggage_mass)
        - passenger_mass (float): Total mass of all passengers.
        - baggage_mass (float): Total mass of all passengers' baggage.
    """
    passenger_mass = n_passengers * m_passenger

    baggage_mass = n_passengers * m_baggage

    return passenger_mass, baggage_mass


# -----------------------------------------------------------------------
# Stateful/Framework Version
# -----------------------------------------------------------------------


def passenger_payload(state: State, system: System, settings: Settings):

    n_passengers = system.number_of_passengers

    passenger_mass, baggage_mass = func_passenger_payload(n_passengers)

    def _build_payload(payload: "Component"):

        if hasattr(payload, "passengers"):
            payload.passengers.mass_properties.total = passenger_mass
        else:
            passengers = Component(name="passengers")
            passengers.mass_properties.total = passenger_mass
            payload.add_subcomponent(passengers)

        if hasattr(payload, "baggage"):
            payload.baggage.mass_properties.total = baggage_mass
        else:
            baggage = Component(name="baggage")
            baggage.mass_properties.total = baggage_mass
            payload.add_subcomponent(baggage)

        payload.sum_mass()

        return payload

    if hasattr(system, "payload"):
        _payload = system.payload
        system.payload = _build_payload(_payload)
        system.sum_mass()
    else:
        _payload = Component(name="payload")
        payload = _build_payload(_payload)
        system.add_subcomponent(payload)

    return state, system, settings
