"""Global pytest configuration for FlowTangent invariant tests."""

import os

# Lock CPU execution & float64 precision BEFORE importing jax or flowtangent
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax

jax.config.update("jax_enable_x64", True)

import pytest  # noqa: E402


@pytest.fixture
def rng_key() -> jax.Array:
    """Deterministic PRNG key for reproducible property and canary tests."""
    return jax.random.PRNGKey(42)
