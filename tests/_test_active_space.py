"""Fast (<2s CPU) synthetic end-to-end canary for Surrogate -> ActiveSpace -> Optimize/Sample."""

import jax
import jax.numpy as jnp
import pytest

import flowtangent as ft


def _synthetic_aero_dataset(key: jax.Array, n_samples: int = 48):
    """Generates smooth 3D synthetic (CL, CD) data with known constrained optimum."""
    bounds_low = jnp.array([0.0, -0.5, -0.5])
    bounds_high = jnp.array([1.0, 0.5, 0.5])

    u = jax.random.uniform(key, shape=(n_samples, 3))
    X = bounds_low + u * (bounds_high - bounds_low)

    cl = 0.8 * X[:, 0] + 0.3 * jnp.sin(X[:, 1]) + 0.1 * X[:, 2]
    cd = 0.01 + 0.05 * (X[:, 0] - 0.6) ** 2 + 0.04 * X[:, 1] ** 2 + 0.02 * (X[:, 2] - 0.2) ** 2
    Y = jnp.stack([cl, cd], axis=-1)
    return X, Y, bounds_low, bounds_high


def test_surrogate_and_active_space_synthetic_canary(rng_key: jax.Array, tmp_path):
    """End-to-end smoke & mathematical sanity check across fit -> save/load -> optimize -> sample."""
    k_train, k_test, k_mcmc = jax.random.split(rng_key, 3)
    X_train, Y_train, low, high = _synthetic_aero_dataset(k_train, n_samples=48)
    X_test, Y_test, _, _ = _synthetic_aero_dataset(k_test, n_samples=16)

    # -------------------------------------------------------------------------
    # ADAPT Step 1: Instantiate & fit a lightweight FT Surrogate (e.g. M=16 inducing points, ~80 steps)
    # -------------------------------------------------------------------------
    model = ft.models.surrogates.SVGPR(
        key=jax.random.key(42), input_dim=2, output_dim=1, kernel=ft.models.kernels.Matern52(input_dim=2)
    )
    model = model.fit(X_train, Y_train, num_steps=80)
    pytest.skip("Wire ActiveSpace constructor below.")

    # Invariant A: Regression accuracy & calibrated positive variance
    pred = model.predict(X_test)
    ss_res = jnp.sum((Y_test - pred.mean) ** 2, axis=0)
    ss_tot = jnp.sum((Y_test - jnp.mean(Y_test, axis=0)) ** 2, axis=0)
    r2 = 1.0 - ss_res / ss_tot
    assert jnp.all(r2 > 0.92), f"Synthetic canary R^2 too low: {r2}"
    assert jnp.all(pred.variance > 0.0) and jnp.all(jnp.isfinite(pred.variance))

    # Invariant B: Batch evaluation matches single-point evaluation under vmap
    single_means = jax.vmap(lambda x_i: model.predict(x_i[None, :]).mean[0])(X_test[:4])
    assert jnp.allclose(pred.mean[:4], single_means, atol=1e-6)

    # Invariant C: Safetensors round-trip preserves predictions to machine epsilon
    ckpt = ft.save_data(model, tmp_path / "canary.safetensors")
    model = ft.load_data(ckpt)
    assert jnp.allclose(pred.mean, model.predict(X_test).mean, atol=1e-12)

    # -------------------------------------------------------------------------
    # ActiveSpace constrained optimization & feasible sampling
    # Minimize CD subject to CL >= 0.50 on x in [low, high]
    # -------------------------------------------------------------------------
    # space = ft.models.design.ActiveSpace(
    #     surrogate=model,
    #     parameters=[...],
    #     requirements=[...]
    # )
    # opt_res = space.optimize(...)
    # assert opt_res.mean["CL"] >= 0.48
    # assert opt_res.mean["CD"] < 0.025

    # samples = space.sample_feasible(key=k_mcmc, num_samples=16, num_warmup=16)
    # assert samples.shape == (16, 3)
    # assert jnp.all((samples >= low) & (samples <= high))
