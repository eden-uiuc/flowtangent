# FlowTangent

[![CI](https://github.com/eden-uiuc/flowtangent/actions/workflows/ci.yml/badge.svg)](https://github.com/eden-uiuc/flowtangent/actions/workflows/ci.yml)
[![Quality & Docs](https://github.com/eden-uiuc/flowtangent/actions/workflows/quality.yml/badge.svg)](https://github.com/eden-uiuc/flowtangent/actions/workflows/quality.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![JAX](https://img.shields.io/badge/differentiable_via-JAX-9cf.svg)](https://github.com/jax-ml/jax)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)

<p align="center">
  <img src="docs/images/logo_bar_color.svg" alt="FlowTangent Logo" width="640">
</p>

**FlowTangent** is a multidisciplinary design optimization (MDO) framework built on [JAX](https://github.com/jax-ml/jax) and [Equinox](https://github.com/patrick-kidger/equinox) for end-to-end automatic differentiation across coupled engineering systems.

Unlike traditional MDO frameworks that require decomposing analyses into explicit component wrappers, explicit state-residual matrices, and hand-wired partial-derivative graphs, FlowTangent models coupled engineering systems directly as **immutable, functional PyTrees**. Forward- and reverse-mode sensitivities, implicit/nonlinear solves, and GPU vectorization (`vmap`/`jit`) propagate end-to-end through pure JAX composition.

To connect physics-based MDO directly with modern machine learning and uncertainty quantification, FlowTangent also provides native latent-manifold projections, probabilistic surrogates, Bayesian inverse-design samplers, and lazy out-of-core scientific dataset bindings.

---

## Core Architecture

* **Matrix-Free End-to-End AD MDO:** Represent hierarchical aircraft, propulsion, aerodynamic, and structural states as typed Equinox PyTrees (`Module`, `TreePath`, `ft.update`)—differentiating coupled multidisciplinary analyses directly via JAX autodiff without manual residual-Jacobian bookkeeping.
* **Constraint-Compiled Design Spaces (`Parameter`, `Requirement`, `DesignSpace`):** Bind physical PyTree leaves and operating states to nonlinear solvers ([Optimistix](https://github.com/patrick-kidger/optimistix)), automatically compiling separable hard constraints into smooth $C^\infty$ unconstrained solver coordinates (`LatentBijector`).
* **Differentiable Physics & Geometry Primitives:** Native JAX aerodynamic, thermodynamic, structural, and differentiable airfoil geometry (`Airfoil`, CST/spline/panel) modules designed for JIT-compiled design loops.
* **Surrogate-Assisted & Bayesian Inverse Design (`ActiveSpace`):** Drop-in dimensionality reduction (`Manifold`) and variance-aware surrogates (`Surrogate`) supporting delta-method UQ constraint propagation, epistemic trust barriers, closed-loop active learning, and multi-chain [BlackJAX](https://github.com/blackjax-devs/blackjax) NUTS sampling.
* **Out-of-Core Data Bridge (`ft.utils.data`):** Lazy, zero-copy dataset proxies over Zarr, HDF5, NetCDF, and Parquet archives (`Dataset`, `XArrayDataset`, `StreamingDataset`) to train surrogates and stream multi-million-point physics sweeps directly into MDO pipelines.

---

## Installation

Install from source or PyPI using [`uv`](https://docs.astral.sh/uv/) or `pip`:

```bash
# Using uv (recommended)
uv add flowtangent

# Or using pip
pip install flowtangent
```

For local development, testing, and documentation builds:

```bash
git clone https://github.com/eden-uiuc/flowtangent.git
cd flowtangent
uv sync --group dev --group docs
```

> [!NOTE]
> **GPU Acceleration:** FlowTangent installs standard CPU JAX wheels by default. For hardware accelerate execution, install the matching JAX wheel per the [official JAX installation guide](https://jax.readthedocs.io/en/latest/installation.html) or by passing the optional tag when installing flowtangent (e.g. ```flowtangent[cuda13]```).

---

## Quickstart

### 1. Functional PyTree State & End-to-End Sensitivities
Coupled engineering models are standard Equinox PyTrees—any leaf addressed by a `TreePath` (or `ft.update`) is immediately differentiable with `jax.grad`, `jax.jacfwd`, or `jax.jacrev`:

```python
import equinox as eqx
import flowtangent as ft
import jax
import jax.numpy as jnp


class CustomWingSection(ft.Module):  # or ft.Module
    foil: ft.airfoils.Airfoil
    chord: jax.Array
    spar_depth_ratio: jax.Array


section = CustomWingSection(
    foil=ft.airfoils.NACA("2412"),
    chord=jnp.asarray(1.5),
    spar_depth_ratio=jnp.asarray(0.85),
)


# Differentiate an engineering metric w.r.t. EVERY continuous leaf in the PyTree at once
@eqx.filter_jit
@eqx.filter_grad
def section_stiffness_proxy(s: WingSection) -> jax.Array:
    thickness = jnp.max(s.foil.coords[:, 1]) - jnp.min(s.foil.coords[:, 1])
    spar_height = s.chord * thickness * s.spar_depth_ratio
    return spar_height**3 * s.chord  # ~ EI scaling


grads = section_stiffness_proxy(section)
# `grads` is a WingSection PyTree holding d(EI)/d(foil.coords), d(EI)/d(chord), and d(EI)/d(spar_depth_ratio)
```

### 2. Design Spaces, Surrogates & Constrained Optimization
When pairing physics sweeps or datasets with manifolds and surrogates, `DesignSpace` and `ActiveSpace` unify physical PyTree parameters, engineering requirements, and constrained optimization:

```python
import pandas as pd
import flowtangent as ft
from flowtangent.utils.data import load_dataset

ds = load_dataset(
    pd.DataFrame(
        {
            "alpha": jnp.linspace(-2.0, 10.0, 64),
            "CL": 0.11 * jnp.linspace(-2.0, 10.0, 64) + 0.2,
            "CD": 0.006 + 0.0004 * (jnp.linspace(-2.0, 10.0, 64) ** 2),
        }
    )
)

params = (
    ft.Parameter(name="alpha"),
    ft.Parameter(name="CL", is_output=True, max_std=0.05),
    ft.Parameter(name="CD", is_output=True, max_std=0.005),
)
reqs = (
    ft.Requirement(name="alpha", lower_bound=-1.0, upper_bound=8.0, penalty_fn="infinite_penalty"),
    ft.Requirement(name="CL", lower_bound=0.65),
)

# Assemble a DesignSpace (deterministic) or ActiveSpace (probabilistic UQ / MCMC)
space = ft.DesignSpace(dataset=ds, parameters=params, requirements=reqs, manifold=manifold, surrogate=surrogate)
sol = space.optimize(lambda preds, z, d: d["CD"] / d["CL"])
```

---

## Documentation

API references and architectural guides are built with MkDocs and Griffe:

```bash
uv run mkdocs serve
```

---

## Citation

A dedicated journal publication describing FlowTangent's differentiable MDO architecture is in preparation (at which point it will be listed here and in `CITATION.cff` as the primary citation). For version-pinned reproducibility in the interim, cite the archived software release:

```bibtex
@software{flowtangent_v0_4_0,
  author       = {Jordan T. Smart, James Kwak},
  title        = {{FlowTangent}: End-to-End Differentiable Multidisciplinary Design Optimization in {JAX}},
  year         = {2026},
  version      = {0.4.0},
  license      = {AGPL-3.0-only},
  url          = {https://github.com/eden-uiuc/flowtangent}
}
```

## License

FlowTangent is free and open-source software licensed under the **GNU Affero General Public License v3.0** ([`AGPL-3.0`](LICENSE)).