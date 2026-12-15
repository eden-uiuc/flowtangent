import math
import os
import re
import sys
import tempfile
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Iterable, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import plotly.graph_objects as go
from beartype.typing import Any, Callable, Literal
from plotly.subplots import make_subplots

from ..utils import Module
from ..utils.data import DataLoader, LatentDataLoader, SlicedDataLoader

_loader: TypeAlias = DataLoader | LatentDataLoader | SlicedDataLoader

# --- Training Logging ---


class TrainingLogger:
    """Base no-op logger (Null Object pattern for logging_mode='off' or headless workers)."""

    def on_train_start(self, epochs: int) -> None:
        pass

    def iter_batches(
        self,
        data: Iterable[Any],
        epoch: int,
        stage: Literal["train", "val"] = "train",  # noqa: F821
    ) -> Iterable[Any]:
        return data

    def on_batch_end(self, step: int, loss: Any) -> None:
        pass

    def on_epoch_end(self, epoch: int, metrics: dict[str, float], model: Any = None) -> None:
        pass

    def on_train_end(self, history: dict[str, list[float]], model: Any = None) -> None:
        pass


class TerminalLogger(TrainingLogger):
    """CLI tqdm progress bars with throttled GPU host syncs and optional HTML plot export."""

    def __init__(
        self,
        log_every_n_steps: int = 25,
        save_plot_path: str | None = None,
    ):
        from tqdm import tqdm

        self._tqdm = tqdm
        self.log_every_n_steps = log_every_n_steps
        self.save_plot_path = save_plot_path
        self._epoch_bar: Any = None
        self._batch_bar: Any = None

    def on_train_start(self, epochs: int) -> None:
        self._epoch_bar = self._tqdm(total=epochs, desc="Training", dynamic_ncols=True)

    def iter_batches(
        self,
        data: Iterable[Any],
        epoch: int,
        stage: Literal["train", "val"] = "train",  # noqa: F821
    ) -> Iterable[Any]:
        label = "Train" if stage == "train" else "Val"
        desc = "Compiling XLA..." if (epoch == 0 and stage == "train") else f"Epoch {epoch + 1} [{label}]"
        self._batch_bar = self._tqdm(data, desc=desc, leave=False, dynamic_ncols=True)
        try:
            for batch in self._batch_bar:
                yield batch
        finally:
            self._batch_bar.close()
            self._batch_bar = None

    def on_batch_end(self, step: int, loss: Any) -> None:
        if self._batch_bar is None:
            return
        if step == 0:
            self._batch_bar.set_description("Running Batches")
        # Throttle .item() calls so JAX dispatches GPU kernels asynchronously
        if step % self.log_every_n_steps == 0:
            self._batch_bar.set_postfix(loss=f"{float(loss):.4g}", refresh=False)

    def on_epoch_end(self, epoch: int, metrics: dict[str, float], **kwargs) -> None:
        if self._epoch_bar is None:
            return
        postfix = {"train": f"{metrics['train_loss']:.4g}"}
        if "val_loss" in metrics:
            postfix["val"] = f"{metrics['val_loss']:.4g}"
        self._epoch_bar.set_postfix(postfix, refresh=False)
        self._epoch_bar.update(1)

    def on_train_end(self, history: dict[str, list[float]], **kwargs) -> None:
        if self._epoch_bar is not None:
            self._epoch_bar.close()
        if self.save_plot_path and history.get("train_loss"):
            fig = _build_convergence_figure(history)
            fig.write_html(self.save_plot_path)
            self._tqdm.write(f"Training complete. Convergence saved to '{self.save_plot_path}'.")


class NotebookLogger(TerminalLogger):
    """Jupyter logger with notebook tqdm bars and live convergence updates."""

    def __init__(self, plot_every: int = 1, log_every_n_steps: int = 25):
        from tqdm.notebook import tqdm as notebook_tqdm

        super().__init__(log_every_n_steps=log_every_n_steps, save_plot_path=None)
        self._tqdm = notebook_tqdm
        self.plot_every = plot_every
        self._history: dict[str, list[float]] = defaultdict(list)
        self._widget: Any = None
        self._display_handle: Any = None

    def on_train_start(self, epochs: int) -> None:
        from IPython.display import display

        super().on_train_start(epochs)
        # Try FigureWidget first; fall back to DisplayHandle if anywidget/ipywidgets is unavailable
        try:
            self._widget = go.FigureWidget(_build_convergence_figure({}))
            display(self._widget)
        except Exception:
            self._widget = None
            self._display_handle = display(_build_convergence_figure({}), display_id=True)

    def _refresh_plot(self) -> None:
        if not self._history:
            return
        try:
            new_fig = _build_convergence_figure(self._history)
            if self._widget is not None:
                with self._widget.batch_update():
                    if len(self._widget.data) != len(new_fig.data):
                        self._widget.data = []
                        self._widget.layout = new_fig.layout
                        self._widget.add_traces(new_fig.data)
                    else:
                        for dst_trace, src_trace in zip(self._widget.data, new_fig.data):
                            dst_trace.x = src_trace.x
                            dst_trace.y = src_trace.y
                        self._widget.layout = new_fig.layout
            elif self._display_handle is not None:
                self._display_handle.update(new_fig)
        except Exception:
            pass

    def on_epoch_end(
        self,
        epoch: int,
        metrics: dict[str, float],
        *,
        model: Any = None,
        **kwargs: Any,
    ) -> None:
        super().on_epoch_end(epoch, metrics, model=model, **kwargs)
        for k, v in metrics.items():
            if k != "epoch":
                self._history[k].append(v)

        if (epoch + 1) % self.plot_every == 0:
            self._refresh_plot()

    def on_train_end(
        self,
        history: dict[str, list[float]],
        *,
        model: Any = None,
        **kwargs: Any,
    ) -> None:
        super().on_train_end(history, model=model, **kwargs)
        # Ensure the final epoch is rendered if plot_every > 1 or stop_fn triggered early
        self._refresh_plot()


def _in_ray_tune_session() -> bool:
    """Return True only when executing inside an active Ray Tune trial worker."""
    try:
        from ray import tune

        return bool(tune.get_context().get_trial_id())
    except Exception:
        return False


class RayTuneLogger(TrainingLogger):
    """Reports epoch metrics and optional Equinox checkpoints to Ray Tune."""

    def __init__(
        self,
        checkpoint_every: int | None = None,
        checkpoint_at_end: bool = False,
        checkpoint_filename: str = "model.eqx",
        save_fn: Callable[[Any, Path], None] | None = None,
        metric_filter: Callable[[str], bool] | None = None,
    ):
        """
        Args:
            checkpoint_every: Save and attach a Checkpoint every N epochs (None disables periodic saves).
            checkpoint_at_end: If True, saves a final checkpoint when training finishes.
            checkpoint_filename: Filename written inside the Ray Checkpoint directory.
            save_fn: Optional custom serializer `(model, filepath) -> None`. Defaults to `eqx.tree_serialise_leaves`.
            metric_filter: Optional predicate filtering which metric keys get sent to Tune.
        """
        self.checkpoint_every = checkpoint_every
        self.checkpoint_at_end = checkpoint_at_end
        self.checkpoint_filename = checkpoint_filename
        self.save_fn = save_fn or (lambda m, p: eqx.tree_serialise_leaves(p, m))
        self.metric_filter = metric_filter
        self._last_metrics: dict[str, float] = {}
        self._reported_end_ckpt: bool = False

    def _filter_metrics(self, metrics: dict[str, float]) -> dict[str, float]:
        if self.metric_filter is None:
            return dict(metrics)
        return {k: v for k, v in metrics.items() if self.metric_filter(k)}

    def _report_with_optional_checkpoint(self, metrics: dict[str, float], model: Any, save_ckpt: bool) -> None:
        if not _in_ray_tune_session():
            return

        from ray import tune
        from ray.tune import Checkpoint

        payload = self._filter_metrics(metrics)
        if save_ckpt and model is not None:
            with tempfile.TemporaryDirectory() as tmpdir:
                ckpt_file = Path(tmpdir) / self.checkpoint_filename
                self.save_fn(model, ckpt_file)
                tune.report(payload, checkpoint=Checkpoint.from_directory(tmpdir))
        else:
            tune.report(payload)

    def on_epoch_end(self, epoch: int, metrics: dict[str, float], model: Any = None) -> None:
        self._last_metrics = metrics
        should_ckpt = (
            self.checkpoint_every is not None
            and self.checkpoint_every >= 1
            and (epoch + 1) % self.checkpoint_every == 0
        )
        self._reported_end_ckpt = should_ckpt
        self._report_with_optional_checkpoint(metrics, model, save_ckpt=should_ckpt)

    def on_train_end(self, history: dict[str, list[float]], model: Any = None) -> None:
        # Ensure final weights are saved on early stop or when epochs % checkpoint_every != 0
        if self.checkpoint_at_end and not self._reported_end_ckpt and self._last_metrics:
            self._report_with_optional_checkpoint(self._last_metrics, model, save_ckpt=True)


def load_tune_checkpoint(
    skeleton_model: Any,
    checkpoint: Any,
    checkpoint_filename: str = "model.eqx",
) -> Any:
    """Restore a fitted Equinox model from a `ray.tune.Result.checkpoint`."""
    with checkpoint.as_directory() as ckpt_dir:
        return eqx.tree_deserialise_leaves(Path(ckpt_dir) / checkpoint_filename, skeleton_model)


_LOG_CANDIDATE_METRICS = {"loss", "mse", "rmse", "mae", "kl"}
_UPPER_ACRONYMS = {
    "loss": "Loss",
    "mse": "MSE",
    "rmse": "RMSE",
    "mae": "MAE",
    "r2": "R²",
    "kl": "KL",
    "nll": "NLL",
    "elbo": "ELBO",
    "lr": "Learning Rate",
}


def _to_float_list(values: list[Any]) -> list[float]:
    """Convert scalar, (1,), or (D,) JAX/NumPy history entries into plain Python floats."""
    if not values:
        return []
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 1:
        return arr.tolist()
    if arr.ndim == 2 and arr.shape[1] == 1:
        return arr[:, 0].tolist()
    return np.mean(arr.reshape(arr.shape[0], -1), axis=1).tolist()


def _split_model_prefix(base_key: str) -> tuple[str | None, str]:
    """Split `'Main Wing MAE'` -> `('Main Wing', 'MAE')`, or `'loss'` -> `(None, 'loss')`."""
    stripped = base_key.strip()
    if " " in stripped:
        prefix, metric = stripped.rsplit(None, 1)
        return prefix, metric
    return None, stripped


def _format_label(text: str) -> str:
    """Format metric labels while preserving uppercase model/aerodynamic names like 'CL' or 'CDi'."""
    tokens = re.split(r"[\s_]+", text.strip())
    formatted = []
    for tok in tokens:
        if not tok:
            continue
        low = tok.lower()
        if low in _UPPER_ACRONYMS and (tok.islower() or low == "r2"):
            formatted.append(_UPPER_ACRONYMS[low])
        elif any(c.isupper() for c in tok):
            formatted.append(tok)
        else:
            formatted.append(tok.capitalize())
    return " ".join(formatted)


def _group_history_metrics(
    history: dict[str, list[Any]],
) -> tuple[str | None, list[tuple[str, str, list[float], list[float]]]]:
    """Return `(shared_model_name, [(display_title, metric_type, train_vals, val_vals), ...])`."""
    groups: dict[str, dict[str, list[float]]] = {}

    for key, raw_values in history.items():
        if not raw_values or key in {"epoch", "step"}:
            continue
        values = _to_float_list(raw_values)
        if key.startswith("train_"):
            base, split = key[6:], "train"
        elif key.startswith("val_"):
            base, split = key[4:], "val"
        else:
            base, split = key, "single"
        groups.setdefault(base, {})[split] = values

    ordered_bases = (["loss"] if "loss" in groups else []) + [k for k in groups if k != "loss"]

    parsed = [(base, *_split_model_prefix(base)) for base in ordered_bases]
    prefixes = {prefix for _, prefix, _ in parsed if prefix is not None}
    shared_prefix = next(iter(prefixes)) if len(prefixes) == 1 else None

    result: list[tuple[str, str, list[float], list[float]]] = []
    for base, prefix, metric_token in parsed:
        entry = groups[base]
        train_vals = entry.get("train", entry.get("single", []))
        val_vals = entry.get("val", [])
        # Strip model prefix from subplot title only when unambiguous across the whole figure
        raw_title = metric_token if (shared_prefix and prefix == shared_prefix) else base
        result.append((_format_label(raw_title), metric_token, train_vals, val_vals))

    return shared_prefix, result


def _choose_y_scale(metric_token: str, values: list[float]) -> str:
    arr = np.asarray(values, dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0 or np.min(finite) <= 0.0:
        return "linear"
    if metric_token.lower() in _LOG_CANDIDATE_METRICS:
        return "log"
    return "log" if (np.max(finite) / np.min(finite) >= 10.0) else "linear"


def _build_convergence_figure(history: dict[str, list[Any]]) -> go.Figure:
    shared_prefix, metric_groups = _group_history_metrics(history)
    if not metric_groups:
        metric_groups = [("Loss", "loss", [], [])]

    n_metrics = len(metric_groups)
    n_cols = 1 if n_metrics == 1 else 2
    n_rows = math.ceil(n_metrics / n_cols)

    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=[title for title, _, _, _ in metric_groups],
        horizontal_spacing=0.10,
        vertical_spacing=max(0.08, 0.22 / max(n_rows, 1)),
    )

    shown_train_legend = False
    shown_val_legend = False

    for idx, (_, metric_token, train_y, val_y) in enumerate(metric_groups):
        row = (idx // n_cols) + 1
        col = (idx % n_cols) + 1

        if train_y:
            fig.add_scatter(
                x=list(range(1, len(train_y) + 1)),
                y=train_y,
                mode="lines",
                name="Train",
                legendgroup="train",
                showlegend=not shown_train_legend,
                line=dict(color="#0072B2", width=2),
                row=row,
                col=col,
            )
            shown_train_legend = True

        if val_y:
            fig.add_scatter(
                x=list(range(1, len(val_y) + 1)),
                y=val_y,
                mode="lines",
                name="Validation",
                legendgroup="val",
                showlegend=not shown_val_legend,
                line=dict(color="#D55E00", width=2, dash="dash"),
                row=row,
                col=col,
            )
            shown_val_legend = True

        y_scale = _choose_y_scale(metric_token, train_y + val_y)
        fig.update_yaxes(type=y_scale, row=row, col=col)
        if row == n_rows or (idx + n_cols) >= n_metrics:
            fig.update_xaxes(title_text="Epoch", row=row, col=col)

    main_title = f"Training Convergence — {shared_prefix}" if shared_prefix else "Training Convergence"
    fig.update_layout(
        title=main_title,
        template="plotly_white",
        height=320 if n_rows == 1 else 260 * n_rows + 60,
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1.0),
        margin=dict(l=55, r=25, t=65, b=45),
    )
    return fig


def resolve_logger(
    mode: Literal["off", "auto", "notebook", "terminal", "ray"] | TrainingLogger = "auto",  # noqa: F821
    plot_every: int = 1,
    log_every_n_steps: int = 25,
    save_plot_path: str | None = None,
) -> TrainingLogger:
    if isinstance(mode, TrainingLogger):
        return mode
    if mode == "off":
        return TrainingLogger()
    if mode == "ray":
        return RayTuneLogger()

    if mode == "auto":
        # Silence automatically inside Ray Tune workers or non-interactive batch jobs
        if _in_ray_tune_session():
            return RayTuneLogger()
        if any(k.startswith(("RAY_", "TUNE_")) for k in os.environ):
            return TrainingLogger()
        try:
            from IPython import get_ipython

            shell = get_ipython().__class__.__name__
            if shell == "ZMQInteractiveShell":
                print("Initiating Notebook Logging...")
                return NotebookLogger(plot_every=plot_every, log_every_n_steps=log_every_n_steps)
        except (NameError, ImportError, AttributeError):
            pass
        if not sys.stdout.isatty():
            return TrainingLogger()
        print("Initiating Terminal Logging...")
        return TerminalLogger(log_every_n_steps=log_every_n_steps, save_plot_path=save_plot_path)

    if mode == "notebook":
        return NotebookLogger(plot_every=plot_every, log_every_n_steps=log_every_n_steps)
    return TerminalLogger(log_every_n_steps=log_every_n_steps, save_plot_path=save_plot_path)


# --- Model Training ---


def train_model(
    model: Any,
    train_data: _loader | Any,
    loss_fn: Callable,
    *,
    learning_rate: float | optax.Schedule = 1e-3,
    optimizer: optax.GradientTransformation | None = None,
    epochs: int = 50,
    plot_every: int = 1,
    log_every_n_steps: int = 25,
    save_plot_path: str | None = None,
    logging_mode: Literal["off", "auto", "notebook", "terminal", "ray"] | TrainingLogger = "auto",  # noqa: F821
    stop_fn: Callable[[dict[str, float], Any], bool] | None = None,
    test_data: "_loader | None" = None,
) -> Any:
    logger = resolve_logger(
        logging_mode,
        plot_every=plot_every,
        log_every_n_steps=log_every_n_steps,
        save_plot_path=save_plot_path,
    )

    tx = optimizer if optimizer is not None else optax.adam(learning_rate)
    opt_state = tx.init(eqx.filter(model, eqx.is_inexact_array))

    @eqx.filter_jit
    def make_step(current_model, current_opt_state, batch):
        (loss, metrics), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(current_model, batch)
        params = eqx.filter(current_model, eqx.is_inexact_array)
        updates, next_opt_state = tx.update(grads, current_opt_state, params)
        next_model = eqx.apply_updates(current_model, updates)
        return next_model, next_opt_state, loss, metrics

    @eqx.filter_jit
    def eval_step(current_model, batch):
        return loss_fn(current_model, batch)

    def _reduce_epoch(trackers: dict[str, list[jax.Array]], prefix: str) -> dict[str, float]:
        return {f"{prefix}_{k}": float(jnp.mean(jnp.stack(v))) for k, v in trackers.items()}

    history: dict[str, list[float]] = defaultdict(list)
    logger.on_train_start(epochs)

    try:
        for epoch in range(epochs):
            train_trackers: dict[str, list[jax.Array]] = defaultdict(list)
            for step, batch in enumerate(logger.iter_batches(train_data, epoch, stage="train")):
                model, opt_state, train_loss, train_metrics = make_step(model, opt_state, batch)
                logger.on_batch_end(step, train_loss)
                train_trackers["loss"].append(train_loss)
                for m, v in train_metrics.items():
                    train_trackers[m].append(v)

            epoch_metrics: dict[str, float] = {
                "epoch": float(epoch),
                **_reduce_epoch(train_trackers, "train"),
            }

            if test_data is not None:
                val_trackers: dict[str, list[jax.Array]] = defaultdict(list)
                for batch in logger.iter_batches(test_data, epoch, stage="val"):
                    val_loss, val_metrics = eval_step(model, batch)
                    val_trackers["loss"].append(val_loss)
                    for m, v in val_metrics.items():
                        val_trackers[m].append(v)
                epoch_metrics.update(_reduce_epoch(val_trackers, "val"))

            for k, v in epoch_metrics.items():
                if k != "epoch":
                    history[k].append(v)

            logger.on_epoch_end(epoch, epoch_metrics, model=model)

            try:
                if stop_fn is not None and stop_fn(epoch_metrics, model):
                    break
            except Exception as e:
                warnings.warn(f"Failed to evaluate stop function. Current metrics: {epoch_metrics}. Error Msg.: {e}")
    finally:
        logger.on_train_end(history, model=model)

    return model


class TransformerBlock(Module):
    """A standard pre-norm transformer block."""

    mha: eqx.nn.MultiheadAttention
    mlp: eqx.nn.MLP
    ln1: eqx.nn.LayerNorm
    ln2: eqx.nn.LayerNorm

    def __init__(self, hidden_size: int, num_heads: int, key):
        k1, k2 = jax.random.split(key)
        self.mha = eqx.nn.MultiheadAttention(num_heads, hidden_size, key=k1)
        self.mlp = eqx.nn.MLP(hidden_size, hidden_size, hidden_size * 4, 1, key=k2)
        self.ln1 = eqx.nn.LayerNorm(hidden_size)
        self.ln2 = eqx.nn.LayerNorm(hidden_size)

    def __call__(self, x):
        # x shape: [seq_len, hidden_size]
        x_norm1 = jax.vmap(self.ln1)(x)
        x = x + self.mha(x_norm1, x_norm1, x_norm1)

        x_norm2 = jax.vmap(self.ln2)(x)
        x = x + jax.vmap(self.mlp)(x_norm2)
        return x


__all__ = ["train_model", "TransformerBlock"]
