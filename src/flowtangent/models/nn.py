from typing import Any, TypeAlias, Iterable
from collections import defaultdict
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
import plotly.graph_objects as go
import sys
import os
import tempfile

from beartype.typing import Any, Callable, Literal

from ..utils import Module
from ..utils.typing import _
from ..utils.data import DataLoader, LatentDataLoader, SlicedDataLoader

_loader: TypeAlias = DataLoader | LatentDataLoader | SlicedDataLoader

# --- Training Logging ---

class TrainingLogger:
    """Base no-op logger (Null Object pattern for logging_mode='off' or headless workers)."""

    def on_train_start(self, epochs: int) -> None:
        pass

    def iter_batches(
        self, data: Iterable[Any], epoch: int, stage: Literal["train", "val"] = "train"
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
        self, data: Iterable[Any], epoch: int, stage: Literal["train", "val"] = "train"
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

    def on_epoch_end(self, epoch: int, metrics: dict[str, float]) -> None:
        if self._epoch_bar is None:
            return
        postfix = {"train": f"{metrics['train_loss']:.4g}"}
        if "val_loss" in metrics:
            postfix["val"] = f"{metrics['val_loss']:.4g}"
        self._epoch_bar.set_postfix(postfix, refresh=False)
        self._epoch_bar.update(1)

    def on_train_end(self, history: dict[str, list[float]]) -> None:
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

    def on_epoch_end(self, epoch: int, metrics: dict[str, float]) -> None:
        super().on_epoch_end(epoch, metrics)
        for k, v in metrics.items():
            if k != "epoch":
                self._history[k].append(v)

        if (epoch + 1) % self.plot_every != 0:
            return

        epochs_x = tuple(range(1, len(self._history["train_loss"]) + 1))
        train_y = tuple(self._history["train_loss"])
        val_y = tuple(self._history.get("val_loss", ()))
        all_vals = train_y + val_y
        y_scale = "log" if (all_vals and min(all_vals) > 0.0) else "linear"

        if self._widget is not None:
            with self._widget.batch_update():
                self._widget.data[0].x = epochs_x
                self._widget.data[0].y = train_y
                if val_y:
                    self._widget.data[1].x = epochs_x
                    self._widget.data[1].y = val_y
                self._widget.layout.yaxis.type = y_scale
        elif self._display_handle is not None:
            self._display_handle.update(_build_convergence_figure(self._history))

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

    def _report_with_optional_checkpoint(
        self, metrics: dict[str, float], model: Any, save_ckpt: bool
    ) -> None:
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

    def on_epoch_end(
        self, epoch: int, metrics: dict[str, float], model: Any = None
    ) -> None:
        self._last_metrics = metrics
        should_ckpt = (
            self.checkpoint_every is not None
            and self.checkpoint_every >= 1
            and (epoch + 1) % self.checkpoint_every == 0
        )
        self._reported_end_ckpt = should_ckpt
        self._report_with_optional_checkpoint(metrics, model, save_ckpt=should_ckpt)

    def on_train_end(
        self, history: dict[str, list[float]], model: Any = None
    ) -> None:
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


def _build_convergence_figure(history: dict[str, list[float]]) -> go.Figure:
    train_y = history.get("train_loss", [])
    val_y = history.get("val_loss", [])
    epochs_x = list(range(1, len(train_y) + 1))
    all_vals = train_y + val_y
    y_scale = "log" if (all_vals and min(all_vals) > 0.0) else "linear"

    fig = go.Figure()
    fig.add_scatter(x=epochs_x, y=train_y, mode="lines", name="Train Loss", line=dict(color="#0072B2", width=2))
    fig.add_scatter(x=epochs_x, y=val_y, mode="lines", name="Val Loss", line=dict(color="#D55E00", width=2, dash="dash"))
    fig.update_layout(
        title="Training Convergence",
        xaxis_title="Epoch",
        yaxis_title="Loss",
        yaxis_type=y_scale,
        template="plotly_white",
        height=340,
        margin=dict(l=55, r=30, t=45, b=45),
    )
    return fig


def resolve_logger(
    mode: Literal["off", "auto", "notebook", "terminal", "ray"] | TrainingLogger = "auto",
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
    logging_mode: Literal["off", "auto", "notebook", "terminal", "ray"] | TrainingLogger = "auto",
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
    opt_state = tx.init(eqx.filter(model, eqx.is_array))

    @eqx.filter_jit
    def make_step(current_model, current_opt_state, batch):
        (loss, metrics), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(current_model, batch)
        updates, next_opt_state = tx.update(grads, current_opt_state, current_model)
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

            if stop_fn is not None and stop_fn(epoch_metrics, model):
                break
    finally:
        logger.on_train_end(history, model=model)

    return model

class TransformerBlock(Module):
    """A standard pre-norm transformer block."""

    mha: eqx.nn.MultiheadAttention = _
    mlp: eqx.nn.MLP = _
    ln1: eqx.nn.LayerNorm = _
    ln2: eqx.nn.LayerNorm = _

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
