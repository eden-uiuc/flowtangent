# src/flowtangent/utils/base.py
import typing
from typing import TYPE_CHECKING, Any, ClassVar, Literal, TypeVar, dataclass_transform, get_origin

import equinox as eqx

if TYPE_CHECKING:
    from equinox._module._module import _ModuleMeta as _EqxModuleMeta
else:
    _EqxModuleMeta = type(eqx.Module)

import dataclasses
import inspect

import jax.numpy as jnp
from beartype import beartype
from beartype.typing import Callable
from jaxtyping import jaxtyped


def null_step(*args) -> tuple:
    """A generic no-op function that returns its inputs unchanged.

    Useful as a default placeholder for optional process steps in a workflow pipeline.

    Args:
        *args: Any positional arguments passed to the step.

    Returns:
        tuple: The exact arguments passed in, unmodified.
    """
    return args


T = TypeVar("T")


# --- field ---
@typing.overload
def field(
    default_factory: type[T] | Callable[[], T],
    as_func: Literal[False] = False,
    *,
    init: bool = True,
    kw_only: bool = ...,
    static: bool = False,
    **kwargs: Any,
) -> T: ...


@typing.overload
def field(
    default: T,
    as_func: bool = False,
    *,
    init: bool = True,
    kw_only: bool = ...,
    static: bool = False,
    **kwargs: Any,
) -> T: ...


@typing.overload
def field(
    *,
    init: bool = True,
    kw_only: bool = ...,
    static: bool = False,
    **kwargs: Any,
) -> Any: ...


def field(*args: Any, **kwargs: Any) -> Any:
    """Create an Equinox module field with automatic `default` vs. `default_factory` routing.

    Wraps `equinox.field` to safely handle callables, JAX arrays, and scalar defaults
    in dataclass-style Equinox modules without sharing mutable state or evaluating
    arrays prematurely at class-definition time.

    ### Usage Example
    ```python
    import equinox as eqx
    import jax.numpy as jnp
    import flowtangent as ft


    class SectionSpec(eqx.Module):
        chord: float = ft.field(1.0)
        weights: jax.Array = ft.field(jnp.zeros(4))
        history: list = ft.field(list)
    ```

    Args:
        *args (Any): Up to two optional positional arguments `(initializer, as_func)`,
            where `initializer` is a default value or zero-argument factory callable,
            and `as_func` forces `initializer` to be stored literally as a value rather
            than invoked as a factory.
        **kwargs (Any): Keyword arguments forwarded to `equinox.field` (such as `default`,
            `default_factory`, `init`, `kw_only`, `static`, or `converter`), plus optional
            `as_func (bool)`.

    Returns:
        Any: Configured `dataclasses.Field` descriptor compatible with `equinox.Module`.

    Raises:
        TypeError: If more than 2 positional arguments are supplied.
        ValueError: If an instantiated mutable container (`list`, `dict`, or `set`) is
            passed directly instead of a factory class or callable.
    """
    as_func: bool = kwargs.pop("as_func", False)
    if len(args) > 2:
        raise TypeError(f"field() takes at most 2 positional arguments ({len(args)} given)")
    if len(args) == 2:
        as_func = args[1]

    if len(args) >= 1:
        initializer = args[0]
    elif "default" in kwargs:
        initializer = kwargs.pop("default")
    else:
        # Handles zero-arg `field()`, `field(kw_only=False)`, or explicit `field(default_factory=...)`
        return eqx.field(**kwargs)

    if as_func:
        return eqx.field(default_factory=lambda: initializer, **kwargs)
    if callable(initializer):
        return eqx.field(default_factory=initializer, **kwargs)
    if isinstance(initializer, (list, dict, set)):
        raise ValueError(
            f"Mutable instance {initializer} passed to field. "
            "Pass the uninstantiated class (e.g., list) or a lambda instead."
        )
    if isinstance(initializer, jnp.ndarray):
        return eqx.field(default_factory=lambda: initializer, **kwargs)
    return eqx.field(default=initializer, **kwargs)


# --- static_field ---
@typing.overload
def static_field(
    default_factory: Callable[[], T],
    as_func: Literal[False] = False,
    *,
    init: bool = True,
    kw_only: bool = ...,
    **kwargs: Any,
) -> T: ...


@typing.overload
def static_field(
    default: T,
    as_func: bool = False,
    *,
    init: bool = True,
    kw_only: bool = ...,
    **kwargs: Any,
) -> T: ...


def static_field(*args: Any, **kwargs: Any) -> Any:
    """Create a compile-time static Equinox module field (`static=True`).

    Marks metadata, hyperparameter flags, or non-JAX Python objects as static part
    of the PyTree structure so JAX transformations (`jit`, `grad`, `vmap`) treat
    changes to the field as recompilation triggers rather than traced array leaves.

    ### Usage Example
    ```python
    import equinox as eqx
    import flowtangent as ft


    class SolverConfig(eqx.Module):
        max_iter: int = ft.static_field(100)
        scheme: str = ft.static_field("rk4")
    ```

    Args:
        *args (Any): Optional `(initializer, as_func)` positional arguments forwarded
            to :func:`field`.
        **kwargs (Any): Keyword arguments forwarded to :func:`field` with `static=True`
            enforced.

    Returns:
        Any: Static `dataclasses.Field` descriptor for an `equinox.Module`.
    """
    return field(*args, static=True, **kwargs)


# --- method_field ---
def method_field(
    default: T,
    *,
    init: bool = True,
    kw_only: bool = True,
    **kwargs: Any,
) -> T:
    """Create a static Equinox field storing a callable or class literal without invoking it.

    Combines `as_func=True` and `static=True` so activation functions, kernel classes,
    or callback hooks passed as defaults are stored directly on the module instance
    rather than mistaken for zero-argument `default_factory` constructors.

    ### Usage Example
    ```python
    from typing import Callable
    import equinox as eqx
    import jax.nn as jnn
    import flowtangent as ft


    class LayerSpec(eqx.Module):
        activation: Callable = ft.method_field(jnn.silu)
    ```

    Args:
        default (T): Callable function, method, or class object to store as the default value.
        init (bool): Include the field in the generated `__init__` signature. Defaults to `True`.
        kw_only (bool): Mark the field keyword-only in `__init__`. Defaults to `True`.
        **kwargs (Any): Additional keyword options forwarded to :func:`field`.

    Returns:
        T: Static `dataclasses.Field` descriptor typed as `T` for static type checkers.
    """
    return field(default, as_func=True, static=True, **kwargs)


# --- empty_array ---
def empty_array(shape: tuple[int, ...] | int = 0, dtype: Any = float, **kwargs: Any) -> Any:
    """Create a deferred empty JAX array field for an Equinox module.

    Wraps `jnp.empty` inside a lazy factory closure so uninitialized array placeholders
    allocate fresh buffers per module instance without executing JAX device allocation
    at import time.

    ### Usage Example
    ```python
    import equinox as eqx
    import jax
    import flowtangent as ft


    class ContourBuffer(eqx.Module):
        coordinates: jax.Array = ft.empty_array((0, 2))
        camber: jax.Array = ft.empty_array()
    ```

    Args:
        shape (tuple[int, ...] | int): Target array dimensions, or a single integer for
            1D arrays. Defaults to `0` (producing shape `(0,)`).
        dtype (Any): JAX/NumPy scalar data type for the allocated buffer. Defaults to `float`.
        **kwargs (Any): Additional keyword arguments forwarded to :func:`field`.

    Returns:
        Any: Equinox-compatible `dataclasses.Field` descriptor backed by a `jnp.empty` factory.
    """
    resolved_shape = (shape,) if isinstance(shape, int) else shape
    return field(lambda: jnp.empty(resolved_shape, dtype=dtype), **kwargs)


FLOWTANGENT_REGISTRY = {
    k: getattr(eqx.nn, k)
    for k in eqx.nn.__dir__()
    if (not k.startswith("_") and isinstance(getattr(eqx.nn, k), type) and issubclass(getattr(eqx.nn, k), eqx.Module))
}


def _resolve_class_annotations(namespace: dict[str, Any]) -> dict[str, Any]:
    """Read class annotations, supporting Python 3.14+ deferred annotations."""
    annotations = namespace.get("__annotations__", {})
    if not annotations and "__annotate_func__" in namespace:
        import annotationlib  # type: ignore

        annotate = annotationlib.get_annotate_from_class_namespace(namespace)
        if annotate is not None:
            annotations = annotationlib.call_annotate_function(annotate, annotationlib.Format.FORWARDREF)
    return annotations


def _is_non_field_hint(hint: Any) -> bool:
    """Skip ClassVar and KW_ONLY pseudo-annotations."""
    origin = get_origin(hint)
    if origin is ClassVar or hint is ClassVar or hint is dataclasses.KW_ONLY:
        return True
    if isinstance(hint, str):
        s = hint.strip()
        return (
            s == "ClassVar" or s.startswith(("ClassVar[", "typing.ClassVar")) or s in ("KW_ONLY", "dataclasses.KW_ONLY")
        )
    return False


@dataclass_transform(
    kw_only_default=True,
    field_specifiers=(eqx.field,),
)
class ModuleMeta(_EqxModuleMeta):
    """Metaclass for ft.Module that defaults all declard fields to kw_only=True."""

    def __new__(mcs, name: str, bases: tuple[type, ...], namespace: dict[str, Any], *, kw_only: bool = True, **kwargs):  # noqa: D102
        annotations = _resolve_class_annotations(namespace)

        for key, hint in annotations.items():
            if key.startswith("__") or _is_non_field_hint(hint):
                continue
            if key not in namespace:
                namespace[key] = eqx.field(kw_only=kw_only)
            else:
                val = namespace[key]
                if isinstance(val, dataclasses.Field):
                    # Allow for explicit 'kw_only=False' or 'init=False'
                    if val.init and val.kw_only is dataclasses.MISSING:
                        val.kw_only = kw_only
                elif not isinstance(val, (staticmethod, classmethod, property)) and not inspect.isfunction(val):
                    namespace[key] = eqx.field(default=val, kw_only=kw_only)

        return super().__new__(mcs, name, bases, namespace, **kwargs)

    def __init__(cls, name: str, bases: tuple[type, ...], namespace: dict[str, Any], *, kw_only: bool = True, **kwargs):  # noqa: N805
        # Consume `kw_only` here too, since Python passes class kwargs to both __new__ and __init__
        super().__init__(name, bases, namespace, **kwargs)


class _ModuleRoot(eqx.Module, metaclass=ModuleMeta):
    """Internal root binding ModuleMeta so Pylance treats Module itself as a dataclass."""

    pass


class Module(_ModuleRoot):
    """Base class for all FlowTangent models, components, and state data structures.

    Extends `eqx.Module` by providing automatic class registration for serialization/I/O,
    dynamic name-to-attribute conversion, and automatic runtime type-checking injection.

    Attributes:
        name (str | None): A static string identifier for the module. Defaults to the class name.
    """

    name: str | None = static_field(None)

    def __check_init__(self):
        """Post-initialization hook to ensure a valid name attribute exists."""
        if self.name is None:
            object.__setattr__(self, "name", self.__class__.__name__)

    def __init_subclass__(cls, **kwargs) -> None:
        """Metaclass hook invoked when a subclass is created.

        Performs three primary tasks:
        1. Strips internal Equinox keyword arguments (`kw_only`).
        2. Registers the subclass in `FLOWTANGENT_REGISTRY` for save/load resolution.
        3. Scans all custom methods and automatically decorates them with `jaxtyped`
           and `beartype` if they contain type annotations.

        Raises:
            ValueError: If a class with the same name is already registered from a different module.
        """
        if cls.__name__.startswith("_"):
            return super().__init_subclass__(**kwargs)

        if cls.__name__ in FLOWTANGENT_REGISTRY:
            existing_cls = FLOWTANGENT_REGISTRY[cls.__name__]
            if existing_cls is not cls:
                raise ValueError(
                    f"Class '{cls.__name__}' is already registered.\n"
                    f"  First registered by: {existing_cls.__module__}\n"
                    f"  Now registered by:   {cls.__module__}"
                )
        FLOWTANGENT_REGISTRY[cls.__name__] = cls

        dataclass_fields = getattr(cls, "__dataclass_fields__", {})

        # Auto-apply jaxtyped to all standard methods that have type annotations
        for attr_name, attr_value in cls.__dict__.items():
            if attr_name in dataclass_fields:
                continue  # Skip dataclass defaults
            # Skip dunder methods (__init__, __call__, etc.) to avoid breaking Equinox
            if inspect.isfunction(attr_value) and not attr_name.startswith("__"):
                annotations = getattr(attr_value, "__annotations__", {})
                # If the method has any annotations (return or args), wrap it
                if annotations:
                    wrapped_method = jaxtyped(typechecker=beartype)(attr_value)
                    setattr(cls, attr_name, wrapped_method)

        super().__init_subclass__(**kwargs)

    def __repr__(self) -> str:
        """Returns the module's name as its string representation."""
        return f"{self.name}"

    @property
    def field_name(self) -> str:
        """Converts the module's name to lowercase with spaces replaced by underscores.

        Provides a lookup key for named components. Other punctuation and leading
        digits are retained, so the result need not be a valid Python identifier.

        ### Mathematical Formulation
        For the resolved name $n$, $k = lower(replace(str(n), " ", "_"))$.

        ### Process Architecture
        Resolve a truthy non-string name through its `value` attribute, then
        convert to a string, replace spaces, and lowercase.

        ### Usage Example
        ```python
        from flowtangent import Module

        module = Module(name="Main Wing")
        assert module.field_name == "main_wing"
        ```

        Returns:
            str: The normalized name, including any retained punctuation.

        Raises:
            AttributeError: If a truthy non-string name has no `value` attribute.
        """
        actual_name = self.name
        if actual_name and not isinstance(actual_name, str):
            if hasattr(actual_name, "value"):
                actual_name = actual_name.value
            else:
                raise AttributeError(f"Unable to resolve field name for {self}.")

        return str(actual_name).replace(" ", "_").lower()
