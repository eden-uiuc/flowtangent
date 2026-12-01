# src/flowtangent/utils/base.py
import typing
import equinox as eqx

from typing import TYPE_CHECKING, TypeVar, ClassVar, Literal, Any, dataclass_transform, get_args, get_origin

if TYPE_CHECKING:
    from equinox._module._module import _ModuleMeta as _EqxModuleMeta
else:
    _EqxModuleMeta = type(eqx.Module)

import sys
import inspect
import dataclasses
import jax.numpy as jnp
from beartype import beartype
from beartype.typing import Callable
from jaxtyping import jaxtyped

from .typing import _Placeholder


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
    """Smart wrapper for `eqx.field` that automatically routes to `default` or `default_factory`."""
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
    """Alias for creating static fields in Equinox modules."""
    return field(*args, static=True, **kwargs)


# --- method_field ---
def method_field(
    default: T,
    *,
    init: bool = True,
    kw_only: bool = True,
    **kwargs: Any,
) -> T: 
    """Alias for fields holding callables or classes without triggering factory evaluation."""
    return field(default, as_func=True, static=True, **kwargs)

# --- private_field ---
def private_field(
    default: Any = dataclasses.MISSING,
    *,
    as_func: bool = False,
    init: Literal[False] = False,
    **kwargs: Any,
) -> Any:
    """Alias for non-init private state fields in Equinox modules."""
    if default is dataclasses.MISSING:
        return field(as_func=as_func, init=init, **kwargs)
    return field(default, as_func=as_func, init=init, **kwargs)


# --- empty_array ---
def empty_array(shape: tuple[int, ...] | int = 0, dtype: Any = float, **kwargs: Any) -> Any:
    """Syntactic sugar for instantiating an empty JAX array field in an Equinox module."""
    resolved_shape = (shape,) if isinstance(shape, int) else shape
    return field(lambda: jnp.empty(resolved_shape, dtype=dtype), **kwargs)


FLOWTANGENT_REGISTRY = {}

def _resolve_class_annotations(namespace: dict[str, Any]) -> dict[str, Any]:
    """Read class annotations, supporting Python 3.14+ deferred annotations."""
    annotations = namespace.get("__annotations__", {})
    if not annotations and "__annotate_func__" in namespace:
        import annotationlib

        annotate = annotationlib.get_annotate_from_class_namespace(namespace)
        if annotate is not None:
            annotations = annotationlib.call_annotate_function(
                annotate, annotationlib.Format.FORWARDREF
            )
    return annotations

def _is_non_field_hint(hint: Any) -> bool:
    """Skip ClassVar and KW_ONLY pseudo-annotations."""
    origin = get_origin(hint)
    if origin is ClassVar or hint is ClassVar or hint is dataclasses.KW_ONLY:
        return True
    if isinstance(hint, str):
        s = hint.strip()
        return (
            s == "ClassVar"
            or s.startswith(("ClassVar[", "typing.ClassVar"))
            or s in ("KW_ONLY", "dataclasses.KW_ONLY")
        )
    return False

@dataclass_transform(
    kw_only_default=True,
    field_specifiers=(eqx.field, private_field),
)
class ModuleMeta(_EqxModuleMeta):
    """Metaclass for ft.Module that defaults all declard fields to kw_only=True."""

    def __new__(mcs, name: str, bases: tuple[type, ...], namespace: dict[str, Any], *, kw_only: bool = True, **kwargs):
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

    def __init__(cls, name: str, bases: tuple[type, ...], namespace: dict[str, Any], *, kw_only: bool = True, **kwargs):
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




