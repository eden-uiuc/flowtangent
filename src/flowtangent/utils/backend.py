import os


def configure_environment(settings):
    """Configures global JAX and XLA compiler flags at runtime.

    Modifies the active JAX session based on the provided settings object.
    This allows switching to debug modes, enabling NaN detection, or viewing
    compiler trace logs without restarting the Python interpreter.

    Args:
        settings: The global configuration object containing framework flags
            (must provide `_DEV_MODE` and `DEBUG_MODE` attributes).
    """
    import jax  # Lazy import safe here

    if settings._DEV_MODE:
        os.environ["JAX_LOGGING_LEVEL"] = "DEBUG"
        os.environ["JAX_DEBUG_LOG_MODULES"] = "jax._src.compiler, jax._src.lru_cache"
        os.environ["JAX_EXPLAIN_CACHE_MISSES"] = "1"

    if settings.DEBUG_MODE:
        jax.config.update("jax_disable_jit", True)
        jax.config.update("jax_debug_nans", True)
        print("FLOWTANGENT WARNING: Debug mode is active. JIT disabled and NaN debugging enabled.")
    else:
        jax.config.update("jax_disable_jit", False)
        jax.config.update("jax_debug_nans", False)
