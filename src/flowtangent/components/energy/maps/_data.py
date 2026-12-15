import json
from functools import lru_cache
from pathlib import Path
from typing import Any

# import pycycle.api as pyc
from ....utils.io import _ft_root
from ._classes import CompressorMap, TurbineMap

# ----------------------------------------------------------------------------------------------------------------------
# Map Specifications (Sourced from PyCycle)
# ----------------------------------------------------------------------------------------------------------------------

_MAP_DIR = _ft_root() / "data/turbo_maps"
STUB_FILE = Path(__file__).resolve().parent / "_data.pyi"


def _from_data(data: dict, file_path: Path):
    """Dispatches the loaded JSON data to the correct Map class."""
    map_type = data.get("type", "compressor").lower()

    if map_type == "compressor":
        return CompressorMap.from_json(file_path)
    elif map_type == "turbine":
        return TurbineMap.from_json(file_path)
    else:
        raise ValueError(f"Unrecognized map type '{map_type}' in {file_path.name}")


@lru_cache(maxsize=None)
def load_map(name: str):
    """
    Helper that does the disk I/O, safely cached, and routes by type.
    """
    # 1. Try loading as an explicit local file path first
    explicit_path = Path(name)
    if explicit_path.exists():
        try:
            with open(explicit_path, "r") as f:
                data = json.load(f)
        except Exception as e:
            # Chain the exception with `from e` to preserve the stack trace
            raise AttributeError(f"Found map file {name}, but unable to load: {e}") from e

        # Return immediately, preventing the fall-through
        return _from_data(data, explicit_path)

    # 2. If not a local file, fall back to the FlowTangent library
    file_path = _MAP_DIR / f"{name}.json"
    if not file_path.exists():
        raise AttributeError(f"Map '{name}' not found in FlowTangent library ({_MAP_DIR}).")

    try:
        with open(file_path, "r") as f:
            data = json.load(f)
    except Exception as e:
        raise AttributeError(f"Found library map {name}, but unable to load: {e}") from e

    # Return using the helper
    return _from_data(data, file_path)


def __getattr__(name: str) -> Any:
    """Intercepts module-level attribute access."""
    # Ignore private attributes to prevent messing with Python internals
    if name.startswith("_"):
        raise AttributeError(f"module '{__name__}' has no attribute '{name}'")

    return load_map(name)


def __dir__():
    """Allows IDEs and the `dir()` command to see the available maps."""
    # List all .json files in the directory without their extensions
    if _MAP_DIR.exists():
        return [f.stem for f in _MAP_DIR.glob("*.json")] + ["load_map"]
    return []


def generate_stub():
    lines = [
        "from typing import Any",
        "from ._classes import CompressorMap, TurbineMap",
        "",
        "def load_map(name: str) -> CompressorMap | TurbineMap: ...",
        "",
    ]

    for map_file in _MAP_DIR.glob("*.json"):
        with open(map_file, "r") as f:
            data = json.load(f)

        map_type = data.get("type", "compressor").lower()
        type_hint = "CompressorMap" if map_type == "compressor" else "TurbineMap"

        # Write the attribute to the stub file
        lines.append(f"{map_file.stem}: {type_hint}")

    STUB_FILE.write_text("\n".join(lines))
    print(f"Generated {STUB_FILE.name} with {len(lines) - 3} maps.")


if __name__ == "__main__":
    generate_stub()
