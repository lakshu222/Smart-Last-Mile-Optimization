"""Load one ALMRRC route (route data, sequence, packages, travel times).

The dataset folder is chosen in this order:
    1. the ``data_dir`` argument (CLI: --data-dir),
    2. the ALMRRC_DATA_DIR environment variable,
    3. <project_root>/data/raw/almrrc2021-data-training/model_build_inputs
"""

import json
import os
from pathlib import Path

import ijson

DATA_DIR_ENV = "ALMRRC_DATA_DIR"
DEFAULT_DATA_DIR = (
    Path(__file__).resolve().parents[1]
    / "data" / "raw" / "almrrc2021-data-training"
    / "model_build_inputs"
)

# Kept for backward compatibility with older scripts.
DATA_DIR = DEFAULT_DATA_DIR

# Package data is large, so each dataset folder is loaded only once.
_package_cache = {}


def get_data_dir(data_dir=None):
    """Return the dataset folder as a Path (argument > env var > default)."""
    chosen = data_dir or os.environ.get(DATA_DIR_ENV) or DEFAULT_DATA_DIR
    path = Path(chosen).expanduser()
    if not path.is_dir():
        raise FileNotFoundError(
            f"Dataset folder not found: {path}\n"
            f"Pass --data-dir, set {DATA_DIR_ENV}, or place the data at:\n"
            f"{DEFAULT_DATA_DIR}"
        )
    return path


def read_route(file_name, route_id, data_dir=None):
    folder = get_data_dir(data_dir)
    file_path = folder / file_name
    if not file_path.is_file():
        raise FileNotFoundError(f"Required dataset file not found: {file_path}")

    # Read smaller files with Python's JSON parser.
    if file_name != "travel_times.json":
        with open(file_path, encoding="utf-8") as file:
            data = json.load(file)

        if route_id not in data:
            raise ValueError(f"Route not found in {file_name}: {route_id}")

        return data[route_id]

    # The travel-time file is too large to load all at once.
    with open(file_path, "rb") as file:
        route = next(ijson.items(file, route_id), None)

    if route is None:
        raise ValueError(f"Route not found in {file_name}: {route_id}")

    return route


def _load_packages(folder):
    key = str(folder.resolve())
    if key not in _package_cache:
        file_path = folder / "package_data.json"
        if not file_path.is_file():
            raise FileNotFoundError(f"Required dataset file not found: {file_path}")
        with open(file_path, encoding="utf-8") as file:
            _package_cache[key] = json.load(file)
    return _package_cache[key]


def load_route(route_id, data_dir=None, load_packages=True):
    folder = get_data_dir(data_dir)

    # Load route details, stop order and travel times.
    route = read_route("route_data.json", route_id, folder)
    sequence = read_route("actual_sequences.json", route_id, folder)["actual"]
    travel_times = read_route("travel_times.json", route_id, folder)

    packages = {}
    if load_packages:
        packages_data = _load_packages(folder)
        if route_id not in packages_data:
            raise ValueError(f"Route not found in package data: {route_id}")
        packages = packages_data[route_id]

    return {
        "route_id": route_id,
        "route": route,
        "sequence": sequence,
        "packages": packages,
        "travel_times": travel_times,
    }