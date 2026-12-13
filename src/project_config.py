"""Shared paths and route selection for every script in src/.

Nothing in the project hardcodes a RouteID any more. A script learns which
route to use from (in this order):
    1. its --route / --route-id command-line option,
    2. the ROUTE_ID environment variable (EASY_MODEL_ROUTE_ID also works),
    3. otherwise it stops with a clear message.

A route can be given as a full RouteID, a catalogue key such as R0001, or a
row number from outputs/route_id_mapping.csv (see route_catalog.py).
"""

import argparse
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
CONFIG_DIR = BASE_DIR / "config"
OUTPUT_DIR = BASE_DIR / "outputs"
FLEET_FILE = CONFIG_DIR / "fleet.json"
FUEL_FILE = CONFIG_DIR / "fuel_prices.json"

ROUTE_ENV_VARS = ("ROUTE_ID", "EASY_MODEL_ROUTE_ID")


def route_tag(route_id):
    """Short, filename-safe tag, e.g. RouteID_15baae2d-... -> 15baae2d."""
    return str(route_id).replace("RouteID_", "")[:8]


def route_output(prefix, route_id, suffix):
    """outputs/<prefix>_<tag><suffix>; keeps runs for different routes apart."""
    return OUTPUT_DIR / f"{prefix}_{route_tag(route_id)}{suffix}"


def resolve_route_selector(selector):
    selector = str(selector).strip()
    if selector.startswith("RouteID_"):
        return selector
    from route_catalog import resolve_route_key
    return resolve_route_key(selector)


def add_route_argument(parser):
    parser.add_argument(
        "--route", "--route-id", dest="route", default=None,
        help="Full RouteID, catalogue key (R0001) or row number "
             "(or set the ROUTE_ID environment variable).",
    )
    parser.add_argument(
        "--data-dir", default=None,
        help="Dataset folder (or set ALMRRC_DATA_DIR).",
    )
    return parser


def get_route_id(selector=None, argv=None):
    """Return the full RouteID chosen by the user (see module docstring)."""
    if selector is None:
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--route", "--route-id", dest="route")
        parser.add_argument("--data-dir", dest="data_dir")
        known, _ = parser.parse_known_args(argv)
        selector = known.route
        if known.data_dir:
            os.environ.setdefault("ALMRRC_DATA_DIR", known.data_dir)
    if not selector:
        for name in ROUTE_ENV_VARS:
            if os.environ.get(name):
                selector = os.environ[name]
                break
    if not selector:
        raise SystemExit(
            "No route selected. Use --route <RouteID | R0001 | row number> "
            "or set the ROUTE_ID environment variable.\n"
            "List available routes with: python src/route_catalog.py"
        )
    return resolve_route_selector(selector)


def use_data_dir(data_dir):
    """Make --data-dir visible to every module that calls data_loader."""
    if data_dir:
        os.environ["ALMRRC_DATA_DIR"] = str(data_dir)
