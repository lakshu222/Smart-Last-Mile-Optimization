"""Build a stable, human-friendly mapping for every RouteID in route_data.json.

Run from the project root:
    python src/route_catalog.py

It writes outputs/route_id_mapping.csv with aliases R0001, R0002, ...
"""

import argparse
import csv
import json
import math
from pathlib import Path

from data_loader import get_data_dir

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_CSV = OUTPUT_DIR / "route_id_mapping.csv"


def _data_dir_exists():
    try:
        get_data_dir()
        return True
    except FileNotFoundError:
        return False


def find_route_data_file():
    candidates = [
        get_data_dir() / "route_data.json" if _data_dir_exists() else Path("route_data.json.missing"),
        BASE_DIR / "data" / "raw" / "almrrc2021-data-training" / "model_build_inputs" / "route_data.json",
        BASE_DIR / "data" / "almrrc2021-data-training" / "model_build_inputs" / "route_data.json",
        BASE_DIR / "data" / "route_data.json",
    ]
    for path in candidates:
        if path.is_file():
            return path

    # Fallback for projects where the raw dataset folder has a different name.
    data_dir = BASE_DIR / "data"
    if data_dir.is_dir():
        matches = list(data_dir.glob("**/route_data.json"))
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise FileNotFoundError(
                "Found multiple route_data.json files. Keep the intended dataset at "
                "data/raw/almrrc2021-data-training/model_build_inputs/route_data.json "
                "or edit ROUTE_DATA_FILE candidates in route_catalog.py."
            )

    raise FileNotFoundError(
        "Could not find route_data.json. Expected it at:\n" +
        "\n".join(str(p) for p in candidates) +
        "\nCheck that the original ALMRRC dataset is present in the project."
    )


def is_missing(value):
    if value is None:
        return True
    text = str(value).strip().lower()
    return text in {"", "nan", "none", "null", "<na>"}


def extract_route_records(raw):
    # The ALMRRC route_data file is normally a dictionary keyed by RouteID.
    if isinstance(raw, dict) and isinstance(raw.get("routes"), dict):
        raw = raw["routes"]
    if not isinstance(raw, dict):
        raise TypeError(
            "route_data.json must contain a dictionary keyed by RouteID. "
            f"Found {type(raw).__name__}."
        )

    records = []
    for route_id, route in raw.items():
        if not str(route_id).startswith("RouteID_") or not isinstance(route, dict):
            continue

        stops = route.get("stops", {})
        if not isinstance(stops, dict):
            stops = {}

        station_ids = [
            stop_id for stop_id, stop in stops.items()
            if isinstance(stop, dict) and str(stop.get("type", "")).lower() == "station"
        ]
        dropoffs = [
            (stop_id, stop) for stop_id, stop in stops.items()
            if isinstance(stop, dict) and str(stop.get("type", "")).lower() == "dropoff"
        ]
        missing_zones = sum(1 for _, stop in dropoffs if is_missing(stop.get("zone_id")))

        records.append({
            "route_id": str(route_id),
            "station_id": station_ids[0] if len(station_ids) == 1 else ";".join(station_ids),
            "station_count": len(station_ids),
            "station_code": route.get("station_code", ""),
            "date": route.get("date_YYYY_MM_DD", ""),
            "departure_time_utc": route.get("departure_time_utc", ""),
            "route_score": route.get("route_score", ""),
            "executor_capacity_cm3": route.get("executor_capacity_cm3", ""),
            "total_stops_including_station": len(stops),
            "delivery_stops": len(dropoffs),
            "missing_delivery_zones": missing_zones,
        })

    records.sort(key=lambda row: row["route_id"])
    for index, record in enumerate(records, start=1):
        record["route_key"] = f"R{index:04d}"
    return records


def build_route_catalog():
    route_file = find_route_data_file()
    print(f"Reading route metadata from: {route_file}")
    with route_file.open("r", encoding="utf-8") as file:
        raw = json.load(file)

    records = extract_route_records(raw)
    if not records:
        raise ValueError(
            "No RouteID_* entries found in route_data.json. "
            "Check that the correct route_data.json was selected."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "route_key", "route_id", "station_id", "station_count", "station_code",
        "date", "departure_time_utc", "route_score", "executor_capacity_cm3",
        "total_stops_including_station", "delivery_stops", "missing_delivery_zones",
    ]
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"Found {len(records):,} RouteIDs.")
    print(f"Mapping saved to: {OUTPUT_CSV}")
    print("\nFirst 15 mappings:")
    print(f"{'KEY':<8} {'DATE':<12} {'STATION':<10} {'STOPS':>6} {'MISSING ZONES':>14}  ROUTE ID")
    print("-" * 112)
    for row in records[:15]:
        print(
            f"{row['route_key']:<8} {str(row['date']):<12} "
            f"{str(row['station_code'] or row['station_id']):<10} "
            f"{row['delivery_stops']:>6} {row['missing_delivery_zones']:>14}  {row['route_id']}"
        )
    if len(records) > 15:
        print(f"... {len(records) - 15:,} more rows are in the CSV.")
    return records


def load_catalog_csv():
    """Reuse an existing mapping CSV so a lookup does not rescan route_data.json."""
    if not OUTPUT_CSV.is_file():
        return None
    with OUTPUT_CSV.open("r", newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    return rows or None


def resolve_route_key(route_key):
    key = str(route_key).strip()
    if key.startswith("RouteID_"):
        return key

    records = load_catalog_csv() or build_route_catalog()
    aliases = {row["route_key"].lower(): row["route_id"] for row in records}
    aliases.update({str(i + 1): row["route_id"] for i, row in enumerate(records)})

    result = aliases.get(key.lower())
    if result is None:
        raise ValueError(
            f"Unknown route selector {key!r}. Use a key like R0001, a row number, "
            "or the full RouteID. Run 'python src/route_catalog.py' to list them."
        )
    return result


def main():
    parser = argparse.ArgumentParser(description="List and map all dataset RouteIDs.")
    parser.add_argument("--search", help="Show only RouteIDs containing this text")
    args = parser.parse_args()

    records = build_route_catalog()
    if args.search:
        query = args.search.lower()
        matches = [r for r in records if query in r["route_id"].lower() or query in str(r["station_code"]).lower()]
        print(f"\nMatches: {len(matches)}")
        for row in matches:
            print(f"{row['route_key']}  {row['route_id']}  station={row['station_code']}  date={row['date']}  stops={row['delivery_stops']}")


if __name__ == "__main__":
    main()
