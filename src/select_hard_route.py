
import json
import math
from pathlib import Path

# Locate dataset and fleet configuration.
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "almrrc2021-data-training" / "model_build_inputs"

with open(ROOT / "config" / "fleet.json", encoding="utf-8") as f:
    fleet = json.load(f)["vehicles"]

capacities = [v["capacity_cm3"] for v in fleet]
largest = max(capacities)
total_capacity = sum(capacities)

# Load route and package data.
with open(DATA / "route_data.json", encoding="utf-8") as f:
    routes = json.load(f)

print("Loading package data...")

with open(DATA / "package_data.json", encoding="utf-8") as f:
    packages = json.load(f)

candidates = []

for route_id, stops in packages.items():
    package_volumes = {}
    valid = True

    # Count every physical package only once.
    for stop_packages in stops.values():
        for package_id, p in stop_packages.items():
            try:
                dims = p["dimensions"]
                d = float(dims["depth_cm"])
                h = float(dims["height_cm"])
                w = float(dims["width_cm"])

                if any(not math.isfinite(x) or x <= 0 for x in (d, h, w)):
                    valid = False
                    break

                volume = d * h * w

                if package_id in package_volumes:
                    if not math.isclose(package_volumes[package_id], volume, abs_tol=0.01):
                        valid = False
                        break
                else:
                    package_volumes[package_id] = volume

            except (KeyError, TypeError, ValueError):
                valid = False
                break

        if not valid:
            break

    if not valid:
        continue

    total_volume = sum(package_volumes.values())

    # Select routes that require at least two vehicles.
    if largest < total_volume <= total_capacity:
        dropoffs = sum(
            s.get("type") == "Dropoff"
            for s in routes[route_id]["stops"].values()
        )

        candidates.append((
            dropoffs,
            route_id,
            len(package_volumes),
            total_volume
        ))

# Show the smallest suitable routes first.
candidates.sort()

print("\nSuitable routes:", len(candidates))
print("\nSmallest candidates:")

for dropoffs, route_id, count, volume in candidates[:10]:
    print(
        "Stops:", dropoffs,
        "| Packages:", count,
        "| Volume:", round(volume, 1),
        "| Route:", route_id
    )
