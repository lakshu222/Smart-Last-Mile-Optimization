
from data_loader import load_route
from project_config import add_route_argument, get_route_id, use_data_dir
from datetime import datetime
import argparse
import math


def is_missing(value):
    return value is None or (
        isinstance(value, float) and math.isnan(value)
    )


def prepare_route(route_id, data_dir=None):
    data = load_route(route_id, data_dir=data_dir)
    result = {}

    for stop_id, stop in data["route"]["stops"].items():
        packages = data["packages"].get(stop_id, {})

        service_time = 0
        starts = []
        ends = []

        for p in packages.values():
            # Add the service time of each package.
            service = p.get("planned_service_time_seconds")
            if not is_missing(service):
                service_time += float(service)

            # Collect complete package time windows.
            tw = p.get("time_window", {})
            start = tw.get("start_time_utc")
            end = tw.get("end_time_utc")

            if not is_missing(start) and not is_missing(end):
                starts.append(datetime.strptime(start, "%Y-%m-%d %H:%M:%S"))
                ends.append(datetime.strptime(end, "%Y-%m-%d %H:%M:%S"))

        # Find the common time window for the stop.
        if starts:
            earliest = max(starts)
            latest = min(ends)

            if earliest <= latest:
                window = (earliest, latest)
            else:
                window = "CONFLICT"
        else:
            window = None

        result[stop_id] = {
            "zone": stop.get("zone_id"),
            "service_time": service_time,
            "time_window": window,
            "package_count": len(packages)
        }

    return result


if __name__ == "__main__":
    parser = add_route_argument(argparse.ArgumentParser(
        description="Print prepared hard-model stop data for one route."))
    args = parser.parse_args()
    use_data_dir(args.data_dir)
    stops = prepare_route(get_route_id(args.route))

    print("--- Prepared Hard Model Data ---")

    for stop_id, info in stops.items():
        if info["time_window"] is not None:
            print(
                stop_id,
                "| Service:", round(info["service_time"], 1),
                "| Window:", info["time_window"],
                "| Zone:", info["zone"]
            )

    print("\nTotal stops:", len(stops))
