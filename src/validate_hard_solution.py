
import argparse
import csv
from collections import defaultdict, Counter
from pathlib import Path
from datetime import datetime

from data_loader import load_route
from prepare_hard_data import prepare_route
from project_config import add_route_argument, get_route_id, route_output, use_data_dir

TOLERANCE = 0.2


def main(route_id, csv_file=None, data_dir=None):
    ROUTE_ID = route_id
    CSV_FILE = Path(csv_file) if csv_file else route_output("hard_model_route", route_id, ".csv")
    if not CSV_FILE.is_file():
        raise FileNotFoundError(
            f"Hard route CSV not found: {CSV_FILE}\n"
            "Run hard_model.py for this route first, or pass --csv."
        )

    data = load_route(ROUTE_ID, data_dir=data_dir)
    route = data["route"]

    matrix = data["travel_times"]
    stops = route["stops"]

    depot = next(
        stop_id
        for stop_id, stop in stops.items()
        if str(stop.get("type", "")).lower() == "station"
    )

    departure = datetime.strptime(
        f"{route['date_YYYY_MM_DD']} "
        f"{route['departure_time_utc']}",
        "%Y-%m-%d %H:%M:%S"
    )

    prepared = prepare_route(ROUTE_ID, data_dir=data_dir)
    prepared_stops = prepared.get("stops", prepared)

    delivery_stops = {
        stop_id
        for stop_id, stop in stops.items()
        if str(stop.get("type", "")).lower() == "dropoff"
    }

    with open(CSV_FILE, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    vehicle_routes = defaultdict(list)

    for row in rows:
        vehicle_routes[row["vehicle_id"]].append(row)

    errors = []
    all_visited = []

    print("\n--- Hard Model Solution Validation ---")
    print("Station:", depot)
    print("Departure:", departure)
    print("Total CSV delivery records:", len(rows))

    for vehicle_id, vehicle_rows in vehicle_routes.items():

        vehicle_rows.sort(
            key=lambda row: int(row["sequence"])
        )

        previous_stop = depot
        previous_start = 0.0
        previous_service = 0.0

        print(f"\n--- Vehicle {vehicle_id} ---")

        for index, row in enumerate(vehicle_rows):

            stop_id = row["stop_id"]

            start = float(row["service_start_seconds"])
            service = float(row["service_time_seconds"])
            recorded_travel = float(
                row["travel_from_previous_seconds"]
            )

            actual_travel = float(
                matrix[previous_stop][stop_id]
            )

            all_visited.append(stop_id)

            if abs(recorded_travel - actual_travel) > TOLERANCE:
                errors.append(
                    f"{vehicle_id}: incorrect travel time "
                    f"{previous_stop} -> {stop_id}"
                )

            minimum_start = (
                actual_travel
                if index == 0
                else previous_start + previous_service + actual_travel
            )

            if start < minimum_start - TOLERANCE:
                errors.append(
                    f"{vehicle_id}: timing violation at {stop_id}. "
                    f"Start={start:.1f}, earliest possible="
                    f"{minimum_start:.1f} seconds"
                )

            if start < -TOLERANCE:
                errors.append(
                    f"{vehicle_id}: delivery before departure at "
                    f"{stop_id}"
                )

            if start > 86400:
                errors.append(
                    f"{vehicle_id}: delivery exceeds 24-hour horizon "
                    f"at {stop_id}"
                )

            # Verify the time-window constraints.
            window = prepared_stops[stop_id].get("time_window")

            if window is not None and window != "CONFLICT":

                window_start, window_end = window

                earliest = (
                    window_start - departure
                ).total_seconds()

                latest = (
                    window_end - departure
                ).total_seconds()

                if start < earliest - TOLERANCE:
                    errors.append(
                        f"{vehicle_id}: early service at {stop_id}"
                    )

                expected_lateness = max(0, start - latest)

                recorded_lateness = float(
                    row["lateness_seconds"]
                )

                if abs(
                    expected_lateness - recorded_lateness
                ) > TOLERANCE:
                    errors.append(
                        f"{vehicle_id}: incorrect lateness at {stop_id}"
                    )

            previous_stop = stop_id
            previous_start = start
            previous_service = service

        # Verify return to the station.
        if vehicle_rows:

            return_travel = float(
                matrix[previous_stop][depot]
            )

            return_time = (
                previous_start
                + previous_service
                + return_travel
            )

            print(
                "Return time after departure:",
                round(return_time, 1),
                "seconds"
            )

            if return_time > 86400:
                errors.append(
                    f"{vehicle_id}: return exceeds 24-hour horizon"
                )

        print("Stops checked:", len(vehicle_rows))

    # Verify that every delivery stop is served exactly once.
    counts = Counter(all_visited)

    missing = delivery_stops - set(counts)
    duplicates = {
        stop for stop, count in counts.items()
        if count > 1
    }

    unexpected = set(counts) - delivery_stops

    print("\n--- Coverage Validation ---")
    print("Expected delivery stops:", len(delivery_stops))
    print("Actually visited:", len(all_visited))
    print("Missing stops:", sorted(missing))
    print("Duplicate stops:", sorted(duplicates))
    print("Unexpected stops:", sorted(unexpected))

    if missing or duplicates or unexpected:
        errors.append("Delivery-stop coverage verification failed.")

    # Strict capacity check: no vehicle may carry more than its capacity.
    import hard_model as hm

    fleet, _ = hm.load_configuration()
    capacity_by_vehicle = {
        vehicle["id"]: float(vehicle["capacity_cm3"]) for vehicle in fleet
    }
    demand, _ = hm.calculate_stop_demands(data["packages"], sorted(delivery_stops))

    print("\n--- Capacity Validation (strict) ---")
    for vehicle_id, vehicle_rows in vehicle_routes.items():
        load = sum(demand.get(row["stop_id"], 0) for row in vehicle_rows)
        capacity = capacity_by_vehicle.get(vehicle_id)
        if capacity is None:
            errors.append(f"{vehicle_id}: not found in fleet configuration")
            continue
        print(f"{vehicle_id}: load {load:,.0f} / capacity {capacity:,.0f} cm3")
        if load > capacity + 1e-6:
            errors.append(
                f"{vehicle_id}: capacity exceeded "
                f"({load:,.0f} > {capacity:,.0f} cm3)"
            )

    print("\n--- FINAL VALIDATION ---")

    if errors:
        print("RESULT: FAILED")
        print("Number of issues:", len(errors))

        for error in errors[:30]:
            print("-", error)
        raise SystemExit(1)

    else:
        print("RESULT: PASSED")
        print("All delivery stops visited exactly once.")
        print("All vehicle schedules are temporally valid.")
        print("All vehicles return to the station.")


if __name__ == "__main__":
    parser = add_route_argument(argparse.ArgumentParser(description="Independently validate a hard-model route CSV."))
    parser.add_argument("--csv", default=None,
                        help="Route CSV to validate (default: outputs/hard_model_route_<tag>.csv).")
    args = parser.parse_args()
    use_data_dir(args.data_dir)
    main(get_route_id(args.route), args.csv, args.data_dir)
