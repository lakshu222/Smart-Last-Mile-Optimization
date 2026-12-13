"""Recompute an earliest-feasible schedule for the already-selected two routes.

This script does NOT rerun or change the vehicle assignment and route order.
It removes arbitrary waiting left by an unfinished CP-SAT schedule tie-break.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from data_loader import load_route
from prepare_hard_data import prepare_route
from project_config import add_route_argument, get_route_id, route_output, use_data_dir

TIME_HORIZON_SECONDS = 24 * 60 * 60
TOLERANCE = 0.2


def main(route_id, vehicle_count=2, input_csv=None, data_dir=None):
    ROUTE_ID = route_id
    prefix = f"hard_model_{vehicle_count}_vehicle"
    INPUT_CSV = input_csv or route_output(f"{prefix}_final_route", route_id, ".csv")
    OUTPUT_CSV = route_output(f"{prefix}_rescheduled_route", route_id, ".csv")
    SUMMARY_JSON = route_output(f"{prefix}_final_summary", route_id, ".json")
    OUTPUT_SUMMARY_JSON = route_output(f"{prefix}_rescheduled_summary", route_id, ".json")

    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Input route CSV not found: {INPUT_CSV}")

    data = load_route(ROUTE_ID, data_dir=data_dir)
    route_data = data["route"]
    stops = route_data["stops"]
    matrix = data["travel_times"]

    depot_ids = [
        stop_id for stop_id, info in stops.items()
        if info.get("type", "").lower() == "station"
    ]
    if len(depot_ids) != 1:
        raise ValueError(f"Expected one station, found {len(depot_ids)}")
    depot = depot_ids[0]

    departure = datetime.strptime(
        f"{route_data['date_YYYY_MM_DD']} {route_data['departure_time_utc']}",
        "%Y-%m-%d %H:%M:%S",
    )

    prepared = prepare_route(ROUTE_ID, data_dir=data_dir)
    prepared_stops = prepared.get("stops", prepared)

    with open(INPUT_CSV, "r", newline="", encoding="utf-8") as file:
        original_rows = list(csv.DictReader(file))

    routes = defaultdict(list)
    for row in original_rows:
        routes[row["vehicle_id"]].append(row)

    for vehicle_id in routes:
        routes[vehicle_id].sort(key=lambda row: int(row["sequence"]))
        expected_sequences = list(range(1, len(routes[vehicle_id]) + 1))
        actual_sequences = [int(row["sequence"]) for row in routes[vehicle_id]]
        if actual_sequences != expected_sequences:
            raise ValueError(f"Non-contiguous sequence numbers for {vehicle_id}")

    all_stops = [row["stop_id"] for row in original_rows]
    counts = Counter(all_stops)
    expected_stops = {
        stop_id for stop_id, info in stops.items()
        if info.get("type", "").lower() == "dropoff"
    }
    missing = expected_stops - set(counts)
    duplicate = {stop_id for stop_id, count in counts.items() if count != 1}
    unexpected = set(counts) - expected_stops
    if missing or duplicate or unexpected:
        raise ValueError(
            f"Route coverage invalid. Missing={sorted(missing)}, "
            f"duplicate={sorted(duplicate)}, unexpected={sorted(unexpected)}"
        )

    rescheduled_rows = []
    vehicle_summaries = []
    total_waiting = 0.0
    total_lateness = 0.0
    total_travel = 0.0

    print("Route:", ROUTE_ID)
    print("Station:", depot)
    print("Departure UTC:", departure)
    print("Preserving existing vehicle assignments and stop order.")
    print("Scheduling rule: earliest feasible start at every stop.\n")

    for vehicle_id, vehicle_rows in routes.items():
        previous_stop = depot
        previous_completion = 0.0
        route_distance = 0.0
        route_travel = 0.0
        route_waiting = 0.0
        route_lateness = 0.0
        updated_vehicle_rows = []

        for row in vehicle_rows:
            stop_id = row["stop_id"]
            stop_info = prepared_stops[stop_id]

            travel_seconds = float(matrix[previous_stop][stop_id])
            service_seconds = float(stop_info.get("service_time", 0) or 0)
            arrival_seconds = previous_completion + travel_seconds

            window = stop_info.get("time_window")
            earliest_seconds = 0.0
            latest_seconds = None

            if window is not None and window != "CONFLICT":
                window_start, window_end = window
                # Offsets from departure; a window may start before departure
                # or on another calendar date, so no same-date assumption.
                earliest_seconds = max(
                    0.0, (window_start - departure).total_seconds()
                )
                latest_seconds = (window_end - departure).total_seconds()

            service_start = max(arrival_seconds, earliest_seconds)
            waiting_seconds = service_start - arrival_seconds
            lateness_seconds = (
                max(0.0, service_start - latest_seconds)
                if latest_seconds is not None else 0.0
            )
            service_end = service_start + service_seconds
            service_start_datetime = departure + timedelta(seconds=service_start)

            if service_start > TIME_HORIZON_SECONDS + TOLERANCE:
                raise RuntimeError(f"Service start exceeds horizon at {stop_id}")

            updated = dict(row)
            updated.update({
                "arrival_seconds": round(arrival_seconds, 1),
                "service_start_seconds": round(service_start, 1),
                "service_start_utc": service_start_datetime.isoformat() + " UTC",
                "waiting_seconds": round(waiting_seconds, 1),
                "lateness_seconds": round(lateness_seconds, 1),
                "travel_from_previous_seconds": round(travel_seconds, 1),
                "service_time_seconds": round(service_seconds, 1),
            })
            updated_vehicle_rows.append(updated)

            route_travel += travel_seconds
            route_waiting += waiting_seconds
            route_lateness += lateness_seconds
            route_distance += float(
                row.get("distance_from_previous_km")
                or row.get("distance_from_previous_km_estimate")
                or 0
            )
            previous_completion = service_end
            previous_stop = stop_id

        return_seconds = previous_completion + float(matrix[previous_stop][depot])
        route_travel += float(matrix[previous_stop][depot])

        if return_seconds > TIME_HORIZON_SECONDS + TOLERANCE:
            raise RuntimeError(
                f"{vehicle_id} return exceeds 24-hour horizon: {return_seconds:.1f} sec"
            )

        return_datetime = departure + timedelta(seconds=return_seconds)
        total_waiting += route_waiting
        total_lateness += route_lateness
        total_travel += route_travel
        rescheduled_rows.extend(updated_vehicle_rows)

        print(f"--- {vehicle_id} ---")
        print("Stops:", len(vehicle_rows))
        print("Travel time including return:", round(route_travel, 1), "sec")
        print("Required time-window waiting:", round(route_waiting, 1), "sec")
        print("Time-window lateness:", round(route_lateness, 1), "sec")
        print("Return UTC:", return_datetime.isoformat())
        print()

        vehicle_summaries.append({
            "vehicle_id": vehicle_id,
            "stops": len(vehicle_rows),
            "travel_time_seconds_including_return": round(route_travel, 1),
            "required_time_window_waiting_seconds": round(route_waiting, 1),
            "time_window_lateness_seconds": round(route_lateness, 1),
            "return_time_utc": return_datetime.isoformat() + " UTC",
        })

    # Final verification of every consecutive timing transition.
    for vehicle_id, vehicle_rows in routes.items():
        updated_by_seq = {
            int(row["sequence"]): row
            for row in rescheduled_rows
            if row["vehicle_id"] == vehicle_id
        }
        previous_stop = depot
        previous_completion = 0.0
        for sequence in range(1, len(vehicle_rows) + 1):
            row = updated_by_seq[sequence]
            stop_id = row["stop_id"]
            expected_arrival = previous_completion + float(matrix[previous_stop][stop_id])
            actual_start = float(row["service_start_seconds"])
            if actual_start + TOLERANCE < expected_arrival:
                raise RuntimeError(f"Temporal validation failed at {vehicle_id}/{stop_id}")
            previous_completion = actual_start + float(row["service_time_seconds"])
            previous_stop = stop_id

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rescheduled_rows[0].keys())
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rescheduled_rows)

    summary = {
        "route_id": ROUTE_ID,
        "station": depot,
        "departure_utc": departure.isoformat() + " UTC",
        "active_vehicles": len(routes),
        "total_delivery_stops": len(rescheduled_rows),
        "scheduling_method": "Deterministic earliest-feasible schedule for existing fixed routes",
        "total_travel_time_seconds_including_returns": round(total_travel, 1),
        "total_required_time_window_waiting_seconds": round(total_waiting, 1),
        "total_time_window_lateness_seconds": round(total_lateness, 1),
        "all_stops_visited_exactly_once": True,
        "all_vehicles_return_within_24_hours": True,
        "vehicle_exchange_between_routes": False,
        "vehicles": vehicle_summaries,
        "source_route_csv": str(INPUT_CSV),
        "output_route_csv": str(OUTPUT_CSV),
    }

    if SUMMARY_JSON.exists():
        with open(SUMMARY_JSON, "r", encoding="utf-8") as file:
            previous_summary = json.load(file)
        summary["previous_model_route_quality_score"] = previous_summary.get(
            "route_quality_score"
        )
        summary["previous_model_primary_solver_status"] = previous_summary.get(
            "primary_solver_status"
        )
        summary["note"] = (
            "Route order and vehicle assignment are unchanged. The original "
            "summary score is retained as a reference; verify that its recorded "
            "lateness matches the recomputed earliest-feasible schedule."
        )

    with open(OUTPUT_SUMMARY_JSON, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("--- RESCHEDULING VALIDATION ---")
    print("Stops visited exactly once: PASS")
    print("No service starts before arrival/window opening: PASS")
    print("All vehicles return within 24 hours: PASS")
    print("Total travel time including returns:", round(total_travel, 1), "sec")
    print("Total required waiting:", round(total_waiting, 1), "sec")
    print("Total time-window lateness:", round(total_lateness, 1), "sec")
    print("\nRescheduled route CSV:", OUTPUT_CSV)
    print("Rescheduled summary JSON:", OUTPUT_SUMMARY_JSON)


if __name__ == "__main__":
    parser = add_route_argument(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--vehicles", type=int, default=2,
                        help="Fleet size used by finalize_two_vehicle.py (default 2).")
    parser.add_argument("--input-csv", type=Path, default=None,
                        help="Route CSV to reschedule (default: finalized route CSV).")
    args = parser.parse_args()
    use_data_dir(args.data_dir)
    main(get_route_id(args.route), args.vehicles, args.input_csv, args.data_dir)
