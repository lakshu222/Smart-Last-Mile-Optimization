import argparse
import csv
import json
import math
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from data_loader import load_route
from prepare_hard_data import prepare_route
from easymodel import solve_route

from project_config import (
    FLEET_FILE, FUEL_FILE, add_route_argument, get_route_id, route_output,
    use_data_dir,
)

EARTH_RADIUS_KM = 6371.0
FUEL_KM_TO_MILES = 0.621371


def haversine_km(a, b):
    lat1 = math.radians(float(a["lat"]))
    lon1 = math.radians(float(a["lng"]))
    lat2 = math.radians(float(b["lat"]))
    lon2 = math.radians(float(b["lng"]))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    value = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    )
    value = min(1.0, max(0.0, value))
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(value))


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def to_customer_route(route, depot):
    route = list(route)
    if route and route[0] == depot:
        route = route[1:]
    if route and route[-1] == depot:
        route = route[:-1]
    if depot in route:
        raise ValueError("Depot appears inside the customer sequence.")
    return route


def _zone_missing(value):
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return str(value).strip().lower() in {"", "nan", "none", "null", "<na>"}


def evaluate_route(
    vehicle_id,
    stop_sequence,
    depot,
    stops,
    travel_matrix,
    prepared_stops,
    departure,
    mpg,
    fuel_price,
):
    previous_stop = depot
    previous_completion = 0.0
    travel_seconds = 0.0
    distance_km = 0.0
    waiting_seconds = 0.0
    lateness_seconds = 0.0
    zone_switches = 0
    service_seconds_total = 0.0
    details = []

    previous_customer = None

    for sequence, stop_id in enumerate(stop_sequence, start=1):
        if stop_id not in stops:
            raise ValueError(f"Unknown stop ID in route: {stop_id}")
        if stop_id == depot:
            raise ValueError("Depot must not occur in customer sequence.")

        travel = float(travel_matrix[previous_stop][stop_id])
        distance = haversine_km(stops[previous_stop], stops[stop_id])
        arrival = previous_completion + travel
        info = prepared_stops[stop_id]
        service = float(info.get("service_time", 0) or 0)
        window = info.get("time_window")

        earliest = 0.0
        latest = None
        if window is not None and window != "CONFLICT":
            window_start, window_end = window
            # Offsets from departure; no same-calendar-date assumption.
            earliest = max(0.0, (window_start - departure).total_seconds())
            latest = (window_end - departure).total_seconds()

        service_start = max(arrival, earliest)
        waiting = service_start - arrival
        late = max(0.0, service_start - latest) if latest is not None else 0.0
        completion = service_start + service

        if previous_customer is not None:
            # Same rule as the hard model: count a switch only when both
            # zones are known; missing zones are never treated as a real zone.
            previous_zone = prepared_stops[previous_customer].get("zone")
            current_zone = info.get("zone")
            if (
                not _zone_missing(previous_zone)
                and not _zone_missing(current_zone)
                and str(previous_zone) != str(current_zone)
            ):
                zone_switches += 1

        service_datetime = departure + timedelta(seconds=service_start)
        details.append({
            "sequence": sequence,
            "stop_id": stop_id,
            "arrival_seconds": round(arrival, 1),
            "service_start_seconds": round(service_start, 1),
            "service_start_utc": service_datetime.isoformat() + " UTC",
            "waiting_seconds": round(waiting, 1),
            "lateness_seconds": round(late, 1),
            "travel_from_previous_seconds": round(travel, 1),
            "distance_from_previous_km": round(distance, 4),
            "service_time_seconds": round(service, 1),
        })

        travel_seconds += travel
        distance_km += distance
        waiting_seconds += waiting
        lateness_seconds += late
        service_seconds_total += service
        previous_completion = completion
        previous_stop = stop_id
        previous_customer = stop_id

    return_travel = float(travel_matrix[previous_stop][depot])
    return_distance = haversine_km(stops[previous_stop], stops[depot])
    travel_seconds += return_travel
    distance_km += return_distance

    fuel_cost = distance_km * FUEL_KM_TO_MILES / mpg * fuel_price
    return_seconds = previous_completion + return_travel

    return {
        "vehicle_id": vehicle_id,
        "stop_count": len(stop_sequence),
        "travel_time_seconds_including_return": round(travel_seconds, 1),
        "distance_km_haversine_estimate": round(distance_km, 4),
        "service_time_seconds": round(service_seconds_total, 1),
        "required_waiting_seconds": round(waiting_seconds, 1),
        "time_window_lateness_seconds": round(lateness_seconds, 1),
        "zone_switches_customer_to_customer": zone_switches,
        "fuel_cost_usd_estimate": round(fuel_cost, 6),
        "return_seconds_after_departure": round(return_seconds, 1),
        "return_utc": (departure + timedelta(seconds=return_seconds)).isoformat() + " UTC",
        "stops": list(stop_sequence),
        "stop_details": details,
    }


def default_hard_route_file(route_id, vehicle_count):
    """Prefer the rescheduled fixed-fleet route, then the plain hard-model route."""
    candidates = [
        route_output(f"hard_model_{vehicle_count}_vehicle_rescheduled_route", route_id, ".csv"),
        route_output(f"hard_model_{vehicle_count}_vehicle_final_route", route_id, ".csv"),
        route_output("hard_model_route", route_id, ".csv"),
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def main(route_id, hard_route_file=None, data_dir=None, vehicle_count=2):
    ROUTE_ID = route_id
    HARD_ROUTE_FILE = Path(hard_route_file) if hard_route_file else default_hard_route_file(route_id, vehicle_count)
    OUTPUT_JSON = route_output("easy_vs_hard_comparison", route_id, ".json")
    OUTPUT_CSV = route_output("easy_vs_hard_comparison", route_id, ".csv")

    if not HARD_ROUTE_FILE.exists():
        raise FileNotFoundError(
            f"Hard route CSV not found: {HARD_ROUTE_FILE}\n"
            "Run hard_model.py (or finalize_two_vehicle.py + "
            "reschedule_two_vehicle_routes.py) for this route first, "
            "or pass --hard-route-file."
        )

    data = load_route(ROUTE_ID, data_dir=data_dir)
    route_meta = data["route"]
    stops = route_meta["stops"]
    travel_matrix = data["travel_times"]

    depot_candidates = [
        sid for sid, info in stops.items()
        if info.get("type", "").lower() == "station"
    ]
    if len(depot_candidates) != 1:
        raise ValueError(f"Expected one station, found {len(depot_candidates)}")
    depot = depot_candidates[0]

    departure = datetime.strptime(
        f"{route_meta['date_YYYY_MM_DD']} {route_meta['departure_time_utc']}",
        "%Y-%m-%d %H:%M:%S",
    )

    prepared = prepare_route(ROUTE_ID, data_dir=data_dir)
    prepared_stops = prepared.get("stops", prepared)

    fleet = load_json(FLEET_FILE)["vehicles"]
    fuel_config = load_json(FUEL_FILE)
    fuel_price = float(fuel_config["price_usd_per_gallon"])
    fleet_by_id = {v["id"]: v for v in fleet}

    print("Running Easy Model on the selected instance...")
    easy_result = solve_route(ROUTE_ID, data_dir=data_dir)
    if easy_result is None:
        raise RuntimeError("Easy Model did not return a route.")

    easy_stops = to_customer_route(easy_result["route"], depot)

    with open(HARD_ROUTE_FILE, "r", newline="", encoding="utf-8") as f:
        hard_rows = list(csv.DictReader(f))

    hard_routes = defaultdict(list)
    for row in hard_rows:
        hard_routes[row["vehicle_id"]].append(row)
    for vehicle_id in hard_routes:
        hard_routes[vehicle_id].sort(key=lambda row: int(row["sequence"]))

    easy_visited = set(easy_stops)
    hard_visited = [row["stop_id"] for row in hard_rows]
    expected = {
        sid for sid, info in stops.items()
        if info.get("type", "").lower() == "dropoff"
    }
    if easy_visited != expected or len(easy_stops) != len(expected):
        raise ValueError("Easy route does not cover every delivery stop exactly once.")
    if set(hard_visited) != expected or len(hard_visited) != len(expected):
        raise ValueError("Hard routes do not cover every delivery stop exactly once.")

    # For Easy, report fuel cost under every candidate-vehicle assumption.
    easy_fuel_by_vehicle = {}
    easy_mileage_reference = {}
    for vehicle in fleet:
        eval_easy = evaluate_route(
            vehicle_id=f"Easy baseline if assigned {vehicle['id']}",
            stop_sequence=easy_stops,
            depot=depot,
            stops=stops,
            travel_matrix=travel_matrix,
            prepared_stops=prepared_stops,
            departure=departure,
            mpg=float(vehicle["city_mpg"]),
            fuel_price=fuel_price,
        )
        easy_fuel_by_vehicle[vehicle["id"]] = eval_easy["fuel_cost_usd_estimate"]
        easy_mileage_reference[vehicle["id"]] = float(vehicle["city_mpg"])

    # Easy travel time is read directly from its proven solver objective.
    easy_eval = evaluate_route(
        vehicle_id="Easy single-vehicle route",
        stop_sequence=easy_stops,
        depot=depot,
        stops=stops,
        travel_matrix=travel_matrix,
        prepared_stops=prepared_stops,
        departure=departure,
        mpg=float(fleet[0]["city_mpg"]),
        fuel_price=fuel_price,
    )
    easy_eval["travel_time_seconds_including_return"] = round(
        float(easy_result["optimized_time"]), 1
    )
    easy_eval["solver_status"] = easy_result.get("status")
    easy_eval["optimality_proven"] = bool(easy_result.get("optimal", False))
    easy_eval["fuel_cost_by_candidate_vehicle_usd_estimate"] = easy_fuel_by_vehicle
    easy_eval["fuel_cost_vehicle_mpg_assumptions"] = easy_mileage_reference

    hard_vehicle_evals = []
    for vehicle_id, rows in hard_routes.items():
        if vehicle_id not in fleet_by_id:
            raise ValueError(f"Vehicle {vehicle_id} missing from fleet.json")
        vehicle = fleet_by_id[vehicle_id]
        sequence = [row["stop_id"] for row in rows]
        result = evaluate_route(
            vehicle_id=vehicle_id,
            stop_sequence=sequence,
            depot=depot,
            stops=stops,
            travel_matrix=travel_matrix,
            prepared_stops=prepared_stops,
            departure=departure,
            mpg=float(vehicle["city_mpg"]),
            fuel_price=fuel_price,
        )
        result["vehicle_model"] = vehicle["model"]
        result["capacity_cm3"] = float(vehicle["capacity_cm3"])
        hard_vehicle_evals.append(result)

    hard_total_travel = round(sum(x["travel_time_seconds_including_return"] for x in hard_vehicle_evals), 1)
    hard_total_distance = round(sum(x["distance_km_haversine_estimate"] for x in hard_vehicle_evals), 4)
    hard_total_fuel = round(sum(x["fuel_cost_usd_estimate"] for x in hard_vehicle_evals), 6)
    hard_total_lateness = round(sum(x["time_window_lateness_seconds"] for x in hard_vehicle_evals), 1)
    hard_total_zones = sum(x["zone_switches_customer_to_customer"] for x in hard_vehicle_evals)
    hard_total_waiting = round(sum(x["required_waiting_seconds"] for x in hard_vehicle_evals), 1)

    easy_travel = float(easy_result["optimized_time"])
    delta_travel = hard_total_travel - easy_travel
    por_time = (delta_travel / easy_travel * 100) if easy_travel else None

    comparison = {
        "route_id": ROUTE_ID,
        "station": depot,
        "departure_utc": departure.isoformat() + " UTC",
        "easy_model": {
            **{k: v for k, v in easy_eval.items() if k != "stop_details"},
            "travel_time_minutes": round(easy_travel / 60, 2),
            "historical_travel_time_seconds": easy_result.get("historical_time"),
        },
        "hard_model": {
            "active_vehicles": len(hard_vehicle_evals),
            "travel_time_seconds_including_returns": hard_total_travel,
            "travel_time_minutes_vehicle_sum": round(hard_total_travel / 60, 2),
            "distance_km_haversine_estimate": hard_total_distance,
            "fuel_cost_usd_estimate": hard_total_fuel,
            "time_window_lateness_seconds": hard_total_lateness,
            "required_waiting_seconds": hard_total_waiting,
            "zone_switches_customer_to_customer": hard_total_zones,
            "vehicles": [{k: v for k, v in item.items() if k != "stop_details"} for item in hard_vehicle_evals],
        },
        "price_of_realism": {
            "extra_travel_time_seconds": round(delta_travel, 1),
            "extra_travel_time_minutes": round(delta_travel / 60, 2),
            "extra_travel_time_percent": round(por_time, 4) if por_time is not None else None,
            "note": "Hard travel time is the sum of the two vehicles' travel times, not fleet elapsed clock time.",
        },
        "method_notes": [
            "Both models use the same RouteID, station, delivery stops, directed travel-time matrix and package service-time inputs for post-hoc schedule evaluation.",
            "The Easy Model optimizes travel time only; time windows are evaluated after its route is found.",
            "Hard route sequence and vehicle assignment are read from the rescheduled Hard Model CSV.",
            "Distance is a Haversine straight-line estimate from perturbed coordinates, not road distance.",
            "Fuel costs use the configured fuel price and each hypothetical vehicle's city MPG; Easy fuel cost is reported separately under each candidate-vehicle assumption because Easy Model itself does not select a vehicle model.",
            "Zone switches count transitions between consecutive customer stops; depot transitions are excluded because the station has no zone.",
        ],
    }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)

    flat_rows = [
        {"model": "Easy", "vehicle": "Single vehicle (model unspecified)", "travel_time_seconds": easy_travel,
         "travel_time_minutes": round(easy_travel / 60, 2), "distance_km_estimate": easy_eval["distance_km_haversine_estimate"],
         "waiting_seconds": easy_eval["required_waiting_seconds"], "lateness_seconds": easy_eval["time_window_lateness_seconds"],
         "zone_switches": easy_eval["zone_switches_customer_to_customer"], "fuel_cost_usd": "see candidate assumptions"},
    ]
    for item in hard_vehicle_evals:
        flat_rows.append({
            "model": "Hard", "vehicle": item["vehicle_id"],
            "travel_time_seconds": item["travel_time_seconds_including_return"],
            "travel_time_minutes": round(item["travel_time_seconds_including_return"] / 60, 2),
            "distance_km_estimate": item["distance_km_haversine_estimate"],
            "waiting_seconds": item["required_waiting_seconds"],
            "lateness_seconds": item["time_window_lateness_seconds"],
            "zone_switches": item["zone_switches_customer_to_customer"],
            "fuel_cost_usd": item["fuel_cost_usd_estimate"],
        })
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat_rows[0].keys()))
        writer.writeheader()
        writer.writerows(flat_rows)

    print("\n--- EASY vs HARD COMPARISON ---")
    print(f"Easy travel time (optimal): {easy_travel:.1f} sec ({easy_travel / 60:.2f} min)")
    print(f"Easy route evaluated lateness: {easy_eval['time_window_lateness_seconds']:.1f} sec")
    print(f"Easy route evaluated zone switches: {easy_eval['zone_switches_customer_to_customer']}")
    print("Easy estimated fuel cost under candidate vehicles:")
    for vehicle_id, cost in easy_fuel_by_vehicle.items():
        print(f"  {vehicle_id}: ${cost:.6f}")

    print(f"\nHard total travel time: {hard_total_travel:.1f} sec ({hard_total_travel / 60:.2f} vehicle-minutes)")
    print(f"Hard extra travel time: {delta_travel:.1f} sec ({delta_travel / 60:.2f} min)")
    print(f"Price of Realism (travel): {por_time:.2f}%")
    print(f"Hard total estimated distance: {hard_total_distance:.4f} km")
    print(f"Hard estimated fuel cost: ${hard_total_fuel:.6f}")
    print(f"Hard time-window lateness: {hard_total_lateness:.1f} sec")
    print(f"Hard required waiting: {hard_total_waiting:.1f} sec")
    print(f"Hard zone switches: {hard_total_zones}")

    print("\n--- Per-Vehicle Hard Results ---")
    for item in hard_vehicle_evals:
        print(
            f"{item['vehicle_id']} ({item['vehicle_model']}): "
            f"{item['stop_count']} stops | "
            f"{item['travel_time_seconds_including_return']:.1f} sec | "
            f"{item['distance_km_haversine_estimate']:.3f} km | "
            f"${item['fuel_cost_usd_estimate']:.4f}"
        )

    print("\nSaved JSON:", OUTPUT_JSON)
    print("Saved CSV:", OUTPUT_CSV)


if __name__ == "__main__":
    parser = add_route_argument(argparse.ArgumentParser(description="Compare Easy and Hard routes on common metrics."))
    parser.add_argument("--hard-route-file", default=None,
                        help="Hard route CSV (default: newest available for the route).")
    parser.add_argument("--vehicles", type=int, default=2,
                        help="Fleet size of the fixed-fleet hard solution (default 2).")
    args = parser.parse_args()
    use_data_dir(args.data_dir)
    main(get_route_id(args.route), args.hard_route_file, args.data_dir, args.vehicles)
