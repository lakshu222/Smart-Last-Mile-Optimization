"""Create a detailed, scheduled route for a fixed fleet size (default: 2 vehicles)."""

import argparse
import csv
import json
import time
from collections import Counter
from datetime import timedelta

from ortools.sat.python import cp_model

import hard_model as hm
from hard_inputs import prepare_inputs
from project_config import add_route_argument, get_route_id, route_output, use_data_dir

PRIMARY_TIME_LIMIT = 600
SCHEDULE_TIME_LIMIT = 120


def format_time(seconds):
    """Format duration as 'Xhr (Ysec)' e.g., '1hr (3600sec)' or '2.21hr (7960.9sec)'."""
    if seconds is None:
        return "N/A"
    hours = round(seconds / 3600.0, 2)
    if abs(hours - round(hours)) < 1e-4:
        hr_str = f"{int(round(hours))}hr"
    else:
        hr_str = f"{hours:g}hr"
    if abs(seconds - round(seconds)) < 1e-4:
        sec_str = f"{int(round(seconds))}sec"
    else:
        sec_str = f"{round(seconds, 1)}sec"
    return f"{hr_str} ({sec_str})"


def prepare_common_inputs(route_id, data_dir=None):
    return prepare_inputs(route_id, data_dir=data_dir)


def extract_route_solution(solver, model_data, common, extras,
                           primary_status, schedule_status,
                           objective_value, objective_bound,
                           vehicle_count):
    route_id = extras["route_id"]
    OUTPUT_ROUTE = route_output(f"hard_model_{vehicle_count}_vehicle_final_route", route_id, ".csv")
    OUTPUT_SUMMARY = route_output(f"hard_model_{vehicle_count}_vehicle_final_summary", route_id, ".json")
    variables = model_data["variables"]
    expressions = model_data["expressions"]
    references = model_data["references"]

    x = variables["x"]
    y = variables["y"]
    start_time = variables["start_time"]
    lateness = variables["lateness"]
    vehicle_load = variables["vehicle_load"]
    vehicle_overload = variables["vehicle_overload"]
    vehicle_capacity = variables["vehicle_capacity"]

    depot = common["depot"]
    customers = common["customers"]
    vehicles = common["vehicles"]
    all_nodes = extras["all_nodes"]
    travel_ds = common["travel_ds"]
    distance_m = common["distance_m"]
    demand = common["demand"]
    package_count = extras["package_count"]
    service_ds = common["service_ds"]
    zones = common["zones"]
    departure = extras["departure"]

    raw = {
        "time": solver.Value(expressions["total_travel"]),
        "windows": solver.Value(expressions["total_lateness"]),
        "capacity": solver.Value(expressions["total_overload"]),
        "cost": solver.Value(expressions["total_fuel_cost"]),
        "zones": solver.Value(expressions["total_zone_switches"]),
    }
    scores = {
        key: hm.factor_score(value, references[key])
        for key, value in raw.items()
        if key in hm.WEIGHTS
    }
    route_quality = sum(
        hm.WEIGHTS[key] * scores[key] for key in hm.WEIGHTS
    )

    rows = []
    visited = []
    vehicle_summaries = []

    print(f"\n--- Final {vehicle_count}-Vehicle Routes ---")
    for k, vehicle in enumerate(vehicles):
        if solver.Value(y[k]) == 0:
            continue

        current = depot
        route = []
        route_distance_m = 0
        route_travel_ds = 0
        sequence = 0
        previous_stop = None
        return_seconds = None

        while True:
            candidates = [
                j for j in all_nodes
                if j != current and solver.Value(x[(current, j, k)]) == 1
            ]
            if len(candidates) != 1:
                raise RuntimeError(
                    f"Expected one next node for {vehicle['id']} from {current}; "
                    f"found {candidates}"
                )

            next_stop = candidates[0]
            route_distance_m += distance_m[(current, next_stop)]
            route_travel_ds += travel_ds[(current, next_stop)]

            if next_stop == depot:
                if previous_stop is None:
                    raise RuntimeError(f"{vehicle['id']} returned without serving a stop")
                return_seconds = (
                    solver.Value(start_time[previous_stop]) / hm.TIME_SCALE
                    + service_ds[previous_stop] / hm.TIME_SCALE
                    + travel_ds[(previous_stop, depot)] / hm.TIME_SCALE
                )
                break

            sequence += 1
            route.append(next_stop)
            visited.append(next_stop)

            start_ds = solver.Value(start_time[next_stop])
            start_seconds = start_ds / hm.TIME_SCALE
            service_seconds = service_ds[next_stop] / hm.TIME_SCALE
            travel_seconds = travel_ds[(current, next_stop)] / hm.TIME_SCALE
            distance_km = distance_m[(current, next_stop)] / 1000.0
            service_datetime = departure + timedelta(seconds=start_seconds)
            late_seconds = (
                solver.Value(lateness[next_stop]) / hm.TIME_SCALE
                if next_stop in lateness else 0.0
            )

            rows.append({
                "vehicle_id": vehicle["id"],
                "vehicle_model": vehicle["model"],
                "sequence": sequence,
                "stop_id": next_stop,
                "zone": zones[next_stop] if zones.get(next_stop) is not None else "UNKNOWN",
                "package_count": package_count[next_stop],
                "package_volume_cm3": demand[next_stop],
                "service_start_seconds": round(start_seconds, 1),
                "service_start_utc": service_datetime.isoformat() + " UTC",
                "lateness_seconds": round(late_seconds, 1),
                "travel_from_previous_seconds": round(travel_seconds, 1),
                "distance_from_previous_km": round(distance_km, 4),
                "service_time_seconds": round(service_seconds, 1),
            })

            previous_stop = next_stop
            current = next_stop

        load = solver.Value(vehicle_load[k])
        capacity = vehicle_capacity[k]
        overload = solver.Value(vehicle_overload[k])
        return_datetime = departure + timedelta(seconds=return_seconds)

        if return_seconds > hm.HORIZON_SECONDS + 0.2:
            raise RuntimeError(
                f"{vehicle['id']} return exceeds 24-hour horizon: {return_seconds:.1f}s"
            )

        print(f"\n{vehicle['id']} - {vehicle['model']}")
        print(f"Stops: {len(route)}")
        print(f"Load: {load:,} / {capacity:,} cm3 ({load / capacity * 100:.2f}%)")
        print(f"Overload: {overload:,} cm3")
        print(f"Distance estimate: {route_distance_m / 1000:.3f} km")
        print(f"Directed travel time: {format_time(route_travel_ds / hm.TIME_SCALE)}")
        print("Route:", depot, "->", " -> ".join(route), "->", depot)

        vehicle_summaries.append({
            "vehicle_id": vehicle["id"],
            "model": vehicle["model"],
            "stops": len(route),
            "load_cm3": load,
            "capacity_cm3": capacity,
            "utilization_percent": round(load / capacity * 100, 2),
            "overload_cm3": overload,
            "distance_km_estimate": round(route_distance_m / 1000, 4),
            "travel_time_seconds": round(route_travel_ds / hm.TIME_SCALE, 1),
            "return_time_utc": return_datetime.isoformat() + " UTC",
            "route": route,
        })

    counts = Counter(visited)
    missing = set(customers) - set(counts)
    duplicated = {stop for stop, count in counts.items() if count != 1}
    if missing or duplicated or len(visited) != len(customers):
        raise RuntimeError(
            f"Coverage failed. Missing={sorted(missing)}, duplicate={sorted(duplicated)}"
        )

    OUTPUT_ROUTE.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(rows[0].keys())
    with open(OUTPUT_ROUTE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    bound_score = None
    gap_percent = None
    if objective_bound is not None:
        bound_score = 100.0 - objective_bound / 1e10
        gap_percent = (
            max(0.0, objective_value - objective_bound)
            / max(1.0, abs(objective_value)) * 100.0
        )

    summary = {
        "route_id": route_id,
        "station": depot,
        "delivery_stops": len(customers),
        "active_vehicle_count": vehicle_count,
        "primary_solver_status": primary_status,
        "schedule_tie_break_status": schedule_status,
        "route_quality_score": round(route_quality, 4),
        "objective_value": objective_value,
        "objective_best_bound": objective_bound,
        "optimality_gap_percent": round(gap_percent, 4) if gap_percent is not None else None,
        "approximate_route_quality_upper_bound": round(bound_score, 4) if bound_score is not None else None,
        "scores": {key: round(value, 4) for key, value in scores.items()},
        "weights": hm.WEIGHTS,
        "metrics": {
            "travel_time_seconds": round(raw["time"] / hm.TIME_SCALE, 2),
            "time_window_lateness_seconds": round(raw["windows"] / hm.TIME_SCALE, 2),
            "capacity_overload_cm3": raw["capacity"],
            "estimated_fuel_cost_usd": round(raw["cost"] / 1_000_000, 6),
            "zone_switches": raw["zones"],
        },
        "vehicle_routes": vehicle_summaries,
        "verification": {
            "all_delivery_stops_visited_exactly_once": True,
            "all_used_vehicles_return_within_24_hours": True,
            "vehicle_exchange_between_routes": False,
        },
        "assumptions": {
            "fleet": f"{vehicle_count} hypothetical candidate vehicles independently dispatched from station {depot}",
            "capacity_is_soft": True,
            "time_window_earliest_start_is_respected": True,
            "lateness_is_soft": True,
            "distance_method": "Haversine straight-line estimate from perturbed coordinates",
            "fuel_cost_method": "Estimated distance multiplied by candidate vehicle fuel cost per km",
            "score_reference": "Zero best reference and conservative mathematical worst bounds; project assumption",
        },
    }

    with open(OUTPUT_SUMMARY, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n--- FINAL TWO-VEHICLE RESULTS ---")
    print("Primary status:", primary_status)
    print("Schedule tie-break status:", schedule_status)
    print("Route Quality Score:", round(route_quality, 4), "/ 100")
    print("Objective value:", objective_value)
    print("Best objective bound:", objective_bound)
    print("Optimality gap:", round(gap_percent, 4) if gap_percent is not None else "N/A", "%")
    for name, value in scores.items():
        print(f"{name}: {value:.2f} / 100")
    print("\nRoute CSV saved:", OUTPUT_ROUTE)
    print("Summary JSON saved:", OUTPUT_SUMMARY)


def main(route_id, vehicle_count=2, data_dir=None,
         primary_time_limit=PRIMARY_TIME_LIMIT,
         schedule_time_limit=SCHEDULE_TIME_LIMIT):
    start_time_perf = time.time()
    common, extras = prepare_common_inputs(route_id, data_dir=data_dir)
    if not 1 <= vehicle_count <= len(common["vehicles"]):
        raise ValueError(
            f"--vehicles must be between 1 and {len(common['vehicles'])} "
            "(the number of candidate vehicles in config/fleet.json)."
        )

    print(f"Exact active vehicles: {vehicle_count}")

    model, variables, expressions, references = hm.build_hard_model(**common)
    model.Add(sum(variables["y"].values()) == vehicle_count)

    primary_solver = cp_model.CpSolver()
    primary_solver.parameters.max_time_in_seconds = primary_time_limit
    primary_solver.parameters.num_search_workers = hm.NUM_WORKERS

    print(f"\nStarting {vehicle_count}-vehicle primary optimization...")
    primary_code = primary_solver.Solve(model)
    primary_status = primary_solver.StatusName(primary_code)
    print("Primary status:", primary_status)

    if primary_code not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        print(f"No feasible {vehicle_count}-vehicle solution found.")
        elapsed_minutes = (time.time() - start_time_perf) / 60.0
        print(f"Code running time: {elapsed_minutes:.2f} minutes")
        return

    best_objective = primary_solver.Value(expressions["primary_objective"])
    objective_bound = primary_solver.BestObjectiveBound()

    model.Add(expressions["primary_objective"] == best_objective)
    model.Minimize(sum(variables["start_time"].values()))

    schedule_solver = cp_model.CpSolver()
    schedule_solver.parameters.max_time_in_seconds = schedule_time_limit
    schedule_solver.parameters.num_search_workers = hm.NUM_WORKERS

    print("\nMinimizing unnecessary service waiting...")
    schedule_code = schedule_solver.Solve(model)
    schedule_status = schedule_solver.StatusName(schedule_code)
    print("Schedule status:", schedule_status)

    if schedule_code in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        final_solver = schedule_solver
    else:
        final_solver = primary_solver
        schedule_status = "FIRST_PASS_SCHEDULE_USED"
        print("Using the primary-pass schedule.")

    extract_route_solution(
        solver=final_solver,
        model_data={
            "variables": variables,
            "expressions": expressions,
            "references": references,
        },
        common=common,
        extras=extras,
        primary_status=primary_status,
        schedule_status=schedule_status,
        objective_value=float(best_objective),
        objective_bound=float(objective_bound),
        vehicle_count=vehicle_count,
    )

    elapsed_minutes = (time.time() - start_time_perf) / 60.0
    print(f"\nCode running time: {elapsed_minutes:.2f} minutes")


if __name__ == "__main__":
    parser = add_route_argument(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--vehicles", type=int, default=2,
                        help="Exact number of active vehicles (default 2).")
    parser.add_argument("--primary-time", type=int, default=PRIMARY_TIME_LIMIT)
    parser.add_argument("--schedule-time", type=int, default=SCHEDULE_TIME_LIMIT)
    args = parser.parse_args()
    use_data_dir(args.data_dir)
    main(get_route_id(args.route), args.vehicles, args.data_dir,
         args.primary_time, args.schedule_time)