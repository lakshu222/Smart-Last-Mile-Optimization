import argparse
import csv

from ortools.sat.python import cp_model

from hard_inputs import prepare_inputs
from hard_model import (
    TIME_SCALE,
    NUM_WORKERS,
    build_hard_model,
    factor_score,
    WEIGHTS,
)
from project_config import add_route_argument, get_route_id, route_output, use_data_dir


TIME_LIMIT_PER_CASE_SECONDS = 120


def solve_case(common, required_vehicle_count):
    print("\n" + "=" * 64)
    print(f"SOLVING WITH EXACTLY {required_vehicle_count} ACTIVE VEHICLE(S)")
    print("=" * 64)

    model, variables, expressions, references = build_hard_model(**common)

    # Force the exact fleet size for this experiment.
    model.Add(sum(variables["y"].values()) == required_vehicle_count)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = TIME_LIMIT_PER_CASE_SECONDS
    solver.parameters.num_search_workers = NUM_WORKERS

    status_code = solver.Solve(model)
    status = solver.StatusName(status_code)
    wall_time = solver.WallTime()

    print("Status:", status)
    print("Solver time:", round(wall_time, 2), "seconds")

    result = {
        "required_vehicles": required_vehicle_count,
        "solver_status": status,
        "solver_time_seconds": round(wall_time, 2),
        "route_quality_score": None,
        "travel_time_seconds": None,
        "lateness_seconds": None,
        "capacity_overload_cm3": None,
        "estimated_fuel_cost_usd": None,
        "zone_switches": None,
        "active_vehicles": "",
        "vehicle_details": "",
        "objective_value": None,
        "objective_best_bound": None,
        "optimality_gap_percent": None,
    }

    if status_code not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        print("No feasible solution found for this fleet size.")
        return result

    raw = {
        "time": solver.Value(expressions["total_travel"]),
        "windows": solver.Value(expressions["total_lateness"]),
        "capacity": solver.Value(expressions["total_overload"]),
        "cost": solver.Value(expressions["total_fuel_cost"]),
        "zones": solver.Value(expressions["total_zone_switches"]),
    }

    scores = {
        "time": factor_score(raw["time"], references["time"]),
        "windows": factor_score(raw["windows"], references["windows"]),
        "cost": factor_score(raw["cost"], references["cost"]),
        "zones": factor_score(raw["zones"], references["zones"]),
    }
    rq = sum(WEIGHTS[name] * scores[name] for name in WEIGHTS)

    active = []
    details = []
    for k, vehicle in enumerate(common["vehicles"]):
        if solver.Value(variables["y"][k]) == 1:
            load = solver.Value(variables["vehicle_load"][k])
            capacity = variables["vehicle_capacity"][k]
            overload = solver.Value(variables["vehicle_overload"][k])
            active.append(vehicle["id"])
            details.append(
                f"{vehicle['id']}: load={load} cm3, "
                f"capacity={capacity} cm3, "
                f"utilization={load / capacity * 100:.2f}%, "
                f"overload={overload} cm3"
            )

    # Travel and lateness variables are in deciseconds.
    objective_value = solver.ObjectiveValue()
    objective_bound = solver.BestObjectiveBound()
    optimality_gap = (
        max(0.0, objective_value - objective_bound)
        / max(1.0, abs(objective_value))
        * 100.0
    )

    result.update({
        "route_quality_score": round(rq, 4),
        "travel_time_seconds": round(raw["time"] / TIME_SCALE, 2),
        "lateness_seconds": round(raw["windows"] / TIME_SCALE, 2),
        "capacity_overload_cm3": raw["capacity"],
        "estimated_fuel_cost_usd": round(raw["cost"] / 1_000_000, 6),
        "zone_switches": raw["zones"],
        "active_vehicles": ", ".join(active),
        "vehicle_details": " | ".join(details),
        "objective_value": round(objective_value, 2),
        "objective_best_bound": round(objective_bound, 2),
        "optimality_gap_percent": round(optimality_gap, 4),
    })

    print("Route Quality Score:", round(rq, 2), "/ 100")
    print("Travel time:", result["travel_time_seconds"], "seconds")
    print("Time-window lateness:", result["lateness_seconds"], "seconds")
    print("Capacity overload:", raw["capacity"], "cm3")
    print("Estimated fuel cost: $", result["estimated_fuel_cost_usd"])
    print("Zone switches:", raw["zones"])
    print("Active vehicles:", ", ".join(active))
    print("Objective value:", round(objective_value, 2))
    print("Best objective bound:", round(objective_bound, 2))
    print("Optimality gap:", round(optimality_gap, 4), "%")

    for line in details:
        print(" ", line)

    print("Component scores:")
    for name in WEIGHTS:
        print(f"  {name}: {scores[name]:.2f} / 100")

    return result


def main(route_id, data_dir=None):
    common, _ = prepare_inputs(route_id, data_dir=data_dir)
    print("Same score references and weights are used in every case.")
    results = []

    # One case for every fleet size from 1 up to the candidate fleet.
    for vehicle_count in range(1, len(common["vehicles"]) + 1):
        results.append(solve_case(common, vehicle_count))

    OUTPUT_FILE = route_output("hard_model_fleet_comparison_with_gap", route_id, ".csv")
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(results[0].keys())

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print("\n--- FLEET SIZE COMPARISON ---")
    print(f"{'Vehicles':<10} {'Status':<12} {'RQ Score':<12} {'Gap %':<12} {'Travel (min)':<14} {'Overload (cm3)':<16}")
    for row in results:
        score = (
            f"{row['route_quality_score']:.2f}"
            if row["route_quality_score"] is not None else "N/A"
        )
        travel = (
            f"{row['travel_time_seconds'] / 60:.2f}"
            if row["travel_time_seconds"] is not None else "N/A"
        )
        overload = (
            str(row["capacity_overload_cm3"])
            if row["capacity_overload_cm3"] is not None else "N/A"
        )
        print(
            f"{row['required_vehicles']:<10} "
            f"{row['solver_status']:<12} "
            f"{score:<12} "
            f"{(f"{row['optimality_gap_percent']:.2f}" if row['optimality_gap_percent'] is not None else 'N/A'):<12} "
            f"{travel:<14} {overload:<16}"
        )

    print("\nComparison CSV saved:", OUTPUT_FILE)
    print(
        "Note: FEASIBLE means an incumbent was found, not that the best score was proven. "
        "Compare OPTIMAL cases confidently; treat differing FEASIBLE cases as provisional."
    )


if __name__ == "__main__":
    parser = add_route_argument(argparse.ArgumentParser(
        description="Compare the hard model for every fleet size."))
    parser.add_argument("--time-limit", type=int, default=None,
                        help="Seconds per fleet-size case (default 120).")
    args = parser.parse_args()
    use_data_dir(args.data_dir)
    if args.time_limit:
        TIME_LIMIT_PER_CASE_SECONDS = args.time_limit
    main(get_route_id(args.route), data_dir=args.data_dir)
