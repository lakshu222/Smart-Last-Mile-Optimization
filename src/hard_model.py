import argparse
import csv
import json
import math
import time
from datetime import datetime, timedelta

from ortools.sat.python import cp_model

from data_loader import load_route
from prepare_hard_data import prepare_route
from project_config import FLEET_FILE, FUEL_FILE, OUTPUT_DIR, get_route_id, use_data_dir

# ---------------------------------------------------------
# CONFIGURATION & CONSTANTS
# ---------------------------------------------------------
HORIZON_SECONDS = 24 * 60 * 60
TIME_SCALE = 10  # Deciseconds (0.1s) for integer CP-SAT solver
OBJECTIVE_SCALE = 10**12
FIRST_PASS_SECONDS = 120
SECOND_PASS_SECONDS = 60
NUM_WORKERS = 8

WINDOW_WEIGHT_AT_FULL = 0.50
NON_WINDOW_SHARES = {"time": 0.45, "cost": 0.30, "zones": 0.25}
WEIGHTS = {"time": 0.0, "windows": 0.0, "cost": 0.0, "zones": 0.0}


def compute_weights(windowed_stops, total_stops):
    """Dynamically weight time-windows based on the fraction of windowed stops."""
    share = min(1.0, max(0.0, windowed_stops / max(1, total_stops)))
    win_w = WINDOW_WEIGHT_AT_FULL * share
    rem_w = 1.0 - win_w
    weights = {"windows": win_w}
    for name, portion in NON_WINDOW_SHARES.items():
        weights[name] = rem_w * portion
    return weights


def format_time(seconds):
    """Format duration as 'Xhr (Ysec)' e.g. '1hr (3600sec)' or '2.21hr (7960.9sec)'."""
    if seconds is None:
        return "N/A"
    hours = round(seconds / 3600.0, 2)
    hr_str = f"{int(round(hours))}hr" if abs(hours - round(hours)) < 1e-4 else f"{hours:g}hr"
    sec_str = f"{int(round(seconds))}sec" if abs(seconds - round(seconds)) < 1e-4 else f"{round(seconds, 1)}sec"
    return f"{hr_str} ({sec_str})"


# ---------------------------------------------------------
# DATA PREPARATION HELPERS
# ---------------------------------------------------------
def load_configuration():
    with open(FLEET_FILE, "r", encoding="utf-8") as f:
        fleet = json.load(f)["vehicles"]
    with open(FUEL_FILE, "r", encoding="utf-8") as f:
        fuel_price = float(json.load(f)["price_usd_per_gallon"])
    return fleet, fuel_price


def haversine_distance_km(stop_a, stop_b):
    """Calculate great-circle distance between two GPS coordinates."""
    lat1, lon1 = math.radians(float(stop_a["lat"])), math.radians(float(stop_a["lng"]))
    lat2, lon2 = math.radians(float(stop_b["lat"])), math.radians(float(stop_b["lng"]))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = math.sin(dlat / 2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2)**2
    return 6371.0 * 2.0 * math.asin(math.sqrt(min(1.0, max(0.0, a))))


def calculate_stop_demands(packages_by_stop, customers):
    """Aggregate package volumes (cm3) and counts per stop."""
    demand, package_count = {}, {}
    for stop_id in customers:
        pkgs = packages_by_stop.get(stop_id, {}) or {}
        vol = sum(
            float(p["dimensions"]["depth_cm"]) * float(p["dimensions"]["height_cm"]) * float(p["dimensions"]["width_cm"])
            for p in pkgs.values() if "dimensions" in p
        )
        demand[stop_id] = int(round(vol))
        package_count[stop_id] = len(pkgs)
    return demand, package_count


def prepare_stop_data(customers, prepared_stops, departure, route_stops):
    """Extract service times, relative time-windows (deciseconds), and zone IDs."""
    service_ds, earliest_ds, latest_ds, zones = {}, {}, {}, {}

    for s_id in customers:
        info = prepared_stops.get(s_id, {})
        service_sec = float(info.get("service_time", 0) or 0)
        service_ds[s_id] = int(round(service_sec * TIME_SCALE))

        # Zone metadata
        z = info.get("zone") or route_stops.get(s_id, {}).get("zone_id")
        zones[s_id] = str(z).strip() if z and str(z).strip().lower() not in {"", "nan", "none", "null"} else None

        # Time Windows
        window = info.get("time_window")
        if window and window != "CONFLICT" and len(window) == 2:
            start_dt, end_dt = window
            earliest_ds[s_id] = int(round(max(0.0, (start_dt - departure).total_seconds()) * TIME_SCALE))
            latest_ds[s_id] = int(round((end_dt - departure).total_seconds() * TIME_SCALE))

    return service_ds, earliest_ds, latest_ds, zones


def build_distance_matrix(all_nodes, route_stops):
    return {
        (i, j): 0 if i == j else int(round(haversine_distance_km(route_stops[i], route_stops[j]) * 1000))
        for i in all_nodes for j in all_nodes
    }


def normalize_coefficient(weight, worst_val):
    return max(1, int(round(weight * OBJECTIVE_SCALE / worst_val))) if worst_val > 0 and weight > 0 else 0


def factor_score(raw_value, worst_ref):
    return max(0.0, min(100.0, 100.0 * (1.0 - raw_value / worst_ref))) if worst_ref > 0 else 100.0


# ---------------------------------------------------------
# CP-SAT MODEL BUILDER
# ---------------------------------------------------------
def build_hard_model(depot, customers, vehicles, travel_ds, distance_m, demand,
                     service_ds, earliest_ds, latest_ds, zones, fuel_price):
    model = cp_model.CpModel()
    all_nodes = [depot] + customers
    num_cust = len(customers)
    num_veh = len(vehicles)
    horizon_ds = HORIZON_SECONDS * TIME_SCALE
    max_edges = num_cust + num_veh

    # 1. Decision Variables
    y = {k: model.NewBoolVar(f"veh_used_{vehicles[k]['id']}") for k in range(num_veh)}
    a = {(i, k): model.NewBoolVar(f"assign_{i}_{vehicles[k]['id']}") for i in customers for k in range(num_veh)}
    x = {(i, j, k): model.NewBoolVar(f"edge_{i}_{j}_{vehicles[k]['id']}")
         for k in range(num_veh) for i in all_nodes for j in all_nodes if i != j}

    # Linking vehicle activation to stop assignment
    for k in range(num_veh):
        for i in customers:
            model.Add(a[(i, k)] <= y[k])
        model.Add(sum(a[(i, k)] for i in customers) >= y[k])

    # Constraint: Every customer visited exactly once
    for i in customers:
        model.Add(sum(a[(i, k)] for k in range(num_veh)) == 1)

    # Constraint: Subtour elimination via AddCircuit
    node_idx = {stop: idx for idx, stop in enumerate(all_nodes)}
    for k in range(num_veh):
        arcs = [(0, 0, y[k].Not())]
        for i in customers:
            arcs.append((node_idx[i], node_idx[i], a[(i, k)].Not()))
        for i in all_nodes:
            for j in all_nodes:
                if i != j:
                    arcs.append((node_idx[i], node_idx[j], x[(i, j, k)]))
        model.AddCircuit(arcs)

    # 2. Timing, Windows & Sequencing
    start_time = {i: model.NewIntVar(0, horizon_ds, f"start_{i}") for i in customers}
    lateness = {}

    for i in customers:
        if i in earliest_ds:
            model.Add(start_time[i] >= earliest_ds[i])
            lateness[i] = model.NewIntVar(0, max(0, horizon_ds - latest_ds[i]), f"late_{i}")
            model.AddMaxEquality(lateness[i], [start_time[i] - latest_ds[i], 0])

    big_m = horizon_ds + max(travel_ds.values()) + max(service_ds.values(), default=0) + 1

    for k in range(num_veh):
        # Depot departure
        for j in customers:
            model.Add(start_time[j] >= travel_ds[(depot, j)] - big_m * (1 - x[(depot, j, k)]))
        # Customer-to-customer transitions
        for i in customers:
            for j in customers:
                if i != j:
                    model.Add(start_time[j] >= start_time[i] + service_ds[i] + travel_ds[(i, j)]
                              - big_m * (1 - x[(i, j, k)]))
        # 24-hr Depot return
        for i in customers:
            model.Add(start_time[i] + service_ds[i] + travel_ds[(i, depot)]
                      <= horizon_ds + big_m * (1 - x[(i, depot, k)]))

    # 3. Strict Capacity Constraint
    vehicle_load = {}
    vehicle_capacity = {}
    total_demand = sum(demand.values())

    for k, v in enumerate(vehicles):
        cap = int(float(v["capacity_cm3"]))
        vehicle_capacity[k] = cap
        vehicle_load[k] = model.NewIntVar(0, min(total_demand, cap), f"load_{v['id']}")
        model.Add(vehicle_load[k] == sum(demand[i] * a[(i, k)] for i in customers))

    # 4. Objective Components
    total_travel = sum(travel_ds[(i, j)] * x[(i, j, k)] for (i, j, k) in x)
    total_lateness = sum(lateness.values())

    # Fuel cost (Micro-USD)
    fuel_cost_per_km = {k: fuel_price * 0.621371 / float(v["city_mpg"]) for k, v in enumerate(vehicles)}
    fuel_edge = {(i, j, k): int(round(distance_m[(i, j)] * fuel_cost_per_km[k] * 1000)) for (i, j, k) in x}
    total_fuel_cost = sum(fuel_edge[(i, j, k)] * x[(i, j, k)] for (i, j, k) in x)

    # Zone switches
    total_zone_switches = sum(
        x[(i, j, k)] for (i, j, k) in x
        if i in customers and j in customers and zones.get(i) and zones.get(j) and zones[i] != zones[j]
    )

    # Reference worst bounds for normalization
    ref = {
        "time": max(1, max(travel_ds.values()) * max_edges),
        "windows": max(1, sum(max(0, horizon_ds - latest_ds[i]) for i in latest_ds)),
        "cost": max(1, max(fuel_edge.values()) * max_edges),
        "zones": max(1, sum(1 for s in customers if zones.get(s)) - 1)
    }

    WEIGHTS.clear()
    WEIGHTS.update(compute_weights(len(latest_ds), num_cust))
    coeffs = {name: normalize_coefficient(WEIGHTS[name], ref[name]) for name in WEIGHTS}

    primary_objective = (
        coeffs["time"] * total_travel
        + coeffs["windows"] * total_lateness
        + coeffs["cost"] * total_fuel_cost
        + coeffs["zones"] * total_zone_switches
    )
    model.Minimize(primary_objective)

    expressions = {
        "total_travel": total_travel,
        "total_lateness": total_lateness,
        "total_fuel_cost": total_fuel_cost,
        "total_zone_switches": total_zone_switches,
        "primary_objective": primary_objective,
    }
    variables = {
        "x": x, "y": y, "start_time": start_time,
        "lateness": lateness, "vehicle_load": vehicle_load,
        "vehicle_capacity": vehicle_capacity
    }

    return model, variables, expressions, ref


# ---------------------------------------------------------
# SOLUTION EXTRACTION & EXPORT
# ---------------------------------------------------------
def extract_solution(solver, primary_status, schedule_status, variables, expressions,
                     references, vehicles, depot, customers, all_nodes, travel_ds,
                     distance_m, demand, package_count, service_ds, latest_ds,
                     zones, departure, route_id, route_output, summary_output):
    x = variables["x"]
    y = variables["y"]
    start_time = variables["start_time"]
    lateness = variables["lateness"]

    total_travel_ds = solver.Value(expressions["total_travel"])
    total_lateness_ds = solver.Value(expressions["total_lateness"])
    total_fuel_micro_usd = solver.Value(expressions["total_fuel_cost"])
    total_zone_switches = solver.Value(expressions["total_zone_switches"])

    scores = {
        "time": factor_score(total_travel_ds, references["time"]),
        "windows": factor_score(total_lateness_ds, references["windows"]),
        "cost": factor_score(total_fuel_micro_usd, references["cost"]),
        "zones": factor_score(total_zone_switches, references["zones"]),
    }
    route_quality = sum(WEIGHTS[name] * scores[name] for name in WEIGHTS)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_rows, vehicle_results, all_visited = [], [], []

    print("\n--- Optimized Vehicle Routes ---")
    for k, veh in enumerate(vehicles):
        v_id = veh["id"]
        if solver.Value(y[k]) == 0:
            print(f"{v_id}: NOT USED")
            continue

        route, current = [], depot
        dist_m, trav_ds = 0, 0
        prev_start, prev_serv = 0, 0

        for _ in range(len(customers) + 1):
            next_stop = next(j for j in all_nodes if j != current and solver.Value(x[(current, j, k)]) == 1)
            dist_m += distance_m[(current, next_stop)]
            trav_ds += travel_ds[(current, next_stop)]

            if next_stop == depot:
                break

            route.append(next_stop)
            all_visited.append(next_stop)

            s_sec = solver.Value(start_time[next_stop]) / TIME_SCALE
            serv_sec = service_ds[next_stop] / TIME_SCALE
            tr_sec = travel_ds[(current, next_stop)] / TIME_SCALE
            late_sec = solver.Value(lateness[next_stop]) / TIME_SCALE if next_stop in lateness else 0.0

            csv_rows.append({
                "vehicle_id": v_id,
                "vehicle_model": veh["model"],
                "sequence": len(route),
                "stop_id": next_stop,
                "zone": zones.get(next_stop) or "UNKNOWN",
                "package_count": package_count[next_stop],
                "package_volume_cm3": demand[next_stop],
                "service_start_seconds": round(s_sec, 1),
                "service_start_utc": (departure + timedelta(seconds=s_sec)).isoformat() + " UTC",
                "lateness_seconds": round(late_sec, 1),
                "travel_from_previous_seconds": round(tr_sec, 1),
                "distance_from_previous_km": round(distance_m[(current, next_stop)] / 1000.0, 4),
                "service_time_seconds": round(serv_sec, 1),
            })
            prev_start, prev_serv, current = s_sec * TIME_SCALE, service_ds[next_stop], next_stop

        load = solver.Value(variables["vehicle_load"][k])
        cap = variables["vehicle_capacity"][k]
        trav_total_sec = trav_ds / TIME_SCALE

        print(f"\n{v_id} - {veh['model']}")
        print(f"Stops: {len(route)}")
        print(f"Load: {load:,} / {cap:,} cm3 ({load / cap * 100:.2f}%)")
        print("Overload: 0 cm3")
        print(f"Distance estimate: {dist_m / 1000.0:.3f} km")
        print(f"Directed travel time: {format_time(trav_total_sec)}")
        print("Route:", depot, "->", " -> ".join(route), "->", depot)

        vehicle_results.append({
            "vehicle_id": v_id, "model": veh["model"], "stops": len(route),
            "load_cm3": load, "capacity_cm3": cap, "travel_time_seconds": round(trav_total_sec, 1), "route": route
        })

    # Save CSV
    if csv_rows:
        with open(route_output, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    # Save Summary JSON
    summary = {
        "route_id": route_id, "primary_solver_status": primary_status,
        "schedule_solver_status": schedule_status, "route_quality_score": round(route_quality, 2),
        "metrics": {
            "travel_time_seconds": round(total_travel_ds / TIME_SCALE, 2),
            "total_lateness_seconds": round(total_lateness_ds / TIME_SCALE, 2),
            "capacity_overload_cm3": 0,
            "estimated_fuel_cost_usd": round(total_fuel_micro_usd / 1_000_000, 6),
            "zone_switches": total_zone_switches,
        },
        "vehicles": vehicle_results
    }
    with open(summary_output, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    print("\n--- FINAL HARD MODEL RESULTS ---")
    print("Primary solver status:", primary_status)
    print("Schedule tie-break status:", schedule_status)
    print("Route Quality Score:", round(route_quality, 2), "/ 100")
    print("Travel time:", format_time(total_travel_ds / TIME_SCALE))
    print("Total lateness:", format_time(total_lateness_ds / TIME_SCALE))
    print("Capacity overload: 0 cm3")
    print("Estimated fuel cost: $", round(total_fuel_micro_usd / 1_000_000, 6))
    print("Zone switches:", total_zone_switches)

    print("\n--- COMPONENT SCORES ---")
    for name, val in scores.items():
        print(f"{name.capitalize()}: {val:.2f} / 100 (weight {WEIGHTS[name] * 100:.2f}%)")

    print("\nRoute CSV saved:", route_output)
    print("Summary JSON saved:", summary_output)


# ---------------------------------------------------------
# MAIN ORCHESTRATOR
# ---------------------------------------------------------
def main(route_id):
    start_time_perf = time.time()
    print("Loading route data...")
    data = load_route(route_id)
    route_stops = data["route"]["stops"]
    depot = next(s_id for s_id, s in route_stops.items() if s.get("type", "").lower() == "station")
    customers = [s_id for s_id, s in route_stops.items() if s.get("type", "").lower() == "dropoff"]
    all_nodes = [depot] + customers

    vehicles, fuel_price = load_configuration()
    departure = datetime.fromisoformat(f"{data['route']['date_YYYY_MM_DD']}T{data['route']['departure_time_utc']}")
    prepared_stops = prepare_route(route_id).get("stops", prepare_route(route_id))

    print("Route:", route_id)
    print("Station:", depot)
    print("Delivery stops:", len(customers))
    print("Candidate vehicles:", len(vehicles))
    print("Fuel price: $", fuel_price, "per gallon")

    demand, package_count = calculate_stop_demands(data["packages"], customers)
    service_ds, earliest_ds, latest_ds, zones = prepare_stop_data(customers, prepared_stops, departure, route_stops)

    # Travel matrix conversion to deciseconds
    matrix = data["travel_times"]
    travel_ds = {(i, j): int(round(float(matrix[i][j]) * TIME_SCALE)) for i in all_nodes for j in all_nodes}
    distance_m = build_distance_matrix(all_nodes, route_stops)

    print("\n--- Prepared Inputs ---")
    print("Total package volume:", sum(demand.values()), "cm3")
    print("Total service time:", format_time(sum(service_ds.values()) / TIME_SCALE))
    print("Stops with time windows:", len(latest_ds))

    print("\nBuilding multi-vehicle model...")
    model, variables, expressions, ref = build_hard_model(
        depot, customers, vehicles, travel_ds, distance_m, demand,
        service_ds, earliest_ds, latest_ds, zones, fuel_price
    )

    # PASS 1: Primary Solve
    first_solver = cp_model.CpSolver()
    first_solver.parameters.max_time_in_seconds = FIRST_PASS_SECONDS
    first_solver.parameters.num_search_workers = NUM_WORKERS

    print("Starting primary optimization...")
    first_code = first_solver.Solve(model)
    first_status = first_solver.StatusName(first_code)
    print("Primary status:", first_status)

    if first_code not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        print("No feasible solution found.")
        print(f"Code running time: {(time.time() - start_time_perf) / 60.0:.2f} minutes")
        return

    # PASS 2: Schedule Tie-Break (Minimize start times)
    best_obj = first_solver.Value(expressions["primary_objective"])
    model.Add(expressions["primary_objective"] == best_obj)
    model.Minimize(sum(variables["start_time"].values()))

    second_solver = cp_model.CpSolver()
    second_solver.parameters.max_time_in_seconds = SECOND_PASS_SECONDS
    second_solver.parameters.num_search_workers = NUM_WORKERS

    print("\nMinimizing unnecessary schedule waiting...")
    second_code = second_solver.Solve(model)
    second_status = second_solver.StatusName(second_code)
    print("Schedule status:", second_status)

    final_solver = second_solver if second_code in (cp_model.OPTIMAL, cp_model.FEASIBLE) else first_solver
    final_sched_status = second_status if second_code in (cp_model.OPTIMAL, cp_model.FEASIBLE) else "FIRST_PASS_USED"

    route_tag = route_id.replace("RouteID_", "")[:8]
    extract_solution(
        solver=final_solver, primary_status=first_status, schedule_status=final_sched_status,
        variables=variables, expressions=expressions, references=ref, vehicles=vehicles,
        depot=depot, customers=customers, all_nodes=all_nodes, travel_ds=travel_ds,
        distance_m=distance_m, demand=demand, package_count=package_count, service_ds=service_ds,
        latest_ds=latest_ds, zones=zones, departure=departure, route_id=route_id,
        route_output=OUTPUT_DIR / f"hard_model_route_{route_tag}.csv",
        summary_output=OUTPUT_DIR / f"hard_model_summary_{route_tag}.json"
    )

    print(f"\nCode running time: {(time.time() - start_time_perf) / 60.0:.2f} minutes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-vehicle CVRPTW solver.")
    parser.add_argument("--route", "--route-id", dest="route_selector", default=None,
                        help="RouteID or friendly key (e.g. R0001).")
    parser.add_argument("--data-dir", default=None, help="Dataset folder.")
    args = parser.parse_args()
    use_data_dir(args.data_dir)
    main(get_route_id(args.route_selector))