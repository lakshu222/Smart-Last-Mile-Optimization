import argparse
import time

import numpy as np
from scipy.optimize import linprog

from data_loader import load_route
from project_config import resolve_route_selector


def format_time(seconds):
    """Format duration as 'Xhr (Ysec)' e.g., '1hr (3600sec)' or '2.21hr (7960.9sec)'."""
    if seconds is None:
        return "N/A"
    hours = round(seconds / 3600.0, 2)
    hr_str = f"{int(round(hours))}hr" if abs(hours - round(hours)) < 1e-4 else f"{hours:g}hr"
    sec_str = f"{int(round(seconds))}sec" if abs(seconds - round(seconds)) < 1e-4 else f"{round(seconds, 1)}sec"
    return f"{hr_str} ({sec_str})"


def solve_route(route_id, data_dir=None):
    start_time_perf = time.time()

    # ------------------------------------------------------------------
    # STEP 1: Load the data
    # ------------------------------------------------------------------
    print(f"Step 1: Loading route data for {route_id} ...")
    data = load_route(route_id, data_dir=data_dir, load_packages=False)
    stops = data["route"]["stops"]       # all stops on this route
    times = data["travel_times"]         # travel time between every pair of stops
    stop_ids = list(stops)               # list of stop names
    n = len(stop_ids)                    # number of stops
    print(f"        Loaded {n} total stops (including station depot)")

    # ------------------------------------------------------------------
    # STEP 2: Build the cost table
    # cost[i][j] = travel time from stop i to stop j (in seconds)
    # ------------------------------------------------------------------
    print("Step 2: Building travel time cost matrix ...")
    cost = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            cost[i][j] = float(times[stop_ids[i]][stop_ids[j]])

    # ------------------------------------------------------------------
    # STEP 3: Set up the LP
    # Decision variable x[i][j] between 0 and 1:
    #     x[i][j] = 1 means "drive from stop i directly to stop j"
    # We store all x values in one long list of length n*n.
    # Position of x[i][j] in that list is  i*n + j
    # ------------------------------------------------------------------
    print("Step 3: Setting up Linear Program (LP Assignment Relaxation) ...")

    # Objective: minimise total travel time = sum of cost * x
    objective = cost.flatten()

    # Constraints (each row below says "this sum must equal 1")
    rows = []
    # (a) every stop i is LEFT exactly once:  x[i][0] + x[i][1] + ... = 1
    for i in range(n):
        row = np.zeros(n * n)
        for j in range(n):
            row[i * n + j] = 1
        rows.append(row)
    # (b) every stop j is ENTERED exactly once:  x[0][j] + x[1][j] + ... = 1
    for j in range(n):
        row = np.zeros(n * n)
        for i in range(n):
            row[i * n + j] = 1
        rows.append(row)

    A_eq = np.array(rows)
    b_eq = np.ones(2 * n)

    # Bounds: each x is between 0 and 1. A stop cannot go to itself, so x[i][i] = 0.
    bounds = []
    for i in range(n):
        for j in range(n):
            if i == j:
                bounds.append((0, 0))
            else:
                bounds.append((0, 1))

    # ------------------------------------------------------------------
    # STEP 4: Solve
    # ------------------------------------------------------------------
    print("Step 4: Solving LP via SciPy HiGHS Dual-Simplex ...")
    result = linprog(objective, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs-ds")

    if not result.success:
        print("The solver could not find a solution:", result.message)
        return None

    x = result.x.reshape(n, n)           # turn the long list back into a table

    # ------------------------------------------------------------------
    # STEP 5: Check the answer (verification)
    # ------------------------------------------------------------------
    leave_ok = np.allclose(x.sum(axis=1), 1)   # each stop left once?
    enter_ok = np.allclose(x.sum(axis=0), 1)   # each stop entered once?

    # Count loops. A real route has 1 loop; the easy model may give more.
    next_stop = x.argmax(axis=1)               # where each stop goes next
    visited = set()
    loops = 0
    for start in range(n):
        if start not in visited:
            loops += 1
            current = start
            while current not in visited:
                visited.add(current)
                current = next_stop[current]

    # ------------------------------------------------------------------
    # STEP 6: Compare with the historical (real driver) route
    # ------------------------------------------------------------------
    station = None
    for stop_id, info in stops.items():
        if info.get("type", "").lower() == "station":
            station = stop_id
            break

    historical_time = 0.0
    if "sequence" in data and station:
        order = sorted(data["sequence"], key=data["sequence"].get)
        order = [s for s in order if s != station]
        historical = [station] + order + [station]
        for k in range(len(historical) - 1):
            historical_time += float(times[historical[k]][historical[k + 1]])

    # ------------------------------------------------------------------
    # STEP 7: Print results (Clean & Formatted)
    # ------------------------------------------------------------------
    elapsed = time.time() - start_time_perf
    elapsed_str = f"{elapsed / 60.0:.2f} minutes" if elapsed >= 60 else f"{elapsed:.2f} seconds"

    time_saved = historical_time - result.fun if historical_time > 0 else 0.0
    pct_saved = (time_saved / historical_time) * 100.0 if historical_time > 0 else 0.0

    print()
    print("=" * 68)
    print("                 EASY MODEL RESULTS (LP RELAXATION)")
    print("=" * 68)
    print(f"Route ID:                  {route_id}")
    print(f"Total Stops:               {n} stops (1 Station Depot + {n - 1} Dropoffs)")
    print(f"Solver Engine:             SciPy linprog (highs-ds)")
    print("-" * 68)
    print("--- Mathematical Verification ---")
    print(f"Outflow Check (Left Once): {'PASS (1.0)' if leave_ok else 'FAIL'}")
    print(f"Inflow Check (Enter Once): {'PASS (1.0)' if enter_ok else 'FAIL'}")
    print(f"Disjoint Subtours/Loops:   {loops} loops (Unconstrained Assignment Relaxation)")
    print("-" * 68)
    print("--- Travel Time & Lower Bound ---")
    print(f"Easy Model (Lower Bound):  {format_time(result.fun)}")
    if historical_time > 0:
        print(f"Amazon Historical Driver:  {format_time(historical_time)}")
        print(f"Theoretical Time Saved:    {format_time(time_saved)} ({pct_saved:.2f}%)")
    print(f"Code Running Time:         {elapsed_str}")
    print("=" * 68)

    return {
        "route_id": route_id,
        "lp_lower_bound": result.fun,
        "historical_time": historical_time,
        "num_loops": loops,
        "time_saved_seconds": round(time_saved, 1),
        "time_saved_percent": round(pct_saved, 2),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Easy LP model for one delivery route.")
    parser.add_argument("--route", required=True, help="Route to solve, e.g. R0001 or R1043")
    parser.add_argument("--data-dir", help="Dataset folder (optional)")
    args = parser.parse_args()

    route_id = resolve_route_selector(args.route)
    solve_route(route_id, data_dir=args.data_dir)