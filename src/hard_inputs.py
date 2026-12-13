"""Build the hard-model inputs for any route (shared by every hard-model script)."""

import math

import hard_model as hm
from data_loader import load_route


def prepare_inputs(route_id, data_dir=None, verbose=True):
    """Return (common, extras): ``common`` goes to hm.build_hard_model(**common)."""
    data = load_route(route_id, data_dir=data_dir)
    route = data["route"]
    route_stops = route["stops"]

    depots = [
        stop_id for stop_id, stop in route_stops.items()
        if str(stop.get("type", "")).lower() == "station"
    ]
    if len(depots) != 1:
        raise ValueError(f"Expected exactly one station, found {len(depots)}")
    depot = depots[0]

    customers = [
        stop_id for stop_id, stop in route_stops.items()
        if str(stop.get("type", "")).lower() == "dropoff"
    ]
    if not customers:
        raise ValueError(f"Route {route_id!r} has no delivery (dropoff) stops.")

    all_nodes = [depot] + customers
    vehicles, fuel_config = hm.load_configuration()
    departure = hm.get_departure_datetime(route)
    prepared_stops = hm.get_prepared_stops(route_id)
    fuel_price = float(fuel_config["price_usd_per_gallon"])
    if not math.isfinite(fuel_price) or fuel_price <= 0:
        raise ValueError(f"Invalid fuel price: {fuel_price}")

    missing = [s for s in customers if s not in prepared_stops]
    if missing:
        raise KeyError(f"Prepared data is missing delivery stops: {missing[:10]}")

    demand, package_count = hm.calculate_stop_demands(data["packages"], customers)
    service_ds, earliest_ds, latest_ds, zones = hm.prepare_stop_data(
        customers, prepared_stops, departure, route_stops=route_stops
    )

    matrix = data["travel_times"]
    travel_ds = {}
    for i in all_nodes:
        if i not in matrix or not isinstance(matrix[i], dict):
            raise KeyError(f"Travel-time matrix has no row for stop {i!r}")
        for j in all_nodes:
            if j not in matrix[i]:
                raise KeyError(f"Travel-time matrix is missing {i} -> {j}")
            value = float(matrix[i][j])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid travel time {i} -> {j}: {value}")
            travel_ds[(i, j)] = int(round(value * hm.TIME_SCALE))

    distance_m = hm.build_distance_matrix(all_nodes, route_stops)

    common = {
        "depot": depot,
        "customers": customers,
        "vehicles": vehicles,
        "travel_ds": travel_ds,
        "distance_m": distance_m,
        "demand": demand,
        "service_ds": service_ds,
        "earliest_ds": earliest_ds,
        "latest_ds": latest_ds,
        "zones": zones,
        "fuel_price": fuel_price,
    }
    extras = {
        "route_id": route_id,
        "data": data,
        "all_nodes": all_nodes,
        "package_count": package_count,
        "departure": departure,
    }

    if verbose:
        print("Route:", route_id)
        print("Station:", depot)
        print("Delivery stops:", len(customers))
        print("Total package volume:", sum(demand.values()), "cm3")
        print("Candidate fleet:", ", ".join(v["id"] for v in vehicles))
        missing_zone = sum(1 for z in zones.values() if z is None)
        if missing_zone:
            print(f"Stops with missing zone: {missing_zone}/{len(customers)} "
                  "(ignored in zone-switch factor)")

    return common, extras