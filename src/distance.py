
import math


def _validate_coordinate(coordinate):
    try:
        latitude, longitude = coordinate
        latitude = float(latitude)
        longitude = float(longitude)
    except (TypeError, ValueError) as exc:
        raise ValueError("A coordinate must contain numeric latitude and longitude") from exc

    if not math.isfinite(latitude) or not math.isfinite(longitude):
        raise ValueError("Latitude and longitude must be finite numbers")
    if not -90 <= latitude <= 90:
        raise ValueError(f"Latitude is outside [-90, 90]: {latitude}")
    if not -180 <= longitude <= 180:
        raise ValueError(f"Longitude is outside [-180, 180]: {longitude}")

    return latitude, longitude


def get_coordinates(stop):
    # Read coordinates from the stop data.
    if "lat" in stop and "lng" in stop:
        return float(stop["lat"]), float(stop["lng"])

    # Station coordinates may be stored inside a nested object.
    for value in stop.values():
        if isinstance(value, dict) and "lat" in value and "lng" in value:
            return float(value["lat"]), float(value["lng"])

    raise ValueError("Coordinates not found for a stop")


def calculate_distance(a, b):
    # Calculate straight-line distance using the Haversine formula.
    lat1, lon1 = map(math.radians, _validate_coordinate(a))
    lat2, lon2 = map(math.radians, _validate_coordinate(b))

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    x = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2)
        * math.sin(dlon / 2) ** 2
    )
    # Floating-point rounding can put the Haversine term just outside [0, 1].
    x = min(1.0, max(0.0, x))

    return 6371 * 2 * math.atan2(math.sqrt(x), math.sqrt(1 - x))


def build_distance_matrix(stops):
    # Calculate distance between every pair of stops.
    coordinates = {
        stop_id: get_coordinates(info)
        for stop_id, info in stops.items()
    }

    return {
        i: {
            j: round(calculate_distance(a, b), 3)
            for j, b in coordinates.items()
        }
        for i, a in coordinates.items()
    }
