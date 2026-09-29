from math import asin, cos, radians, sin, sqrt

from light_travel.models import Place, RouteEstimate

EARTH_RADIUS_KM = 6_371.0
SUPPORTED_MODES = {"transit", "walking"}


def estimate_route(
    origin: Place,
    destination: Place,
    mode: str = "transit",
) -> RouteEstimate:
    """Return a deterministic planning estimate, not real-time navigation."""
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"unsupported route mode: {mode}")

    distance_km = _haversine_distance_km(origin, destination)
    duration_minutes = _estimate_duration_minutes(distance_km, mode)
    return RouteEstimate(
        origin_id=origin.id,
        destination_id=destination.id,
        mode=mode,
        distance_km=distance_km,
        duration_minutes=duration_minutes,
        cross_district=origin.district != destination.district,
    )


def _haversine_distance_km(origin: Place, destination: Place) -> float:
    origin_latitude, origin_longitude = map(radians, (origin.latitude, origin.longitude))
    destination_latitude, destination_longitude = map(
        radians, (destination.latitude, destination.longitude)
    )
    latitude_delta = destination_latitude - origin_latitude
    longitude_delta = destination_longitude - origin_longitude
    haversine = sin(latitude_delta / 2) ** 2 + cos(origin_latitude) * cos(
        destination_latitude
    ) * sin(longitude_delta / 2) ** 2
    return round(2 * EARTH_RADIUS_KM * asin(sqrt(haversine)), 2)


def _estimate_duration_minutes(distance_km: float, mode: str) -> int:
    if mode == "transit":
        return max(10, round(distance_km / 22 * 60 + 8))
    return max(5, round(distance_km / 4.5 * 60))
