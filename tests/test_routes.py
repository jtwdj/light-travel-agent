import pytest

from light_travel.tools.routes import estimate_route


def test_route_is_symmetric_and_reports_cross_district(place_catalog):
    origin = place_catalog.get("peoples_park")
    destination = place_catalog.get("chengdu_museum")

    forward = estimate_route(origin, destination)
    reverse = estimate_route(destination, origin)

    assert forward.origin_id == origin.id
    assert forward.destination_id == destination.id
    assert forward.distance_km == reverse.distance_km
    assert forward.duration_minutes > 0
    assert forward.cross_district is False


def test_route_uses_mode_specific_duration_and_district_flag(place_catalog):
    origin = place_catalog.get("peoples_park")
    destination = place_catalog.get("wuhou_shrine")

    transit = estimate_route(origin, destination)
    walking = estimate_route(origin, destination, mode="walking")

    assert transit.mode == "transit"
    assert walking.mode == "walking"
    assert transit.distance_km == walking.distance_km == 1.53
    assert transit.duration_minutes == 12
    assert walking.duration_minutes == 20
    assert transit.cross_district is True


def test_route_applies_minimum_duration_for_identical_coordinates(place_catalog):
    place = place_catalog.get("peoples_park")

    transit = estimate_route(place, place)
    walking = estimate_route(place, place, mode="walking")

    assert transit.distance_km == walking.distance_km == 0.0
    assert transit.duration_minutes == 10
    assert walking.duration_minutes == 5


def test_route_rejects_unknown_mode(place_catalog):
    place = place_catalog.get("peoples_park")

    with pytest.raises(ValueError, match="unsupported route mode"):
        estimate_route(place, place, mode="driving")
