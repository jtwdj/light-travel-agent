from datetime import date, time
from pathlib import Path

import pytest

from light_travel.catalog import PlaceCatalog
from light_travel.models import Activity, DayPlan, Itinerary, RouteEstimate, TravelRequest


@pytest.fixture
def place_catalog() -> PlaceCatalog:
    data_path = Path(__file__).resolve().parents[1] / "data" / "chengdu_places.json"
    return PlaceCatalog.from_json(data_path)


@pytest.fixture
def destination_catalog() -> PlaceCatalog:
    data_path = Path(__file__).resolve().parents[1] / "data" / "china_places.json"
    return PlaceCatalog.from_destination_json(data_path)


@pytest.fixture
def complete_request() -> TravelRequest:
    return TravelRequest(
        destination="Chengdu",
        start_date=date(2026, 10, 2),
        days=3,
        travelers=2,
        budget_cny=2_000,
    )


@pytest.fixture
def sample_itinerary() -> Itinerary:
    transit_route = RouteEstimate(
        origin_id="peoples_park",
        destination_id="chengdu_museum",
        mode="transit",
        distance_km=1.0,
        duration_minutes=11,
        cross_district=False,
    )
    walking_route = RouteEstimate(
        origin_id="chengdu_museum",
        destination_id="wuhou_shrine",
        mode="walking",
        distance_km=2.0,
        duration_minutes=27,
        cross_district=True,
    )
    return Itinerary(
        id="sample",
        variant="relaxed",
        days=[
            DayPlan(
                day_number=1,
                date=date(2026, 10, 2),
                intensity_score=2,
                activities=[
                    Activity(
                        id="park",
                        place_id="peoples_park",
                        start_time=time(9),
                        end_time=time(10),
                        cost_cny=50,
                        reason="sample",
                        source="test",
                    )
                ],
            ),
            DayPlan(
                day_number=2,
                date=date(2026, 10, 3),
                intensity_score=3,
                activities=[
                    Activity(
                        id="museum",
                        place_id="chengdu_museum",
                        start_time=time(9),
                        end_time=time(10),
                        cost_cny=30,
                        route_from_previous=transit_route,
                        reason="sample",
                        source="test",
                    ),
                    Activity(
                        id="shrine",
                        place_id="wuhou_shrine",
                        start_time=time(11),
                        end_time=time(12),
                        cost_cny=0,
                        route_from_previous=walking_route,
                        reason="sample",
                        source="test",
                    ),
                ],
            ),
        ],
    )
