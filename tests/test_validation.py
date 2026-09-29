from datetime import date, time

from light_travel.models import (
    Activity,
    BudgetBreakdown,
    DayPlan,
    Itinerary,
    WeatherDay,
)
from light_travel.tools.validation import validate_plan


def _activity(activity_id, place_id, start, end, *, locked=False):
    return Activity(
        id=activity_id,
        place_id=place_id,
        start_time=start,
        end_time=end,
        cost_cny=0,
        reason="test",
        source="test",
        locked=locked,
    )


def _itinerary(*activities, day_date=date(2026, 10, 5), budget=None, intensity=2):
    return Itinerary(
        id="test-itinerary",
        variant="relaxed",
        days=[
            DayPlan(
                day_number=1,
                date=day_date,
                activities=list(activities),
                intensity_score=intensity,
            )
        ],
        budget=budget,
    )


def _weather(day_date, rain_probability=0):
    return [
        WeatherDay(
            date=day_date,
            max_temperature_c=22,
            min_temperature_c=15,
            rain_probability=rain_probability,
            weather_code=61 if rain_probability else 0,
            source="test",
        )
    ]


def _issues(itinerary, complete_request, place_catalog, weather=None):
    return validate_plan(
        itinerary,
        complete_request,
        {place.id: place for place in place_catalog.all()},
        weather or _weather(itinerary.days[0].date),
    )


def test_validator_flags_outdoor_activity_on_rainy_day(complete_request, place_catalog):
    itinerary = _itinerary(_activity("park", "peoples_park", time(9), time(10)))

    issues = _issues(itinerary, complete_request, place_catalog, _weather(date(2026, 10, 5), 80))

    assert [(issue.code, issue.day_number, issue.place_ids) for issue in issues] == [
        ("weather_conflict", 1, ["peoples_park"])
    ]


def test_validator_reports_closed_place_with_day_and_place_id(complete_request, place_catalog):
    itinerary = _itinerary(
        _activity("museum", "chengdu_museum", time(9), time(10)),
        day_date=date(2026, 10, 5),
    )

    issues = _issues(itinerary, complete_request, place_catalog)

    assert [(issue.code, issue.severity, issue.day_number, issue.place_ids) for issue in issues] == [
        ("closed_place", "error", 1, ["chengdu_museum"])
    ]


def test_validator_reports_time_overlap_with_both_places(complete_request, place_catalog):
    itinerary = _itinerary(
        _activity("park", "peoples_park", time(9), time(11)),
        _activity("alley", "kuanzhai_alley", time(10), time(12)),
    )

    issues = _issues(itinerary, complete_request, place_catalog)

    assert [(issue.code, issue.severity, issue.day_number, issue.place_ids) for issue in issues] == [
        ("time_overlap", "error", 1, ["peoples_park", "kuanzhai_alley"])
    ]


def test_validator_reports_over_budget(complete_request, place_catalog):
    budget = BudgetBreakdown(
        categories={}, total_cny=2100, remaining_cny=-100, over_budget=True
    )
    itinerary = _itinerary(_activity("park", "peoples_park", time(9), time(10)), budget=budget)

    issues = _issues(itinerary, complete_request, place_catalog)

    assert [(issue.code, issue.severity, issue.day_number, issue.place_ids) for issue in issues] == [
        ("over_budget", "error", 1, ["peoples_park"])
    ]


def test_validator_detects_a_to_b_to_a_district_backtrack(complete_request, place_catalog):
    itinerary = _itinerary(
        _activity("park", "peoples_park", time(9), time(10)),
        _activity("shrine", "wuhou_shrine", time(11), time(12)),
        _activity("alley", "kuanzhai_alley", time(13), time(14)),
    )

    issues = _issues(itinerary, complete_request, place_catalog)

    assert [(issue.code, issue.severity, issue.day_number, issue.place_ids) for issue in issues] == [
        ("cross_district_backtrack", "warning", 1, ["peoples_park", "wuhou_shrine", "kuanzhai_alley"])
    ]


def test_validator_orders_backtrack_detection_by_activity_time(complete_request, place_catalog):
    itinerary = _itinerary(
        _activity("alley", "kuanzhai_alley", time(13), time(14)),
        _activity("shrine", "wuhou_shrine", time(9), time(10)),
        _activity("park", "peoples_park", time(11), time(12)),
    )

    issues = _issues(itinerary, complete_request, place_catalog)

    assert "cross_district_backtrack" not in {issue.code for issue in issues}


def test_validator_limits_relaxed_itineraries_to_three_activities(complete_request, place_catalog):
    itinerary = _itinerary(
        _activity("park", "peoples_park", time(8), time(9)),
        _activity("alley", "kuanzhai_alley", time(9), time(10)),
        _activity("shrine", "wuhou_shrine", time(10), time(11)),
        _activity("jinli", "jinli", time(11), time(12)),
    )

    issues = _issues(itinerary, complete_request, place_catalog)

    assert any(issue.code == "too_many_activities" and issue.day_number == 1 for issue in issues)


def test_validator_limits_senior_daily_intensity(complete_request, place_catalog):
    senior_request = complete_request.model_copy(update={"companions": ["senior"]})
    itinerary = _itinerary(
        _activity("park", "peoples_park", time(9), time(10)), intensity=6
    )

    issues = _issues(itinerary, senior_request, place_catalog)

    assert [(issue.code, issue.severity, issue.day_number, issue.place_ids) for issue in issues] == [
        ("senior_intensity", "warning", 1, ["peoples_park"])
    ]


def test_validator_flags_missing_or_unlocked_requested_lock(complete_request, place_catalog):
    locked_request = complete_request.model_copy(update={"locked_place_ids": {"peoples_park"}})
    itinerary = _itinerary(_activity("park", "peoples_park", time(9), time(10)))

    issues = _issues(itinerary, locked_request, place_catalog)

    assert [(issue.code, issue.severity, issue.day_number, issue.place_ids) for issue in issues] == [
        ("locked_item_changed", "error", 1, ["peoples_park"])
    ]


def test_validator_sorts_errors_before_warnings(complete_request, place_catalog):
    budget = BudgetBreakdown(
        categories={}, total_cny=2100, remaining_cny=-100, over_budget=True
    )
    itinerary = _itinerary(
        _activity("park", "peoples_park", time(9), time(11)),
        _activity("alley", "kuanzhai_alley", time(10), time(12)),
        budget=budget,
    )

    issues = _issues(itinerary, complete_request, place_catalog, _weather(date(2026, 10, 5), 80))

    assert [issue.severity for issue in issues] == sorted(
        (issue.severity for issue in issues), key=lambda severity: severity != "error"
    )
