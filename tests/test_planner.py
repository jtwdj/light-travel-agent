from datetime import date, time, timedelta
from itertools import pairwise

import pytest

from light_travel.catalog import PlaceCatalog
from light_travel.models import (
    Activity,
    DayPlan,
    Itinerary,
    Place,
    PlanIssue,
    ReplanRequest,
    WeatherDay,
)
from light_travel.planner import CandidatePlanner
from light_travel.tools.routes import estimate_route
from light_travel.tools.validation import validate_plan


def place(place_id, **changes):
    values = {
        "id": place_id,
        "name": place_id,
        "district": "A",
        "latitude": 30.65,
        "longitude": 104.06,
        "indoor": True,
        "tags": ["culture"],
        "open_weekdays": list(range(7)),
        "open_time": "09:00",
        "close_time": "20:00",
        "cost_cny": 10,
        "duration_minutes": 60,
        "intensity": "low",
        "source": "test catalog",
    }
    values.update(changes)
    return Place(**values)


def forecast(request, probability=0):
    return [
        WeatherDay(
            date=request.start_date + timedelta(days=offset),
            rain_probability=probability,
            weather_code=0,
            max_temperature_c=25,
            min_temperature_c=18,
            source="test",
        )
        for offset in range(request.days)
    ]


@pytest.fixture
def planner(place_catalog):
    return CandidatePlanner(place_catalog)


def test_builds_distinct_deterministic_candidates(planner, complete_request):
    candidates = planner.build_candidates(complete_request, forecast(complete_request))
    assert [item.variant for item in candidates] == ["relaxed", "rich"]
    selections = [[a.place_id for d in c.days for a in d.activities] for c in candidates]
    assert selections[0] != selections[1]
    assert candidates == planner.build_candidates(complete_request, forecast(complete_request))
    assert all(len(c.days) == complete_request.days for c in candidates)


def test_builds_open_feasible_unique_routes_and_reserves_lunch(
    planner, place_catalog, complete_request
):
    weather = forecast(complete_request)
    for candidate in planner.build_candidates(complete_request, weather):
        assert not validate_plan(
            candidate, complete_request, {p.id: p for p in place_catalog.all()}, weather
        )
        ids = [a.place_id for d in candidate.days for a in d.activities]
        assert len(ids) == len(set(ids))
        for day in candidate.days:
            assert len(day.activities) <= (3 if candidate.variant == "relaxed" else 4)
            for index, activity in enumerate(day.activities):
                assert activity.end_time <= time(12) or activity.start_time >= time(13)
                assert activity.source == place_catalog.get(activity.place_id).source
                assert activity.reason
                if index == 0:
                    assert activity.route_from_previous is None
                else:
                    previous = day.activities[index - 1]
                    route = activity.route_from_previous
                    assert route == estimate_route(
                        place_catalog.get(previous.place_id), place_catalog.get(activity.place_id)
                    )
                    gap = minutes(activity.start_time) - minutes(previous.end_time)
                    if previous.end_time <= time(12) and activity.start_time >= time(13):
                        gap -= 60
                    assert gap >= route.duration_minutes


def minutes(value):
    return value.hour * 60 + value.minute


@pytest.mark.parametrize("companion", ["senior", "parent", "父母"])
def test_senior_companion_limits_both_variants(planner, complete_request, companion):
    complete_request.companions = [companion]
    for candidate in planner.build_candidates(complete_request, forecast(complete_request)):
        assert all(day.intensity_score <= 5 for day in candidate.days)


def test_rain_filters_outdoor_places_and_explains_shortage(complete_request):
    catalog = PlaceCatalog([place("outdoor", indoor=False), place("indoor")])
    for candidate in CandidatePlanner(catalog).build_candidates(
        complete_request, forecast(complete_request, 90)
    ):
        assert [a.place_id for d in candidate.days for a in d.activities] == ["indoor"]
        assert candidate.warnings


def test_opening_weekdays_and_times_are_honored(complete_request):
    complete_request.start_date = date(2026, 10, 5)  # Monday
    catalog = PlaceCatalog(
        [
            place("closed_monday", open_weekdays=[1, 2, 3, 4, 5, 6]),
            place("too_short", open_time="09:00", close_time="09:30"),
            place("afternoon", open_time="14:00", close_time="16:00"),
        ]
    )
    for candidate in CandidatePlanner(catalog).build_candidates(complete_request, []):
        assert all(a.place_id != "closed_monday" for a in candidate.days[0].activities)
        assert all(a.place_id != "too_short" for d in candidate.days for a in d.activities)
        afternoon = next(
            a for d in candidate.days for a in d.activities if a.place_id == "afternoon"
        )
        assert afternoon.start_time >= time(14)
        assert afternoon.end_time <= time(16)


def test_interests_rank_places_and_districts_stay_grouped(complete_request):
    complete_request.interests = ["food"]
    catalog = PlaceCatalog(
        [
            place("a_unmatched"),
            place("b_food", tags=["food"], district="B"),
            place("c_food", tags=["food"], district="A"),
            place("d_same", district="B"),
            place("e_same", district="B"),
            place("f_same", district="B"),
        ]
    )
    candidate = CandidatePlanner(catalog).build_candidates(complete_request, [])[1]
    assert candidate.days[0].activities[0].place_id == "b_food"
    assert [catalog.get(a.place_id).district for a in candidate.days[0].activities] == ["B"] * 4


def test_relaxed_pace_reduces_density_and_adds_rest(complete_request):
    catalog = PlaceCatalog([place(str(i)) for i in range(20)])
    planner = CandidatePlanner(catalog)
    balanced = planner.build_candidates(complete_request, [])
    complete_request.pace = "relaxed"
    relaxed = planner.build_candidates(complete_request, [])
    assert all(
        len(a.days[0].activities) < len(b.days[0].activities) for a, b in zip(relaxed, balanced)
    )
    for candidate in relaxed:
        previous, following = candidate.days[0].activities[:2]
        gap = minutes(following.start_time) - minutes(previous.end_time)
        assert gap >= following.route_from_previous.duration_minutes + 15


def test_exclusions_required_places_locks_and_return_time(complete_request):
    catalog = PlaceCatalog([place(str(i)) for i in range(12)])
    complete_request.excluded_places = ["0"]
    complete_request.must_visit = ["10"]
    complete_request.locked_place_ids = {"11"}
    complete_request.return_time = time(10)
    for candidate in CandidatePlanner(catalog).build_candidates(complete_request, []):
        activities = [a for d in candidate.days for a in d.activities]
        assert "0" not in {a.place_id for a in activities}
        assert {"10", "11"} <= {a.place_id for a in activities}
        assert next(a for a in activities if a.place_id == "11").locked
        assert all(a.end_time <= time(10) for a in candidate.days[-1].activities)


def test_empty_catalog_and_missing_required_place_warn(complete_request):
    complete_request.must_visit = ["missing"]
    for candidate in CandidatePlanner(PlaceCatalog([])).build_candidates(complete_request, []):
        assert all(not day.activities for day in candidate.days)
        assert any("missing" in warning for warning in candidate.warnings)


def test_missing_dates_fail_clearly(planner, complete_request):
    complete_request.start_date = None
    with pytest.raises(ValueError, match="start_date"):
        planner.build_candidates(complete_request, [])


def activity(place_id, start=9, end=10, locked=False):
    return Activity(
        id=place_id,
        place_id=place_id,
        start_time=time(start),
        end_time=time(end),
        cost_cny=10,
        reason="original",
        source="test catalog",
        locked=locked,
    )


def itinerary(request, activities):
    return Itinerary(
        id="original",
        variant="relaxed",
        days=[
            DayPlan(
                day_number=1,
                date=request.start_date,
                activities=activities,
                intensity_score=len(activities),
            ),
            DayPlan(
                day_number=2,
                date=request.start_date + timedelta(days=1),
                activities=[],
                intensity_score=0,
            ),
        ],
    )


def issue(code, place_ids, day=1):
    return PlanIssue(
        code=code, severity="warning", message="test issue", place_ids=place_ids, day_number=day
    )


def test_revision_replaces_only_affected_unlocked_activity(complete_request):
    catalog = PlaceCatalog(
        [
            place("keep"),
            place("wet", indoor=False),
            place("replacement", tags=["food"]),
            place("other"),
        ]
    )
    complete_request.interests = ["food"]
    original = itinerary(complete_request, [activity("keep", locked=True), activity("wet", 14, 15)])
    before = original.model_dump()
    revised = CandidatePlanner(catalog).revise(
        original, [issue("weather_conflict", ["wet"])], complete_request
    )
    assert original.model_dump() == before
    assert revised.days[0].activities[0] == original.days[0].activities[0]
    assert revised.days[1] == original.days[1]
    replacement = revised.days[0].activities[1]
    assert replacement.place_id == "replacement"
    assert replacement.route_from_previous.origin_id == "keep"
    assert replacement.cost_cny == catalog.get("replacement").cost_cny


@pytest.mark.parametrize("lock_type", ["activity", "request"])
def test_revision_preserves_locks(complete_request, lock_type):
    catalog = PlaceCatalog([place("wet", indoor=False), place("dry")])
    original = itinerary(complete_request, [activity("wet", locked=lock_type == "activity")])
    if lock_type == "request":
        complete_request.locked_place_ids = {"wet"}
    revised = CandidatePlanner(catalog).revise(
        original, [issue("weather_conflict", ["wet"])], complete_request
    )
    assert revised.days == original.days
    assert revised.warnings


def test_revision_does_not_change_unaffected_successor(complete_request):
    catalog = PlaceCatalog([place("wet", indoor=False), place("keep"), place("dry")])
    original = itinerary(complete_request, [activity("wet"), activity("keep", 14, 15)])
    revised = CandidatePlanner(catalog).revise(
        original, [issue("weather_conflict", ["wet"])], complete_request
    )
    assert revised.days == original.days
    assert revised.warnings


def test_revision_requires_open_cheaper_and_fitting_replacement(complete_request):
    catalog = PlaceCatalog(
        [
            place("expensive", cost_cny=100),
            place("closed", cost_cny=0, open_weekdays=[]),
            place("long", cost_cny=0, duration_minutes=600),
            place("cheap", cost_cny=5),
        ]
    )
    original = itinerary(complete_request, [activity("expensive", 16, 17)])
    original.days[0].activities[0].cost_cny = 100
    revised = CandidatePlanner(catalog).revise(
        original, [issue("over_budget", ["expensive"])], complete_request
    )
    assert revised.days[0].activities[0].place_id == "cheap"


def test_revision_unresolvable_issue_retains_plan_and_warns(complete_request):
    catalog = PlaceCatalog([place("wet", indoor=False)])
    original = itinerary(complete_request, [activity("wet")])
    revised = CandidatePlanner(catalog).revise(
        original, [issue("weather_conflict", ["wet"])], complete_request
    )
    assert revised.days == original.days
    assert revised.warnings


def test_revision_combines_issues_and_never_revisits_one_target(complete_request):
    catalog = PlaceCatalog(
        [
            place("wet", indoor=False, cost_cny=100),
            place("costly", cost_cny=150),
            place("cheap", cost_cny=5),
        ]
    )
    original = itinerary(complete_request, [activity("wet")])
    original.days[0].activities[0].cost_cny = 100
    revised = CandidatePlanner(catalog).revise(
        original,
        [issue("weather_conflict", ["wet"]), issue("over_budget", ["wet"])],
        complete_request,
    )
    assert revised.days[0].activities[0].place_id == "cheap"


def test_intensive_pace_reduces_rest_but_senior_rest_takes_precedence(complete_request):
    planner = CandidatePlanner(PlaceCatalog([place(str(i)) for i in range(20)]))
    balanced = planner.build_candidates(complete_request, [])
    complete_request.pace = "intensive"
    intensive = planner.build_candidates(complete_request, [])
    for ordinary, fast in zip(balanced, intensive):
        assert fast.days[0].activities[1].start_time < ordinary.days[0].activities[1].start_time
    complete_request.companions = ["senior"]
    senior = planner.build_candidates(complete_request, [])
    for candidate in senior:
        first, second = candidate.days[0].activities[:2]
        assert minutes(second.start_time) - minutes(first.end_time) >= 30


def test_revision_day_scope_is_preserved_even_with_duplicate_activity_ids(complete_request):
    catalog = PlaceCatalog([place("wet", indoor=False), place("dry")])
    original = itinerary(complete_request, [activity("wet")])
    original.days[1].activities = [activity("wet")]
    original.days[1].intensity_score = 1
    revised = CandidatePlanner(catalog).revise(
        original, [issue("weather_conflict", ["wet"], day=2)], complete_request
    )
    assert revised.days[0] == original.days[0]
    assert revised.days[1].activities[0].place_id == "dry"


def test_revision_warns_for_issues_without_existing_targets(complete_request):
    original = itinerary(complete_request, [])
    revised = CandidatePlanner(PlaceCatalog([])).revise(
        original, [issue("locked_item_changed", ["missing"], day=None)], complete_request
    )
    assert revised.days == original.days
    assert any("missing" in warning for warning in revised.warnings)


def test_local_replan_preserves_locked_activity_and_reports_diff(complete_request):
    catalog = PlaceCatalog(
        [place("panda", indoor=False), place("park", indoor=False), place("new-indoor", tags=["culture"])]
    )
    selected = Itinerary(
        id="selected",
        variant="relaxed",
        days=[
            DayPlan(
                day_number=1,
                date=complete_request.start_date,
                activities=[],
                intensity_score=0,
            ),
            DayPlan(
                day_number=2,
                date=complete_request.start_date + timedelta(days=1),
                activities=[],
                intensity_score=0,
            ),
            DayPlan(
                day_number=3,
                date=complete_request.start_date + timedelta(days=2),
                activities=[
                    activity("panda", locked=True),
                    activity("park", 11, 12),
                ],
                intensity_score=2,
            ),
        ],
    )
    weather = forecast(complete_request, 90)
    updated = CandidatePlanner(catalog).replan_affected_scope(
        selected,
        ReplanRequest(reason="rain", affected_days=[3], require_indoor=True),
        complete_request,
        weather,
    )
    assert updated.activity_by_id("panda") == selected.activity_by_id("panda")
    assert updated.diff is not None
    assert updated.diff.changed_days == [3]
    assert updated.diff.removed_activity_ids == ["park"]
    assert updated.diff.added_activity_ids


def test_rain_does_not_replace_an_indoor_visit(complete_request):
    catalog = PlaceCatalog([place("museum"),place("new-indoor",tags=["culture"])])
    original = itinerary(complete_request,[activity("museum")])
    updated = CandidatePlanner(catalog).replan_affected_scope(
        original,ReplanRequest(reason="rain",affected_days=[1,2,3],require_indoor=True),
        complete_request,forecast(complete_request,90),
    )
    assert updated.days == original.days
    assert updated.diff.changed_days == []


def test_revision_updates_routes_only_within_affected_unlocked_group(complete_request):
    catalog = PlaceCatalog(
        [place("wet1", indoor=False), place("wet2", indoor=False), place("dry1"), place("dry2")]
    )
    original = itinerary(complete_request, [activity("wet1"), activity("wet2", 14, 15)])
    revised = CandidatePlanner(catalog).revise(
        original, [issue("weather_conflict", ["wet1", "wet2"])], complete_request
    )
    first, second = revised.days[0].activities
    assert first.place_id == "dry1"
    assert second.place_id == "dry2"
    assert second.route_from_previous == estimate_route(catalog.get("dry1"), catalog.get("dry2"))
    assert revised.days[0].intensity_score == 2


def test_revision_preserves_affected_locked_successor(complete_request):
    catalog = PlaceCatalog(
        [place("wet1", indoor=False), place("wet2", indoor=False), place("dry1"), place("dry2")]
    )
    original = itinerary(
        complete_request, [activity("wet1"), activity("wet2", 14, 15, locked=True)]
    )
    revised = CandidatePlanner(catalog).revise(
        original, [issue("weather_conflict", ["wet1", "wet2"])], complete_request
    )
    assert revised.days == original.days


def test_revision_no_issues_returns_an_equal_independent_copy(complete_request):
    original = itinerary(complete_request, [activity("keep")])
    revised = CandidatePlanner(PlaceCatalog([place("keep")])).revise(original, [], complete_request)
    assert revised == original
    assert revised is not original
    assert revised.days[0].activities[0] is not original.days[0].activities[0]


def test_senior_limit_uses_catalog_intensity_and_excludes_high_intensity(complete_request):
    complete_request.companions = ["senior"]
    catalog = PlaceCatalog(
        [place(str(i), intensity="medium") for i in range(12)] + [place("high", intensity="high")]
    )
    for candidate in CandidatePlanner(catalog).build_candidates(complete_request, []):
        for day in candidate.days:
            assert len(day.activities) == 2
            assert day.intensity_score == 4
            assert all(a.place_id != "high" for a in day.activities)


def test_injected_routes_are_used_and_do_not_consume_lunch(complete_request):
    catalog = PlaceCatalog([place(str(i), duration_minutes=150) for i in range(10)])

    def slow_route(origin, destination):
        return estimate_route(origin, destination).model_copy(update={"duration_minutes": 65})

    for candidate in CandidatePlanner(catalog, route_tool=slow_route).build_candidates(
        complete_request, []
    ):
        first, second = candidate.days[0].activities[:2]
        assert second.route_from_previous.duration_minutes == 65
        assert second.start_time >= time(13, 40)
        assert minutes(second.start_time) - minutes(first.end_time) >= 65 + 60


@pytest.mark.parametrize("lock_first", [False, True])
def test_senior_revision_allows_several_incremental_reductions(complete_request, lock_first):
    complete_request.companions = ["senior"]
    catalog = PlaceCatalog(
        [place(f"medium{i}", intensity="medium") for i in range(4)]
        + [place(f"low{i}") for i in range(3)]
    )
    activities = [
        activity(f"medium{i}", start, start + 1) for i, start in enumerate([9, 11, 14, 16])
    ]
    activities[0].locked = lock_first
    for previous, following in pairwise(activities):
        following.route_from_previous = estimate_route(
            catalog.get(previous.place_id), catalog.get(following.place_id)
        )
    original = itinerary(complete_request, activities)
    original.variant = "rich"
    original.days[0].intensity_score = 8
    before = original.model_copy(deep=True)
    revised = CandidatePlanner(catalog).revise(
        original, [issue("senior_intensity", [a.place_id for a in activities])], complete_request
    )
    assert revised.days[0].intensity_score == 5
    assert sum(a.place_id.startswith("low") for a in revised.days[0].activities) == 3
    assert revised.days[1] == original.days[1]
    assert original == before
    if lock_first:
        assert revised.days[0].activities[0] == original.days[0].activities[0]
    else:
        assert not revised.warnings
    for previous, following in pairwise(revised.days[0].activities):
        assert following.route_from_previous == estimate_route(
            catalog.get(previous.place_id), catalog.get(following.place_id)
        )
    assert not validate_plan(revised, complete_request, {p.id: p for p in catalog.all()}, [])


@pytest.mark.parametrize("inventory_size", [0, 1])
def test_collapsed_candidates_explicitly_warn_that_distinct_alternatives_are_unavailable(
    complete_request, inventory_size
):
    catalog = PlaceCatalog([place(str(i)) for i in range(inventory_size)])
    candidates = CandidatePlanner(catalog).build_candidates(complete_request, [])
    for candidate in candidates:
        assert any(
            "distinct alternatives could not be produced" in warning.lower()
            for warning in candidate.warnings
        )
        assert len([a for d in candidate.days for a in d.activities]) == inventory_size


def test_distinct_candidates_do_not_report_collapsed_alternatives(planner, complete_request):
    assert all(
        not any(
            "distinct alternatives could not be produced" in warning.lower()
            for warning in candidate.warnings
        )
        for candidate in planner.build_candidates(complete_request, [])
    )


@pytest.mark.parametrize(
    "blocker, expected",
    [
        ("unsupported", "unsupported issue: too_many_activities"),
        ("locked", "locked/protected activity"),
        ("successor", "protected/unaffected successor keep"),
    ],
)
def test_revision_warnings_identify_the_specific_blocker(complete_request, blocker, expected):
    catalog = PlaceCatalog([place("wet", indoor=False), place("keep"), place("dry")])
    activities = [activity("wet", locked=blocker == "locked")]
    if blocker == "successor":
        activities.append(activity("keep", 14, 15))
    original = itinerary(complete_request, activities)
    code = "too_many_activities" if blocker == "unsupported" else "weather_conflict"
    revised = CandidatePlanner(catalog).revise(original, [issue(code, ["wet"])], complete_request)
    assert revised.days == original.days
    assert any(expected in warning for warning in revised.warnings)
