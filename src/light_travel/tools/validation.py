"""Deterministic validation of planned itineraries against user constraints."""

from datetime import time

from light_travel.models import Itinerary, Place, PlanIssue, TravelRequest, WeatherDay

RAIN_CONFLICT_THRESHOLD = 60
SENIOR_INTENSITY_LIMIT = 5
ACTIVITY_LIMITS = {"relaxed": 3, "rich": 4}
SENIOR_COMPANION_MARKERS = {"senior", "elder", "parent", "老人", "长辈", "父母"}


def validate_plan(
    itinerary: Itinerary,
    request: TravelRequest,
    places: dict[str, Place],
    weather: list[WeatherDay],
) -> list[PlanIssue]:
    """Return deterministic itinerary issues with all errors before warnings."""
    issues: list[PlanIssue] = []
    weather_by_date = {day.date: day for day in weather}

    for day in itinerary.days:
        issues.extend(_closed_place_issues(day, places))
        issues.extend(_time_overlap_issues(day))
        issues.extend(_backtrack_issues(day, places))
        issues.extend(_activity_count_issues(day, itinerary.variant))
        issues.extend(_senior_intensity_issues(day, request))
        issues.extend(_weather_issues(day, places, weather_by_date))

    issues.extend(_budget_issues(itinerary))
    issues.extend(_locked_item_issues(itinerary, request))
    return sorted(issues, key=lambda issue: issue.severity != "error")


def _closed_place_issues(day, places: dict[str, Place]) -> list[PlanIssue]:
    issues = []
    for activity in day.activities:
        place = places.get(activity.place_id)
        if place is None:
            continue
        is_open = (
            day.date.weekday() in place.open_weekdays
            and activity.start_time >= _as_time(place.open_time)
            and activity.end_time <= _as_time(place.close_time)
        )
        if not is_open:
            issues.append(
                PlanIssue(
                    code="closed_place",
                    severity="error",
                    message="Activity is scheduled outside the place opening hours.",
                    day_number=day.day_number,
                    place_ids=[place.id],
                )
            )
    return issues


def _time_overlap_issues(day) -> list[PlanIssue]:
    activities = sorted(day.activities, key=lambda activity: activity.start_time)
    issues = []
    for index, activity in enumerate(activities):
        for later in activities[index + 1 :]:
            if later.start_time >= activity.end_time:
                break
            issues.append(
                PlanIssue(
                    code="time_overlap",
                    severity="error",
                    message="Activities overlap in time.",
                    day_number=day.day_number,
                    place_ids=[activity.place_id, later.place_id],
                )
            )
    return issues


def _backtrack_issues(day, places: dict[str, Place]) -> list[PlanIssue]:
    activities = sorted(
        (activity for activity in day.activities if activity.place_id in places),
        key=lambda activity: activity.start_time,
    )
    districts = [places[activity.place_id].district for activity in activities]
    issues = []
    for index, district in enumerate(districts[2:], start=2):
        prior_index = districts[: index - 1].index(district) if district in districts[: index - 1] else None
        if prior_index is not None and district != districts[index - 1]:
            issues.append(
                PlanIssue(
                    code="cross_district_backtrack",
                    severity="warning",
                    message="The route returns to a district already visited that day.",
                    day_number=day.day_number,
                    place_ids=[activity.place_id for activity in activities[prior_index : index + 1]],
                )
            )
    return issues


def _activity_count_issues(day, variant: str) -> list[PlanIssue]:
    if len(day.activities) <= ACTIVITY_LIMITS[variant]:
        return []
    return [
        PlanIssue(
            code="too_many_activities",
            severity="warning",
            message="The day has more activities than this itinerary variant allows.",
            day_number=day.day_number,
            place_ids=[activity.place_id for activity in day.activities],
        )
    ]


def _senior_intensity_issues(day, request: TravelRequest) -> list[PlanIssue]:
    if not _has_senior_companion(request) or day.intensity_score <= SENIOR_INTENSITY_LIMIT:
        return []
    return [
        PlanIssue(
            code="senior_intensity",
            severity="warning",
            message="Daily intensity exceeds the senior-companion limit.",
            day_number=day.day_number,
            place_ids=[activity.place_id for activity in day.activities],
        )
    ]


def _weather_issues(day, places: dict[str, Place], weather_by_date: dict) -> list[PlanIssue]:
    forecast = weather_by_date.get(day.date)
    if forecast is None or forecast.rain_probability < RAIN_CONFLICT_THRESHOLD:
        return []
    outdoor_place_ids = [
        activity.place_id
        for activity in day.activities
        if (place := places.get(activity.place_id)) is not None and not place.indoor
    ]
    if not outdoor_place_ids:
        return []
    return [
        PlanIssue(
            code="weather_conflict",
            severity="warning",
            message="Rain is likely during outdoor activities.",
            day_number=day.day_number,
            place_ids=outdoor_place_ids,
        )
    ]


def _budget_issues(itinerary: Itinerary) -> list[PlanIssue]:
    if itinerary.budget is None or not itinerary.budget.over_budget:
        return []
    return [
        PlanIssue(
            code="over_budget",
            severity="error",
            message="The itinerary exceeds the requested budget.",
            day_number=day.day_number,
            place_ids=[activity.place_id for activity in day.activities],
        )
        for day in itinerary.days
    ]


def _locked_item_issues(itinerary: Itinerary, request: TravelRequest) -> list[PlanIssue]:
    issues = []
    for place_id in sorted(request.locked_place_ids):
        matching_activities = [
            (day, activity)
            for day in itinerary.days
            for activity in day.activities
            if activity.place_id == place_id
        ]
        if any(activity.locked for _, activity in matching_activities):
            continue
        day_number = matching_activities[0][0].day_number if matching_activities else None
        issues.append(
            PlanIssue(
                code="locked_item_changed",
                severity="error",
                message="A requested locked place is missing or no longer locked.",
                day_number=day_number,
                place_ids=[place_id],
            )
        )
    return issues


def _as_time(value: str) -> time:
    return time.fromisoformat(value)


def _has_senior_companion(request: TravelRequest) -> bool:
    return any(companion.casefold() in SENIOR_COMPANION_MARKERS for companion in request.companions)
