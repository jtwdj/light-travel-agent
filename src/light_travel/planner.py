"""Deterministic candidate construction and one-pass, local issue revision."""

from collections.abc import Callable
from datetime import date, time, timedelta

from light_travel.catalog import PlaceCatalog
from light_travel.models import (
    Activity,
    DayPlan,
    Itinerary,
    ItineraryDiff,
    Place,
    PlanIssue,
    ReplanRequest,
    RouteEstimate,
    TravelRequest,
    WeatherDay,
)
from light_travel.tools.budget import calculate_budget
from light_travel.tools.routes import estimate_route
from light_travel.tools.validation import (
    ACTIVITY_LIMITS,
    RAIN_CONFLICT_THRESHOLD,
    SENIOR_COMPANION_MARKERS,
    SENIOR_INTENSITY_LIMIT,
)

INTENSITY_POINTS = {"low": 1, "medium": 2, "high": 3}
LUNCH_START, LUNCH_END = 12 * 60, 13 * 60
REVISION_CODES = {
    "weather_conflict",
    "closed_place",
    "over_budget",
    "senior_intensity",
    "time_overlap",
    "cross_district_backtrack",
}
RouteTool = Callable[[Place, Place], RouteEstimate]


class CandidatePlanner:
    """Use catalog facts only; budget calculation and revision loops belong to workflow."""

    def __init__(self, catalog: PlaceCatalog, route_tool: RouteTool = estimate_route):
        self.catalog = catalog
        self.route_tool = route_tool

    def build_candidates(
        self, request: TravelRequest, weather: list[WeatherDay]
    ) -> list[Itinerary]:
        if request.start_date is None or request.days is None:
            raise ValueError("start_date and days are required to build candidates")
        forecasts = {item.date: item for item in weather}
        candidates = [self._build(request, forecasts, variant) for variant in ("relaxed", "rich")]
        schedules = [
            [
                (day.date, [(a.place_id, a.start_time, a.end_time) for a in day.activities])
                for day in candidate.days
            ]
            for candidate in candidates
        ]
        if schedules[0] == schedules[1]:
            for candidate in candidates:
                candidate.warnings.append(
                    "Distinct alternatives could not be produced with the available places "
                    "and current constraints; both variants have the same schedule."
                )
        return candidates

    def _build(self, request, forecasts, variant):
        days, warnings, used = [], [], set()
        limit = ACTIVITY_LIMITS[variant] - (request.pace == "relaxed")
        for offset in range(request.days):
            visit_date = request.start_date + timedelta(days=offset)
            forecast = forecasts.get(visit_date)
            rainy = forecast is not None and forecast.rain_probability >= RAIN_CONFLICT_THRESHOLD
            day = DayPlan(day_number=offset + 1, date=visit_date, activities=[], intensity_score=0)
            districts = []
            while len(day.activities) < limit:
                previous = self.catalog.get(day.activities[-1].place_id) if day.activities else None
                pool = [
                    p
                    for p in self.catalog.all()
                    if p.id not in used
                    and self._eligible(p, request, visit_date, rainy)
                    and (p.district not in districts or p.district == districts[-1])
                ]
                pool.sort(
                    key=lambda p: (
                        not self._required(p, request),
                        previous is not None and p.district != previous.district,
                        self._rank(p, request, variant),
                    )
                )
                for candidate in pool:
                    score = day.intensity_score + INTENSITY_POINTS[candidate.intensity]
                    if score > self._intensity_limit(request):
                        continue
                    route = self.route_tool(previous, candidate) if previous else None
                    earliest = 9 * 60
                    if day.activities:
                        earliest = _after_gap(
                            _minutes(day.activities[-1].end_time),
                            route.duration_minutes + self._rest(request, variant),
                        )
                    slot = _slot(
                        candidate, earliest, self._deadline(request, variant, day.day_number)
                    )
                    if slot is None:
                        continue
                    day.activities.append(
                        self._activity(
                            candidate,
                            slot,
                            route,
                            request,
                            f"{variant}-{day.day_number}-{candidate.id}",
                        )
                    )
                    day.intensity_score = score
                    used.add(candidate.id)
                    if not districts or candidate.district != districts[-1]:
                        districts.append(candidate.district)
                    break
                else:
                    break
            if len(day.activities) < limit:
                warnings.append(
                    f"Day {day.day_number}: only {len(day.activities)} compatible "
                    "activities available; consider relaxing constraints."
                )
            days.append(day)
        for requested in sorted(set(request.must_visit) | request.locked_place_ids):
            if not any(p.id in used and requested in (p.id, p.name) for p in self.catalog.all()):
                warnings.append(
                    f"Required place {requested} could not be scheduled; "
                    "check availability or relax constraints."
                )
        return Itinerary(
            id=f"{variant}-{request.start_date.isoformat()}",
            variant=variant,
            days=days,
            warnings=warnings,
        )

    def revise(
        self, itinerary: Itinerary, issues: list[PlanIssue], request: TravelRequest
    ) -> Itinerary:
        """Make one bounded pass. Never mutate input, locked, or unaffected activities.

        Route metadata belongs to the destination activity. A predecessor cannot be
        replaced if its successor is protected, because that would leave a stale route.
        Unresolvable constraints remain visible for the workflow's next validation.
        """
        revised = itinerary.model_copy(deep=True)
        targets = {}
        matched_issues = set()
        for day in revised.days:
            for activity in day.activities:
                matches = [
                    (index, issue)
                    for index, issue in enumerate(issues)
                    if issue.day_number in (None, day.day_number)
                    and activity.place_id in issue.place_ids
                ]
                if matches:
                    targets[(day.day_number, activity.id)] = {issue.code for _, issue in matches}
                    matched_issues.update(index for index, _ in matches)
        for index, issue in enumerate(issues):
            if index not in matched_issues:
                message = (
                    f"Cannot revise {issue.code}: no matching activity for "
                    f"{', '.join(issue.place_ids) or 'unspecified places'}."
                )
                if message not in revised.warnings:
                    revised.warnings.append(message)
        mutable = {
            (d.day_number, a.id)
            for d in revised.days
            for a in d.activities
            if (d.day_number, a.id) in targets and not self._protected(a, request)
        }
        used = {a.place_id for d in revised.days for a in d.activities}
        changed = False
        for day in revised.days:
            for index, original in enumerate(list(day.activities)):
                key = (day.day_number, original.id)
                codes = targets.get(key, set())
                if (
                    "senior_intensity" in codes
                    and self._day_intensity(day) <= SENIOR_INTENSITY_LIMIT
                ):
                    codes = codes - {"senior_intensity"}
                if not codes:
                    continue
                successor = day.activities[index + 1] if index + 1 < len(day.activities) else None
                if unsupported := codes - REVISION_CODES:
                    self._warn(
                        revised,
                        day,
                        original,
                        f"unsupported issue: {', '.join(sorted(unsupported))}",
                    )
                    continue
                if key not in mutable:
                    self._warn(revised, day, original, "locked/protected activity")
                    continue
                if successor is not None and (day.day_number, successor.id) not in mutable:
                    name = self.catalog.get(successor.place_id).name
                    self._warn(
                        revised,
                        day,
                        original,
                        f"route for protected/unaffected successor {name} "
                        f"({successor.place_id}) would change",
                    )
                    continue
                replacement = self._replacement(
                    day, index, original, codes, used, request, itinerary.variant
                )
                if replacement is None:
                    self._warn(revised, day, original, "no compatible replacement")
                    continue
                day.activities[index] = replacement
                used.add(replacement.place_id)
                # Do not reuse removed places later in this revision pass.
                if successor is not None:
                    successor.route_from_previous = self.route_tool(
                        self.catalog.get(replacement.place_id), self.catalog.get(successor.place_id)
                    )
                day.intensity_score = self._day_intensity(day)
                changed = True
        if changed:
            # These aggregates are recalculated by the workflow; stale values are misleading.
            revised.budget = None
            revised.diff = None
        return revised

    def replan_affected_scope(
        self,
        selected: Itinerary,
        change: ReplanRequest,
        request: TravelRequest,
        weather: list[WeatherDay],
    ) -> Itinerary:
        """Revise only requested days while retaining protected activities exactly."""
        original = selected.model_copy(deep=True)
        scoped_request = request.model_copy(deep=True)
        locked_activity_ids = set(change.locked_activity_ids)
        locked_activity_ids.update(
            activity.id
            for day in original.days
            for activity in day.activities
            if activity.locked
        )
        scoped_request.locked_place_ids.update(
            activity.place_id
            for day in original.days
            for activity in day.activities
            if activity.id in locked_activity_ids
        )

        code = self._replan_issue_code(change)
        issues = []
        affected = set(change.affected_days)
        for day in original.days:
            if day.day_number not in affected:
                continue
            targets = [
                activity.place_id
                for activity in day.activities
                if activity.id not in locked_activity_ids
                and not self._protected(activity, scoped_request)
            ]
            if targets:
                issues.append(
                    PlanIssue(
                        code=code,
                        severity="error" if code == "over_budget" else "warning",
                        message=change.reason,
                        day_number=day.day_number,
                        place_ids=targets,
                    )
                )
        revised = self.revise(original, issues, scoped_request)
        revised.budget = calculate_budget(revised, request)
        original_budget = original.budget or calculate_budget(original, request)
        revised.diff = self._replan_diff(original, revised, original_budget.total_cny)
        validation = self._validate_replanned(revised, request, weather)
        for issue in validation:
            warning = f"Day {issue.day_number}: {issue.message}" if issue.day_number else issue.message
            if warning not in revised.warnings:
                revised.warnings.append(warning)
        return revised

    def replace_activity(
        self,
        itinerary: Itinerary,
        choice_id: str,
        request: TravelRequest,
        weather: list[WeatherDay],
    ) -> tuple[Itinerary, list[PlanIssue]]:
        """Replace the first editable activity and rebuild all derived fields.

        The operation is transactional: invalid, duplicate, closed, weather-
        incompatible, or otherwise unschedulable choices leave the itinerary
        unchanged and return validation issues for the caller to display.
        """
        place = self.catalog.get(choice_id)
        selected = itinerary.model_copy(deep=True)
        target = next(
            (
                (day, index, activity)
                for day in selected.days
                for index, activity in enumerate(day.activities)
                if not self._protected(activity, request)
            ),
            None,
        )
        if target is None:
            raise ValueError("all activities are locked or protected")
        day, index, original = target
        duplicate = any(
            activity.place_id == place.id
            for candidate_day in selected.days
            for activity in candidate_day.activities
            if activity.id != original.id
        )
        if duplicate:
            raise ValueError("the selected place is already scheduled")
        rainy = next((item.rain_probability >= RAIN_CONFLICT_THRESHOLD for item in weather if item.date == day.date), False)
        if not self._eligible(place, request, day.date, rainy):
            raise ValueError("the selected place is closed or incompatible with the request")
        previous = day.activities[index - 1] if index else None
        successor = day.activities[index + 1] if index + 1 < len(day.activities) else None
        route = self.route_tool(self.catalog.get(previous.place_id), place) if previous else None
        earliest = _minutes(original.start_time)
        if previous:
            earliest = max(earliest, _after_gap(_minutes(previous.end_time), route.duration_minutes + self._rest(request, selected.variant)))
        slot = _slot(place, earliest, min(_minutes(original.end_time), self._deadline(request, selected.variant, day.day_number)))
        if slot is None:
            raise ValueError("the selected place does not fit this time slot")
        if successor:
            outgoing = self.route_tool(place, self.catalog.get(successor.place_id))
            if _after_gap(slot[1], outgoing.duration_minutes + self._rest(request, selected.variant)) > _minutes(successor.start_time):
                raise ValueError("the selected place would create a route or time conflict")
        day.activities[index] = self._activity(place, slot, route, request, original.id)
        if successor:
            successor.route_from_previous = self.route_tool(place, self.catalog.get(successor.place_id))
        day.intensity_score = self._day_intensity(day)
        selected.budget = calculate_budget(selected, request)
        selected.diff = self._replan_diff(itinerary, selected, (itinerary.budget or calculate_budget(itinerary, request)).total_cny)
        issues = self._validate_replanned(selected, request, weather)
        return selected, issues

    @staticmethod
    def _replan_issue_code(change: ReplanRequest) -> str:
        reason = change.reason.casefold()
        if change.budget_delta_cny or "budget" in reason or "cost" in reason:
            return "over_budget"
        return "weather_conflict"

    def _validate_replanned(
        self, itinerary: Itinerary, request: TravelRequest, weather: list[WeatherDay]
    ) -> list[PlanIssue]:
        from light_travel.tools.validation import validate_plan

        return validate_plan(
            itinerary,
            request,
            {place.id: place for place in self.catalog.all()},
            weather,
        )

    @staticmethod
    def _replan_diff(
        before: Itinerary, after: Itinerary, previous_budget_total: float
    ) -> ItineraryDiff:
        before_by_id = {
            activity.id: (day.day_number, activity)
            for day in before.days
            for activity in day.activities
        }
        after_by_id = {
            activity.id: (day.day_number, activity)
            for day in after.days
            for activity in day.activities
        }
        added = [activity_id for activity_id in after_by_id if activity_id not in before_by_id]
        removed = [activity_id for activity_id in before_by_id if activity_id not in after_by_id]
        moved = [
            activity_id
            for activity_id in before_by_id.keys() & after_by_id.keys()
            if before_by_id[activity_id][0] != after_by_id[activity_id][0]
        ]
        changed_days = [
            day.day_number
            for day, updated in zip(before.days, after.days, strict=True)
            if day != updated
        ]
        revised_total = after.budget.total_cny if after.budget else previous_budget_total
        return ItineraryDiff(
            added_activity_ids=added,
            removed_activity_ids=removed,
            moved_activity_ids=sorted(moved),
            changed_days=changed_days,
            budget_delta_cny=round(revised_total - previous_budget_total, 2),
        )

    def _replacement(self, day, index, original, codes, used, request, variant):
        previous = day.activities[index - 1] if index else None
        successor = day.activities[index + 1] if index + 1 < len(day.activities) else None
        old_place = self.catalog.get(original.place_id)
        pool = [
            p
            for p in self.catalog.all()
            if p.id not in used
            and self._eligible(
                p, request, day.date, "weather_conflict" in codes or old_place.indoor
            )
            and ("over_budget" not in codes or p.cost_cny < original.cost_cny)
            and (
                "senior_intensity" not in codes
                or INTENSITY_POINTS[p.intensity] < INTENSITY_POINTS[old_place.intensity]
            )
        ]
        pool.sort(key=lambda p: (p.district != old_place.district, self._rank(p, request, variant)))
        for candidate in pool:
            current_intensity = self._day_intensity(day)
            total = (
                current_intensity
                - INTENSITY_POINTS[old_place.intensity]
                + INTENSITY_POINTS[candidate.intensity]
            )
            improves_senior_issue = "senior_intensity" in codes and total < current_intensity
            if total > self._intensity_limit(request) and not improves_senior_issue:
                continue
            districts = [self.catalog.get(a.place_id).district for a in day.activities]
            districts[index] = candidate.district
            if _backtracks(districts):
                continue
            route = (
                self.route_tool(self.catalog.get(previous.place_id), candidate)
                if previous
                else None
            )
            earliest = _minutes(original.start_time)
            if previous:
                earliest = max(
                    earliest,
                    _after_gap(
                        _minutes(previous.end_time),
                        route.duration_minutes + self._rest(request, variant),
                    ),
                )
            deadline = min(
                _minutes(original.end_time), self._deadline(request, variant, day.day_number)
            )
            slot = _slot(candidate, earliest, deadline)
            if slot is None:
                continue
            if successor:
                outgoing = self.route_tool(candidate, self.catalog.get(successor.place_id))
                arrival = _after_gap(
                    slot[1], outgoing.duration_minutes + self._rest(request, variant)
                )
                if arrival > _minutes(successor.start_time):
                    continue
            return self._activity(
                candidate, slot, route, request, f"{original.id}-replacement-{candidate.id}"
            )
        return None

    @staticmethod
    def _eligible(place: Place, request: TravelRequest, visit_date: date, rainy: bool) -> bool:
        return (
            place.id not in request.excluded_places
            and place.name not in request.excluded_places
            and visit_date.weekday() in place.open_weekdays
            and (not rainy or place.indoor)
            and (not _senior(request) or place.intensity != "high")
        )

    @staticmethod
    def _required(place, request):
        return place.id in request.locked_place_ids or any(
            required in (place.id, place.name) for required in request.must_visit
        )

    @staticmethod
    def _rank(place, request, variant):
        matches = len(set(request.interests) & set(place.tags))
        classic = variant == "relaxed" and bool({"classic", "经典"} & set(place.tags))
        return (-matches, -classic, INTENSITY_POINTS[place.intensity], place.cost_cny, place.id)

    @staticmethod
    def _rest(request, variant):
        if _senior(request):
            return 20
        if request.pace == "intensive":
            return 10 if variant == "relaxed" else 0
        return 15 if request.pace == "relaxed" or variant == "relaxed" else 5

    @staticmethod
    def _intensity_limit(request):
        return SENIOR_INTENSITY_LIMIT if _senior(request) else 10

    @staticmethod
    def _deadline(request, variant, day_number):
        deadline = 17 * 60 if variant == "relaxed" else 20 * 60
        if day_number == request.days and request.return_time is not None:
            deadline = min(deadline, _minutes(request.return_time))
        return deadline

    @staticmethod
    def _activity(place, slot, route, request, activity_id):
        matched = sorted(set(request.interests) & set(place.tags))
        reason = f"Grouped in {place.district}; {place.intensity} intensity."
        if matched:
            reason += f" Matches interests: {', '.join(matched)}."
        return Activity(
            id=activity_id,
            place_id=place.id,
            start_time=_time(slot[0]),
            end_time=_time(slot[1]),
            cost_cny=place.cost_cny,
            route_from_previous=route,
            reason=reason,
            source=place.source,
            locked=place.id in request.locked_place_ids,
        )

    def _protected(self, activity, request):
        return activity.locked or self._required(self.catalog.get(activity.place_id), request)

    def _day_intensity(self, day):
        return sum(INTENSITY_POINTS[self.catalog.get(a.place_id).intensity] for a in day.activities)

    @staticmethod
    def _warn(itinerary, day, activity, reason):
        message = f"Day {day.day_number}: cannot revise {activity.place_id}: {reason}."
        if message not in itinerary.warnings:
            itinerary.warnings.append(message)


def _senior(request):
    return any(value.casefold() in SENIOR_COMPANION_MARKERS for value in request.companions)


def _minutes(value: time) -> int:
    return value.hour * 60 + value.minute


def _time(minutes: int) -> time:
    return time(minutes // 60, minutes % 60)


def _after_gap(end: int, gap: int) -> int:
    """Travel/rest cannot consume the reserved 60-minute lunch break."""
    if end <= LUNCH_START and end + gap > LUNCH_START:
        return end + gap + (LUNCH_END - LUNCH_START)
    if LUNCH_START < end < LUNCH_END:
        end = LUNCH_END
    return end + gap


def _slot(place: Place, earliest: int, deadline: int) -> tuple[int, int] | None:
    start = max(earliest, _minutes(time.fromisoformat(place.open_time)))
    if start < LUNCH_END and start + place.duration_minutes > LUNCH_START:
        start = LUNCH_END
    end = start + place.duration_minutes
    if end > min(deadline, _minutes(time.fromisoformat(place.close_time))):
        return None
    return start, end


def _backtracks(districts):
    groups = [
        district
        for index, district in enumerate(districts)
        if index == 0 or district != districts[index - 1]
    ]
    return len(groups) != len(set(groups))
