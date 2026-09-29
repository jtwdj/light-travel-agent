from light_travel.models import BudgetBreakdown, Itinerary, TravelRequest

TRANSIT_FARE_CNY = 3.0


def calculate_budget(
    itinerary: Itinerary,
    request: TravelRequest,
    lodging_per_night: float = 260,
    meal_per_person_day: float = 120,
) -> BudgetBreakdown:
    """Aggregate all itinerary costs without delegating arithmetic to the model."""
    days, travelers, budget_cny = _required_request_values(request)
    _validate_non_negative("lodging_per_night", lodging_per_night)
    _validate_non_negative("meal_per_person_day", meal_per_person_day)

    categories = {
        "tickets": _tickets_cost(itinerary, travelers),
        "lodging": round(lodging_per_night * (days - 1), 2),
        "meals": round(meal_per_person_day * travelers * days, 2),
        "local_transport": _local_transport_cost(itinerary, travelers),
    }
    total_cny = round(sum(categories.values()), 2)
    remaining_cny = round(budget_cny - total_cny, 2)
    return BudgetBreakdown(
        categories=categories,
        total_cny=total_cny,
        remaining_cny=remaining_cny,
        over_budget=remaining_cny < 0,
    )


def _required_request_values(request: TravelRequest) -> tuple[int, int, float]:
    for field in ("days", "travelers", "budget_cny"):
        if getattr(request, field) is None:
            raise ValueError(f"request.{field} is required")
    return request.days, request.travelers, request.budget_cny


def _validate_non_negative(name: str, value: float) -> None:
    if value < 0:
        raise ValueError(f"{name} must be non-negative")


def _tickets_cost(itinerary: Itinerary, travelers: int) -> float:
    return round(
        sum(activity.cost_cny for day in itinerary.days for activity in day.activities) * travelers,
        2,
    )


def _local_transport_cost(itinerary: Itinerary, travelers: int) -> float:
    transit_legs = sum(
        activity.route_from_previous is not None and activity.route_from_previous.mode == "transit"
        for day in itinerary.days
        for activity in day.activities
    )
    return round(transit_legs * TRANSIT_FARE_CNY * travelers, 2)
