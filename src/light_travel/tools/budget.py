from decimal import ROUND_HALF_EVEN, Decimal

from light_travel.models import BudgetBreakdown, Itinerary, TravelRequest

CNY_CENT = Decimal("0.01")
DEFAULT_TRANSIT_FARE_PER_PERSON = 3.0


def calculate_budget(
    itinerary: Itinerary,
    request: TravelRequest,
    lodging_per_night: float = 260,
    meal_per_person_day: float = 120,
    transit_fare_per_person: float = DEFAULT_TRANSIT_FARE_PER_PERSON,
) -> BudgetBreakdown:
    """Aggregate itinerary costs with a CNY 3 transit-leg default per traveler."""
    days, travelers, budget_cny = _required_request_values(request)
    _validate_non_negative("lodging_per_night", lodging_per_night)
    _validate_non_negative("meal_per_person_day", meal_per_person_day)
    _validate_non_negative("transit_fare_per_person", transit_fare_per_person)

    category_amounts = {
        "tickets": _tickets_cost(itinerary, travelers),
        "lodging": _round_cny(_as_decimal(lodging_per_night) * (days - 1)),
        "meals": _round_cny(_as_decimal(meal_per_person_day) * travelers * days),
        "local_transport": _local_transport_cost(
            itinerary,
            travelers,
            transit_fare_per_person,
        ),
    }
    categories = {name: float(amount) for name, amount in category_amounts.items()}
    total_amount = _round_cny(sum(category_amounts.values(), Decimal()))
    remaining_amount = _round_cny(_as_decimal(budget_cny) - total_amount)
    total_cny = float(total_amount)
    remaining_cny = float(remaining_amount)
    return BudgetBreakdown(
        categories=categories,
        total_cny=total_cny,
        remaining_cny=remaining_cny,
        over_budget=remaining_amount < 0,
    )


def _required_request_values(request: TravelRequest) -> tuple[int, int, float]:
    for field in ("days", "travelers", "budget_cny"):
        if getattr(request, field) is None:
            raise ValueError(f"request.{field} is required")
    return request.days, request.travelers, request.budget_cny


def _validate_non_negative(name: str, value: float) -> None:
    if value < 0:
        raise ValueError(f"{name} must be non-negative")


def _tickets_cost(itinerary: Itinerary, travelers: int) -> Decimal:
    return _round_cny(
        sum(
            (_as_decimal(activity.cost_cny) for day in itinerary.days for activity in day.activities),
            Decimal(),
        )
        * travelers
    )


def _local_transport_cost(
    itinerary: Itinerary,
    travelers: int,
    transit_fare_per_person: float,
) -> Decimal:
    transit_legs = sum(
        activity.route_from_previous is not None and activity.route_from_previous.mode == "transit"
        for day in itinerary.days
        for activity in day.activities
    )
    return _round_cny(_as_decimal(transit_fare_per_person) * transit_legs * travelers)


def _as_decimal(value: float) -> Decimal:
    return Decimal(str(value))


def _round_cny(amount: Decimal) -> Decimal:
    return amount.quantize(CNY_CENT, rounding=ROUND_HALF_EVEN)
