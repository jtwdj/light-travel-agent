from decimal import Decimal

import pytest

from light_travel.tools.budget import calculate_budget

CNY_CENT = Decimal("0.01")


def test_budget_aggregates_each_category_deterministically(sample_itinerary, complete_request):
    budget = calculate_budget(sample_itinerary, complete_request)

    assert budget.categories == {
        "tickets": 160.0,
        "lodging": 520.0,
        "meals": 720.0,
        "local_transport": 6.0,
    }
    assert budget.total_cny == float(Decimal(str(sum(budget.categories.values()))).quantize(CNY_CENT))
    assert budget.remaining_cny == complete_request.budget_cny - budget.total_cny
    assert budget.over_budget is False


def test_budget_marks_negative_remaining_amount_as_over_budget(sample_itinerary, complete_request):
    constrained_request = complete_request.model_copy(update={"budget_cny": 1_000})

    budget = calculate_budget(sample_itinerary, constrained_request)

    assert budget.remaining_cny == -406.0
    assert budget.over_budget is True


@pytest.mark.parametrize("field", ["days", "travelers", "budget_cny"])
def test_budget_requires_complete_request(sample_itinerary, complete_request, field):
    incomplete_request = complete_request.model_copy(update={field: None})

    with pytest.raises(ValueError, match=f"request.{field} is required"):
        calculate_budget(sample_itinerary, incomplete_request)


def test_budget_uses_supplied_daily_rates(sample_itinerary, complete_request):
    budget = calculate_budget(
        sample_itinerary,
        complete_request,
        lodging_per_night=100,
        meal_per_person_day=50,
    )

    assert budget.categories["lodging"] == 200.0
    assert budget.categories["meals"] == 300.0


def test_budget_total_matches_fractional_category_sum(sample_itinerary, complete_request):
    fractional_itinerary = sample_itinerary.model_copy(deep=True)
    for day in fractional_itinerary.days:
        for activity in day.activities:
            activity.cost_cny = 0.0
            activity.route_from_previous = None
    fractional_itinerary.days[0].activities[0].cost_cny = 0.1
    fractional_request = complete_request.model_copy(
        update={"days": 2, "travelers": 1, "budget_cny": 1.0}
    )

    budget = calculate_budget(
        fractional_itinerary,
        fractional_request,
        lodging_per_night=0.1,
        meal_per_person_day=0.05,
    )

    assert budget.categories == {
        "tickets": 0.1,
        "lodging": 0.1,
        "meals": 0.1,
        "local_transport": 0.0,
    }
    assert budget.total_cny == float(Decimal(str(sum(budget.categories.values()))).quantize(CNY_CENT))
    assert budget.total_cny == 0.3
    assert budget.remaining_cny == 0.7


def test_budget_uses_configured_transit_fare(sample_itinerary, complete_request):
    budget = calculate_budget(
        sample_itinerary,
        complete_request,
        transit_fare_per_person=5.5,
    )

    assert budget.categories["local_transport"] == 11.0
