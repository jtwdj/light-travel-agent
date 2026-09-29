import pytest

from light_travel.tools.budget import calculate_budget


def test_budget_aggregates_each_category_deterministically(sample_itinerary, complete_request):
    budget = calculate_budget(sample_itinerary, complete_request)

    assert budget.categories == {
        "tickets": 160.0,
        "lodging": 520.0,
        "meals": 720.0,
        "local_transport": 6.0,
    }
    assert budget.total_cny == sum(budget.categories.values())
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
