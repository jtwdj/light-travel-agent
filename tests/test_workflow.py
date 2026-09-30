import json
from copy import deepcopy
from datetime import date, time, timedelta

import pytest

from light_travel.llm import DeepSeekLanguageModel, LanguageModelUnavailable
from light_travel.models import ReplanRequest, TravelRequest, WeatherDay
from light_travel.planner import CandidatePlanner
from light_travel.tools.budget import calculate_budget
from light_travel.tools.weather import WeatherUnavailable
from light_travel.workflow import TravelAgent, TravelState


class FakeLanguageModel:
    def __init__(self):
        self.previous = []
        self.explanations = []

    def parse_request(self, text, previous=None):
        self.previous.append(previous)
        values = previous.model_dump() if previous else {}
        return TravelRequest.model_validate({**values, **json.loads(text)})

    def clarifying_question(self, request):
        return DeepSeekLanguageModel.clarifying_question(self, request)

    def explain_candidates(self, request, candidates):
        self.explanations.append(deepcopy(candidates))
        return "轻松经典版活动较少，丰富体验版活动更多。"


class FakeWeather:
    def __init__(self, *, unavailable=False):
        self.calls = []
        self.unavailable = unavailable

    def lookup(self, city, start, end):
        self.calls.append((city, start, end))
        if self.unavailable:
            raise WeatherUnavailable("secret transport details must not be exposed")
        return [
            WeatherDay(
                date=start + timedelta(days=offset),
                rain_probability=0,
                weather_code=0,
                max_temperature_c=25,
                min_temperature_c=18,
                source="test-live-weather",
            )
            for offset in range((end - start).days + 1)
        ]


@pytest.fixture
def complete_text(complete_request):
    complete_request.origin = "Shanghai"
    complete_request.return_time = time(18)
    complete_request.budget_cny = 10_000
    return complete_request.model_dump_json()


@pytest.fixture
def language():
    return FakeLanguageModel()


@pytest.fixture
def weather():
    return FakeWeather()


@pytest.fixture
def agent(place_catalog, language, weather):
    return TravelAgent(language, weather, CandidatePlanner(place_catalog))


def test_incomplete_request_stops_after_one_question(agent, weather):
    state = agent.run_turn({}, '{"destination": "成都", "days": 4}')
    assert state["status"] == "awaiting_user"
    assert state["clarifying_question"] == "这次共有几位旅行者？"
    assert state["tool_events"] == []
    assert weather.calls == []
    assert state["candidates"] == []


@pytest.mark.parametrize(
    "field", ["travelers", "budget_cny", "start_date", "origin", "return_time", "days"]
)
def test_each_required_field_blocks_tools(agent, weather, complete_text, field):
    values = json.loads(complete_text)
    values.pop(field)
    state = agent.run_turn({}, json.dumps(values))
    assert state["status"] == "awaiting_user"
    assert state["clarifying_question"]
    assert state["tool_events"] == []
    assert not weather.calls


def test_followup_preserves_request_without_mutating_previous_state(agent, language, complete_text):
    values = json.loads(complete_text)
    values.pop("travelers")
    pending = agent.run_turn({}, json.dumps(values))
    before = deepcopy(pending)
    result = agent.run_turn(pending, '{"travelers": 2}')
    assert pending == before
    assert language.previous[-1] == pending["request"]
    assert result["request"].origin == "Shanghai"
    assert result["request"].travelers == 2
    assert result["status"] == "ready"
    assert result["clarifying_question"] is None


def test_complete_request_produces_priced_reviewed_candidates(
    agent, language, weather, complete_text
):
    state = agent.run_turn({}, complete_text)
    assert state["status"] == "ready"
    assert state["revision_count"] == 0
    assert state["issues"] == []
    assert state["selected"] is None
    assert [c.variant for c in state["candidates"]] == ["relaxed", "rich"]
    for candidate in state["candidates"]:
        assert candidate.budget == calculate_budget(candidate, state["request"])
    assert language.explanations == [state["candidates"]]
    assert state["explanation"]
    assert weather.calls == [("Chengdu", date(2026, 10, 2), date(2026, 10, 4))]
    tool_names = [event["tool"] for event in state["tool_events"]]
    assert {
        "weather_lookup",
        "search_places",
        "estimate_route",
        "calculate_budget",
        "validate_plan",
    } <= set(tool_names)
    assert tool_names.count("calculate_budget") == 2
    assert tool_names.count("validate_plan") == 2
    assert all(event["status"] == "success" for event in state["tool_events"])
    assert all(event["timestamp"] for event in state["tool_events"])
    assert any(source["source"] == "test-live-weather" for source in state["sources"])
    assert set(state) <= set(TravelState.__annotations__)
    assert not {"messages", "reasoning", "chain_of_thought", "system_prompt"} & set(state)


def test_non_chengdu_request_uses_only_selected_city_places(
    destination_catalog, language, weather, complete_text
):
    planner = CandidatePlanner(destination_catalog)
    agent = TravelAgent(language, weather, planner)
    values = json.loads(complete_text)
    values["destination"] = "西安"
    state = agent.run_turn({}, json.dumps(values))

    assert state["status"] == "ready"
    assert state["places"]
    assert all(place.destination == "西安" for place in state["places"].values())
    assert all(
        activity.place_id.startswith("xian_")
        for candidate in state["candidates"]
        for day in candidate.days
        for activity in day.activities
    )


def test_weather_fallback_is_explicit_and_labelled(agent, weather, complete_text):
    weather.unavailable = True
    state = agent.run_turn({}, complete_text)
    assert state["status"] == "ready"
    assert state["weather"]
    assert all(day.source == "fallback" for day in state["weather"])
    assert any("演示" in warning for warning in state["warnings"])
    events = [(e["tool"], e["status"]) for e in state["tool_events"]]
    assert events[:2] == [("weather_lookup", "unavailable"), ("weather_fallback", "success")]
    assert any(s["source"] == "fallback" and s["is_fallback"] for s in state["sources"])
    assert "secret transport" not in repr(state)


def test_missing_fallback_dates_are_explicit_not_silently_treated_as_dry(
    agent, weather, complete_text
):
    weather.unavailable = True
    values = json.loads(complete_text)
    values["start_date"] = "2027-01-02"
    state = agent.run_turn({}, json.dumps(values))
    assert state["weather"] == []
    assert any("2027-01-02" in warning and "天气" in warning for warning in state["warnings"])
    assert any(s["source"] == "fallback" for s in state["sources"])


def test_review_loop_is_bounded_and_recalculates_all_budgets(agent, complete_text):
    values = json.loads(complete_text)
    values["budget_cny"] = 1
    state = agent.run_turn({}, json.dumps(values))
    assert state["revision_count"] == 2
    assert state["status"] == "needs_user_choice"
    assert any(issue.code == "over_budget" for issue in state["issues"])
    events = [e["tool"] for e in state["tool_events"]]
    assert events.count("calculate_budget") == 6
    assert events.count("validate_plan") == 6
    assert events.count("revise_plan") == 4
    assert state["explanation"]
    assert state["warnings"]
    for candidate in state["candidates"]:
        assert candidate.budget == calculate_budget(candidate, state["request"])


def test_review_revises_only_candidate_with_issues(place_catalog, language, weather, complete_text):
    originals = []

    class OneClosedCandidate(CandidatePlanner):
        def build_candidates(self, request, weather):
            candidates = super().build_candidates(request, weather)
            candidates[0].days[0].activities[-1].start_time = time(23)
            candidates[0].days[0].activities[-1].end_time = time(23, 59)
            originals.extend(deepcopy(candidates))
            return candidates

        def revise(self, itinerary, issues, request):
            assert itinerary.variant == "relaxed"
            fixed = itinerary.model_copy(deep=True)
            fixed.days[0].activities.pop()
            return fixed

    planner = OneClosedCandidate(place_catalog)
    state = TravelAgent(language, weather, planner).run_turn({}, complete_text)
    assert state["status"] == "ready"
    assert state["revision_count"] == 1
    assert state["issues"] == []
    assert state["candidates"][1].days == originals[1].days
    assert len(state["candidates"][0].days[0].activities) == 2
    for candidate in state["candidates"]:
        assert candidate.budget == calculate_budget(candidate, state["request"])


def test_new_turn_resets_revision_limit_events_and_stale_selection(agent, complete_text):
    values = json.loads(complete_text)
    values["budget_cny"] = 1
    previous = agent.run_turn({}, json.dumps(values))
    previous["selected"] = previous["candidates"][0]
    snapshot = deepcopy(previous)
    result = agent.run_turn(previous, complete_text)
    assert previous == snapshot
    assert result["status"] == "ready"
    assert result["revision_count"] == 0
    assert result["selected"] is None
    assert len([e for e in result["tool_events"] if e["tool"] == "weather_lookup"]) == 1


def test_unsupported_destination_stops_before_tool_calls(agent, weather, complete_text):
    values = json.loads(complete_text)
    values["destination"] = "不存在的城市"
    state = agent.run_turn({}, json.dumps(values))
    assert state["status"] == "awaiting_user"
    assert "成都" in state["clarifying_question"]
    assert not state["tool_events"]
    assert not weather.calls


def test_language_failure_keeps_previous_state_and_returns_safe_retry_message(
    agent, language, complete_text
):
    previous = agent.run_turn({}, complete_text)
    before = deepcopy(previous)

    def fail(text, previous=None):
        raise LanguageModelUnavailable("secret API key and stack trace")

    language.parse_request = fail
    result = agent.run_turn(previous, "try again")
    assert previous == before
    assert result["status"] == "error"
    assert result["candidates"] == previous["candidates"]
    assert result["request"] == previous["request"]
    assert result["clarifying_question"] is None
    assert result["explanation"] == ""
    assert result["user_text"] == "try again"
    assert any("重试" in message for message in result["warnings"])
    assert "secret API" not in repr(result)


def test_explanation_failure_retains_verified_plans(agent, language, complete_text):
    def fail(request, candidates):
        raise LanguageModelUnavailable("secret response body")

    language.explain_candidates = fail
    state = agent.run_turn({}, complete_text)
    assert state["status"] == "ready"
    assert len(state["candidates"]) == 2
    assert state["explanation"]
    assert any("说明" in message for message in state["warnings"])
    assert "secret response" not in repr(state)


def test_initial_parse_failure_returns_complete_public_state(agent, language):
    def fail(text, previous=None):
        raise LanguageModelUnavailable("secret")

    language.parse_request = fail
    state = agent.run_turn({}, "plan a trip")
    assert state["status"] == "error"
    assert state["request"] is None
    assert state["candidates"] == []
    assert state["selected"] is None
    assert state["issues"] == []
    assert state["sources"] == []
    assert state["revision_count"] == 0


def test_fallback_failure_does_not_crash_or_claim_demo_data_used(agent, weather, complete_text):
    class BrokenFallback:
        def lookup(self, city, start, end):
            raise FileNotFoundError("secret file system path")

    agent.fallback_weather_client = BrokenFallback()
    weather.unavailable = True
    state = agent.run_turn({}, complete_text)
    assert state["status"] == "ready"
    assert state["weather"] == []
    assert ("weather_fallback", "unavailable") in [
        (e["tool"], e["status"]) for e in state["tool_events"]
    ]
    assert any("演示天气也不可用" in warning for warning in state["warnings"])
    assert not any("已使用" in warning for warning in state["warnings"])
    assert "secret file" not in repr(state)


def test_persistent_warning_also_stops_after_two_rounds(
    place_catalog, language, weather, complete_text
):
    from light_travel.models import PlanIssue

    def warning_only(candidate, request, places, weather):
        return [PlanIssue(code="weather_conflict", severity="warning", message="Rain risk")]

    state = TravelAgent(
        language, weather, CandidatePlanner(place_catalog), validation_tool=warning_only
    ).run_turn({}, complete_text)
    assert state["status"] == "needs_user_choice"
    assert state["revision_count"] == 2
    assert state["issues"]
    assert all(issue.severity == "warning" for issue in state["issues"])


def test_live_success_never_calls_fallback(agent, complete_text):
    class ForbiddenFallback:
        def lookup(self, city, start, end):
            raise AssertionError("fallback must only follow WeatherUnavailable")

    agent.fallback_weather_client = ForbiddenFallback()
    assert agent.run_turn({}, complete_text)["status"] == "ready"


def test_route_events_match_actual_route_tool_calls(
    place_catalog, language, weather, complete_text
):
    from light_travel.tools.routes import estimate_route

    routes = []

    def tracked_route(origin, destination):
        routes.append((origin.id, destination.id))
        return estimate_route(origin, destination)

    planner = CandidatePlanner(place_catalog, route_tool=tracked_route)
    state = TravelAgent(language, weather, planner).run_turn({}, complete_text)
    assert routes
    assert len(routes) == len([e for e in state["tool_events"] if e["tool"] == "estimate_route"])
    assert planner.route_tool is tracked_route


def test_stateful_planner_isolated_from_instrumentation_and_fresh_each_run(
    place_catalog, language, weather, complete_text
):
    class StatefulPlanner(CandidatePlanner):
        def __init__(self, catalog):
            super().__init__(catalog)
            self.history = []

        def build_candidates(self, request, weather):
            self.history.append("build")
            return super().build_candidates(request, weather)

        def _route(self, origin, destination):
            self.history.append("route")
            from light_travel.tools.routes import estimate_route

            return estimate_route(origin, destination)

    planner = StatefulPlanner(place_catalog)
    planner.route_tool = planner._route
    agent = TravelAgent(language, weather, planner)
    first = agent.run_turn({}, complete_text)
    second = agent.run_turn({}, complete_text)
    assert first["status"] == second["status"] == "ready"
    assert planner.history == []
    first_routes = sum(event["tool"] == "estimate_route" for event in first["tool_events"])
    second_routes = sum(event["tool"] == "estimate_route" for event in second["tool_events"])
    assert first_routes == second_routes > 0


def test_gather_catalog_failure_is_sanitized_and_preserves_weather(
    place_catalog, language, weather, complete_text
):
    class BrokenCatalog:
        def search(self, *args):
            raise RuntimeError("private catalog traceback")

    planner = CandidatePlanner(place_catalog)
    planner.catalog = BrokenCatalog()
    state = TravelAgent(language, weather, planner).run_turn({}, complete_text)
    assert state["status"] == "error"
    assert state["weather"]
    assert state["candidates"] == []
    assert any(
        event["tool"] == "search_places" and event["status"] == "error"
        for event in state["tool_events"]
    )
    assert any("地点" in warning and "不可用" in warning for warning in state["warnings"])
    assert "private catalog traceback" not in repr(state)


def test_bound_external_route_tool_owner_is_cloned_per_turn(
    place_catalog, language, weather, complete_text
):
    from light_travel.tools.routes import estimate_route

    class RouteRecorder:
        def __init__(self):
            self.calls = []

        def estimate(self, origin, destination):
            self.calls.append((origin.id, destination.id))
            return estimate_route(origin, destination)

    recorder = RouteRecorder()
    planner = CandidatePlanner(place_catalog, route_tool=recorder.estimate)
    agent = TravelAgent(language, weather, planner)
    first = agent.run_turn({}, complete_text)
    second = agent.run_turn({}, complete_text)
    assert recorder.calls == []
    for result in (first, second):
        assert sum(event["tool"] == "estimate_route" for event in result["tool_events"]) > 0


def test_build_failure_is_sanitized_and_preserves_public_state(
    place_catalog, language, weather, complete_text
):
    class BrokenPlanner(CandidatePlanner):
        def build_candidates(self, request, weather):
            raise RuntimeError("private planner traceback")

    state = TravelAgent(language, weather, BrokenPlanner(place_catalog)).run_turn({}, complete_text)
    assert state["status"] == "error"
    assert state["candidates"] == []
    assert any(
        event["tool"] == "build_candidates" and event["status"] == "error"
        for event in state["tool_events"]
    )
    assert any("候选" in warning and "不可用" in warning for warning in state["warnings"])
    assert "private planner traceback" not in repr(state)


def test_budget_failure_preserves_prior_candidate_results(
    place_catalog, language, weather, complete_text
):
    calls = 0

    def broken_budget(candidate, request):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("private budget stack")
        return calculate_budget(candidate, request)

    state = TravelAgent(
        language, weather, CandidatePlanner(place_catalog), budget_tool=broken_budget
    ).run_turn({}, complete_text)
    assert state["status"] == "error"
    assert state["candidates"][0].budget is not None
    assert state["candidates"][1].budget is None
    assert any(
        event["tool"] == "calculate_budget" and event["status"] == "error"
        for event in state["tool_events"]
    )
    assert any("预算" in warning and "不可用" in warning for warning in state["warnings"])
    assert "private budget stack" not in repr(state)


def test_validation_failure_preserves_issues_already_computed(
    place_catalog, language, weather, complete_text
):
    calls = 0

    def broken_validation(candidate, request, places, weather):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("private validation stack")
        return []

    state = TravelAgent(
        language, weather, CandidatePlanner(place_catalog), validation_tool=broken_validation
    ).run_turn({}, complete_text)
    assert state["status"] == "error"
    assert state["candidate_issues"]
    assert state["candidate_issues"][state["candidates"][0].id] == []
    assert any(
        event["tool"] == "validate_plan" and event["status"] == "error"
        for event in state["tool_events"]
    )
    assert any("冲突" in warning and "不可用" in warning for warning in state["warnings"])
    assert "private validation stack" not in repr(state)


def test_fallback_failure_records_unavailable_source(agent, weather, complete_text):
    class BrokenFallback:
        def lookup(self, city, start, end):
            raise OSError("private fallback path")

    agent.fallback_weather_client = BrokenFallback()
    weather.unavailable = True
    state = agent.run_turn({}, complete_text)
    assert any(
        source["tool"] == "weather_fallback"
        and source["source"] == "unavailable"
        and source["is_fallback"]
        for source in state["sources"]
    )


def test_successful_second_revision_is_presented_instead_of_rejected(
    place_catalog, language, weather, complete_text
):
    from light_travel.models import PlanIssue

    def review(candidate, request, places, weather):
        if candidate.warnings.count("revision completed") < 2:
            return [PlanIssue(code="test_conflict", severity="error", message="Unresolved")]
        return []

    class TwoStepPlanner(CandidatePlanner):
        def revise(self, itinerary, issues, request):
            result = itinerary.model_copy(deep=True)
            result.warnings.append("revision completed")
            return result

    state = TravelAgent(
        language, weather, TwoStepPlanner(place_catalog), validation_tool=review
    ).run_turn({}, complete_text)
    assert state["revision_count"] == 2
    assert state["status"] == "ready"
    assert state["issues"] == []
    assert all(c.warnings.count("revision completed") == 2 for c in state["candidates"])


def test_selected_itinerary_uses_local_replanning_path(agent, language, complete_text):
    state = agent.run_turn({}, complete_text)
    selected = state["candidates"][0]

    def parse_replan_request(text, itinerary):
        assert text == "rain"
        assert itinerary == selected
        return ReplanRequest(reason="rain", affected_days=[1], require_indoor=True)

    language.parse_replan_request = parse_replan_request
    state["selected"] = selected
    updated = agent.run_turn(state, "rain")
    assert updated["status"] == "ready"
    assert updated["selected"].diff is not None
    assert any(event["tool"] == "replan_affected_scope" for event in updated["tool_events"])
