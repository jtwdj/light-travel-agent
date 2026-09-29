"""Deterministic acceptance corpus for the public travel-agent workflow."""

import json
from datetime import timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from light_travel.catalog import PlaceCatalog
from light_travel.models import ReplanRequest, TravelRequest, WeatherDay
from light_travel.planner import CandidatePlanner
from light_travel.workflow import TravelAgent

CASES_PATH = Path(__file__).resolve().parents[1] / "data" / "evaluation_cases.json"


class DemoLanguageModel:
    """Small deterministic adapter matching the application's demo mode."""

    def parse_request(self, text, previous=None):
        payload = json.loads(text)
        values = previous.model_dump() if previous else {}
        return TravelRequest.model_validate({**values, **payload})

    @staticmethod
    def clarifying_question(request):
        for field in ("travelers", "budget_cny", "start_date", "origin", "return_time"):
            if getattr(request, field) is None:
                return field
        return None

    @staticmethod
    def explain_candidates(request, candidates):
        return "Deterministic demo explanation"

    @staticmethod
    def parse_replan_request(text, selected):
        affected_days = (
            [1]
            if "day 1" in text.casefold() or "第1天" in text
            else [day.day_number for day in selected.days]
        )
        return ReplanRequest(
            reason=text,
            affected_days=affected_days,
            require_indoor="rain" in text.casefold() or "雨" in text,
            budget_delta_cny=-500 if "budget" in text.casefold() else 0,
        )


class DemoWeather:
    @staticmethod
    def lookup(city, start, end):
        return [
            WeatherDay(
                date=start + timedelta(days=offset),
                max_temperature_c=25,
                min_temperature_c=18,
                rain_probability=0,
                weather_code=0,
                source="evaluation-demo",
            )
            for offset in range((end - start).days + 1)
        ]


@pytest.fixture
def agent():
    catalog = PlaceCatalog.from_json(CASES_PATH.parents[0] / "chengdu_places.json")
    return TravelAgent(DemoLanguageModel(), DemoWeather(), CandidatePlanner(catalog))


def test_twenty_evaluation_cases_are_well_formed():
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    assert len(cases) == 20
    required_keys = {"input", "expected_fields", "expected_status", "forbidden_place_ids"}
    assert all(required_keys <= set(case) for case in cases)
    assert all(case["input"] and case["expected_status"] for case in cases)


def test_fixture_evaluation_reaches_ninety_percent(agent):
    evaluation_cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))

    def run_case(case):
        try:
            state = agent.run_turn({}, json.dumps(case["input"], ensure_ascii=False))
        except ValidationError:
            # Pydantic rejects an intentionally invalid day-count case before the
            # graph can run; that is the expected public error boundary.
            return case["expected_status"] == "error"

        request = state.get("request")
        if request is None:
            fields_match = not case["expected_fields"]
        else:
            serialized_request = request.model_dump(mode="json")
            fields_match = all(
                serialized_request.get(field) == expected
                for field, expected in case["expected_fields"].items()
            )
        forbidden_absent = all(
            place_id not in {
                activity.place_id
                for candidate in state.get("candidates", [])
                for day in candidate.days
                for activity in day.activities
            }
            for place_id in case["forbidden_place_ids"]
        )
        behavior = case.get("behavior", {})
        behavior_match = True
        if behavior.get("type") == "rain_replan":
            selected = state["candidates"][0].model_copy(deep=True)

            def signature(day):
                return [
                    (activity.id, activity.place_id, activity.start_time, activity.end_time)
                    for activity in day.activities
                ]

            before = {
                day.day_number: signature(day)
                for day in selected.days
            }
            state = {
                **state,
                "weather": [
                    day.model_copy(update={"rain_probability": 90})
                    for day in state.get("weather", [])
                ],
                "selected": selected,
            }
            replanned = agent.run_turn(state, behavior["text"])
            affected_days = set(behavior["affected_days"])
            after = {
                day.day_number: signature(day)
                for day in replanned["selected"].days
            }
            changed_days = {
                day_number for day_number in before if before[day_number] != after[day_number]
            }
            behavior_match = (
                replanned["status"] == "ready"
                and changed_days == affected_days
                and all(
                    before[day_number] == after[day_number]
                    for day_number in before
                    if day_number not in affected_days
                )
                and any(
                    state["places"][activity.place_id].indoor
                    for day in replanned["selected"].days
                    if day.day_number in affected_days
                    for activity in day.activities
                )
                and any(event["tool"] == "replan_affected_scope" for event in replanned["tool_events"])
            )
        elif behavior.get("type") == "closed_day":
            closed_date = behavior["date"]
            behavior_match = all(
                activity.place_id != behavior["place_id"]
                for candidate in state.get("candidates", [])
                for day in candidate.days
                if day.date.isoformat() == closed_date
                for activity in day.activities
            )
        elif behavior.get("type") == "locked_replan":
            selected = state["candidates"][0].model_copy(deep=True)
            locked_before = [
                (day.day_number, activity.id, activity.place_id, activity.start_time, activity.end_time)
                for day in selected.days
                for activity in day.activities
                if activity.place_id == behavior["place_id"]
            ]
            state = {**state, "selected": selected}
            replanned = agent.run_turn(state, behavior["text"])
            locked_after = [
                (day.day_number, activity.id, activity.place_id, activity.start_time, activity.end_time)
                for day in replanned["selected"].days
                for activity in day.activities
                if activity.place_id == behavior["place_id"]
            ]
            behavior_match = replanned["status"] == "ready" and locked_after == locked_before
        return (
            fields_match
            and forbidden_absent
            and behavior_match
            and state["status"] == case["expected_status"]
        )

    correct = sum(run_case(case) for case in evaluation_cases)
    assert correct / len(evaluation_cases) >= 0.90
