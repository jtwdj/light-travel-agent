"""Deterministic acceptance corpus for the public travel-agent workflow."""

import json
from datetime import timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from light_travel.catalog import PlaceCatalog
from light_travel.models import TravelRequest, WeatherDay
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
        return fields_match and forbidden_absent and state["status"] == case["expected_status"]

    correct = sum(run_case(case) for case in evaluation_cases)
    assert correct / len(evaluation_cases) >= 0.90
