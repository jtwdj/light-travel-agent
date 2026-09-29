from datetime import date

import pytest
from langchain_core.exceptions import OutputParserException

from light_travel.llm import DeepSeekLanguageModel, LanguageModelUnavailable
from light_travel.models import ReplanRequest, TravelRequest


class FakeChatModel:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.structured_calls = []
        self.messages = []

    def with_structured_output(self, schema, *, method):
        self.structured_calls.append((schema, method))
        return self

    def invoke(self, messages):
        self.messages.append(messages)
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


@pytest.fixture
def fake_chat_model():
    return FakeChatModel(
        [
            TravelRequest.model_construct(budget_cny=4000, pace="relaxed"),
        ]
    )


def test_parse_request_merges_only_supplied_values_from_previous_request(fake_chat_model):
    language = DeepSeekLanguageModel(chat=fake_chat_model)
    previous = TravelRequest(destination="\u6210\u90fd", days=4, travelers=2)

    parsed = language.parse_request("\u9884\u7b974000\u5143\uff0c\u60f3\u8f7b\u677e\u4e00\u70b9", previous)

    assert parsed.days == 4
    assert parsed.travelers == 2
    assert parsed.budget_cny == 4000
    assert parsed.pace == "relaxed"
    assert fake_chat_model.structured_calls == [(TravelRequest, "json_mode")]


@pytest.mark.parametrize(
    ("travel_request", "question"),
    [
        (
            TravelRequest(destination="\u6210\u90fd", days=4),
            "\u8fd9\u6b21\u5171\u6709\u51e0\u4f4d\u65c5\u884c\u8005\uff1f",
        ),
        (
            TravelRequest(destination="\u6210\u90fd", days=4, travelers=2),
            "\u8fd9\u6b21\u65c5\u884c\u7684\u603b\u9884\u7b97\u662f\u591a\u5c11\u5143\uff1f",
        ),
        (
            TravelRequest(destination="\u6210\u90fd", days=4, travelers=2, budget_cny=4000),
            "\u60a8\u8ba1\u5212\u4ece\u54ea\u5929\u5f00\u59cb\u51fa\u53d1\uff1f",
        ),
        (
            TravelRequest(
                destination="\u6210\u90fd",
                days=4,
                travelers=2,
                budget_cny=4000,
                start_date=date(2026, 10, 2),
            ),
            "\u60a8\u4ece\u54ea\u91cc\u51fa\u53d1\uff1f",
        ),
        (
            TravelRequest(
                destination="\u6210\u90fd",
                days=4,
                travelers=2,
                budget_cny=4000,
                start_date=date(2026, 10, 2),
                origin="\u4e0a\u6d77",
            ),
            "\u60a8\u9884\u8ba1\u51e0\u70b9\u8fd4\u7a0b\uff1f",
        ),
    ],
)
def test_clarification_asks_only_highest_priority_missing_field(travel_request, question):
    chat = FakeChatModel([])

    assert DeepSeekLanguageModel(chat=chat).clarifying_question(travel_request) == question
    assert chat.messages == []


def test_clarification_returns_none_when_every_required_field_is_present():
    request = TravelRequest(
        origin="\u4e0a\u6d77",
        destination="\u6210\u90fd",
        start_date=date(2026, 10, 2),
        days=4,
        travelers=2,
        budget_cny=4000,
        return_time="18:00",
    )

    assert DeepSeekLanguageModel(chat=FakeChatModel([])).clarifying_question(request) is None


def test_parse_request_retries_output_parser_exception_exactly_once():
    chat = FakeChatModel(
        [OutputParserException("invalid JSON"), TravelRequest.model_construct(days=3)]
    )

    parsed = DeepSeekLanguageModel(chat=chat).parse_request("\u53bb\u6210\u90fd3\u5929")

    assert parsed.days == 3
    assert len(chat.messages) == 2
    assert "schema correction" in chat.messages[1][-1]["content"]


def test_parse_request_raises_named_error_after_second_output_parser_exception():
    chat = FakeChatModel(
        [OutputParserException("invalid JSON"), OutputParserException("still invalid")]
    )

    with pytest.raises(LanguageModelUnavailable):
        DeepSeekLanguageModel(chat=chat).parse_request("\u53bb\u6210\u90fd3\u5929")

    assert len(chat.messages) == 2


def test_parse_request_does_not_retry_provider_invoke_error():
    chat = FakeChatModel([ConnectionError("provider unavailable")])

    with pytest.raises(LanguageModelUnavailable):
        DeepSeekLanguageModel(chat=chat).parse_request("\u53bb\u6210\u90fd3\u5929")

    assert len(chat.messages) == 1


def test_parse_request_translates_structured_output_setup_failure():
    class FailingSetupChat:
        def with_structured_output(self, schema, *, method):
            raise RuntimeError("structured output unavailable")

    with pytest.raises(LanguageModelUnavailable):
        DeepSeekLanguageModel(chat=FailingSetupChat()).parse_request("\u53bb\u6210\u90fd3\u5929")


def test_explain_candidates_returns_chat_content(sample_itinerary):
    chat = FakeChatModel([{"content": "\u60a0\u95f2\u65b9\u6848\u6d3b\u52a8\u66f4\u5c11\uff0c\u4e30\u5bcc\u65b9\u6848\u884c\u7a0b\u66f4\u7d27\u51d1\u3002"}])
    request = TravelRequest(destination="\u6210\u90fd", days=2, travelers=2, budget_cny=1000)

    explanation = DeepSeekLanguageModel(chat=chat).explain_candidates(
        request, [sample_itinerary]
    )

    assert explanation == "\u60a0\u95f2\u65b9\u6848\u6d3b\u52a8\u66f4\u5c11\uff0c\u4e30\u5bcc\u65b9\u6848\u884c\u7a0b\u66f4\u7d27\u51d1\u3002"
    assert len(chat.messages) == 1


def test_parse_replan_request_uses_structured_output(sample_itinerary):
    chat = FakeChatModel(
        [
            ReplanRequest(
                reason="\u7b2c\u4e00\u5929\u4e0b\u96e8",
                affected_days=[1],
                require_indoor=True,
            )
        ]
    )

    parsed = DeepSeekLanguageModel(chat=chat).parse_replan_request(
        "\u7b2c\u4e00\u5929\u4e0b\u96e8\uff0c\u6539\u5ba4\u5185", sample_itinerary
    )

    assert parsed.affected_days == [1]
    assert parsed.require_indoor is True
    assert chat.structured_calls == [(ReplanRequest, "json_mode")]


def test_invalid_replan_output_is_retried_once(sample_itinerary):
    chat = FakeChatModel(
        [{"affected_days": [1]}, ReplanRequest(reason="\u4e0b\u96e8", affected_days=[1])]
    )

    parsed = DeepSeekLanguageModel(chat=chat).parse_replan_request("\u4e0b\u96e8", sample_itinerary)

    assert parsed.reason == "\u4e0b\u96e8"
    assert len(chat.messages) == 2
