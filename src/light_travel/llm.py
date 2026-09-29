"""Language-model boundary for parsing and explaining travel requests."""

from __future__ import annotations

import json
from typing import Any, Protocol, TypeVar

from langchain_core.exceptions import OutputParserException
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ValidationError

from light_travel.config import Settings
from light_travel.models import Itinerary, ReplanRequest, TravelRequest


class LanguageModelUnavailable(RuntimeError):
    """Raised when the configured language model cannot return usable data."""


class TravelLanguageModel(Protocol):
    def parse_request(self, text: str, previous: TravelRequest | None = None) -> TravelRequest:
        """Parse one user message and preserve values from a prior request."""

    def clarifying_question(self, request: TravelRequest) -> str | None:
        """Return the single highest-priority missing requirement, if any."""

    def explain_candidates(self, request: TravelRequest, candidates: list[Itinerary]) -> str:
        """Explain the trade-offs between itinerary candidates."""

    def parse_replan_request(self, text: str, selected: Itinerary) -> ReplanRequest:
        """Parse a request to revise an already selected itinerary."""


ModelT = TypeVar("ModelT", bound=BaseModel)

_CLARIFYING_QUESTIONS = (
    ("travelers", "\u8fd9\u6b21\u5171\u6709\u51e0\u4f4d\u65c5\u884c\u8005\uff1f"),
    ("budget_cny", "\u8fd9\u6b21\u65c5\u884c\u7684\u603b\u9884\u7b97\u662f\u591a\u5c11\u5143\uff1f"),
    ("start_date", "\u60a8\u8ba1\u5212\u4ece\u54ea\u5929\u5f00\u59cb\u51fa\u53d1\uff1f"),
    ("origin", "\u60a8\u4ece\u54ea\u91cc\u51fa\u53d1\uff1f"),
    ("return_time", "\u60a8\u9884\u8ba1\u51e0\u70b9\u8fd4\u7a0b\uff1f"),
)
_SCHEMA_CORRECTION_MESSAGE = (
    "schema correction: the previous response did not match the required JSON schema. "
    "Return only a valid JSON object that satisfies the schema."
)


class DeepSeekLanguageModel:
    """DeepSeek adapter with deterministic behavior around every model call."""

    def __init__(self, settings: Settings | None = None, chat: Any | None = None) -> None:
        if chat is None:
            settings = settings or Settings()
            api_key = (
                settings.deepseek_api_key.get_secret_value()
                if settings.deepseek_api_key is not None
                else None
            )
            chat = ChatOpenAI(
                model=settings.deepseek_model,
                api_key=api_key,
                base_url=settings.deepseek_base_url,
                temperature=0.2,
            )
        self._chat = chat

    def parse_request(self, text: str, previous: TravelRequest | None = None) -> TravelRequest:
        parsed = self._invoke_structured(
            TravelRequest,
            [
                {
                    "role": "system",
                    "content": (
                        "Extract only travel constraints stated by the user. "
                        "Leave unknown optional values out of the JSON response."
                    ),
                },
                {"role": "user", "content": text},
            ],
        )
        updates = parsed.model_dump(exclude_none=True, exclude_unset=True)
        if previous is None:
            return TravelRequest.model_validate(updates)
        return TravelRequest.model_validate({**previous.model_dump(), **updates})

    def clarifying_question(self, request: TravelRequest) -> str | None:
        for field_name, question in _CLARIFYING_QUESTIONS:
            if getattr(request, field_name) is None:
                return question
        return None

    def explain_candidates(self, request: TravelRequest, candidates: list[Itinerary]) -> str:
        messages = [
            {
                "role": "system",
                "content": (
                    "Explain the candidate itineraries in concise Chinese. "
                    "State practical trade-offs, not hidden reasoning."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "request": request.model_dump(mode="json"),
                        "candidates": [candidate.model_dump(mode="json") for candidate in candidates],
                    },
                    ensure_ascii=False,
                ),
            },
        ]
        try:
            response = self._chat.invoke(messages)
            return self._response_content(response)
        except Exception as error:
            raise LanguageModelUnavailable("Candidate explanation is unavailable") from error

    def parse_replan_request(self, text: str, selected: Itinerary) -> ReplanRequest:
        return self._invoke_structured(
            ReplanRequest,
            [
                {
                    "role": "system",
                    "content": (
                        "Extract a structured revision request for the selected itinerary. "
                        "Use activity IDs and day numbers from the supplied itinerary only."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {"request": text, "selected": selected.model_dump(mode="json")},
                        ensure_ascii=False,
                    ),
                },
            ],
        )

    def _invoke_structured(self, schema: type[ModelT], messages: list[dict[str, str]]) -> ModelT:
        try:
            structured_chat = self._chat.with_structured_output(schema, method="json_mode")
        except Exception as error:
            raise LanguageModelUnavailable("Structured language-model output is unavailable") from error
        for attempt in range(2):
            attempt_messages = messages
            if attempt == 1:
                attempt_messages = [
                    *messages,
                    {"role": "system", "content": _SCHEMA_CORRECTION_MESSAGE},
                ]
            try:
                response = structured_chat.invoke(attempt_messages)
            except OutputParserException as error:
                if attempt == 1:
                    raise LanguageModelUnavailable(
                        "Structured language-model output is unavailable"
                    ) from error
                continue
            except Exception as error:
                raise LanguageModelUnavailable("Structured language-model output is unavailable") from error
            try:
                return schema.model_validate(response)
            except (TypeError, ValueError, ValidationError) as error:
                if attempt == 1:
                    raise LanguageModelUnavailable(
                        "Structured language-model output is unavailable"
                    ) from error
        raise AssertionError("The retry loop always returns or raises")

    @staticmethod
    def _response_content(response: Any) -> str:
        if isinstance(response, str):
            return response
        if isinstance(response, dict) and isinstance(response.get("content"), str):
            return response["content"]
        content = getattr(response, "content", None)
        if isinstance(content, str):
            return content
        raise ValueError("Chat response does not contain text content")
