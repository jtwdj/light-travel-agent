"""Public, bounded LangGraph orchestration of travel planning tools."""

import json
from collections.abc import Callable
from copy import deepcopy
from datetime import UTC, date, datetime, timedelta
from typing import Literal, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph

from light_travel.catalog import PlaceCatalog
from light_travel.destinations import SUPPORTED_DESTINATIONS, canonical_destination
from light_travel.llm import LanguageModelUnavailable, TravelLanguageModel
from light_travel.models import (
    BudgetBreakdown,
    Itinerary,
    Place,
    PlanIssue,
    TravelRequest,
    WeatherDay,
)
from light_travel.planner import CandidatePlanner
from light_travel.tools.budget import calculate_budget
from light_travel.tools.validation import validate_plan
from light_travel.tools.weather import FallbackWeatherClient, WeatherUnavailable

MAX_REVISIONS = 2
# External collaborators can raise library-specific exceptions; keep this broad
# only inside the small call sites below and never expose exception text publicly.
_COLLABORATOR_ERRORS = Exception


class ToolEvent(TypedDict):
    tool: str
    status: Literal["success", "unavailable", "error"]
    timestamp: str


class SourceRecord(TypedDict):
    tool: str
    source: str
    retrieved_at: str
    is_fallback: bool


class TravelState(TypedDict, total=False):
    """Session facts and concise public outcomes; never model messages or reasoning."""

    user_text: str
    request: TravelRequest | None
    clarifying_question: str | None
    weather: list[WeatherDay]
    places: dict[str, Place]
    candidates: list[Itinerary]
    selected: Itinerary | None
    issues: list[PlanIssue]
    candidate_issues: dict[str, list[PlanIssue]]
    revision_count: int
    tool_events: list[ToolEvent]
    status: Literal["planning", "awaiting_user", "ready", "needs_user_choice", "error"]
    warnings: list[str]
    sources: list[SourceRecord]
    explanation: str


class WeatherClient(Protocol):
    def lookup(self, city: str, start: date, end: date) -> list[WeatherDay]: ...


BudgetTool = Callable[[Itinerary, TravelRequest], BudgetBreakdown]
ValidationTool = Callable[
    [Itinerary, TravelRequest, dict[str, Place], list[WeatherDay]], list[PlanIssue]
]


def _timestamp() -> str:
    return datetime.now(UTC).isoformat()


def _event(tool: str, status: Literal["success", "unavailable", "error"] = "success") -> ToolEvent:
    return {"tool": tool, "status": status, "timestamp": _timestamp()}


def _source(tool: str, source: str, *, fallback: bool = False) -> SourceRecord:
    return {
        "tool": tool,
        "source": source,
        "retrieved_at": _timestamp(),
        "is_fallback": fallback,
    }


def _unique(messages: list[str]) -> list[str]:
    return list(dict.fromkeys(messages))


def _empty_state() -> TravelState:
    return {
        "request": None,
        "clarifying_question": None,
        "weather": [],
        "places": {},
        "candidates": [],
        "selected": None,
        "issues": [],
        "candidate_issues": {},
        "revision_count": 0,
        "tool_events": [],
        "warnings": [],
        "sources": [],
        "explanation": "",
        "status": "planning",
    }


class TravelAgent:
    """Build two alternatives, reviewing each after at most two revision rounds.

    Events, warnings and revision counts describe the current turn. Request facts
    carry forward across clarification turns. Selection belongs to the caller;
    fresh initial planning clears an old selection. Local replanning is separate.
    """

    def __init__(
        self,
        language_model: TravelLanguageModel,
        weather_client: WeatherClient,
        planner: CandidatePlanner,
        *,
        fallback_weather_client: WeatherClient | None = None,
        budget_tool: BudgetTool = calculate_budget,
        validation_tool: ValidationTool = validate_plan,
    ) -> None:
        self.language_model = language_model
        self.weather_client = weather_client
        self.fallback_weather_client = fallback_weather_client or FallbackWeatherClient()
        self.planner = planner
        self.budget_tool = budget_tool
        self.validation_tool = validation_tool
        graph = StateGraph(TravelState)
        for name in (
            "parse_request",
            "clarify_requirements",
            "gather_facts",
            "build_candidates",
            "calculate_costs",
            "review_plan",
            "revise_plan",
            "present_plan",
            "needs_user_choice",
        ):
            graph.add_node(name, getattr(self, name))
        graph.add_edge(START, "parse_request")
        graph.add_conditional_edges("parse_request", self._after_parse)
        graph.add_edge("clarify_requirements", END)
        graph.add_conditional_edges("gather_facts", self._after_gather)
        graph.add_conditional_edges("build_candidates", self._after_build)
        graph.add_conditional_edges("calculate_costs", self._after_costs)
        graph.add_conditional_edges("review_plan", self._after_review)
        graph.add_conditional_edges("revise_plan", self._after_revision)
        graph.add_edge("present_plan", END)
        graph.add_edge("needs_user_choice", END)
        self.graph = graph.compile()

    def run_turn(self, state: TravelState, user_text: str) -> TravelState:
        # Independent snapshots also protect callers from injected tool mutations.
        snapshot = _empty_state()
        snapshot.update(
            deepcopy({k: v for k, v in state.items() if k in TravelState.__annotations__})
        )
        snapshot["user_text"] = user_text
        if snapshot.get("selected") is not None and not self._looks_like_fresh_request(user_text) and callable(
            getattr(self.language_model, "parse_replan_request", None)
        ):
            return self._run_replan_turn(snapshot)
        return self.graph.invoke(snapshot, config={"recursion_limit": 32})

    @staticmethod
    def _looks_like_fresh_request(user_text: str) -> bool:
        try:
            payload = json.loads(user_text)
        except (TypeError, ValueError):
            return False
        return isinstance(payload, dict) and bool(
            set(payload) & {"destination", "start_date", "days", "travelers", "budget_cny"}
        )

    def _run_replan_turn(self, state: TravelState) -> TravelState:
        selected = state["selected"]
        try:
            change = self.language_model.parse_replan_request(state["user_text"], selected)
        except LanguageModelUnavailable:
            return {
                **state,
                "status": "error",
                "issues": [],
                "warnings": _unique([*state.get("warnings", []), "行程调整请求暂不可用，请重试。"]),
            }
        events = [*state.get("tool_events", []), _event("parse_replan")]
        request = state["request"]
        if request is None or request.budget_cny is None:
            return {**state, "status": "error", "issues": [], "warnings": _unique([*state.get("warnings", []), "无法在缺少预算时调整行程。"])}
        if change.budget_delta_cny > 0:
            return {**state, "status": "error", "issues": [], "warnings": _unique([*state.get("warnings", []), "预算调整只能降低预算目标。"])}
        target_budget = request.budget_cny + change.budget_delta_cny
        if target_budget <= 0:
            return {**state, "status": "error", "issues": [], "warnings": _unique([*state.get("warnings", []), "调整后的预算必须大于零。"])}
        target_request = request.model_copy(update={"budget_cny": target_budget})
        try:
            catalog = PlaceCatalog(list(state.get("places", {}).values()))
            replanned = self._observed_planner(events, catalog).replan_affected_scope(
                selected,
                change,
                request,
                state.get("weather", []),
            )
        except _COLLABORATOR_ERRORS:
            return {
                **state,
                "status": "error",
                "tool_events": [*events, _event("replan_affected_scope", "error")],
                "warnings": _unique([*state.get("warnings", []), "行程调整暂不可用，请重试。"]),
            }
        events.append(_event("replan_affected_scope"))
        try:
            replanned.budget = self.budget_tool(replanned, target_request)
            events.append(_event("calculate_budget"))
            issues = self.validation_tool(
                replanned,
                target_request,
                state.get("places", {}),
                state.get("weather", []),
            )
            events.append(_event("validate_plan"))
        except _COLLABORATOR_ERRORS:
            return {
                **state,
                "selected": replanned,
                "status": "error",
                "tool_events": [*events, _event("calculate_budget", "error")],
                "warnings": _unique([*state.get("warnings", []), "行程调整后的预算或冲突检查暂不可用，请重试。"]),
            }
        previous_total = selected.budget.total_cny if selected.budget else None
        if previous_total is None:
            previous_total = self.budget_tool(selected, request).total_cny
            events.append(_event("calculate_budget"))
        replanned.diff = self.planner._replan_diff(
            selected,
            replanned,
            previous_total,
        )
        candidates = [
            replanned if candidate.id == selected.id else candidate
            for candidate in state.get("candidates", [])
        ]
        return {
            **state,
            "selected": replanned,
            "candidates": candidates,
            "issues": issues,
            "candidate_issues": {replanned.id: issues},
            "revision_count": 0,
            "tool_events": events,
            "status": "needs_user_choice" if issues else "ready",
            "warnings": _unique([*state.get("warnings", []), *replanned.warnings]),
            "explanation": state.get("explanation", ""),
        }

    def parse_request(self, state: TravelState) -> TravelState:
        try:
            request = self.language_model.parse_request(state["user_text"], state.get("request"))
            question = self.language_model.clarifying_question(request)
        except LanguageModelUnavailable:
            return {
                "request": state.get("request"),
                "clarifying_question": None,
                "explanation": "",
                "status": "error",
                "tool_events": [],
                "warnings": _unique([*state.get("warnings", []), "需求解析暂不可用，请重试。"]),
            }
        canonical = canonical_destination(request.destination)
        if canonical is None:
            supported = "、".join(SUPPORTED_DESTINATIONS)
            question = f"当前支持的目的地包括：{supported}。请重新选择一个目的地。"
        elif question is None and request.days is None:
            question = "这次计划旅行几天（2至5天）？"
        return {
            **_empty_state(),
            "request": request,
            "clarifying_question": question,
        }

    @staticmethod
    def _after_parse(
        state: TravelState,
    ) -> Literal["clarify_requirements", "gather_facts", "__end__"]:
        if state["status"] == "error":
            return END
        return "clarify_requirements" if state["clarifying_question"] else "gather_facts"

    @staticmethod
    def clarify_requirements(state: TravelState) -> TravelState:
        return {"status": "awaiting_user"}

    def gather_facts(self, state: TravelState) -> TravelState:
        request = state["request"]
        start = request.start_date
        end = start + timedelta(days=request.days - 1)
        events, warnings, sources = [], [], []
        fallback = False
        try:
            weather = self.weather_client.lookup(request.destination, start, end)
            events.append(_event("weather_lookup"))
        except WeatherUnavailable:
            events.append(_event("weather_lookup", "unavailable"))
            fallback = True
            try:
                weather = self.fallback_weather_client.lookup(request.destination, start, end)
            except (WeatherUnavailable, OSError, ValueError, TypeError):
                weather = []
                events.append(_event("weather_fallback", "unavailable"))
                sources.append(_source("weather_fallback", "unavailable", fallback=True))
                warnings.append("实时天气不可用，演示天气也不可用；请在出发前另行确认天气。")
            else:
                events.append(_event("weather_fallback"))
                sources.append(_source("weather_fallback", "fallback", fallback=True))
                warnings.append("实时天气不可用，已查询预置演示天气；演示数据不代表实时预报。")
        weather = [day for day in weather if start <= day.date <= end]
        for name in sorted({day.source for day in weather}):
            if not (fallback and name == "fallback"):
                sources.append(
                    _source(
                        "weather_lookup" if not fallback else "weather_fallback",
                        name,
                        fallback=fallback,
                    )
                )
        missing = [
            (start + timedelta(days=offset)).isoformat()
            for offset in range(request.days)
            if start + timedelta(days=offset) not in {day.date for day in weather}
        ]
        if missing:
            warnings.append(f"以下日期缺少天气数据，无法核验雨天风险：{', '.join(missing)}。")
        try:
            destination = canonical_destination(request.destination)
            if destination is None:
                raise ValueError("unsupported destination")
            places = self.planner.catalog.for_destination(destination).search(
                set(), None, "high", set()
            )
        except _COLLABORATOR_ERRORS:
            return {
                "status": "error",
                "weather": weather,
                "places": {},
                "tool_events": [*state["tool_events"], *events, _event("search_places", "error")],
                "warnings": _unique([*state["warnings"], *warnings, "地点资料暂不可用，请重试。"]),
                "sources": sources,
            }
        events.append(_event("search_places"))
        sources.extend(
            _source("search_places", name) for name in sorted({p.source for p in places})
        )
        sources.append(
            _source("estimate_route", "Coordinate-based planning estimate; not live navigation")
        )
        sources.append(
            _source("calculate_budget", "Python cost calculation with estimated lodging and meals")
        )
        return {
            "weather": weather,
            "places": {place.id: place for place in places},
            "tool_events": [*state["tool_events"], *events],
            "warnings": warnings,
            "sources": sources,
        }

    @staticmethod
    def _after_gather(state: TravelState) -> Literal["build_candidates", "__end__"]:
        return END if state.get("status") == "error" else "build_candidates"

    def _observed_planner(
        self, events: list[ToolEvent], catalog: PlaceCatalog | None = None
    ) -> CandidatePlanner:
        """Deep-clone mutable planner/tool state before adding route observation.

        This requires injected planners and bound route-tool owners to support
        ``deepcopy``. Free functions remain the same callable; route functions
        should therefore be pure or close only over immutable configuration.
        """
        planner = deepcopy(self.planner)
        if catalog is not None:
            planner.catalog = catalog
        route_tool = planner.route_tool

        def observed_route(origin, destination):
            try:
                result = route_tool(origin, destination)
            except _COLLABORATOR_ERRORS as error:
                events.append(_event("estimate_route", "error"))
                raise RuntimeError("route tool unavailable") from error
            events.append(_event("estimate_route"))
            return result

        planner.route_tool = observed_route
        return planner

    @staticmethod
    def _after_build(state: TravelState) -> Literal["calculate_costs", "__end__"]:
        return END if state.get("status") == "error" else "calculate_costs"

    @staticmethod
    def _after_costs(state: TravelState) -> Literal["review_plan", "__end__"]:
        return END if state.get("status") == "error" else "review_plan"

    @staticmethod
    def _after_revision(state: TravelState) -> Literal["calculate_costs", "__end__"]:
        return END if state.get("status") == "error" else "calculate_costs"

    def build_candidates(self, state: TravelState) -> TravelState:
        events = []
        try:
            catalog = PlaceCatalog(list(state.get("places", {}).values()))
            candidates = self._observed_planner(events, catalog).build_candidates(
                state["request"], state["weather"]
            )
        except _COLLABORATOR_ERRORS:
            return {
                "status": "error",
                "candidates": state.get("candidates", []),
                "tool_events": [
                    *state["tool_events"],
                    *events,
                    _event("build_candidates", "error"),
                ],
                "warnings": _unique([*state["warnings"], "候选方案暂不可用，请重试。"]),
            }
        return {"candidates": candidates, "tool_events": [*state["tool_events"], *events]}

    def calculate_costs(self, state: TravelState) -> TravelState:
        candidates, events = [], []
        for candidate in state["candidates"]:
            priced = candidate.model_copy(deep=True)
            try:
                priced.budget = self.budget_tool(priced, state["request"])
            except _COLLABORATOR_ERRORS:
                candidates.append(priced)
                return {
                    "status": "error",
                    "candidates": candidates + state["candidates"][len(candidates) :],
                    "tool_events": [
                        *state["tool_events"],
                        *events,
                        _event("calculate_budget", "error"),
                    ],
                    "warnings": _unique([*state["warnings"], "预算计算暂不可用，请重试。"]),
                }
            candidates.append(priced)
            events.append(_event("calculate_budget"))
        return {"candidates": candidates, "tool_events": [*state["tool_events"], *events]}

    def review_plan(self, state: TravelState) -> TravelState:
        by_candidate, events = {}, []
        for candidate in state["candidates"]:
            try:
                by_candidate[candidate.id] = self.validation_tool(
                    candidate, state["request"], state["places"], state["weather"]
                )
            except _COLLABORATOR_ERRORS:
                return {
                    "status": "error",
                    "issues": [issue for group in by_candidate.values() for issue in group],
                    "candidate_issues": by_candidate,
                    "tool_events": [
                        *state["tool_events"],
                        *events,
                        _event("validate_plan", "error"),
                    ],
                    "warnings": _unique([*state["warnings"], "冲突检查暂不可用，请重试。"]),
                }
            events.append(_event("validate_plan"))
        issues = [issue for group in by_candidate.values() for issue in group]
        return {
            "issues": issues,
            "candidate_issues": by_candidate,
            "tool_events": [*state["tool_events"], *events],
        }

    @staticmethod
    def _after_review(
        state: TravelState,
    ) -> Literal["present_plan", "revise_plan", "needs_user_choice", "__end__"]:
        if state.get("status") == "error":
            return END
        if not state["issues"]:
            return "present_plan"
        return "revise_plan" if state["revision_count"] < MAX_REVISIONS else "needs_user_choice"

    def revise_plan(self, state: TravelState) -> TravelState:
        events, candidates = [], []
        catalog = PlaceCatalog(list(state.get("places", {}).values()))
        planner = self._observed_planner(events, catalog)
        for candidate in state["candidates"]:
            issues = state["candidate_issues"][candidate.id]
            if issues:
                try:
                    candidate = planner.revise(candidate, issues, state["request"])
                except _COLLABORATOR_ERRORS:
                    return {
                        "status": "error",
                        "candidates": candidates + state["candidates"][len(candidates) :],
                        "revision_count": state["revision_count"] + 1,
                        "tool_events": [
                            *state["tool_events"],
                            *events,
                            _event("revise_plan", "error"),
                        ],
                        "warnings": _unique([*state["warnings"], "方案修正暂不可用，请重试。"]),
                    }
                events.append(_event("revise_plan"))
            candidates.append(candidate)
        return {
            "candidates": candidates,
            "revision_count": state["revision_count"] + 1,
            "tool_events": [*state["tool_events"], *events],
        }

    def _presentation(self, state: TravelState) -> TravelState:
        warnings = _unique(
            [
                *state["warnings"],
                *(warning for candidate in state["candidates"] for warning in candidate.warnings),
            ]
        )
        try:
            explanation = self.language_model.explain_candidates(
                state["request"], state["candidates"]
            )
        except LanguageModelUnavailable:
            warnings.append("方案说明暂不可用，可重试；行程及预算已保留。")
            explanation = "轻松经典版活动较少，丰富体验版活动更多，请比较预算、强度和风险提示。"
        return {"explanation": explanation, "warnings": warnings}

    def present_plan(self, state: TravelState) -> TravelState:
        return {**self._presentation(state), "status": "ready"}

    def needs_user_choice(self, state: TravelState) -> TravelState:
        result = self._presentation(state)
        message = "已完成两轮自动修正，仍有冲突。请考虑增加预算、减少天数或放宽活动限制后重试。"
        return {
            **result,
            "status": "needs_user_choice",
            "warnings": _unique([*result["warnings"], message]),
            "explanation": f"{result['explanation']}\n{message}",
        }
