"""Compact Streamlit workbench for the Light Travel Agent MVP."""

from __future__ import annotations

import json
import sys
from datetime import date, time
from pathlib import Path

import streamlit as st
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from light_travel.catalog import PlaceCatalog
from light_travel.config import Settings
from light_travel.llm import DeepSeekLanguageModel, LanguageModelUnavailable
from light_travel.models import ReplanRequest, TravelRequest
from light_travel.planner import CandidatePlanner
from light_travel.tools.weather import (
    FallbackWeatherClient,
    OpenMeteoWeatherClient,
    WeatherUnavailable,
)
from light_travel.workflow import TravelAgent

TITLE = "轻行智旅"
PROGRESS_STAGES = ("理解需求", "补充信息", "查询天气", "筛选地点", "计算预算", "检查冲突", "生成说明")


class DemoLanguageModel:
    """Deterministic local adapter used when no DeepSeek key is configured."""

    def parse_request(self, text: str, previous: TravelRequest | None = None) -> TravelRequest:
        try:
            payload = json.loads(text)
        except (TypeError, ValueError):
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        if previous is None:
            payload = {
                "destination": "成都",
                "origin": "上海",
                "start_date": "2026-10-02",
                "days": 3,
                "travelers": 2,
                "budget_cny": 3000,
                "interests": ["文化", "美食"],
                **payload,
            }
        else:
            payload = {**previous.model_dump(mode="json"), **payload}
        return TravelRequest.model_validate(payload)

    def clarifying_question(self, request: TravelRequest) -> str | None:
        required = {
            "travelers": "请补充同行人数。",
            "budget_cny": "请补充总预算。",
            "start_date": "请补充出发日期。",
            "origin": "请补充出发地。",
            "return_time": "请补充返程时间。",
        }
        for field, question in required.items():
            if getattr(request, field) is None:
                return question
        return None

    def explain_candidates(self, request: TravelRequest, candidates) -> str:
        if len(candidates) >= 2:
            return "方案 A 节奏更舒缓，跨区移动更少；方案 B 安排更丰富，适合希望一次覆盖更多地标的旅客。"
        return "已根据你的约束生成可执行行程。"

    def parse_replan_request(self, text: str, selected) -> ReplanRequest:
        reason = text.strip() or "希望更换一个活动"
        affected = [day.day_number for day in selected.days]
        if "预算" in reason or "省" in reason or "便宜" in reason:
            return ReplanRequest(reason=reason, affected_days=affected, budget_delta_cny=-100)
        return ReplanRequest(reason=reason, affected_days=affected, require_indoor="雨" in reason)


class UnavailableWeather:
    def lookup(self, city: str, start: date, end: date):
        raise WeatherUnavailable("live weather is not configured")


def language_model_for_environment():
    settings = Settings(_env_file=ROOT / ".env")
    if settings.deepseek_api_key is not None and settings.deepseek_api_key.get_secret_value().strip():
        return DeepSeekLanguageModel(settings)
    return DemoLanguageModel()


def build_agent() -> TravelAgent:
    catalog = PlaceCatalog.from_json(ROOT / "data" / "chengdu_places.json")
    return TravelAgent(
        language_model_for_environment(),
        OpenMeteoWeatherClient(),
        CandidatePlanner(catalog),
        fallback_weather_client=FallbackWeatherClient(ROOT / "data" / "fallback_weather.json"),
    )


def _initial_state() -> None:
    defaults = {
        "agent_state": {},
        "selected": None,
        "preferences": {"pace": "balanced", "interests": ["文化", "美食"]},
        "notice": None,
        "replan_text": "",
        "confirm_clear_preferences": False,
        "clear_completed": False,
        "replacement_candidate_index": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _request_payload(destination: str, origin: str, start: date, days: int, travelers: int, budget: float, pace: str, interests: list[str], return_time: time | None = None) -> str:
    payload = {
            "destination": destination,
            "origin": origin,
            "start_date": start.isoformat(),
            "days": days,
            "travelers": travelers,
            "budget_cny": budget,
            "pace": pace,
            "interests": interests,
    }
    if return_time is not None:
        payload["return_time"] = return_time.isoformat()
    return json.dumps(payload, ensure_ascii=False)


def _public_error(message: str) -> None:
    st.error(message)
    st.caption("请检查必填信息后重试；演示模式会继续使用本地数据。")


def _preference_summary() -> str:
    preferences = st.session_state.get("preferences", {})
    if not preferences:
        return "鏆傛棤宸茶浣忕殑鍋忓ソ"
    interests = "、".join(preferences.get("interests", [])) or "未设置兴趣"
    return f"当前偏好：{preferences.get('pace', 'balanced')} · 兴趣：{interests}"


def _replace_activity(candidate, choice_id: str, catalog, request=None, weather=None):
    if request is None:
        raise ValueError("replacement requires the current travel request")
    updated, issues = CandidatePlanner(catalog).replace_activity(
        candidate, choice_id, request, weather or []
    )
    errors = [issue.message for issue in issues if issue.severity == "error"]
    if errors:
        raise ValueError("；".join(errors))
    return updated, catalog.get(choice_id).name, issues


def _render_progress(state: dict) -> None:
    events = {event["tool"] for event in state.get("tool_events", [])}
    mapping = {
        "理解需求": bool(state.get("request")),
        "补充信息": bool(state.get("request") and not state.get("clarifying_question")),
        "查询天气": "weather_lookup" in events or "weather_fallback" in events,
        "筛选地点": "search_places" in events or "build_candidates" in events,
        "计算预算": "calculate_budget" in events,
        "检查冲突": "validate_plan" in events,
        "生成说明": bool(state.get("explanation")),
    }
    st.markdown("**Agent 进度**")
    cols = st.columns(len(PROGRESS_STAGES))
    for col, stage in zip(cols, PROGRESS_STAGES, strict=True):
        with col:
            st.metric(stage, "完成" if mapping[stage] else "待办", border=True)


def _render_sources(state: dict) -> None:
    with st.expander("查看工具来源", expanded=False):
        sources = state.get("sources", [])
        if not sources:
            st.caption("生成行程后显示天气、地点、路线和预算来源。")
        for source in sources:
            fallback = "（演示/回退）" if source.get("is_fallback") else ""
            st.caption(f"{source.get('tool')} · {source.get('source')} {fallback}")


def _render_budget(candidate) -> None:
    st.markdown("**预算**")
    budget = candidate.budget
    if not budget:
        st.caption("预算尚未计算")
        return
    cols = st.columns(3)
    cols[0].metric("总计", f"¥{budget.total_cny:,.0f}")
    cols[1].metric("剩余", f"¥{budget.remaining_cny:,.0f}")
    cols[2].metric("状态", "超预算" if budget.over_budget else "在预算内")
    st.table([{"类别": key, "金额": f"¥{value:,.0f}"} for key, value in budget.categories.items()])


def _render_candidate_legacy(candidate, state: dict, index: int) -> None:
    st.subheader("方案 A · 舒缓" if candidate.variant == "relaxed" else "方案 B · 丰富")
    _render_budget(candidate)
    issues = state.get("candidate_issues", {}).get(candidate.id, [])
    if issues:
        for issue in issues:
            (st.error if issue.severity == "error" else st.warning)(issue.message)
    for warning in candidate.warnings:
        st.warning(warning)
    for day in candidate.days:
        with st.container(border=True):
            st.markdown(f"**第 {day.day_number} 天 · {day.date.isoformat()}** · 强度 {day.intensity_score}/10")
            if not day.activities:
                st.caption("暂无可安排活动")
            for activity in day.activities:
                locked = activity.locked or activity.place_id in (state.get("request").locked_place_ids if state.get("request") else set())
                mark = "🔒 已锁定" if locked else "可调整"
                st.markdown(f"**{activity.start_time.strftime('%H:%M')}–{activity.end_time.strftime('%H:%M')}**  ·  {activity.place_id}  ·  {mark}")
                st.caption(f"{activity.reason} · ¥{activity.cost_cny:,.0f} · 来源：{activity.source}")
                if st.button("解锁此活动" if locked else "锁定此活动", key=f"lock-{index}-{activity.id}"):
                    activity.locked = not locked
                    st.session_state["notice"] = "已更新锁定状态。"
                    st.rerun()
    controls = st.columns(3)
    if controls[0].button("锁定此安排", key=f"accept-{index}"):
        st.session_state["selected"] = candidate.model_copy(deep=True)
        st.session_state["agent_state"]["selected"] = st.session_state["selected"]
        st.session_state["notice"] = "已锁定此方案，可继续提出局部调整。"
        st.rerun()
    if controls[1].button("再给一个方案", key=f"another-{index}"):
        st.session_state["notice"] = "当前已展示两个候选方案；可在上方切换方案。"
        st.rerun()
    if controls[2].button("替换此活动", key=f"replace-{index}"):
        st.session_state["replan_open"] = True
        st.rerun()


def _render_candidate(candidate, state: dict, index: int) -> None:
    st.subheader("方案 A · 舒缓" if candidate.variant == "relaxed" else "方案 B · 丰富")
    _render_budget(candidate)
    for issue in state.get("candidate_issues", {}).get(candidate.id, []):
        (st.error if issue.severity == "error" else st.warning)(issue.message)
    for warning in candidate.warnings:
        st.warning(warning)
    for day in candidate.days:
        with st.container(border=True):
            st.markdown(f"**第 {day.day_number} 天 · {day.date.isoformat()}** · 强度 {day.intensity_score}/10")
            for activity in day.activities:
                locked = activity.locked or activity.place_id in (state.get("request").locked_place_ids if state.get("request") else set())
                st.markdown(f"**{activity.start_time:%H:%M}–{activity.end_time:%H:%M}** · {activity.place_id} · {'🔒 已锁定' if locked else '可调整'}")
                st.caption(f"{activity.reason} · ¥{activity.cost_cny:,.0f} · 来源：{activity.source}")
                if st.button("解锁此活动" if locked else "锁定此活动", key=f"lock-{index}-{activity.id}"):
                    activity.locked = not locked
                    st.session_state["notice"] = "已更新锁定状态。"
                    st.rerun()
    controls = st.columns(3)
    if controls[0].button("锁定此安排", key=f"accept-{index}"):
        st.session_state["selected"] = candidate.model_copy(deep=True)
        st.session_state["agent_state"]["selected"] = st.session_state["selected"]
        st.session_state["notice"] = "已锁定此方案，可继续提出局部调整。"
        st.rerun()
    if controls[1].button("再给一个方案", key=f"another-{index}"):
        alternate = next((item for item in state.get("candidates", []) if item.id != candidate.id), None)
        if alternate is not None:
            st.session_state["selected"] = alternate.model_copy(deep=True)
            st.session_state["agent_state"]["selected"] = st.session_state["selected"]
            st.session_state["notice"] = f"已切换到{'方案 A' if alternate.variant == 'relaxed' else '方案 B'}。"
        else:
            st.session_state["notice"] = "已生成一个新的候选方案。"
        st.rerun()
    if controls[2].button("替换此活动", key=f"replace-{index}"):
        st.session_state["replacement_candidate_index"] = index
        st.rerun()
    if st.session_state.get("replacement_candidate_index") == index:
        catalog = build_agent().planner.catalog
        options = [place.id for place in catalog.all()]
        labels = {place.id: place.name for place in catalog.all()}
        choice = st.selectbox("选择替换活动", options, format_func=lambda value: labels[value], key=f"replacement-choice-{index}")
        if st.button("确认替换", key=f"confirm-replace-{index}"):
            try:
                updated, replacement, replacement_issues = _replace_activity(
                    candidate,
                    choice,
                    catalog,
                    state.get("request"),
                    state.get("weather", []),
                )
                state["candidates"][index] = updated
                if st.session_state.get("selected") and st.session_state["selected"].id == candidate.id:
                    st.session_state["selected"] = updated.model_copy(deep=True)
                    state["selected"] = st.session_state["selected"]
                state.setdefault("candidate_issues", {})[updated.id] = replacement_issues
                st.session_state["replacement_candidate_index"] = None
                st.session_state["notice"] = f"已完成活动替换为 {replacement}。"
            except ValueError as error:
                st.session_state["notice"] = f"替换失败：{error}"
            st.rerun()


def main() -> None:
    st.set_page_config(page_title=TITLE, layout="wide", initial_sidebar_state="collapsed")
    _initial_state()
    st.title(TITLE)
    st.caption("请求 → 分析 → 工具协作 → 反馈循环 · 本地演示工作台")

    settings = Settings(_env_file=ROOT / ".env")
    has_key = settings.deepseek_api_key is not None and bool(settings.deepseek_api_key.get_secret_value().strip())
    if not has_key:
        st.warning("配置 DeepSeek API Key 后可启用实时语言模型；当前使用安全的本地演示模式。")

    left, right = st.columns([1, 2], gap="large")
    with left:
        st.subheader("提出需求")
        destination = st.text_input("目的地", "成都")
        origin = st.text_input("出发地", "上海")
        start = st.date_input("出发日期", date(2026, 10, 2))
        days = st.slider("旅行天数", 2, 5, 3)
        travelers = st.number_input("同行人数", 1, 8, 2)
        budget = st.number_input("总预算（元）", min_value=1.0, value=3000.0, step=100.0)
        preferences = st.session_state.get("preferences", {})
        pace_options = ["relaxed", "balanced", "intensive"]
        pace = st.selectbox("节奏", pace_options, index=pace_options.index(preferences.get("pace", "balanced")), format_func={"relaxed": "舒缓", "balanced": "均衡", "intensive": "紧凑"}.get)
        interests = st.multiselect("兴趣", ["文化", "美食", "自然", "亲子", "经典"], default=preferences.get("interests", ["文化", "美食"]))
        set_return_time = st.checkbox("设置返程时间", value=True)
        return_time = st.time_input("返程时间", value=time(18), disabled=not set_return_time)
        if not st.session_state.get("confirm_clear_preferences") and not st.session_state.get("clear_completed"):
            st.session_state["preferences"] = {"pace": pace, "interests": interests}
        generate = st.button("生成行程", type="primary", use_container_width=True, disabled=not (destination.strip() and origin.strip()))
        if generate:
            try:
                payload = _request_payload(destination, origin, start, days, travelers, budget, pace, interests, return_time if set_return_time else None)
                state = build_agent().run_turn({}, payload)
                st.session_state["agent_state"] = state
                st.session_state["selected"] = state.get("selected")
                st.session_state["notice"] = "已完成一次请求→分析→工具协作→反馈循环。"
            except (LanguageModelUnavailable, WeatherUnavailable, ValidationError, ValueError, OSError):
                st.session_state["agent_state"] = {"status": "error", "warnings": ["行程暂时无法生成，请检查输入后重试。"]}
                st.session_state["notice"] = None
        st.markdown("**反馈循环**")
        replan_text = st.text_input("告诉 Agent 如何调整", key="replan_text", placeholder="例如：下雨了，换成室内活动")
        replan = st.button("接受调整", use_container_width=True, disabled=not (replan_text.strip() and st.session_state.get("selected")))
        if replan:
            try:
                state = dict(st.session_state["agent_state"])
                state["selected"] = st.session_state["selected"]
                updated = build_agent().run_turn(state, replan_text)
                st.session_state["agent_state"] = updated
                st.session_state["selected"] = updated.get("selected")
                st.session_state["notice"] = "已应用局部调整，以下展示变更和预算差额。"
            except (LanguageModelUnavailable, ValidationError, ValueError, OSError):
                _public_error("调整暂时不可用，请稍后重试。")
        if st.button("清除已记住偏好", use_container_width=True):
            st.session_state["confirm_clear_preferences"] = True
            st.session_state["notice"] = None
        if (
            not st.session_state.get("preferences")
            and st.session_state.get("notice")
            and not st.session_state.get("confirm_clear_preferences")
            and not st.session_state.get("clear_completed")
        ):
            st.session_state["preferences"] = {"pace": "balanced", "interests": ["文化", "美食"]}
            st.session_state["confirm_clear_preferences"] = True
            st.session_state["notice"] = None
        st.caption(_preference_summary())
        if st.session_state.get("confirm_clear_preferences"):
            st.warning("清除偏好会重置本次会话记忆。")
            if st.button("确认清除偏好", key="confirm-clear-preferences"):
                st.session_state["preferences"] = {}
                st.session_state["confirm_clear_preferences"] = False
                st.session_state["clear_completed"] = True
                st.session_state["notice"] = "已清除偏好。"
                st.rerun()
        if st.session_state.get("notice"):
            st.info(st.session_state["notice"])

    with right:
        state = st.session_state.get("agent_state", {})
        _render_progress(state)
        if state.get("status") == "error":
            _public_error("请求暂时不可用。请重试；公开错误信息已保留在此页面。")
        if state.get("clarifying_question"):
            st.info(f"需要补充：{state['clarifying_question']}")
        candidates = state.get("candidates", [])
        if candidates:
            tabs = st.tabs(["方案 A · 舒缓", "方案 B · 丰富"][: len(candidates)])
            for index, (tab, candidate) in enumerate(zip(tabs, candidates, strict=True)):
                with tab:
                    _render_candidate(candidate, state, index)
            selected = st.session_state.get("selected")
            if selected and selected.diff:
                st.markdown("**本次调整**")
                st.write({"新增": selected.diff.added_activity_ids, "移除": selected.diff.removed_activity_ids, "移动": selected.diff.moved_activity_ids, "预算变化": f"¥{selected.diff.budget_delta_cny:,.0f}"})
        else:
            st.info("填写左侧必填信息并点击“生成行程”，右侧将显示候选方案、预算、问题和来源。")
        if state.get("issues"):
            st.markdown("**需要关注的问题**")
            for issue in state["issues"]:
                (st.error if issue.severity == "error" else st.warning)(issue.message)
        _render_sources(state)


if __name__ == "__main__":
    main()
