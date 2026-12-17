"""Mobile-first itinerary planner for Light Travel."""

from __future__ import annotations

import base64
import json
from html import escape
import sys
from datetime import date, time, datetime, timezone, timedelta
from pathlib import Path

import streamlit as st
from pydantic import ValidationError
from streamlit.errors import StreamlitSecretNotFoundError

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from light_travel.catalog import PlaceCatalog
from light_travel.config import Settings
from light_travel.destinations import SUPPORTED_DESTINATIONS
from light_travel.llm import DeepSeekLanguageModel, LanguageModelUnavailable
from light_travel.models import ReplanRequest, TravelRequest
from light_travel.packing import packing_list
from light_travel.planner import CandidatePlanner
from light_travel.tools.weather import (
    FallbackWeatherClient,
    OpenMeteoWeatherClient,
    WeatherUnavailable,
)
from light_travel.workflow import TravelAgent

TITLE = "轻行智旅"
PROGRESS_STAGES = (
    "理解需求",
    "补充信息",
    "查询天气",
    "筛选地点",
    "计算预算",
    "检查冲突",
    "生成说明",
)
TOOL_LABELS = {
    "parse_replan": "解析调整需求",
    "replan_affected_scope": "局部重排行程",
    "weather_lookup": "查询实时天气",
    "weather_fallback": "读取演示天气",
    "search_places": "筛选目的地",
    "estimate_route": "估算景点路线",
    "calculate_budget": "计算预算",
    "validate_plan": "检查行程冲突",
    "build_candidates": "生成候选方案",
    "revise_plan": "修正候选方案",
}
SOURCE_LABELS = {
    "open-meteo": "实时天气数据",
    "fallback": "演示天气数据",
    "unavailable": "数据暂不可用",
    "test-live-weather": "测试天气数据",
    "Coordinate-based planning estimate; not live navigation": "路线坐标估算（非实时导航）",
    "Python cost calculation with estimated lodging and meals": "住宿和餐饮估算预算",
}
VARIANT_LABELS = {"relaxed": "方案 A · 舒缓", "rich": "方案 B · 丰富"}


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
                "start_date": (date.today() + timedelta(days=1)).isoformat(),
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
            return "方案 A 预留更多休息时间，方案 B 尽量多安排景点。"
        return "已根据你的约束生成可执行行程。"

    def parse_replan_request(self, text: str, selected) -> ReplanRequest:
        reason = text.strip() or "希望更换一个活动"
        affected = [day.day_number for day in selected.days]
        if "预算" in reason or "省" in reason or "便宜" in reason:
            return ReplanRequest(reason=reason, affected_days=affected, budget_delta_cny=-100)
        return ReplanRequest(reason=reason, affected_days=affected, require_indoor="雨" in reason)


def language_model_for_environment():
    settings = Settings(_env_file=ROOT / ".env")
    cloud_key = None
    cloud_base_url = None
    cloud_model = None
    try:
        cloud_key = st.secrets.get("DEEPSEEK_API_KEY")
        cloud_base_url = st.secrets.get("DEEPSEEK_BASE_URL")
        cloud_model = st.secrets.get("DEEPSEEK_MODEL")
    except StreamlitSecretNotFoundError:
        # Streamlit raises when no local secrets file exists; .env remains supported.
        pass
    if cloud_key:
        settings = Settings(
            deepseek_api_key=str(cloud_key),
            deepseek_base_url=str(cloud_base_url or settings.deepseek_base_url),
            deepseek_model=str(cloud_model or settings.deepseek_model),
        )
    if (
        settings.deepseek_api_key is not None
        and settings.deepseek_api_key.get_secret_value().strip()
    ):
        return DeepSeekLanguageModel(settings)
    return DemoLanguageModel()


def build_agent() -> TravelAgent:
    catalog = PlaceCatalog.from_destination_json(ROOT / "data" / "china_places.json")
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
        "notice": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _request_payload(
    destination: str,
    origin: str,
    start: date,
    days: int,
    travelers: int,
    budget: float,
    pace: str,
    interests: list[str],
    return_time: time | None = None,
) -> str:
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


def html(markup):
    st.markdown(markup, unsafe_allow_html=True)


def header():
    art = base64.b64encode((ROOT / "assets/lake.svg").read_bytes()).decode()
    css = (ROOT / "assets/style.css").read_text(encoding="utf-8")
    st.html("<style>" + css.replace("ARTWORK", "data:image/svg+xml;base64," + art) + "</style>")
    with st.container(key="hero"):
        html('<div class="eyebrow">LIGHT TRAVEL</div>')
        st.title(TITLE)
        html('<div class="tagline">两种玩法，选你的节奏。</div>')


def form_view(model):
    draft = st.session_state.get("draft", {})
    today = datetime.now(timezone(timedelta(hours=8))).date()
    default = today + timedelta(days=1)
    mode = "本地演示" if isinstance(model, DemoLanguageModel) else "DeepSeek 已配置"
    with st.container(key="sheet"):
        html(f'<div class="heading">计划一次旅行<span class="mode">{mode}</span></div>')
        with st.form("request", border=False):
            a, b = st.columns(2)
            origin = a.text_input("出发城市", draft.get("origin", "上海"), max_chars=24).strip()
            destination = b.selectbox(
                "目的地",
                SUPPORTED_DESTINATIONS,
                index=SUPPORTED_DESTINATIONS.index(draft.get("destination", "成都")),
            )
            a, b = st.columns(2)
            start = a.date_input(
                "出发日期",
                max(today, draft.get("start", default)),
                min_value=today,
                format="YYYY/MM/DD",
            )
            end = b.time_input("返程时间", draft.get("end", time(18)), step=900)
            a, b = st.columns(2)
            travelers = a.number_input("同行人数", 1, 8, draft.get("travelers", 2))
            budget = b.number_input(
                "总预算（元）", min_value=1, value=draft.get("budget", 3000), step=100
            )
            days = st.pills(
                "旅行天数",
                [2, 3, 4, 5],
                default=draft.get("days", 3),
                format_func=lambda d: f"{d} 天",
                required=True,
                width="stretch",
                key="days",
            )
            paces = {"relaxed": "舒缓", "balanced": "均衡", "intensive": "紧凑"}
            pace = st.pills(
                "旅行节奏",
                list(paces),
                default=draft.get("pace", "balanced"),
                format_func=paces.get,
                required=True,
                width="stretch",
                key="pace",
            )
            interests = st.pills(
                "兴趣偏好 · 可多选",
                ["文化", "美食", "自然", "亲子", "经典"],
                selection_mode="multi",
                default=draft.get("interests", ["文化", "美食"]),
                width="stretch",
                key="interests",
            )
            submit = st.form_submit_button("生成行程", type="primary", width="stretch")
        if st.session_state.get("agent_state", {}).get("candidates"):
            if st.button("返回原行程", width="stretch"):
                st.session_state.editing = False
                st.rerun()
        if submit:
            if not origin or not days or not pace or not start or end is None:
                st.warning("请填写出发城市、日期和返程时间，并选好天数和节奏。")
                return
            if not travelers or not budget:
                st.warning("请填写同行人数和总预算。")
                return
            config = dict(
                origin=origin,
                destination=destination,
                start=start,
                end=end,
                days=days,
                travelers=travelers,
                budget=budget,
                pace=pace,
                interests=interests,
            )
            payload = _request_payload(
                destination, origin, start, days, travelers, budget, pace, interests, end
            )
            with st.spinner("正在核对天气、筛选地点并计算预算…"):
                state = run_agent({}, payload)
            if state.get("clarifying_question"):
                st.info(state["clarifying_question"])
            elif state.get("status") == "error" or not state.get("candidates"):
                st.error("暂时无法生成行程，请检查输入和模型配置后重试。")
            else:
                st.session_state.update(
                    draft=config,
                    agent_state=state,
                    selected=None,
                    editing=False,
                    active=0,
                    notice=None,
                    packed=set(),
                    trip=st.session_state.get("trip", 0) + 1,
                )
                st.rerun()
    html('<div class="foot">预算包含住宿、餐饮、门票和市内交通，不含城际往返。</div>')


def run_agent(state, text):
    try:
        return build_agent().run_turn(state, text)
    except (LanguageModelUnavailable, WeatherUnavailable, ValidationError, ValueError, OSError):
        return {"status": "error"}


def _render_progress(state):
    events = {
        event["tool"] for event in state.get("tool_events", []) if event["status"] == "success"
    }
    checked = [
        bool(state.get("request")),
        not state.get("clarifying_question"),
        bool(state.get("weather")),
        "search_places" in events,
        "calculate_budget" in events,
        "validate_plan" in events,
        bool(state.get("explanation")),
    ]
    with st.expander("规划过程与数据来源"):
        html(
            '<div class="steps">'
            + "".join(
                f'<div class="ok">✓ {stage}</div>' if ok else f'<div class="bad">— {stage}</div>'
                for stage, ok in zip(PROGRESS_STAGES, checked, strict=True)
            )
            + "</div>"
        )
        for source in state.get("sources", []):
            tool = TOOL_LABELS.get(source["tool"], "参考数据")
            value = SOURCE_LABELS.get(source["source"], source["source"])
            if source["tool"].startswith("weather") and not state.get("weather"):
                st.caption("天气 · 所选日期暂无预报，未用于安排活动。")
                continue
            st.caption(f"{tool} · {value}")
        st.caption("天气和景点开放情况请在出发前复核。")


def show_budget(candidate, request):
    budget = candidate.budget
    if not budget:
        st.caption("预算尚未计算。")
        return
    status = "超出" if budget.over_budget else "结余"
    ratio = min(100, 100 * budget.total_cny / request.budget_cny)
    color = "#b54620" if budget.over_budget else "#00776b"
    names = {"tickets": "门票", "lodging": "住宿", "meals": "餐饮", "local_transport": "市内交通"}
    amounts = "".join(
        f'<div class="label">{names[k]}<b>¥{v:,.0f}</b></div>' for k, v in budget.categories.items()
    )
    html(f"""<div class="line"><div><div class="label">{request.travelers} 人预估花费</div>
    <div class="number">¥{budget.total_cny:,.0f}</div></div>
    <div style="text-align:right"><div class="label">预算 ¥{request.budget_cny:,.0f}</div>
    <b style="color:{color}">{status} ¥{abs(budget.remaining_cny):,.0f}</b></div></div>
    <div class="bar"><div style="width:{ratio}%;background:{color}"></div></div>
    <div class="costs">{amounts}</div>""")
    st.caption("按示例价格估算，不含城际往返交通。")


def choose(index):
    state = st.session_state.agent_state
    candidate = state["candidates"][index]
    st.session_state.active = index
    st.session_state.selected = state["selected"] = candidate
    st.session_state.notice = (
        f"已选定{VARIANT_LABELS[candidate.variant]}，可勾选行李或调整雨天安排。"
    )


def toggle_activity(index, activity_id):
    state = st.session_state.agent_state
    candidate = state["candidates"][index]
    activity = candidate.activity_by_id(activity_id)
    activity.locked = not activity.locked
    if state.get("selected") and state["selected"].id == candidate.id:
        st.session_state.selected = state["selected"] = candidate


def rain():
    old = st.session_state.agent_state
    with st.spinner("正在核对可替换的室内活动…"):
        state = run_agent(old, "下雨了，请保留已锁定活动，只把各天的室外活动改成室内活动。")
    if state.get("status") == "error" or not state.get("selected"):
        st.session_state.notice = "调整未完成，已保留原行程。请稍后再试。"
        return
    revised = state["selected"]
    before = old["selected"]
    state["candidate_issues"] = {
        **old.get("candidate_issues", {}),
        **state.get("candidate_issues", {}),
    }
    st.session_state.agent_state = state
    st.session_state.selected = revised

    def names(plan, ids):
        return "、".join(state["places"][plan.activity_by_id(k).place_id].name for k in ids)

    diff = revised.diff
    if diff and diff.added_activity_ids:
        removed = names(before, diff.removed_activity_ids)
        added = names(revised, diff.added_activity_ids)
        st.session_state.notice = f"已用{added}替换{removed}，预算变化 {diff.budget_delta_cny:+.0f} 元。请复核剩余户外活动。"
    else:
        st.session_state.notice = "本次没有可替换的户外活动，原安排已保留。"


def check_item(key, widget):
    if st.session_state[widget]:
        st.session_state.packed.add(key)
    else:
        st.session_state.packed.discard(key)


def packing_view(candidate, state):
    items = packing_list(candidate, state["places"], state["weather"])
    packed = st.session_state.packed
    done = sum(item.key in packed for item in items)
    with st.container(key="packed"):
        html(
            f'<div class="heading">智能行李清单<span class="badge">已装好 {done} / {len(items)}</span></div>'
        )
        st.progress(done / len(items))
        if done == len(items):
            st.success("行李收拾好了，祝你旅途愉快！")
        else:
            st.caption("根据已选行程和可用预报整理。勾选记录保留在本次会话中。")
        for item in items:
            widget = f"pack-{st.session_state.trip}-{item.key}"
            st.checkbox(
                f"**{item.title}**  \n:gray[{item.reason}]",
                width="stretch",
                value=item.key in packed,
                key=widget,
                help=None,
                on_change=check_item,
                args=(item.key, widget),
            )


ISSUES = {
    "closed_place": "活动时间与开放时间不符，请复核。",
    "time_overlap": "相邻活动的时间有重叠。",
    "weather_conflict": "户外活动可能受降雨影响。",
    "cross_district_backtrack": "当天有跨区折返，请预留交通时间。",
    "too_many_activities": "当天的活动较多，请留意休息。",
    "senior_intensity": "当天强度较高，建议适当休息。",
    "over_budget": "预估费用超过预算，可修改需求后重新生成。",
    "locked_item_changed": "已锁定活动有变化，请复核。",
}


def itinerary(candidate, state, index):
    request = state["request"]
    weather = {w.date: w for w in state["weather"] if w.source == "open-meteo"}
    with st.container(key="details"):
        html('<div class="heading">每日安排<span class="label">门票为单人估价</span></div>')
        for day in candidate.days:
            w = weather.get(day.date)
            forecast = (
                f"{w.min_temperature_c:.0f}–{w.max_temperature_c:.0f} ℃ · 降水 {w.rain_probability}%"
                if w
                else "暂无实时预报"
            )
            html(
                f'<div class="day"><strong>第 {day.day_number} 天</strong>{day.date:%m 月 %d 日}</div><div class="note">{forecast}　·　强度 {day.intensity_score}/10</div>'
            )
            if not day.activities:
                st.caption("当天没有匹配的景点，留作自由活动。")
            for activity in day.activities:
                place = state["places"][activity.place_id]
                a, b = st.columns([3, 1])
                price = "免费" if not activity.cost_cny else f"¥{activity.cost_cny:,.0f}"
                with a:
                    html(f"""<div class="stop"><time>{activity.start_time:%H:%M} – {activity.end_time:%H:%M}</time>
                    <b>{escape(place.name)}</b><div class="note">{escape(place.district)} · {"室内" if place.indoor else "户外"} · {price}</div></div>""")
                required = activity.place_id in request.locked_place_ids
                b.button(
                    "解锁此活动" if activity.locked or required else "锁定此活动",
                    key=f"lock-{index}-{activity.id}",
                    on_click=toggle_activity,
                    args=(index, activity.id),
                    disabled=required,
                    width="stretch",
                )
        st.caption("锁定的活动会在雨天重排时保留。")


def results():
    state = st.session_state.agent_state
    request = state["request"]
    plans = state["candidates"]
    index = st.session_state.active
    candidate = plans[index]
    selected = state.get("selected")
    chosen = selected is not None and selected.id == candidate.id
    with st.container(key="summary"):
        route = f"{escape(request.origin or '')} → {escape(request.destination)}"
        html(
            f'<div class="heading"><span style="overflow-wrap:anywhere">{route}</span><span class="badge">{request.days} 天 · {request.travelers} 人</span></div>'
        )
        st.caption(
            f"{request.start_date:%Y 年 %m 月 %d 日} 出发 · 最后一天 {request.return_time:%H:%M} 返程"
        )
        if len(plans) > 1:
            labels = [
                VARIANT_LABELS[p.variant] + (" ✓" if selected and selected.id == p.id else "")
                for p in plans
            ]
            pick = st.segmented_control(
                "候选方案",
                list(range(len(plans))),
                format_func=labels.__getitem__,
                default=index,
                required=True,
                width="stretch",
                label_visibility="collapsed",
                key=f"variant-{st.session_state.trip}-{selected.id if selected else 'start'}",
            )
            if pick is not None and pick != index:
                st.session_state.active = pick
                st.session_state.notice = None
                st.rerun()
        if not selected and state.get("explanation"):
            html(f'<div class="note">{escape(state["explanation"])}</div>')
        show_budget(candidate, request)
        for issue in state["candidate_issues"].get(candidate.id, []):
            prefix = f"第 {issue.day_number} 天 · " if issue.day_number else ""
            st.warning(prefix + ISSUES.get(issue.code, "当前安排存在冲突，请核对。"))
        if any("same schedule" in warning for warning in candidate.warnings):
            st.caption("受开放时间及可选景点限制，两套方案安排相同。")
        if chosen:
            st.button("雨天局部重排", width="stretch", on_click=rain)
            if st.session_state.notice:
                st.caption(st.session_state.notice)
        else:
            st.button("锁定此安排", type="primary", width="stretch", on_click=choose, args=(index,))
            st.caption("锁定后可查看智能行李清单，或在下雨时调整户外活动。")
    if chosen:
        packing_view(candidate, state)
    itinerary(candidate, state, index)
    _render_progress(state)
    if st.button("修改出行需求", width="stretch"):
        st.session_state.editing = True
        st.rerun()


def main():
    st.set_page_config(
        page_title=TITLE, page_icon="⛵", layout="wide", initial_sidebar_state="collapsed"
    )
    _initial_state()
    header()
    if st.session_state.get("editing", True):
        form_view(language_model_for_environment())
    else:
        results()


if __name__ == "__main__":
    main()
