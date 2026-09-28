# 轻行智旅 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建一个可运行的成都旅行决策智能体，它能主动补问、记忆偏好、调用五项工具、自检两轮并在保留锁定项目的前提下局部重规划。

**Architecture:** Streamlit 提供分栏工作台；LangGraph 维护 `TravelState` 并编排解析、补问、工具、规划、审查和修正节点；DeepSeek 只负责自然语言理解与说明，预算、路线和冲突由确定性的 Python 工具处理。成都地点数据存放在本地 JSON，偏好和行程版本存放在 SQLite，天气使用 Open-Meteo 并提供预置降级数据。

**Tech Stack:** Python 3.11、Streamlit、LangGraph、langchain-openai、DeepSeek Chat、Pydantic 2、httpx、SQLite、pytest、pytest-mock、ruff。

## Global Constraints

- 仅支持成都 2 至 5 日旅行，不扩展全国目的地。
- 初始规划必须生成“轻松经典版”和“丰富体验版”两套候选方案。
- Agent 自动修正最多两轮，超过后必须交由用户选择。
- 不接入真实订票、支付、酒店库存或精确导航。
- 金额一律由 Python 计算，不允许由模型心算。
- 最终页面不展示隐藏思维链、API Key、异常堆栈或完整系统提示词。
- 本地地点库至少包含20个成都地点；不存在的地点不得作为确定事实进入行程。
- 真实密钥只从 `DEEPSEEK_API_KEY` 读取，仓库仅保存 `.env.example`。

---

## File Map

```text
.
├── .env.example                       # DeepSeek环境变量示例
├── .gitignore                         # 密钥、缓存、数据库和虚拟环境忽略规则
├── pyproject.toml                     # 依赖、pytest和ruff配置
├── streamlit_app.py                   # Streamlit入口和页面编排
├── data/
│   ├── chengdu_places.json            # 至少20个成都地点
│   ├── fallback_weather.json          # 天气接口失败时的演示数据
│   └── evaluation_cases.json          # 20条固定评测输入与预期字段
├── src/light_travel/
│   ├── __init__.py
│   ├── config.py                      # 环境变量和路径配置
│   ├── models.py                      # Pydantic领域模型
│   ├── catalog.py                     # 地点库加载与筛选
│   ├── llm.py                         # DeepSeek接口和结构化解析
│   ├── planner.py                     # 候选行程构造与局部重排
│   ├── memory.py                      # SQLite偏好和版本存储
│   ├── workflow.py                    # LangGraph状态与节点路由
│   └── tools/
│       ├── budget.py                  # 预算计算
│       ├── routes.py                  # 距离与耗时估算
│       ├── validation.py              # 冲突检测
│       └── weather.py                 # Open-Meteo与降级天气
├── tests/
│   ├── conftest.py
│   ├── test_catalog.py
│   ├── test_models.py
│   ├── test_budget.py
│   ├── test_routes.py
│   ├── test_validation.py
│   ├── test_weather.py
│   ├── test_llm.py
│   ├── test_planner.py
│   ├── test_memory.py
│   ├── test_workflow.py
│   └── test_app_smoke.py
└── docs/
    ├── submission/application-outline.md
    ├── submission/demo-script.md
    └── submission/work-summary.md
```

---

### Task 1: Project Scaffold and Domain Models

**Files:**
- Create: `.gitignore`
- Create: `.env.example`
- Create: `pyproject.toml`
- Create: `src/light_travel/__init__.py`
- Create: `src/light_travel/config.py`
- Create: `src/light_travel/models.py`
- Create: `tests/test_models.py`

**Interfaces:**
- Produces: `TravelRequest`, `Place`, `WeatherDay`, `RouteEstimate`, `Activity`, `DayPlan`, `Itinerary`, `BudgetBreakdown`, `PlanIssue`, `ReplanRequest`, `Settings`.

- [ ] **Step 1: Initialize version control and project metadata**

Run:

```powershell
git init
```

Create `pyproject.toml` with:

```toml
[project]
name = "light-travel-agent"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
  "streamlit>=1.40",
  "langgraph>=0.2",
  "langchain-openai>=0.2",
  "pydantic>=2.9",
  "pydantic-settings>=2.5",
  "httpx>=0.27",
]

[project.optional-dependencies]
dev = [
  "pytest>=8.3",
  "pytest-mock>=3.14",
  "pytest-httpx>=0.34",
  "ruff>=0.8",
]

[tool.pytest.ini_options]
pythonpath = ["src"]
testpaths = ["tests"]

[tool.ruff]
line-length = 100
target-version = "py311"
```

- [ ] **Step 2: Write failing model validation tests**

Create `tests/test_models.py`:

```python
from datetime import date
import pytest
from pydantic import ValidationError

from light_travel.models import Place, TravelRequest


def test_request_rejects_days_outside_supported_range():
    with pytest.raises(ValidationError):
        TravelRequest(destination="成都", start_date=date(2026, 10, 2), days=6)


def test_place_rejects_negative_cost():
    with pytest.raises(ValidationError):
        Place(
            id="bad",
            name="错误地点",
            district="锦江区",
            latitude=30.65,
            longitude=104.06,
            indoor=False,
            tags=["经典"],
            open_weekdays=[1, 2, 3],
            open_time="09:00",
            close_time="17:00",
            cost_cny=-1,
            duration_minutes=120,
            intensity="low",
            source="课程示例数据",
        )
```

- [ ] **Step 3: Verify the tests fail**

Run: `python -m pytest tests/test_models.py -v`

Expected: collection fails because `light_travel.models` does not exist.

- [ ] **Step 4: Implement models and settings**

Implement `src/light_travel/models.py` with constrained Pydantic models. The central request must use this exact public shape:

```python
from datetime import date, time
from typing import Literal
from pydantic import BaseModel, Field

Pace = Literal["relaxed", "balanced", "intensive"]


class TravelRequest(BaseModel):
    origin: str | None = None
    destination: str = "成都"
    start_date: date | None = None
    days: int | None = Field(default=None, ge=2, le=5)
    travelers: int | None = Field(default=None, ge=1, le=8)
    budget_cny: float | None = Field(default=None, gt=0)
    interests: list[str] = Field(default_factory=list)
    pace: Pace = "balanced"
    companions: list[str] = Field(default_factory=list)
    dietary_preferences: list[str] = Field(default_factory=list)
    must_visit: list[str] = Field(default_factory=list)
    excluded_places: list[str] = Field(default_factory=list)
    locked_place_ids: set[str] = Field(default_factory=set)
    return_time: time | None = None


class Place(BaseModel):
    id: str
    name: str
    district: str
    latitude: float
    longitude: float
    indoor: bool
    tags: list[str]
    open_weekdays: list[int]
    open_time: str
    close_time: str
    cost_cny: float = Field(ge=0)
    duration_minutes: int = Field(gt=0)
    intensity: Literal["low", "medium", "high"]
    source: str
```

Continue `models.py` with these exact public shapes:

```python
class WeatherDay(BaseModel):
    date: date
    max_temperature_c: float
    min_temperature_c: float
    rain_probability: int = Field(ge=0, le=100)
    weather_code: int
    source: str


class RouteEstimate(BaseModel):
    origin_id: str
    destination_id: str
    mode: Literal["transit", "walking"]
    distance_km: float = Field(ge=0)
    duration_minutes: int = Field(ge=0)
    cross_district: bool


class Activity(BaseModel):
    id: str
    place_id: str
    start_time: time
    end_time: time
    cost_cny: float = Field(ge=0)
    route_from_previous: RouteEstimate | None = None
    reason: str
    source: str
    locked: bool = False


class DayPlan(BaseModel):
    day_number: int = Field(ge=1, le=5)
    date: date
    activities: list[Activity]
    intensity_score: int = Field(ge=0, le=10)


class BudgetBreakdown(BaseModel):
    categories: dict[str, float]
    total_cny: float = Field(ge=0)
    remaining_cny: float
    over_budget: bool


class ItineraryDiff(BaseModel):
    added_activity_ids: list[str] = Field(default_factory=list)
    removed_activity_ids: list[str] = Field(default_factory=list)
    moved_activity_ids: list[str] = Field(default_factory=list)
    changed_days: list[int] = Field(default_factory=list)
    budget_delta_cny: float = 0


class Itinerary(BaseModel):
    id: str
    variant: Literal["relaxed", "rich"]
    days: list[DayPlan]
    budget: BudgetBreakdown | None = None
    warnings: list[str] = Field(default_factory=list)
    diff: ItineraryDiff | None = None

    def activity_by_id(self, activity_id: str) -> Activity:
        return next(
            activity
            for day in self.days
            for activity in day.activities
            if activity.id == activity_id
        )


class PlanIssue(BaseModel):
    code: str
    severity: Literal["error", "warning"]
    message: str
    day_number: int | None = None
    place_ids: list[str] = Field(default_factory=list)


class ReplanRequest(BaseModel):
    reason: str
    affected_days: list[int]
    budget_delta_cny: float = 0
    require_indoor: bool = False
    locked_activity_ids: set[str] = Field(default_factory=set)
```

Implement `Settings` in `config.py` using this public shape:

```python
from pathlib import Path
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    deepseek_api_key: SecretStr | None = None
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"
    data_dir: Path = Path("data")
    database_path: Path = Path("data/light_travel.db")
```

Create `.env.example` exactly as:

```dotenv
DEEPSEEK_API_KEY=
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat
```

Create `.gitignore` with `.env`, `.venv/`, `__pycache__/`, `.pytest_cache/`, `.ruff_cache/`, `*.pyc`, `data/*.db`, and `.streamlit/secrets.toml`.

- [ ] **Step 5: Verify models and lint**

Run: `python -m pytest tests/test_models.py -v`

Expected: 2 passed.

Run: `python -m ruff check src tests`

Expected: no errors.

- [ ] **Step 6: Commit the scaffold**

```powershell
git add .gitignore .env.example pyproject.toml src tests/test_models.py
git commit -m "chore: scaffold travel agent domain models"
```

---

### Task 2: Chengdu Place Catalog

**Files:**
- Create: `data/chengdu_places.json`
- Create: `src/light_travel/catalog.py`
- Create: `tests/test_catalog.py`
- Create: `tests/conftest.py`

**Interfaces:**
- Consumes: `Place`.
- Produces: `PlaceCatalog.from_json(path: Path)`, `PlaceCatalog.get(place_id: str) -> Place`, `PlaceCatalog.search(tags: set[str], indoor: bool | None, max_intensity: str, excluded_ids: set[str]) -> list[Place]`.

- [ ] **Step 1: Write failing catalog tests**

```python
from light_travel.catalog import PlaceCatalog


def test_catalog_contains_twenty_unique_places(place_catalog):
    assert len(place_catalog.all()) >= 20
    assert len({place.id for place in place_catalog.all()}) == len(place_catalog.all())


def test_search_respects_indoor_and_intensity(place_catalog):
    results = place_catalog.search(
        tags={"文化"}, indoor=True, max_intensity="low", excluded_ids=set()
    )
    assert results
    assert all(place.indoor and place.intensity == "low" for place in results)
```

- [ ] **Step 2: Verify the catalog tests fail**

Run: `python -m pytest tests/test_catalog.py -v`

Expected: FAIL because `PlaceCatalog` is missing.

- [ ] **Step 3: Add curated Chengdu data**

Create 20 or more complete JSON records. Include at minimum: 熊猫基地、成都博物馆、四川博物院、武侯祠、锦里、杜甫草堂、人民公园、宽窄巷子、文殊院、青羊宫、金沙遗址博物馆、东郊记忆、春熙路、太古里、望江楼公园、九眼桥、天府艺术公园、自然博物馆、建设路美食街、奎星楼街。 Every record must satisfy `Place` and use `source: "课程示例数据，开放时间与费用需出行前复核"`.

- [ ] **Step 4: Implement strict loading and filtering**

```python
import json
from pathlib import Path
from light_travel.models import Place

INTENSITY_ORDER = {"low": 0, "medium": 1, "high": 2}


class PlaceCatalog:
    def __init__(self, places: list[Place]):
        if len({place.id for place in places}) != len(places):
            raise ValueError("duplicate place id")
        self._places = places
        self._by_id = {place.id: place for place in places}

    @classmethod
    def from_json(cls, path: Path) -> "PlaceCatalog":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls([Place.model_validate(item) for item in payload])

    def all(self) -> list[Place]:
        return list(self._places)

    def get(self, place_id: str) -> Place:
        return self._by_id[place_id]

    def search(self, tags: set[str], indoor: bool | None,
               max_intensity: str, excluded_ids: set[str]) -> list[Place]:
        return [
            place for place in self._places
            if place.id not in excluded_ids
            and (indoor is None or place.indoor is indoor)
            and INTENSITY_ORDER[place.intensity] <= INTENSITY_ORDER[max_intensity]
            and (not tags or tags.intersection(place.tags))
        ]
```

- [ ] **Step 5: Run catalog and model tests**

Run: `python -m pytest tests/test_models.py tests/test_catalog.py -v`

Expected: 4 passed.

- [ ] **Step 6: Commit the catalog**

```powershell
git add data/chengdu_places.json src/light_travel/catalog.py tests/conftest.py tests/test_catalog.py
git commit -m "feat: add curated Chengdu place catalog"
```

---

### Task 3: Deterministic Route and Budget Tools

**Files:**
- Create: `src/light_travel/tools/__init__.py`
- Create: `src/light_travel/tools/routes.py`
- Create: `src/light_travel/tools/budget.py`
- Create: `tests/test_routes.py`
- Create: `tests/test_budget.py`

**Interfaces:**
- Consumes: `Place`, `Itinerary`, `TravelRequest`.
- Produces: `estimate_route(origin: Place, destination: Place, mode: str = "transit") -> RouteEstimate`, `calculate_budget(itinerary: Itinerary, request: TravelRequest, lodging_per_night: float = 260, meal_per_person_day: float = 120) -> BudgetBreakdown`.

- [ ] **Step 1: Write failing route and budget tests**

```python
def test_route_is_symmetric_and_non_negative(place_catalog):
    a = place_catalog.get("people-park")
    b = place_catalog.get("chengdu-museum")
    forward = estimate_route(a, b)
    reverse = estimate_route(b, a)
    assert forward.distance_km == reverse.distance_km
    assert forward.duration_minutes > 0


def test_budget_multiplies_per_person_costs(sample_itinerary, complete_request):
    budget = calculate_budget(sample_itinerary, complete_request)
    assert budget.total_cny == sum(budget.categories.values())
    assert budget.remaining_cny == complete_request.budget_cny - budget.total_cny
```

- [ ] **Step 2: Verify both tests fail**

Run: `python -m pytest tests/test_routes.py tests/test_budget.py -v`

Expected: FAIL because tool modules are missing.

- [ ] **Step 3: Implement route estimation**

Use the Haversine formula. Round distance to two decimals. Transit time is `max(10, round(distance_km / 22 * 60 + 8))`; walking time is `max(5, round(distance_km / 4.5 * 60))`. Set `cross_district=True` when districts differ.

- [ ] **Step 4: Implement exact budget aggregation**

Calculate tickets from activity costs times travelers, lodging from `days - 1`, meals from travelers times days, and local transport from each route estimate. Return category totals, total, remaining amount, and `over_budget`.

- [ ] **Step 5: Run focused tests**

Run: `python -m pytest tests/test_routes.py tests/test_budget.py -v`

Expected: all tests pass.

- [ ] **Step 6: Commit deterministic tools**

```powershell
git add src/light_travel/tools tests/test_routes.py tests/test_budget.py tests/conftest.py
git commit -m "feat: add route and budget tools"
```

---

### Task 4: Weather Tool and Conflict Validator

**Files:**
- Create: `data/fallback_weather.json`
- Create: `src/light_travel/tools/weather.py`
- Create: `src/light_travel/tools/validation.py`
- Create: `tests/test_weather.py`
- Create: `tests/test_validation.py`

**Interfaces:**
- Produces: `OpenMeteoWeatherClient.lookup(city: str, start: date, end: date) -> list[WeatherDay]`, `FallbackWeatherClient.lookup(city: str, start: date, end: date) -> list[WeatherDay]`, `validate_plan(itinerary: Itinerary, request: TravelRequest, places: dict[str, Place], weather: list[WeatherDay]) -> list[PlanIssue]`.

- [ ] **Step 1: Write failing API parsing and conflict tests**

```python
def test_weather_client_maps_daily_response(httpx_mock):
    httpx_mock.add_response(json={
        "daily": {
            "time": ["2026-10-02"],
            "temperature_2m_max": [25.0],
            "temperature_2m_min": [17.0],
            "precipitation_probability_max": [80],
            "weather_code": [61],
        }
    })
    result = OpenMeteoWeatherClient(client=httpx.Client()).lookup(
        "成都", date(2026, 10, 2), date(2026, 10, 2)
    )
    assert result[0].rain_probability == 80


def test_validator_flags_outdoor_activity_on_rainy_day(
    rainy_itinerary, complete_request, place_catalog, rainy_weather
):
    issues = validate_plan(
        rainy_itinerary,
        complete_request,
        {p.id: p for p in place_catalog.all()},
        rainy_weather,
    )
    assert "weather_conflict" in {issue.code for issue in issues}
```

- [ ] **Step 2: Verify failures**

Run: `python -m pytest tests/test_weather.py tests/test_validation.py -v`

Expected: FAIL because clients and validator are missing.

- [ ] **Step 3: Implement Open-Meteo and fallback clients**

Use one fixed Chengdu coordinate pair, request daily weather, set a 5-second timeout, and translate transport or status failures into `WeatherUnavailable`. Load fallback data only after the UI or workflow explicitly catches that exception.

- [ ] **Step 4: Implement validation rules**

Return `PlanIssue` records for: `closed_place`, `time_overlap`, `over_budget`, `cross_district_backtrack`, `too_many_activities`, `senior_intensity`, `weather_conflict`, and `locked_item_changed`. Sort errors before warnings and include affected day and place IDs.

- [ ] **Step 5: Run all tool tests**

Run: `python -m pytest tests/test_weather.py tests/test_validation.py tests/test_routes.py tests/test_budget.py -v`

Expected: all tests pass.

- [ ] **Step 6: Commit weather and validation**

```powershell
git add data/fallback_weather.json src/light_travel/tools tests/test_weather.py tests/test_validation.py
git commit -m "feat: add weather and itinerary validation tools"
```

---

### Task 5: DeepSeek Language Layer

**Files:**
- Create: `src/light_travel/llm.py`
- Create: `tests/test_llm.py`

**Interfaces:**
- Consumes: `Settings`, `TravelRequest`, candidate `Itinerary` objects.
- Produces: `TravelLanguageModel` protocol, `DeepSeekLanguageModel.parse_request(text: str, previous: TravelRequest | None) -> TravelRequest`, `clarifying_question(request: TravelRequest) -> str | None`, `explain_candidates(request: TravelRequest, candidates: list[Itinerary]) -> str`, `parse_replan_request(text: str, selected: Itinerary) -> ReplanRequest`.

- [ ] **Step 1: Write failing tests using a fake chat model**

```python
def test_parse_request_merges_previous_values(fake_chat_model):
    language = DeepSeekLanguageModel(chat=fake_chat_model)
    previous = TravelRequest(destination="成都", days=4, travelers=2)
    parsed = language.parse_request("预算4000元，想轻松一点", previous)
    assert parsed.days == 4
    assert parsed.travelers == 2
    assert parsed.budget_cny == 4000
    assert parsed.pace == "relaxed"


def test_clarification_asks_only_highest_priority_missing_field(fake_chat_model):
    request = TravelRequest(destination="成都", days=4)
    question = DeepSeekLanguageModel(chat=fake_chat_model).clarifying_question(request)
    assert question == "这次共有几位旅行者？"
```

- [ ] **Step 2: Verify failures**

Run: `python -m pytest tests/test_llm.py -v`

Expected: FAIL because `llm.py` is missing.

- [ ] **Step 3: Define deterministic missing-field priority**

Use this order: `travelers`, `budget_cny`, `start_date`, `origin`, `return_time`. Generate the fixed Chinese question for the first missing field without calling DeepSeek. This makes the one-question-at-a-time behavior testable.

- [ ] **Step 4: Implement DeepSeek structured calls**

Create `ChatOpenAI(model=settings.deepseek_model, api_key=settings.deepseek_api_key, base_url=settings.deepseek_base_url, temperature=0.2)` and use `with_structured_output(TravelRequest, method="json_mode")`. Merge only non-null parsed fields into the prior request. On invalid output, retry once with a schema correction message, then raise `LanguageModelUnavailable`.

- [ ] **Step 5: Run language tests without network**

Run: `python -m pytest tests/test_llm.py -v`

Expected: all tests pass using the fake model; no live API request occurs.

- [ ] **Step 6: Commit the language layer**

```powershell
git add src/light_travel/llm.py tests/test_llm.py tests/conftest.py
git commit -m "feat: integrate structured DeepSeek language layer"
```

---

### Task 6: Candidate Planner

**Files:**
- Create: `src/light_travel/planner.py`
- Create: `tests/test_planner.py`

**Interfaces:**
- Consumes: `PlaceCatalog`, route tool, `TravelRequest`, `WeatherDay`.
- Produces: `CandidatePlanner.build_candidates(request: TravelRequest, weather: list[WeatherDay]) -> list[Itinerary]`, `CandidatePlanner.revise(itinerary: Itinerary, issues: list[PlanIssue], request: TravelRequest) -> Itinerary`.

- [ ] **Step 1: Write failing candidate tests**

```python
def test_builds_two_distinct_candidates(planner, complete_request, clear_weather):
    candidates = planner.build_candidates(complete_request, clear_weather)
    assert [item.variant for item in candidates] == ["relaxed", "rich"]
    assert candidates[0].days != candidates[1].days


def test_senior_companion_limits_daily_intensity(planner, senior_request, clear_weather):
    candidates = planner.build_candidates(senior_request, clear_weather)
    assert all(day.intensity_score <= 5 for day in candidates[0].days)
```

- [ ] **Step 2: Verify failures**

Run: `python -m pytest tests/test_planner.py -v`

Expected: FAIL because `CandidatePlanner` is missing.

- [ ] **Step 3: Implement deterministic candidate construction**

Use district grouping, opening-day filtering, tag score, rain suitability and intensity score. The relaxed variant allows at most three activities per day; the rich variant allows at most four. Insert route estimates between activities and reserve at least 60 minutes for lunch.

- [ ] **Step 4: Implement bounded revision**

For each `PlanIssue`, replace only the affected unlocked activity with the highest-ranked compatible place. Do not recurse inside the planner; the workflow owns the two-round limit.

- [ ] **Step 5: Run planner and tool tests**

Run: `python -m pytest tests/test_planner.py tests/test_validation.py tests/test_routes.py tests/test_budget.py -v`

Expected: all tests pass.

- [ ] **Step 6: Commit planner**

```powershell
git add src/light_travel/planner.py tests/test_planner.py tests/conftest.py
git commit -m "feat: build constraint-aware itinerary candidates"
```

---

### Task 7: LangGraph Agent Workflow

**Files:**
- Create: `src/light_travel/workflow.py`
- Create: `tests/test_workflow.py`

**Interfaces:**
- Consumes: `TravelLanguageModel`, weather client, `CandidatePlanner`, validation and budget tools.
- Produces: `TravelState`, `TravelAgent.run_turn(state: TravelState, user_text: str) -> TravelState`.

- [ ] **Step 1: Write failing workflow tests**

```python
def test_incomplete_request_stops_after_one_question(agent):
    state = agent.run_turn({}, "去成都玩4天")
    assert state["status"] == "awaiting_user"
    assert state["clarifying_question"] == "这次共有几位旅行者？"
    assert state["tool_events"] == []


def test_review_loop_is_bounded(agent_with_persistent_conflict, complete_text):
    state = agent_with_persistent_conflict.run_turn({}, complete_text)
    assert state["revision_count"] == 2
    assert state["status"] == "needs_user_choice"
```

- [ ] **Step 2: Verify failures**

Run: `python -m pytest tests/test_workflow.py -v`

Expected: FAIL because the workflow is missing.

- [ ] **Step 3: Define typed state and nodes**

`TravelState` must include `request`, `clarifying_question`, `weather`, `candidates`, `selected`, `issues`, `revision_count`, `tool_events`, `status`, `warnings`, and `sources`. Node functions accept and return partial state dictionaries.

- [ ] **Step 4: Build the graph**

Use conditional edges:

```python
START -> parse_request
parse_request -> clarify_requirements | gather_facts
clarify_requirements -> END
gather_facts -> build_candidates
build_candidates -> calculate_costs
calculate_costs -> review_plan
review_plan -> revise_plan | present_plan | needs_user_choice
revise_plan -> calculate_costs
present_plan -> END
needs_user_choice -> END
```

Every tool call appends a public event such as `{"tool": "weather_lookup", "status": "success"}`. Do not store hidden chain-of-thought.

- [ ] **Step 5: Run workflow tests**

Run: `python -m pytest tests/test_workflow.py -v`

Expected: all tests pass with fake language and weather services.

- [ ] **Step 6: Commit the Agent graph**

```powershell
git add src/light_travel/workflow.py tests/test_workflow.py tests/conftest.py
git commit -m "feat: orchestrate bounded travel agent workflow"
```

---

### Task 8: Memory, Versioning, and Local Replanning

**Files:**
- Create: `src/light_travel/memory.py`
- Modify: `src/light_travel/planner.py`
- Modify: `src/light_travel/workflow.py`
- Create: `tests/test_memory.py`
- Extend: `tests/test_planner.py`
- Extend: `tests/test_workflow.py`

**Interfaces:**
- Produces: `MemoryStore(db_path: Path)`, `load_preferences(profile_id: str) -> TravelRequest | None`, `save_preferences(profile_id: str, request: TravelRequest)`, `save_itinerary(profile_id: str, itinerary: Itinerary) -> int`, `load_itinerary(version_id: int) -> Itinerary`, `CandidatePlanner.replan_affected_scope(selected: Itinerary, change: ReplanRequest, request: TravelRequest, weather: list[WeatherDay]) -> Itinerary`.

- [ ] **Step 1: Write failing persistence and lock tests**

```python
def test_preferences_round_trip(tmp_path, complete_request):
    store = MemoryStore(tmp_path / "memory.db")
    store.save_preferences("demo", complete_request)
    assert store.load_preferences("demo") == complete_request


def test_replan_preserves_locked_activity(
    planner, selected_itinerary, rain_change, complete_request, rainy_weather
):
    before = selected_itinerary.activity_by_id("panda-morning")
    updated = planner.replan_affected_scope(
        selected_itinerary, rain_change, complete_request, rainy_weather
    )
    assert updated.activity_by_id("panda-morning") == before
    assert updated.diff.changed_days == [3]
```

- [ ] **Step 2: Verify failures**

Run: `python -m pytest tests/test_memory.py tests/test_planner.py -v`

Expected: FAIL because memory and local replanning are missing.

- [ ] **Step 3: Implement SQLite storage**

Create tables `profiles(profile_id TEXT PRIMARY KEY, request_json TEXT NOT NULL)` and `itineraries(version_id INTEGER PRIMARY KEY AUTOINCREMENT, profile_id TEXT NOT NULL, itinerary_json TEXT NOT NULL, created_at TEXT NOT NULL)`. Use Pydantic JSON serialization and parameterized SQL only.

- [ ] **Step 4: Implement affected-scope replanning and diff**

Copy locked activities unchanged, compute affected days from `ReplanRequest`, rebuild only those days, validate the full result, and store `added_activity_ids`, `removed_activity_ids`, `moved_activity_ids`, `changed_days`, and `budget_delta_cny`.

- [ ] **Step 5: Run memory and workflow tests**

Run: `python -m pytest tests/test_memory.py tests/test_planner.py tests/test_workflow.py -v`

Expected: all tests pass.

- [ ] **Step 6: Commit memory and replanning**

```powershell
git add src/light_travel/memory.py src/light_travel/planner.py src/light_travel/workflow.py tests
git commit -m "feat: add preference memory and scoped replanning"
```

---

### Task 9: Streamlit Workbench

**Files:**
- Create: `streamlit_app.py`
- Create: `tests/test_app_smoke.py`

**Interfaces:**
- Consumes: `TravelAgent`, `MemoryStore`, models.
- Produces: runnable UI at `streamlit run streamlit_app.py`.

- [ ] **Step 1: Write a failing smoke test**

```python
from streamlit.testing.v1 import AppTest


def test_app_renders_without_api_key():
    app = AppTest.from_file("streamlit_app.py").run(timeout=20)
    assert not app.exception
    assert app.title[0].value == "轻行智旅"
    assert "配置 DeepSeek API Key" in app.warning[0].value
```

- [ ] **Step 2: Verify the smoke test fails**

Run: `python -m pytest tests/test_app_smoke.py -v`

Expected: FAIL because `streamlit_app.py` is missing.

- [ ] **Step 3: Build the stable split layout**

Use `st.set_page_config(page_title="轻行智旅", layout="wide")`, a 1:2 column ratio, fixed summary metrics, tabs for two candidates, expandable sources, and disabled generate controls until required fields are present. Keep button labels as explicit commands: “生成行程”“锁定此安排”“替换此活动”“接受调整”“再给一个方案”.

Add an “清除已记住偏好” command that deletes the `demo` profile after confirmation and immediately resets the visible preference summary.

- [ ] **Step 4: Add visible Agent progress and error states**

Render only public steps: “理解需求”“补充信息”“查询天气”“筛选地点”“计算预算”“检查冲突”“生成说明”. Catch `LanguageModelUnavailable` and `WeatherUnavailable` and show actionable retry or fallback controls without stack traces.

- [ ] **Step 5: Add candidate, budget, diff, and source views**

Render each day as a stable timeline, show budget categories in a compact table, display errors before warnings, and present local-replan changes as added/removed/moved items plus budget delta. Ensure locked items retain a visible locked state.

- [ ] **Step 6: Perform desktop and mobile visual QA**

Start `streamlit run streamlit_app.py`, open it with the Browser tool, and capture the initial screen plus a populated itinerary at 1440×900 and 390×844. Verify that no text, buttons, metrics, tabs or timeline entries overlap; the right-hand result column must stack below the controls on mobile; loading and error messages must not resize the main layout. Fix any violation before continuing.

- [ ] **Step 7: Run UI smoke and full tests**

Run: `python -m pytest tests/test_app_smoke.py -v`

Expected: pass without a real API key.

Run: `python -m pytest -q`

Expected: all tests pass.

- [ ] **Step 8: Commit the UI**

```powershell
git add streamlit_app.py tests/test_app_smoke.py
git commit -m "feat: add travel agent Streamlit workbench"
```

---

### Task 10: Evaluation Dataset, Documentation, and Final Verification

**Files:**
- Create: `data/evaluation_cases.json`
- Create: `README.md`
- Create: `docs/submission/work-summary.md`
- Create: `docs/submission/application-outline.md`
- Create: `docs/submission/demo-script.md`
- Create: `tests/test_evaluation_cases.py`

**Interfaces:**
- Consumes: the complete application.
- Produces: 20-case evaluation report, run instructions, work introduction, application outline, and 3-minute demo script.

- [ ] **Step 1: Add 20 explicit evaluation cases**

Cover complete requests, every missing required field, senior companions, dietary preferences, rain, closed places, insufficient budget, locked activities, invalid day count and unsupported destination. Each JSON case must include `input`, `expected_fields`, `expected_status`, and `forbidden_place_ids`.

- [ ] **Step 2: Write the evaluation test**

```python
import json
from pathlib import Path


def test_twenty_evaluation_cases_are_well_formed():
    cases = json.loads(Path("data/evaluation_cases.json").read_text(encoding="utf-8"))
    assert len(cases) == 20
    assert all(case["input"] and case["expected_status"] for case in cases)


def test_fixture_evaluation_reaches_ninety_percent(agent):
    evaluation_cases = json.loads(
        Path("data/evaluation_cases.json").read_text(encoding="utf-8")
    )

    def run_case(case):
        state = agent.run_turn({}, case["input"])
        request = state.get("request")
        fields_match = all(
            getattr(request, field) == expected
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
```

- [ ] **Step 3: Verify the evaluation test fails before the data exists**

Run: `python -m pytest tests/test_evaluation_cases.py -v`

Expected: FAIL because `evaluation_cases.json` is missing.

- [ ] **Step 4: Write user-facing documentation**

`README.md` must contain exact Windows setup commands:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
streamlit run streamlit_app.py
```

It must also document the DeepSeek environment variables, demo fallback mode, supported scope, test command, and the statement that route time, opening hours and costs require travel-time verification.

- [ ] **Step 5: Write submission materials**

- `work-summary.md`: no more than 200 Chinese characters, including concept and AI technology;
- `application-outline.md`: sections for pain point, users, Agent flow, five tools, innovation, implementation, testing, application value and limitations;
- `demo-script.md`: 3-minute timeline covering complete request, tool events, two candidates, self-review, locking 熊猫基地 and rainy-day budget replan.

- [ ] **Step 6: Run final verification**

Run:

```powershell
python -m ruff check src tests streamlit_app.py
python -m pytest -q
python -m streamlit run streamlit_app.py --server.headless true
```

Expected: ruff exits 0; every test passes; Streamlit reports a local URL without an exception. Stop the verification server after confirming startup.

- [ ] **Step 7: Review secrets and repository status**

Run:

```powershell
rg -n "sk-|DEEPSEEK_API_KEY=" . -g '!docs/superpowers/**' -g '!.env.example'
git status --short
```

Expected: no live key is found; only intended project files are uncommitted.

- [ ] **Step 8: Commit the completed coursework project**

```powershell
git add README.md data/evaluation_cases.json docs/submission tests/test_evaluation_cases.py
git commit -m "docs: add evaluation and submission materials"
```

---

## Final Acceptance Checklist

- [ ] Six core scenarios run end to end.
- [ ] Twenty evaluation cases meet the 90% threshold.
- [ ] Budget tests contain no arithmetic failures.
- [ ] Constructed closure, overlap, over-budget and backtracking conflicts are detected.
- [ ] No place outside the local catalog appears as a confirmed itinerary item.
- [ ] Locked activities remain unchanged during local replanning.
- [ ] DeepSeek and weather failures degrade without crashing the UI.
- [ ] Automatic revision never exceeds two rounds.
- [ ] README starts the application on a clean Windows environment.
- [ ] No API key is committed.
