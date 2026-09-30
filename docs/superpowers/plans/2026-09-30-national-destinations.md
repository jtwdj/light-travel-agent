# 全国热门目的地与全中文界面实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将轻行智旅扩展为支持 12 个中国热门目的地、任意出发城市和全中文用户界面的稳定 Streamlit 应用。

**Architecture:** 使用目的地元数据目录保存城市中文名、天气坐标和景点目录；`TravelRequest.destination` 决定天气查询和规划器使用的景点集合，`origin` 保持自由文本。保留现有 `PlaceCatalog`、`CandidatePlanner` 和工作流边界，通过目的地筛选避免重写候选生成、预算、校验和雨天重排逻辑。Streamlit 只展示中文映射后的状态和摘要，不暴露内部英文枚举或工具名。

**Tech Stack:** Python 3.11, Pydantic, Streamlit, LangGraph, Open-Meteo, pytest, Ruff。

## Global Constraints

- 支持目的地固定为北京、上海、广州、深圳、成都、重庆、西安、杭州、南京、厦门、昆明、三亚。
- 每个目的地至少提供 5 个代表景点，并保留现有 Place 字段和成都 ID 兼容性。
- 出发城市为自由文本，不因为不在目录中而拒绝请求。
- 不接入在线 POI 搜索、票价、住宿库存或新的必需 API Key。
- 实时天气不可用时继续使用已有 fallback，并以中文明确标注演示数据。
- 用户可见文本不得出现 `relaxed`、`balanced`、`intensive`、`weather_lookup`、`search_places` 等英文技术字段。

---

### Task 1: 添加目的地元数据与全国景点数据

**Files:**
- Create: `src/light_travel/destinations.py`
- Create: `data/destinations.json`
- Create: `data/china_places.json`
- Modify: `src/light_travel/models.py`
- Modify: `src/light_travel/catalog.py`
- Test: `tests/test_destinations.py`
- Test: `tests/conftest.py`

**Interfaces:**
- `DestinationProfile`：包含 `name: str`、`latitude: float`、`longitude: float`。
- `SUPPORTED_DESTINATIONS: tuple[str, ...]`：按页面展示顺序提供 12 个城市。
- `canonical_destination(value: str) -> str | None`：将“北京市”等别名归一化为目录城市名，未知值返回 `None`。
- `destination_profile(value: str) -> DestinationProfile`：为已支持城市返回元数据，未知值抛出 `KeyError`。
- `Place.destination: str`：新增字段，默认值为“成都”，保证旧测试构造的 Place 仍有效。
- `PlaceCatalog.from_json` 继续读取旧的纯列表文件；新增 `PlaceCatalog.from_destination_json(path)` 读取 `{城市: [景点]}` 结构。
- `PlaceCatalog.for_destination(destination: str) -> PlaceCatalog`：返回只包含指定城市景点的新目录。

- [ ] **Step 1: 写失败测试**

```python
def test_supported_destinations_have_profiles_and_places(destination_catalog):
    from light_travel.destinations import SUPPORTED_DESTINATIONS, destination_profile

    assert len(SUPPORTED_DESTINATIONS) == 12
    for city in SUPPORTED_DESTINATIONS:
        assert destination_profile(city).name == city
        assert len(destination_catalog.for_destination(city).all()) >= 5


def test_destination_aliases_are_canonicalized():
    from light_travel.destinations import canonical_destination

    assert canonical_destination("北京市") == "北京"
    assert canonical_destination("不存在的城市") is None


def test_old_chengdu_places_keep_default_destination(place_catalog):
    assert all(place.destination == "成都" for place in place_catalog.all())
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_destinations.py -q`

Expected: FAIL because destination metadata, `Place.destination`, and destination catalog methods do not exist.

- [ ] **Step 3: 编写最小实现**

在 `models.py` 为 `Place` 增加 `destination: str = "成都"`。在 `destinations.py` 定义 12 个城市的坐标和“市/省”别名归一化。在 `catalog.py` 增加 `from_destination_json` 和 `for_destination`，新目录返回副本而不改变原目录。

`data/destinations.json` 使用如下结构保存坐标：

```json
{
  "北京": {"latitude": 39.9042, "longitude": 116.4074},
  "上海": {"latitude": 31.2304, "longitude": 121.4737},
  "广州": {"latitude": 23.1291, "longitude": 113.2644},
  "深圳": {"latitude": 22.5431, "longitude": 114.0579},
  "成都": {"latitude": 30.5728, "longitude": 104.0668},
  "重庆": {"latitude": 29.5630, "longitude": 106.5516},
  "西安": {"latitude": 34.3416, "longitude": 108.9398},
  "杭州": {"latitude": 30.2741, "longitude": 120.1551},
  "南京": {"latitude": 32.0603, "longitude": 118.7969},
  "厦门": {"latitude": 24.4798, "longitude": 118.0894},
  "昆明": {"latitude": 25.0389, "longitude": 102.7183},
  "三亚": {"latitude": 18.2528, "longitude": 109.5121}
}
```

`data/china_places.json` 为每个城市提供至少 5 个真实、常识性代表景点；成都景点沿用现有记录和 ID，新增城市使用稳定的 ASCII ID，并在每条记录中写入 `destination`。

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_destinations.py -q`

Expected: PASS，12 个城市均有至少 5 个景点，旧成都目录仍默认为成都。

- [ ] **Step 5: 提交**

```bash
git add src/light_travel/models.py src/light_travel/catalog.py src/light_travel/destinations.py data/destinations.json data/china_places.json tests/test_destinations.py tests/conftest.py
git commit -m "feat: add national destination catalog"
```

### Task 2: 让天气和工作流按目的地运行

**Files:**
- Modify: `src/light_travel/tools/weather.py`
- Modify: `src/light_travel/workflow.py`
- Modify: `streamlit_app.py`
- Test: `tests/test_weather.py`
- Test: `tests/test_workflow.py`

**Interfaces:**
- `OpenMeteoWeatherClient.lookup(city, start, end)` 继续保持原签名，但根据 `destination_profile(city)` 设置 latitude/longitude。
- `TravelAgent.parse_request` 接受 12 个支持城市；不支持的城市仍返回澄清状态，但提示为中文。
- `TravelAgent.gather_facts` 使用 `self.planner.catalog.for_destination(request.destination)`，并把该目的地目录用于后续候选规划和校验。

- [ ] **Step 1: 写失败测试**

```python
def test_open_meteo_uses_destination_coordinates(monkeypatch):
    from light_travel.tools.weather import OpenMeteoWeatherClient

    captured = {}

    class Response:
        def raise_for_status(self): pass
        def json(self):
            return {"daily": {"time": ["2026-10-02"], "temperature_2m_max": [25],
                               "temperature_2m_min": [18], "precipitation_probability_max": [0],
                               "weather_code": [0]}}

    class Client:
        def get(self, url, params):
            captured.update(params)
            return Response()

    result = OpenMeteoWeatherClient(client=Client()).lookup("西安", date(2026, 10, 2), date(2026, 10, 2))
    assert result[0].source == "open-meteo"
    assert captured["latitude"] == pytest.approx(34.3416)
    assert captured["longitude"] == pytest.approx(108.9398)


def test_non_chengdu_request_uses_only_selected_city_places(agent, weather, complete_text):
    values = json.loads(complete_text)
    values["destination"] = "西安"
    state = agent.run_turn({}, json.dumps(values))
    assert state["status"] == "ready"
    assert state["places"]
    assert all(place.destination == "西安" for place in state["places"].values())
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_weather.py::test_open_meteo_uses_destination_coordinates tests/test_workflow.py::test_non_chengdu_request_uses_only_selected_city_places -q`

Expected: FAIL because weather is fixed to Chengdu and workflow rejects non-Chengdu destinations.

- [ ] **Step 3: 编写最小实现**

在天气客户端中用 `destination_profile(city)`替代固定常量；在工作流解析阶段使用 `canonical_destination`，支持城市别名，未知城市返回“当前支持的目的地包括……”。在 `gather_facts` 中建立目的地目录并在当前 turn 的 planner 副本上设置该目录，保证候选生成、修订和校验均不混入其他城市景点。

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_weather.py tests/test_workflow.py -q`

Expected: PASS；原有成都天气、fallback、候选修订和安全错误测试继续通过。

- [ ] **Step 5: 提交**

```bash
git add src/light_travel/tools/weather.py src/light_travel/workflow.py streamlit_app.py tests/test_weather.py tests/test_workflow.py
git commit -m "feat: plan weather and places by destination"
```

### Task 3: 全中文 Streamlit 交互

**Files:**
- Modify: `streamlit_app.py`
- Test: `tests/test_app_smoke.py`

**Interfaces:**
- 页面目的地控件使用 `st.selectbox("目的地", SUPPORTED_DESTINATIONS)`。
- 页面出发地控件继续使用 `st.text_input("出发城市", "上海")`。
- 新增纯展示映射：`TOOL_LABELS`、`SOURCE_LABELS`、`STATUS_LABELS`、`VARIANT_LABELS`，所有页面文字经过映射后再输出。

- [ ] **Step 1: 写失败测试**

```python
def test_app_exposes_national_destinations_and_chinese_labels():
    app = AppTest.from_file(APP).run(timeout=20)
    assert app.selectbox[0].label == "目的地"
    assert "出发城市" in {widget.label for widget in app.text_input}
    assert any("北京" in option for option in app.selectbox[0].options)
    visible = "\n".join(str(element.value) for element in [*app.title, *app.header, *app.subheader, *app.caption])
    assert "weather_lookup" not in visible
    assert "search_places" not in visible
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_app_smoke.py::test_app_exposes_national_destinations_and_chinese_labels -q`

Expected: FAIL because the page currently uses a free-text destination field and displays raw tool/source values in some sections.

- [ ] **Step 3: 编写最小实现**

将目的地输入改为 12 城下拉框，保留出发城市自由文本；把节奏、方案类型、工具事件、来源、状态、天气源和错误信息统一转成中文。活动卡片只显示中文景点名、时间、费用、锁定状态和中文来源，不显示 `place_id`。保留“生成行程”“再给一个方案”“雨天局部重排”等已有中文按钮。

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_app_smoke.py -q`

Expected: PASS；页面可渲染、无 API Key 演示模式可用、雨天重排和候选切换控件仍存在。

- [ ] **Step 5: 提交**

```bash
git add streamlit_app.py tests/test_app_smoke.py
git commit -m "feat: localize travel app and destination input"
```

### Task 4: 集成回归、文档与部署验证

**Files:**
- Modify: `README.md`
- Modify: `docs/submission/deployment-guide.md`
- Test: `tests/test_evaluation_cases.py`

- [ ] **Step 1: 更新说明**

把 README 的“仅支持成都”改为 12 个目的地和任意出发城市；说明目的地目录、天气坐标和演示 fallback 的限制，明确出发前仍需核验开放时间、天气与交通。

- [ ] **Step 2: 运行完整测试和质量检查**

Run:

```bash
python -m pytest -q
python -m ruff check src tests streamlit_app.py
python -m compileall -q src streamlit_app.py
```

Expected: pytest 全部通过，Ruff 无错误，compileall 返回 0。

- [ ] **Step 3: 本地启动验证**

Run: `streamlit run streamlit_app.py --server.headless true --server.address 0.0.0.0 --server.port 8502`

验证：选择西安、出发城市填写哈尔滨、生成 3 天游程；页面展示西安景点、中文协作过程和演示天气提示，结果中不出现成都景点 ID。

- [ ] **Step 4: 推送部署代码**

```bash
git push origin main
```

Streamlit Cloud 会从 `main` 自动重新部署；部署设置保持 `streamlit_app.py` 为入口文件。部署完成后用无痕窗口测试北京、西安和三亚三个目的地。

- [ ] **Step 5: 提交文档更新**

```bash
git add README.md docs/submission/deployment-guide.md tests/test_evaluation_cases.py
git commit -m "docs: describe national destination support"
git push origin main
```
