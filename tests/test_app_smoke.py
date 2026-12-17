from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from light_travel.tools.weather import OpenMeteoWeatherClient, WeatherUnavailable

APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"


@pytest.fixture(autouse=True)
def force_weather_fallback(monkeypatch: pytest.MonkeyPatch):
    def unavailable(self, city, start, end):
        raise WeatherUnavailable("live weather disabled in smoke tests")

    monkeypatch.setattr(OpenMeteoWeatherClient, "lookup", unavailable)


def _button(app: AppTest, label: str, occurrence: int = 0):
    return [button for button in app.button if button.label == label][occurrence]


def _run_generated_app() -> AppTest:
    app = AppTest.from_file(APP).run(timeout=20)
    _button(app, "生成行程").click()
    return app.run(timeout=30)


def test_app_renders_without_api_key():
    app = AppTest.from_file(APP).run(timeout=20)

    assert not app.exception
    assert app.title[0].value == "轻行智旅"
    assert any("本地演示" in block.value for block in app.markdown)
    assert not app.warning
    assert "生成行程" in {button.label for button in app.button}


def test_app_exposes_national_destinations_and_chinese_labels():
    app = AppTest.from_file(APP).run(timeout=20)

    assert app.selectbox[0].label == "目的地"
    assert any("北京" in option for option in app.selectbox[0].options)
    assert "出发城市" in {widget.label for widget in app.text_input}
    visible = "\n".join(
        str(element.value)
        for collection in (app.title, app.header, app.subheader, app.caption, app.warning, app.info)
        for element in collection
    )
    assert "weather_lookup" not in visible
    assert "search_places" not in visible
    assert "Agent" not in visible


def test_noncore_preference_and_replacement_controls_are_removed():
    app = AppTest.from_file(APP).run(timeout=20)
    labels = {button.label for button in app.button}
    assert "清除已记住偏好" not in labels
    assert "确认清除偏好" not in labels
    assert "替换此活动" not in labels


def test_rain_replan_control_remains_available():
    app = _run_generated_app()
    _button(app, "锁定此安排").click().run(timeout=20)
    assert not _button(app, "雨天局部重排").disabled


def test_alternate_action_switches_selected_candidate():
    app = _run_generated_app()
    app.button_group[0].set_value(1).run(timeout=20)
    assert app.session_state["active"] == 1
    assert app.session_state["selected"] is None
    _button(app, "锁定此安排").click().run(timeout=20)
    assert app.session_state["selected"].variant == "rich"
    assert app.session_state["notice"]


def test_packing_state_survives_rain_and_resets_for_new_trip():
    app = _run_generated_app()
    assert not app.checkbox
    _button(app, "锁定此安排").click().run(timeout=20)
    assert len(app.checkbox) >= 3
    app.checkbox[0].check().run(timeout=20)
    assert app.session_state["packed"] == {"id"}
    assert any("已装好 1 /" in block.value for block in app.markdown)
    _button(app, "锁定此活动").click().run(timeout=20)
    locked = app.session_state["selected"].days[0].activities[0]
    assert locked.locked
    _button(app, "雨天局部重排").click().run(timeout=20)
    assert not app.exception
    assert app.session_state["selected"].activity_by_id(locked.id) == locked
    assert app.checkbox[0].value
    _button(app, "修改出行需求").click().run(timeout=20)
    app.selectbox[0].select("北京")
    _button(app, "生成行程").click().run(timeout=20)
    _button(app, "锁定此安排").click().run(timeout=20)
    assert not app.exception
    assert not any(item.value for item in app.checkbox)
    assert app.session_state["agent_state"]["request"].destination == "北京"


def test_complete_then_uncheck_item():
    app = _run_generated_app()
    _button(app, "锁定此安排").click().run(timeout=20)
    for i in range(len(app.checkbox)):
        app.checkbox[i].check().run(timeout=20)
    assert app.success
    app.checkbox[0].uncheck().run(timeout=20)
    assert not app.success
    assert len(app.session_state["packed"]) == len(app.checkbox) - 1


def test_environment_key_selects_real_language_model(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    import streamlit_app

    model = streamlit_app.language_model_for_environment()
    assert model.__class__.__name__ == "DeepSeekLanguageModel"


def test_streamlit_secret_selects_real_language_model(monkeypatch: pytest.MonkeyPatch):
    import streamlit_app

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr(streamlit_app.st, "secrets", {"DEEPSEEK_API_KEY": "cloud-key"})

    model = streamlit_app.language_model_for_environment()

    assert model.__class__.__name__ == "DeepSeekLanguageModel"
