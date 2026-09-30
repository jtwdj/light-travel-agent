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
    assert app.warning[0].value.startswith("配置大模型密钥")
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
    assert "雨天局部重排" in {button.label for button in app.button}


def test_alternate_action_switches_selected_candidate():
    app = _run_generated_app()
    _button(app, "再给一个方案").click()
    app = app.run(timeout=20)
    assert app.session_state["selected"].variant == "rich"
    assert app.session_state["notice"]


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
