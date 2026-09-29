from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"


def _run_generated_app() -> AppTest:
    app = AppTest.from_file(APP).run(timeout=20)
    app.button[0].click()
    return app.run(timeout=30)


def test_app_renders_without_api_key():
    app = AppTest.from_file(APP).run(timeout=20)

    assert not app.exception
    assert app.title[0].value == "轻行智旅"
    assert app.warning[0].value.startswith("配置 DeepSeek API Key")
    assert "生成行程" in {button.label for button in app.button}


def test_preferences_clear_requires_confirmation_and_resets_summary():
    app = AppTest.from_file(APP).run(timeout=20)
    before = [item.value for item in app.caption]
    app.button[2].click()
    app = app.run(timeout=20)
    assert len(app.button) >= 4

    app.button[3].click()
    app = app.run(timeout=20)
    assert app.session_state["preferences"] == {}
    assert [item.value for item in app.caption] != before

    clear_button = next(button for button in app.button if button.label == "清除已记住偏好")
    clear_button.click()
    app = app.run(timeout=20)
    assert app.session_state["confirm_clear_preferences"] is True
    assert any(button.label == "确认清除偏好" for button in app.button)


def test_replacement_control_updates_selected_itinerary():
    app = _run_generated_app()
    labels = {button.label for button in app.button}
    assert {"替换此活动", "再给一个方案"} <= labels
    app.button[12].click()
    app = app.run(timeout=20)
    assert len(app.selectbox) >= 2
    before = app.session_state["agent_state"]["candidates"][0].days[0].activities[0].place_id
    app.button[13].click()
    app = app.run(timeout=30)
    after = app.session_state["agent_state"]["candidates"][0].days[0].activities[0].place_id
    assert before != after
    assert app.session_state["notice"]


def test_alternate_action_switches_selected_candidate():
    app = _run_generated_app()
    app.button[11].click()
    app = app.run(timeout=20)
    assert app.session_state["selected"].variant == "rich"
    assert app.session_state["notice"]


def test_environment_key_selects_real_language_model(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    import streamlit_app

    model = streamlit_app.language_model_for_environment()
    assert model.__class__.__name__ == "DeepSeekLanguageModel"
