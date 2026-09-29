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
    import streamlit_app

    assert app.title[0].value == streamlit_app.TITLE
    assert "DeepSeek API Key" in app.warning[0].value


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


def test_replacement_control_updates_selected_itinerary():
    app = _run_generated_app()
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
