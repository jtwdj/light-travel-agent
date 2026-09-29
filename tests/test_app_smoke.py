from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_app_renders_without_api_key():
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "streamlit_app.py").run(
        timeout=20
    )

    assert not app.exception
    assert app.title[0].value == "杞昏鏅烘梾"
    assert "閰嶇疆 DeepSeek API Key" in app.warning[0].value
