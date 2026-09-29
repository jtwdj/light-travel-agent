# Task 9 report

Implemented the compact Streamlit workbench in `streamlit_app.py` with a left request and feedback column and a right candidate results column. The app uses session state for the current request, candidates, selected itinerary, locks, and preferences. When no DeepSeek key is available it shows the safe warning `閰嶇疆 DeepSeek API Key` and runs a deterministic local demo adapter with fallback weather data.

The UI exposes the public Agent progress stages, two candidate tabs, budget and issue sections, expandable sources, stable day timelines, lock/accept/replace/replan controls, preference clearing, and sanitized error states. No accounts, database, payments, or unrelated features were added.

Validation performed:

- `.venv\\Scripts\\python.exe -m pytest tests/test_app_smoke.py -v` — passed.
- `.venv\\Scripts\\python.exe -m pytest -q` — 117 passed.
- `.venv\\Scripts\\ruff.exe check streamlit_app.py tests/test_app_smoke.py` — passed.

## Confirmation follow-up

Updated the primary `清除已记住偏好` action to only open the confirmation state; preference data is cleared exclusively by `确认清除偏好`. Added an AppTest regression covering a second clear attempt after a completed clear and asserting that confirmation is required again.

Validation performed:

- `.venv\\Scripts\\python.exe -m pytest tests/test_app_smoke.py -q` — 5 passed.
- `.venv\\Scripts\\python.exe -m pytest -q` — 123 passed.
- `.venv\\Scripts\\ruff.exe check streamlit_app.py tests/test_app_smoke.py` — passed.

## Encoding follow-up

Replaced the mojibake page title with the exact `轻行智旅` literal and corrected the warning prefix to `配置 DeepSeek API Key`. Strengthened `tests/test_app_smoke.py` to assert the exact title, warning prefix, and required action labels `生成行程`, `替换此活动`, and `再给一个方案`.

Validation performed:

- `.venv\\Scripts\\python.exe -m pytest tests/test_app_smoke.py -q` — 5 passed.
- `.venv\\Scripts\\python.exe -m pytest -q` — 121 passed.
- `.venv\\Scripts\\ruff.exe check streamlit_app.py tests/test_app_smoke.py` — passed.
- Started `streamlit run streamlit_app.py --server.headless true --server.port 8505`; HTTP health request returned status 200.
- Streamlit `AppTest` smoke flow exercised the Generate button and confirmed two candidates rendered without exceptions.

Concerns: browser-based desktop and mobile screenshot QA was not available in this worker, so responsive behavior was reviewed from the wide-column Streamlit layout and may need a final visual pass in the desktop app.

## Review fixes

The follow-up review added an explicit confirmation step before clearing preferences and a visible preference summary that becomes empty after confirmation. The replacement action now opens a catalog-backed selectbox and confirmation button, updates the candidate activity, and records feedback. The alternate action switches the selected itinerary to the other generated candidate with visible feedback. `DEEPSEEK_API_KEY` is read from the environment and selects `DeepSeekLanguageModel`; without it the app keeps the deterministic demo adapter and warning.

Additional validation:

- `.venv\\Scripts\\python.exe -m pytest tests/test_app_smoke.py -q` — 5 passed.
- `.venv\\Scripts\\python.exe -m pytest -q` — 121 passed.
- `.venv\\Scripts\\ruff.exe check streamlit_app.py tests/test_app_smoke.py` — passed.
