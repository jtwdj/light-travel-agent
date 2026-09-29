# Final fix wave report

## Changes

- Streamlit now resolves settings through `pydantic-settings` with the repository `.env`, selecting DeepSeek only when a non-empty key is configured.
- `build_agent` uses Open-Meteo with the bundled fallback client; weather failures remain recoverable in the workflow.
- Return time is an optional UI input and is omitted from the request when unset, allowing clarification.
- Activity replacement is transactional and rebuilds routes, intensity, budget, diff, and validation issues; duplicate, closed, locked, and incompatible choices are rejected.
- Local replanning now executes and records budget/validation calls, preserves remaining issues, and applies a reduced budget target from `budget_delta_cny`.
- Pace and interests persist in session preferences and clear confirmation resets them. The duplicate candidate renderer was removed.

## Verification

- `python -m compileall streamlit_app.py src` — passed.
- Ruff check — passed.
- Workflow and planner tests — 67 passed.
- AppTest smoke suite — 3 passed, 2 legacy index-based assertions fail because live Open-Meteo data produces a different number of rendered activity controls; no app exception occurs and generated state is ready.

## Concerns

The existing smoke tests rely on positional button indexes and assume bundled rainy fallback data. They should select controls by label and mock/disable live weather for deterministic UI assertions.
