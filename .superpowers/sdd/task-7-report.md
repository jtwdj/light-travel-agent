# Task 7 report: LangGraph Agent Workflow

Status: COMPLETE (review findings addressed)

Commit: `a87db2983646c516d22b0ef2a09ba1fb94c51d55 feat: orchestrate bounded travel agent workflow`

## Implementation

- Added typed public `TravelState`, `ToolEvent`, and `SourceRecord`, plus `TravelAgent(language_model, weather_client, planner, *, fallback_weather_client=None, budget_tool=calculate_budget, validation_tool=validate_plan)`.
- `run_turn(state, user_text)` invokes a compiled LangGraph with the specified parse/clarify/facts/build/cost/review/revise/present/choice nodes and conditional edges. The recursion limit is 32 as a safety guard; the actual revision bound is the explicit two-round state counter.
- Missing requirements stop at one question before any tool call/event. The language adapter's existing question order is preserved. Added a missing-days guard because that field is required by planning but absent from the adapter's question list. Unsupported destinations request Chengdu before any weather lookup.
- Weather fallback occurs explicitly in `gather_facts` only after `WeatherUnavailable`. Both lookup attempts have public status events. Weather records carry original source labels, and state sources identify fallback use and retrieval timestamps. Missing forecast dates generate explicit warnings; there is no fabricated clear-weather record or remapping of fixed demo dates. Unavailable or malformed fallback files generate safe warnings and allow planning with weather risk explicitly unverified.
- Calls catalog search for facts and records its public event. Each planning/revision node deep-clones the planner and its bound route-tool owner before wrapping the route function to record every actual route call, including routes considered but not ultimately selected. Mutable planner and bound route-tool state remain local to the node clone.
- Budgets are calculated in Python for both candidates initially and after each revision round. Both candidates are then validated, with issues stored both as a public flattened list and as `candidate_issues` keyed by itinerary ID. Only candidates with issues are revised, and only their own issues are passed to the leaf planner.
- Both error and warning issues drive the bounded loop. Persistent issues return `needs_user_choice` after exactly two revisions; issues resolved on the second revision return `ready`. The choice response includes remaining structured issues and public compromise suggestions.
- Public state contains facts, short execution records, outcomes, warnings, source metadata, and the final explanation. It stores no model messages, system prompts, hidden reasoning, or exception bodies.
- Language parse failures preserve the prior request/candidates and current user input, returning `error` with a safe retry message. Explanation failures preserve calculated/validated results and use a brief deterministic comparison.

## TDD and verification

All checks used `.venv/Scripts/python.exe` (Python 3.13.13).

- Initial `python -m pytest tests/test_workflow.py -v` failed at collection because `light_travel.workflow` did not exist, as specified in the task brief.
- Initial implementation passed 16 workflow cases; one test assumed a planner-copy attribute would be set on the original injected planner. The fixture was corrected to observe results through a shared test capture without changing production behavior.
- Self-review regression tests exposed missing default public fields after an initial parse failure and a crash when fallback weather was also unavailable. Both failed before the fixes, then passed.
- Final `python -m pytest tests/test_workflow.py -v`: **23 passed**.
- Final `python -m pytest -q`: **107 passed**, exit 0.
- Final `python -m ruff check .`: **All checks passed**.
- `git diff --cached --check`: clean before commit.
- Post-commit `git status --short`: clean.

## Self-review and integration notes

- Checked graph termination, all clarification gates, per-candidate issue isolation, successful second-round completion, warning-only persistence, budget recalculation ordering, unchanged previous-state objects, fresh-turn reset semantics, fallback metadata, missing-date disclosure, and exclusion of raw errors.
- Successful planning status is `ready`; clarification is `awaiting_user`; unresolved two-round review is `needs_user_choice`; parse failure is `error`.
- `selected` remains `None` for fresh planning so the caller can choose an alternative. Initial-planning turns reset selection, events, sources, issues and revision count; request facts carry across clarification replies. Task 8's local replanning branch will need to handle already-selected itineraries separately.
- Injected planners and bound route-tool owners must support Python `deepcopy`. Free route-tool functions remain the same callable; such functions should be pure or close only over immutable configuration. Clone failures are sanitized as planner errors.
- Weather warnings permit plans even when some dates have no forecast. The UI must show `warnings` and `sources` so absence of weather validation is visible.
- Existing planner/validator limitations remain unchanged: sparse catalog coverage and unresolved protected-route/locked-place restrictions are surfaced through warnings/issues. No live API credentials were needed or used in these tests.
- No unresolved implementation defects identified during self-review.

## Review follow-up

Commit: `dff50cd63e6c33841f9e076b6bdc0a9073ff9322 fix: harden bounded workflow collaborators`

- Replaced shallow planner copying with a per-node dynamic proxy. The proxy delegates catalog and planner behavior while keeping writes, bound-method counters, and route observation state local to the proxy. Bound route methods are rebound to the proxy when applicable, so the injected planner remains untouched across turns and each run gets fresh observations.
- Added sanitized collaborator failure handling for candidate construction, budget calculation, validation, revision, and route observation. Each failure appends a public `error` or `unavailable` event, emits a safe Chinese warning, sets `status="error"`, and preserves results computed before the failure. Raw exception messages never enter public state.
- Fallback weather failure now records `weather_fallback` source metadata with `source="unavailable"` and `is_fallback=true`, alongside the unavailable event and warning.
- Parse failures now clear stale `clarifying_question` and `explanation` while preserving the prior request and candidates.

Review verification (after fixes):

- `python -m pytest tests/test_workflow.py -q`: **28 passed**.
- `python -m pytest -q`: **112 passed**.
- `python -m ruff check .`: **All checks passed**.
- `git diff --check`: clean.

## Residual review follow-up

Commit: `fix: isolate planner state and handle catalog errors`

- Replaced the dynamic delegating planner proxy with `deepcopy` of the planner per node. The cloned planner's bound route tool is then wrapped locally; bound external route-tool owners are cloned too. Updated the contract in the implementation docstring and this report: planners and bound route owners must support `deepcopy`; free route functions should be pure or use immutable closure configuration.
- Added regressions with a nested mutable planner history and a separately bound route-recorder object. Two consecutive turns leave both original objects untouched while returning fresh route events on each turn.
- Wrapped catalog search in `gather_facts` with the same safe failure contract as other collaborators. A search failure records an error event and warning, sets `status="error"`, preserves weather gathered before the failure, and stops the graph before candidate construction.

Exact verification after these final changes:

- `.venv/Scripts/python.exe -m pytest tests/test_workflow.py -q`: **30 passed**.
- `.venv/Scripts/python.exe -m pytest -q`: **114 passed**.
- `.venv/Scripts/python.exe -m ruff check .`: **All checks passed**.
- `git diff --check`: clean.
