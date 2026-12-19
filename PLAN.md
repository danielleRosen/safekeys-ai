# SafeKeys AI Backend Plan

Source spec: [safekeys_ai_backend_spec.md](C:\Users\danie\Downloads\safekeys_ai_backend_spec.md). Backend only. Android client, dashboard UI, databases, media, and social-network integrations stay out of scope.

## Orchestrator role

After this plan is accepted, the parent agent leaves plan mode, creates a long-running goal for end-to-end delivery of this backend, and writes this plan to `PLAN.md` at the project root. The parent agent does not implement feature modules itself. It freezes shared contracts, starts one agent per phase below, parallelizes independent phases, integrates their results, and accepts the feature only after HTTP checks pass.

Project root: `C:\Users\danie\safekeys-ai`. Application code lives in `backend/`. The agent workspace root moves there before any implementation writes.

## Product decisions

- Stack: Python 3.11+, FastAPI, Uvicorn on port 8000, LangGraph, LangChain OpenAI, model `gpt-4o-mini`, key from `backend/.env` as `OPENAI_API_KEY`. Swagger stays at `/docs`.
- Zero data retention: conversation text exists only in process RAM. No database, no message writes to disk, and no message text in logs or telemetry.
- Each conversation keeps at most the last 10 anonymized messages. A window is dropped 15 minutes after its last activity, and immediately on `POST /reset` for one id or for every id.
- Routing uses the numeric risk score. Below `0.4` is LOW and the graph ends immediately. `0.4` through `0.79` is MEDIUM and runs Co-Pilot only. `0.8` and above is HIGH and runs Co-Pilot and Guardian. On HIGH those two agents run side by side, then join, so the latency target of 400–800 ms stays realistic.
- Repeated minor harm is deterministic, not left to the model: three LOW outcomes in the same conversation inside 10 minutes set an escalation flag and promote that turn to MEDIUM so Co-Pilot runs and the client can show a stronger alert. Promotion does not invent a HIGH emergency. Self-harm, threats, extortion, sexual harassment, and requests for photos from a minor stay at the Pattern Agent’s own score, with self-harm kept strictly sensitive.
- Co-Pilot returns exactly three short, natural, non-preachy alternatives in simple teen-friendly Hebrew. Guardian sets the emergency flag and names hotlines 105, 1201, 100, and 101. Telemetry receives only anonymous facts: time, severity, threat category, escalation flag, and whether redaction tokens such as `[PHONE]` or `[LOCATION]` were present. Never the message text.
- The spec’s public modules stay `main.py` and `agents.py`. Supporting modules (`schemas`, memory, telemetry) exist so parallel agents do not edit the same files.

## Shared contracts (frozen before parallel work)

- `POST /analyze` takes an anonymized text payload plus a conversation id. It returns severity (`LOW`, `MEDIUM`, or `HIGH`), risk score from `0.0` to `1.0`, escalation status, up to three suggested responses when severity is MEDIUM or HIGH, and an emergency flag (plus hotline list) only on HIGH.
- `GET /telemetry` returns an anonymous escalation timeline, threat-category counts, and redaction-proof entries with no personal text.
- `POST /reset` clears one conversation window or all windows.
- Input is assumed pre-redacted by the client. The backend still refuses to copy raw text into telemetry or logs.

## Phase 0 — Contracts and skeleton (orchestrator, blocking)

Create the project, dependency list, env template with a placeholder key (no real secret), ignored env file, shared request/response models, and empty module seams with written ownership. Publish the contracts to the phase agents so they do not redefine JSON shapes.

## Phase 1 — Parallel implementation

Start these three agents together. Each owns only its files and includes focused tests for its module.

- Memory agent: thread-safe RAM windows, 10-message cap, 15-minute expiry checked on access so stale windows disappear without a database, reset of one or all conversations, and the recent LOW timestamps used by the escalation rule. Stores anonymized text only in that RAM window.
- Telemetry agent: in-memory anonymous aggregates and timeline for the dashboard contract, including threat categories and redaction-token proof. Reject any API that would accept message body text.
- Graph agent: Pattern, Co-Pilot, and Guardian in LangGraph, structured outputs, system prompts (humor versus harm, strict self-harm sensitivity, Hebrew Co-Pilot voice), conditional edges, immediate END under `0.4`, and parallel Co-Pilot plus Guardian on HIGH. LLM calls must be replaceable in tests.

## Phase 2 — HTTP integration (one agent, after Phase 1)

Wire `backend/main.py`: app startup, the three routes, Swagger, reading the env key, calling memory then the graph, applying the three-LOW escalation promotion before Co-Pilot when the graph would have ended, recording anonymous telemetry after a successful analysis, and purging expired windows on requests. No message content in server logs.

## Phase 3 — Parallel verification (after Phase 2)

- HTTP agent: exercise `/analyze`, `/telemetry`, and `/reset` through the API with a fake model. Cover benign early exit, MEDIUM with three alternatives, HIGH with emergency flag plus an anonymous telemetry event, three LOWs inside 10 minutes escalating, reset clearing context, tokenized PII staying out of telemetry, and expiry of a window past 15 minutes.
- Privacy pass (orchestrator): confirm there is no database client, no message logging, telemetry payloads cannot carry conversation text, and `.env` is not treated as source to commit.

## Phase 4 — Orchestrator acceptance

Run the test suite. If `OPENAI_API_KEY` is present, smoke the live graph once via the running server; if it is absent, report that live latency was not measured. Confirm `/docs` loads. The feature is done only when the HTTP checks match the user stories. Fix gaps by sending the owning agent back to its phase rather than rewriting other agents’ modules in the parent.

## Out of scope reminder

No Android UI, no dashboard frontend, no persistence, no media, no WhatsApp or other network connectors. USB demo reachability (`adb reverse tcp:8000 tcp:8000`) is a note for manual device tests, not part of the build.
