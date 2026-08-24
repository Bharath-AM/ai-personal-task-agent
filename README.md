# AI Personal Task Agent

A personal assistant that manages **Notion tasks** and **Google Calendar**
through natural language — with human approval before anything destructive
happens.

## What It Does

Ask things like *"what's overdue?"*, *"create a task to file taxes by
Friday"*, or *"schedule my top task tomorrow"*. The app answers questions,
manages tasks, and books focused work time on your calendar. Two safety
rules are baked in:

1. Calendar **event creation** only happens through a deterministic
   workflow where you pick the exact time slot.
2. **Deletes and event changes** pause and ask you first
   (human-in-the-loop).

## Key Features

- 💬 Chat interface (Streamlit) with real-time response streaming
- 📋 Full Notion task management: read, create, update, complete, delete
- 🗓️ Google Calendar reads, free-slot search, update/delete (with approval)
- 🧠 LLM intent routing: chat goes to the agent, scheduling to a fixed
  workflow — no improvised writes
- 🔐 Human-in-the-loop approval for every destructive action
- ⏰ Timezone-aware working hours, configurable defaults

## Architecture

```
User message
     │
     ▼
Intent router (one structured LLM call)
     │
     ├── "chat" ──────────► Conversational agent (LangChain create_agent)
     │                        ├─ tools: Notion CRUD, calendar reads,
     │                        │  find free time, update/delete calendar
     │                        └─ destructive tools pause → approval card
     │
     └── "schedule_task" ► Deterministic LangGraph workflow
                              find_task → find_free_time
                                        → interrupt (you pick a slot)
                                        → create_event → update_task
```

The workflow never lets the LLM improvise writes: task selection, slot
search, and booking are plain Python. The conversational agent binds its
tools through JSON-string wrappers so tool results always serialize into
valid provider messages.

## Tech Stack

| Layer | Choice |
|---|---|
| UI | Streamlit |
| Agent framework | LangChain `create_agent` + LangGraph |
| LLM | Groq (`openai/gpt-oss-120b` default) |
| Tasks | Notion API (`notion-client`) |
| Calendar | Google Calendar API v3 (OAuth desktop flow) |
| Tests | pytest (fully offline suite) |
| Lint | ruff |
| Package/env | uv |

## Project Structure

```
app.py                  Streamlit UI: routing, streaming chat, approvals
agent/
  config.py             Env loading, timezone/working-hours config
  router.py             LLM intent classification + parameter extraction
  scheduling_request.py Pure validation helpers (dates, durations)
  agent.py              Agent assembly: tools, HITL middleware, prompt
  workflow.py           Scheduling graph (interrupt-based approval)
  workflow_runner.py    Start/resume helpers, interrupt detection
auth/google_auth.py     OAuth flow + headless token refresh
integrations/
  notion.py             Client factory
  google_calendar.py    API wrapper, cached service, error translation
tools/
  notion_tools.py       @tool wrappers + validation before writes
  calendar_tools.py     @tool wrappers + free-slot computation
tests/                  Offline pytest suite
```

## Prerequisites

- Python **3.11+**
- [uv](https://docs.astral.sh/uv/)
- A Groq API key
- A Notion integration token + task database
- Google Cloud project with the Calendar API enabled

## Setup

```bash
git clone <repo-url>
cd ai-personal-task-agent
uv sync --group dev
copy .env.example .env    # then fill in your values
```

### Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | yes | Groq API key |
| `GROQ_MODEL` | no | Model id (default `openai/gpt-oss-120b`) |
| `NOTION_TOKEN` | yes | Notion integration token |
| `NOTION_DATABASE_ID` | yes | Task database id from the URL |
| `GOOGLE_CREDENTIALS_PATH` | no | Default `credentials.json` at repo root |
| `GOOGLE_TOKEN_PATH` | no | Default `token.json` at repo root |
| `TIMEZONE` | no | IANA name (default `Asia/Kolkata`) |
| `WORK_START_HOUR` / `WORK_END_HOUR` | no | Booking window (default 9–18) |
| `DEFAULT_DURATION_HOURS` / `MAX_DURATION_HOURS` | no | Booking bounds (default 2 / 12) |

> Keep `.env` values unquoted with no spaces around `=`. python-dotenv
> tolerates both, but `docker run --env-file` does not.

### Notion Setup

1. Create an integration at [notion.so/my-integrations](https://www.notion.so/my-integrations).
2. Share your task database with that integration.
3. Copy the integration token and database id into `.env`.
4. The database needs these exact columns:
   - **Title** (title)
   - **Status** (status: *Not started* / *In progress* / *Done*)
   - **Priority** (select: High / Medium / Low)
   - **Deadline** (date)

### Google Calendar Setup

1. Enable the *Google Calendar API* in Google Cloud Console.
2. Create OAuth credentials of type **Desktop app**, download the JSON.
3. Save it as `credentials.json` in the repo root (or set
   `GOOGLE_CREDENTIALS_PATH`).
4. Start the app once — a browser opens for consent. The saved token then
   refreshes itself, so server/Docker runs need no browser.

## Run

```bash
uv run streamlit run app.py
```

## Tests & Lint

The test suite is fully offline: external APIs are faked, including an
end-to-end human-in-the-loop test driven by a scripted fake LLM.

```bash
uv run pytest -q
uv run ruff check .
```

## Docker

Authenticate once on the host first (see above), then:

```bash
docker build -t ai-task-agent .
docker run --rm -p 8501:8501 \
  --env-file .env \
  -e GOOGLE_CREDENTIALS_PATH=/app/credentials/google_credentials.json \
  -e GOOGLE_TOKEN_PATH=/app/credentials/token.json \
  -v ./credentials:/app/credentials \
  ai-task-agent
```

## Human-in-the-Loop Approval Flow

Every external write is gated:

| Action | Gate |
|---|---|
| Create/update/complete a Notion task | none (low risk) |
| Delete a Notion task | agent pauses → **Allow / Deny** card |
| Update or delete a Calendar event | agent pauses → **Allow / Deny** card |
| Create a Calendar event | workflow pauses → pick a slot → **Approve / Cancel** |

While paused, chat input is disabled so paused state can't be orphaned.
Denying returns control to the model, which confirms nothing was changed.

## Example Usage

```
You:   what's on my plate this week?
Bot:   You have 3 active tasks… "Implement RAG evaluation" is due soonest.

You:   add a task: prepare demo, high priority, due friday
Bot:   Created "prepare demo" (High, due 2026-08-28).

You:   schedule my top task tomorrow for 2 hours
App:   📅 Scheduling approval
       Task: Implement RAG evaluation · Date: 2026-08-25
       Slots: 09:00–11:00 / 11:00–13:00 / …   [Approve] [Cancel]

You:   delete the task "prepare demo"
App:   🔐 Confirmation required — delete_notion_task  [Allow] [Deny]
```

## Security Notes

- Secrets live only in `.env`, `credentials.json` and `token.json`; all
  are git-ignored and excluded from Docker builds via `.dockerignore`.
- `.env.example` contains placeholders only.
- Tool inputs are validated in plain Python (dates, durations, enums)
  before any API call; API errors are translated into user-readable
  messages instead of raw stack traces.

## Known Limitations

- Single-user by design; no auth on the UI.
- Paused workflows use an in-memory checkpointer — they survive page
  reloads but not process restarts.
- One extra LLM call per message for intent routing.
- Free-slot search ignores all-day events as blockers.