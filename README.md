# Disclosure

This project is written by an AI

This section however is written by a guy (coolaa), i didnt expect my harness to just spit out the project i didnt meant for them to do this.

Currently the code is high concentration of AI work.

In the near future this repo will be managed by me and i'll hopefully review all the code so they all work.

Do not expect anything to make sense in the current version!!

# DaRoutyRouter

An OpenAI-compatible **agent router** written in Rust. One agent lives in the
router; every app that calls it is a *tool* the agent uses (person ↔ phone).

```text
caller A ─┐
caller B ─┼─► POST /v1/chat/completions ─► Router ─┬─► memory  (engramai, {agent}.db)
caller C ─┘                               │        ├─► decision model (importance/emotion/smartness)
                                          │        └─► provider (local/cloud, tiered by smartness)
                                          └────────────► call log → dashboard
```

## Quick start

```bash
cargo run
```

The example agent config expects a local Ollama instance. Run `ollama list` and
put one of those ids in `data/config/agent.toml` under `model`, then:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"agent","messages":[{"role":"user","content":"please remember I like thin crust pizza"}]}'
```

Open the dashboard at <http://localhost:8000/>.

## Layout

| Path | Purpose |
|---|---|
| `config.toml` | program settings, model profiles, default agent |
| `data/config/{agent}.toml` | providers, smartness, `[memory]`, `[decision]`, persona |
| `data/{agent}.db` | memory store — **owned by `engramai`**, not by this program |
| `data/logs/calls.jsonl` | append-only call log for the dashboard |
| `ui/index.html` | dashboard (served at `/`) |
| `src/router.rs` | per-call orchestration |
| `src/decision.rs` | importance / emotion / smartness (+ LLM backend) |
| `src/memory.rs` | adapter over `engramai` (no schema of our own) |
| `src/provider.rs` | OpenAI-compatible provider client + selection/fallback |
| `src/server.rs` | HTTP entrypoint + management API |
| `docs/ARCHITECTURE.md` | the full framework: context merging, decision model, routing, deployment |

## HTTP surface

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/chat/completions` | the agent (OpenAI format) |
| GET | `/v1/models` | model profiles as models |
| GET | `/api/agents` | list agents |
| GET/PUT | `/api/agents/:id` | read / validate+write agent TOML |
| GET | `/api/agents/:id/memory?limit=&q=` | engram stats + recent or semantic search |
| GET | `/api/logs?limit=` | recent calls |
| GET | `/api/config` | global config |
| GET | `/api/health` | liveness |
| GET | `/` | dashboard |

## Design notes

- **Memory is not implemented here.** Storage, hybrid recall (FTS + embeddings +
  ACT-R), decay, consolidation and synthesis all belong to the `engramai`
  crate. `src/memory.rs` only adapts it. (engramai importance is `0.0–1.0`; the
  router speaks `1–10` and converts in one place.)
- **The decision model runs before retrieval**, so it can steer the retrieval
  query and the provider tier instead of the other way around.
- **`name` and `model` are separate in provider config**: the router routes by
  smartness tier, but must send the endpoint a model id it actually serves.
- **Every response carries a `router` trace** (provider, importance, smartness,
  memories injected, latency) so a mis-routed call is visible immediately.

## Verified

`cargo test` → 12 tests, including a real write→recall roundtrip through
`engramai`. End to end against local Ollama: a fact written on turn 1 is
recalled and used on turn 2.
