# DaRoutyRouter — Architecture Framework

> One agent. Many callers. The agent lives in the router; every app that talks
> to it is a *tool* — like a person who remembers the phone call after switching
> to the laptop.

---

## 0. Principles

1. **The router is the agent's home.** Conversation state is owned by the
   router, not by any client. Clients are stateless views onto the agent.
2. **Clients send hints, not truth.** A client's `messages[]` array is used to
   detect *new* turns, never to overwrite the canonical transcript.
3. **The router does not own the memory store.** Storage, hybrid recall,
   decay, consolidation and synthesis belong to the external `engramai` crate.
   DaRoutyRouter only *adapts* it (`src/memory.rs`) and decides *when* to read
   and write. Never add a second schema next to it.
4. **The agent never writes its own memory.** Memory writes are a router-side
   synthesis pass, gated by the decision model. (The agent may *read* memory.)
5. **Cheap decisions first.** Every call pays for a decision model, so the
   decision model must be cheaper than the answer model it steers.
6. **Everything is inspectable.** Every call logs what it decided and why.

---

## 1. System map

```
┌──────────┐  ┌──────────┐  ┌──────────┐
│ app A    │  │ app B    │  │ web GUI  │        callers / "tools"
│ (CLI)    │  │ (chat)   │  │ (browser)│
└────┬─────┘  └────┬─────┘  └────┬─────┘
     │             │             │
     └─────────────┼─────────────┘  POST /v1/chat/completions (OpenAI format)
                   ▼
        ┌─────────────────────────────────────────────┐
        │                Router (Rust)                │
        │                                             │
        │  ┌───────────┐   ┌──────────────────────┐   │
        │  │ Identity  │──►│ Session / Transcript │   │
        │  │ resolver  │   │ (canonical, shared)  │   │
        │  └───────────┘   └──────────┬───────────┘   │
        │                             │               │
        │  ┌──────────────────────────▼───────────┐   │
        │  │        Context assembler             │   │
        │  │  core + retrieved + transcript + new │   │
        │  └──────────────────────────┬───────────┘   │
        │                             │               │
        │  ┌──────────────────────────▼───────────┐   │
        │  │        Decision model                │   │
        │  │  importance, emotion, smartness,     │   │
        │  │  focus query, write intent           │   │
        │  └──────────────────────────┬───────────┘   │
        │                             │               │
        │  ┌──────────────────────────▼───────────┐   │
        │  │   Provider selector + fallback       │   │
        │  └──────────────────────────┬───────────┘   │
        │                             │               │
        │  ┌──────────────────────────▼───────────┐   │
        │  │  Response post-process               │   │
        │  │  persist turn · synthesize memory    │   │
        │  └──────────────────────────┬───────────┘   │
        └─────────────────────────────┼───────────────┘
                                      │
        ┌─────────────┬───────────────┼──────────────┬─────────────┐
        ▼             ▼               ▼              ▼             ▼
   ┌─────────┐  ┌──────────┐   ┌───────────┐  ┌──────────┐  ┌──────────┐
   │ engram  │  │  local   │   │  cloud    │  │  cloud   │  │ calls.   │
   │ {a}.db  │  │  model   │   │  mid      │  │  big     │  │ jsonl    │
   │ (owned  │  │ sm=4     │   │  sm=6     │  │  sm=9    │  │          │
   │ by lib) │  └──────────┘   └───────────┘  └──────────┘  └──────────┘
   └─────────┘
```

---

## 2. Config layout

| File | Scope | Contents |
|---|---|---|
| `./config.toml` | program | server host/port, UI theme, default agent, routing defaults, **model profiles** |
| `./data/config/{agent}.toml` | per agent | providers, smartness, `[memory]`, `[decision]`, persona |
| `./data/{agent}.db` | per agent | **engram-owned** memory store (messages + insights + embeddings + graph) |
| `./data/logs/calls.jsonl` | program | append-only call log |

**Why two layers?** Program config is deploy-time (ports, TLS, which agent is
default). Agent config is content-time (personality, models, memory tuning) and
is editable live from the GUI.

### Model profiles = "versions of the same agent"

A model profile is the *public face* of an agent variant:

```toml
[model_profiles.agent]
agent = "agent"

[model_profiles.agent-fast]
agent = "agent"
smartness_override = 3

[model_profiles.agent-vision]
agent = "agent"
smartness_override = 8
provider = "vision-capable"
```

`smartness_override` **raises the floor** for the decision model; the decision
model may still ask for more. `provider` pins a specific provider (needed for
modality-specific backends).

### Provider config

```toml
[[providers]]
name = "local-small"                      # logical name: logs, fallback order
model = "llama3.2:3b"                     # actual upstream model id
base_url = "http://127.0.0.1:11434"
smartness = 4
enabled = true
fallback = true
```

`name` and `model` are deliberately separate: the router routes by *tier*
(`smartness`), but the provider must be told a model id the endpoint actually
serves. Sending the logical name upstream is a classic bug — the field exists
so you can never make it.

---

## 3. Per-call pipeline

```
 1. authenticate caller              -> caller_id (from token; default "local")
 2. resolve agent                    -> model profile hit, else default_agent
 3. load agent config                -> providers, [memory], [decision], persona
 4. open/cache the engram store      -> one Memory handle per agent
 5. read recent turns                -> cheap "mood window" for the decision
 6. decision model                   -> importance, emotion, smartness, write?
 7. persist the new user turn        -> engram, namespace "chat_msg"
 8. retrieve memories                -> engram hybrid recall (focus_query)
 9. assemble context                 -> core | retrieved | affect | transcript | new
10. select provider                  -> smallest smartness >= required
11. call provider (+ fallback)       -> on failure, next eligible provider
12. persist the assistant turn       -> engram, namespace "chat_msg"
13. synthesize memory (gated)        -> router-side write to "insight"
14. log the call                     -> JSONL + trace in the response
15. return OpenAI-compatible response
```

Two orderings matter and are easy to get wrong:

- **Decision before retrieval.** Retrieval quality depends on importance and on
  a `focus_query` the decision model produces, so the cheap decision runs first
  and then steers the expensive retrieval. (The naive order — retrieve with the
  raw message, then decide — wastes a full recall pass on "hi".)
- **Importance before persisting.** The user turn is written *after* the
  decision so the turn carries its real importance and isn't stamped with a
  default that later has to be corrected.

Persisting before the provider call (the naive order) means failed calls still
pollute the transcript. Persist after a successful answer instead, or mark
turns as provisional.

---

## 4. Identity, sessions, and context merging  *(urgent)*

### The problem

Phone and laptop each hold their own `messages[]`. If the router trusts either
one, the agent gets two divergent histories and "forgets" whatever happened on
the other device.

### The model

**Canonical transcript is router-owned.** The client arrays are evidence about
*which turn is new*, nothing more.

```
canonical transcript (per conversation, shared by all callers)
  ├─ turn 1  user "hey"            [source: phone]
  ├─ turn 2  agent "hi"            [source: phone]
  ├─ turn 3  user "do X"           [source: phone]
  ├─ turn 4  agent "did X"         [source: phone]
  ├─ turn 5  user "what did we do" [source: laptop]   ← new turn detected here
  └─ ...
```

### Identity resolution

| Field | Source | Purpose |
|---|---|---|
| `caller_id` | `Authorization: Bearer <token>` → token table | rate limiting, audit, optional isolation |
| `conversation_id` | `X-Conversation-Id` header, else `user`, else `"default"` | which canonical transcript |
| `agent_id` | model profile → agent | which engram store |

Clients that can't send headers still work: everything falls into the default
conversation. Backwards compatibility with plain OpenAI clients is a design goal.

### New-turn detection (the merge algorithm)

```
1. Load canonical tail (last N turns, N = 200).
2. From client messages, keep only role == "user" (assistant text is derived).
3. Drop any client message whose normalized_hash(role, content) already
   appears in the canonical tail.
4. Append remaining messages in order to the canonical transcript.
5. (Optional) if the client sent an assistant reply the router doesn't have,
   append it too — tagged source=client — so edits on one device propagate.
```

`normalized_hash` = sha256 of `role + "\x00" + trim(collapse_whitespace(content))`.
The bounded tail keeps this O(1) per call instead of scanning all history.

### Context merge modes (per agent config)

```toml
[context]
mode = "shared"        # "shared" | "isolated"
transcript_tokens = 4000
include_other_sources = true
```

- **shared** (default, matches the philosophy): one transcript per conversation,
  all callers contribute. Switching devices feels like one continuous life.
- **isolated**: one transcript per `(caller_id, conversation_id)`. Useful for
  testing a tool in a sandbox without polluting the agent's real life.

### Token budget

Assembled context is budgeted, in this priority order:

| Segment | Budget | Eviction |
|---|---|---|
| core memories (persona) | fixed | never evicted |
| retrieved memories | `memory.recall_limit` × ~120 tok | engram confidence rank, drop tail |
| affect note | 1 line | only when `emotion != 0` |
| transcript tail | `transcript_tokens` | drop oldest, or summarize |
| new turn | remaining | never evicted |

When the transcript overflows, replace the oldest slice with a rolling summary
written as an `insight`-namespace memory, so long histories stay cheap.

---

## 5. Decision model  *(urgent)*

### Contract

Input (cheap context only):

```json
{
  "agent_id": "agent",
  "user_message": "newest turn",
  "core_memories": ["..."],
  "recent_history": [{"content": "...", "importance": 4}],
  "required_smartness": 5,
  "emotion_baseline": 0
}
```

Output — **strict JSON, no prose**:

```json
{
  "importance": 7,
  "emotion": 2,
  "smartness": 6,
  "focus_query": "pizza preferences",
  "focus_memory_ids": ["a1b2c3d4"],
  "should_write_memory": true,
  "write_hint": "user prefers thin crust"
}
```

| Field | Range | Meaning |
|---|---|---|
| `importance` | 1–10 | memory effort this turn; also gates writes |
| `emotion` | -7..7 | affective tone to carry forward |
| `smartness` | 1–10 | reasoning effort floor → provider tier |
| `focus_query` | string? | retrieval query override (beats raw user text) |
| `focus_memory_ids` | []string | memories to force-include (**ids are strings in engram**) |
| `should_write_memory` | bool | propose a write (router still decides) |
| `write_hint` | string? | what to persist, in one line |

After the backend returns, the router applies `DecisionOutput::clamped(floor,
importance_floor)`: the model may raise effort but never drop below the floor
implied by the model profile. This is what stops a confused decision model from
silently downgrading a `agent-vision` call to a 1B model.

### Implementation tiers

| Tier | Cost | When |
|---|---|---|
| T0 `HeuristicDecisionModel` | ~0 | default; length bands, intent cues, affect drift |
| T1 `LlmDecisionModel` | 1 cheap call | `decision.model = "llm"`; fast local model |

```toml
[decision]
model = "heuristic"          # "heuristic" | "llm"
memory_write_threshold = 6
emotion_baseline = 0
timeout_ms = 800             # hard budget for the llm decision call
# llm_provider = "local-small"
# llm_model = "llama3.2:3b"
```

**Latency guard:** the LLM decision model carries a hard timeout and falls back
to heuristics on timeout, transport error, missing JSON, or invalid JSON. The
call must never fail because the decision model is slow or chatty.

**Importance scale boundary.** The router speaks 1–10 (human-readable, matches
the decision contract). engramai speaks 0.0–1.0. The conversion happens in
exactly one place (`src/memory.rs`), so no other module has to know.

### Smartness → provider

```
candidates = providers where enabled && smartness >= required
pick = min_by(smartness)                 # cheapest sufficient
```

Fallback: on 5xx / timeout / parse error, retry with the next eligible provider
(`fallback = true` only), up to `max_fallbacks`. Never silently downgrade below
the required floor; if nothing is eligible, return a router error and log it.

---

## 6. Memory — delegated to `engramai`

**Hard rule: DaRoutyRouter does not implement a memory database.** There is no
schema here, no FTS table, no embedding table, no decay math. `engramai`
(0.2.3) owns all of it; `src/memory.rs` is a ~200-line adapter.

### What the adapter maps

| Router concept | engramai call |
|---|---|
| transcript turn | `add_to_namespace(ns = "chat_msg")` |
| synthesized insight | `add_to_namespace(ns = "insight")` |
| importance 1–10 | `importance / 10.0` |
| recall for this call | `recall_from_namespace(query, limit, ctx, min_conf, ns)` |
| recent turns | `recall_recent(limit, ns)` |
| ageing / forgetting | `consolidate(days)` |
| dashboard numbers | `stats()` |

### Threading

`engramai::Memory` is a **blocking** API over SQLite. The adapter holds
`Arc<std::sync::Mutex<Memory>>` and every method wraps its work in
`tokio::task::spawn_blocking`, so the async runtime is never blocked. This is
the same arrangement the reference integration uses.

`engramai`'s error type is `Box<dyn Error>` (not `Send + Sync`), so errors are
stringified at the thread boundary and re-boxed. That is why the adapter's
signatures are `Box<dyn Error + Send + Sync>`.

### engramai quirks the adapter absorbs

These cost real debugging time; they are handled in `src/memory.rs` so no other
module has to know about them.

| Quirk | Consequence | Adapter's answer |
|---|---|---|
| `None` namespace means the literal `"default"`, not "all" | a `None` recent/recall silently returns empty | `None` is normalised to the chat namespace; `"*"` means all |
| importance is `0.0–1.0` | a router speaking `1–10` writes everything at max | converted in exactly one place |
| errors are `Box<dyn Error>` (not `Send + Sync`) | cannot cross `spawn_blocking` unchanged | stringified at the thread boundary |
| `add_to_namespace` deprecated for 0.4 | future breakage | isolated behind one `#[allow(deprecated)]` |
| dedup on write is on by default | a repeated turn merges into the existing memory instead of adding a row | expected; `dedup_threshold` tunes it |

`"*"` is the right namespace for call-time retrieval (`recall_from_namespace`
and `recall_recent` both special-case it in the storage layer). Use it rather
than querying namespaces one by one.

The **namespace split** still matters conceptually: transcripts live in
`chat_msg`, conclusions in `insight`. Recalling from only one of them loses half
the agent's memory — it will "forget" a fact it was told but still answer from a
stale conclusion about it. Retrieval therefore uses `"*"`.

### Config surface

```toml
[memory]
db = "agent.db"
chat_namespace = "chat_msg"
insight_namespace = "insight"
recall_limit = 5
min_confidence = 0.0
preset = "chatbot"        # chatbot | task_agent | personal_assistant | researcher

fts_weight = 0.15         # hybrid recall weights, ~1.0 total
embedding_weight = 0.60
actr_weight = 0.25

[memory.embedding]
provider = "ollama"       # ollama | openai
model = "mxbai-embed-large:latest"
host = "http://localhost:11434"
dimensions = 1024
```

If the embedding endpoint is unreachable, engramai degrades to FTS-only recall
(`has_embedding_support()` reports it). The agent still works, just less
semantically. Log that state at startup — a silent fallback looks like "bad
memory" to the user.

### Write policy (the router's only memory responsibility)

```
write if  should_write_memory
      AND importance >= decision.memory_write_threshold
      AND content non-trivial
```

What gets written:

| Source | namespace | type |
|---|---|---|
| user turns | `chat_msg` | `Episodic` |
| assistant turns | `chat_msg` | `Episodic` |
| `write_hint` (router decision) | `insight` | `Opinion` + `emotional_valence` |

`engramai` additionally performs its own unique work **you should not
reimplement**: ACT-R activation, Ebbinghaus decay, Hebbian association,
consolidation between working/core layers, dedup on write and recall, and
cluster→insight synthesis (`synthesis::{cluster, gate, insight}`) if you wire a
synthesis LLM. Wire that as a **background loop** (the reference integration
runs it every ~20 minutes), never inline in a request.

### Version risk

`Memory::add_to_namespace` is deprecated in 0.2.3 (removal planned for 0.4).
`store_raw`/`store_enriched` are not exposed on `Memory` in this version, so the
adapter keeps the deprecated call behind one `#[allow(deprecated)]` and a
comment. When upgrading, that single call site is the only change.

---

## 7. Routing & fallback

| Concern | Mechanism |
|---|---|
| agent version | model profile → `agent` + `smartness_override` |
| modality | profile `provider` pin, or provider capability tags (roadmap) |
| cost | smallest sufficient smartness |
| reliability | ordered fallback over eligible providers |
| failure isolation | per-provider circuit breaker (roadmap) |

Failure taxonomy and response:

| Failure | Action |
|---|---|
| connection refused / timeout | fallback, log `provider_error` |
| HTTP 429 | fallback, backoff, log rate-limit |
| 5xx | fallback, log |
| 4xx (bad request) | **no fallback** — the request is wrong |
| JSON parse error | retry once, then fallback |

---

## 8. Observability & logging

Every call appends one JSONL record:

```json
{
  "id": "…", "agent_id": "agent", "created_at": 1770000000,
  "request_model": "agent-fast", "request_user": "laptop",
  "importance": 4, "smartness": 3, "provider": "local-small",
  "prompt_tokens": 812, "completion_tokens": 96,
  "latency_ms": 640, "fallback_used": false,
  "decision_source": "heuristic", "memories_injected": 3,
  "response_snippet": "…"
}
```

The response also carries a non-standard `router` object (agent, provider,
importance, smartness, decision source, memories injected, latency). OpenAI
clients ignore unknown fields, so this is safe — and it makes debugging a
mis-routed call immediate instead of a log hunt.

Dashboard (`GET /api/logs`) shows: time, agent, provider, importance,
smartness, tokens, latency, fallback flag, memories injected, snippet. Roadmap:
per-provider spend and p95 latency — the OpenRouter-style view.

---

## 9. GUI

**Served by the same binary** (`GET /`), so remote deployment is just "open the
URL". Single-file HTML today; swap for a SPA build served by `tower-http`'s
static service when it outgrows one file.

| Tab | Function |
|---|---|
| Dashboard | health, endpoint, agent count, recent calls, model profiles |
| Call Logs | table of logged calls |
| Agents | pick agent → edit its TOML → validate + save |
| Config | read-only view of global config |

**Chromium note:** a plain browser already satisfies "Chromium based". If you
later want a desktop app, wrap the same UI in Tauri — no rewrite, because the
UI talks only to HTTP. Recommendation: **web-first**, Tauri only for local IPC.

Write safety: `PUT /api/agents/:id` deserializes into `AgentConfig` before
writing, so the GUI cannot corrupt a live config.

---

## 10. Remote deployment & security

```
[ phone ]──TLS──┐
[ laptop ]──TLS──┼──► reverse proxy (Caddy/nginx) ──► daroutyrouter :8000
[ server app ]──┘         │
                          └─ auth, rate limit, TLS termination
```

| Layer | Decision |
|---|---|
| bind address | `0.0.0.0` only in deployment; default stays `127.0.0.1` |
| auth | bearer token per caller, hashed in `config.toml` (roadmap: token table) |
| TLS | terminate at reverse proxy; don't hand-roll certs in Rust |
| CORS | permissive now (dashboard); tighten to token-bearing origins later |
| GUI auth | protect `/` and `/api/*` behind the same token before exposing publicly |
| secrets | `api_key = "env:OPENAI_API_KEY"` — resolved at load, never stored in the DB |

**Do not expose the server publicly until `/api/*` and `/` are authenticated.**
The GUI can rewrite agent configs; an unauthenticated GUI is remote code
execution by proxy.

---

## 11. Invariants & failure modes

1. A client can never cause a memory write directly — only the post-response pass writes.
2. A replayed request must not duplicate turns (hash-based dedupe).
3. Decision model failure degrades to heuristics; the call still completes.
4. Memory failure degrades to "no memories this turn"; the call still completes.
5. Provider failure falls back only across eligible providers.
6. Every call produces exactly one log line, including failures.
7. Config edits from the GUI are validated before write.
8. The canonical transcript is append-only; corrections are new turns.
9. Exactly one module touches `engramai`; nothing else knows its types.

---

## 12. Roadmap

**Phase 0 — skeleton (done)**
HTTP entrypoint, config loading, engram-backed memory adapter, heuristic
decision model, provider selection + fallback, JSONL logging, dashboard.
Verified end to end: a fact written on turn 1 is recalled on turn 2.

**Phase 1 — correctness**
- [ ] Canonical transcript + new-turn dedupe (§4)
- [ ] `X-Conversation-Id` / `session` plumbing into the transcript
- [ ] LLM decision model wired to a local fast model (interface exists)
- [ ] OpenAI streaming (`stream: true`, SSE passthrough)
- [ ] `/v1/models` populated from model profiles
- [ ] Don't persist turns for failed provider calls

**Phase 2 — memory quality**
- [ ] Background synthesis loop (cluster → gate → insight → demote sources)
- [ ] Background consolidation timer (`consolidate(days)`)
- [ ] Rolling transcript summaries for long conversations
- [ ] Per-tool memory visibility scopes (see open questions)

**Phase 3 — operations**
- [ ] Auth tokens per caller
- [ ] Circuit breakers, per-provider metrics
- [ ] SQLite call store + dashboard charts
- [ ] Config hot-reload
- [ ] Memory browser in the GUI (`stats`, list, pinpoint recall debug)

**Phase 4 — deployment**
- [ ] Reverse-proxy profile + TLS docs
- [ ] Container image
- [ ] Optional Tauri desktop shell

---

## 13. Open questions

1. **Memory visibility per tool.** If phone data should stay private from the
   laptop, you need per-turn visibility scopes. engramai has ACL/permission
   primitives (`grant`/`revoke`/`check_permission`) — decide whether to use them
   per caller before the transcript model hardens.
2. **Write ownership.** The router distills `write_hint` every turn. Is that
   cheap enough per call, or should distillation batch into the synthesis loop?
3. **Multimodal.** Do images belong in `content`, or as `metadata` attachments
   with their own store? Affects both engramai usage and provider messages.
4. **Multi-agent.** Today: one agent, several profiles. If two agents must share
   memories, decide whether that is one store with namespaces or two stores with
   cross-linking.
5. **Streaming + memory.** With `stream: true` the response must still be
   persisted and synthesized after the stream closes — synchronous or background
   job?
6. **Namespace layout.** `chat_msg` + `insight` today. Do per-caller namespaces
   (`chat_msg:phone`) beat one shared namespace plus ACLs?
