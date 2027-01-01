//! DaRoutyRouter — OpenAI-compatible agent router.
//!
//! ```text
//!  caller (app A) ─┐
//!  caller (app B) ─┼─► POST /v1/chat/completions
//!  caller (app C) ─┘        │
//!                           ▼
//!                    ┌─────────────┐
//!                    │   Router    │  ← the agent lives here
//!                    └──────┬──────┘
//!          ┌────────────────┼────────────────┐
//!          ▼                ▼                ▼
//!    Memory layer     Decision model     Providers
//!    ({agent}.db)     (importance/       (local/cloud,
//!    engramai port     emotion/           smartness tiers,
//!                      smartness)         fallback)
//!                           │
//!                           ▼
//!                     Call logger → dashboard
//! ```

pub mod config;
pub mod decision;
pub mod logging;
pub mod memory;
pub mod provider;
pub mod router;
pub mod server;

pub use config::{AgentConfig, AppConfig, ModelProfile, ProviderConfig};
pub use decision::{DecisionInput, DecisionModel, DecisionOutput};
pub use logging::{CallLogger, LogEntry};
pub use memory::{AgentMemory, MemoryHit, MemorySettings};
pub use provider::{ChatMessage, ChatRequest, ChatResponse, Provider, ProviderSelection};
pub use router::{RouteRequest, RouteResponse, Router};
