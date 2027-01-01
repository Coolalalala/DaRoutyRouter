//! Router orchestration — the agent lives here.
//!
//! Per-call flow (see docs/ARCHITECTURE.md §3):
//!
//!  1. authenticate caller            -> caller_id
//!  2. resolve agent                  -> model profile, else default_agent
//!  3. load agent config
//!  4. open/cache the agent's engram memory store
//!  5. ingest new turns               -> dedupe against canonical transcript
//!  6. decision model (cheap pass)    -> importance, emotion, smartness, write?
//!  7. retrieve memories              -> engramai hybrid recall
//!  8. assemble context               -> core | retrieved | transcript | new
//!  9. select provider                -> smallest smartness >= required
//! 10. call provider (with fallback)
//! 11. persist assistant turn
//! 12. synthesize memory (gated)
//! 13. log the call
//! 14. return OpenAI-compatible response

use crate::config::{AgentConfig, AppConfig, ProviderConfig};
use crate::decision::{DecisionInput, DecisionModel, DecisionOutput, HeuristicDecisionModel, LlmDecisionModel};
use crate::logging::CallLogger;
use crate::memory::{AgentMemory, MemoryHit, MemorySettings};
use crate::provider::{select_provider, ChatMessage, ChatRequest, HttpProvider, Provider};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::Mutex;

/// Incoming OpenAI-compatible chat/completions request.
#[derive(Debug, Deserialize)]
pub struct RouteRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub user: Option<String>,
    /// Which caller/tool this is; falls back to `user`, then "local".
    #[serde(default)]
    pub session: Option<String>,
}

fn default_temperature() -> f32 { 0.7 }

/// Outgoing OpenAI-compatible response, plus router diagnostics.
#[derive(Debug, Serialize)]
pub struct RouteResponse {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<crate::provider::ChatChoice>,
    pub usage: Option<crate::provider::ChatUsage>,
    /// Router-side trace (non-standard; harmless to OpenAI clients).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub router: Option<RouterTrace>,
}

#[derive(Debug, Serialize, Clone)]
pub struct RouterTrace {
    pub agent_id: String,
    pub provider: String,
    pub importance: u8,
    pub emotion: i8,
    pub smartness: u8,
    pub decision_source: String,
    pub memories_injected: usize,
    pub fallback_used: bool,
    pub latency_ms: u128,
}

/// The router: a single agent living in the router, many callers/tools.
pub struct Router {
    pub app_config: AppConfig,
    pub data_dir: PathBuf,
    /// agent_id -> opened engram store
    memories: Mutex<HashMap<String, Arc<AgentMemory>>>,
    /// provider name -> provider instance
    pub providers: HashMap<String, Arc<dyn Provider>>,
    pub logger: Arc<CallLogger>,
    /// decision model per agent (built lazily from the agent's config)
    decisions: Mutex<HashMap<String, Arc<dyn DecisionModel>>>,
}

impl Router {
    pub async fn new(app_config: AppConfig, data_dir: PathBuf) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let logger = Arc::new(CallLogger::new(data_dir.join("logs"))?);

        // Register every provider declared by any agent config found on disk.
        let mut providers: HashMap<String, Arc<dyn Provider>> = HashMap::new();
        if let Ok(entries) = std::fs::read_dir(data_dir.join("config")) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) != Some("toml") {
                    continue;
                }
                if let Ok(text) = std::fs::read_to_string(&path) {
                    if let Ok(cfg) = toml::from_str::<AgentConfig>(&text) {
                        for pc in cfg.providers {
                            providers
                                .entry(pc.name.clone())
                                .or_insert_with(|| Arc::new(HttpProvider::new(pc)) as Arc<dyn Provider>);
                        }
                    }
                }
            }
        }

        Ok(Self {
            app_config,
            data_dir,
            memories: Mutex::new(HashMap::new()),
            providers,
            logger,
            decisions: Mutex::new(HashMap::new()),
        })
    }

    /// Register a provider instance under a name (tests / hot-reload).
    pub fn register_provider(&mut self, name: String, provider: Arc<dyn Provider>) {
        self.providers.insert(name, provider);
    }

    /// Get (or open) the engram store for an agent.
    async fn memory_for(&self, agent_id: &str, settings: &MemorySettings) -> Result<Arc<AgentMemory>, Box<dyn std::error::Error + Send + Sync>> {
        let mut guard = self.memories.lock().await;
        if let Some(m) = guard.get(agent_id) {
            return Ok(m.clone());
        }
        let mem = Arc::new(AgentMemory::open(&self.data_dir, settings.clone()).await?);
        guard.insert(agent_id.to_string(), mem.clone());
        Ok(mem)
    }

    /// Get (or build) the decision model for an agent.
    async fn decision_for(
        &self,
        agent_id: &str,
        cfg: &AgentConfig,
    ) -> Arc<dyn DecisionModel> {
        let mut guard = self.decisions.lock().await;
        if let Some(d) = guard.get(agent_id) {
            return d.clone();
        }
        let model: Arc<dyn DecisionModel> = match cfg.decision.model.as_str() {
            "llm" => {
                let provider = cfg
                    .decision
                    .llm_provider
                    .as_ref()
                    .and_then(|name| cfg.providers.iter().find(|p| &p.name == name));
                match provider {
                    Some(p) => Arc::new(LlmDecisionModel::new(
                        p.base_url.clone(),
                        cfg.decision
                            .llm_model
                            .clone()
                            .unwrap_or_else(|| p.upstream_model()),
                        p.api_key.clone().or_else(|| std::env::var("OPENAI_API_KEY").ok()),
                        cfg.decision.timeout_ms,
                    )),
                    None => {
                        tracing::warn!(
                            "agent '{agent_id}' requested llm decision model but llm_provider is missing; using heuristics"
                        );
                        Arc::new(HeuristicDecisionModel::new())
                    }
                }
            }
            _ => Arc::new(HeuristicDecisionModel::new()),
        };
        guard.insert(agent_id.to_string(), model.clone());
        model
    }

    /// Main entrypoint.
    pub async fn route(
        &self,
        req: RouteRequest,
    ) -> Result<RouteResponse, Box<dyn std::error::Error + Send + Sync>> {
        let started = std::time::Instant::now();

        // 1-2. Resolve agent from the model specifier.
        let agent_id = self.resolve_agent(req.model.as_deref());

        // 3. Load agent config.
        let agent_cfg = self
            .app_config
            .agent_config(&agent_id, self.data_dir.to_str().unwrap_or("data"))?;

        // 4. Open the agent's memory (engramai owns the DB).
        let memory = self.memory_for(&agent_id, &agent_cfg.memory).await?;

        // 5. Ingest the newest user turn.
        let latest_user = req
            .messages
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .map(|m| m.content.clone())
            .unwrap_or_default();

        let required_smartness = req
            .model
            .as_deref()
            .and_then(|m| self.app_config.model_profiles.get(m))
            .and_then(|p| p.smartness_override)
            .unwrap_or(agent_cfg.smartness);

        // Recent turns give the decision model its mood window.
        let recent = memory
            .recent(8, Some(&agent_cfg.memory.chat_namespace))
            .await
            .unwrap_or_default();

        // 6. Decision model (cheap pass, before expensive retrieval).
        let decision_model = self.decision_for(&agent_id, &agent_cfg).await;
        let decision = decision_model
            .decide(&DecisionInput {
                agent_id: agent_id.clone(),
                user_message: latest_user.clone(),
                core_memories: agent_cfg.core_memories.clone(),
                recent_history: recent,
                required_smartness,
                emotion_baseline: agent_cfg.decision.emotion_baseline,
            })
            .await
            .unwrap_or_else(|e| {
                tracing::warn!("decision model failed ({e}); using heuristic defaults");
                DecisionOutput {
                    importance: 4,
                    emotion: agent_cfg.decision.emotion_baseline,
                    smartness: required_smartness.max(3),
                    focus_query: None,
                    focus_memory_ids: vec![],
                    should_write_memory: false,
                    write_hint: None,
                    source: "fallback".into(),
                }
            })
            .clamped(required_smartness, 1);

        // Persist the user turn now that we know how important it is.
        if !latest_user.is_empty() {
            if let Err(e) = memory
                .write_turn("user", &latest_user, decision.importance)
                .await
            {
                tracing::warn!("failed to persist user turn: {e}");
            }
        }

        // 7. Retrieval, using the decision's focus query when it has one.
        let query = decision
            .focus_query
            .clone()
            .filter(|q| !q.trim().is_empty())
            .unwrap_or_else(|| latest_user.clone());
        let mut retrieved: Vec<MemoryHit> = if query.trim().is_empty() {
            Vec::new()
        } else {
            // "*" spans every namespace: the transcript (`chat_msg`) holds what
            // was actually said, the insights (`insight`) hold what the router
            // concluded. Searching only one loses half the agent's memory.
            memory
                .recall(&query, agent_cfg.memory.recall_limit, Some("*"))
                .await
                .unwrap_or_else(|e| {
                    tracing::warn!("memory recall failed: {e}");
                    Vec::new()
                })
        };
        // Force-include any memories the decision explicitly asked for.
        for id in &decision.focus_memory_ids {
            if !retrieved.iter().any(|h| &h.id == id) {
                if let Ok(hits) = memory.recent(64, Some("*")).await {
                    if let Some(hit) = hits.into_iter().find(|h| &h.id == id) {
                        retrieved.push(hit);
                    }
                }
            }
        }

        // 8. Assemble context.
        let mut provider_messages: Vec<ChatMessage> = Vec::new();
        for cm in &agent_cfg.core_memories {
            provider_messages.push(ChatMessage { role: "system".into(), content: cm.clone() });
        }
        for hit in &retrieved {
            provider_messages.push(ChatMessage {
                role: "system".into(),
                content: format!("[memory conf={:.2}] {}", hit.confidence, hit.content),
            });
        }
        if decision.emotion != 0 {
            provider_messages.push(ChatMessage {
                role: "system".into(),
                content: format!("[affect] current emotional tone: {}", decision.emotion),
            });
        }
        provider_messages.extend(req.messages.clone());

        // 9. Provider selection.
        let agent_providers: Vec<ProviderConfig> = agent_cfg.providers.clone();
        let selection = select_provider(&agent_providers, decision.smartness).ok_or_else(|| {
            format!(
                "no enabled provider with smartness >= {} (decision asked for {})",
                decision.smartness, decision.smartness
            )
        })?;

        let chat_req = ChatRequest {
            model: selection.provider.upstream_model(),
            messages: provider_messages,
            temperature: req.temperature,
            stream: req.stream,
            max_tokens: req.max_tokens,
        };

        // 10. Call with fallback.
        let mut tried = vec![selection.provider.name.clone()];
        let mut fallback_used = false;
        let mut last_err;
        let mut used_provider = selection.provider.name.clone();

        let primary = self
            .providers
            .get(&selection.provider.name)
            .ok_or_else(|| format!("provider '{}' not registered", selection.provider.name))?;

        let result = match primary.chat_completion(&chat_req).await {
            Ok(resp) => Some(resp),
            Err(e) => {
                tracing::warn!("primary provider '{}' failed: {e}", selection.provider.name);
                last_err = format!("{}: {e}", selection.provider.name);
                let mut ok = None;
                for fallback_cfg in crate::provider::fallback_chain(&agent_providers, decision.smartness, &tried) {
                    if let Some(prov) = self.providers.get(&fallback_cfg.name) {
                        match prov.chat_completion(&chat_req).await {
                            Ok(resp) => {
                                fallback_used = true;
                                used_provider = fallback_cfg.name.clone();
                                ok = Some(resp);
                                break;
                            }
                            Err(e) => {
                                tracing::warn!("fallback '{}' failed: {e}", fallback_cfg.name);
                                tried.push(fallback_cfg.name.clone());
                                last_err = format!("{}: {e}", fallback_cfg.name);
                            }
                        }
                    }
                }
                if ok.is_none() {
                    return Err(format!("all providers failed; last error: {last_err}").into());
                }
                ok
            }
        };

        let Some(resp) = result else {
            return Err(format!("all providers failed; tried: {}", tried.join(", ")).into());
        };

        // 11-12. Persist the answer, then synthesize memory if the router decided to.
        if let Some(choice) = resp.choices.first() {
            if let Err(e) = memory
                .write_turn("assistant", &choice.message.content, decision.importance)
                .await
            {
                tracing::warn!("failed to persist assistant turn: {e}");
            }

            if decision.should_write_memory
                && decision.importance >= agent_cfg.decision.memory_write_threshold
            {
                let text = decision
                    .write_hint
                    .clone()
                    .unwrap_or_else(|| choice.message.content.clone());
                if let Err(e) = memory
                    .write_insight(&text, decision.importance, decision.emotion)
                    .await
                {
                    tracing::warn!("failed to write synthesized memory: {e}");
                }
            }
        }

        // 13. Log.
        let latency_ms = started.elapsed().as_millis();
        let _ = self.logger.log_call(
            &agent_id,
            &req,
            &resp,
            &used_provider,
            decision.importance,
            decision.smartness,
            fallback_used,
            &decision.source,
            retrieved.len(),
            latency_ms,
        );

        // 14. Respond.
        Ok(RouteResponse {
            id: format!("chatcmpl-{}", uuid::Uuid::new_v4()),
            object: "chat.completion".into(),
            created: chrono::Utc::now().timestamp(),
            model: req.model.clone().unwrap_or_else(|| agent_id.clone()),
            choices: resp.choices,
            usage: resp.usage,
            router: Some(RouterTrace {
                agent_id,
                provider: used_provider,
                importance: decision.importance,
                emotion: decision.emotion,
                smartness: decision.smartness,
                decision_source: decision.source,
                memories_injected: retrieved.len(),
                fallback_used,
                latency_ms,
            }),
        })
    }

    /// Resolve agent id from a `model` specifier via model_profiles.
    pub fn resolve_agent(&self, model: Option<&str>) -> String {        if let Some(model) = model {
            if let Some(profile) = self.app_config.model_profiles.get(model) {
                return profile.agent.clone();
            }
        }
        self.app_config.default_agent.clone()
    }

    /// Load an agent's config (helper for the management API).
    pub fn agent_config(&self, agent_id: &str) -> Result<AgentConfig, Box<dyn std::error::Error + Send + Sync>> {
        self.app_config
            .agent_config(agent_id, self.data_dir.to_str().unwrap_or("data"))
    }

    /// engramai stats for the dashboard.
    pub async fn memory_stats(&self, agent_id: &str) -> Result<serde_json::Value, Box<dyn std::error::Error + Send + Sync>> {
        let cfg = self.agent_config(agent_id)?;
        let memory = self.memory_for(agent_id, &cfg.memory).await?;
        memory.stats().await
    }

    /// Recent memories for the dashboard / debugging.
    pub async fn memory_recent(
        &self,
        agent_id: &str,
        limit: usize,
        namespace: Option<&str>,
    ) -> Result<Vec<MemoryHit>, Box<dyn std::error::Error + Send + Sync>> {
        let cfg = self.agent_config(agent_id)?;
        let memory = self.memory_for(agent_id, &cfg.memory).await?;
        memory.recent(limit, namespace).await
    }

    /// Recall against an agent's memory (debugging aid).
    pub async fn memory_search(
        &self,
        agent_id: &str,
        query: &str,
        limit: usize,
    ) -> Result<Vec<MemoryHit>, Box<dyn std::error::Error + Send + Sync>> {
        let cfg = self.agent_config(agent_id)?;
        let memory = self.memory_for(agent_id, &cfg.memory).await?;
        memory.recall(query, limit, None).await
    }
}
