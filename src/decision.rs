//! Decision modeling.
//!
//! For each call, a decision model (or algorithm) decides:
//!   - importance (1-10): how much memory read/write effort
//!   - emotion (-7..=7): current emotional tone
//!   - smartness (1-10): how much reasoning effort -> which provider to pick
//!
//! The decision model must be cheaper than the answer model it steers, and it
//! must never fail the request: on timeout or parse error the router degrades
//! to `HeuristicDecisionModel`.

use crate::memory::MemoryHit;
use serde::{Deserialize, Serialize};

/// Input to the decision model: cheap context assembled by the router.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionInput {
    pub agent_id: String,
    pub user_message: String,
    pub core_memories: Vec<String>,
    /// Recent turns (newest first) — enough to read the mood, not the archive.
    pub recent_history: Vec<MemoryHit>,
    /// Required smartness floor from the model profile / agent config.
    pub required_smartness: u8,
    /// Carried-forward emotional baseline (-7..=7).
    pub emotion_baseline: i8,
}

/// Output of the decision model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionOutput {
    /// Memory read/write effort (1-10).
    pub importance: u8,
    /// Emotional tone (-7..=7).
    pub emotion: i8,
    /// Reasoning effort needed (1-10) -> provider selection.
    pub smartness: u8,
    /// Retrieval query override (falls back to the raw user message).
    pub focus_query: Option<String>,
    /// engramai memory ids to force into context. Ids are strings in engramai.
    #[serde(default)]
    pub focus_memory_ids: Vec<String>,
    /// Whether the router should persist a synthesized memory this turn.
    pub should_write_memory: bool,
    /// One-line hint of what to persist.
    pub write_hint: Option<String>,
    /// Which backend produced this (`heuristic` / `llm`), for the call log.
    #[serde(default)]
    pub source: String,
}

impl DecisionOutput {
    /// Apply the hard floors the router must respect regardless of backend.
    pub fn clamped(mut self, required_smartness: u8, importance_floor: u8) -> Self {
        self.importance = self.importance.clamp(importance_floor.max(1), 10);
        self.smartness = self.smartness.clamp(required_smartness.max(1), 10);
        self.emotion = self.emotion.clamp(-7, 7);
        self
    }
}

/// Trait for a decision backend.
#[async_trait::async_trait]
pub trait DecisionModel: Send + Sync {
    async fn decide(
        &self,
        input: &DecisionInput,
    ) -> Result<DecisionOutput, Box<dyn std::error::Error + Send + Sync>>;

    fn name(&self) -> &'static str;
}

/// Zero-cost heuristic backend (default).
pub struct HeuristicDecisionModel;

impl HeuristicDecisionModel {
    pub fn new() -> Self { Self }
}

impl Default for HeuristicDecisionModel {
    fn default() -> Self { Self::new() }
}

#[async_trait::async_trait]
impl DecisionModel for HeuristicDecisionModel {
    fn name(&self) -> &'static str { "heuristic" }

    async fn decide(
        &self,
        input: &DecisionInput,
    ) -> Result<DecisionOutput, Box<dyn std::error::Error + Send + Sync>> {
        let msg = input.user_message.to_lowercase();
        let len = input.user_message.chars().count();

        // Importance: length band + explicit memory intent cues.
        let mut importance: u8 = if len > 400 { 7 } else if len > 120 { 5 } else if len > 30 { 3 } else { 2 };
        let cues = ["remember", "don't forget", "note that", "important", "my name is", "i prefer", "always", "never"];
        if cues.iter().any(|c| msg.contains(c)) {
            importance = importance.max(8);
        }
        if msg.contains("forget") || msg.contains("ignore that") {
            importance = importance.max(6);
        }

        // Smartness: long/complex asks and explicit floors raise it.
        let sophisticated = ["why", "explain", "analyse", "analyze", "design", "implement", "compare", "prove"];
        let mut smartness: u8 = if len > 300 { 7 } else if len > 80 { 5 } else { 3 };
        if sophisticated.iter().any(|c| msg.contains(c)) {
            smartness = smartness.max(7);
        }

        // Emotion: drift from baseline using simple affect cues.
        let positive = ["thanks", "great", "love", "happy", "awesome", "yes"];
        let negative = ["angry", "sad", "hate", "broken", "wrong", "no!", "stop"];
        let mut emotion = input.emotion_baseline;
        if positive.iter().any(|c| msg.contains(c)) { emotion += 1; }
        if negative.iter().any(|c| msg.contains(c)) { emotion -= 1; }

        Ok(DecisionOutput {
            importance: importance.clamp(1, 10),
            emotion: emotion.clamp(-7, 7),
            smartness: smartness.clamp(1, 10),
            focus_query: None,
            focus_memory_ids: Vec::new(),
            should_write_memory: importance >= 6,
            write_hint: None,
            source: "heuristic".to_string(),
        })
    }
}

/// LLM-backed decision backend: one cheap call, strict JSON, hard timeout.
pub struct LlmDecisionModel {
    client: reqwest::Client,
    endpoint: String,
    api_key: Option<String>,
    model: String,
    timeout: std::time::Duration,
    fallback: HeuristicDecisionModel,
}

impl LlmDecisionModel {
    pub fn new(
        base_url: String,
        model: String,
        api_key: Option<String>,
        timeout_ms: u64,
    ) -> Self {
        Self {
            client: reqwest::Client::new(),
            endpoint: format!("{}/v1/chat/completions", base_url.trim_end_matches('/')),
            api_key,
            model,
            timeout: std::time::Duration::from_millis(timeout_ms),
            fallback: HeuristicDecisionModel::new(),
        }
    }

    fn build_prompt(input: &DecisionInput) -> String {
        let recent: String = input
            .recent_history
            .iter()
            .take(8)
            .rev()
            .map(|h| format!("- [{}]\n", truncate(&h.content, 160)))
            .collect();

        format!(
            r#"You are the decision module of a persistent agent. Read the newest user turn and decide how much effort to spend and whether it is worth remembering.

Core persona:
{core}

Recent turns:
{recent}

Newest user turn:
{msg}

Reply with ONLY a JSON object, no prose, no code fences:
{{"importance": <1-10>, "emotion": <-7..7>, "smartness": <1-10>, "focus_query": "<short retrieval query>", "focus_memory_ids": [], "should_write_memory": <true|false>, "write_hint": "<one line to remember, or null>"}}

Guidance:
- importance 1-3: small talk, logistics. 4-6: preferences, plans. 7-10: identity, commitments, strong emotion.
- smartness 1-3: trivial. 4-6: normal reasoning. 7-10: hard analysis or design.
- emotion: the agent's affective tone after reading this turn."#,
            core = input.core_memories.join("\n"),
            recent = recent,
            msg = input.user_message,
        )
    }
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        s.chars().take(n).collect::<String>() + "…"
    }
}

#[async_trait::async_trait]
impl DecisionModel for LlmDecisionModel {
    fn name(&self) -> &'static str { "llm" }

    async fn decide(
        &self,
        input: &DecisionInput,
    ) -> Result<DecisionOutput, Box<dyn std::error::Error + Send + Sync>> {
        let body = serde_json::json!({
            "model": self.model,
            "temperature": 0.2,
            "messages": [
                {"role": "user", "content": Self::build_prompt(input)}
            ],
        });

        let mut req = self.client.post(&self.endpoint).json(&body).timeout(self.timeout);
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }

        let parsed = async {
            let resp = req.send().await?;
            let text = resp.text().await?;
            let json: serde_json::Value = serde_json::from_str(&text)?;
            let content = json["choices"][0]["message"]["content"]
                .as_str()
                .ok_or("decision response had no content")?;
            Ok::<String, Box<dyn std::error::Error + Send + Sync>>(content.to_string())
        }
        .await;

        let content = match parsed {
            Ok(c) => c,
            Err(e) => {
                tracing::warn!("decision LLM call failed ({e}); falling back to heuristics");
                return self.fallback.decide(input).await;
            }
        };

        // Extract the first JSON object from the reply.
        let start = match content.find('{') { Some(i) => i, None => {
            tracing::warn!("decision LLM returned no JSON; falling back to heuristics");
            return self.fallback.decide(input).await;
        }};
        let end = match content.rfind('}') { Some(i) => i, None => content.len() - 1 };
        let slice = content.get(start..=end).unwrap_or("{}");

        match serde_json::from_str::<serde_json::Value>(slice) {
            Ok(v) => Ok(DecisionOutput {
                importance: v["importance"].as_u64().unwrap_or(4).clamp(1, 10) as u8,
                emotion: v["emotion"].as_i64().unwrap_or(0).clamp(-7, 7) as i8,
                smartness: v["smartness"].as_u64().unwrap_or(4).clamp(1, 10) as u8,
                focus_query: v["focus_query"].as_str().map(|s| s.to_string()),
                focus_memory_ids: v["focus_memory_ids"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
                    .unwrap_or_default(),
                should_write_memory: v["should_write_memory"].as_bool().unwrap_or(false),
                write_hint: v["write_hint"].as_str().map(|s| s.to_string()),
                source: "llm".to_string(),
            }),
            Err(e) => {
                tracing::warn!("decision LLM JSON invalid ({e}); falling back to heuristics");
                self.fallback.decide(input).await
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(msg: &str) -> DecisionInput {
        DecisionInput {
            agent_id: "agent".into(),
            user_message: msg.into(),
            core_memories: vec![],
            recent_history: vec![],
            required_smartness: 1,
            emotion_baseline: 0,
        }
    }

    #[tokio::test]
    async fn remember_cue_raises_importance_and_write_intent() {
        let d = HeuristicDecisionModel::new()
            .decide(&input("Please remember that I like thin crust pizza"))
            .await
            .unwrap();
        assert!(d.importance >= 8);
        assert!(d.should_write_memory);
    }

    #[tokio::test]
    async fn trivial_message_stays_cheap() {
        let d = HeuristicDecisionModel::new().decide(&input("hi")).await.unwrap();
        assert!(d.importance <= 3);
        assert!(!d.should_write_memory);
        assert!(d.smartness <= 3);
    }

    #[tokio::test]
    async fn analysis_request_raises_smartness() {
        let d = HeuristicDecisionModel::new()
            .decide(&input("explain why this design fails under load"))
            .await
            .unwrap();
        assert!(d.smartness >= 7);
    }

    #[tokio::test]
    async fn clamp_enforces_floor() {
        let d = DecisionOutput {
            importance: 1,
            emotion: 99,
            smartness: 1,
            focus_query: None,
            focus_memory_ids: vec![],
            should_write_memory: false,
            write_hint: None,
            source: "llm".into(),
        }
        .clamped(6, 4);
        assert_eq!(d.smartness, 6);
        assert_eq!(d.importance, 4);
        assert_eq!(d.emotion, 7);
    }
}
