//! Configuration layer: global config + per-agent configs + model profiles.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;

/// Top-level program configuration (`./config.toml`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    #[serde(default = "default_server_host")]
    pub server_host: String,

    #[serde(default = "default_server_port")]
    pub server_port: u16,

    #[serde(default)]
    pub ui_theme: String,

    #[serde(default = "default_default_agent")]
    pub default_agent: String,

    #[serde(default)]
    pub routing_defaults: RoutingDefaults,

    #[serde(default)]
    pub model_profiles: HashMap<String, ModelProfile>,
}

fn default_server_host() -> String { "127.0.0.1".to_string() }
fn default_server_port() -> u16 { 8000 }
fn default_ui_theme() -> String { "system".to_string() }
fn default_default_agent() -> String { "agent".to_string() }

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RoutingDefaults {
    #[serde(default = "default_fallback_enabled")]
    pub fallback_enabled: bool,
    #[serde(default = "default_max_fallbacks")]
    pub max_fallbacks: u32,
}

fn default_fallback_enabled() -> bool { true }
fn default_max_fallbacks() -> u32 { 2 }

/// A model profile maps a request `model` string to an agent + optional override.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelProfile {
    /// Agent id this model routes to.
    pub agent: String,
    /// Optional smartness override for this specific model.
    #[serde(default)]
    pub smartness_override: Option<u8>,
    /// Optional provider override.
    #[serde(default)]
    pub provider: Option<String>,
}

/// Per-agent configuration (`./data/config/{agent}.toml`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentConfig {
    #[serde(default = "default_agent_name")]
    pub name: String,

    /// Memory backend settings. All storage/recall behaviour is delegated to
    /// the external `engramai` crate; this only chooses its parameters.
    #[serde(default)]
    pub memory: crate::memory::MemorySettings,

    /// Core memories / persona injected into every conversation.
    #[serde(default)]
    pub core_memories: Vec<String>,

    /// Decision model settings.
    #[serde(default)]
    pub decision: DecisionSettings,

    /// Available providers for this agent.
    #[serde(default)]
    pub providers: Vec<ProviderConfig>,

    /// Smartness tier this agent targets (1-10).
    #[serde(default = "default_smartness")]
    pub smartness: u8,
}

fn default_agent_name() -> String { "agent".to_string() }
fn default_smartness() -> u8 { 5 }

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct DecisionSettings {
    /// Minimum importance (1-10) to trigger a memory write.
    #[serde(default = "default_memory_write_threshold")]
    pub memory_write_threshold: u8,
    /// Emotion baseline (-7..=7).
    #[serde(default = "default_emotion_baseline")]
    pub emotion_baseline: i8,
    /// Which decision backend: "heuristic" | "llm".
    #[serde(default = "default_decision_model")]
    pub model: String,
    /// Provider name (from this agent's providers) used for "llm" mode.
    #[serde(default)]
    pub llm_provider: Option<String>,
    /// Upstream model id for "llm" mode.
    #[serde(default)]
    pub llm_model: Option<String>,
    /// Hard budget for the decision call, in milliseconds.
    #[serde(default = "default_decision_timeout_ms")]
    pub timeout_ms: u64,
}

fn default_memory_write_threshold() -> u8 { 6 }
fn default_emotion_baseline() -> i8 { 0 }
fn default_decision_model() -> String { "heuristic".to_string() }
fn default_decision_timeout_ms() -> u64 { 800 }

/// A provider the router can call (OpenAI-compatible endpoint).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderConfig {
    /// Logical name used in config, logs, and fallback ordering.
    pub name: String,
    /// Upstream model id sent to the API (e.g. `gpt-4o-mini`,
    /// `hf.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF:Q8_0`).
    /// Defaults to `name` when omitted, but should normally be set.
    #[serde(default)]
    pub model: Option<String>,
    pub base_url: String,
    pub api_key: Option<String>,
    /// Smartness tier of this provider (1-10). Router picks smallest >= required.
    pub smartness: u8,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_true")]
    pub fallback: bool,
}

impl ProviderConfig {
    /// The model id to actually send upstream.
    pub fn upstream_model(&self) -> String {
        self.model.clone().unwrap_or_else(|| self.name.clone())
    }
}

fn default_true() -> bool { true }

/// Loader for configs.
impl AppConfig {
    pub fn load() -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let path = PathBuf::from("config.toml");
        if !path.exists() {
            // Return a sensible default so the app can run out of the box.
            return Ok(Self::default());
        }
        let contents = std::fs::read_to_string(&path)?;
        let cfg: Self = toml::from_str(&contents)?;
        Ok(cfg)
    }

    pub fn agent_config(
        &self,
        agent_id: &str,
        data_dir: &str,
    ) -> Result<AgentConfig, Box<dyn std::error::Error + Send + Sync>> {
        let path = format!("{}/config/{}.toml", data_dir, agent_id);
        let contents = std::fs::read_to_string(&path)?;
        let cfg: AgentConfig = toml::from_str(&contents)?;
        Ok(cfg)
    }
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            server_host: default_server_host(),
            server_port: default_server_port(),
            ui_theme: default_ui_theme(),
            default_agent: default_default_agent(),
            routing_defaults: RoutingDefaults::default(),
            model_profiles: HashMap::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_has_sensible_values() {
        let cfg = AppConfig::default();
        assert_eq!(cfg.server_port, 8000);
        assert_eq!(cfg.default_agent, "agent");
    }
}
