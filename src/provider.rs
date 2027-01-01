//! Provider selection and calling.
//!
//! Providers are OpenAI-compatible endpoints. Router picks the provider with the
//! smallest `smartness` >= required smartness, with optional fallback.

use serde::{Deserialize, Serialize};

/// OpenAI-compatible chat completion request (subset).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub max_tokens: Option<u32>,
}

fn default_temperature() -> f32 { 0.7 }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatResponse {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: Option<ChatUsage>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatChoice {
    pub index: u32,
    pub message: ChatMessage,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

/// Result of provider selection.
#[derive(Debug, Clone)]
pub struct ProviderSelection {
    pub provider: crate::config::ProviderConfig,
    pub required_smartness: u8,
}

/// Trait for calling a provider.
#[async_trait::async_trait]
pub trait Provider: Send + Sync {
    async fn chat_completion(
        &self,
        req: &ChatRequest,
    ) -> Result<ChatResponse, Box<dyn std::error::Error + Send + Sync>>;
}

/// HTTP provider implementation.
pub struct HttpProvider {
    pub config: crate::config::ProviderConfig,
    client: reqwest::Client,
}

impl HttpProvider {
    pub fn new(config: crate::config::ProviderConfig) -> Self {
        Self {
            config,
            client: reqwest::Client::new(),
        }
    }
}

#[async_trait::async_trait]
impl Provider for HttpProvider {
    async fn chat_completion(
        &self,
        req: &ChatRequest,
    ) -> Result<ChatResponse, Box<dyn std::error::Error + Send + Sync>> {
        let url = format!("{}/v1/chat/completions", self.config.base_url.trim_end_matches('/'));
        let mut request = self.client.post(&url).json(req);
        if let Some(key) = &self.config.api_key {
            request = request.bearer_auth(key);
        }
        let resp = request.send().await?;
        let body = resp.text().await?;
        let parsed: ChatResponse = serde_json::from_str(&body)?;
        Ok(parsed)
    }
}

/// Selects the best provider from a list given required smartness.
pub fn select_provider(
    providers: &[crate::config::ProviderConfig],
    required_smartness: u8,
) -> Option<ProviderSelection> {
    let mut eligible: Vec<&crate::config::ProviderConfig> = providers
        .iter()
        .filter(|p| p.enabled && p.smartness >= required_smartness)
        .collect();
    eligible.sort_by_key(|p| p.smartness);
    eligible.into_iter().next().map(|p| ProviderSelection {
        provider: p.clone(),
        required_smartness,
    })
}

/// Fallback chain: after the primary, pick next best eligible provider.
pub fn fallback_chain(
    providers: &[crate::config::ProviderConfig],
    required_smartness: u8,
    used: &[String],
) -> Vec<crate::config::ProviderConfig> {
    providers
        .iter()
        .filter(|p| p.enabled && p.fallback && p.smartness >= required_smartness && !used.contains(&p.name))
        .cloned()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ProviderConfig;

    fn p(name: &str, smartness: u8) -> ProviderConfig {
        ProviderConfig {
            name: name.into(),
            model: None,
            base_url: "http://localhost".into(),
            api_key: None,
            smartness,
            enabled: true,
            fallback: true,
        }
    }

    #[test]
    fn select_picks_smallest_sufficient() {
        let providers = vec![p("slow", 3), p("fast", 6), p("big", 9)];
        let sel = select_provider(&providers, 5).unwrap();
        assert_eq!(sel.provider.name, "fast");
    }

    #[test]
    fn none_when_below_all() {
        let providers = vec![p("slow", 3), p("fast", 6)];
        assert!(select_provider(&providers, 10).is_none());
    }
}
