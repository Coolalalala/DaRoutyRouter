//! Memory layer — a thin adapter over the external `engramai` crate.
//!
//! DaRoutyRouter does **not** own a memory schema. Storage, hybrid recall
//! (FTS + embeddings + ACT-R), consolidation, Ebbinghaus forgetting, Hebbian
//! association and synthesis all live inside `engramai`.
//!
//! This module only maps the router's vocabulary onto engramai's:
//!
//! | Router concept        | engramai concept                                  |
//! |-----------------------|---------------------------------------------------|
//! | transcript turn       | `add_to_namespace(ns = "chat_msg")`               |
//! | synthesized memory    | `add_to_namespace(ns = "insight")`                |
//! | importance 1..10      | `importance as f64 / 10.0` (engramai is 0.0..1.0) |
//! | recall for the call   | `recall_from_namespace` / `recall_recent`         |
//! | ageing the store      | `consolidate(days)`                                |
//!
//! `engramai::Memory` is a blocking API over SQLite, so every call is wrapped
//! in `spawn_blocking` behind a `std::sync::Mutex`, exactly as the reference
//! integration does.

use engramai::{
    EmbeddingConfig, Memory, MemoryConfig, MemoryRecord, MemoryType,
};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// Namespace holding raw conversation turns.
pub const NS_CHAT: &str = "chat_msg";
/// Namespace holding synthesized memories / insights.
pub const NS_INSIGHT: &str = "insight";

/// Router-facing memory settings.
///
/// These map 1:1 onto `engramai::MemoryConfig`, plus the few knobs the router
/// itself needs (paths, namespaces, importance scaling).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemorySettings {
    /// Database file, relative to the data dir (e.g. `agent.db`).
    #[serde(default = "default_db")]
    pub db: String,

    /// Namespace for conversation turns.
    #[serde(default = "default_ns_chat")]
    pub chat_namespace: String,

    /// Namespace for synthesized insights.
    #[serde(default = "default_ns_insight")]
    pub insight_namespace: String,

    /// Recall result count per call.
    #[serde(default = "default_recall_limit")]
    pub recall_limit: usize,

    /// Minimum confidence (0.0-1.0) for a recall hit to be injected.
    #[serde(default = "default_min_confidence")]
    pub min_confidence: f64,

    #[serde(default)]
    pub embedding: EmbeddingSettings,

    /// Hybrid recall weights (should sum to ~1.0).
    #[serde(default = "default_fts_weight")]
    pub fts_weight: f64,
    #[serde(default = "default_embedding_weight")]
    pub embedding_weight: f64,
    #[serde(default = "default_actr_weight")]
    pub actr_weight: f64,

    /// Optional preset: chatbot | task_agent | personal_assistant | researcher.
    #[serde(default)]
    pub preset: Option<String>,
}

fn default_db() -> String { "agent.db".to_string() }
fn default_ns_chat() -> String { NS_CHAT.to_string() }
fn default_ns_insight() -> String { NS_INSIGHT.to_string() }
fn default_recall_limit() -> usize { 5 }
fn default_min_confidence() -> f64 { 0.0 }
fn default_fts_weight() -> f64 { 0.15 }
fn default_embedding_weight() -> f64 { 0.60 }
fn default_actr_weight() -> f64 { 0.25 }

impl Default for MemorySettings {
    fn default() -> Self {
        Self {
            db: default_db(),
            chat_namespace: default_ns_chat(),
            insight_namespace: default_ns_insight(),
            recall_limit: default_recall_limit(),
            min_confidence: default_min_confidence(),
            embedding: EmbeddingSettings::default(),
            fts_weight: default_fts_weight(),
            embedding_weight: default_embedding_weight(),
            actr_weight: default_actr_weight(),
            preset: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingSettings {
    /// "ollama" | "openai"
    #[serde(default = "default_provider")]
    pub provider: String,
    #[serde(default = "default_model")]
    pub model: String,
    #[serde(default = "default_host")]
    pub host: String,
    #[serde(default = "default_dimensions")]
    pub dimensions: usize,
    #[serde(default)]
    pub api_key: Option<String>,
}

fn default_provider() -> String { "ollama".to_string() }
fn default_model() -> String { "mxbai-embed-large:latest".to_string() }
fn default_host() -> String { "http://localhost:11434".to_string() }
fn default_dimensions() -> usize { 1024 }

impl Default for EmbeddingSettings {
    fn default() -> Self {
        Self {
            provider: default_provider(),
            model: default_model(),
            host: default_host(),
            dimensions: default_dimensions(),
            api_key: None,
        }
    }
}

impl MemorySettings {
    /// Build the engramai config this router wants.
    pub fn to_engram_config(&self) -> MemoryConfig {
        let base = match self.preset.as_deref() {
            Some("chatbot") => MemoryConfig::chatbot(),
            Some("task_agent") => MemoryConfig::task_agent(),
            Some("personal_assistant") => MemoryConfig::personal_assistant(),
            Some("researcher") => MemoryConfig::researcher(),
            _ => MemoryConfig::default(),
        };

        MemoryConfig {
            fts_weight: self.fts_weight,
            embedding_weight: self.embedding_weight,
            actr_weight: self.actr_weight,
            embedding: EmbeddingConfig {
                provider: self.embedding.provider.clone(),
                model: self.embedding.model.clone(),
                host: self.embedding.host.clone(),
                dimensions: self.embedding.dimensions,
                api_key: self.embedding.api_key.clone(),
                ..Default::default()
            },
            ..base
        }
    }
}

/// A memory hit returned to the router.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryHit {
    pub id: String,
    pub content: String,
    /// Importance in the router's 1..10 scale (converted from engramai's 0..1).
    pub importance: u8,
    pub confidence: f64,
    pub confidence_label: String,
    pub created_at: i64,
    pub memory_type: String,
}

/// A conversation turn as stored in memory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Turn {
    pub role: String,
    pub content: String,
    pub created_at: i64,
}

/// The agent's memory: one engramai store per agent.
pub struct AgentMemory {
    mem: Arc<Mutex<Memory>>,
    settings: MemorySettings,
}

impl AgentMemory {
    /// Open (or create) the memory store for an agent.
    pub async fn open(
        data_dir: &Path,
        settings: MemorySettings,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let path: PathBuf = data_dir.join(&settings.db);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let cfg = settings.to_engram_config();
        let path_str = path.to_string_lossy().to_string();

        // engramai's error type is not Send+Sync, so it is stringified at the
        // thread boundary.
        let mem = tokio::task::spawn_blocking(move || -> Result<Memory, String> {
            Memory::new(&path_str, Some(cfg)).map_err(|e| format!("memory open failed: {e}"))
        })
        .await
        .map_err(|e| format!("memory open task failed: {e}"))??;

        tracing::info!(
            "memory opened: {} (embedding available: {})",
            path.display(),
            mem.has_embedding_support()
        );

        Ok(Self {
            mem: Arc::new(Mutex::new(mem)),
            settings,
        })
    }

    pub fn settings(&self) -> &MemorySettings {
        &self.settings
    }

    /// Store a conversation turn in the chat namespace.
    pub async fn write_turn(
        &self,
        role: &str,
        content: &str,
        importance: u8,
    ) -> Result<String, Box<dyn std::error::Error + Send + Sync>> {
        let text = format!("{role}: {content}");
        self.write(&text, MemoryType::Episodic, importance, Some(NS_CHAT), None)
            .await
    }

    /// Store a synthesized memory (an insight the router decided to persist).
    pub async fn write_insight(
        &self,
        content: &str,
        importance: u8,
        emotion: i8,
    ) -> Result<String, Box<dyn std::error::Error + Send + Sync>> {
        let metadata = serde_json::json!({
            "emotional_valence": emotion,
            "written_by": "router",
        });
        self.write(content, MemoryType::Opinion, importance, Some(NS_INSIGHT), Some(metadata))
            .await
    }

    /// Generic write.
    ///
    /// NOTE: `Memory::add_to_namespace` is deprecated in engramai 0.2.3 in
    /// favour of `store_raw` / `store_enriched`, but those are not exposed on
    /// `Memory` (only on `Storage`) in this version. This is the single call
    /// site to update when the crate reaches 0.4 — the rest of the router only
    /// sees `write` / `write_turn` / `write_insight`.
    #[allow(deprecated)]
    pub async fn write(
        &self,
        content: &str,
        memory_type: MemoryType,
        importance: u8,
        namespace: Option<&str>,
        metadata: Option<serde_json::Value>,
    ) -> Result<String, Box<dyn std::error::Error + Send + Sync>> {
        // engramai importance is 0.0..1.0; the router speaks 1..10.
        let scaled = (importance.clamp(1, 10) as f64 / 10.0).clamp(0.0, 1.0);
        let content = content.to_string();
        let ns = namespace.unwrap_or(NS_CHAT).to_string();
        let mem = self.mem.clone();

        let id = tokio::task::spawn_blocking(move || -> Result<String, String> {
            let mut guard = mem.lock().map_err(|e| format!("memory lock poisoned: {e}"))?;
            guard
                .add_to_namespace(&content, memory_type, Some(scaled), None, metadata, Some(&ns))
                .map_err(|e| format!("memory write failed: {e}"))
        })
        .await
        .map_err(|e| format!("memory write task failed: {e}"))??;

        Ok(id)
    }

    /// Hybrid recall (FTS + embeddings + ACT-R) against a namespace.
    ///
    /// `Some("*")` searches every namespace — engramai special-cases the
    /// wildcard in its storage layer, so the transcript (`chat_msg`) and the
    /// synthesized insights (`insight`) are searched in one pass.
    pub async fn recall(
        &self,
        query: &str,
        limit: usize,
        namespace: Option<&str>,
    ) -> Result<Vec<MemoryHit>, Box<dyn std::error::Error + Send + Sync>> {
        let query = query.to_string();
        let ns = namespace.unwrap_or(NS_CHAT).to_string();
        let min_conf = self.settings.min_confidence;
        let mem = self.mem.clone();

        let results = tokio::task::spawn_blocking(move || -> Result<Vec<MemoryHit>, String> {
            let mut guard = mem.lock().map_err(|e| format!("memory lock poisoned: {e}"))?;
            guard
                .recall_from_namespace(&query, limit, None, Some(min_conf), Some(&ns))
                .map(|rs| rs.into_iter().map(from_recall).collect())
                .map_err(|e| format!("memory recall failed: {e}"))
        })
        .await
        .map_err(|e| format!("memory recall task failed: {e}"))??;

        Ok(results)
    }

    /// Most recent memories, newest first.
    ///
    /// `namespace = None` means the chat namespace (consistent with [`recall`]);
    /// pass `Some("*")` to list across every namespace.
    ///
    /// Gotcha: engramai treats `None` internally as the literal namespace
    /// `"default"`, and only `"*"` means "all". Never pass `None` straight
    /// through, or recent listings silently come back empty.
    pub async fn recent(
        &self,
        limit: usize,
        namespace: Option<&str>,
    ) -> Result<Vec<MemoryHit>, Box<dyn std::error::Error + Send + Sync>> {
        let ns = namespace.unwrap_or(NS_CHAT).to_string();
        let mem = self.mem.clone();

        let records = tokio::task::spawn_blocking(move || -> Result<Vec<MemoryHit>, String> {
            let guard = mem.lock().map_err(|e| format!("memory lock poisoned: {e}"))?;
            guard
                .recall_recent(limit, Some(ns.as_str()))
                .map(|rs| rs.into_iter().map(from_record).collect())
                .map_err(|e| format!("memory recent failed: {e}"))
        })
        .await
        .map_err(|e| format!("memory recent task failed: {e}"))??;

        Ok(records)
    }

    /// Age the store (Ebbinghaus decay, consolidation, layer rebalancing).
    /// Call this on a timer, not per request.
    pub async fn consolidate(&self, days: f64) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let mem = self.mem.clone();
        tokio::task::spawn_blocking(move || -> Result<(), String> {
            let mut guard = mem.lock().map_err(|e| format!("memory lock poisoned: {e}"))?;
            guard
                .consolidate(days)
                .map_err(|e| format!("memory consolidate failed: {e}"))
        })
        .await
        .map_err(|e| format!("memory consolidate task failed: {e}"))??;

        Ok(())
    }

    /// Quick stats snapshot for the dashboard.
    pub async fn stats(&self) -> Result<serde_json::Value, Box<dyn std::error::Error + Send + Sync>> {
        let mem = self.mem.clone();
        let stats = tokio::task::spawn_blocking(move || -> Result<serde_json::Value, String> {
            let guard = mem.lock().map_err(|e| format!("memory lock poisoned: {e}"))?;
            let stats = guard.stats().map_err(|e| format!("memory stats failed: {e}"))?;
            Ok(serde_json::to_value(&stats).unwrap_or(serde_json::Value::Null))
        })
        .await
        .map_err(|e| format!("memory stats task failed: {e}"))??;

        Ok(stats)
    }
}

fn from_recall(r: engramai::RecallResult) -> MemoryHit {
    MemoryHit {
        id: r.record.id.clone(),
        content: r.record.content.clone(),
        importance: importance_to_u8(r.record.importance),
        confidence: r.confidence,
        confidence_label: r.confidence_label,
        created_at: r.record.created_at.timestamp(),
        memory_type: format!("{}", r.record.memory_type),
    }
}

fn from_record(r: MemoryRecord) -> MemoryHit {
    MemoryHit {
        id: r.id.clone(),
        content: r.content.clone(),
        importance: importance_to_u8(r.importance),
        confidence: 1.0,
        confidence_label: "recent".to_string(),
        created_at: r.created_at.timestamp(),
        memory_type: format!("{}", r.memory_type),
    }
}

/// engramai stores importance as 0.0..1.0; the router speaks 1..10.
fn importance_to_u8(v: f64) -> u8 {
    (v * 10.0).round().clamp(1.0, 10.0) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn importance_round_trips_between_scales() {
        assert_eq!(importance_to_u8(0.1), 1);
        assert_eq!(importance_to_u8(0.55), 6);
        assert_eq!(importance_to_u8(1.0), 10);
        assert_eq!(importance_to_u8(0.0), 1);
    }

    #[test]
    fn settings_build_engram_config() {
        let s = MemorySettings::default();
        let c = s.to_engram_config();
        assert!((c.fts_weight - 0.15).abs() < f64::EPSILON);
        assert!((c.embedding_weight - 0.60).abs() < f64::EPSILON);
        assert_eq!(c.embedding.dimensions, 1024);
    }

    #[test]
    fn preset_is_applied() {
        let s = MemorySettings { preset: Some("chatbot".into()), ..Default::default() };
        let c = s.to_engram_config();
        // chatbot preset lowers working-memory decay
        assert!(c.mu1 < MemoryConfig::default().mu1);
    }

    #[tokio::test]
    async fn store_write_and_recall_roundtrip() {
        let dir = PathBuf::from("target")
            .join("test-artifacts")
            .join(uuid::Uuid::new_v4().to_string());
        std::fs::create_dir_all(&dir).unwrap();

        let settings = MemorySettings { db: "t.db".into(), ..Default::default() };
        let memory = AgentMemory::open(&dir, settings).await.unwrap();

        memory
            .write_turn("user", "I like thin crust pizza", 8)
            .await
            .unwrap();

        let recent = memory.recent(10, Some(NS_CHAT)).await.unwrap();
        assert_eq!(recent.len(), 1);
        assert!(recent[0].content.contains("thin crust"));
        assert_eq!(recent[0].importance, 8);

        let hits = memory.recall("what food do I like", 5, Some(NS_CHAT)).await.unwrap();
        assert!(!hits.is_empty(), "expected at least one recall hit");

        drop(memory);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
