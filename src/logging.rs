//! Logging layer.
//!
//! Logs every agent call so the backend can be inspected (like OpenRouter's
//! dashboard). Logs are appended as JSONL for easy tailing/querying.

use crate::provider::ChatResponse;
use crate::router::RouteRequest;
use serde::{Deserialize, Serialize};
use std::fs::{OpenOptions, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::Mutex;

/// A single logged call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogEntry {
    pub id: String,
    pub agent_id: String,
    pub created_at: i64,
    pub request_model: Option<String>,
    pub request_user: Option<String>,
    pub importance: u8,
    pub smartness: u8,
    pub provider: String,
    pub prompt_tokens: Option<u32>,
    pub completion_tokens: Option<u32>,
    pub response_snippet: String,
    #[serde(default)]
    pub fallback_used: bool,
    #[serde(default)]
    pub decision_source: String,
    #[serde(default)]
    pub memories_injected: usize,
    #[serde(default)]
    pub latency_ms: u128,
}

pub struct CallLogger {
    path: PathBuf,
    writer: Mutex<Option<BufWriter<File>>>,
}

impl CallLogger {
    pub fn new(dir: PathBuf) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("calls.jsonl");
        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        Ok(Self {
            path,
            writer: Mutex::new(Some(BufWriter::new(file))),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn log_call(
        &self,
        agent_id: &str,
        req: &RouteRequest,
        resp: &ChatResponse,
        provider: &str,
        importance: u8,
        smartness: u8,
        fallback_used: bool,
        decision_source: &str,
        memories_injected: usize,
        latency_ms: u128,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let entry = LogEntry {
            id: uuid::Uuid::new_v4().to_string(),
            agent_id: agent_id.to_string(),
            created_at: chrono::Utc::now().timestamp(),
            request_model: req.model.clone(),
            request_user: req.user.clone(),
            importance,
            smartness,
            provider: provider.to_string(),
            prompt_tokens: resp.usage.as_ref().map(|u| u.prompt_tokens),
            completion_tokens: resp.usage.as_ref().map(|u| u.completion_tokens),
            response_snippet: resp
                .choices
                .first()
                .map(|c| c.message.content.chars().take(200).collect())
                .unwrap_or_default(),
            fallback_used,
            decision_source: decision_source.to_string(),
            memories_injected,
            latency_ms,
        };
        let line = serde_json::to_string(&entry)?;
        let mut w = self.writer.lock().unwrap();
        if let Some(writer) = w.as_mut() {
            writer.write_all(line.as_bytes())?;
            writer.write_all(b"\n")?;
            writer.flush()?;
        }
        Ok(())
    }

    /// Read recent log entries (for the dashboard GUI).
    pub fn recent(&self, limit: usize) -> Result<Vec<LogEntry>, Box<dyn std::error::Error + Send + Sync>> {
        if !self.path.exists() {
            return Ok(Vec::new());
        }
        let contents = std::fs::read_to_string(&self.path)?;
        let mut entries: Vec<LogEntry> =
            contents.lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
        entries.reverse(); // newest first
        entries.truncate(limit);
        Ok(entries)
    }

    /// Path of the JSONL log file.
    pub fn path(&self) -> &PathBuf {
        &self.path
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_entry_serializes() {
        let entry = LogEntry {
            id: "abc".into(),
            agent_id: "agent".into(),
            created_at: 1000,
            request_model: Some("gpt-4".into()),
            request_user: None,
            importance: 5,
            smartness: 6,
            provider: "openai".into(),
            prompt_tokens: Some(10),
            completion_tokens: Some(20),
            response_snippet: "hello".into(),
            fallback_used: false,
            decision_source: "heuristic".into(),
            memories_injected: 3,
            latency_ms: 120,
        };
        let json = serde_json::to_string(&entry).unwrap();
        assert!(json.contains("agent"));
        assert!(json.contains("heuristic"));
    }
}
