//! HTTP server: OpenAI-compatible entrypoint + management/dashboard API.
//!
//! Endpoints
//! ---------
//! POST /v1/chat/completions   OpenAI-compatible chat (the main entrypoint)
//! GET  /v1/models             OpenAI-compatible model list (model profiles)
//! GET  /api/agents            List agent configs
//! GET  /api/agents/:id        Read one agent config
//! PUT  /api/agents/:id        Write one agent config
//! GET  /api/logs?limit=50     Recent call logs (dashboard)
//! GET  /api/health            Liveness
//! GET  /                      Dashboard UI

use crate::config::AppConfig;
use crate::router::{RouteRequest, Router as AgentRouter};
use axum::{
    extract::{Path, Query, State},
    http::StatusCode,
    response::{Html, IntoResponse, Json},
    routing::{get, post},
    Router as AxumRouter,
};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

pub struct AppState {
    pub router: Arc<AgentRouter>,
}

/// Run the HTTP server.
pub async fn run(app_config: AppConfig, data_dir: PathBuf) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let router = Arc::new(AgentRouter::new(app_config.clone(), data_dir.clone()).await?);
    let state = Arc::new(AppState { router });

    let app = AxumRouter::new()
        // OpenAI-compatible surface
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/models", get(list_models))
        // Management surface (dashboard)
        .route("/api/agents", get(list_agents))
        .route("/api/agents/:id", get(get_agent).put(put_agent))
        .route("/api/agents/:id/memory", get(agent_memory))
        .route("/api/agents/:id/memory/search", get(agent_memory_search))
        .route("/api/logs", get(list_logs))
        .route("/api/config", get(get_global_config))
        .route("/api/health", get(health))
        // Dashboard
        .route("/", get(dashboard))
        .with_state(state)
        .layer(tower_http::cors::CorsLayer::permissive())
        .layer(tower_http::trace::TraceLayer::new_for_http());

    let addr = format!("{}:{}", app_config.server_host, app_config.server_port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    tracing::info!("DaRoutyRouter listening on http://{addr}");
    tracing::info!("Dashboard: http://{addr}/");
    axum::serve(listener, app).await?;
    Ok(())
}

// ---------------------------------------------------------------------------
// OpenAI-compatible handlers
// ---------------------------------------------------------------------------

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<RouteRequest>,
) -> impl IntoResponse {
    match state.router.route(req).await {
        Ok(resp) => Json(resp).into_response(),
        Err(e) => {
            tracing::error!("route error: {e:?}");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({
                    "error": {
                        "message": e.to_string(),
                        "type": "router_error",
                        "code": "provider_failure"
                    }
                })),
            )
                .into_response()
        }
    }
}

async fn list_models(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let data: Vec<serde_json::Value> = state
        .router
        .app_config
        .model_profiles
        .iter()
        .map(|(name, profile)| {
            serde_json::json!({
                "id": name,
                "object": "model",
                "owned_by": profile.agent,
                "metadata": { "smartness": profile.smartness_override }
            })
        })
        .collect();
    Json(serde_json::json!({ "object": "list", "data": data }))
}

// ---------------------------------------------------------------------------
// Management handlers
// ---------------------------------------------------------------------------

async fn list_agents(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let dir = state.router.data_dir.join("config");
    let mut agents = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("toml") {
                if let Some(id) = path.file_stem().and_then(|s| s.to_str()) {
                    agents.push(id.to_string());
                }
            }
        }
    }
    Json(serde_json::json!({ "agents": agents }))
}

async fn get_agent(State(_state): State<Arc<AppState>>, Path(id): Path<String>) -> impl IntoResponse {
    let path = PathBuf::from("data").join("config").join(format!("{id}.toml"));
    match std::fs::read_to_string(&path) {
        Ok(text) => Json(serde_json::json!({ "id": id, "toml": text })).into_response(),
        Err(e) => (StatusCode::NOT_FOUND, format!("agent {id} not found: {e}")).into_response(),
    }
}

async fn put_agent(
    State(_state): State<Arc<AppState>>,
    Path(id): Path<String>,
    body: String,
) -> impl IntoResponse {
    // Validate the TOML before writing.
    if toml::from_str::<crate::config::AgentConfig>(&body).is_err() {
        return (StatusCode::BAD_REQUEST, "invalid agent config TOML").into_response();
    }
    let dir = PathBuf::from("data").join("config");
    if let Err(e) = std::fs::create_dir_all(&dir) {
        return (StatusCode::INTERNAL_SERVER_ERROR, format!("mkdir: {e}")).into_response();
    }
    match std::fs::write(dir.join(format!("{id}.toml")), body) {
        Ok(()) => Json(serde_json::json!({ "ok": true, "id": id })).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("write: {e}")).into_response(),
    }
}

#[derive(Deserialize)]
struct LogQuery {
    #[serde(default = "default_log_limit")]
    limit: usize,
}

fn default_log_limit() -> usize { 50 }

#[derive(Deserialize)]
struct MemoryQuery {
    #[serde(default = "default_mem_limit")]
    limit: usize,
    #[serde(default)]
    namespace: Option<String>,
    /// When present, run a hybrid recall instead of listing recent memories.
    #[serde(default)]
    q: Option<String>,
}

fn default_mem_limit() -> usize { 20 }

async fn agent_memory(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    Query(q): Query<MemoryQuery>,
) -> impl IntoResponse {
    let stats = match state.router.memory_stats(&id).await {
        Ok(s) => s,
        Err(e) => {
            return (StatusCode::INTERNAL_SERVER_ERROR, format!("memory stats: {e}")).into_response()
        }
    };

    let entries = match &q.q {
        Some(query) if !query.trim().is_empty() => {
            state.router.memory_search(&id, query, q.limit.min(200)).await
        }
        _ => {
            // "*" = across every namespace (chat_msg + insight) for the browser.
            let ns = q.namespace.clone().unwrap_or_else(|| "*".to_string());
            state
                .router
                .memory_recent(&id, q.limit.min(200), Some(&ns))
                .await
        }
    };

    match entries {
        Ok(entries) => Json(serde_json::json!({
            "agent": id,
            "stats": stats,
            "entries": entries,
        }))
        .into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("memory list: {e}")).into_response(),
    }
}

async fn agent_memory_search(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    Query(q): Query<MemoryQuery>,
) -> impl IntoResponse {
    let query = q.q.unwrap_or_default();
    if query.trim().is_empty() {
        return (StatusCode::BAD_REQUEST, "missing `q`").into_response();
    }
    match state.router.memory_search(&id, &query, q.limit.min(200)).await {
        Ok(entries) => Json(serde_json::json!({ "agent": id, "query": query, "entries": entries }))
            .into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("memory search: {e}")).into_response(),
    }
}

async fn list_logs(State(state): State<Arc<AppState>>, Query(q): Query<LogQuery>) -> impl IntoResponse {
    match state.router.logger.recent(q.limit.min(500)) {
        Ok(entries) => Json(serde_json::json!({ "entries": entries })).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("{e}")).into_response(),
    }
}

async fn get_global_config(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    Json(serde_json::to_value(&state.router.app_config).unwrap_or_default())
}

async fn health() -> Json<serde_json::Value> {
    Json(serde_json::json!({ "status": "ok", "service": "daroutyrouter" }))
}

// ---------------------------------------------------------------------------
// Dashboard (single-file UI; swap for a SPA build later)
// ---------------------------------------------------------------------------

async fn dashboard() -> Html<&'static str> {
    Html(include_str!("../ui/index.html"))
}

/// Unused helper kept for future provider hot-reload support.
#[allow(dead_code)]
fn _provider_name_map(cfg: &AppConfig) -> HashMap<String, u8> {
    cfg.model_profiles
        .iter()
        .map(|(k, v)| (k.clone(), v.smartness_override.unwrap_or(5)))
        .collect()
}
