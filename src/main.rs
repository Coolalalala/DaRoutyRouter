//! DaRoutyRouter entrypoint.

use clap::Parser;
use daroutyrouter::config::AppConfig;
use daroutyrouter::server::run;
use std::path::PathBuf;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

#[derive(Parser, Debug)]
#[command(name = "daroutyrouter", about = "DaRoutyRouter — OpenAI-compatible agent router")]
struct Args {
    #[arg(long, default_value = "config.toml")]
    config: String,

    #[arg(long, default_value = "data")]
    data_dir: String,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    tracing_subscriber::registry()
        .with(tracing_subscriber::EnvFilter::new(
            std::env::var("RUST_LOG").unwrap_or_else(|_| "info".into()),
        ))
        .with(tracing_subscriber::fmt::layer())
        .init();

    let args = Args::parse();

    let app_config = AppConfig::load().unwrap_or_else(|e| {
        tracing::warn!("Failed to load config {}: {}", args.config, e);
        AppConfig::default()
    });

    let data_dir = PathBuf::from(&args.data_dir);
    std::fs::create_dir_all(&data_dir)?;

    run(app_config, data_dir).await?;
    Ok(())
}
