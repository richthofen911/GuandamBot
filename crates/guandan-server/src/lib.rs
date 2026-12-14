use axum::{routing::{get, post}, Json, Router};
use guandan_ai::{decide_with_search, get_neural_models_summary, SearchDecideResponse};
use guandan_core::PlayerView;
use serde::{Deserialize, Serialize};

mod openai;

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum DecideRequest {
    Wrapped { view: PlayerView, #[serde(rename = "budgetMs", default)] budget_ms: Option<u64> },
    Direct(PlayerView),
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct HealthResponse {
    status: &'static str, engine: &'static str, version: &'static str, phase: u8,
    threads: usize, belief_net_loaded: bool, value_net_loaded: bool, policy_net_loaded: bool,
}
async fn health() -> Json<HealthResponse> {
    let (belief, value, policy) = get_neural_models_summary();
    Json(HealthResponse { status: "ok", engine: "guandam-bot", version: env!("CARGO_PKG_VERSION"),
        phase: if policy { 4 } else if belief || value { 3 } else { 2 },
        threads: rayon::current_num_threads(), belief_net_loaded: belief, value_net_loaded: value, policy_net_loaded: policy })
}
async fn decide(Json(req): Json<DecideRequest>) -> Json<SearchDecideResponse> {
    let (view, budget) = match req { DecideRequest::Wrapped { view, budget_ms } => (view, budget_ms.unwrap_or(3000)), DecideRequest::Direct(view) => (view, 3000) };
    Json(tokio::task::spawn_blocking(move || decide_with_search(&view, budget)).await.unwrap_or(SearchDecideResponse { decision: None, thinking: None, search: None }))
}
pub fn app() -> Router {
    Router::new().route("/health", get(health)).route("/decide", post(decide))
        .route("/v1/chat/completions", post(openai::chat))
        .layer(axum::extract::DefaultBodyLimit::max(4_000_000))
}
pub async fn serve(listener: tokio::net::TcpListener, shutdown: tokio::sync::oneshot::Receiver<()>) -> std::io::Result<()> {
    axum::serve(listener, app()).with_graceful_shutdown(async { let _ = shutdown.await; }).await
}
