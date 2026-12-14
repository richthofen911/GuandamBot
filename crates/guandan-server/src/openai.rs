use axum::{http::StatusCode, Json};
use guandan_ai::decide_with_search;
use guandan_core::{AIDecision, Combo, PlayerView, WildAssignment};
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Deserialize)]
pub struct Request { messages: Vec<Message> }
#[derive(Deserialize)]
struct Message { role: String, content: String }
#[derive(Deserialize)]
struct Input { view: PlayerView, choices: Vec<Choice> }
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Choice {
    index: usize,
    action: String,
    card_id: Option<u8>,
    combo_data: Option<Combo>,
    #[serde(default)] card_ids: Vec<u8>,
    #[serde(default)] wild_assignments: Vec<WildAssignment>,
}

fn matches(decision: &AIDecision, choice: &Choice) -> bool {
    match decision {
        AIDecision::Pass => choice.action == "不要",
        AIDecision::Tribute { card } => choice.action == "进贡" && choice.card_id == Some(*card),
        AIDecision::ReturnTribute { card } => choice.action == "还贡" && choice.card_id == Some(*card),
        AIDecision::Play { play } => {
            let Some(combo) = choice.combo_data else { return false };
            if choice.action != "出牌" || play.combo.combo_type != combo.combo_type || play.combo.key != combo.key || play.combo.suit != combo.suit { return false; }
            let mut cards = play.cards.clone();
            let mut other_cards = choice.card_ids.clone();
            cards.sort_unstable(); other_cards.sort_unstable();
            let mut wild: Vec<_> = play.wild_assignments.iter().map(|w| (w.card_id, w.rank, w.suit)).collect();
            let mut other_wild: Vec<_> = choice.wild_assignments.iter().map(|w| (w.card_id, w.rank, w.suit)).collect();
            wild.sort_unstable(); other_wild.sort_unstable();
            cards == other_cards && wild == other_wild
        }
    }
}

fn error(status: StatusCode, message: &str) -> (StatusCode, Json<Value>) {
    (status, Json(json!({"error": message})))
}

pub async fn chat(Json(request): Json<Request>) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let content = request.messages.iter().rev().find(|m| m.role == "user")
        .ok_or_else(|| error(StatusCode::BAD_REQUEST, "Missing user message"))?;
    let input: Input = serde_json::from_str(&content.content)
        .map_err(|_| error(StatusCode::BAD_REQUEST, "Expected player view and choices"))?;
    let budget = std::env::var("GUANDAM_BUDGET_MS").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(18_000);
    let result = tokio::task::spawn_blocking(move || {
        let result = decide_with_search(&input.view, budget);
        result.decision.and_then(|decision| input.choices.iter().find(|choice| matches(&decision, choice)).map(|choice| choice.index))
    }).await.map_err(|_| error(StatusCode::INTERNAL_SERVER_ERROR, "Search failed"))?;
    let index = result.ok_or_else(|| error(StatusCode::UNPROCESSABLE_ENTITY, "Decision not among legal choices"))?;
    Ok(Json(json!({"choices":[{"message":{"role":"assistant","content":json!({"choice":index}).to_string()}}]})))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matches_actions_and_wild_assignments() {
        let decision: AIDecision = serde_json::from_value(json!({"type":"play","play":{"cards":[40,41,17,5,67],"combo":{"type":"straight","key":7,"size":5},"wildAssignments":[{"cardId":67,"rank":5,"suit":"H"}]}})).unwrap();
        let choice: Choice = serde_json::from_value(json!({"index":1,"action":"出牌","cardIds":[67,5,17,41,40],"comboData":{"type":"straight","key":7,"size":5},"wildAssignments":[{"cardId":67,"rank":5,"suit":"H"}]})).unwrap();
        assert!(matches(&decision, &choice));
        let mut wrong = choice;
        wrong.wild_assignments[0].rank = 6;
        assert!(!matches(&decision, &wrong));
        let pass: Choice = serde_json::from_value(json!({"index":0,"action":"不要"})).unwrap();
        assert!(matches(&AIDecision::Pass, &pass));
        let tribute: Choice = serde_json::from_value(json!({"index":0,"action":"进贡","cardId":106})).unwrap();
        assert!(matches(&AIDecision::Tribute { card:106 }, &tribute));
        assert!(!matches(&AIDecision::ReturnTribute { card:106 }, &tribute));
    }
}
