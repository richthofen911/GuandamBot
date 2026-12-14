use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::decomposer::{decompose_hand, HandPlan};
use guandan_core::{
    bomb_tier, card_label, card_power, generate_plays, is_bomb, partner_of, rank_label, team_of,
    valid_return_cards, valid_tribute_cards, AIDecision, CardId, ComboType, Phase, Play,
    PlayerView, Suit, BIG_JOKER, LEVEL_POWER, SMALL_JOKER,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CandidateEval {
    pub label: String,
    pub score: f32,
    pub turns_after: u8,
    pub bombs_after: u8,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ThinkingReport {
    pub phase: String,
    pub hand_plan: HandPlan,
    pub top_candidates: Vec<CandidateEval>,
    pub summary: String,
    pub elapsed_us: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DecideResponse {
    pub decision: Option<AIDecision>,
    pub thinking: Option<ThinkingReport>,
}

pub fn combo_name_cn(ct: ComboType, key: u8, size: u8, suit: Option<Suit>) -> String {
    let k = if key == LEVEL_POWER {
        "级牌".to_string()
    } else if key == SMALL_JOKER {
        "小王".to_string()
    } else if key == BIG_JOKER {
        "大王".to_string()
    } else {
        rank_label(key).to_string()
    };
    match ct {
        ComboType::Single => format!("单张{}", k),
        ComboType::Pair => format!("对{}", k),
        ComboType::Triple => format!("三张{}", k),
        ComboType::FullHouse => format!("三带二({})", k),
        ComboType::Straight => format!("顺子(到{})", k),
        ComboType::Tube => format!("三连对(到{})", k),
        ComboType::Plate => format!("钢板(到{})", k),
        ComboType::Bomb => format!("{}炸({})", size, k),
        ComboType::StraightFlush => format!(
            "同花顺({}到{})",
            suit.map(|s| s.label()).unwrap_or(""),
            k
        ),
        ComboType::JokerBomb => "天王炸".to_string(),
    }
}

fn remove_cards(hand: &[CardId], to_remove: &[CardId]) -> Vec<CardId> {
    let mut rem = hand.to_vec();
    for &c in to_remove {
        if let Some(pos) = rem.iter().position(|&x| x == c) {
            rem.swap_remove(pos);
        }
    }
    rem
}

pub fn decide_fast(view: &PlayerView) -> DecideResponse {
    let start = Instant::now();
    if view.my_duty.is_none() {
        return DecideResponse {
            decision: None,
            thinking: None,
        };
    }

    match view.phase {
        Phase::Tribute => decide_tribute(view, start),
        Phase::Return => decide_return(view, start),
        Phase::Playing => decide_play(view, start),
        _ => DecideResponse {
            decision: None,
            thinking: None,
        },
    }
}

fn decide_tribute(view: &PlayerView, start: Instant) -> DecideResponse {
    let valid = valid_tribute_cards(&view.my_hand, view.level);
    if valid.is_empty() {
        return DecideResponse {
            decision: None,
            thinking: None,
        };
    }
    let before = decompose_hand(&view.my_hand, view.level);
    let mut best_card = valid[0];
    let mut best_score = f32::NEG_INFINITY;
    let mut evals = Vec::new();

    for &c in &valid {
        let rem = remove_cards(&view.my_hand, &[c]);
        let after = decompose_hand(&rem, view.level);
        if after.score > best_score {
            best_score = after.score;
            best_card = c;
        }
        evals.push(CandidateEval {
            label: format!("进贡 {}", card_label(c)),
            score: after.score,
            turns_after: after.turns,
            bombs_after: after.bomb_count,
            reason: format!("进贡后剩 {} 手 / {} 炸", after.turns, after.bomb_count),
        });
    }
    evals.sort_by(|a, b| b.score.total_cmp(&a.score));
    evals.truncate(5);

    DecideResponse {
        decision: Some(AIDecision::Tribute { card: best_card }),
        thinking: Some(ThinkingReport {
            phase: "tribute".to_string(),
            hand_plan: before,
            top_candidates: evals,
            summary: format!("选择进贡 {}，最大程度保留原牌型结构", card_label(best_card)),
            elapsed_us: start.elapsed().as_micros() as u64,
        }),
    }
}

fn decide_return(view: &PlayerView, start: Instant) -> DecideResponse {
    let valid = valid_return_cards(&view.my_hand, view.level, &view.config);
    if valid.is_empty() {
        return DecideResponse {
            decision: None,
            thinking: None,
        };
    }
    let before = decompose_hand(&view.my_hand, view.level);
    let mut best_card = valid[0];
    let mut best_score = f32::NEG_INFINITY;
    let mut evals = Vec::new();

    for &c in &valid {
        let rem = remove_cards(&view.my_hand, &[c]);
        let after = decompose_hand(&rem, view.level);
        // Slightly prefer returning smaller cards (2/3/4) so we don't help opponent build mid straights (5..10)
        let p = card_power(c, view.level) as f32;
        let give_penalty = if (5.0..=10.0).contains(&p) {
            0.25
        } else {
            p * 0.02
        };
        let score = after.score - give_penalty;
        if score > best_score {
            best_score = score;
            best_card = c;
        }
        evals.push(CandidateEval {
            label: format!("还贡 {}", card_label(c)),
            score,
            turns_after: after.turns,
            bombs_after: after.bomb_count,
            reason: format!("还贡后剩 {} 手 / {} 炸", after.turns, after.bomb_count),
        });
    }
    evals.sort_by(|a, b| b.score.total_cmp(&a.score));
    evals.truncate(5);

    DecideResponse {
        decision: Some(AIDecision::ReturnTribute { card: best_card }),
        thinking: Some(ThinkingReport {
            phase: "return".to_string(),
            hand_plan: before,
            top_candidates: evals,
            summary: format!("选择还贡 {}，清理散牌且尽量少送对手中张", card_label(best_card)),
            elapsed_us: start.elapsed().as_micros() as u64,
        }),
    }
}

fn decide_play(view: &PlayerView, start: Instant) -> DecideResponse {
    let to_beat = view
        .trick
        .as_ref()
        .and_then(|t| t.last_play.as_ref())
        .map(|lp| &lp.play.combo);
    let last_seat = view
        .trick
        .as_ref()
        .and_then(|t| t.last_play.as_ref())
        .map(|lp| lp.seat);

    let before = decompose_hand(&view.my_hand, view.level);
    let plays = generate_plays(&view.my_hand, view.level, &view.config, to_beat);

    if plays.is_empty() {
        return DecideResponse {
            decision: Some(AIDecision::Pass),
            thinking: Some(ThinkingReport {
                phase: "playing".to_string(),
                hand_plan: before,
                top_candidates: vec![CandidateEval {
                    label: "不要 (Pass)".to_string(),
                    score: 0.0,
                    turns_after: 0,
                    bombs_after: 0,
                    reason: "无牌可管".to_string(),
                }],
                summary: "当前没有可压过的合法牌型，选择过牌。".to_string(),
                elapsed_us: start.elapsed().as_micros() as u64,
            }),
        };
    }

    let my_team = team_of(view.seat);
    let partner = partner_of(view.seat);
    let partner_cards = view.hand_counts[partner as usize];
    let opp1 = (view.seat + 1) % 4;
    let opp2 = (view.seat + 3) % 4;
    let min_opp_cards = [view.hand_counts[opp1 as usize], view.hand_counts[opp2 as usize]]
        .into_iter()
        .filter(|&n| n > 0)
        .min()
        .unwrap_or(27);

    let partner_leads = last_seat.map(|s| team_of(s) == my_team).unwrap_or(false);
    let urgent_block = !partner_leads && min_opp_cards <= 5;
    let partner_near_win = partner_cards > 0 && partner_cards <= 4;

    let mut scored: Vec<(AIDecision, CandidateEval)> = Vec::with_capacity(plays.len() + 1);

    // Evaluate Pass option when following
    if to_beat.is_some() {
        let mut pass_score = 0.0f32;
        let reason = if partner_leads {
            pass_score += 2.6;
            "队友领牌，默认顺过保留实力".to_string()
        } else if urgent_block {
            pass_score -= 3.5 + (6 - min_opp_cards) as f32 * 0.8;
            format!("对手仅剩 {} 张，过牌风险极高", min_opp_cards)
        } else {
            pass_score += 0.35;
            "保留手牌结构与大牌控手".to_string()
        };
        scored.push((
            AIDecision::Pass,
            CandidateEval {
                label: "不要 (Pass)".to_string(),
                score: pass_score,
                turns_after: before.turns,
                bombs_after: before.bomb_count,
                reason,
            },
        ));
    }

    // Evaluate all legal plays
    for play in plays {
        let rem = remove_cards(&view.my_hand, &play.cards);
        let after = decompose_hand(&rem, view.level);
        let (score, reason) = score_play(
            &play,
            &before,
            &after,
            rem.len(),
            to_beat.is_some(),
            partner_leads,
            urgent_block,
            partner_near_win,
            partner_cards,
        );
        let label = combo_name_cn(
            play.combo.combo_type,
            play.combo.key,
            play.combo.size,
            play.combo.suit,
        );
        scored.push((
            AIDecision::Play { play },
            CandidateEval {
                label,
                score,
                turns_after: after.turns,
                bombs_after: after.bomb_count,
                reason,
            },
        ));
    }

    scored.sort_by(|a, b| b.1.score.total_cmp(&a.1.score));
    let best_decision = scored[0].0.clone();
    let best_eval = scored[0].1.clone();
    let top_candidates: Vec<CandidateEval> = scored.into_iter().take(5).map(|(_, e)| e).collect();

    let summary = format!(
        "当前最优拆牌 {} 手（{} 炸）；推荐：{}（{}）",
        before.turns, before.bomb_count, best_eval.label, best_eval.reason
    );

    DecideResponse {
        decision: Some(best_decision),
        thinking: Some(ThinkingReport {
            phase: "playing".to_string(),
            hand_plan: before,
            top_candidates,
            summary,
            elapsed_us: start.elapsed().as_micros() as u64,
        }),
    }
}

#[allow(clippy::too_many_arguments)]
fn score_play(
    play: &Play,
    before: &HandPlan,
    after: &HandPlan,
    rem_cards: usize,
    is_follow: bool,
    partner_leads: bool,
    urgent_block: bool,
    partner_near_win: bool,
    partner_cards: usize,
) -> (f32, String) {
    // Immediate win!
    if rem_cards == 0 {
        return (1000.0, "一手走完！".to_string());
    }

    // Structural delta: how much did our hand improve after playing this?
    let mut score = after.score - before.score;
    let bomb_t = bomb_tier(&play.combo);
    let is_b = is_bomb(&play.combo);
    let mut notes: Vec<&'static str> = Vec::new();

    if !is_follow {
        // Leading: prefer shedding multi-card weak combos (straight/tube/plate/fullHouse) and low singles/pairs
        if !is_b {
            let size_bonus = match play.combo.combo_type {
                ComboType::Plate | ComboType::Tube => 1.35,
                ComboType::Straight | ComboType::FullHouse => 1.15,
                ComboType::Triple => 0.7,
                ComboType::Pair => 0.4,
                ComboType::Single => 0.15,
                _ => 0.0,
            };
            score += size_bonus;
            // Prefer leading smaller cards first unless we are about to finish (<= 2 turns left)
            if after.turns > 2 {
                if play.combo.key >= LEVEL_POWER {
                    score -= 1.2;
                    notes.push("首出保留大牌");
                } else if play.combo.key <= 9 {
                    score += 0.45;
                    notes.push("先走小牌");
                }
            } else {
                // Close to finishing: lead high control card to keep tempo!
                if play.combo.key >= 14 {
                    score += 0.9;
                    notes.push("临近冲刺控牌");
                }
            }
            // Feeding partner if partner has 1 or 2 cards left
            if partner_near_win && after.turns >= 3 {
                if partner_cards == 1 && play.combo.combo_type == ComboType::Single && play.combo.key <= 10 {
                    score += 1.6;
                    notes.push("喂队友单张走人");
                } else if partner_cards == 2 && play.combo.combo_type == ComboType::Pair && play.combo.key <= 10 {
                    score += 1.6;
                    notes.push("喂队友对子走人");
                }
            }
        } else {
            // Leading a bomb is only good when we can finish immediately after (1 turn left)
            if after.turns == 1 {
                score += 4.0;
                notes.push("炸弹控场下轮必走");
            } else {
                score -= 3.5;
                notes.push("首出不宜轻交炸弹");
            }
        }
    } else {
        // Following
        if partner_leads {
            // Don't overtake partner unless we are 1 turn away from finishing
            if after.turns <= 1 {
                score += 3.0;
                notes.push("接管冲刺");
            } else {
                score -= 2.5;
                notes.push("避免压队友");
            }
        } else if is_b {
            // Bombing opponent
            if after.turns <= 1 {
                score += 5.5;
                notes.push("炸完即走");
            } else if urgent_block {
                score += 3.2 - (bomb_t as f32) * 0.25;
                notes.push("对手告急，果断炸断");
            } else if after.turns <= 2 && after.control_score >= 1.0 {
                score += 1.2;
                notes.push("抢牌权冲刺");
            } else {
                score -= 1.8 + (bomb_t as f32) * 0.35;
                notes.push("中盘留炸");
            }
        } else {
            // Normal follow against opponent: reward taking control if opponent is dangerous
            if urgent_block {
                score += 2.2;
                notes.push("顶住对手");
            } else {
                score += 0.6;
            }
        }
    }

    // Wildcard conservation penalty in early/mid game
    if !play.wild_assignments.is_empty() && after.turns >= 3 && !urgent_block {
        score -= (play.wild_assignments.len() as f32) * 0.75;
        notes.push("消耗逢人配");
    }

    let reason = if notes.is_empty() {
        format!("出牌后剩 {} 手 / {} 炸", after.turns, after.bomb_count)
    } else {
        format!(
            "{}（余 {} 手 / {} 炸）",
            notes.join("，"),
            after.turns,
            after.bomb_count
        )
    };
    (score, reason)
}
