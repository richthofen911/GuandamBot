use guandan_core::{
    bomb_tier, card_rank, generate_plays, is_bomb, is_wild, partner_of, team_of, AIDecision,
    ComboType, GameAction, GameState, Phase, Play, Seat, ACE, BIG_JOKER, LEVEL_POWER, SMALL_JOKER,
};

use crate::decomposer::decompose_hand;

/// Pure-heuristic terminal/truncated state value (zero NN overhead — used inside deep Endgame Alpha-Beta).
pub fn evaluate_state_fast(state: &GameState, root_seat: Seat) -> f32 {
    let my_team = team_of(root_seat);

    if matches!(state.phase, Phase::HandOver | Phase::MatchOver) {
        if let Some(res) = &state.last_result {
            let won = res.win_team == my_team;
            let base = res.upgrade as f32; // 1.0, 2.0, or 3.0
            let a_bonus = if state.level == ACE
                && state.level_team == Some(res.win_team)
                && res.upgrade >= 2
            {
                0.8
            } else {
                0.0
            };
            return if won { base + a_bonus } else { -(base + a_bonus) };
        }
    }

    let mut team_turns = [0.0f32; 2];
    let mut team_bombs = [0.0f32; 2];
    let mut team_ctrl = [0.0f32; 2];
    let mut team_cards = [0.0f32; 2];
    let mut min_turns = [99.0f32; 2];

    for s in 0..4usize {
        let t = team_of(s as Seat) as usize;
        let hand = &state.hands[s];
        if hand.is_empty() {
            min_turns[t] = 0.0;
            continue;
        }
        let plan = decompose_hand(hand, state.level);
        let turns = plan.turns as f32;
        team_turns[t] += turns;
        team_bombs[t] += plan.bomb_score;
        team_ctrl[t] += plan.control_score;
        team_cards[t] += hand.len() as f32;
        if turns < min_turns[t] {
            min_turns[t] = turns;
        }
    }

    let ot = 1 - (my_team as usize);
    let mt = my_team as usize;

    let mut finish_score = 0.0f32;
    if let Some(&first) = state.finish_order.first() {
        finish_score += if team_of(first) == my_team { 1.85 } else { -1.85 };
    }
    if let Some(&second) = state.finish_order.get(1) {
        finish_score += if team_of(second) == my_team { 0.85 } else { -0.85 };
    }

    let race_score = (min_turns[ot] - min_turns[mt]) * 0.22;
    let turns_score = (team_turns[ot] - team_turns[mt]) * 0.14;
    let cards_score = (team_cards[ot] - team_cards[mt]) * 0.025;
    let bomb_diff = (team_bombs[mt] - team_bombs[ot]) * 0.06;
    let ctrl_diff = (team_ctrl[mt] - team_ctrl[ot]) * 0.09;
    let tempo = match state.trick.as_ref().and_then(|tr| tr.last_play.as_ref()) {
        Some(lp) => {
            if team_of(lp.seat) == my_team {
                0.15
            } else {
                -0.15
            }
        }
        None => match state.turn {
            Some(turn_s) if team_of(turn_s) == my_team => 0.18,
            Some(_) => -0.18,
            None => 0.0,
        },
    };

    (finish_score + race_score + turns_score + cards_score + bomb_diff + ctrl_diff + tempo)
        .clamp(-2.95, 2.95)
}

/// Terminal or truncated state value from `root_seat`'s team perspective.
/// Blends neural ValueNet (when loaded and non-terminal) with the structural heuristic.
pub fn evaluate_state(state: &GameState, root_seat: Seat) -> f32 {
    let heuristic_val = evaluate_state_fast(state, root_seat);
    if matches!(state.phase, Phase::HandOver | Phase::MatchOver) {
        return heuristic_val;
    }
    if let Some(nn_val) =
        crate::nn::predict_state_value(&crate::features::encode_value_features(state, root_seat))
    {
        return (nn_val * 0.65 + heuristic_val * 0.35).clamp(-2.95, 2.95);
    }
    heuristic_val
}

/// Fast structure-preserving penalty: checks whether `play` breaks natural bombs, triples, pairs,
/// or uses wildcards unnecessarily, in O(|play.cards|) nanoseconds!
#[inline]
fn break_cost(play: &Play, rank_counts: &[u8; 18], level: u8) -> i32 {
    let mut cost = (play.wild_assignments.len() as i32) * 45;
    let is_b = is_bomb(&play.combo);
    let mut used = [0u8; 18];
    for &c in &play.cards {
        if !is_wild(c, level) {
            used[card_rank(c) as usize] += 1;
        }
    }
    for r in 2..=17usize {
        let u = used[r];
        if u == 0 {
            continue;
        }
        let have = rank_counts[r];
        let left = have.saturating_sub(u);
        if !is_b && have >= 4 {
            // Breaking a natural bomb for a non-bomb!
            cost += 180;
        } else if is_b && have > u {
            // Partially breaking a bigger bomb
            cost += 90;
        } else if !is_b && left > 0 {
            // Breaking a pair (2->1) or triple (3->1 or 3->2)
            if have == 3 && u == 1 {
                cost += 35;
            } else if have == 3 && u == 2 {
                cost += 28;
            } else if have == 2 && u == 1 {
                cost += if r == BIG_JOKER as usize || r == SMALL_JOKER as usize {
                    15
                } else {
                    24
                };
            }
        }
    }
    cost
}

/// Fast, structure-preserving, 2v2-aware rollout policy (~15-25 us/step).
pub fn fast_rollout_decision(state: &GameState, seat: Seat) -> AIDecision {
    let hand = &state.hands[seat as usize];
    let to_beat = state
        .trick
        .as_ref()
        .and_then(|t| t.last_play.as_ref())
        .map(|lp| &lp.play.combo);
    let last_seat = state
        .trick
        .as_ref()
        .and_then(|t| t.last_play.as_ref())
        .map(|lp| lp.seat);

    let plays = generate_plays(hand, state.level, &state.config, to_beat);
    if plays.is_empty() {
        return AIDecision::Pass;
    }

    // Immediate finish!
    if let Some(win_play) = plays.iter().find(|p| p.cards.len() == hand.len()) {
        return AIDecision::Play {
            play: win_play.clone(),
        };
    }

    let mut rank_counts = [0u8; 18];
    for &c in hand {
        if !is_wild(c, state.level) {
            rank_counts[card_rank(c) as usize] += 1;
        }
    }

    let my_team = team_of(seat);
    let partner = partner_of(seat);
    let partner_leads = last_seat.map(|s| team_of(s) == my_team).unwrap_or(false);
    let opp1 = (seat + 1) % 4;
    let opp2 = (seat + 3) % 4;
    let min_opp = [state.hands[opp1 as usize].len(), state.hands[opp2 as usize].len()]
        .into_iter()
        .filter(|&n| n > 0)
        .min()
        .unwrap_or(27);
    let urgent = !partner_leads && min_opp <= 5;

    if to_beat.is_some() {
        // Following: NEVER overtake partner unless finishing in 1 move (handled above)
        if partner_leads {
            return AIDecision::Pass;
        }

        // Find best non-bomb follow considering both rank power and structure break cost
        let mut best_normal: Option<(&Play, i32)> = None;
        for p in plays.iter().filter(|p| !is_bomb(&p.combo)) {
            let bc = break_cost(p, &rank_counts, state.level);
            // Score: lower cost is better
            let total_cost = bc + (p.combo.key as i32) * 3;
            if best_normal.map(|(_, c)| total_cost < c).unwrap_or(true) {
                best_normal = Some((p, total_cost));
            }
        }

        if let Some((bn, cost)) = best_normal {
            // Pass if following would break a bomb or spend wildcards/jokers in non-urgent early game
            if !urgent && cost >= 140 {
                return AIDecision::Pass;
            }
            if !urgent
                && hand.len() >= 14
                && bn.cards.len() == 1
                && bn.combo.key >= LEVEL_POWER
                && cost >= 65
            {
                return AIDecision::Pass;
            }
            return AIDecision::Play { play: bn.clone() };
        }

        // Only bombs can beat: bomb if opponent is urgent or we are close to winning (<= 7 cards)
        if urgent || hand.len() <= 7 {
            if let Some(best_bomb) = plays.iter().min_by_key(|p| {
                (
                    bomb_tier(&p.combo),
                    p.wild_assignments.len() as u8,
                    p.combo.key,
                )
            }) {
                return AIDecision::Play {
                    play: best_bomb.clone(),
                };
            }
        }
        return AIDecision::Pass;
    }

    // Leading: shed clean multi-card combos first, never break bombs, never lead bombs early
    let partner_cards = state.hands[partner as usize].len();
    let mut best_play: Option<&Play> = None;
    let mut best_score = i32::MIN;

    for p in &plays {
        let mut s = -break_cost(p, &rank_counts, state.level);
        if is_bomb(&p.combo) {
            s -= if hand.len() <= 7 { 60 } else { 300 };
        } else {
            s += match p.combo.combo_type {
                ComboType::Plate | ComboType::Tube => 72,
                ComboType::Straight | ComboType::FullHouse => 58,
                ComboType::Triple => 34,
                ComboType::Pair => 22,
                ComboType::Single => 12,
                _ => 0,
            };
            // Prefer leading lower cards first when hand still has many cards
            if hand.len() > 6 {
                s -= (p.combo.key as i32) * 4;
            } else {
                // Endgame lead: prefer high control or multi-card shedding
                s += (p.combo.size as i32) * 8;
            }
            // Feed partner if partner has 1 or 2 cards left
            if partner_cards == 1 && p.combo.combo_type == ComboType::Single && p.combo.key <= 10 {
                s += 85;
            } else if partner_cards == 2
                && p.combo.combo_type == ComboType::Pair
                && p.combo.key <= 10
            {
                s += 85;
            }
        }
        if s > best_score {
            best_score = s;
            best_play = Some(p);
        }
    }

    AIDecision::Play {
        play: best_play.unwrap_or(&plays[0]).clone(),
    }
}

/// Simulate from `state` for up to `max_steps` using `fast_rollout_decision`, then evaluate.
pub fn rollout_to_value(mut state: GameState, root_seat: Seat, max_steps: usize) -> f32 {
    for _ in 0..max_steps {
        if state.phase != Phase::Playing {
            break;
        }
        let Some(actor) = state.turn else {
            break;
        };
        let decision = fast_rollout_decision(&state, actor);
        if state
            .apply_action(GameAction::from_decision(actor, decision))
            .is_err()
        {
            break;
        }
    }
    evaluate_state(&state, root_seat)
}
