use guandan_core::{
    bomb_tier, card_rank, is_bomb, is_wild, team_of, AIDecision, CardId, ComboType, GameState,
    PlayerView, Seat, ACE, BIG_JOKER, SMALL_JOKER,
};

use crate::decomposer::{decompose_hand, HandPlan};

pub const BELIEF_STATIC_DIM: usize = 342;
pub const BELIEF_SEQ_LEN: usize = 32;
pub const BELIEF_STEP_DIM: usize = 24;
pub const BELIEF_IN_DIM: usize = BELIEF_STATIC_DIM + BELIEF_SEQ_LEN * BELIEF_STEP_DIM; // 1110
pub const BELIEF_OUT_DIM: usize = 162; // 3 relative seats (1, 2, 3) x 54 card kinds
pub const VALUE_BASE_DIM: usize = 324;
pub const VALUE_IN_DIM: usize = 348; // 324 base + 24 team-race / high-card / actor-tempo features
pub const POLICY_IN_DIM: usize = 194;
pub const POLICY_MAX_CANDS: usize = 8;

#[inline]
const fn combo_type_index(ct: ComboType) -> usize {
    match ct {
        ComboType::Single => 0,
        ComboType::Pair => 1,
        ComboType::Triple => 2,
        ComboType::FullHouse => 3,
        ComboType::Straight => 4,
        ComboType::Tube => 5,
        ComboType::Plate => 6,
        ComboType::Bomb => 7,
        ComboType::StraightFlush => 8,
        ComboType::JokerBomb => 9,
    }
}

/// Map CardId (0..107) to canonical 54-kind index (0..53).
#[inline]
pub const fn card_kind(id: CardId) -> usize {
    (id % 54) as usize
}

fn fill_kind_counts(cards: &[CardId], dst: &mut [f32]) {
    debug_assert_eq!(dst.len(), 54);
    for &c in cards {
        dst[card_kind(c)] += 0.5;
    }
}

/// Encode imperfect-information `PlayerView` into `BELIEF_IN_DIM` (1110 = 342 static + 32x24 seq) floats.
pub fn encode_belief_features(view: &PlayerView) -> [f32; BELIEF_IN_DIM] {
    let mut x = [0.0f32; BELIEF_IN_DIM];
    let me = view.seat;

    // [0..54]: my hand
    fill_kind_counts(&view.my_hand, &mut x[0..54]);
    // [54..108]: all played cards
    fill_kind_counts(&view.played_cards, &mut x[54..108]);
    // [108..162]: unseen cards (2 per kind minus my_hand minus played_cards)
    for k in 0..54 {
        let unseen = (1.0 - x[k] - x[54 + k]).max(0.0);
        x[108 + k] = unseen;
    }

    // Track per-relative-seat played cards, pass/lead statistics, and per-step sequence features
    let mut max_pass_single = [0.0f32; 4];
    let mut max_pass_pair = [0.0f32; 4];
    let mut pass_opp_cnt = [0.0f32; 4];
    let mut lead_cnt = [0.0f32; 4];

    let mut rem_counts = [27usize; 4];
    let mut active_players = 4usize;
    let mut consecutive_passes = 0usize;
    let mut last_seat: Option<Seat> = None;
    let mut last_combo: Option<guandan_core::Combo> = None;

    let hist_len = view.public_history.len();
    let seq_start = hist_len.saturating_sub(BELIEF_SEQ_LEN);

    for (idx, entry) in view.public_history.iter().enumerate() {
        let seat_idx = entry.seat as usize;
        let rel = ((entry.seat + 4 - me) % 4) as usize;
        let was_lead = last_seat.is_none();
        let prev_seat = last_seat;
        let prev_combo = last_combo;

        if let Some(play) = &entry.play {
            if was_lead {
                lead_cnt[rel] += 1.0;
            }
            if rel >= 1 {
                let base = 162 + (rel - 1) * 54;
                fill_kind_counts(&play.cards, &mut x[base..base + 54]);
            }
            let prev_rem = rem_counts[seat_idx];
            rem_counts[seat_idx] = prev_rem.saturating_sub(play.cards.len());
            if prev_rem > 0 && rem_counts[seat_idx] == 0 {
                active_players = active_players.saturating_sub(1);
            }
            last_seat = Some(entry.seat);
            last_combo = Some(play.combo);
            consecutive_passes = 0;
        } else {
            if let (Some(ls), Some(lc)) = (prev_seat, prev_combo) {
                if team_of(entry.seat) != team_of(ls) {
                    pass_opp_cnt[rel] += 1.0;
                    match lc.combo_type {
                        ComboType::Single => {
                            let v = lc.key as f32 / 17.0;
                            if v > max_pass_single[rel] {
                                max_pass_single[rel] = v;
                            }
                        }
                        ComboType::Pair => {
                            let v = lc.key as f32 / 17.0;
                            if v > max_pass_pair[rel] {
                                max_pass_pair[rel] = v;
                            }
                        }
                        _ => {}
                    }
                }
            }
            consecutive_passes += 1;
            let needed = if prev_seat.map_or(false, |ls| rem_counts[ls as usize] == 0) {
                active_players
            } else {
                active_players.saturating_sub(1)
            };
            if consecutive_passes >= needed {
                last_seat = None;
                last_combo = None;
                consecutive_passes = 0;
            }
        }

        // Encode into right-padded sequence buffer [BELIEF_STATIC_DIM .. BELIEF_IN_DIM]
        if idx >= seq_start {
            let t = idx - seq_start;
            let base = BELIEF_STATIC_DIM + t * BELIEF_STEP_DIM;
            x[base] = 1.0; // is_valid
            x[base + 1 + rel] = 1.0; // actor relative seat one-hot [1..5]

            if let Some(play) = &entry.play {
                x[base + 5] = 0.0; // is_pass = false
                x[base + 6 + combo_type_index(play.combo.combo_type)] = 1.0;
                x[base + 16] = (play.combo.key as f32 / 17.0).min(1.5);
                x[base + 17] = (play.combo.size as f32 / 8.0).min(1.5);
                if was_lead {
                    x[base + 18] = 1.0;
                } else if let Some(ls) = prev_seat {
                    if team_of(entry.seat) == team_of(ls) {
                        x[base + 19] = 1.0; // over_partner
                    } else {
                        x[base + 20] = 1.0; // over_opp
                    }
                }
                if is_bomb(&play.combo) {
                    x[base + 21] = 1.0;
                }
                let has_high = play.cards.iter().any(|&c| {
                    let r = card_rank(c);
                    r == BIG_JOKER || r == SMALL_JOKER || r == view.level
                });
                if has_high {
                    x[base + 22] = 1.0;
                }
            } else {
                x[base + 5] = 1.0; // is_pass = true
                if let Some(lc) = prev_combo {
                    x[base + 6 + combo_type_index(lc.combo_type)] = 1.0;
                    x[base + 16] = (lc.key as f32 / 17.0).min(1.5);
                    x[base + 17] = (lc.size as f32 / 8.0).min(1.5);
                    if is_bomb(&lc) {
                        x[base + 21] = -1.0; // passed on a bomb
                    }
                }
                if let Some(ls) = prev_seat {
                    if team_of(entry.seat) == team_of(ls) {
                        x[base + 19] = 1.0; // passed on partner
                    } else {
                        x[base + 20] = 1.0; // passed on opponent
                    }
                }
            }
            x[base + 23] = rem_counts[seat_idx] as f32 / 27.0;
        }
    }

    // [324..342]: global & per-seat scalar features (18 floats)
    for rel in 1..4usize {
        let abs_seat = ((me as usize) + rel) % 4;
        x[324 + (rel - 1)] = view.hand_counts[abs_seat] as f32 / 27.0;
    }
    x[327] = (view.level as f32 - 2.0) / 12.0;
    for rel in 1..4usize {
        x[328 + (rel - 1)] = max_pass_single[rel];
        x[331 + (rel - 1)] = max_pass_pair[rel];
        x[334 + (rel - 1)] = (pass_opp_cnt[rel] / 10.0).min(1.0);
        x[337 + (rel - 1)] = (lead_cnt[rel] / 10.0).min(1.0);
    }
    x[340] = view.played_cards.len() as f32 / 108.0;
    x[341] = view.finish_order.len() as f32 / 3.0;

    x
}

/// Encode ground-truth hidden hands for `rel 1, rel 2, rel 3` as `BELIEF_OUT_DIM` (162) floats
/// (count / 2.0 in {0.0, 0.5, 1.0}).
pub fn encode_belief_target(state: &GameState, me: Seat) -> [f32; BELIEF_OUT_DIM] {
    let mut y = [0.0f32; BELIEF_OUT_DIM];
    for rel in 1..4usize {
        let abs_seat = ((me as usize) + rel) % 4;
        let base = (rel - 1) * 54;
        fill_kind_counts(&state.hands[abs_seat], &mut y[base..base + 54]);
    }
    y
}

/// Encode full determinized `GameState` from `root_seat`'s perspective into `VALUE_IN_DIM` (348) floats.
/// First 324 floats remain identical to Phase 4 (`VALUE_BASE_DIM`) for backward compatibility.
pub fn encode_value_features(state: &GameState, root_seat: Seat) -> [f32; VALUE_IN_DIM] {
    let mut x = [0.0f32; VALUE_IN_DIM];
    let my_team = team_of(root_seat);

    // [0..216]: 4 hands in relative seat order (me=0, opp1=1, partner=2, opp2=3)
    for rel in 0..4usize {
        let abs_seat = ((root_seat as usize) + rel) % 4;
        let base = rel * 54;
        fill_kind_counts(&state.hands[abs_seat], &mut x[base..base + 54]);
    }
    // [216..270]: played cards
    fill_kind_counts(&state.played_cards, &mut x[216..270]);

    // [270..306]: 4 seats x 9 decomposed structural features
    let mut min_turns = [99.0f32; 2];
    let mut sum_turns = [0.0f32; 2];
    let mut sum_bombs = [0.0f32; 2];
    let mut sum_bomb_score = [0.0f32; 2];
    let mut sum_ctrl = [0.0f32; 2];
    let mut sum_weak = [0.0f32; 2];
    let mut sum_cards = [0.0f32; 2];
    let mut team_big_joker = [0.0f32; 2];
    let mut team_small_joker = [0.0f32; 2];
    let mut team_level_cnt = [0.0f32; 2];
    let mut team_wild_cnt = [0.0f32; 2];
    let mut actor_turns = 0.0f32;
    let mut actor_bombs = 0.0f32;
    let mut actor_cards = 0.0f32;

    for rel in 0..4usize {
        let abs_seat = ((root_seat as usize) + rel) % 4;
        let hand = &state.hands[abs_seat];
        let t_idx = if team_of(abs_seat as Seat) == my_team { 0 } else { 1 };
        let base = 270 + rel * 9;
        if hand.is_empty() {
            x[base + 7] = 1.0; // is_finished
            min_turns[t_idx] = 0.0;
        } else {
            let plan = decompose_hand(hand, state.level);
            let turns = plan.turns as f32;
            x[base] = (turns / 15.0).min(1.5);
            x[base + 1] = (plan.bomb_count as f32 / 4.0).min(1.5);
            x[base + 2] = (plan.straight_flush_count as f32 / 2.0).min(1.5);
            x[base + 3] = (plan.bomb_score / 12.0).clamp(0.0, 2.0);
            x[base + 4] = (plan.control_score / 6.0).clamp(0.0, 2.0);
            x[base + 5] = (plan.weakness_penalty / 6.0).clamp(0.0, 2.0);
            x[base + 6] = hand.len() as f32 / 27.0;

            if turns < min_turns[t_idx] {
                min_turns[t_idx] = turns;
            }
            sum_turns[t_idx] += turns;
            sum_bombs[t_idx] += plan.bomb_count as f32;
            sum_bomb_score[t_idx] += plan.bomb_score;
            sum_ctrl[t_idx] += plan.control_score;
            sum_weak[t_idx] += plan.weakness_penalty;
            sum_cards[t_idx] += hand.len() as f32;

            for &c in hand {
                let r = card_rank(c);
                if r == BIG_JOKER {
                    team_big_joker[t_idx] += 1.0;
                } else if r == SMALL_JOKER {
                    team_small_joker[t_idx] += 1.0;
                } else if r == state.level {
                    team_level_cnt[t_idx] += 1.0;
                    if is_wild(c, state.level) {
                        team_wild_cnt[t_idx] += 1.0;
                    }
                }
            }

            if state.turn == Some(abs_seat as Seat) {
                actor_turns = turns;
                actor_bombs = plan.bomb_count as f32;
                actor_cards = hand.len() as f32;
            }
        }
        if state.turn == Some(abs_seat as Seat) {
            x[base + 8] = 1.0;
        }
    }

    // [306..324]: trick & match context (18 floats)
    if let Some(lp) = state.trick.as_ref().and_then(|t| t.last_play.as_ref()) {
        x[306] = 1.0;
        x[307] = if team_of(lp.seat) == my_team { 1.0 } else { -1.0 };
        x[308] = lp.play.combo.combo_type.type_order() as f32 / 7.0;
        x[309] = lp.play.combo.key as f32 / 17.0;
        x[310] = lp.play.combo.size as f32 / 10.0;
        x[311] = bomb_tier(&lp.play.combo) as f32 / 9.0;
        x[312] = if is_bomb(&lp.play.combo) { 1.0 } else { 0.0 };
    }
    if let Some(&first) = state.finish_order.first() {
        x[313] = if team_of(first) == my_team { 1.0 } else { -1.0 };
    }
    if let Some(&second) = state.finish_order.get(1) {
        x[314] = if team_of(second) == my_team { 1.0 } else { -1.0 };
    }
    x[315] = (state.level as f32 - 2.0) / 12.0;
    x[316] = (state.team_levels[my_team as usize] as f32 - 2.0) / 12.0;
    x[317] = (state.team_levels[1 - my_team as usize] as f32 - 2.0) / 12.0;
    x[318] = if state.level == ACE && state.level_team == Some(my_team) {
        1.0
    } else {
        0.0
    };
    x[319] = if state.level == ACE && state.level_team == Some(1 - my_team) {
        1.0
    } else {
        0.0
    };
    let total_rem: usize = state.hands.iter().map(|h| h.len()).sum();
    x[320] = total_rem as f32 / 108.0;
    x[321] = state.finish_order.len() as f32 / 3.0;
    x[322] = if state.turn.map(|s| team_of(s) == my_team).unwrap_or(false) {
        1.0
    } else {
        -1.0
    };
    x[323] = (state.played_cards.len() as f32) / 108.0;

    // [324..348]: Phase 5 team-race, high-card dominance & current-actor tempo (24 floats)
    let mt_min = if min_turns[0] > 50.0 { 0.0 } else { min_turns[0] };
    let ot_min = if min_turns[1] > 50.0 { 0.0 } else { min_turns[1] };
    x[324] = (mt_min / 15.0).min(1.5);
    x[325] = (ot_min / 15.0).min(1.5);
    x[326] = ((ot_min - mt_min) / 10.0).clamp(-1.5, 1.5); // positive = our team faster to finish
    x[327] = ((sum_turns[1] - sum_turns[0]) / 15.0).clamp(-1.5, 1.5);
    x[328] = ((sum_bombs[0] - sum_bombs[1]) / 4.0).clamp(-1.5, 1.5);
    x[329] = ((sum_bomb_score[0] - sum_bomb_score[1]) / 12.0).clamp(-1.5, 1.5);
    x[330] = ((sum_ctrl[0] - sum_ctrl[1]) / 6.0).clamp(-1.5, 1.5);
    x[331] = ((sum_weak[1] - sum_weak[0]) / 6.0).clamp(-1.5, 1.5);
    x[332] = ((sum_cards[1] - sum_cards[0]) / 27.0).clamp(-1.5, 1.5);

    // High-card dominance per team (jokers, level cards, heart wildcards)
    x[333] = team_big_joker[0] / 2.0;
    x[334] = team_big_joker[1] / 2.0;
    x[335] = team_small_joker[0] / 2.0;
    x[336] = team_small_joker[1] / 2.0;
    x[337] = team_level_cnt[0] / 8.0;
    x[338] = team_level_cnt[1] / 8.0;
    x[339] = team_wild_cnt[0] / 2.0;
    x[340] = team_wild_cnt[1] / 2.0;

    // Current actor immediate tempo / sprint status
    x[341] = (actor_turns / 15.0).min(1.5);
    x[342] = (actor_bombs / 4.0).min(1.5);
    x[343] = actor_cards / 27.0;
    x[344] = if actor_cards > 0.0 && actor_turns <= 1.0 { 1.0 } else { 0.0 };
    x[345] = if actor_cards > 0.0 && actor_turns <= 2.0 { 1.0 } else { 0.0 };
    x[346] = if state.trick.as_ref().and_then(|t| t.last_play.as_ref()).is_none() {
        1.0
    } else {
        0.0
    }; // free lead flag
    x[347] = ((team_big_joker[0] + team_small_joker[0] + team_wild_cnt[0])
        - (team_big_joker[1] + team_small_joker[1] + team_wild_cnt[1]))
        / 6.0;

    x
}

/// Encode `(PlayerView, candidate AIDecision, hand_plan_before, hand_plan_after)` into
/// `POLICY_IN_DIM` (194) floats for PolicyNet pairwise candidate scoring.
pub fn encode_policy_features(
    view: &PlayerView,
    decision: &AIDecision,
    before: &HandPlan,
    after: &HandPlan,
) -> [f32; POLICY_IN_DIM] {
    let mut x = [0.0f32; POLICY_IN_DIM];
    let me = view.seat;
    let my_team = team_of(me);

    // [0..54]: my hand
    fill_kind_counts(&view.my_hand, &mut x[0..54]);
    // [54..108]: played cards
    fill_kind_counts(&view.played_cards, &mut x[54..108]);

    // [108..162]: action cards (all zeros for Pass)
    let (is_pass, is_b, b_tier, c_type, c_key, c_size, wild_used, cards_played) = match decision {
        AIDecision::Play { play } => {
            fill_kind_counts(&play.cards, &mut x[108..162]);
            (
                0.0f32,
                if is_bomb(&play.combo) { 1.0 } else { 0.0 },
                bomb_tier(&play.combo) as f32 / 9.0,
                play.combo.combo_type.type_order() as f32 / 7.0,
                play.combo.key as f32 / 17.0,
                play.combo.size as f32 / 10.0,
                play.wild_assignments.len() as f32 / 2.0,
                play.cards.len(),
            )
        }
        _ => (1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0),
    };

    let last_play = view.trick.as_ref().and_then(|t| t.last_play.as_ref());
    let is_leading = if last_play.is_none() { 1.0 } else { 0.0 };
    let partner_leads = last_play
        .map(|lp| if team_of(lp.seat) == my_team { 1.0 } else { 0.0 })
        .unwrap_or(0.0);

    let opp1 = ((me + 1) % 4) as usize;
    let partner = ((me + 2) % 4) as usize;
    let opp2 = ((me + 3) % 4) as usize;
    let min_opp = [view.hand_counts[opp1], view.hand_counts[opp2]]
        .into_iter()
        .filter(|&n| n > 0)
        .min()
        .unwrap_or(27);
    let total_rem: usize = view.hand_counts.iter().sum();

    let my_after = view.my_hand.len().saturating_sub(cards_played);
    let broke_bomb = if is_pass < 0.5 && is_b < 0.5 && after.bomb_count < before.bomb_count {
        1.0
    } else {
        0.0
    };

    // [162..194]: 32 tactical & structural delta floats
    x[162] = is_pass;
    x[163] = is_leading;
    x[164] = partner_leads;
    x[165] = is_b;
    x[166] = b_tier;
    x[167] = c_type;
    x[168] = c_key;
    x[169] = c_size;
    x[170] = wild_used;
    x[171] = view.my_hand.len() as f32 / 27.0;
    x[172] = my_after as f32 / 27.0;
    x[173] = view.hand_counts[opp1] as f32 / 27.0;
    x[174] = view.hand_counts[partner] as f32 / 27.0;
    x[175] = view.hand_counts[opp2] as f32 / 27.0;
    if let Some(lp) = last_play {
        x[176] = lp.play.combo.combo_type.type_order() as f32 / 7.0;
        x[177] = lp.play.combo.key as f32 / 17.0;
        x[178] = lp.play.combo.size as f32 / 10.0;
        x[179] = if is_bomb(&lp.play.combo) { 1.0 } else { 0.0 };
    }
    x[180] = (before.turns as f32 / 15.0).min(1.5);
    x[181] = (after.turns as f32 / 15.0).min(1.5);
    x[182] = ((before.turns as f32 - after.turns as f32) / 3.0).clamp(-1.5, 1.5);
    x[183] = (before.bomb_count as f32 / 4.0).min(1.5);
    x[184] = (after.bomb_count as f32 / 4.0).min(1.5);
    x[185] = broke_bomb;
    x[186] = ((after.score - before.score) / 10.0).clamp(-2.0, 2.0);
    x[187] = (view.level as f32 - 2.0) / 12.0;
    x[188] = (view.team_levels[my_team as usize] as f32 - 2.0) / 12.0;
    x[189] = (view.team_levels[1 - my_team as usize] as f32 - 2.0) / 12.0;
    x[190] = view.finish_order.len() as f32 / 3.0;
    x[191] = if my_after == 0 { 1.0 } else { 0.0 };
    x[192] = min_opp as f32 / 27.0;
    x[193] = total_rem as f32 / 108.0;

    x
}
