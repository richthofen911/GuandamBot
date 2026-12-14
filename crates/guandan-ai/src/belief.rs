use rand::Rng;
use serde::{Deserialize, Serialize};

use guandan_core::{
    card_power, card_rank, is_bomb, partner_of, team_of, CardBitset, CardId, ComboType, GameState,
    PlayerView, Seat, TributeLink, TributeState, BIG_JOKER, DECK_SIZE, LEVEL_POWER, SMALL_JOKER,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BeliefSummary {
    pub unseen_big_jokers: u8,
    pub unseen_small_jokers: u8,
    pub unseen_level_cards: u8,
    /// Estimated probability [0..1] that each seat holds at least one high card (joker/level)
    pub high_card_pressure: [f32; 4],
    pub notes: Vec<String>,
}

/// Precomputed belief model for a single `PlayerView`, reused across hundreds of world samples.
pub struct BeliefModel {
    pub seat: Seat,
    pub unknown_pool: Vec<CardId>,
    /// Fixed cards known to belong to specific seats (tribute links, anti-tribute jokers).
    pub pinned: [Vec<CardId>; 4],
    /// How many additional unknown cards each seat needs.
    pub need_counts: [usize; 4],
    /// Soft preference weight[seat][card_id] > 0.0 derived from public_history pass/play constraints.
    pub weights: [[f32; DECK_SIZE]; 4],
    pub summary: BeliefSummary,
}

impl BeliefModel {
    pub fn from_view(view: &PlayerView) -> Self {
        let me = view.seat;
        let mut visible = CardBitset::from_slice(&view.my_hand);
        for &c in &view.played_cards {
            visible.insert(c);
        }
        if let Some(t) = &view.tribute {
            if view.phase == guandan_core::Phase::Tribute {
                for p in &t.paid {
                    visible.insert(p.card);
                }
            }
        }

        let mut pinned: [Vec<CardId>; 4] = Default::default();

        // 1. Pin known unplayed tribute/return cards
        if let Some(t) = &view.tribute {
            if view.phase != guandan_core::Phase::Tribute {
                for l in &t.links {
                    if l.to != me
                        && !visible.contains(l.card)
                        && !(l.from == me && l.return_card == Some(l.card))
                        && (!l.returned || (l.return_card.is_some() && l.return_card != Some(l.card)))
                    {
                        pinned[l.to as usize].push(l.card);
                        visible.insert(l.card);
                    }
                    if let Some(rc) = l.return_card {
                        if l.from != me && !visible.contains(rc) {
                            pinned[l.from as usize].push(rc);
                            visible.insert(rc);
                        }
                    }
                }
            }
        }

        // 2. Pin unplayed anti-tribute big jokers if revealed
        if let Some(jokers) = &view.anti_tribute_jokers {
            let mut unseen_big: Vec<CardId> = [53u8, 107u8]
                .into_iter()
                .filter(|&id| !visible.contains(id))
                .collect();
            for entry in jokers {
                if entry.seat == me {
                    continue;
                }
                // Count how many big jokers this seat already played
                let played_big = view
                    .public_history
                    .iter()
                    .filter(|e| e.seat == entry.seat)
                    .filter_map(|e| e.play.as_ref())
                    .flat_map(|p| p.cards.iter())
                    .filter(|&&id| card_rank(id) == BIG_JOKER)
                    .count() as u8;
                let still_holds = entry.count.saturating_sub(played_big);
                for _ in 0..still_holds {
                    if let Some(bj) = unseen_big.pop() {
                        if pinned[entry.seat as usize].len() < view.hand_counts[entry.seat as usize] {
                            pinned[entry.seat as usize].push(bj);
                            visible.insert(bj);
                        }
                    }
                }
            }
        }

        // Build unknown pool
        let mut unknown_pool = Vec::with_capacity(DECK_SIZE);
        for id in 0..(DECK_SIZE as u8) {
            if !visible.contains(id) {
                unknown_pool.push(id);
            }
        }

        let mut need_counts = [0usize; 4];
        for s in 0..4usize {
            if s as Seat == me {
                need_counts[s] = 0;
            } else {
                if pinned[s].len() > view.hand_counts[s] {
                    pinned[s].truncate(view.hand_counts[s]);
                }
                need_counts[s] = view.hand_counts[s].saturating_sub(pinned[s].len());
            }
        }

        // 3. Soft weights from public_history (pass negative evidence!)
        let mut weights = [[1.0f32; DECK_SIZE]; 4];
        let mut notes = Vec::new();
        let mut last_play_seat: Option<Seat> = None;
        let mut last_play_combo: Option<guandan_core::Combo> = None;
        let mut passed_high_single = [0u8; 4];
        let mut passed_high_pair = [0u8; 4];

        for entry in &view.public_history {
            if let Some(play) = &entry.play {
                last_play_seat = Some(entry.seat);
                last_play_combo = Some(play.combo);
            } else if let (Some(lseat), Some(lcombo)) = (last_play_seat, last_play_combo) {
                let s = entry.seat;
                if s == me || view.hand_counts[s as usize] == 0 {
                    continue;
                }
                // Only treat passing against an OPPONENT (not partner) as strong negative evidence
                let passed_opp = team_of(s) != team_of(lseat);
                if !passed_opp {
                    continue;
                }
                match lcombo.combo_type {
                    ComboType::Single => {
                        // Passed opponent's single of key K -> downweight cards with power > K
                        let factor = if lcombo.key >= 13 { 0.35 } else { 0.55 };
                        for &cid in &unknown_pool {
                            if card_power(cid, view.level) > lcombo.key {
                                weights[s as usize][cid as usize] *= factor;
                            }
                        }
                        if lcombo.key >= 12 && lcombo.key > passed_high_single[s as usize] {
                            passed_high_single[s as usize] = lcombo.key;
                        }
                    }
                    ComboType::Pair => {
                        let factor = if lcombo.key >= 12 { 0.55 } else { 0.72 };
                        for &cid in &unknown_pool {
                            if card_power(cid, view.level) > lcombo.key {
                                weights[s as usize][cid as usize] *= factor;
                            }
                        }
                        if lcombo.key >= 11 && lcombo.key > passed_high_pair[s as usize] {
                            passed_high_pair[s as usize] = lcombo.key;
                        }
                    }
                    ComboType::Triple | ComboType::FullHouse => {
                        for &cid in &unknown_pool {
                            if card_power(cid, view.level) > lcombo.key {
                                weights[s as usize][cid as usize] *= 0.80;
                            }
                        }
                    }
                    _ if is_bomb(&lcombo) => {
                        // Passed opponent's bomb -> unlikely to hold big jokers / high level bombs
                        for &cid in &unknown_pool {
                            if card_rank(cid) == BIG_JOKER || card_rank(cid) == SMALL_JOKER {
                                weights[s as usize][cid as usize] *= 0.65;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        // Clamp rule weights to prevent numerical underflow
        for s in 0..4 {
            for w in &mut weights[s] {
                if *w < 0.05 {
                    *w = 0.05;
                }
            }
        }

        // Phase 3: If Belief Net is loaded, blend neural hidden-card probabilities into weights!
        if let Some(probs) = crate::nn::predict_belief_probs(&crate::features::encode_belief_features(view)) {
            if probs.len() == crate::features::BELIEF_OUT_DIM {
                for &cid in &unknown_pool {
                    let kind = crate::features::card_kind(cid);
                    for rel in 1..4usize {
                        let abs_seat = ((me as usize) + rel) % 4;
                        let p = probs[(rel - 1) * 54 + kind].clamp(0.03, 0.97);
                        // Geometric blend: combines learned game-history distribution with exact rule constraints
                        weights[abs_seat][cid as usize] *= p.powf(0.75);
                    }
                }
            }
        }

        // Compute summary statistics for structured thinking report
        let mut unseen_big_jokers = 0u8;
        let mut unseen_small_jokers = 0u8;
        let mut unseen_level_cards = 0u8;
        let mut high_card_pressure = [0.0f32; 4];

        for &cid in &unknown_pool {
            let r = card_rank(cid);
            if r == BIG_JOKER {
                unseen_big_jokers += 1;
            } else if r == SMALL_JOKER {
                unseen_small_jokers += 1;
            } else if r == view.level {
                unseen_level_cards += 1;
            }
        }
        for s in 0..4 {
            for &cid in &pinned[s] {
                let r = card_rank(cid);
                if r == BIG_JOKER {
                    unseen_big_jokers += 1;
                } else if r == SMALL_JOKER {
                    unseen_small_jokers += 1;
                } else if r == view.level {
                    unseen_level_cards += 1;
                }
            }
        }

        // Estimate relative high-card pressure per seat
        let mut total_high_w = 0.0f32;
        for s in 0..4 {
            if s as Seat == me || view.hand_counts[s] == 0 {
                continue;
            }
            let mut seat_w = 0.0f32;
            for &cid in &unknown_pool {
                if card_power(cid, view.level) >= LEVEL_POWER {
                    seat_w += weights[s][cid as usize] * (need_counts[s] as f32);
                }
            }
            for &cid in &pinned[s] {
                if card_power(cid, view.level) >= LEVEL_POWER {
                    seat_w += 10.0;
                }
            }
            high_card_pressure[s] = seat_w;
            total_high_w += seat_w;
        }
        if total_high_w > 0.0 {
            for p in &mut high_card_pressure {
                *p /= total_high_w;
            }
        }

        for s in 0..4usize {
            if passed_high_single[s] >= 12 {
                let role = if s as Seat == partner_of(me) {
                    "队友"
                } else if (s as Seat) == (me + 1) % 4 {
                    "下家"
                } else {
                    "上家"
                };
                notes.push(format!("{}曾过牌高单张，大牌概率下调", role));
            }
            if passed_high_pair[s] >= 11 {
                let role = if s as Seat == partner_of(me) {
                    "队友"
                } else if (s as Seat) == (me + 1) % 4 {
                    "下家"
                } else {
                    "上家"
                };
                notes.push(format!("{}曾过牌高对子，大对概率下调", role));
            }
        }

        let summary = BeliefSummary {
            unseen_big_jokers,
            unseen_small_jokers,
            unseen_level_cards,
            high_card_pressure,
            notes,
        };

        Self {
            seat: me,
            unknown_pool,
            pinned,
            need_counts,
            weights,
            summary,
        }
    }

    /// Sample one complete, rule-consistent `GameState` using weighted sequential assignment.
    /// High-power cards are assigned first using soft belief weights so negative-pass constraints
    /// strongly shape where jokers/level cards/Aces land, while remaining cards fill slots uniformly.
    pub fn sample_world<R: Rng>(&self, view: &PlayerView, rng: &mut R) -> GameState {
        let mut hands: [Vec<CardId>; 4] = Default::default();
        hands[self.seat as usize] = view.my_hand.clone();
        let mut rem_slots = self.need_counts;
        for s in 0..4 {
            if s as Seat != self.seat {
                hands[s].reserve(view.hand_counts[s]);
                hands[s].extend_from_slice(&self.pinned[s]);
            }
        }

        // Copy unknown pool and shuffle, then place high cards (>= 12) first with weighted sampling
        let mut pool = self.unknown_pool.clone();
        // Fisher-Yates shuffle
        for i in (1..pool.len()).rev() {
            let j = rng.random_range(0..=i);
            pool.swap(i, j);
        }
        // Partition high cards to front so constrained weighted assignment gets first pick of open slots
        let mut high_end = 0usize;
        for i in 0..pool.len() {
            if card_power(pool[i], view.level) >= 12 {
                pool.swap(i, high_end);
                high_end += 1;
            }
        }

        for &cid in &pool {
            let mut total_w = 0.0f32;
            let mut seat_w = [0.0f32; 4];
            for s in 0..4 {
                if rem_slots[s] > 0 {
                    let w = self.weights[s][cid as usize] * (rem_slots[s] as f32);
                    seat_w[s] = w;
                    total_w += w;
                }
            }
            if total_w <= 0.0 {
                break;
            }
            let mut pick = rng.random_range(0.0..total_w);
            let mut chosen = 0usize;
            for s in 0..4 {
                if seat_w[s] > 0.0 {
                    chosen = s;
                    pick -= seat_w[s];
                    if pick <= 0.0 {
                        break;
                    }
                }
            }
            hands[chosen].push(cid);
            rem_slots[chosen] -= 1;
        }

        let tribute = view.tribute.as_ref().map(|t| TributeState {
            kind: t.kind,
            payers: t.payers.clone(),
            receivers: t.receivers.clone(),
            paid: t.paid.clone(),
            links: t
                .links
                .iter()
                .map(|l| TributeLink {
                    from: l.from,
                    to: l.to,
                    card: l.card,
                    return_card: if l.returned { l.return_card } else { None },
                })
                .collect(),
        });

        GameState {
            config: view.config,
            phase: view.phase,
            hand_no: view.hand_no,
            team_levels: view.team_levels,
            a_fails: view.a_fails,
            level: view.level,
            level_team: view.level_team,
            hands,
            turn: view.turn,
            trick: view.trick.clone(),
            previous_trick: view.previous_trick.clone(),
            public_history: view.public_history.clone(),
            finish_order: view.finish_order.clone(),
            played_cards: view.played_cards.clone(),
            tribute,
            last_result: view.last_result.clone(),
            match_winner: view.match_winner,
        }
    }
}
