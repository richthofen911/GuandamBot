use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

use crate::evaluator::combo_name_cn;
use guandan_core::{
    bomb_tier, card_rank, card_suit_opt, is_wild, rank_power, CardId, Combo, ComboType, Level,
    Rank, Suit, BIG_JOKER, LEVEL_POWER, NATURAL_RANKS, PLATE_WINDOWS, SMALL_JOKER,
    STRAIGHT_WINDOWS, SUITS, TUBE_WINDOWS,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlanGroup {
    pub combo_type: ComboType,
    pub key: u8,
    pub size: u8,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suit: Option<Suit>,
    pub wilds_used: u8,
    pub label: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HandPlan {
    pub turns: u8,
    pub bomb_count: u8,
    pub straight_flush_count: u8,
    pub control_score: f32,
    pub bomb_score: f32,
    pub weakness_penalty: f32,
    /// Higher is better (stronger hand). Empty hand = +1000.0.
    pub score: f32,
    pub groups: Vec<PlanGroup>,
}

/// Compact mutable card counts for ultra-fast branch-and-bound decomposition.
#[derive(Clone)]
struct Counts {
    /// Count of natural (non-wild) cards by rank 0..=17.
    by_rank: [u8; 18],
    /// Count of natural (non-wild) cards by [rank 0..=14][suit 0..4].
    by_rank_suit: [[u8; 4]; 15],
    /// Available wildcards (heart level cards), 0..=2.
    wilds: u8,
    total_cards: u8,
}

impl Counts {
    fn from_hand(hand: &[CardId], level: Level) -> Self {
        let mut c = Self {
            by_rank: [0; 18],
            by_rank_suit: [[0; 4]; 15],
            wilds: 0,
            total_cards: hand.len() as u8,
        };
        for &id in hand {
            if is_wild(id, level) {
                c.wilds += 1;
            } else {
                let r = card_rank(id) as usize;
                c.by_rank[r] += 1;
                if let Some(s) = card_suit_opt(id) {
                    c.by_rank_suit[r][s.idx()] += 1;
                }
            }
        }
        c
    }

    fn take_rank(&mut self, r: Rank, n: u8) {
        let ru = r as usize;
        self.by_rank[ru] -= n;
        self.total_cards -= n;
        if ru <= 14 {
            // Remove from suits arbitrarily for non-suit combos (prefer suits with fewer straight-flush potential)
            let mut rem = n;
            for s in 0..4 {
                let take = self.by_rank_suit[ru][s].min(rem);
                self.by_rank_suit[ru][s] -= take;
                rem -= take;
                if rem == 0 {
                    break;
                }
            }
        }
    }

    fn take_rank_suit(&mut self, r: Rank, suit: Suit, n: u8) {
        let ru = r as usize;
        self.by_rank[ru] -= n;
        self.by_rank_suit[ru][suit.idx()] -= n;
        self.total_cards -= n;
    }
}

#[derive(Clone, Copy)]
enum StructMove {
    StraightFlush {
        win_idx: usize,
        suit: Suit,
        wilds_used: u8,
    },
    Bomb {
        rank: Rank,
        size: u8,
        wilds_used: u8,
    },
    Plate {
        win_idx: usize,
        wilds_used: u8,
    },
    Tube {
        win_idx: usize,
        wilds_used: u8,
    },
    Straight {
        win_idx: usize,
        wilds_used: u8,
    },
}

fn eval_residual(c: &Counts, level: Level, extracted: &[PlanGroup]) -> HandPlan {
    let mut groups = extracted.to_vec();
    let mut singles: SmallVec<[u8; 16]> = SmallVec::new(); // rank_power
    let mut pairs: SmallVec<[u8; 12]> = SmallVec::new(); // rank_power
    let mut triples: SmallVec<[u8; 8]> = SmallVec::new(); // rank_power

    let mut bomb_count = 0u8;
    let mut sf_count = 0u8;
    let mut bomb_score = 0.0f32;
    let mut control_score = 0.0f32;
    let mut weakness_penalty = 0.0f32;
    let mut turns = 0u8;

    for g in &groups {
        turns += 1;
        let combo = Combo {
            combo_type: g.combo_type,
            key: g.key,
            size: g.size,
            suit: g.suit,
        };
        let tier = bomb_tier(&combo);
        if tier > 0 {
            bomb_count += 1;
            if g.combo_type == ComboType::StraightFlush {
                sf_count += 1;
            }
            bomb_score += match tier {
                1 => 3.8 + (g.key as f32 - 2.0) * 0.05, // 4-bomb
                2 => 5.2 + (g.key as f32 - 2.0) * 0.06, // 5-bomb
                3 => 6.2 + (g.key as f32 - 5.0) * 0.07, // straight flush
                4 => 7.2 + (g.key as f32 - 2.0) * 0.07, // 6-bomb
                5 => 8.0,
                6 => 8.6,
                9 => 9.5, // joker bomb
                _ => 9.0,
            };
        } else {
            // Sequences (straight, tube, plate): high keys give control, low keys are slightly harder to lead
            if g.key >= 13 {
                control_score += 0.45;
            } else if g.key <= 8 {
                weakness_penalty += 0.25;
            }
        }
    }

    // Collect remaining natural ranks (all bombs >= 4 already extracted or handled here if unextracted)
    for &r in &NATURAL_RANKS {
        let n = c.by_rank[r as usize];
        let p = rank_power(r, level);
        match n {
            0 => {}
            1 => singles.push(p),
            2 => pairs.push(p),
            3 => triples.push(p),
            4..=8 => {
                // Remaining natural bomb not explicitly branched
                bomb_count += 1;
                turns += 1;
                let tier = if n <= 5 { n - 3 } else { n - 2 };
                bomb_score += match tier {
                    1 => 3.8 + (p as f32 - 2.0) * 0.05,
                    2 => 5.2 + (p as f32 - 2.0) * 0.06,
                    4 => 7.2 + (p as f32 - 2.0) * 0.07,
                    _ => 8.0,
                };
                groups.push(PlanGroup {
                    combo_type: ComboType::Bomb,
                    key: p,
                    size: n,
                    suit: None,
                    wilds_used: 0,
                    label: combo_name_cn(ComboType::Bomb, p, n, None),
                });
            }
            _ => {}
        }
    }
    // Jokers
    for jr in [SMALL_JOKER, BIG_JOKER] {
        let n = c.by_rank[jr as usize];
        match n {
            1 => singles.push(jr),
            2 => pairs.push(jr),
            _ => {}
        }
    }

    // Use remaining wildcards optimally on residual singles/pairs/triples!
    let mut rem_w = c.wilds;
    singles.sort_unstable();
    pairs.sort_unstable();
    triples.sort_unstable();

    // Priority 1: if we have a single that is a natural level card or high card, or if we have
    // excess triples vs pairs, use wilds to reduce turns!
    while rem_w > 0 {
        if !triples.is_empty() && rem_w == 1 && pairs.len() < triples.len() && !singles.is_empty() {
            // Turn lowest non-joker single into a pair so it can attach to a triple (saves 1 full turn!)
            if let Some(pos) = singles.iter().position(|&p| p <= LEVEL_POWER) {
                let p = singles.remove(pos);
                pairs.push(p);
                rem_w -= 1;
                continue;
            }
        }
        if !pairs.is_empty() && pairs.len() >= triples.len() + 2 {
            // Upgrade a non-joker pair to a triple so it absorbs another pair into a FullHouse (saves 1 turn!)
            if let Some(pos) = pairs.iter().rposition(|&p| p <= LEVEL_POWER) {
                let p = pairs.remove(pos);
                triples.push(p);
                rem_w -= 1;
                continue;
            }
        }
        if rem_w == 2 {
            // 2 leftover wilds: either form a pair of level cards (strong control!) or attach to a pair -> 4-bomb
            if let Some(pos) = pairs.iter().rposition(|&p| p <= LEVEL_POWER) {
                let p = pairs.remove(pos);
                bomb_count += 1;
                turns += 1;
                bomb_score += 2.2 + (p as f32 - 2.0) * 0.04;
                groups.push(PlanGroup {
                    combo_type: ComboType::Bomb,
                    key: p,
                    size: 4,
                    suit: None,
                    wilds_used: 2,
                    label: combo_name_cn(ComboType::Bomb, p, 4, None),
                });
                rem_w = 0;
                continue;
            }
            pairs.push(LEVEL_POWER);
            rem_w = 0;
            continue;
        }
        // Single leftover wild: upgrade a non-joker single into a pair (saves 1 turn if we also have a triple, or just reduces loose single)
        if let Some(pos) = singles.iter().rposition(|&p| p <= LEVEL_POWER && p >= 11) {
            let p = singles.remove(pos);
            pairs.push(p);
            rem_w -= 1;
        } else if let Some(pos) = singles.iter().position(|&p| p <= LEVEL_POWER) {
            let p = singles.remove(pos);
            pairs.push(p);
            rem_w -= 1;
        } else {
            // Keep as a level single (strong control)
            singles.push(LEVEL_POWER);
            rem_w -= 1;
        }
    }

    singles.sort_unstable();
    pairs.sort_unstable();
    triples.sort_unstable();

    // Pair triples with lowest pairs into FullHouses
    let fh_count = triples.len().min(pairs.len());
    for i in 0..fh_count {
        let tk = triples[i];
        turns += 1;
        if tk >= 14 {
            control_score += 0.55;
        } else if tk <= 8 {
            weakness_penalty += 0.2;
        }
        groups.push(PlanGroup {
            combo_type: ComboType::FullHouse,
            key: tk,
            size: 5,
            suit: None,
            wilds_used: 0,
            label: combo_name_cn(ComboType::FullHouse, tk, 5, None),
        });
    }
    for &tk in &triples[fh_count..] {
        turns += 1;
        if tk >= 14 {
            control_score += 0.5;
        } else if tk <= 8 {
            weakness_penalty += 0.3;
        }
        groups.push(PlanGroup {
            combo_type: ComboType::Triple,
            key: tk,
            size: 3,
            suit: None,
            wilds_used: 0,
            label: combo_name_cn(ComboType::Triple, tk, 3, None),
        });
    }
    for &pk in &pairs[fh_count..] {
        turns += 1;
        if pk == BIG_JOKER {
            control_score += 1.5;
        } else if pk == SMALL_JOKER {
            control_score += 1.1;
        } else if pk == LEVEL_POWER {
            control_score += 0.95;
        } else if pk == 14 {
            control_score += 0.55;
        } else if pk <= 9 {
            weakness_penalty += 0.45 + (10 - pk) as f32 * 0.04;
        }
        groups.push(PlanGroup {
            combo_type: ComboType::Pair,
            key: pk,
            size: 2,
            suit: None,
            wilds_used: 0,
            label: combo_name_cn(ComboType::Pair, pk, 2, None),
        });
    }
    for &sk in &singles {
        turns += 1;
        if sk == BIG_JOKER {
            control_score += 1.25;
        } else if sk == SMALL_JOKER {
            control_score += 0.95;
        } else if sk == LEVEL_POWER {
            control_score += 0.75;
        } else if sk == 14 {
            control_score += 0.35;
        } else if sk <= 10 {
            weakness_penalty += 0.6 + (11 - sk) as f32 * 0.05;
        }
        groups.push(PlanGroup {
            combo_type: ComboType::Single,
            key: sk,
            size: 1,
            suit: None,
            wilds_used: 0,
            label: combo_name_cn(ComboType::Single, sk, 1, None),
        });
    }

    // Bonus for unspent wildcards flexibility is already reflected via upgrades above,
    // and each turn costs ~2.4 points.
    let score = if c.total_cards == 0 && extracted.is_empty() {
        1000.0
    } else {
        -(turns as f32) * 2.4 + bomb_score + control_score - weakness_penalty
    };

    HandPlan {
        turns,
        bomb_count,
        straight_flush_count: sf_count,
        control_score,
        bomb_score,
        weakness_penalty,
        score,
        groups,
    }
}

fn generate_structural_moves(c: &Counts, level: Level) -> SmallVec<[StructMove; 24]> {
    let mut moves: SmallVec<[StructMove; 24]> = SmallVec::new();

    // 1. Straight flushes (0..=2 wilds) — highest priority!
    for (wi, &(ranks, _)) in STRAIGHT_WINDOWS.iter().enumerate() {
        for suit in SUITS {
            let mut missing = 0u8;
            for r in ranks {
                if c.by_rank_suit[r as usize][suit.idx()] == 0 {
                    missing += 1;
                }
            }
            if missing <= c.wilds && missing <= 2 {
                moves.push(StructMove::StraightFlush {
                    win_idx: wi,
                    suit,
                    wilds_used: missing,
                });
            }
        }
    }

    // 2. Wild-assisted bombs (3+1, 4+1, 5+1, 2+2, 3+2, 4+2) and natural bombs (>=4)
    for &r in &NATURAL_RANKS {
        let n = c.by_rank[r as usize];
        if n >= 4 {
            moves.push(StructMove::Bomb {
                rank: r,
                size: n,
                wilds_used: 0,
            });
            if c.wilds >= 1 && n <= 7 {
                moves.push(StructMove::Bomb {
                    rank: r,
                    size: n + 1,
                    wilds_used: 1,
                });
            }
            if c.wilds >= 2 && n <= 6 {
                moves.push(StructMove::Bomb {
                    rank: r,
                    size: n + 2,
                    wilds_used: 2,
                });
            }
        } else if n == 3 && c.wilds >= 1 {
            moves.push(StructMove::Bomb {
                rank: r,
                size: 4,
                wilds_used: 1,
            });
            if c.wilds >= 2 {
                moves.push(StructMove::Bomb {
                    rank: r,
                    size: 5,
                    wilds_used: 2,
                });
            }
        } else if n == 2 && c.wilds >= 2 && (rank_power(r, level) >= 12 || r == level) {
            moves.push(StructMove::Bomb {
                rank: r,
                size: 4,
                wilds_used: 2,
            });
        }
    }

    // 3. Plates (steel plates, 2 consecutive triples, 0..=1 wild)
    for (wi, &(ranks, _)) in PLATE_WINDOWS.iter().enumerate() {
        let mut missing = 0u8;
        let mut breaks_bomb = false;
        for r in ranks {
            let n = c.by_rank[r as usize];
            if n >= 4 {
                breaks_bomb = true;
            }
            if n < 3 {
                missing += 3 - n;
            }
        }
        if !breaks_bomb && missing <= c.wilds && missing <= 1 {
            moves.push(StructMove::Plate {
                win_idx: wi,
                wilds_used: missing,
            });
        }
    }

    // 4. Tubes (3 consecutive pairs, 0..=1 wild)
    for (wi, &(ranks, _)) in TUBE_WINDOWS.iter().enumerate() {
        let mut missing = 0u8;
        let mut breaks_bomb = false;
        for r in ranks {
            let n = c.by_rank[r as usize];
            if n >= 4 {
                breaks_bomb = true;
            }
            if n < 2 {
                missing += 2 - n;
            }
        }
        if !breaks_bomb && missing <= c.wilds && missing <= 1 {
            moves.push(StructMove::Tube {
                win_idx: wi,
                wilds_used: missing,
            });
        }
    }

    // 5. Straights (5 consecutive, 0..=1 wild)
    for (wi, &(ranks, _)) in STRAIGHT_WINDOWS.iter().enumerate() {
        let mut missing = 0u8;
        let mut heavy_breaks = 0u8;
        for r in ranks {
            let n = c.by_rank[r as usize];
            if n == 0 {
                missing += 1;
            } else if n >= 3 {
                heavy_breaks += 1;
            }
        }
        if missing <= c.wilds && missing <= 1 && heavy_breaks <= 1 {
            moves.push(StructMove::Straight {
                win_idx: wi,
                wilds_used: missing,
            });
        }
    }

    moves
}

fn apply_struct_move(c: &Counts, mv: StructMove, level: Level) -> Option<(Counts, PlanGroup)> {
    let mut next = c.clone();
    match mv {
        StructMove::StraightFlush {
            win_idx,
            suit,
            wilds_used,
        } => {
            if wilds_used > next.wilds {
                return None;
            }
            let (ranks, key) = STRAIGHT_WINDOWS[win_idx];
            let mut used_w = 0u8;
            for r in ranks {
                if next.by_rank_suit[r as usize][suit.idx()] > 0 {
                    next.take_rank_suit(r, suit, 1);
                } else {
                    used_w += 1;
                }
            }
            if used_w != wilds_used {
                return None;
            }
            next.wilds -= used_w;
            next.total_cards -= used_w;
            Some((
                next,
                PlanGroup {
                    combo_type: ComboType::StraightFlush,
                    key,
                    size: 5,
                    suit: Some(suit),
                    wilds_used: used_w,
                    label: combo_name_cn(ComboType::StraightFlush, key, 5, Some(suit)),
                },
            ))
        }
        StructMove::Bomb {
            rank,
            size,
            wilds_used,
        } => {
            let nat = size - wilds_used;
            if next.by_rank[rank as usize] < nat || wilds_used > next.wilds {
                return None;
            }
            next.take_rank(rank, nat);
            next.wilds -= wilds_used;
            next.total_cards -= wilds_used;
            let key = rank_power(rank, level);
            Some((
                next,
                PlanGroup {
                    combo_type: ComboType::Bomb,
                    key,
                    size,
                    suit: None,
                    wilds_used,
                    label: combo_name_cn(ComboType::Bomb, key, size, None),
                },
            ))
        }
        StructMove::Plate {
            win_idx,
            wilds_used,
        } => {
            if wilds_used > next.wilds {
                return None;
            }
            let (ranks, key) = PLATE_WINDOWS[win_idx];
            let mut used_w = 0u8;
            for r in ranks {
                let take = next.by_rank[r as usize].min(3);
                if take > 0 {
                    next.take_rank(r, take);
                }
                used_w += 3 - take;
            }
            if used_w > next.wilds {
                return None;
            }
            next.wilds -= used_w;
            next.total_cards -= used_w;
            Some((
                next,
                PlanGroup {
                    combo_type: ComboType::Plate,
                    key,
                    size: 6,
                    suit: None,
                    wilds_used: used_w,
                    label: combo_name_cn(ComboType::Plate, key, 6, None),
                },
            ))
        }
        StructMove::Tube {
            win_idx,
            wilds_used,
        } => {
            if wilds_used > next.wilds {
                return None;
            }
            let (ranks, key) = TUBE_WINDOWS[win_idx];
            let mut used_w = 0u8;
            for r in ranks {
                let take = next.by_rank[r as usize].min(2);
                if take > 0 {
                    next.take_rank(r, take);
                }
                used_w += 2 - take;
            }
            if used_w > next.wilds {
                return None;
            }
            next.wilds -= used_w;
            next.total_cards -= used_w;
            Some((
                next,
                PlanGroup {
                    combo_type: ComboType::Tube,
                    key,
                    size: 6,
                    suit: None,
                    wilds_used: used_w,
                    label: combo_name_cn(ComboType::Tube, key, 6, None),
                },
            ))
        }
        StructMove::Straight {
            win_idx,
            wilds_used,
        } => {
            if wilds_used > next.wilds {
                return None;
            }
            let (ranks, key) = STRAIGHT_WINDOWS[win_idx];
            let mut used_w = 0u8;
            for r in ranks {
                if next.by_rank[r as usize] > 0 {
                    next.take_rank(r, 1);
                } else {
                    used_w += 1;
                }
            }
            if used_w > next.wilds {
                return None;
            }
            next.wilds -= used_w;
            next.total_cards -= used_w;
            Some((
                next,
                PlanGroup {
                    combo_type: ComboType::Straight,
                    key,
                    size: 5,
                    suit: None,
                    wilds_used: used_w,
                    label: combo_name_cn(ComboType::Straight, key, 5, None),
                },
            ))
        }
    }
}

/// Optimal wildcard-aware hand decomposition via bounded branch-and-bound DFS.
pub fn decompose_hand(hand: &[CardId], level: Level) -> HandPlan {
    if hand.is_empty() {
        return HandPlan {
            turns: 0,
            bomb_count: 0,
            straight_flush_count: 0,
            control_score: 0.0,
            bomb_score: 0.0,
            weakness_penalty: 0.0,
            score: 1000.0,
            groups: Vec::new(),
        };
    }

    let mut counts = Counts::from_hand(hand, level);
    let mut base_extracted: Vec<PlanGroup> = Vec::new();

    // Always extract Joker Bomb (4 jokers) immediately — strictly dominant.
    if counts.by_rank[SMALL_JOKER as usize] == 2 && counts.by_rank[BIG_JOKER as usize] == 2 {
        counts.take_rank(SMALL_JOKER, 2);
        counts.take_rank(BIG_JOKER, 2);
        base_extracted.push(PlanGroup {
            combo_type: ComboType::JokerBomb,
            key: BIG_JOKER,
            size: 4,
            suit: None,
            wilds_used: 0,
            label: "天王炸".to_string(),
        });
    }

    let mut best = eval_residual(&counts, level, &base_extracted);
    let mut nodes_left = 96usize;

    fn dfs(
        c: &Counts,
        level: Level,
        extracted: &mut Vec<PlanGroup>,
        best: &mut HandPlan,
        nodes_left: &mut usize,
        depth: u8,
    ) {
        if *nodes_left == 0 || depth >= 5 {
            return;
        }
        let moves = generate_structural_moves(c, level);
        // Limit branching factor to top candidates per level for deterministic microsecond speed
        let limit = if depth == 0 { 10 } else { 6 };
        for mv in moves.into_iter().take(limit) {
            if *nodes_left == 0 {
                break;
            }
            if let Some((next_c, group)) = apply_struct_move(c, mv, level) {
                *nodes_left -= 1;
                extracted.push(group);
                let plan = eval_residual(&next_c, level, extracted);
                if plan.score > best.score {
                    *best = plan;
                }
                dfs(&next_c, level, extracted, best, nodes_left, depth + 1);
                extracted.pop();
            }
        }
    }

    dfs(
        &counts,
        level,
        &mut base_extracted,
        &mut best,
        &mut nodes_left,
        0,
    );
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wildcard_forms_straight_flush() {
        // Level = 5 -> ♥5 is wild (card id = 13 + 3 = 16).
        // Hand: ♠6, ♠7, ♠8, ♠9 + ♥5 (wild) -> should form ♠5-9 or ♠6-10 StraightFlush in 1 turn!
        let hand = vec![4, 5, 6, 7, 16]; // ♠6(4), ♠7(5), ♠8(6), ♠9(7), ♥5(16)
        let plan = decompose_hand(&hand, 5);
        assert_eq!(plan.turns, 1, "should finish in 1 turn: {:?}", plan);
        assert_eq!(plan.straight_flush_count, 1);
        assert_eq!(plan.bomb_count, 1);
    }

    #[test]
    fn wildcard_completes_bomb() {
        // Level = 2 -> ♥2 is wild (id = 13).
        // Hand: three Aces (12, 25, 38) + ♥2 (13) -> 4-bomb of Aces in 1 turn!
        let hand = vec![12, 25, 38, 13];
        let plan = decompose_hand(&hand, 2);
        assert_eq!(plan.turns, 1);
        assert_eq!(plan.bomb_count, 1);
    }
}
