use smallvec::SmallVec;

use crate::cards::{
    card_of, card_rank, card_suit_opt, is_joker_rank, is_wild, rank_power, CardId, CardSuit, Level,
    Rank, Suit, BIG_JOKER, NATURAL_RANKS, SMALL_JOKER, SUITS,
};
use crate::config::RulesConfig;
use crate::types::{Combo, ComboType, Play, WildAssignment};

/// Bomb tier: 4-bomb=1, 5-bomb=2, straightFlush=3, 6..10-bomb=4..8, jokerBomb=9, non-bomb=0.
#[inline]
pub const fn bomb_tier(c: &Combo) -> u8 {
    match c.combo_type {
        ComboType::Bomb => {
            if c.size <= 5 {
                c.size - 3
            } else {
                c.size - 2
            }
        }
        ComboType::StraightFlush => 3,
        ComboType::JokerBomb => 9,
        _ => 0,
    }
}

#[inline]
pub const fn is_bomb(c: &Combo) -> bool {
    bomb_tier(c) > 0
}

#[inline]
pub const fn beats(a: &Combo, b: &Combo) -> bool {
    let ta = bomb_tier(a);
    let tb = bomb_tier(b);
    if ta > 0 || tb > 0 {
        if ta != tb {
            return ta > tb;
        }
        return a.key > b.key;
    }
    if !matches!(
        (a.combo_type, b.combo_type),
        (ComboType::Single, ComboType::Single)
            | (ComboType::Pair, ComboType::Pair)
            | (ComboType::Triple, ComboType::Triple)
            | (ComboType::FullHouse, ComboType::FullHouse)
            | (ComboType::Straight, ComboType::Straight)
            | (ComboType::Tube, ComboType::Tube)
            | (ComboType::Plate, ComboType::Plate)
    ) {
        return false;
    }
    a.size == b.size && a.key > b.key
}

/// Precomputed sequence windows: (ranks, key).
/// A as 1 is represented as rank 14 in position 0, with key = start + len - 1.
pub const STRAIGHT_WINDOWS: [([Rank; 5], u8); 10] = [
    ([14, 2, 3, 4, 5], 5),
    ([2, 3, 4, 5, 6], 6),
    ([3, 4, 5, 6, 7], 7),
    ([4, 5, 6, 7, 8], 8),
    ([5, 6, 7, 8, 9], 9),
    ([6, 7, 8, 9, 10], 10),
    ([7, 8, 9, 10, 11], 11),
    ([8, 9, 10, 11, 12], 12),
    ([9, 10, 11, 12, 13], 13),
    ([10, 11, 12, 13, 14], 14),
];

pub const TUBE_WINDOWS: [([Rank; 3], u8); 12] = [
    ([14, 2, 3], 3),
    ([2, 3, 4], 4),
    ([3, 4, 5], 5),
    ([4, 5, 6], 6),
    ([5, 6, 7], 7),
    ([6, 7, 8], 8),
    ([7, 8, 9], 9),
    ([8, 9, 10], 10),
    ([9, 10, 11], 11),
    ([10, 11, 12], 12),
    ([11, 12, 13], 13),
    ([12, 13, 14], 14),
];

pub const PLATE_WINDOWS: [([Rank; 2], u8); 13] = [
    ([14, 2], 2),
    ([2, 3], 3),
    ([3, 4], 4),
    ([4, 5], 5),
    ([5, 6], 6),
    ([6, 7], 7),
    ([7, 8], 8),
    ([8, 9], 9),
    ([9, 10], 10),
    ([10, 11], 11),
    ([11, 12], 12),
    ([12, 13], 13),
    ([13, 14], 14),
];

/// Fast stack-allocated hand index (zero heap allocations for normal hands).
pub struct HandIndex {
    pub wilds: SmallVec<[CardId; 2]>,
    /// Indexed by rank (0..=17); entries sorted ascending by CardId.
    pub by_rank: [SmallVec<[CardId; 8]>; 18],
    /// Indexed by [rank][suit_idx] for natural ranks 2..=14.
    pub by_rank_suit: [[SmallVec<[CardId; 2]>; 4]; 15],
}

impl HandIndex {
    pub fn build(hand: &[CardId], level: Level) -> Self {
        let mut sorted: SmallVec<[CardId; 28]> = SmallVec::from_slice(hand);
        sorted.sort_unstable();

        let mut wilds = SmallVec::new();
        let mut by_rank: [SmallVec<[CardId; 8]>; 18] = Default::default();
        let mut by_rank_suit: [[SmallVec<[CardId; 2]>; 4]; 15] = Default::default();

        for id in sorted {
            if is_wild(id, level) {
                wilds.push(id);
                continue;
            }
            let r = card_rank(id);
            by_rank[r as usize].push(id);
            if let Some(s) = card_suit_opt(id) {
                by_rank_suit[r as usize][s.idx()].push(id);
            }
        }
        Self {
            wilds,
            by_rank,
            by_rank_suit,
        }
    }
}

#[inline]
fn all_same_suit_concrete(cards: &[CardId], assignments: &[WildAssignment]) -> bool {
    let mut first: Option<CardSuit> = None;
    for &id in cards {
        let s = if let Some(a) = assignments.iter().find(|x| x.card_id == id) {
            CardSuit::from(a.suit)
        } else {
            card_of(id).suit
        };
        match first {
            None => first = Some(s),
            Some(f) if f != s => return false,
            _ => {}
        }
    }
    first.is_some()
}

pub fn sort_plays(plays: &mut [Play]) {
    plays.sort_by(|a, b| {
        bomb_tier(&a.combo)
            .cmp(&bomb_tier(&b.combo))
            .then_with(|| a.combo.combo_type.type_order().cmp(&b.combo.combo_type.type_order()))
            .then_with(|| a.combo.key.cmp(&b.combo.key))
            .then_with(|| a.wild_assignments.len().cmp(&b.wild_assignments.len()))
    });
}

/// Fast legal move generator with 100% parity with `guandancomp`'s `generatePlays`.
pub fn generate_plays(
    hand: &[CardId],
    level: Level,
    cfg: &RulesConfig,
    to_beat: Option<&Combo>,
) -> Vec<Play> {
    let hand_len = hand.len();
    if hand_len == 0 {
        return Vec::new();
    }
    let idx = HandIndex::build(hand, level);
    let n_wilds = idx.wilds.len();
    let mut out = Vec::with_capacity(64);

    let max_size = hand_len.min(10);
    let mut sizes: SmallVec<[usize; 10]> = SmallVec::new();
    if let Some(tb) = to_beat {
        if !is_bomb(tb) {
            sizes.push(tb.size as usize);
        }
    }
    for s in 4..=max_size {
        if !sizes.contains(&s) {
            sizes.push(s);
        }
    }
    if to_beat.is_none() {
        for s in 1..=3.min(max_size) {
            if !sizes.contains(&s) {
                sizes.push(s);
            }
        }
    }

    let can_emit = |combo: &Combo| -> bool {
        match to_beat {
            None => true,
            Some(tb) => {
                if !is_bomb(tb) && !is_bomb(combo) && combo.size != tb.size {
                    return false;
                }
                beats(combo, tb)
            }
        }
    };

    for size in sizes {
        if size > hand_len {
            continue;
        }
        // 1. Same-rank combos (single, pair, triple, bomb 4..=10)
        if (1..=10).contains(&size) {
            let combo_type = match size {
                1 => ComboType::Single,
                2 => ComboType::Pair,
                3 => ComboType::Triple,
                _ => ComboType::Bomb,
            };
            for r in NATURAL_RANKS {
                let combo = Combo {
                    combo_type,
                    key: rank_power(r, level),
                    size: size as u8,
                    suit: None,
                };
                if !can_emit(&combo) {
                    continue;
                }
                let pool = &idx.by_rank[r as usize];
                let take = pool.len().min(size);
                let deficit = size - take;
                if deficit > n_wilds {
                    continue;
                }
                if deficit == size && r != level {
                    continue;
                }
                let mut cards = Vec::with_capacity(size);
                cards.extend_from_slice(&pool[..take]);
                let mut wild_assignments = Vec::with_capacity(deficit);
                for wi in 0..deficit {
                    let wid = idx.wilds[wi];
                    cards.push(wid);
                    wild_assignments.push(WildAssignment {
                        card_id: wid,
                        rank: r,
                        suit: Suit::H,
                    });
                }
                out.push(Play {
                    cards,
                    combo,
                    wild_assignments,
                });
            }
            if size <= 2 {
                for jr in [SMALL_JOKER, BIG_JOKER] {
                    let combo = Combo {
                        combo_type,
                        key: rank_power(jr, level),
                        size: size as u8,
                        suit: None,
                    };
                    if !can_emit(&combo) {
                        continue;
                    }
                    let pool = &idx.by_rank[jr as usize];
                    if pool.len() >= size {
                        out.push(Play {
                            cards: pool[..size].to_vec(),
                            combo,
                            wild_assignments: Vec::new(),
                        });
                    }
                }
            }
        }

        // 2. Joker bomb (size == 4)
        if size == 4 {
            let combo = Combo {
                combo_type: ComboType::JokerBomb,
                key: BIG_JOKER,
                size: 4,
                suit: None,
            };
            if can_emit(&combo)
                && idx.by_rank[SMALL_JOKER as usize].len() >= 2
                && idx.by_rank[BIG_JOKER as usize].len() >= 2
            {
                let mut cards = Vec::with_capacity(4);
                cards.extend_from_slice(&idx.by_rank[SMALL_JOKER as usize][..2]);
                cards.extend_from_slice(&idx.by_rank[BIG_JOKER as usize][..2]);
                out.push(Play {
                    cards,
                    combo,
                    wild_assignments: Vec::new(),
                });
            }
        }

        // 3. Size == 5: fullHouse, straight, straightFlush
        if size == 5 {
            // FullHouse
            let mut pair_ranks: SmallVec<[Rank; 15]> = SmallVec::from_slice(&NATURAL_RANKS);
            if cfg.joker_pair_in_full_house {
                pair_ranks.push(SMALL_JOKER);
                pair_ranks.push(BIG_JOKER);
            }
            for tr in NATURAL_RANKS {
                let combo = Combo {
                    combo_type: ComboType::FullHouse,
                    key: rank_power(tr, level),
                    size: 5,
                    suit: None,
                };
                if !can_emit(&combo) {
                    continue;
                }
                let t_pool = &idx.by_rank[tr as usize];
                let t_take = t_pool.len().min(3);
                let t_def = 3 - t_take;
                if t_def > n_wilds || (t_def == 3 && tr != level) {
                    continue;
                }
                let rem_wilds = n_wilds - t_def;

                for &pr in &pair_ranks {
                    if pr == tr && !cfg.full_house_same_rank {
                        continue;
                    }
                    let p_pool = &idx.by_rank[pr as usize];
                    let p_avail = if pr == tr {
                        &p_pool[t_take..]
                    } else {
                        &p_pool[..]
                    };
                    let p_take = p_avail.len().min(2);
                    let p_def = 2 - p_take;
                    if p_def > rem_wilds {
                        continue;
                    }
                    if p_def > 0 && is_joker_rank(pr) {
                        continue;
                    }
                    if p_def == 2 && pr != level {
                        continue;
                    }
                    let mut cards = Vec::with_capacity(5);
                    cards.extend_from_slice(&t_pool[..t_take]);
                    cards.extend_from_slice(&p_avail[..p_take]);
                    let mut wild_assignments = Vec::with_capacity(t_def + p_def);
                    let mut wi = 0;
                    for _ in 0..t_def {
                        let wid = idx.wilds[wi];
                        wi += 1;
                        cards.push(wid);
                        wild_assignments.push(WildAssignment {
                            card_id: wid,
                            rank: tr,
                            suit: Suit::H,
                        });
                    }
                    for _ in 0..p_def {
                        let wid = idx.wilds[wi];
                        wi += 1;
                        cards.push(wid);
                        wild_assignments.push(WildAssignment {
                            card_id: wid,
                            rank: pr,
                            suit: Suit::H,
                        });
                    }
                    out.push(Play {
                        cards,
                        combo,
                        wild_assignments,
                    });
                }
            }

            // Straight & StraightFlush
            for &(ranks, key) in &STRAIGHT_WINDOWS {
                // Straight
                let s_combo = Combo {
                    combo_type: ComboType::Straight,
                    key,
                    size: 5,
                    suit: None,
                };
                if can_emit(&s_combo) {
                    let mut cards = Vec::with_capacity(5);
                    let mut deficits: SmallVec<[Rank; 2]> = SmallVec::new();
                    let mut ok = true;
                    for r in ranks {
                        let pool = &idx.by_rank[r as usize];
                        if !pool.is_empty() {
                            cards.push(pool[0]);
                        } else if deficits.len() < n_wilds {
                            deficits.push(r);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        let mut wild_assignments = Vec::with_capacity(deficits.len());
                        for (wi, r) in deficits.into_iter().enumerate() {
                            let wid = idx.wilds[wi];
                            cards.push(wid);
                            wild_assignments.push(WildAssignment {
                                card_id: wid,
                                rank: r,
                                suit: Suit::H,
                            });
                        }
                        if cfg.straight_flush_as_straight
                            || !all_same_suit_concrete(&cards, &wild_assignments)
                        {
                            out.push(Play {
                                cards,
                                combo: s_combo,
                                wild_assignments,
                            });
                        }
                    }
                }

                // StraightFlush for each suit
                for suit in SUITS {
                    let sf_combo = Combo {
                        combo_type: ComboType::StraightFlush,
                        key,
                        size: 5,
                        suit: Some(suit),
                    };
                    if !can_emit(&sf_combo) {
                        continue;
                    }
                    let mut cards = Vec::with_capacity(5);
                    let mut deficits: SmallVec<[Rank; 2]> = SmallVec::new();
                    let mut ok = true;
                    for r in ranks {
                        let pool = &idx.by_rank_suit[r as usize][suit.idx()];
                        if !pool.is_empty() {
                            cards.push(pool[0]);
                        } else if deficits.len() < n_wilds {
                            deficits.push(r);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        let mut wild_assignments = Vec::with_capacity(deficits.len());
                        for (wi, r) in deficits.into_iter().enumerate() {
                            let wid = idx.wilds[wi];
                            cards.push(wid);
                            wild_assignments.push(WildAssignment {
                                card_id: wid,
                                rank: r,
                                suit,
                            });
                        }
                        out.push(Play {
                            cards,
                            combo: sf_combo,
                            wild_assignments,
                        });
                    }
                }
            }
        }

        // 4. Size == 6: tube (3 consecutive pairs), plate (2 consecutive triples)
        if size == 6 {
            for &(ranks, key) in &TUBE_WINDOWS {
                let combo = Combo {
                    combo_type: ComboType::Tube,
                    key,
                    size: 6,
                    suit: None,
                };
                if !can_emit(&combo) {
                    continue;
                }
                let mut cards = Vec::with_capacity(6);
                let mut deficits: SmallVec<[Rank; 2]> = SmallVec::new();
                let mut ok = true;
                for r in ranks {
                    let pool = &idx.by_rank[r as usize];
                    let take = pool.len().min(2);
                    cards.extend_from_slice(&pool[..take]);
                    let d = 2 - take;
                    if deficits.len() + d > n_wilds {
                        ok = false;
                        break;
                    }
                    for _ in 0..d {
                        deficits.push(r);
                    }
                }
                if ok {
                    let mut wild_assignments = Vec::with_capacity(deficits.len());
                    for (wi, r) in deficits.into_iter().enumerate() {
                        let wid = idx.wilds[wi];
                        cards.push(wid);
                        wild_assignments.push(WildAssignment {
                            card_id: wid,
                            rank: r,
                            suit: Suit::H,
                        });
                    }
                    out.push(Play {
                        cards,
                        combo,
                        wild_assignments,
                    });
                }
            }

            for &(ranks, key) in &PLATE_WINDOWS {
                let combo = Combo {
                    combo_type: ComboType::Plate,
                    key,
                    size: 6,
                    suit: None,
                };
                if !can_emit(&combo) {
                    continue;
                }
                let mut cards = Vec::with_capacity(6);
                let mut deficits: SmallVec<[Rank; 2]> = SmallVec::new();
                let mut ok = true;
                for r in ranks {
                    let pool = &idx.by_rank[r as usize];
                    let take = pool.len().min(3);
                    cards.extend_from_slice(&pool[..take]);
                    let d = 3 - take;
                    if deficits.len() + d > n_wilds {
                        ok = false;
                        break;
                    }
                    for _ in 0..d {
                        deficits.push(r);
                    }
                }
                if ok {
                    let mut wild_assignments = Vec::with_capacity(deficits.len());
                    for (wi, r) in deficits.into_iter().enumerate() {
                        let wid = idx.wilds[wi];
                        cards.push(wid);
                        wild_assignments.push(WildAssignment {
                            card_id: wid,
                            rank: r,
                            suit: Suit::H,
                        });
                    }
                    out.push(Play {
                        cards,
                        combo,
                        wild_assignments,
                    });
                }
            }
        }
    }

    sort_plays(&mut out);
    out
}
