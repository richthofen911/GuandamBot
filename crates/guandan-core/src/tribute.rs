use crate::cards::{card_power, card_rank, is_joker_rank, is_wild, CardId, Level};
use crate::config::{DoubleTributeTie, DoubleTributeTieLeader, RulesConfig};
use crate::levels::next_seat;
use crate::types::{PaidTribute, Seat, TributeKind, TributeLink};

pub fn valid_tribute_cards(hand: &[CardId], level: Level) -> Vec<CardId> {
    let mut max_p = 0u8;
    let mut found = false;
    for &id in hand {
        if is_wild(id, level) {
            continue;
        }
        let p = card_power(id, level);
        if !found || p > max_p {
            max_p = p;
            found = true;
        }
    }
    if !found {
        return Vec::new();
    }
    hand.iter()
        .copied()
        .filter(|&id| !is_wild(id, level) && card_power(id, level) == max_p)
        .collect()
}

pub fn valid_return_cards(hand: &[CardId], level: Level, cfg: &RulesConfig) -> Vec<CardId> {
    let ok: Vec<CardId> = hand
        .iter()
        .copied()
        .filter(|&id| {
            let r = card_rank(id);
            if is_joker_rank(r) {
                return false;
            }
            if r > cfg.return_max_rank {
                return false;
            }
            if is_wild(id, level) {
                return false;
            }
            if r == level && !cfg.return_allow_level_card {
                return false;
            }
            true
        })
        .collect();
    if !ok.is_empty() {
        return ok;
    }
    let non_wild: Vec<CardId> = hand.iter().copied().filter(|&id| !is_wild(id, level)).collect();
    let pool = if !non_wild.is_empty() {
        &non_wild[..]
    } else {
        hand
    };
    let min_p = pool
        .iter()
        .map(|&id| card_power(id, level))
        .min()
        .unwrap_or(0);
    pool.iter()
        .copied()
        .filter(|&id| card_power(id, level) == min_p)
        .collect()
}

pub fn assign_tribute(
    kind: TributeKind,
    paid: &[PaidTribute],
    receivers: &[Seat],
    payers_in_order: &[Seat],
    level: Level,
    cfg: &RulesConfig,
) -> Vec<TributeLink> {
    if kind == TributeKind::Single {
        let p = &paid[0];
        return vec![TributeLink {
            from: p.from,
            to: receivers[0],
            card: p.card,
            return_card: None,
        }];
    }
    let mut sorted = paid.to_vec();
    sorted.sort_by_key(|x| {
        payers_in_order
            .iter()
            .position(|&s| s == x.from)
            .unwrap_or(99)
    });
    let a = &sorted[0];
    let b = &sorted[1];
    let pa = card_power(a.card, level);
    let pb = card_power(b.card, level);
    let pairs: [(&PaidTribute, Seat); 2] = if pa > pb {
        [(a, receivers[0]), (b, receivers[1])]
    } else if pb > pa {
        [(b, receivers[0]), (a, receivers[1])]
    } else if cfg.double_tribute_tie == DoubleTributeTie::Clockwise {
        [(a, next_seat(a.from)), (b, next_seat(b.from))]
    } else {
        [(a, receivers[0]), (b, receivers[1])]
    };
    pairs
        .into_iter()
        .map(|(p, to)| TributeLink {
            from: p.from,
            to,
            card: p.card,
            return_card: None,
        })
        .collect()
}

pub fn leader_after_tribute(
    kind: TributeKind,
    links: &[TributeLink],
    prev_finish_order: &[Seat],
    level: Level,
    cfg: &RulesConfig,
) -> Seat {
    if kind == TributeKind::Single {
        return links[0].from;
    }
    let x = &links[0];
    let y = &links[1];
    let px = card_power(x.card, level);
    let py = card_power(y.card, level);
    if px != py {
        return if px > py { x.from } else { y.from };
    }
    match cfg.double_tribute_tie_leader {
        DoubleTributeTieLeader::HeadNext => next_seat(prev_finish_order[0]),
        DoubleTributeTieLeader::Third => prev_finish_order[2],
    }
}
