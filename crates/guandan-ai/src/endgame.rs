use std::time::Instant;

use guandan_core::{
    bomb_tier, generate_plays, is_bomb, team_of, AIDecision, CardBitset, GameAction, GameState,
    Phase, Play, Seat,
};

use crate::rollout::evaluate_state_fast;

const TT_SIZE: usize = 16384; // Power of 2, per-thread stack/heap small table

#[derive(Clone, Copy, PartialEq, Eq)]
enum Bound {
    Empty,
    Exact,
    Lower,
    Upper,
}

#[derive(Clone, Copy)]
struct TTEntry {
    hash: u64,
    depth: u8,
    bound: Bound,
    score: f32,
}

impl Default for TTEntry {
    fn default() -> Self {
        Self {
            hash: 0,
            depth: 0,
            bound: Bound::Empty,
            score: 0.0,
        }
    }
}

pub struct EndgameSolver {
    tt: Vec<TTEntry>,
    pub nodes: u64,
    node_limit: u64,
    deadline: Instant,
    aborted: bool,
}

impl EndgameSolver {
    pub fn new(node_limit: u64, deadline: Instant) -> Self {
        Self {
            tt: vec![TTEntry::default(); TT_SIZE],
            nodes: 0,
            node_limit,
            deadline,
            aborted: false,
        }
    }

    pub fn solve_after_move(
        &mut self,
        world: &GameState,
        root_seat: Seat,
        decision: &AIDecision,
        max_depth: u8,
    ) -> Option<f32> {
        let mut next = world.clone();
        if next
            .apply_action(GameAction::from_decision(root_seat, decision.clone()))
            .is_err()
        {
            return None;
        }
        self.aborted = false;
        let val = self.alphabeta(&next, root_seat, max_depth, -10.0, 10.0);
        if self.aborted {
            // Even if node-capped, val is a valid heuristic/partial estimate; only discard on hard deadline
            if Instant::now() >= self.deadline {
                return None;
            }
        }
        Some(val)
    }

    fn alphabeta(
        &mut self,
        state: &GameState,
        root_seat: Seat,
        depth: u8,
        mut alpha: f32,
        mut beta: f32,
    ) -> f32 {
        self.nodes += 1;
        if (self.nodes & 255) == 0 {
            if self.nodes >= self.node_limit || Instant::now() >= self.deadline {
                self.aborted = true;
                return evaluate_state_fast(state, root_seat);
            }
        }

        if state.phase != Phase::Playing || depth == 0 {
            return evaluate_state_fast(state, root_seat);
        }

        let Some(actor) = state.turn else {
            return evaluate_state_fast(state, root_seat);
        };

        let hash = state_hash(state);
        let tt_idx = (hash as usize) & (TT_SIZE - 1);
        let entry = self.tt[tt_idx];
        if entry.bound != Bound::Empty && entry.hash == hash && entry.depth >= depth {
            match entry.bound {
                Bound::Exact => return entry.score,
                Bound::Lower => {
                    if entry.score > alpha {
                        alpha = entry.score;
                    }
                }
                Bound::Upper => {
                    if entry.score < beta {
                        beta = entry.score;
                    }
                }
                Bound::Empty => {}
            }
            if alpha >= beta {
                return entry.score;
            }
        }

        let maximizing = team_of(actor) == team_of(root_seat);
        let moves = ordered_endgame_moves(state, actor);
        if moves.is_empty() {
            return evaluate_state_fast(state, root_seat);
        }

        let orig_alpha = alpha;
        let orig_beta = beta;
        let mut best = if maximizing { -10.0f32 } else { 10.0f32 };

        for mv in moves {
            let mut next = state.clone();
            if next
                .apply_action(GameAction::from_decision(actor, mv))
                .is_err()
            {
                continue;
            }
            let score = self.alphabeta(&next, root_seat, depth - 1, alpha, beta);
            if maximizing {
                if score > best {
                    best = score;
                }
                if best > alpha {
                    alpha = best;
                }
            } else {
                if score < best {
                    best = score;
                }
                if best < beta {
                    beta = best;
                }
            }
            if alpha >= beta || self.aborted {
                break;
            }
        }

        if !self.aborted {
            let bound = if best <= orig_alpha {
                Bound::Upper
            } else if best >= orig_beta {
                Bound::Lower
            } else {
                Bound::Exact
            };
            self.tt[tt_idx] = TTEntry {
                hash,
                depth,
                bound,
                score: best,
            };
        }

        best
    }
}

fn ordered_endgame_moves(state: &GameState, seat: Seat) -> Vec<AIDecision> {
    let hand = &state.hands[seat as usize];
    let to_beat = state
        .trick
        .as_ref()
        .and_then(|t| t.last_play.as_ref())
        .map(|lp| &lp.play.combo);
    let mut plays = generate_plays(hand, state.level, &state.config, to_beat);

    // Move ordering: 1-turn finish first, then largest shedding moves, then bombs, lowest key
    plays.sort_by_key(|p| move_order_key(p, hand.len()));

    // Cap internal branching factor so Alpha-Beta reaches deep endgame lines cleanly
    let max_plays = if hand.len() <= 6 { 14 } else { 10 };
    plays.truncate(max_plays);

    let mut out: Vec<AIDecision> = plays
        .into_iter()
        .map(|play| AIDecision::Play { play })
        .collect();
    if to_beat.is_some() {
        out.push(AIDecision::Pass);
    }
    out
}

#[inline]
fn move_order_key(p: &Play, hand_len: usize) -> (u8, u8, u8, u8) {
    if p.cards.len() == hand_len {
        return (0, 0, 0, 0); // Immediate win!
    }
    if is_bomb(&p.combo) {
        return (2, bomb_tier(&p.combo), p.wild_assignments.len() as u8, p.combo.key);
    }
    // Larger multi-card combos first (invert size)
    (
        1,
        10u8.saturating_sub(p.combo.size),
        p.wild_assignments.len() as u8,
        p.combo.key,
    )
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

fn state_hash(state: &GameState) -> u64 {
    let mut h = 0x517cc1b727220a95u64;
    for s in 0..4usize {
        let bits = CardBitset::from_slice(&state.hands[s]).0;
        let lo = bits as u64;
        let hi = (bits >> 64) as u64;
        h = mix64(h ^ lo.wrapping_add((s as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15)));
        h = mix64(h ^ hi);
    }
    let turn_bits = state.turn.unwrap_or(9) as u64;
    let fo_bits = state
        .finish_order
        .iter()
        .enumerate()
        .fold(0u64, |acc, (i, &s)| acc | ((s as u64 + 1) << (i * 4)));
    h = mix64(h ^ (turn_bits << 24) ^ fo_bits);

    if let Some(tr) = &state.trick {
        if let Some(lp) = &tr.last_play {
            let lp_bits = (lp.seat as u64)
                | ((lp.play.combo.combo_type.type_order() as u64) << 4)
                | ((lp.play.combo.size as u64) << 8)
                | ((lp.play.combo.key as u64) << 16)
                | ((bomb_tier(&lp.play.combo) as u64) << 24);
            h = mix64(h ^ lp_bits);
        }
        let pass_mask = tr
            .passed
            .iter()
            .fold(0u64, |acc, &s| acc | (1u64 << (s as u64)));
        h = mix64(h ^ (pass_mask << 32));
    }
    h
}
