use std::time::{Duration, Instant};

use rand::rngs::SmallRng;
use rand::SeedableRng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use guandan_core::{
    generate_plays, is_bomb, team_of, AIDecision, GameAction, GameState, Phase, PlayerView, Seat,
};

use crate::belief::{BeliefModel, BeliefSummary};
use crate::decomposer::decompose_hand;
use crate::endgame::EndgameSolver;
use crate::evaluator::{combo_name_cn, decide_fast, CandidateEval, ThinkingReport};
use crate::features::{encode_policy_features, POLICY_IN_DIM, POLICY_MAX_CANDS};
use crate::nn::{is_value_net_active, predict_policy_logit};
use crate::rollout::{evaluate_state, fast_rollout_decision, rollout_to_value};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SearchStats {
    pub mode: String,
    pub worlds_sampled: usize,
    pub total_simulations: u64,
    pub belief: BeliefSummary,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SearchDecideResponse {
    pub decision: Option<AIDecision>,
    pub thinking: Option<ThinkingReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub search: Option<SearchStats>,
}

pub(crate) struct RootCandidate {
    pub decision: AIDecision,
    pub label: String,
    pub prior_score: f32,
    pub policy_prob: f32,
    pub policy_feat: [f32; POLICY_IN_DIM],
    pub turns_after: u8,
    pub bombs_after: u8,
}

#[derive(Default, Clone)]
struct CandidateAgg {
    sum_val: f64,
    wins: u64,
    double_ups: u64,
    samples: u64,
}

impl CandidateAgg {
    fn merge(&mut self, other: &Self) {
        self.sum_val += other.sum_val;
        self.wins += other.wins;
        self.double_ups += other.double_ups;
        self.samples += other.samples;
    }

    fn avg(&self) -> f64 {
        if self.samples == 0 {
            -10.0
        } else {
            self.sum_val / (self.samples as f64)
        }
    }
}

/// Phase 2 entry point: adaptive multi-core PIMC-MCTS + Endgame Alpha-Beta solver.
pub fn decide_with_search(view: &PlayerView, budget_ms: u64) -> SearchDecideResponse {
    let start = Instant::now();
    if view.my_duty.is_none() {
        return SearchDecideResponse {
            decision: None,
            thinking: None,
            search: None,
        };
    }

    // Tribute & Return phases are handled directly by our wildcard-aware optimal decomposer
    if view.phase != Phase::Playing || budget_ms == 0 {
        let fast = decide_fast(view);
        return SearchDecideResponse {
            decision: fast.decision,
            thinking: fast.thinking,
            search: None,
        };
    }

    let to_beat = view
        .trick
        .as_ref()
        .and_then(|t| t.last_play.as_ref())
        .map(|lp| &lp.play.combo);
    let plays = generate_plays(&view.my_hand, view.level, &view.config, to_beat);

    // Instant trivial decisions (0 plays -> Pass; 1-turn finish -> Win immediately!)
    if plays.is_empty() {
        let fast = decide_fast(view);
        return SearchDecideResponse {
            decision: fast.decision,
            thinking: fast.thinking,
            search: None,
        };
    }
    if let Some(win_play) = plays.iter().find(|p| p.cards.len() == view.my_hand.len()) {
        let before = decompose_hand(&view.my_hand, view.level);
        let label = combo_name_cn(
            win_play.combo.combo_type,
            win_play.combo.key,
            win_play.combo.size,
            win_play.combo.suit,
        );
        return SearchDecideResponse {
            decision: Some(AIDecision::Play {
                play: win_play.clone(),
            }),
            thinking: Some(ThinkingReport {
                phase: "playing".to_string(),
                hand_plan: before,
                top_candidates: vec![CandidateEval {
                    label: label.clone(),
                    score: 1000.0,
                    turns_after: 0,
                    bombs_after: 0,
                    reason: "一手走完！".to_string(),
                }],
                summary: format!("直接出 {} 一手走完！", label),
                elapsed_us: start.elapsed().as_micros() as u64,
            }),
            search: None,
        };
    }
    if plays.len() == 1 && to_beat.is_none() {
        let fast = decide_fast(view);
        return SearchDecideResponse {
            decision: fast.decision,
            thinking: fast.thinking,
            search: None,
        };
    }

    // 2v2 tactical discipline: if partner is leading and we can't finish in 1 move (checked above),
    // pass unless an opponent is at <= 2 cards and partner led a low single/pair.
    let last_seat = view
        .trick
        .as_ref()
        .and_then(|t| t.last_play.as_ref())
        .map(|lp| lp.seat);
    let partner_leads = last_seat
        .map(|s| team_of(s) == team_of(view.seat))
        .unwrap_or(false);
    let opp1 = (view.seat + 1) % 4;
    let opp2 = (view.seat + 3) % 4;
    let min_opp_cards = [view.hand_counts[opp1 as usize], view.hand_counts[opp2 as usize]]
        .into_iter()
        .filter(|&n| n > 0)
        .min()
        .unwrap_or(27);
    if partner_leads && min_opp_cards > 2 {
        let before = decompose_hand(&view.my_hand, view.level);
        return SearchDecideResponse {
            decision: Some(AIDecision::Pass),
            thinking: Some(ThinkingReport {
                phase: "playing".to_string(),
                hand_plan: before,
                top_candidates: vec![CandidateEval {
                    label: "不要 (Pass)".to_string(),
                    score: 1.0,
                    turns_after: 0,
                    bombs_after: 0,
                    reason: "队友领牌且对手未告急，顺过保留实力".to_string(),
                }],
                summary: "队友领牌且对手未告急，顺过保留牌力与节奏。".to_string(),
                elapsed_us: start.elapsed().as_micros() as u64,
            }),
            search: None,
        };
    }

    // Build root candidate shortlist (Top-K by fast tactical evaluator + Pass + Best Bomb)
    let candidates = select_root_candidates(view, 8);
    if candidates.len() <= 1 {
        let fast = decide_fast(view);
        return SearchDecideResponse {
            decision: fast.decision,
            thinking: fast.thinking,
            search: None,
        };
    }

    let belief = BeliefModel::from_view(view);
    let total_cards: usize = view.hand_counts.iter().sum();
    let min_active = view
        .hand_counts
        .iter()
        .copied()
        .filter(|&n| n > 0)
        .min()
        .unwrap_or(27);
    let is_endgame = total_cards <= 32 || (total_cards <= 40 && min_active <= 7);

    // Clamp budget to [50ms, 18000ms] so we always respect the 20s hard ceiling with margin
    let clamped_ms = budget_ms.clamp(50, 18_000);
    let deadline = start + Duration::from_millis(clamped_ms);

    let (mode, worlds_sampled, total_sims, aggs) = if is_endgame {
        run_parallel_endgame(view, &belief, &candidates, deadline, clamped_ms)
    } else {
        run_parallel_mcts(view, &belief, &candidates, deadline)
    };

    // Normalize prior scores to [-0.08, +0.08] as a gentle tie-breaker when search values are close
    let max_prior = candidates
        .iter()
        .map(|c| c.prior_score)
        .fold(f32::NEG_INFINITY, f32::max);
    let min_prior = candidates
        .iter()
        .map(|c| c.prior_score)
        .fold(f32::INFINITY, f32::min);
    let prior_span = (max_prior - min_prior).max(1.0);

    let mut ranked: Vec<(usize, f64)> = (0..candidates.len())
        .map(|i| {
            let norm_prior = ((candidates[i].prior_score - min_prior) / prior_span) as f64;
            let combined = aggs[i].avg() + (norm_prior - 0.5) * 0.08;
            (i, combined)
        })
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

    let best_idx = ranked[0].0;
    let best_decision = candidates[best_idx].decision.clone();
    let before = decompose_hand(&view.my_hand, view.level);

    let top_candidates: Vec<CandidateEval> = ranked
        .iter()
        .take(5)
        .map(|&(idx, _)| {
            let c = &candidates[idx];
            let a = &aggs[idx];
            let avg = a.avg();
            let win_pct = if a.samples > 0 {
                (a.wins as f64 * 100.0) / (a.samples as f64)
            } else {
                0.0
            };
            let dbl_pct = if a.samples > 0 {
                (a.double_ups as f64 * 100.0) / (a.samples as f64)
            } else {
                0.0
            };
            CandidateEval {
                label: c.label.clone(),
                score: avg as f32,
                turns_after: c.turns_after,
                bombs_after: c.bombs_after,
                reason: format!(
                    "期望得分 {:+.2} | 胜率 {:.0}% | 双上 {:.0}% (n={})",
                    avg, win_pct, dbl_pct, a.samples
                ),
            }
        })
        .collect();

    let best_eval = &top_candidates[0];
    let summary = format!(
        "[{}] 采样 {} 平行世界 / {} 次推演 | 最优拆牌 {} 手({}炸) | 推荐：{}（{}）",
        mode,
        worlds_sampled,
        total_sims,
        before.turns,
        before.bomb_count,
        best_eval.label,
        best_eval.reason
    );

    SearchDecideResponse {
        decision: Some(best_decision),
        thinking: Some(ThinkingReport {
            phase: "playing".to_string(),
            hand_plan: before,
            top_candidates,
            summary,
            elapsed_us: start.elapsed().as_micros() as u64,
        }),
        search: Some(SearchStats {
            mode: mode.to_string(),
            worlds_sampled,
            total_simulations: total_sims,
            belief: belief.summary,
        }),
    }
}

pub(crate) fn select_root_candidates(view: &PlayerView, max_k: usize) -> Vec<RootCandidate> {
    let to_beat = view
        .trick
        .as_ref()
        .and_then(|t| t.last_play.as_ref())
        .map(|lp| &lp.play.combo);
    let plays = generate_plays(&view.my_hand, view.level, &view.config, to_beat);
    let before = decompose_hand(&view.my_hand, view.level);

    // Quick prior scoring using decide_fast's structural delta (zero NN calls here!)
    let fast_resp = decide_fast(view);
    let fast_best = fast_resp.decision;

    struct PreItem {
        decision: AIDecision,
        label: String,
        struct_prior: f32,
        after: crate::decomposer::HandPlan,
    }

    let mut pre: Vec<PreItem> = Vec::with_capacity(plays.len() + 1);
    if to_beat.is_some() {
        pre.push(PreItem {
            decision: AIDecision::Pass,
            label: "不要 (Pass)".to_string(),
            struct_prior: if matches!(fast_best, Some(AIDecision::Pass)) {
                6.0
            } else {
                1.0
            },
            after: before.clone(),
        });
    }

    let leading_early = to_beat.is_none() && view.my_hand.len() >= 10;

    for play in plays {
        if leading_early && is_bomb(&play.combo) {
            continue;
        }
        let mut rem = view.my_hand.clone();
        for &c in &play.cards {
            if let Some(pos) = rem.iter().position(|&x| x == c) {
                rem.swap_remove(pos);
            }
        }
        let after = decompose_hand(&rem, view.level);
        let broke_bomb = !is_bomb(&play.combo) && after.bomb_count < before.bomb_count;
        let is_fast_best = matches!(&fast_best, Some(AIDecision::Play { play: fp }) if fp == &play);
        let mut prior = after.score - before.score;
        if is_fast_best {
            prior += 3.5;
        }
        if broke_bomb {
            prior -= 4.0;
        }
        if is_bomb(&play.combo) && to_beat.is_some() {
            prior -= 1.0;
        }
        let label = combo_name_cn(
            play.combo.combo_type,
            play.combo.key,
            play.combo.size,
            play.combo.suit,
        );
        pre.push(PreItem {
            decision: AIDecision::Play { play },
            label,
            struct_prior: prior,
            after,
        });
    }

    pre.sort_by(|a, b| b.struct_prior.total_cmp(&a.struct_prior));

    // Pre-filter to at most 14 structural candidates (+ Pass + 1 Bomb = max 16) BEFORE running PolicyNetV2!
    // Cuts single-threaded root NN overhead by ~8-10x in early game.
    let pre_limit = (max_k * 2).max(14);
    let mut shortlist: Vec<PreItem> = Vec::with_capacity(pre_limit);
    let mut has_pass = false;
    let mut has_bomb = false;
    for item in pre {
        let is_p = matches!(item.decision, AIDecision::Pass);
        let is_b = matches!(&item.decision, AIDecision::Play { play } if is_bomb(&play.combo));
        if shortlist.len() < pre_limit {
            if is_p {
                has_pass = true;
            }
            if is_b {
                has_bomb = true;
            }
            shortlist.push(item);
        } else if is_p && !has_pass {
            shortlist.pop();
            shortlist.push(item);
            has_pass = true;
        } else if is_b && !has_bomb {
            shortlist.pop();
            shortlist.push(item);
            has_bomb = true;
        }
    }

    let mut items: Vec<RootCandidate> = shortlist
        .into_iter()
        .map(|it| {
            let pfeat = encode_policy_features(view, &it.decision, &before, &it.after);
            let mut prior = it.struct_prior;
            if let Some(nn_logit) = predict_policy_logit(&pfeat) {
                prior = prior * 0.50 + nn_logit * 2.2;
            }
            RootCandidate {
                decision: it.decision,
                label: it.label,
                prior_score: prior,
                policy_prob: 0.0,
                policy_feat: pfeat,
                turns_after: it.after.turns,
                bombs_after: it.after.bomb_count,
            }
        })
        .collect();

    items.sort_by(|a, b| b.prior_score.total_cmp(&a.prior_score));

    // Keep top max_k, always ensuring Pass (if legal) and at least 1 bomb (if available) are included
    let mut selected: Vec<RootCandidate> = Vec::with_capacity(max_k);
    has_pass = false;
    has_bomb = false;

    for item in items {
        let is_p = matches!(item.decision, AIDecision::Pass);
        let is_b = matches!(&item.decision, AIDecision::Play { play } if is_bomb(&play.combo));
        if selected.len() < max_k {
            if is_p {
                has_pass = true;
            }
            if is_b {
                has_bomb = true;
            }
            selected.push(item);
        } else if is_p && !has_pass {
            selected.pop();
            selected.push(item);
            has_pass = true;
        } else if is_b && !has_bomb {
            selected.pop();
            selected.push(item);
            has_bomb = true;
        }
    }

    // Compute softmax policy prior probabilities across selected candidates
    if !selected.is_empty() {
        let max_s = selected
            .iter()
            .map(|c| c.prior_score)
            .fold(f32::NEG_INFINITY, f32::max);
        let mut sum_e = 0.0f32;
        for c in &mut selected {
            let e = ((c.prior_score - max_s) * 0.5).clamp(-15.0, 0.0).exp();
            c.policy_prob = e;
            sum_e += e;
        }
        let inv = 1.0 / sum_e.max(1e-6);
        for c in &mut selected {
            c.policy_prob *= inv;
        }
    }

    selected
}

fn run_parallel_endgame(
    view: &PlayerView,
    belief: &BeliefModel,
    candidates: &[RootCandidate],
    deadline: Instant,
    budget_ms: u64,
) -> (&'static str, usize, u64, Vec<CandidateAgg>) {
    let num_threads = rayon::current_num_threads().max(1);
    let max_worlds_per_thread = (64 / num_threads).max(4);
    let base_seed = seed_from_view(view);
    // Adaptive node limit & depth so even 80-150ms budgets reliably complete multiple worlds
    let (node_limit, max_depth) = if budget_ms <= 160 {
        (2_200u64, 10u8)
    } else if budget_ms <= 500 {
        (4_500u64, 12u8)
    } else {
        (8_000u64, 14u8)
    };

    let per_thread: Vec<(usize, u64, Vec<CandidateAgg>)> = (0..num_threads)
        .into_par_iter()
        .map(|tid| {
            let mut rng = SmallRng::seed_from_u64(
                base_seed.wrapping_add((tid as u64 + 1) * 0x9e3779b97f4a7c15),
            );
            let mut aggs = vec![CandidateAgg::default(); candidates.len()];
            let mut worlds = 0usize;
            let mut total_nodes = 0u64;

            for _ in 0..max_worlds_per_thread {
                if Instant::now() >= deadline {
                    break;
                }
                let world = belief.sample_world(view, &mut rng);
                let mut scores = Vec::with_capacity(candidates.len());
                let mut completed_world = true;

                for c in candidates {
                    if Instant::now() >= deadline {
                        completed_world = false;
                        break;
                    }
                    let mut solver = EndgameSolver::new(node_limit, deadline);
                    if let Some(val) =
                        solver.solve_after_move(&world, view.seat, &c.decision, max_depth)
                    {
                        total_nodes += solver.nodes;
                        scores.push(val);
                    } else {
                        completed_world = false;
                        break;
                    }
                }

                // Always commit full worlds, or partial first world if we'd otherwise have 0 samples!
                if completed_world || (worlds == 0 && !scores.is_empty()) {
                    for (i, val) in scores.into_iter().enumerate() {
                        aggs[i].sum_val += val as f64;
                        if val > 0.0 {
                            aggs[i].wins += 1;
                        }
                        if val >= 2.5 {
                            aggs[i].double_ups += 1;
                        }
                        aggs[i].samples += 1;
                    }
                    if completed_world {
                        worlds += 1;
                    }
                }
            }
            (worlds, total_nodes, aggs)
        })
        .collect();

    let mut total_worlds = 0usize;
    let mut total_nodes = 0u64;
    let mut merged = vec![CandidateAgg::default(); candidates.len()];
    for (w, n, a) in per_thread {
        total_worlds += w;
        total_nodes += n;
        for i in 0..candidates.len() {
            merged[i].merge(&a[i]);
        }
    }

    ("endgame-alphabeta", total_worlds, total_nodes, merged)
}

/// Lightweight 2-level UCB + tactical rollout tree search per sampled world.
/// Uses UCB1 across root candidates + 1-ply opponent/partner counter-branching before fast rollout,
/// giving dramatically better tactical awareness than flat 1-ply Monte Carlo.
fn run_parallel_mcts(
    view: &PlayerView,
    belief: &BeliefModel,
    candidates: &[RootCandidate],
    deadline: Instant,
) -> (&'static str, usize, u64, Vec<CandidateAgg>) {
    let num_threads = rayon::current_num_threads().max(1);
    let base_seed = seed_from_view(view);
    // When ValueNetV2 (82.5%+ win acc) is loaded, truncate tactical rollouts at 18 steps (~4-5 tricks)
    // and evaluate the mid-game state with ValueNetV2 — both 2-3x faster AND much lower variance!
    // Without ValueNet, roll out to HandOver (160 steps) to avoid heuristic horizon effects.
    let rollout_steps = if is_value_net_active() { 18usize } else { 160usize };

    let per_thread: Vec<(usize, u64, Vec<CandidateAgg>)> = (0..num_threads)
        .into_par_iter()
        .map(|tid| {
            let mut rng = SmallRng::seed_from_u64(
                base_seed.wrapping_add((tid as u64 + 1) * 0xbf58476d1ce4e5b9),
            );
            let mut aggs = vec![CandidateAgg::default(); candidates.len()];
            let mut worlds = 0usize;
            let mut sims = 0u64;
            let k = candidates.len();

            while Instant::now() < deadline && worlds < 120 {
                let world = belief.sample_world(view, &mut rng);

                // Phase A: evaluate each root candidate once on this world (paired comparison lowers variance!)
                // + 1-ply minimax counter-check for next actor
                let mut world_vals = vec![0.0f64; k];
                let mut world_visits = vec![0u32; k];
                let mut ok = true;

                for i in 0..k {
                    if Instant::now() >= deadline {
                        ok = false;
                        break;
                    }
                    let val = eval_root_move_with_counter(
                        &world,
                        view.seat,
                        &candidates[i].decision,
                        rollout_steps,
                    );
                    world_vals[i] += val as f64;
                    world_visits[i] += 1;
                    sims += 1;

                    aggs[i].sum_val += val as f64;
                    if val > 0.0 {
                        aggs[i].wins += 1;
                    }
                    if val >= 2.5 {
                        aggs[i].double_ups += 1;
                    }
                    aggs[i].samples += 1;
                }
                if !ok {
                    break;
                }
                worlds += 1;

                // Phase B: PUCT-guided deeper 3-ply tactical refinement on top 2 distinct contenders
                // (avoids redundant deterministic rollouts while catching multi-step bomb/partner traps)
                let mut refined = [false; 16];
                let refine_budget = k.min(2);
                for it in 0..refine_budget {
                    if Instant::now() >= deadline {
                        break;
                    }
                    let total_n = (k + it) as f64;
                    let mut best_i = None;
                    let mut best_ucb = f64::NEG_INFINITY;
                    for i in 0..k {
                        if i < refined.len() && refined[i] {
                            continue;
                        }
                        let mean = world_vals[i] / (world_visits[i] as f64);
                        let puct_bonus = 1.4
                            * (candidates[i].policy_prob as f64 + 0.12)
                            * total_n.sqrt()
                            / (1.0 + world_visits[i] as f64);
                        let ucb = mean + puct_bonus;
                        if ucb > best_ucb {
                            best_ucb = ucb;
                            best_i = Some(i);
                        }
                    }
                    let Some(bi) = best_i else {
                        break;
                    };
                    if bi < refined.len() {
                        refined[bi] = true;
                    }
                    let val = eval_root_move_tactical(
                        &world,
                        view.seat,
                        &candidates[bi].decision,
                        2, // 2 counter-plies after root => 3-ply total lookahead
                        rollout_steps + 12,
                    );
                    world_vals[bi] += val as f64;
                    world_visits[bi] += 1;
                    sims += 1;

                    aggs[bi].sum_val += val as f64;
                    if val > 0.0 {
                        aggs[bi].wins += 1;
                    }
                    if val >= 2.5 {
                        aggs[bi].double_ups += 1;
                    }
                    aggs[bi].samples += 1;
                }
            }
            (worlds, sims, aggs)
        })
        .collect();

    let mut total_worlds = 0usize;
    let mut total_sims = 0u64;
    let mut merged = vec![CandidateAgg::default(); candidates.len()];
    for (w, s, a) in per_thread {
        total_worlds += w;
        total_sims += s;
        for i in 0..candidates.len() {
            merged[i].merge(&a[i]);
        }
    }

    ("parallel-mcts", total_worlds, total_sims, merged)
}

/// Build up to `max_branches` distinct tactical responses for `actor`:
/// 1. Fast rollout policy choice
/// 2. Pass (if legal & distinct)
/// 3. Smallest legal bomb (if distinct) or smallest non-bomb counter (when #1 was Pass)
fn tactical_counter_decisions(
    state: &GameState,
    actor: Seat,
    max_branches: usize,
) -> Vec<AIDecision> {
    let mut out = Vec::with_capacity(max_branches);
    let d1 = fast_rollout_decision(state, actor);
    let d1_is_pass = matches!(d1, AIDecision::Pass);
    let d1_is_bomb = matches!(&d1, AIDecision::Play { play } if is_bomb(&play.combo));
    out.push(d1);

    if max_branches <= 1 {
        return out;
    }

    let to_beat = state
        .trick
        .as_ref()
        .and_then(|t| t.last_play.as_ref())
        .map(|lp| &lp.play.combo);
    let can_pass = to_beat.is_some();

    if can_pass && !d1_is_pass && out.len() < max_branches {
        out.push(AIDecision::Pass);
    }

    if out.len() < max_branches {
        let plays = generate_plays(&state.hands[actor as usize], state.level, &state.config, to_beat);
        // Check for smallest bomb interception / rescue if d1 wasn't already a bomb
        if !d1_is_bomb {
            if let Some(bomb) = plays
                .iter()
                .filter(|p| is_bomb(&p.combo))
                .min_by_key(|p| (guandan_core::bomb_tier(&p.combo), p.combo.key))
            {
                out.push(AIDecision::Play { play: bomb.clone() });
            }
        }
        // If d1 was Pass and we still have room, test smallest non-bomb counter
        if d1_is_pass && out.len() < max_branches {
            if let Some(non_bomb) = plays
                .iter()
                .filter(|p| !is_bomb(&p.combo))
                .min_by_key(|p| (p.combo.key, p.cards.len()))
            {
                out.push(AIDecision::Play {
                    play: non_bomb.clone(),
                });
            }
        }
    }

    out
}

/// Selective multi-ply minimax over tactical responses (opponent minimizes, partner maximizes),
/// terminating in a tactical rollout + ValueNet leaf evaluation.
fn tactical_minimax_rollout(
    state: &GameState,
    root_seat: Seat,
    ply_left: u8,
    rollout_steps: usize,
) -> f32 {
    if state.phase != Phase::Playing {
        return evaluate_state(state, root_seat);
    }
    if ply_left == 0 {
        return rollout_to_value(state.clone(), root_seat, rollout_steps);
    }
    let Some(actor) = state.turn else {
        return evaluate_state(state, root_seat);
    };

    let is_friendly = team_of(actor) == team_of(root_seat);
    let max_branches = if ply_left >= 2 { 2 } else { 3 };
    let branches = tactical_counter_decisions(state, actor, max_branches);

    let mut best_val = if is_friendly {
        f32::NEG_INFINITY
    } else {
        f32::INFINITY
    };
    let mut evaluated_any = false;

    for dec in branches {
        let mut next = state.clone();
        if next
            .apply_action(GameAction::from_decision(actor, dec))
            .is_err()
        {
            continue;
        }
        evaluated_any = true;
        let v = tactical_minimax_rollout(
            &next,
            root_seat,
            ply_left - 1,
            rollout_steps.saturating_sub(1),
        );
        if is_friendly {
            if v > best_val {
                best_val = v;
            }
        } else if v < best_val {
            best_val = v;
        }
    }

    if evaluated_any {
        best_val
    } else {
        evaluate_state(state, root_seat)
    }
}

/// Apply root move, run `counter_plies` of selective minimax counter-search, then rollout.
fn eval_root_move_tactical(
    world: &GameState,
    root_seat: Seat,
    decision: &AIDecision,
    counter_plies: u8,
    rollout_steps: usize,
) -> f32 {
    let mut after_root = world.clone();
    if after_root
        .apply_action(GameAction::from_decision(root_seat, decision.clone()))
        .is_err()
    {
        return -3.5;
    }
    tactical_minimax_rollout(&after_root, root_seat, counter_plies, rollout_steps)
}

/// Apply root move, check next actor's best tactical counter-response (2-ply total),
/// then rollout to `rollout_steps`.
fn eval_root_move_with_counter(
    world: &GameState,
    root_seat: Seat,
    decision: &AIDecision,
    rollout_steps: usize,
) -> f32 {
    eval_root_move_tactical(world, root_seat, decision, 1, rollout_steps)
}

/// Single-threaded bounded search over `num_worlds` belief worlds for Expert Iteration self-play.
/// Returns `(best_decision, root_value_norm, n_cands, cand_features, target_probs)`.
pub(crate) fn search_root_expert(
    view: &PlayerView,
    num_worlds: usize,
    rng: &mut SmallRng,
    explore_temp: f32,
) -> Option<(
    AIDecision,
    f32,
    usize,
    Vec<[f32; POLICY_IN_DIM]>,
    [f32; POLICY_MAX_CANDS],
)> {
    let candidates = select_root_candidates(view, POLICY_MAX_CANDS);
    if candidates.len() <= 1 {
        return None;
    }
    let belief = BeliefModel::from_view(view);
    let k = candidates.len();
    let total_cards: usize = view.hand_counts.iter().sum();
    let min_active = view
        .hand_counts
        .iter()
        .copied()
        .filter(|&n| n > 0)
        .min()
        .unwrap_or(27);
    let is_endgame = total_cards <= 28 || (total_cards <= 34 && min_active <= 6);

    let mut sums = vec![0.0f64; k];
    let mut cnts = vec![0u32; k];
    let deadline = Instant::now() + Duration::from_millis(800);

    let worlds_to_run = if is_endgame {
        num_worlds.clamp(4, 16)
    } else {
        num_worlds.clamp(4, 64)
    };

    let expert_rollout_steps = if is_value_net_active() { 20usize } else { 140usize };

    for _ in 0..worlds_to_run {
        let world = belief.sample_world(view, rng);
        for i in 0..k {
            let val = if is_endgame {
                let mut solver = EndgameSolver::new(2_500, deadline);
                solver
                    .solve_after_move(&world, view.seat, &candidates[i].decision, 10)
                    .unwrap_or_else(|| {
                        eval_root_move_with_counter(
                            &world,
                            view.seat,
                            &candidates[i].decision,
                            expert_rollout_steps,
                        )
                    })
            } else {
                eval_root_move_with_counter(
                    &world,
                    view.seat,
                    &candidates[i].decision,
                    expert_rollout_steps,
                )
            };
            sums[i] += val as f64;
            cnts[i] += 1;
        }
    }

    let avgs: Vec<f32> = (0..k)
        .map(|i| {
            if cnts[i] > 0 {
                (sums[i] / cnts[i] as f64) as f32
            } else {
                -3.0
            }
        })
        .collect();

    let max_v = avgs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let root_value_norm = (max_v / 3.0).clamp(-1.0, 1.0);

    // Sharp softmax target policy distribution (T = 0.35)
    let mut target_probs = [0.0f32; POLICY_MAX_CANDS];
    let mut sum_p = 0.0f32;
    for i in 0..k {
        let p = ((avgs[i] - max_v) / 0.35).clamp(-20.0, 0.0).exp();
        target_probs[i] = p;
        sum_p += p;
    }
    let inv = 1.0 / sum_p.max(1e-6);
    for i in 0..k {
        target_probs[i] *= inv;
    }

    // Choose move: sample with exploration temperature early, argmax late
    let chosen_idx = if explore_temp > 0.05 {
        let mut weights = vec![0.0f32; k];
        let mut wsum = 0.0f32;
        for i in 0..k {
            let w = ((avgs[i] - max_v) / explore_temp).clamp(-20.0, 0.0).exp();
            weights[i] = w;
            wsum += w;
        }
        let mut r = rand::Rng::random::<f32>(rng) * wsum;
        let mut pick = 0usize;
        for i in 0..k {
            r -= weights[i];
            if r <= 0.0 {
                pick = i;
                break;
            }
        }
        pick
    } else {
        avgs.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0)
    };

    let cand_features = candidates.iter().map(|c| c.policy_feat).collect();
    Some((
        candidates[chosen_idx].decision.clone(),
        root_value_norm,
        k,
        cand_features,
        target_probs,
    ))
}

fn seed_from_view(view: &PlayerView) -> u64 {
    let mut h = (view.hand_no as u64).wrapping_mul(0x9e3779b97f4a7c15) ^ (view.seat as u64);
    for &c in &view.my_hand {
        h = h.wrapping_mul(31).wrapping_add(c as u64 + 1);
    }
    h = h
        .wrapping_mul(131)
        .wrapping_add(view.played_cards.len() as u64);
    h
}
