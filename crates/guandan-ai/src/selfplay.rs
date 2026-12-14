use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use guandan_core::{
    team_of, CardId, GameAction, GameState, Phase, PlayerView, RulesConfig, Seat, TrickState,
    DECK_SIZE, NATURAL_RANKS,
};

use crate::features::{
    encode_belief_features, encode_belief_target, encode_value_features, BELIEF_IN_DIM,
    BELIEF_OUT_DIM, POLICY_IN_DIM, POLICY_MAX_CANDS, VALUE_IN_DIM,
};
use crate::nn::{set_thread_model_slot, ModelSlot};
use crate::rollout::fast_rollout_decision;
use crate::search::{decide_with_search, search_root_expert};

/// One training sample pair (belief + value) captured from a real self-play trajectory.
struct RawSample {
    belief_x: [f32; BELIEF_IN_DIM],
    belief_y: [f32; BELIEF_OUT_DIM],
    value_x: [f32; VALUE_IN_DIM],
    search_val: Option<f32>,
    seat: Seat,
}

/// One search-backed PolicyNet training sample (listwise over up to `POLICY_MAX_CANDS` root moves).
struct PolicySample {
    n_cands: usize,
    cand_feats: Vec<[f32; POLICY_IN_DIM]>,
    target_probs: [f32; POLICY_MAX_CANDS],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExpertGenStats {
    pub hands: usize,
    pub worlds_per_move: usize,
    pub belief_samples: usize,
    pub value_samples: usize,
    pub policy_samples: usize,
    pub elapsed_secs: f64,
    pub hands_per_sec: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArenaResult {
    pub total_hands: usize,
    pub pairs: usize,
    pub budget_ms: u64,
    pub nn_wins: usize,
    pub baseline_wins: usize,
    pub nn_win_rate: f64,
    pub nn_double_ups: usize,
    pub baseline_double_ups: usize,
    pub nn_upgrades: u64,
    pub baseline_upgrades: u64,
    pub elapsed_secs: f64,
}

fn new_random_hand<R: Rng>(rng: &mut R, hand_no: u32) -> GameState {
    let mut deck: Vec<CardId> = (0..(DECK_SIZE as u8)).collect();
    for i in (1..deck.len()).rev() {
        let j = rng.random_range(0..=i);
        deck.swap(i, j);
    }
    let hands = [
        deck[0..27].to_vec(),
        deck[27..54].to_vec(),
        deck[54..81].to_vec(),
        deck[81..108].to_vec(),
    ];
    let level = NATURAL_RANKS[rng.random_range(0..NATURAL_RANKS.len())];
    let leader = rng.random_range(0..4u8);
    let level_team = if rng.random_bool(0.5) {
        Some(0)
    } else {
        Some(1)
    };

    GameState {
        config: RulesConfig::default(),
        phase: Phase::Playing,
        hand_no,
        team_levels: [
            level,
            NATURAL_RANKS[rng.random_range(0..NATURAL_RANKS.len())],
        ],
        a_fails: [0, 0],
        level,
        level_team,
        hands,
        turn: Some(leader),
        trick: Some(TrickState {
            leader,
            last_play: None,
            passed: Vec::new(),
            history: Vec::new(),
        }),
        previous_trick: None,
        public_history: Vec::new(),
        finish_order: Vec::new(),
        played_cards: Vec::new(),
        tribute: None,
        last_result: None,
        match_winner: None,
    }
}

fn state_to_view(state: &GameState, seat: Seat) -> PlayerView {
    PlayerView {
        seat,
        config: state.config,
        phase: state.phase,
        hand_no: state.hand_no,
        team_levels: state.team_levels,
        a_fails: state.a_fails,
        level: state.level,
        level_team: state.level_team,
        my_hand: state.hands[seat as usize].clone(),
        hand_counts: [
            state.hands[0].len(),
            state.hands[1].len(),
            state.hands[2].len(),
            state.hands[3].len(),
        ],
        turn: state.turn,
        trick: state.trick.clone(),
        previous_trick: state.previous_trick.clone(),
        public_history: state.public_history.clone(),
        finish_order: state.finish_order.clone(),
        played_cards: state.played_cards.clone(),
        tribute: None,
        anti_tribute: None,
        anti_tribute_jokers: None,
        my_duty: Some(guandan_core::PendingDuty::Play),
        last_result: state.last_result.clone(),
        match_winner: state.match_winner,
    }
}

/// Fast heuristic self-play generator (Phase 3 bootstrap).
pub fn generate_selfplay_dataset<P: AsRef<Path>>(
    num_hands: usize,
    out_dir: P,
    seed: u64,
) -> Result<(usize, f64), String> {
    let start = Instant::now();
    std::fs::create_dir_all(out_dir.as_ref()).map_err(|e| format!("mkdir failed: {e}"))?;

    let all_records: Vec<(Vec<RawSample>, u8, u8)> = (0..num_hands)
        .into_par_iter()
        .map(|h| {
            let mut rng = SmallRng::seed_from_u64(
                seed.wrapping_add((h as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15)),
            );
            let mut state = new_random_hand(&mut rng, (h + 1) as u32);
            let mut samples = Vec::with_capacity(20);
            let mut step = 0usize;

            while state.phase == Phase::Playing && step < 260 {
                let Some(actor) = state.turn else {
                    break;
                };
                if step >= 4 && (step % 4 == 0 || state.hands[actor as usize].len() <= 8) {
                    let view = state_to_view(&state, actor);
                    samples.push(RawSample {
                        belief_x: encode_belief_features(&view),
                        belief_y: encode_belief_target(&state, actor),
                        value_x: encode_value_features(&state, actor),
                        search_val: None,
                        seat: actor,
                    });
                }

                let decision = if rng.random_bool(0.05) {
                    let legal = state.legal_decisions(actor);
                    if legal.is_empty() {
                        break;
                    }
                    legal[rng.random_range(0..legal.len())].clone()
                } else {
                    fast_rollout_decision(&state, actor)
                };

                if state
                    .apply_action(GameAction::from_decision(actor, decision))
                    .is_err()
                {
                    break;
                }
                step += 1;
            }

            if let Some(res) = &state.last_result {
                (samples, res.win_team, res.upgrade)
            } else {
                (Vec::new(), 0, 0)
            }
        })
        .collect();

    let belief_path = out_dir.as_ref().join("belief_data.bin");
    let value_path = out_dir.as_ref().join("value_data.bin");
    let mut bw = BufWriter::new(File::create(&belief_path).map_err(|e| format!("{e}"))?);
    let mut vw = BufWriter::new(File::create(&value_path).map_err(|e| format!("{e}"))?);

    let mut total_samples = 0usize;
    for (samples, win_team, upgrade) in all_records {
        if upgrade == 0 {
            continue;
        }
        for s in samples {
            let won = team_of(s.seat) == win_team;
            let val_y = (upgrade as f32 / 3.0) * if won { 1.0 } else { -1.0 };

            write_f32_slice(&mut bw, &s.belief_x)?;
            write_f32_slice(&mut bw, &s.belief_y)?;
            write_f32_slice(&mut vw, &s.value_x)?;
            vw.write_all(&val_y.to_le_bytes())
                .map_err(|e| format!("{e}"))?;
            total_samples += 1;
        }
    }
    bw.flush().map_err(|e| format!("{e}"))?;
    vw.flush().map_err(|e| format!("{e}"))?;

    let secs = start.elapsed().as_secs_f64();
    Ok((total_samples, secs))
}

/// Phase 4 Expert Iteration self-play generator:
/// Each non-trivial move runs bounded multi-world search (`worlds_per_move`) to produce:
/// - `belief_data.bin`: BeliefNet features + ground-truth hidden hands
/// - `value_data.bin`: ValueNet features + variance-reduced `0.5 * terminal + 0.5 * search_root_val`
/// - `policy_data.bin`: PolicyNet listwise candidate features + softmax search target distribution
pub fn generate_expert_dataset<P: AsRef<Path>>(
    num_hands: usize,
    worlds_per_move: usize,
    out_dir: P,
    seed: u64,
) -> Result<ExpertGenStats, String> {
    let start = Instant::now();
    std::fs::create_dir_all(out_dir.as_ref()).map_err(|e| format!("mkdir failed: {e}"))?;

    let completed = AtomicUsize::new(0);
    let report_step = (num_hands / 10).max(10);

    let all_records: Vec<(Vec<RawSample>, Vec<PolicySample>, u8, u8)> = (0..num_hands)
        .into_par_iter()
        .map(|h| {
            let mut rng = SmallRng::seed_from_u64(
                seed.wrapping_add((h as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15)),
            );
            let mut state = new_random_hand(&mut rng, (h + 1) as u32);
            let mut samples = Vec::with_capacity(32);
            let mut policy_samples = Vec::with_capacity(28);
            let mut step = 0usize;

            while state.phase == Phase::Playing && step < 260 {
                let Some(actor) = state.turn else {
                    break;
                };
                let view = state_to_view(&state, actor);

                // Higher exploration temperature in early moves, deterministic near endgame
                let explore_temp = if step < 18 { 0.45 } else { 0.0 };

                let decision = if let Some((
                    chosen,
                    root_val,
                    n_cands,
                    cand_feats,
                    target_probs,
                )) = search_root_expert(&view, worlds_per_move, &mut rng, explore_temp)
                {
                    if step >= 2 {
                        samples.push(RawSample {
                            belief_x: encode_belief_features(&view),
                            belief_y: encode_belief_target(&state, actor),
                            value_x: encode_value_features(&state, actor),
                            search_val: Some(root_val),
                            seat: actor,
                        });
                    }
                    policy_samples.push(PolicySample {
                        n_cands,
                        cand_feats,
                        target_probs,
                    });
                    chosen
                } else {
                    fast_rollout_decision(&state, actor)
                };

                if state
                    .apply_action(GameAction::from_decision(actor, decision))
                    .is_err()
                {
                    break;
                }
                step += 1;
            }

            let done = completed.fetch_add(1, Ordering::Relaxed) + 1;
            if done % report_step == 0 || done == num_hands {
                let secs = start.elapsed().as_secs_f64().max(0.001);
                let hps = done as f64 / secs;
                println!(
                    "METRIC:{{\"type\":\"selfplay_progress\",\"done\":{},\"total\":{},\"handsPerSec\":{:.2},\"elapsedSec\":{:.1}}}",
                    done, num_hands, hps, secs
                );
            }

            if let Some(res) = &state.last_result {
                (samples, policy_samples, res.win_team, res.upgrade)
            } else {
                (Vec::new(), Vec::new(), 0, 0)
            }
        })
        .collect();

    let belief_path = out_dir.as_ref().join("belief_data.bin");
    let value_path = out_dir.as_ref().join("value_data.bin");
    let policy_path = out_dir.as_ref().join("policy_data.bin");
    let mut bw = BufWriter::new(File::create(&belief_path).map_err(|e| format!("{e}"))?);
    let mut vw = BufWriter::new(File::create(&value_path).map_err(|e| format!("{e}"))?);
    let mut pw = BufWriter::new(File::create(&policy_path).map_err(|e| format!("{e}"))?);

    let mut total_bv = 0usize;
    let mut total_pol = 0usize;
    let zero_feat = [0.0f32; POLICY_IN_DIM];

    for (samples, pol_samples, win_team, upgrade) in all_records {
        if upgrade == 0 {
            continue;
        }
        for s in samples {
            let won = team_of(s.seat) == win_team;
            let term_y = (upgrade as f32 / 3.0) * if won { 1.0 } else { -1.0 };
            let val_y = match s.search_val {
                Some(sv) => (0.5 * term_y + 0.5 * sv).clamp(-1.0, 1.0),
                None => term_y,
            };

            write_f32_slice(&mut bw, &s.belief_x)?;
            write_f32_slice(&mut bw, &s.belief_y)?;
            write_f32_slice(&mut vw, &s.value_x)?;
            vw.write_all(&val_y.to_le_bytes())
                .map_err(|e| format!("{e}"))?;
            total_bv += 1;
        }
        for ps in pol_samples {
            let n_f32 = ps.n_cands as f32;
            pw.write_all(&n_f32.to_le_bytes())
                .map_err(|e| format!("{e}"))?;
            for i in 0..POLICY_MAX_CANDS {
                if i < ps.cand_feats.len() {
                    write_f32_slice(&mut pw, &ps.cand_feats[i])?;
                } else {
                    write_f32_slice(&mut pw, &zero_feat)?;
                }
            }
            write_f32_slice(&mut pw, &ps.target_probs)?;
            total_pol += 1;
        }
    }
    bw.flush().map_err(|e| format!("{e}"))?;
    vw.flush().map_err(|e| format!("{e}"))?;
    pw.flush().map_err(|e| format!("{e}"))?;

    let secs = start.elapsed().as_secs_f64().max(0.001);
    Ok(ExpertGenStats {
        hands: num_hands,
        worlds_per_move,
        belief_samples: total_bv,
        value_samples: total_bv,
        policy_samples: total_pol,
        elapsed_secs: secs,
        hands_per_sec: num_hands as f64 / secs,
    })
}

/// Paired duplicate Arena: Current loaded Primary NN+Search vs Pure-Search Baseline (no NN).
/// Each pair plays 2 hands with identical cards & swapped seats to cancel deal luck.
pub fn run_paired_arena(num_pairs: usize, budget_ms: u64, seed: u64) -> ArenaResult {
    run_paired_arena_vs(num_pairs, budget_ms, seed, ModelSlot::Disabled)
}

/// Paired duplicate Arena: Primary NN+Search vs `opponent_slot` (`ModelSlot::Opponent` for
/// Candidate-vs-Champion gating, or `ModelSlot::Disabled` for NN-vs-Pure-Search baseline).
pub fn run_paired_arena_vs(
    num_pairs: usize,
    budget_ms: u64,
    seed: u64,
    opponent_slot: ModelSlot,
) -> ArenaResult {
    let start = Instant::now();
    let mut nn_wins = 0usize;
    let mut baseline_wins = 0usize;
    let mut nn_double_ups = 0usize;
    let mut baseline_double_ups = 0usize;
    let mut nn_upgrades = 0u64;
    let mut baseline_upgrades = 0u64;

    for pair_idx in 0..num_pairs {
        let mut rng = SmallRng::seed_from_u64(
            seed.wrapping_add((pair_idx as u64 + 1).wrapping_mul(0xbf58476d1ce4e5b9)),
        );
        let initial = new_random_hand(&mut rng, (pair_idx * 2 + 1) as u32);

        for swap in 0..2u8 {
            let nn_team = swap; // 0 in game A, 1 in game B
            let mut state = initial.clone();
            let mut step = 0usize;

            while state.phase == Phase::Playing && step < 260 {
                let Some(actor) = state.turn else {
                    break;
                };
                let slot = if team_of(actor) == nn_team {
                    ModelSlot::Primary
                } else {
                    opponent_slot
                };
                let view = state_to_view(&state, actor);

                // Configure active model slot across all rayon threads before parallel search.
                rayon::broadcast(|_| set_thread_model_slot(slot));
                set_thread_model_slot(slot);

                let resp = decide_with_search(&view, budget_ms);
                let decision = resp
                    .decision
                    .unwrap_or_else(|| fast_rollout_decision(&state, actor));

                if state
                    .apply_action(GameAction::from_decision(actor, decision))
                    .is_err()
                {
                    break;
                }
                step += 1;
            }

            if let Some(res) = &state.last_result {
                if res.win_team == nn_team {
                    nn_wins += 1;
                    nn_upgrades += res.upgrade as u64;
                    if res.upgrade >= 3 {
                        nn_double_ups += 1;
                    }
                } else {
                    baseline_wins += 1;
                    baseline_upgrades += res.upgrade as u64;
                    if res.upgrade >= 3 {
                        baseline_double_ups += 1;
                    }
                }
            }
        }
    }

    // Restore Primary NN slot across all threads
    rayon::broadcast(|_| set_thread_model_slot(ModelSlot::Primary));
    set_thread_model_slot(ModelSlot::Primary);

    let total_hands = nn_wins + baseline_wins;
    let nn_win_rate = if total_hands > 0 {
        (nn_wins as f64 * 100.0) / (total_hands as f64)
    } else {
        0.0
    };

    ArenaResult {
        total_hands,
        pairs: num_pairs,
        budget_ms,
        nn_wins,
        baseline_wins,
        nn_win_rate,
        nn_double_ups,
        baseline_double_ups,
        nn_upgrades,
        baseline_upgrades,
        elapsed_secs: start.elapsed().as_secs_f64(),
    }
}

fn write_f32_slice<W: Write>(w: &mut W, slice: &[f32]) -> Result<(), String> {
    let bytes = unsafe {
        std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice))
    };
    w.write_all(bytes).map_err(|e| format!("{e}"))
}
