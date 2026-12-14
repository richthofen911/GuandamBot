use crate::cards::{CardId, Level};
use crate::combos::{beats, generate_plays};
use crate::config::RulesConfig;
use crate::levels::{compute_hand_result, next_seat, partner_of, LevelInput};
use crate::tribute::{assign_tribute, leader_after_tribute, valid_return_cards, valid_tribute_cards};
use crate::types::{
    AIDecision, GameAction, HandResult, LastPlay, PaidTribute, Phase, Seat, Team, TributeState,
    TrickEntry, TrickState, SEATS,
};

/// Fast mutable-friendly full game state for simulation, MCTS, and endgame search.
#[derive(Debug, Clone)]
pub struct GameState {
    pub config: RulesConfig,
    pub phase: Phase,
    pub hand_no: u32,
    pub team_levels: [Level; 2],
    pub a_fails: [u8; 2],
    pub level: Level,
    pub level_team: Option<Team>,
    pub hands: [Vec<CardId>; 4],
    pub turn: Option<Seat>,
    pub trick: Option<TrickState>,
    pub previous_trick: Option<TrickState>,
    pub public_history: Vec<TrickEntry>,
    pub finish_order: Vec<Seat>,
    pub played_cards: Vec<CardId>,
    pub tribute: Option<TributeState>,
    pub last_result: Option<HandResult>,
    pub match_winner: Option<Team>,
}

impl GameState {
    #[inline]
    pub fn is_active(&self, seat: Seat) -> bool {
        !self.finish_order.contains(&seat)
    }

    #[inline]
    pub fn next_active(&self, seat: Seat) -> Seat {
        let mut s = seat;
        for _ in 0..4 {
            s = next_seat(s);
            if self.is_active(s) {
                return s;
            }
        }
        seat
    }

    pub fn pending_actors(&self) -> Vec<Seat> {
        match self.phase {
            Phase::Tribute => {
                if let Some(t) = &self.tribute {
                    t.payers
                        .iter()
                        .copied()
                        .filter(|&s| !t.paid.iter().any(|p| p.from == s))
                        .collect()
                } else {
                    Vec::new()
                }
            }
            Phase::Return => {
                if let Some(t) = &self.tribute {
                    t.links
                        .iter()
                        .filter(|l| l.return_card.is_none())
                        .map(|l| l.to)
                        .collect()
                } else {
                    Vec::new()
                }
            }
            Phase::Playing => self.turn.into_iter().collect(),
            _ => Vec::new(),
        }
    }

    pub fn legal_decisions(&self, seat: Seat) -> Vec<AIDecision> {
        if !self.pending_actors().contains(&seat) {
            return Vec::new();
        }
        let hand = &self.hands[seat as usize];
        match self.phase {
            Phase::Tribute => valid_tribute_cards(hand, self.level)
                .into_iter()
                .map(|card| AIDecision::Tribute { card })
                .collect(),
            Phase::Return => valid_return_cards(hand, self.level, &self.config)
                .into_iter()
                .map(|card| AIDecision::ReturnTribute { card })
                .collect(),
            Phase::Playing => {
                let to_beat = self
                    .trick
                    .as_ref()
                    .and_then(|t| t.last_play.as_ref())
                    .map(|lp| &lp.play.combo);
                let mut out: Vec<AIDecision> =
                    generate_plays(hand, self.level, &self.config, to_beat)
                        .into_iter()
                        .map(|play| AIDecision::Play { play })
                        .collect();
                if to_beat.is_some() {
                    out.push(AIDecision::Pass);
                }
                out
            }
            _ => Vec::new(),
        }
    }

    /// Apply an action in-place for maximum simulation speed.
    pub fn apply_action(&mut self, action: GameAction) -> Result<(), &'static str> {
        match action {
            GameAction::Tribute { seat, card } => self.apply_tribute(seat, card),
            GameAction::ReturnTribute { seat, card } => self.apply_return_tribute(seat, card),
            GameAction::Play { seat, play } => self.apply_play(seat, play),
            GameAction::Pass { seat } => self.apply_pass(seat),
        }
    }

    fn apply_tribute(&mut self, seat: Seat, card: CardId) -> Result<(), &'static str> {
        if self.phase != Phase::Tribute {
            return Err("WRONG_PHASE");
        }
        let pos = self.hands[seat as usize]
            .iter()
            .position(|&c| c == card)
            .ok_or("CARD_NOT_IN_HAND")?;
        self.hands[seat as usize].swap_remove(pos);

        let t = self.tribute.as_mut().ok_or("WRONG_PHASE")?;
        t.paid.push(PaidTribute { from: seat, card });
        if t.paid.len() == t.payers.len() {
            let links = assign_tribute(
                t.kind,
                &t.paid,
                &t.receivers,
                &t.payers,
                self.level,
                &self.config,
            );
            for l in &links {
                self.hands[l.to as usize].push(l.card);
            }
            t.links = links;
            self.phase = Phase::Return;
        }
        Ok(())
    }

    fn apply_return_tribute(&mut self, seat: Seat, card: CardId) -> Result<(), &'static str> {
        if self.phase != Phase::Return {
            return Err("WRONG_PHASE");
        }
        let pos = self.hands[seat as usize]
            .iter()
            .position(|&c| c == card)
            .ok_or("CARD_NOT_IN_HAND")?;
        self.hands[seat as usize].swap_remove(pos);

        let t = self.tribute.as_mut().ok_or("WRONG_PHASE")?;
        let link = t
            .links
            .iter_mut()
            .find(|l| l.to == seat && l.return_card.is_none())
            .ok_or("NOT_A_PAYER")?;
        let from_seat = link.from;
        link.return_card = Some(card);
        self.hands[from_seat as usize].push(card);

        if t.links.iter().all(|l| l.return_card.is_some()) {
            let prev_fo = self
                .last_result
                .as_ref()
                .map(|r| r.finish_order.as_slice())
                .unwrap_or(&[]);
            let leader =
                leader_after_tribute(t.kind, &t.links, prev_fo, self.level, &self.config);
            self.phase = Phase::Playing;
            self.turn = Some(leader);
            self.trick = Some(TrickState {
                leader,
                last_play: None,
                passed: Vec::new(),
                history: Vec::new(),
            });
        }
        Ok(())
    }

    fn apply_play(&mut self, seat: Seat, play: crate::types::Play) -> Result<(), &'static str> {
        if self.phase != Phase::Playing || self.turn != Some(seat) {
            return Err("NOT_YOUR_TURN");
        }
        let trick = self.trick.as_mut().ok_or("WRONG_PHASE")?;
        if let Some(lp) = &trick.last_play {
            if !beats(&play.combo, &lp.play.combo) {
                return Err("CANNOT_BEAT");
            }
        }
        let hand = &mut self.hands[seat as usize];
        for &c in &play.cards {
            let pos = hand.iter().position(|&x| x == c).ok_or("CARD_NOT_IN_HAND")?;
            hand.swap_remove(pos);
        }
        let hand_empty = hand.is_empty();
        self.played_cards.extend_from_slice(&play.cards);
        self.public_history.push(TrickEntry {
            seat,
            play: Some(play.clone()),
        });
        trick.history.push(TrickEntry {
            seat,
            play: Some(play.clone()),
        });
        trick.last_play = Some(LastPlay { seat, play });
        trick.passed.clear();

        if hand_empty {
            self.finish_order.push(seat);
            if self.finish_order.contains(&partner_of(seat)) || self.finish_order.len() >= 3 {
                let mut s = seat;
                for _ in 0..4 {
                    s = next_seat(s);
                    if !self.finish_order.contains(&s) {
                        self.finish_order.push(s);
                    }
                }
                self.finish_hand();
                return Ok(());
            }
        }
        self.turn = Some(self.next_active(seat));
        Ok(())
    }

    fn apply_pass(&mut self, seat: Seat) -> Result<(), &'static str> {
        if self.phase != Phase::Playing || self.turn != Some(seat) {
            return Err("NOT_YOUR_TURN");
        }
        let last_seat = self
            .trick
            .as_ref()
            .and_then(|t| t.last_play.as_ref())
            .map(|lp| lp.seat)
            .ok_or("CANNOT_PASS_ON_LEAD")?;

        self.public_history.push(TrickEntry { seat, play: None });
        let all_others_passed = {
            let trick = self.trick.as_mut().unwrap();
            trick.passed.push(seat);
            trick.history.push(TrickEntry { seat, play: None });
            SEATS
                .iter()
                .copied()
                .filter(|&s| s != last_seat && !self.finish_order.contains(&s))
                .all(|s| trick.passed.contains(&s))
        };

        if all_others_passed {
            let jiefeng = !self.is_active(last_seat);
            let leader = if !jiefeng {
                last_seat
            } else if self.is_active(partner_of(last_seat)) {
                partner_of(last_seat)
            } else {
                self.next_active(last_seat)
            };
            self.previous_trick = self.trick.take();
            self.trick = Some(TrickState {
                leader,
                last_play: None,
                passed: Vec::new(),
                history: Vec::new(),
            });
            self.turn = Some(leader);
        } else {
            self.turn = Some(self.next_active(seat));
        }
        Ok(())
    }

    fn finish_hand(&mut self) {
        let result = compute_hand_result(
            &LevelInput {
                hand_no: self.hand_no,
                level: self.level,
                level_team: self.level_team,
                team_levels: self.team_levels,
                a_fails: self.a_fails,
                finish_order: &self.finish_order,
            },
            &self.config,
        );
        let over = result.match_winner.is_some();
        self.team_levels = result.levels_after;
        self.a_fails = result.a_fails_after;
        if !over {
            self.level = result.levels_after[result.win_team as usize];
            self.level_team = Some(result.win_team);
        }
        self.phase = if over {
            Phase::MatchOver
        } else {
            Phase::HandOver
        };
        self.turn = None;
        self.match_winner = result.match_winner;
        self.last_result = Some(result);
    }
}
