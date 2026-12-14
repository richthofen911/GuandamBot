use serde::{Deserialize, Serialize};

use crate::cards::{CardId, Level, Rank, Suit};
use crate::config::RulesConfig;

pub type Seat = u8; // 0..=3
pub type Team = u8; // 0..=1
pub const SEATS: [Seat; 4] = [0, 1, 2, 3];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ComboType {
    Single,
    Pair,
    Triple,
    FullHouse,
    Straight,
    Tube,
    Plate,
    Bomb,
    StraightFlush,
    JokerBomb,
}

impl ComboType {
    #[inline]
    pub const fn type_order(self) -> u8 {
        match self {
            ComboType::Single => 0,
            ComboType::Pair => 1,
            ComboType::Triple => 2,
            ComboType::FullHouse => 3,
            ComboType::Straight => 4,
            ComboType::Tube => 5,
            ComboType::Plate => 6,
            ComboType::Bomb | ComboType::StraightFlush | ComboType::JokerBomb => 7,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Combo {
    #[serde(rename = "type")]
    pub combo_type: ComboType,
    pub key: u8,
    pub size: u8,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub suit: Option<Suit>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ComboSignature {
    #[serde(rename = "type")]
    pub combo_type: ComboType,
    pub key: u8,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub suit: Option<Suit>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WildAssignment {
    pub card_id: CardId,
    pub rank: Rank,
    pub suit: Suit,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Play {
    pub cards: Vec<CardId>,
    pub combo: Combo,
    pub wild_assignments: Vec<WildAssignment>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Phase {
    Waiting,
    Tribute,
    Return,
    Playing,
    HandOver,
    MatchOver,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrickEntry {
    pub seat: Seat,
    pub play: Option<Play>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LastPlay {
    pub seat: Seat,
    pub play: Play,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrickState {
    pub leader: Seat,
    pub last_play: Option<LastPlay>,
    pub passed: Vec<Seat>,
    pub history: Vec<TrickEntry>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum TributeKind {
    Single,
    Double,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PaidTribute {
    pub from: Seat,
    pub card: CardId,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TributeLink {
    pub from: Seat,
    pub to: Seat,
    pub card: CardId,
    pub return_card: Option<CardId>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TributeLinkView {
    pub from: Seat,
    pub to: Seat,
    pub card: CardId,
    pub returned: bool,
    pub return_card: Option<CardId>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TributeState {
    pub kind: TributeKind,
    pub payers: Vec<Seat>,
    pub receivers: Vec<Seat>,
    pub paid: Vec<PaidTribute>,
    pub links: Vec<TributeLink>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TributeView {
    pub kind: TributeKind,
    pub payers: Vec<Seat>,
    pub receivers: Vec<Seat>,
    pub paid: Vec<PaidTribute>,
    pub links: Vec<TributeLinkView>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AntiTributeJoker {
    pub seat: Seat,
    pub count: u8,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HandResult {
    pub hand_no: u32,
    pub level: Level,
    pub level_team: Option<Team>,
    pub finish_order: Vec<Seat>,
    pub win_team: Team,
    pub upgrade: u8,
    pub levels_before: [Level; 2],
    pub levels_after: [Level; 2],
    pub a_fails_after: [u8; 2],
    pub a_reset_team: Option<Team>,
    pub match_winner: Option<Team>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum PendingDuty {
    Play,
    Tribute,
    Return,
}

/// Exact wire-compatible mirror of `guandancomp`'s `PlayerView`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlayerView {
    pub seat: Seat,
    #[serde(default)]
    pub config: RulesConfig,
    pub phase: Phase,
    pub hand_no: u32,
    pub team_levels: [Level; 2],
    pub a_fails: [u8; 2],
    pub level: Level,
    pub level_team: Option<Team>,
    pub my_hand: Vec<CardId>,
    pub hand_counts: [usize; 4],
    pub turn: Option<Seat>,
    pub trick: Option<TrickState>,
    #[serde(default)]
    pub previous_trick: Option<TrickState>,
    #[serde(default)]
    pub public_history: Vec<TrickEntry>,
    pub finish_order: Vec<Seat>,
    pub played_cards: Vec<CardId>,
    pub tribute: Option<TributeView>,
    pub anti_tribute: Option<Vec<Seat>>,
    #[serde(default)]
    pub anti_tribute_jokers: Option<Vec<AntiTributeJoker>>,
    pub my_duty: Option<PendingDuty>,
    pub last_result: Option<HandResult>,
    pub match_winner: Option<Team>,
}

/// Exact wire-compatible mirror of `guandancomp`'s `AIDecision`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum AIDecision {
    Tribute { card: CardId },
    ReturnTribute { card: CardId },
    Play { play: Play },
    Pass,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GameAction {
    Tribute { seat: Seat, card: CardId },
    ReturnTribute { seat: Seat, card: CardId },
    Play { seat: Seat, play: Play },
    Pass { seat: Seat },
}

impl GameAction {
    pub fn from_decision(seat: Seat, d: AIDecision) -> Self {
        match d {
            AIDecision::Tribute { card } => GameAction::Tribute { seat, card },
            AIDecision::ReturnTribute { card } => GameAction::ReturnTribute { seat, card },
            AIDecision::Play { play } => GameAction::Play { seat, play },
            AIDecision::Pass => GameAction::Pass { seat },
        }
    }
}
