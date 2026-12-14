use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum DoubleTributeTie {
    Clockwise,
    HeadPicksFirstPayer,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum DoubleTributeTieLeader {
    HeadNext,
    Third,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum FirstLeader {
    Seat(u8),
    Random(RandomTag),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum RandomTag {
    Random,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RulesConfig {
    pub joker_pair_in_full_house: bool,
    pub full_house_same_rank: bool,
    pub straight_flush_as_straight: bool,
    pub a_fail_limit: Option<u8>,
    pub upgrade_after_a_reset: bool,
    pub return_max_rank: u8,
    pub return_allow_level_card: bool,
    pub double_tribute_tie: DoubleTributeTie,
    pub double_tribute_tie_leader: DoubleTributeTieLeader,
    pub same_team_tribute: bool,
    pub first_leader: FirstLeader,
    pub public_return_card: bool,
}

impl Default for RulesConfig {
    fn default() -> Self {
        Self {
            joker_pair_in_full_house: true,
            full_house_same_rank: false,
            straight_flush_as_straight: false,
            a_fail_limit: Some(3),
            upgrade_after_a_reset: false,
            return_max_rank: 10,
            return_allow_level_card: false,
            double_tribute_tie: DoubleTributeTie::Clockwise,
            double_tribute_tie_leader: DoubleTributeTieLeader::HeadNext,
            same_team_tribute: true,
            first_leader: FirstLeader::Random(RandomTag::Random),
            public_return_card: true,
        }
    }
}
