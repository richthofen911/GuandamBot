use crate::cards::{Level, ACE};
use crate::config::RulesConfig;
use crate::types::{HandResult, Seat, Team};

#[inline]
pub const fn team_of(s: Seat) -> Team {
    s % 2
}

#[inline]
pub const fn partner_of(s: Seat) -> Seat {
    (s + 2) % 4
}

#[inline]
pub const fn next_seat(s: Seat) -> Seat {
    (s + 1) % 4
}

pub fn upgrade_amount(finish_order: &[Seat]) -> u8 {
    let head = finish_order[0];
    let partner = partner_of(head);
    let pos = finish_order.iter().position(|&s| s == partner).unwrap_or(3);
    match pos {
        1 => 3,
        2 => 2,
        _ => 1,
    }
}

pub fn is_double_down(finish_order: &[Seat]) -> bool {
    finish_order.len() >= 2 && team_of(finish_order[0]) == team_of(finish_order[1])
}

pub struct LevelInput<'a> {
    pub hand_no: u32,
    pub level: Level,
    pub level_team: Option<Team>,
    pub team_levels: [Level; 2],
    pub a_fails: [u8; 2],
    pub finish_order: &'a [Seat],
}

pub fn compute_hand_result(input: &LevelInput<'_>, cfg: &RulesConfig) -> HandResult {
    let fo = input.finish_order;
    let win_team = team_of(fo[0]);
    let upgrade = upgrade_amount(fo);
    let lt = input.level_team;
    let playing_a = |t: Team| lt == Some(t) && input.level == ACE;

    let mut levels = input.team_levels;
    let mut a_fails = input.a_fails;
    let mut a_reset_team: Option<Team> = None;
    let mut match_winner: Option<Team> = None;

    if playing_a(win_team) && upgrade >= 2 {
        match_winner = Some(win_team);
    } else {
        if let Some(t) = lt {
            if playing_a(t) {
                a_fails[t as usize] += 1;
                if let Some(limit) = cfg.a_fail_limit {
                    if a_fails[t as usize] >= limit {
                        levels[t as usize] = 2;
                        a_fails[t as usize] = 0;
                        a_reset_team = Some(t);
                    }
                }
            }
        }
        if !(a_reset_team == Some(win_team) && !cfg.upgrade_after_a_reset) {
            let wt = win_team as usize;
            levels[wt] = (levels[wt] + upgrade).min(ACE);
        }
    }

    HandResult {
        hand_no: input.hand_no,
        level: input.level,
        level_team: lt,
        finish_order: fo.to_vec(),
        win_team,
        upgrade,
        levels_before: input.team_levels,
        levels_after: levels,
        a_fails_after: a_fails,
        a_reset_team,
        match_winner,
    }
}
