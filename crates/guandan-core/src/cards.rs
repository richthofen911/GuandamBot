use serde::{Deserialize, Serialize};
use std::fmt;

pub type CardId = u8;
pub type Rank = u8; // 2..=14 (natural), 16 (small joker), 17 (big joker)
pub type Level = u8; // 2..=14

pub const DECK_SIZE: usize = 108;
pub const SMALL_JOKER: Rank = 16;
pub const BIG_JOKER: Rank = 17;
pub const ACE: Rank = 14;
pub const LEVEL_POWER: u8 = 15;
pub const NATURAL_RANKS: [Rank; 13] = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Suit {
    S = 0,
    H = 1,
    C = 2,
    D = 3,
}

pub const SUITS: [Suit; 4] = [Suit::S, Suit::H, Suit::C, Suit::D];

impl Suit {
    #[inline]
    pub const fn from_idx(idx: usize) -> Suit {
        SUITS[idx]
    }

    #[inline]
    pub const fn idx(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Suit::S => "♠",
            Suit::H => "♥",
            Suit::C => "♣",
            Suit::D => "♦",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CardSuit {
    S,
    H,
    C,
    D,
    J,
}

impl From<Suit> for CardSuit {
    #[inline]
    fn from(s: Suit) -> Self {
        match s {
            Suit::S => CardSuit::S,
            Suit::H => CardSuit::H,
            Suit::C => CardSuit::C,
            Suit::D => CardSuit::D,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Card {
    pub id: CardId,
    pub suit: CardSuit,
    pub rank: Rank,
    pub deck: u8,
}

#[inline]
pub const fn is_card_id(id: u8) -> bool {
    (id as usize) < DECK_SIZE
}

#[inline]
pub const fn card_of(id: CardId) -> Card {
    let deck = if id >= 54 { 1 } else { 0 };
    let i = id % 54;
    if i == 52 {
        Card {
            id,
            suit: CardSuit::J,
            rank: SMALL_JOKER,
            deck,
        }
    } else if i == 53 {
        Card {
            id,
            suit: CardSuit::J,
            rank: BIG_JOKER,
            deck,
        }
    } else {
        let suit = match i / 13 {
            0 => CardSuit::S,
            1 => CardSuit::H,
            2 => CardSuit::C,
            _ => CardSuit::D,
        };
        let rank = 2 + (i % 13);
        Card {
            id,
            suit,
            rank,
            deck,
        }
    }
}

#[inline]
pub const fn card_rank(id: CardId) -> Rank {
    let i = id % 54;
    if i == 52 {
        SMALL_JOKER
    } else if i == 53 {
        BIG_JOKER
    } else {
        2 + (i % 13)
    }
}

#[inline]
pub const fn card_suit_opt(id: CardId) -> Option<Suit> {
    let i = id % 54;
    if i >= 52 {
        None
    } else {
        Some(SUITS[(i / 13) as usize])
    }
}

#[inline]
pub const fn is_joker_rank(r: Rank) -> bool {
    r == SMALL_JOKER || r == BIG_JOKER
}

#[inline]
pub const fn is_wild(id: CardId, level: Level) -> bool {
    let i = id % 54;
    // H is suit index 1 -> i in 13..26
    i >= 13 && i < 26 && (2 + (i - 13)) == level
}

#[inline]
pub const fn rank_power(rank: Rank, level: Level) -> u8 {
    if rank == level {
        LEVEL_POWER
    } else {
        rank
    }
}

#[inline]
pub const fn card_power(id: CardId, level: Level) -> u8 {
    rank_power(card_rank(id), level)
}

/// Compact 128-bit bitset for tracking exact 0..107 card IDs in O(1) time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct CardBitset(pub u128);

impl CardBitset {
    pub const EMPTY: Self = Self(0);

    #[inline]
    pub fn from_slice(cards: &[CardId]) -> Self {
        let mut bits = 0u128;
        for &c in cards {
            debug_assert!((c as usize) < DECK_SIZE);
            bits |= 1u128 << c;
        }
        Self(bits)
    }

    #[inline]
    pub const fn insert(&mut self, id: CardId) {
        self.0 |= 1u128 << id;
    }

    #[inline]
    pub const fn remove(&mut self, id: CardId) {
        self.0 &= !(1u128 << id);
    }

    #[inline]
    pub const fn contains(self, id: CardId) -> bool {
        (self.0 & (1u128 << id)) != 0
    }

    #[inline]
    pub const fn len(self) -> u32 {
        self.0.count_ones()
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub fn to_vec(self) -> Vec<CardId> {
        let mut out = Vec::with_capacity(self.len() as usize);
        let mut bits = self.0;
        while bits != 0 {
            let tz = bits.trailing_zeros() as u8;
            out.push(tz);
            bits &= bits - 1;
        }
        out
    }
}

pub fn rank_label(r: Rank) -> &'static str {
    match r {
        2 => "2",
        3 => "3",
        4 => "4",
        5 => "5",
        6 => "6",
        7 => "7",
        8 => "8",
        9 => "9",
        10 => "10",
        11 => "J",
        12 => "Q",
        13 => "K",
        14 => "A",
        SMALL_JOKER => "小王",
        BIG_JOKER => "大王",
        _ => "?",
    }
}

pub fn card_label(id: CardId) -> String {
    let c = card_of(id);
    match c.suit {
        CardSuit::J => rank_label(c.rank).to_string(),
        CardSuit::S => format!("♠{}", rank_label(c.rank)),
        CardSuit::H => format!("♥{}", rank_label(c.rank)),
        CardSuit::C => format!("♣{}", rank_label(c.rank)),
        CardSuit::D => format!("♦{}", rank_label(c.rank)),
    }
}

impl fmt::Display for Suit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}
