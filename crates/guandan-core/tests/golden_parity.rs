use guandan_core::{
    generate_plays, valid_return_cards, valid_tribute_cards, CardId, Play, PlayerView,
};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
enum GoldenCase {
    Play {
        view: PlayerView,
        #[serde(rename = "expectedPlays")]
        expected_plays: Vec<Play>,
    },
    Tribute {
        view: PlayerView,
        #[serde(rename = "expectedCards")]
        expected_cards: Vec<CardId>,
    },
    Return {
        view: PlayerView,
        #[serde(rename = "expectedCards")]
        expected_cards: Vec<CardId>,
    },
}

#[test]
fn golden_parity_with_guandancomp() {
    let raw = include_str!("fixtures/golden.json");
    let cases: Vec<GoldenCase> = serde_json::from_str(raw).expect("failed to parse golden.json");
    assert!(cases.len() >= 100, "expected >= 100 golden cases, got {}", cases.len());

    let mut play_cases = 0usize;
    let mut tribute_cases = 0usize;
    let mut return_cases = 0usize;

    for (idx, case) in cases.iter().enumerate() {
        match case {
            GoldenCase::Play {
                view,
                expected_plays,
            } => {
                let to_beat = view
                    .trick
                    .as_ref()
                    .and_then(|t| t.last_play.as_ref())
                    .map(|lp| &lp.play.combo);
                let actual = generate_plays(&view.my_hand, view.level, &view.config, to_beat);
                assert_eq!(
                    actual.len(),
                    expected_plays.len(),
                    "case #{idx} play count mismatch (level={}, hand={:?}, to_beat={:?})",
                    view.level,
                    view.my_hand,
                    to_beat
                );
                for (pi, (a, e)) in actual.iter().zip(expected_plays.iter()).enumerate() {
                    assert_eq!(
                        a, e,
                        "case #{idx} play #{pi} mismatch (level={}, hand={:?})",
                        view.level, view.my_hand
                    );
                }
                play_cases += 1;
            }
            GoldenCase::Tribute {
                view,
                expected_cards,
            } => {
                let actual = valid_tribute_cards(&view.my_hand, view.level);
                assert_eq!(actual, *expected_cards, "case #{idx} tribute mismatch");
                tribute_cases += 1;
            }
            GoldenCase::Return {
                view,
                expected_cards,
            } => {
                let actual = valid_return_cards(&view.my_hand, view.level, &view.config);
                assert_eq!(actual, *expected_cards, "case #{idx} return mismatch");
                return_cases += 1;
            }
        }
    }
    println!(
        "Golden parity PASSED: {} play cases, {} tribute cases, {} return cases",
        play_cases, tribute_cases, return_cases
    );
}
