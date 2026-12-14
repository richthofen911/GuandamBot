use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::time::Instant;

use guandan_ai::{
    decide_fast, decide_with_search, generate_expert_dataset, generate_selfplay_dataset,
    init_neural_models, init_opponent_neural_models, run_paired_arena_vs, ModelSlot,
};
use guandan_core::PlayerView;
use serde::Deserialize;
use tracing::info;


#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
enum BenchCase {
    Play { view: PlayerView },
    Tribute { view: PlayerView },
    Return { view: PlayerView },
}

fn load_models(disable_nn: bool, weights_dir: &str) {
    if disable_nn {
        init_neural_models(None, None, None);
        eprintln!("Neural models disabled (--no-nn)");
        return;
    }
    let dir = PathBuf::from(weights_dir);
    let bp = dir.join("belief_net.gbnn");
    let vp = dir.join("value_net.gbnn");
    let pp = dir.join("policy_net.gbnn");
    let models = init_neural_models(
        bp.exists().then_some(bp.as_path()),
        vp.exists().then_some(vp.as_path()),
        pp.exists().then_some(pp.as_path()),
    );
    eprintln!(
        "Neural models ({}): belief={}, value={}, policy={}",
        weights_dir,
        models.belief.is_some(),
        models.value.is_some(),
        models.policy.is_some()
    );
}

fn parse_flag_value(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|pos| args.get(pos + 1))
        .cloned()
}

fn run_bench_search(fixture_path: &str, budget_ms: u64) {
    let raw = std::fs::read_to_string(fixture_path)
        .unwrap_or_else(|e| panic!("failed to read fixture {}: {}", fixture_path, e));
    let cases: Vec<BenchCase> = serde_json::from_str(&raw).expect("failed to parse fixture");
    let views: Vec<PlayerView> = cases
        .into_iter()
        .filter_map(|c| match c {
            BenchCase::Play { view } => Some(view),
            _ => None,
        })
        .collect();

    println!(
        "=== GuandamBot Search Benchmark (budget={}ms, threads={}) ===",
        budget_ms,
        rayon::current_num_threads()
    );

    let samples = [
        (
            "Early-game",
            views
                .iter()
                .find(|v| v.hand_counts.iter().sum::<usize>() >= 90),
        ),
        (
            "Mid-game",
            views.iter().find(|v| {
                let s: usize = v.hand_counts.iter().sum();
                (40..=65).contains(&s) && v.my_hand.len() >= 8
            }),
        ),
        (
            "Endgame",
            views.iter().find(|v| {
                let s: usize = v.hand_counts.iter().sum();
                (10..=28).contains(&s) && v.my_hand.len() >= 3
            }),
        ),
    ];

    for (tag, opt_v) in samples {
        if let Some(v) = opt_v {
            let t0 = Instant::now();
            let resp = decide_with_search(v, budget_ms);
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "\n[{}] hand={} total_rem={} level={} | wall={:.1}ms",
                tag,
                v.my_hand.len(),
                v.hand_counts.iter().sum::<usize>(),
                v.level,
                elapsed_ms
            );
            if let Some(th) = resp.thinking {
                println!("  Summary: {}", th.summary);
                for (i, c) in th.top_candidates.iter().take(3).enumerate() {
                    println!("  #{}: {} | {}", i + 1, c.label, c.reason);
                }
            }
        }
    }
}

fn run_bench_fast(fixture_path: &str) {
    let raw = std::fs::read_to_string(fixture_path)
        .unwrap_or_else(|e| panic!("failed to read fixture {}: {}", fixture_path, e));
    let cases: Vec<BenchCase> = serde_json::from_str(&raw).expect("failed to parse fixture");
    let views: Vec<PlayerView> = cases
        .into_iter()
        .map(|c| match c {
            BenchCase::Play { view } | BenchCase::Tribute { view } | BenchCase::Return { view } => {
                view
            }
        })
        .collect();

    let start = Instant::now();
    for v in &views {
        let _ = decide_fast(v);
    }
    let elapsed = start.elapsed();
    println!(
        "Fast bench: {} decisions in {:.2}ms ({:.1} us/decision)",
        views.len(),
        elapsed.as_secs_f64() * 1000.0,
        elapsed.as_secs_f64() * 1_000_000.0 / views.len() as f64
    );
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().collect();
    let disable_nn = args.iter().any(|a| a == "--no-nn");
    let weights_dir = parse_flag_value(&args, "--weights-dir").unwrap_or_else(|| "weights".into());
    let seed: u64 = parse_flag_value(&args, "--seed")
        .and_then(|s| s.parse().ok())
        .unwrap_or(20261207);

    if let Some(pos) = args.iter().position(|a| a == "--gen-data") {
        let num_hands: usize = args
            .get(pos + 1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(10_000);
        let out_dir = args
            .get(pos + 2)
            .map(|s| s.as_str())
            .unwrap_or("training/data");
        println!(
            "Generating {} fast self-play hands across {} CPU threads -> {} ...",
            num_hands,
            rayon::current_num_threads(),
            out_dir
        );
        let (samples, secs) =
            generate_selfplay_dataset(num_hands, out_dir, seed).expect("gen-data failed");
        println!(
            "Done! Generated {} samples from {} hands in {:.2}s ({:.0} hands/sec, {:.0} samples/sec)",
            samples,
            num_hands,
            secs,
            num_hands as f64 / secs,
            samples as f64 / secs
        );
        return;
    }

    load_models(disable_nn, &weights_dir);

    if let Some(pos) = args.iter().position(|a| a == "--gen-expert") {
        let num_hands: usize = args
            .get(pos + 1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(400);
        let worlds: usize = args
            .get(pos + 2)
            .and_then(|s| s.parse().ok())
            .unwrap_or(16);
        let out_dir = args
            .get(pos + 3)
            .map(|s| s.as_str())
            .unwrap_or("training/data");
        println!(
            "Generating {} Expert Iteration hands ({} worlds/move, {} CPU threads) -> {} ...",
            num_hands,
            worlds,
            rayon::current_num_threads(),
            out_dir
        );
        let stats = generate_expert_dataset(num_hands, worlds, out_dir, seed)
            .expect("gen-expert failed");
        println!(
            "Done! {} hands in {:.1}s ({:.2} hands/s) | belief/value={} | policy={}",
            stats.hands,
            stats.elapsed_secs,
            stats.hands_per_sec,
            stats.belief_samples,
            stats.policy_samples
        );
        println!(
            "METRIC:{}",
            serde_json::to_string(&serde_json::json!({
                "type": "selfplay_done",
                "hands": stats.hands,
                "worlds": stats.worlds_per_move,
                "beliefSamples": stats.belief_samples,
                "valueSamples": stats.value_samples,
                "policySamples": stats.policy_samples,
                "elapsedSec": stats.elapsed_secs,
                "handsPerSec": stats.hands_per_sec,
            }))
            .unwrap()
        );
        return;
    }

    if let Some(pos) = args.iter().position(|a| a == "--arena") {
        let pairs: usize = args
            .get(pos + 1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(10);
        let budget_ms: u64 = args
            .get(pos + 2)
            .and_then(|s| s.parse().ok())
            .unwrap_or(100);
        let opponent_dir = parse_flag_value(&args, "--opponent-weights-dir");
        let (opponent_slot, mode_tag, opp_label) = if let Some(ref odir) = opponent_dir {
            let dir = PathBuf::from(odir);
            let bp = dir.join("belief_net.gbnn");
            let vp = dir.join("value_net.gbnn");
            let pp = dir.join("policy_net.gbnn");
            let opp = init_opponent_neural_models(
                bp.exists().then_some(bp.as_path()),
                vp.exists().then_some(vp.as_path()),
                pp.exists().then_some(pp.as_path()),
            );
            let has_opp = opp.belief.is_some() || opp.value.is_some() || opp.policy.is_some();
            eprintln!(
                "Opponent models ({}): belief={}, value={}, policy={}",
                odir,
                opp.belief.is_some(),
                opp.value.is_some(),
                opp.policy.is_some()
            );
            if has_opp {
                (ModelSlot::Opponent, "champion", "Champion")
            } else {
                eprintln!(
                    "No opponent weights found in {}; falling back to Pure Search baseline.",
                    odir
                );
                (ModelSlot::Disabled, "baseline", "Baseline")
            }
        } else {
            (ModelSlot::Disabled, "baseline", "Baseline")
        };

        println!(
            "Running paired Arena: {} pairs ({} hands) @ {}ms/move (Candidate vs {}) ...",
            pairs,
            pairs * 2,
            budget_ms,
            opp_label
        );
        let res = run_paired_arena_vs(pairs, budget_ms, seed, opponent_slot);
        let net_upgrades = res.nn_upgrades as i64 - res.baseline_upgrades as i64;
        println!(
            "Arena Result [{}]: Candidate {}:{} {} ({:.1}%) | Double-ups {}:{} | Upgrades {}:{} ({:+}) | {:.1}s",
            mode_tag,
            res.nn_wins,
            res.baseline_wins,
            opp_label,
            res.nn_win_rate,
            res.nn_double_ups,
            res.baseline_double_ups,
            res.nn_upgrades,
            res.baseline_upgrades,
            net_upgrades,
            res.elapsed_secs
        );
        println!(
            "METRIC:{}",
            serde_json::to_string(&serde_json::json!({
                "type": "arena_done",
                "mode": mode_tag,
                "totalHands": res.total_hands,
                "nnWins": res.nn_wins,
                "baselineWins": res.baseline_wins,
                "winRate": res.nn_win_rate,
                "nnDoubleUps": res.nn_double_ups,
                "baselineDoubleUps": res.baseline_double_ups,
                "nnUpgrades": res.nn_upgrades,
                "baselineUpgrades": res.baseline_upgrades,
                "netUpgrades": net_upgrades,
                "elapsedSec": res.elapsed_secs,
            }))
            .unwrap()
        );
        return;
    }

    if let Some(pos) = args.iter().position(|a| a == "--bench") {
        let path = args
            .get(pos + 1)
            .map(|s| s.as_str())
            .unwrap_or("crates/guandan-core/tests/fixtures/golden.json");
        run_bench_fast(path);
        return;
    }
    if let Some(pos) = args.iter().position(|a| a == "--bench-search") {
        let budget_ms: u64 = args
            .get(pos + 1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(1000);
        let path = args
            .get(pos + 2)
            .map(|s| s.as_str())
            .unwrap_or("crates/guandan-core/tests/fixtures/golden.json");
        run_bench_search(path, budget_ms);
        return;
    }

    tracing_subscriber::fmt::init();

    let port: u16 = std::env::var("PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8787);
    let host: IpAddr = std::env::var("GUANDAM_BIND_HOST")
        .unwrap_or_else(|_| "127.0.0.1".into())
        .parse()
        .expect("GUANDAM_BIND_HOST must be an IP address");
    let addr = SocketAddr::new(host, port);

    let app = guandan_server::app();

    info!(
        "GuandamBot server listening on http://{} ({} CPU threads)",
        addr,
        rayon::current_num_threads()
    );
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .expect("failed to bind address");
    axum::serve(listener, app).await.expect("server error");
}
