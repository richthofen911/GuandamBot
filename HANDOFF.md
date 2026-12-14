# GuandamBot — Session Handoff Document

> **Updated:** 2026-12-08 (Phase 5 Core Complete + Formal H2H Verified)
> **Workspace:** `C:\Users\angel\Projects\GuandamBot`
> **Related Local Projects:**
> - Reference Game Engine & Opponent AI: `C:\Users\angel\Projects\guandancomp`
> - Headless Google Colab Pro API & Auth: `C:\Users\angel\Projects\ColabGPUInvoke`

---

## 1. Project Goal & Locked-In Architecture

Build a **super-strong Guandan (掼蛋) AI Bot** within a **≤ 20s per-move latency budget** (with structured human-readable Chinese thinking output) that integrates with `guandancomp` via HTTP `POST /decide` using native `PlayerView` JSON → `AIDecision` JSON.

- **Core Engine & Search (`Rust`):** Multi-core `rayon` parallel PIMC-MCTS (PUCT + selective 2-ply/3-ply tactical Minimax-Rollout + `ValueNetV2` leaf evaluation) + fast Endgame Alpha-Beta solver (`evaluate_state_fast`, transposition table), 100% rule parity with `guandancomp` (**714 golden states passing**).
- **Neural Models (`PyTorch CUDA` → `.gbnn` v2):**
  - **BeliefNetSeqV2**: 342-dim static card/pass features + 1-layer **GRU(24 → 128)** over recent 32 actions (`op_type = 6`, `GruFuseOp`, right-padded matching `pack_padded_sequence` bit-for-bit) → Pre-Norm ResNet-MLP (`384×2 → 162`).
  - **ValueNetV2 (348-dim)**: 324 base features + 24 team-race, high-card dominance (jokers/level/wildcards), and current-actor sprint/tempo features → ResNet-MLP (`256×2 → 1`).
  - **PolicyNetV2 (194-dim)**: Listwise candidate scorer (`POLICY_MAX_CANDS = 8`) → ResNet-MLP (`256×2 → 1`).
- **Training Orchestrator & Live Dashboard (`colab-trainer/`):** Local Node/Express server (`http://127.0.0.1:3002`) supporting both **Colab Pro GPUs** (`L4` / `T4 High-RAM` / `A100`) and **Local Machine (`LOCAL_CUDA`: RTX 4060 Laptop 8GB + i5-12450H 12T + 64GB RAM)**.

---

## 2. Phase 5 Upgrades Completed & Verified

### Rust Workspace (`crates/`)
- `crates/guandan-ai/src/nn.rs`
  - **Dual-Model Arena Slots**: Added `OPPONENT_MODELS` + thread-local `ModelSlot` (`Primary` / `Opponent` / `Disabled`), `init_opponent_neural_models`, and `set_thread_model_slot` for zero-overhead in-process `Candidate vs Champion` paired Arena.
  - **`.gbnn` v2 `GruFuseOp` (`op_type = 6`)**: Pure-Rust GRU sequence encoder + static feature concat, with `expected_input_dim()` auto-dispatch for seamless backward compatibility with legacy 342-dim Belief and 324-dim Value weights.
  - Unit tests passing (`model_slot_tls_switching_works`, `gru_fuse_op_handles_empty_and_padded_sequences`).
- `crates/guandan-ai/src/features.rs`
  - `BELIEF_STATIC_DIM = 342`, `BELIEF_SEQ_LEN = 32`, `BELIEF_STEP_DIM = 24`, **`BELIEF_IN_DIM = 1110`** (32-step right-padded action history tracking trick boundaries, passed table combo types/keys, bomb actions, and per-seat remaining card ratios).
  - `VALUE_BASE_DIM = 324`, **`VALUE_IN_DIM = 348`** (+24 team-race, bomb/joker/level/wildcard dominance, and current-actor sprint features).
- `crates/guandan-ai/src/search.rs`
  - **Selective Multi-Ply Tactical Minimax-Rollout** (`tactical_counter_decisions` + `tactical_minimax_rollout`): Phase A runs 2-ply counter-checks (opponent bomb interception / smart pass + partner cooperation); Phase B runs **3-ply lookahead** on the top-2 distinct PUCT contenders (eliminated redundant deterministic rollouts).
  - **Expanded Endgame Alpha-Beta Trigger**: `total_cards <= 32 || (total_cards <= 40 && min_active <= 7)` (and `<= 28 / <= 34 & min_active <= 6` in `search_root_expert`).
- `crates/guandan-ai/src/selfplay.rs` & `crates/guandan-server/src/main.rs`
  - Added `run_paired_arena_vs(..., opponent_slot)` and CLI flag `--opponent-weights-dir <dir>` on `--arena`, emitting `mode` (`champion`/`baseline`) and `netUpgrades`.
  - Local release binary `target/release/guandan-server.exe` is compiled and up to date with all Phase 5 changes.

### PyTorch Training (`training/train.py`)
- Implemented `BeliefNetSeqV2` (`pack_padded_sequence` GRU + ResNet-MLP) with `.gbnn` v2 `op_type = 6` export, stride validation in `load_concat_bin`, and 2.5× lower peak RAM in `train_belief`.
- Updated `VALUE_IN = 348`.

### Orchestrator, Dashboard & Formal H2H (`colab-trainer/`)
- `colab-trainer/server/orchestrator.js`
  - **Arena Gating**: Trains into `weights_candidate/`, evaluates Candidate vs Champion (or Baseline), promotes to `weights/` (and downloads locally in Colab mode) only when `winRate > threshold || (winRate >= threshold && netUpgrades >= 0)`.
  - **Upgraded `LOCAL_CUDA` Pipeline**: Persistent 6-iteration sliding-window replay buffer under `training/replay_local/iter_XXXX`, reusable 12,000-hand `training/replay_local/data_bootstrap_seq/`, and `RAYON_NUM_THREADS` cap (default `totalCores - 2 = 10` on 12-thread laptop).
- `colab-trainer/public/index.html`
  - Added Gating controls (`arenaGating`, `arenaMode`, `gatingThreshold`), `PROMOTED`/`REJECTED` badges, and color-coded Arena chart markers.
- `colab-trainer/run_h2h_colab.mjs`
  - Reusable headless Colab paired duplicate H2H harness pitting `GuandamBot` HTTP server against `guandancomp-Advanced` (`createAdvancedPolicy({ search: true, allPhases: true })`) with Node 24 native TS execution.

---

## 3. Verified Phase 5 Champion Weights & Formal H2H Results

### Current Production Champion in `weights/` (Promoted Phase 5 L4 Iter 3)
- `weights/belief_net.gbnn` — `3,500.2 KB` (GRU `BeliefNetSeqV2`, `val_bce = 0.4179–0.4313`)
- `weights/value_net.gbnn` — `1,384.1 KB` (348-dim `ValueNetV2`, `val_loss = 0.1120`, `win_acc = 82.78%`)
- `weights/policy_net.gbnn` — `1,230.1 KB` (`PolicyNetV2`, `Top-1 = 54.42%`, `Top-3 = 87.58%`)
- **Champion Gating Progression on Colab L4 (40 paired hands @ 150ms):**
  - Iter 1 vs Phase 4 Champion: `21 : 19 (52.5%)` → **PROMOTED**
  - Iter 2 vs Iter 1 Champion: `17 : 23 (42.5%)` → **REJECTED** (regression blocked)
  - Iter 3 vs Iter 1 Champion: **`22 : 18 (55.0%)` | Double-ups `12 : 8` | Upgrades `49 : 37` (+12)** → **PROMOTED**

### Formal Paired Duplicate H2H vs `guandancomp-Advanced` (Colab L4, 60 Hands)
| Suite | Paired Hands | Win Record (Rate) | Double-Ups | Total Upgrades (Net) | Pair Sweeps (W / Split / L) | Mean / P95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **200ms / move** | 40 (20 pairs) | **`31 : 9` (`77.5%`)** | **`20 : 3`** (6.7×) | **`75 : 16` (`+59`)** | **`11 / 9 / 0`** (0 sweeps lost!) | Bot `102.2 / 206.3ms` vs Adv `109.7 / 206.6ms` |
| **1000ms / move** | 20 (10 pairs) | **`13 : 7` (`65.0%`)** | **`6 : 2`** (3.0×) | **`28 : 12` (`+16`)** | **`4 / 5 / 1`** | Bot `412.7 / 1006.2ms` vs Adv `291.0 / 1002.4ms` |
| **Combined Total** | **60 (30 pairs)** | **`44 : 16` (`73.3%`, ~+175 Elo)** | **`26 : 5`** (5.2×) | **`103 : 28` (`+75`)** | **`15 / 14 / 1`** | All within budget |
| *Phase 2 Baseline* | *20* | *`11 : 9` (`55.0%`, ~+35 Elo)* | — | *`29 : 16` (`+13`)* | — | — |

---

## 4. Key Diagnostic Finding from Local 8-Iter Run (Important!)

We ran an 8-iteration local `LOCAL_CUDA` job (`8 × 600 hands × 16 worlds`, 6-iter replay buffer, 10 CPU threads + RTX 4060):
- **Hardware Performance:** Completed all 8 iterations in **93 minutes (~11.6 min/iter)** with **0 disconnects / 0 timeouts** — faster and far more reliable than Colab L4!
- **Arena Gating Result:** **0 / 8 promoted** (`149 : 171 = 46.6%`, net upgrades `-57`), cleanly protecting the `73.3%` Champion in `weights/`.
- **Critical Paradox Discovered:**
  - `ValueNetV2` hit an all-time record: **`val_loss = 0.1001`**, **`win_acc = 85.31%`** (up from `82.78%` on 160K samples!).
  - `PolicyNetV2` hit an all-time record: **`Top-1 = 56.24%`**, **`Top-3 = 88.64%`** (up from `54.42%` / `87.58%`!).
  - **YET `BeliefNetSeqV2` degraded monotonically:** `val_bce` worsened from `0.4179 → 0.4313 → 0.4494` as 160K exploratory self-play samples (`explore_temp = 0.45` in early moves) diluted the 537K bootstrap dataset while only training 10 epochs!
  - Because all 3 models are currently **bundled in an all-or-nothing gate**, the degraded `BeliefNet` dragged down the stronger `ValueNet` + `PolicyNet` in Arena.
- **Preserved Artifacts on Disk:**
  - `weights/` still holds the undefeated `73.3%` Phase 5 Champion.
  - `weights_candidate/` still holds the Iter 8 candidate (`ValueNet 84.6%/0.101`, `PolicyNet 56.1%`).
  - `training/replay_local/` holds the 6 latest replay iterations (`iter_0003`..`iter_0008`, ~160K samples) + `data_bootstrap_seq/`.

---

## 5. Immediate Next Steps for New Session

1. **2-Minute Ablation Test (Zero Retraining):**
   - Test **Champion `belief_net.gbnn` + Candidate `value_net.gbnn` + Candidate `policy_net.gbnn`** vs **Champion** in a 40-hand paired Arena (`--arena 20 150`) to confirm whether `BeliefNet` degradation caused the `0/8` rejection!
2. **Per-Model Independent Gating (`orchestrator.js`):**
   - Decouple the all-or-nothing 3-model gate so `BeliefNet` and `ValueNet + PolicyNet` can be gated & promoted independently (a worse `BeliefNet` can never block a stronger `ValueNet/PolicyNet`).
3. **Purify `BeliefNet` Training Data (`selfplay.rs` & `train.py`):**
   - Stop recording noisy exploratory steps (`explore_temp > 0`) into `belief_data.bin` (or lower `explore_temp` / only log `belief` on greedy moves), and train `BeliefNetSeqV2` for 14–16 epochs (or warm-start from previous best weights) so `val_bce` drops below `0.41` instead of drifting up to `0.45`.
4. **Tribute / Return Neural Evaluation:**
   - Extend `decide_with_search` beyond `Phase::Playing` to evaluate Tribute/Return candidates using `ValueNetV2`.

---

## 6. Operational Notes

- **Rust PATH on Windows:** `$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"` before `cargo`.
- **Local Machine Specs:** `i5-12450H` (8C/12T), `64 GB RAM`, `RTX 4060 Laptop (8 GB)` — **ideal for overnight plugged-in `LOCAL_CUDA` training** (`RAYON_NUM_THREADS=10`). Still ask user before starting heavy local runs.
- **Colab L4 Best Use:** Daytime off-laptop H2H benchmarks (`node colab-trainer/run_h2h_colab.mjs`) when user doesn't want laptop fan noise.
- **Dashboard Startup:** `node colab-trainer/server/index.js` → `http://127.0.0.1:3002`.
