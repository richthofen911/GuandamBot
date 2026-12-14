import { execFile, spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import {
  createGpuRuntime,
  deleteRuntime,
  downloadFileFromColab,
  executeOnColabRuntime,
  getRuntime,
  getValidAccessToken,
  listRuntimes,
  uploadFileToColab,
} from './colabClient.js';

const execFileAsync = promisify(execFile);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
export const REPO_ROOT = path.resolve(__dirname, '..', '..');

export class TrainingOrchestrator {
  constructor() {
    this.subscribers = new Set();
    this.abortController = null;
    this.localChild = null;
    this.resetState();
  }

  resetState() {
    this.state = {
      running: false,
      phase: 'idle', // idle | provisioning | uploading | compiling | selfplay | training | arena | downloading | completed | stopped | error
      runtimeName: '',
      accelerator: 'L4',
      shape: 'SHAPE_STANDARD',
      gpuName: '',
      cpuCores: 0,
      vramMb: 0,
      iteration: 0,
      totalIterations: 1,
      selfplayProgress: null,
      startedAt: null,
      finishedAt: null,
      error: '',
      config: null,
      downloadedWeights: [],
      gating: {
        enabled: true,
        mode: 'champion',
        threshold: 52,
        promotedCount: 0,
        rejectedCount: 0,
        lastPromotedIter: 0,
        history: [],
      },
      metrics: {
        belief: [],
        value: [],
        policy: [],
        selfplay: [],
        arena: [],
      },
      logs: [],
    };
  }

  getPublicState() {
    const { logs, ...rest } = this.state;
    return {
      ...rest,
      logCount: logs.length,
    };
  }

  subscribe(res) {
    this.subscribers.add(res);
    // Send full snapshot on connect
    res.write(
      `data: ${JSON.stringify({
        type: 'snapshot',
        state: this.getPublicState(),
        logs: this.state.logs.slice(-250),
      })}\n\n`
    );
  }

  unsubscribe(res) {
    this.subscribers.delete(res);
  }

  broadcast(event) {
    const payload = `data: ${JSON.stringify(event)}\n\n`;
    for (const res of this.subscribers) {
      try {
        res.write(payload);
      } catch {
        this.subscribers.delete(res);
      }
    }
  }

  log(text) {
    const line = String(text);
    const entry = { ts: new Date().toISOString(), text: line };
    this.state.logs.push(entry);
    if (this.state.logs.length > 800) {
      this.state.logs.splice(0, this.state.logs.length - 800);
    }
    this.broadcast({ type: 'log', entry });
  }

  setPhase(phase) {
    this.state.phase = phase;
    this.broadcast({ type: 'state', state: this.getPublicState() });
  }

  handleRemoteLine(line) {
    const trimmed = String(line).trim();
    if (trimmed.startsWith('METRIC:')) {
      try {
        const m = JSON.parse(trimmed.slice('METRIC:'.length));
        this.handleMetric(m);
        return;
      } catch {
        // Fall through to normal log
      }
    }
    this.log(trimmed);
  }

  handleMetric(m) {
    switch (m.type) {
      case 'phase':
        if (m.phase) this.state.phase = m.phase;
        if (m.iteration != null) this.state.iteration = m.iteration;
        break;
      case 'hw_info':
        if (m.gpuName) this.state.gpuName = m.gpuName;
        if (m.cpuCores) this.state.cpuCores = m.cpuCores;
        break;
      case 'gpu_info':
        if (m.gpuName) this.state.gpuName = m.gpuName;
        break;
      case 'selfplay_progress':
        this.state.selfplayProgress = m;
        break;
      case 'selfplay_done':
        this.state.selfplayProgress = {
          done: m.hands,
          total: m.hands,
          handsPerSec: m.handsPerSec,
          elapsedSec: m.elapsedSec,
        };
        this.state.metrics.selfplay.push({
          iteration: this.state.iteration,
          ...m,
        });
        break;
      case 'train_epoch':
        if (m.vramMb) this.state.vramMb = Math.max(this.state.vramMb, m.vramMb);
        if (m.model === 'belief') this.state.metrics.belief.push(m);
        else if (m.model === 'value') this.state.metrics.value.push(m);
        else if (m.model === 'policy') this.state.metrics.policy.push(m);
        break;
      case 'arena_done':
        this.state.metrics.arena.push({
          iteration: this.state.iteration,
          ...m,
        });
        break;
      case 'gate_result': {
        const entry = {
          iteration: m.iteration ?? this.state.iteration,
          promoted: Boolean(m.promoted),
          mode: m.mode || this.state.gating.mode,
          winRate: Number(m.winRate ?? 0),
          netUpgrades: Number(m.netUpgrades ?? 0),
          threshold: Number(m.threshold ?? this.state.gating.threshold),
          totalHands: Number(m.totalHands ?? 0),
        };
        if (entry.promoted) {
          this.state.gating.promotedCount += 1;
          this.state.gating.lastPromotedIter = entry.iteration;
        } else {
          this.state.gating.rejectedCount += 1;
        }
        this.state.gating.history.push(entry);
        const lastArena = this.state.metrics.arena[this.state.metrics.arena.length - 1];
        if (lastArena && lastArena.iteration === entry.iteration) {
          lastArena.promoted = entry.promoted;
          lastArena.threshold = entry.threshold;
        }
        break;
      }
      default:
        break;
    }
    this.broadcast({ type: 'metric', metric: m, state: this.getPublicState() });
  }

  async packageSourceTarball() {
    const tmpTar = path.join(os.tmpdir(), `guandambot_src_${Date.now()}.tar.gz`);
    const includePaths = ['Cargo.toml', 'Cargo.lock', 'crates', 'training/train.py'].filter((rel) =>
      fs.existsSync(path.join(REPO_ROOT, rel))
    );
    await execFileAsync(
      'tar',
      [
        '--exclude=crates/guandan-core/tests/fixtures',
        '--exclude=target',
        '-czf',
        tmpTar,
        '-C',
        REPO_ROOT,
        ...includePaths,
      ],
      { windowsHide: true }
    );
    const buf = fs.readFileSync(tmpTar);
    try {
      fs.unlinkSync(tmpTar);
    } catch {
      // ignore
    }
    return buf;
  }

  buildSetupAndCompileScript(cfg) {
    return `
import json, os, shutil, subprocess, time

def emit(obj):
    print("METRIC:" + json.dumps(obj, separators=(",", ":")), flush=True)

def run_stream(cmd, cwd=None, env=None):
    print(f"$ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd, cwd=cwd, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1
    )
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command exited with code {rc}: {' '.join(cmd)}")

# 1. Hardware info
gpu_name = "Unknown GPU"
try:
    gpu_out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        text=True
    ).strip()
    gpu_name = gpu_out
    print("[HW] GPU:", gpu_out, flush=True)
except Exception as e:
    print("[HW] nvidia-smi note:", e, flush=True)

cpu_cores = os.cpu_count() or 4
total, used, free = shutil.disk_usage("/content")
print(f"[HW] CPU cores: {cpu_cores} | Disk free: {free / (1024**3):.1f} GiB", flush=True)
emit({"type": "hw_info", "gpuName": gpu_name, "cpuCores": cpu_cores})

# 2. Extract source & move warm-start weights if uploaded
src_dir = "/content/guandambot"
os.makedirs(src_dir, exist_ok=True)
os.makedirs(os.path.join(src_dir, "weights"), exist_ok=True)
run_stream(["tar", "-xzf", "/content/guandambot_src.tar.gz", "-C", src_dir])
for wname in ["belief_net.gbnn", "value_net.gbnn", "policy_net.gbnn"]:
    warm_src = f"/content/warm_{wname}"
    if os.path.exists(warm_src):
        shutil.copy2(warm_src, os.path.join(src_dir, "weights", wname))
        print(f"[WARM-START] Loaded initial weights/{wname}", flush=True)

# 3. Install Rust & compile release binary
emit({"type": "phase", "phase": "compiling", "iteration": 0})
env = os.environ.copy()
cargo_bin = os.path.expanduser("~/.cargo/bin")
env["PATH"] = cargo_bin + ":" + env.get("PATH", "")

if not shutil.which("cargo", path=env["PATH"]):
    print("[RUST] Installing rustup minimal toolchain...", flush=True)
    run_stream(
        ["bash", "-lc", "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal"],
        env=env
    )

run_stream(["rustc", "--version"], env=env)
t_build = time.time()
run_stream(["cargo", "build", "--release", "--bin", "guandan-server"], cwd=src_dir, env=env)
print(f"[RUST] Release build completed in {time.time() - t_build:.1f}s", flush=True)

bin_path = os.path.join(src_dir, "target", "release", "guandan-server")

# 4. Fast Belief Bootstrap (12,000 hands in ~7-12s -> ~500K diverse belief samples)
bootstrap_dir = "/content/work/data_bootstrap_seq"
os.makedirs(bootstrap_dir, exist_ok=True)
if not os.path.exists(os.path.join(bootstrap_dir, "belief_data.bin")):
    print("\\n========== BELIEF BOOTSTRAP (12,000 fast hands) ==========", flush=True)
    run_stream([
        bin_path, "--gen-data", "12000", bootstrap_dir, "--seed", str(${Number(cfg.seed)} + 777),
    ], cwd=src_dir, env=env)
print("[SETUP] Environment ready for per-iteration Expert Iteration!", flush=True)
`.trim();
  }

  buildSingleIterationScript(cfg, it) {
    return `
import glob, json, os, shutil, subprocess, sys

def emit(obj):
    print("METRIC:" + json.dumps(obj, separators=(",", ":")), flush=True)

def run_stream(cmd, cwd=None, env=None, capture_metric=None):
    print(f"$ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd, cwd=cwd, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1
    )
    captured = None
    for line in proc.stdout:
        print(line, end="", flush=True)
        if capture_metric and line.startswith("METRIC:"):
            try:
                obj = json.loads(line[len("METRIC:"):].strip())
                if obj.get("type") == capture_metric:
                    captured = obj
            except Exception:
                pass
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command exited with code {rc}: {' '.join(cmd)}")
    return captured

src_dir = "/content/guandambot"
bin_path = os.path.join(src_dir, "target", "release", "guandan-server")
weights_dir = os.path.join(src_dir, "weights")
cand_dir = os.path.join(src_dir, "weights_candidate")
bootstrap_dir = "/content/work/data_bootstrap_seq"
weight_files = ["belief_net.gbnn", "value_net.gbnn", "policy_net.gbnn"]
env = os.environ.copy()
env["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + env.get("PATH", "")

it = ${Number(it)}
iterations = ${Number(cfg.iterations)}
hands_per_iter = ${Number(cfg.handsPerIter)}
worlds_per_move = ${Number(cfg.worldsPerMove)}
epochs_belief = ${Number(cfg.epochsBelief)}
epochs_value = ${Number(cfg.epochsValue)}
epochs_policy = ${Number(cfg.epochsPolicy)}
batch_size = ${Number(cfg.batchSize)}
arena_pairs = ${Number(cfg.arenaPairs)}
arena_budget_ms = ${Number(cfg.arenaBudgetMs)}
arena_gating = ${cfg.arenaGating ? 'True' : 'False'}
arena_mode = ${JSON.stringify(cfg.arenaMode)}
gating_threshold = ${Number(cfg.gatingThreshold)}
base_seed = ${Number(cfg.seed)}

data_dir = f"/content/work/data_iter_{it}"
os.makedirs(data_dir, exist_ok=True)
os.makedirs(weights_dir, exist_ok=True)

# 1. Search-guided Expert Iteration Self-Play (always uses current Champion in weights_dir)
emit({"type": "phase", "phase": "selfplay", "iteration": it})
print(f"\\n========== ITERATION {it}/{iterations}: SELF-PLAY ==========", flush=True)
run_stream([
    bin_path,
    "--gen-expert", str(hands_per_iter), str(worlds_per_move), data_dir,
    "--weights-dir", weights_dir,
    "--seed", str(base_seed + it * 10007),
], cwd=src_dir, env=env)

# Gather sliding-window replay dirs (up to last 5 iterations)
all_iters = sorted(
    glob.glob("/content/work/data_iter_*"),
    key=lambda p: int(p.rsplit("_", 1)[-1]) if p.rsplit("_", 1)[-1].isdigit() else 0
)
window_dirs = all_iters[-5:]

# 2. Train BeliefNetV2, ValueNetV2, PolicyNetV2 on Colab GPU
use_gating = bool(arena_gating and arena_pairs > 0)
train_out_dir = cand_dir if use_gating else weights_dir
if use_gating:
    shutil.rmtree(cand_dir, ignore_errors=True)
    os.makedirs(cand_dir, exist_ok=True)

emit({"type": "phase", "phase": "training", "iteration": it})
print(f"\\n========== ITERATION {it}/{iterations}: GPU TRAINING (replay={len(window_dirs)} iters, out={'candidate' if use_gating else 'champion'}) ==========", flush=True)
run_stream([
    sys.executable, os.path.join(src_dir, "training", "train.py"),
    "--data-dir", ",".join(window_dirs),
    "--belief-extra-dir", bootstrap_dir,
    "--weights-dir", train_out_dir,
    "--iteration", str(it),
    "--epochs-belief", str(epochs_belief),
    "--epochs-value", str(epochs_value),
    "--epochs-policy", str(epochs_policy),
    "--batch-size", str(batch_size),
], cwd=src_dir, env=env)

# 3. Paired Arena Evaluation & Optional Gating Promotion
if arena_pairs > 0:
    emit({"type": "phase", "phase": "arena", "iteration": it})
    has_champion = any(os.path.exists(os.path.join(weights_dir, w)) for w in weight_files)
    use_champion_opp = (arena_mode == "champion" and use_gating and has_champion)
    mode_desc = "Candidate vs Champion" if use_champion_opp else "Candidate vs Pure Search Baseline"
    print(f"\\n========== ITERATION {it}/{iterations}: ARENA EVAL ({mode_desc}) ==========", flush=True)
    arena_cmd = [
        bin_path,
        "--arena", str(arena_pairs), str(arena_budget_ms),
        "--weights-dir", train_out_dir,
        "--seed", str(base_seed + it * 99991),
    ]
    if use_champion_opp:
        arena_cmd.extend(["--opponent-weights-dir", weights_dir])

    arena_metric = run_stream(arena_cmd, cwd=src_dir, env=env, capture_metric="arena_done")

    if use_gating and arena_metric is not None:
        win_rate = float(arena_metric.get("winRate", 0.0))
        net_upgrades = int(arena_metric.get("netUpgrades", 0))
        total_hands = int(arena_metric.get("totalHands", 0))
        actual_mode = arena_metric.get("mode", "champion" if use_champion_opp else "baseline")
        promoted = (win_rate > gating_threshold) or (win_rate >= gating_threshold and net_upgrades >= 0)
        if promoted:
            for w in weight_files:
                src_w = os.path.join(cand_dir, w)
                if os.path.exists(src_w):
                    shutil.copy2(src_w, os.path.join(weights_dir, w))
            print(f"[GATE] PROMOTED Iter {it} candidate -> champion (winRate={win_rate:.1f}%, netUpgrades={net_upgrades:+d}, threshold={gating_threshold:.1f}%)", flush=True)
        else:
            print(f"[GATE] REJECTED Iter {it} candidate (winRate={win_rate:.1f}%, netUpgrades={net_upgrades:+d} < {gating_threshold:.1f}%). Keeping previous champion.", flush=True)
        emit({
            "type": "gate_result",
            "iteration": it,
            "promoted": promoted,
            "mode": actual_mode,
            "winRate": win_rate,
            "netUpgrades": net_upgrades,
            "threshold": gating_threshold,
            "totalHands": total_hands,
        })

# Prune old replay dirs beyond last 4
for old in all_iters[:-4]:
    shutil.rmtree(old, ignore_errors=True)

print(f"\\n[ITER {it}/{iterations}] Completed cleanly!", flush=True)
`.trim();
  }

  async refreshConnInfo(runtimeName, fallbackConnInfo) {
    try {
      const { accessToken } = await getValidAccessToken();
      if (runtimeName) {
        const refreshedRt = await getRuntime(accessToken, runtimeName);
        if (refreshedRt?.connectionInfo?.url && refreshedRt?.connectionInfo?.token) {
          return refreshedRt.connectionInfo;
        }
      }
    } catch (err) {
      this.log(`[WARN] Proxy token refresh note: ${err.message}`);
    }
    return fallbackConnInfo;
  }

  async downloadWeightsCheckpoint(connInfo, runtimeName, localWeightsDir) {
    const dlConnInfo = await this.refreshConnInfo(runtimeName, connInfo);
    const weightNames = ['belief_net.gbnn', 'value_net.gbnn', 'policy_net.gbnn'];
    const downloaded = [];
    for (const name of weightNames) {
      let ok = false;
      for (let attempt = 1; attempt <= 2 && !ok; attempt++) {
        try {
          this.log(
            `Downloading weights/${name} from Colab${attempt > 1 ? ` (retry ${attempt})` : ''}...`
          );
          const buf = await downloadFileFromColab(dlConnInfo, `content/guandambot/weights/${name}`);
          const dst = path.join(localWeightsDir, name);
          fs.writeFileSync(dst, buf);
          downloaded.push({ name, sizeKb: +(buf.length / 1024).toFixed(1) });
          this.log(`Saved ${dst} (${(buf.length / 1024).toFixed(1)} KB)`);
          ok = true;
        } catch (dlErr) {
          this.log(`[WARN] Download attempt ${attempt} failed for ${name}: ${dlErr.message}`);
          if (attempt < 2) await new Promise((r) => setTimeout(r, 1500));
        }
      }
    }
    this.state.downloadedWeights = downloaded;
    return downloaded;
  }

  runLocalProcess(cmd, args, cwd, signal, extraEnv = {}) {
    return new Promise((resolve, reject) => {
      this.log(`$ ${cmd} ${args.join(' ')}`);
      const child = spawn(cmd, args, {
        cwd,
        windowsHide: true,
        env: { ...process.env, ...extraEnv },
      });
      this.localChild = child;
      let rem = '';

      const feed = (chunk) => {
        const combined = rem + chunk.toString('utf8');
        const lines = combined.split(/\r?\n/);
        rem = lines.pop() || '';
        for (const l of lines) {
          if (l.trim()) this.handleRemoteLine(l);
        }
      };
      child.stdout.on('data', feed);
      child.stderr.on('data', feed);

      const onAbort = () => {
        try {
          child.kill('SIGTERM');
        } catch {
          // ignore
        }
        reject(new Error('Execution aborted by user.'));
      };
      if (signal) {
        if (signal.aborted) return onAbort();
        signal.addEventListener('abort', onAbort, { once: true });
      }

      child.on('error', (err) => {
        this.localChild = null;
        if (signal) signal.removeEventListener('abort', onAbort);
        reject(err);
      });
      child.on('close', (code) => {
        this.localChild = null;
        if (signal) signal.removeEventListener('abort', onAbort);
        if (rem.trim()) this.handleRemoteLine(rem);
        if (code === 0) resolve();
        else reject(new Error(`${path.basename(cmd)} exited with code ${code}`));
      });
    });
  }

  async runLocalPipeline(cfg, signal) {
    const binPath = path.join(REPO_ROOT, 'target', 'release', 'guandan-server.exe');
    const pyPath = path.join(REPO_ROOT, 'training', '.venv', 'Scripts', 'python.exe');
    const trainScript = path.join(REPO_ROOT, 'training', 'train.py');
    const weightsDir = path.join(REPO_ROOT, 'weights');
    const candDir = path.join(REPO_ROOT, 'weights_candidate');
    const replayRoot = path.join(REPO_ROOT, 'training', 'replay_local');
    const bootstrapDir = path.join(replayRoot, 'data_bootstrap_seq');
    fs.mkdirSync(weightsDir, { recursive: true });
    fs.mkdirSync(replayRoot, { recursive: true });

    const totalCores = os.cpus().length;
    const useThreads =
      cfg.localThreads > 0 ? Math.min(totalCores, cfg.localThreads) : Math.max(1, totalCores - 2);
    const rustEnv = { RAYON_NUM_THREADS: String(useThreads) };

    this.state.cpuCores = useThreads;
    this.state.gpuName = 'Local RTX 4060 CUDA';
    this.broadcast({ type: 'state', state: this.getPublicState() });
    this.log(
      `[LOCAL] Using ${useThreads}/${totalCores} CPU threads (RAYON_NUM_THREADS=${useThreads}) + Local CUDA GPU`
    );

    if (!fs.existsSync(binPath)) {
      throw new Error(`Release binary not found at ${binPath}. Run cargo build --release first.`);
    }

    // Backup existing weights before starting
    const weightNames = ['belief_net.gbnn', 'value_net.gbnn', 'policy_net.gbnn'];
    const backupDir = path.join(
      weightsDir,
      `backup_${new Date().toISOString().replace(/[:.]/g, '-')}`
    );
    let backedUp = false;
    for (const name of weightNames) {
      const existing = path.join(weightsDir, name);
      if (fs.existsSync(existing)) {
        if (!backedUp) {
          fs.mkdirSync(backupDir, { recursive: true });
          backedUp = true;
        }
        fs.copyFileSync(existing, path.join(backupDir, name));
      }
    }

    // Fast Belief Bootstrap once (12,000 hands -> ~500K sequence belief samples, reused across runs)
    if (!fs.existsSync(path.join(bootstrapDir, 'belief_data.bin'))) {
      fs.mkdirSync(bootstrapDir, { recursive: true });
      this.setPhase('selfplay');
      this.log('\n========== LOCAL BELIEF BOOTSTRAP (12,000 fast hands) ==========');
      await this.runLocalProcess(
        binPath,
        ['--gen-data', '12000', bootstrapDir, '--seed', String(cfg.seed + 777)],
        REPO_ROOT,
        signal,
        rustEnv
      );
    }

    // Find highest existing replay iteration index so multi-run replay buffers accumulate seamlessly
    const listReplayIters = () =>
      fs
        .readdirSync(replayRoot)
        .filter((d) => /^iter_\d+$/.test(d))
        .map((d) => ({ num: Number(d.slice(5)), dir: path.join(replayRoot, d) }))
        .sort((a, b) => a.num - b.num);

    const existingIters = listReplayIters();
    let nextReplayNum = existingIters.length ? existingIters[existingIters.length - 1].num + 1 : 1;

    for (let it = 1; it <= cfg.iterations; it++) {
      const replayNum = nextReplayNum++;
      const dataDir = path.join(replayRoot, `iter_${String(replayNum).padStart(4, '0')}`);
      fs.mkdirSync(dataDir, { recursive: true });

      this.state.iteration = it;
      this.setPhase('selfplay');
      this.log(
        `\n========== LOCAL ITERATION ${it}/${cfg.iterations} (replay #${replayNum}): SELF-PLAY ==========`
      );
      await this.runLocalProcess(
        binPath,
        [
          '--gen-expert',
          String(cfg.handsPerIter),
          String(cfg.worldsPerMove),
          dataDir,
          '--weights-dir',
          weightsDir,
          '--seed',
          String(cfg.seed + replayNum * 10007),
        ],
        REPO_ROOT,
        signal,
        rustEnv
      );

      // Sliding window of latest 6 replay iterations
      const allReplay = listReplayIters();
      const windowDirs = allReplay.slice(-6).map((x) => x.dir);

      const useGating = Boolean(cfg.arenaGating && cfg.arenaPairs > 0);
      const trainOutDir = useGating ? candDir : weightsDir;
      if (useGating) {
        fs.rmSync(candDir, { recursive: true, force: true });
        fs.mkdirSync(candDir, { recursive: true });
      }

      this.setPhase('training');
      this.log(
        `\n========== LOCAL ITERATION ${it}/${cfg.iterations}: GPU TRAINING (replay=${windowDirs.length} iters) ==========`
      );
      await this.runLocalProcess(
        pyPath,
        [
          trainScript,
          '--data-dir',
          windowDirs.join(','),
          '--belief-extra-dir',
          bootstrapDir,
          '--weights-dir',
          trainOutDir,
          '--iteration',
          String(it),
          '--epochs-belief',
          String(cfg.epochsBelief),
          '--epochs-value',
          String(cfg.epochsValue),
          '--epochs-policy',
          String(cfg.epochsPolicy),
          '--batch-size',
          String(cfg.batchSize),
        ],
        REPO_ROOT,
        signal
      );

      if (cfg.arenaPairs > 0) {
        this.setPhase('arena');
        const hasChampion = weightNames.some((w) => fs.existsSync(path.join(weightsDir, w)));
        const useChampionOpp = cfg.arenaMode === 'champion' && useGating && hasChampion;
        this.log(
          `\n========== LOCAL ITERATION ${it}/${cfg.iterations}: ARENA EVAL (${useChampionOpp ? 'Candidate vs Champion' : 'Candidate vs Baseline'}) ==========`
        );
        const arenaArgs = [
          '--arena',
          String(cfg.arenaPairs),
          String(cfg.arenaBudgetMs),
          '--weights-dir',
          trainOutDir,
          '--seed',
          String(cfg.seed + replayNum * 99991),
        ];
        if (useChampionOpp) {
          arenaArgs.push('--opponent-weights-dir', weightsDir);
        }
        await this.runLocalProcess(binPath, arenaArgs, REPO_ROOT, signal, rustEnv);

        if (useGating) {
          const lastArena = this.state.metrics.arena[this.state.metrics.arena.length - 1];
          if (lastArena && lastArena.iteration === it) {
            const winRate = Number(lastArena.winRate ?? 0);
            const netUpgrades = Number(lastArena.netUpgrades ?? 0);
            const promoted =
              winRate > cfg.gatingThreshold ||
              (winRate >= cfg.gatingThreshold && netUpgrades >= 0);
            if (promoted) {
              for (const w of weightNames) {
                const src = path.join(candDir, w);
                if (fs.existsSync(src)) fs.copyFileSync(src, path.join(weightsDir, w));
              }
              this.log(
                `[GATE] PROMOTED Iter ${it} candidate -> champion (winRate=${winRate.toFixed(1)}%, netUpgrades=${netUpgrades >= 0 ? '+' : ''}${netUpgrades}, threshold=${cfg.gatingThreshold.toFixed(1)}%)`
              );
            } else {
              this.log(
                `[GATE] REJECTED Iter ${it} candidate (winRate=${winRate.toFixed(1)}%, netUpgrades=${netUpgrades >= 0 ? '+' : ''}${netUpgrades} < ${cfg.gatingThreshold.toFixed(1)}%). Keeping previous champion.`
              );
            }
            this.handleMetric({
              type: 'gate_result',
              iteration: it,
              promoted,
              mode: lastArena.mode || (useChampionOpp ? 'champion' : 'baseline'),
              winRate,
              netUpgrades,
              threshold: cfg.gatingThreshold,
              totalHands: lastArena.totalHands ?? cfg.arenaPairs * 2,
            });
          }
        }
      }

      // Prune replay dirs older than latest 6
      for (const old of allReplay.slice(0, -6)) {
        fs.rmSync(old.dir, { recursive: true, force: true });
      }

      const curSaved = [];
      for (const name of weightNames) {
        const p = path.join(weightsDir, name);
        if (fs.existsSync(p)) {
          curSaved.push({ name, sizeKb: +(fs.statSync(p).size / 1024).toFixed(1) });
        }
      }
      this.state.downloadedWeights = curSaved;
      this.broadcast({ type: 'state', state: this.getPublicState() });
    }

    const saved = [];
    for (const name of weightNames) {
      const p = path.join(weightsDir, name);
      if (fs.existsSync(p)) {
        saved.push({ name, sizeKb: +(fs.statSync(p).size / 1024).toFixed(1) });
      }
    }
    this.state.downloadedWeights = saved;
    this.state.finishedAt = new Date().toISOString();
    this.setPhase('completed');
    this.log('Local Expert Iteration pipeline completed successfully!');
  }

  async startJob(rawConfig = {}) {
    if (this.state.running) {
      throw new Error('A training job is already running.');
    }

    const cfg = {
      accelerator: rawConfig.accelerator || 'L4',
      shape: rawConfig.shape || 'SHAPE_STANDARD',
      iterations: Math.max(1, Math.min(20, Number(rawConfig.iterations || 1))),
      handsPerIter: Math.max(10, Math.min(20000, Number(rawConfig.handsPerIter || 200))),
      worldsPerMove: Math.max(4, Math.min(64, Number(rawConfig.worldsPerMove || 12))),
      epochsBelief: Math.max(1, Math.min(50, Number(rawConfig.epochsBelief || 8))),
      epochsValue: Math.max(1, Math.min(50, Number(rawConfig.epochsValue || 8))),
      epochsPolicy: Math.max(1, Math.min(50, Number(rawConfig.epochsPolicy || 8))),
      batchSize: Math.max(128, Math.min(8192, Number(rawConfig.batchSize || 2048))),
      arenaPairs: Math.max(0, Math.min(100, Number(rawConfig.arenaPairs ?? 20))),
      arenaBudgetMs: Math.max(50, Math.min(2000, Number(rawConfig.arenaBudgetMs || 120))),
      arenaGating: rawConfig.arenaGating !== false,
      arenaMode: rawConfig.arenaMode === 'baseline' ? 'baseline' : 'champion',
      gatingThreshold: Math.max(0, Math.min(100, Number(rawConfig.gatingThreshold ?? 52))),
      localThreads: Math.max(0, Math.min(64, Number(rawConfig.localThreads ?? 0))),
      reuseExisting: rawConfig.reuseExisting !== false,
      autoTerminate: rawConfig.autoTerminate !== false,
      seed: Number(rawConfig.seed || 20261207),
    };

    this.resetState();
    this.state.running = true;
    this.state.accelerator = cfg.accelerator;
    this.state.shape = cfg.shape;
    this.state.totalIterations = cfg.iterations;
    this.state.startedAt = new Date().toISOString();
    this.state.config = cfg;
    this.state.gating = {
      enabled: cfg.arenaGating && cfg.arenaPairs > 0,
      mode: cfg.arenaMode,
      threshold: cfg.gatingThreshold,
      promotedCount: 0,
      rejectedCount: 0,
      lastPromotedIter: 0,
      history: [],
    };
    this.abortController = new AbortController();
    const { signal } = this.abortController;

    let runtimeName = '';

    // Run asynchronously so POST /api/start returns immediately
    (async () => {
      try {
        if (cfg.accelerator === 'LOCAL_CUDA') {
          await this.runLocalPipeline(cfg, signal);
          return;
        }
        this.setPhase('provisioning');
        const { accessToken, email } = await getValidAccessToken();
        this.log(`Authenticated with Google Colab Pro (${email || 'OK'})`);

        let runtime = null;
        if (cfg.reuseExisting) {
          const existing = await listRuntimes(accessToken);
          const match =
            existing.find(
              (r) =>
                r.runtimeSpec?.variant === 'VARIANT_GPU' &&
                r.runtimeSpec?.accelerator === cfg.accelerator
            ) || existing.find((r) => r.runtimeSpec?.variant === 'VARIANT_GPU');
          if (match) {
            this.log(
              `Attaching to existing active Colab GPU runtime (${match.runtimeSpec?.accelerator}): ${match.name}`
            );
            runtime = match.connectionInfo?.url ? match : await getRuntime(accessToken, match.name);
          }
        }

        if (!runtime) {
          runtime = await createGpuRuntime(accessToken, {
            accelerator: cfg.accelerator,
            shape: cfg.shape,
            onLog: (m) => this.log(m),
            signal,
          });
          if (!runtime?.connectionInfo?.url && runtime?.name) {
            runtime = await getRuntime(accessToken, runtime.name);
          }
        }
        runtimeName = runtime?.name || '';
        this.state.runtimeName = runtimeName;
        this.broadcast({ type: 'state', state: this.getPublicState() });

        const connInfo = runtime?.connectionInfo;
        if (!connInfo?.url || !connInfo?.token) {
          throw new Error('Colab runtime returned no connectionInfo (url/token).');
        }

        // Package & upload lightweight source tarball
        this.setPhase('uploading');
        this.log('Packaging GuandamBot Rust & Python sources...');
        const tarball = await this.packageSourceTarball();
        this.log(`Uploading guandambot_src.tar.gz (${(tarball.length / 1024).toFixed(1)} KB)...`);
        await uploadFileToColab(connInfo, 'content/guandambot_src.tar.gz', tarball);
        this.log('Source tarball uploaded to /content/guandambot_src.tar.gz');

        // Upload existing local weights/*.gbnn for warm-start self-play if present
        const localWeightsDirInit = path.join(REPO_ROOT, 'weights');
        const initWeightNames = ['belief_net.gbnn', 'value_net.gbnn', 'policy_net.gbnn'];
        for (const name of initWeightNames) {
          const fp = path.join(localWeightsDirInit, name);
          if (fs.existsSync(fp)) {
            const wbuf = fs.readFileSync(fp);
            this.log(`Warm-start: uploading ${name} (${(wbuf.length / 1024).toFixed(1)} KB)...`);
            await uploadFileToColab(connInfo, `content/warm_${name}`, wbuf);
          }
        }

        // Backup existing local weights once before starting iterations
        const localWeightsDir = path.join(REPO_ROOT, 'weights');
        fs.mkdirSync(localWeightsDir, { recursive: true });
        const backupDir = path.join(
          localWeightsDir,
          `backup_${new Date().toISOString().replace(/[:.]/g, '-')}`
        );
        let backedUp = false;
        for (const name of initWeightNames) {
          const existing = path.join(localWeightsDir, name);
          if (fs.existsSync(existing)) {
            if (!backedUp) {
              fs.mkdirSync(backupDir, { recursive: true });
              backedUp = true;
            }
            fs.copyFileSync(existing, path.join(backupDir, name));
          }
        }

        // Step A: Setup, compile Rust & run Belief Bootstrap (short WebSocket)
        let activeConn = connInfo;
        const setupScript = this.buildSetupAndCompileScript(cfg);
        await executeOnColabRuntime(activeConn, setupScript, {
          onLog: (line) => this.handleRemoteLine(line),
          timeoutMs: 20 * 60 * 1000,
          signal,
        });

        // Step B: Run each Expert Iteration in its own fresh short WebSocket + checkpoint weights!
        for (let it = 1; it <= cfg.iterations; it++) {
          activeConn = await this.refreshConnInfo(runtimeName, activeConn);
          const iterScript = this.buildSingleIterationScript(cfg, it);
          await executeOnColabRuntime(activeConn, iterScript, {
            onLog: (line) => this.handleRemoteLine(line),
            timeoutMs: 25 * 60 * 1000,
            signal,
          });

          // Checkpoint weights to local disk only when promoted (or when gating is disabled)
          const gateHist = this.state.gating?.history || [];
          const lastGate = gateHist[gateHist.length - 1];
          const wasRejected = Boolean(
            cfg.arenaGating &&
              cfg.arenaPairs > 0 &&
              lastGate &&
              lastGate.iteration === it &&
              !lastGate.promoted
          );
          if (wasRejected) {
            this.log(
              `[GATE] Skipping local weights download for Iteration ${it}/${cfg.iterations} (champion unchanged).`
            );
          } else {
            this.setPhase('downloading');
            this.log(`Checkpointing Iteration ${it}/${cfg.iterations} weights to local disk...`);
            await this.downloadWeightsCheckpoint(activeConn, runtimeName, localWeightsDir);
          }
        }

        this.state.finishedAt = new Date().toISOString();
        this.setPhase('completed');
        this.log('Expert Iteration pipeline completed successfully!');
      } catch (err) {
        const aborted = signal.aborted;
        this.state.error = aborted ? 'Stopped by user' : err.message || String(err);
        this.state.finishedAt = new Date().toISOString();
        this.log(aborted ? '[STOP] Job aborted by user.' : `[ERROR] ${this.state.error}`);
        this.setPhase(aborted ? 'stopped' : 'error');
      } finally {
        if (runtimeName && cfg.autoTerminate) {
          try {
            const { accessToken } = await getValidAccessToken();
            this.log(`Auto-terminating Colab runtime ${runtimeName} to save Compute Units...`);
            await deleteRuntime(accessToken, runtimeName);
            this.log(`Runtime ${runtimeName} terminated cleanly.`);
            this.state.runtimeName = '';
          } catch (termErr) {
            this.log(`[WARN] Failed to auto-terminate ${runtimeName}: ${termErr.message}`);
          }
        }
        this.state.running = false;
        this.abortController = null;
        this.broadcast({ type: 'state', state: this.getPublicState() });
      }
    })();

    return this.getPublicState();
  }

  async stopJob() {
    if (this.abortController) {
      this.abortController.abort();
    }
    if (this.state.runtimeName) {
      try {
        const { accessToken } = await getValidAccessToken();
        this.log(`Terminating runtime ${this.state.runtimeName}...`);
        await deleteRuntime(accessToken, this.state.runtimeName);
        this.state.runtimeName = '';
        this.log('Runtime terminated.');
      } catch (e) {
        this.log(`[WARN] Terminate error: ${e.message}`);
      }
    }
    this.broadcast({ type: 'state', state: this.getPublicState() });
  }

  async terminateAllRuntimes() {
    const { accessToken } = await getValidAccessToken();
    const runtimes = await listRuntimes(accessToken);
    const terminated = [];
    for (const rt of runtimes) {
      await deleteRuntime(accessToken, rt.name);
      terminated.push(rt.name);
      this.log(`Terminated Colab runtime: ${rt.name}`);
    }
    if (this.state.runtimeName && terminated.includes(this.state.runtimeName)) {
      this.state.runtimeName = '';
    }
    this.broadcast({ type: 'state', state: this.getPublicState() });
    return terminated;
  }
}
