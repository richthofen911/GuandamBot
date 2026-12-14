import { execFile } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import {
  executeOnColabRuntime,
  getRuntime,
  getValidAccessToken,
  listRuntimes,
  uploadFileToColab,
} from './server/colabClient.js';

const execFileAsync = promisify(execFile);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const GUANDAMBOT_ROOT = path.resolve(__dirname, '..');
const GUANDANCOMP_ROOT = path.resolve(GUANDAMBOT_ROOT, '..', 'guandancomp');

async function tarGz(cwd, paths, excludes = []) {
  const tmpTar = path.join(os.tmpdir(), `h2h_${Date.now()}_${Math.random().toString(36).slice(2)}.tar.gz`);
  const args = [...excludes.map((e) => `--exclude=${e}`), '-czf', tmpTar, '-C', cwd, ...paths];
  await execFileAsync('tar', args, { windowsHide: true });
  const buf = fs.readFileSync(tmpTar);
  try {
    fs.unlinkSync(tmpTar);
  } catch {
    // ignore
  }
  return buf;
}

const REMOTE_H2H_TS = `
import { performance } from 'node:perf_hooks';
import { createGame, makeRules, pendingActors, reduce, toPlayerView } from '@guandan/engine';
import { createAdvancedPolicy, decisionToAction } from '@guandan/ai';

function arg(name, fallback) {
  const i = process.argv.indexOf('--' + name);
  return i >= 0 && process.argv[i + 1] ? process.argv[i + 1] : fallback;
}

const pairs = Number(arg('pairs', '20'));
const budgetMs = Number(arg('budget-ms', '200'));
const startSeed = Number(arg('start-seed', '0'));
const botUrl = arg('bot-url', 'http://127.0.0.1:8787');

const advPolicy = createAdvancedPolicy({ search: true, allPhases: true });

async function decideBot(view) {
  const res = await fetch(botUrl + '/decide', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ view, budgetMs }),
  });
  if (!res.ok) throw new Error('HTTP ' + res.status);
  const data = await res.json();
  return data.decision;
}

const healthRes = await fetch(botUrl + '/health');
const health = await healthRes.json();
console.log('[H2H] GuandamBot /health:', JSON.stringify(health));
if (!health.beliefNetLoaded || !health.valueNetLoaded || !health.policyNetLoaded) {
  throw new Error('Not all 3 neural networks loaded! ' + JSON.stringify(health));
}

const stats = {
  pairs,
  hands: 0,
  botWins: 0,
  advWins: 0,
  botDoubleUps: 0,
  advDoubleUps: 0,
  botUpgrades: 0,
  advUpgrades: 0,
  pairedBothWon: 0,
  pairedSplit: 0,
  pairedBothLost: 0,
  botMs: [],
  advMs: [],
};

const t0 = performance.now();
console.log(\`\\n=== Paired Duplicate H2H: GuandamBot (Phase 5) vs guandancomp-Advanced ===\`);
console.log(\`Pairs: \${pairs} (\${pairs * 2} hands) | Budget: \${budgetMs}ms/move | Seeds: \${startSeed}..\${startSeed + pairs - 1}\\n\`);

for (let p = 0; p < pairs; p++) {
  const seed = startSeed + p;
  let seat0Won = false;

  for (const botTeam of [0, 1]) {
    let state = createGame(makeRules({ firstLeader: 0 }), \`h2h-phase5-\${seed}\`);
    const started = reduce(state, { type: 'startHand' });
    if (!started.ok) throw new Error(started.error.message);
    state = started.state;

    let actions = 0;
    while (state.phase !== 'handOver' && state.phase !== 'matchOver') {
      if (++actions > 2000) throw new Error(\`Action limit exceeded for seed \${seed}\`);
      const actor = pendingActors(state)[0];
      if (actor === undefined) throw new Error('No pending actor');
      const isBot = actor % 2 === botTeam;
      const view = toPlayerView(state, actor);

      const m0 = performance.now();
      let decision;
      if (isBot) {
        decision = await decideBot(view);
        stats.botMs.push(performance.now() - m0);
      } else {
        decision = advPolicy.decide(view, { deadline: Date.now() + budgetMs });
        stats.advMs.push(performance.now() - m0);
      }
      if (!decision) throw new Error(\`Missing decision for \${isBot ? 'bot' : 'adv'}\`);
      const next = reduce(state, decisionToAction(actor, decision));
      if (!next.ok) throw new Error(\`Illegal action (\${isBot ? 'bot' : 'adv'}): \${next.error.message}\`);
      state = next.state;
    }

    const res = state.lastResult;
    if (!res) throw new Error('Missing lastResult');
    const botWon = res.winTeam === botTeam;
    stats.hands++;
    if (botWon) {
      stats.botWins++;
      stats.botUpgrades += res.upgrade;
      if (res.upgrade >= 3) stats.botDoubleUps++;
    } else {
      stats.advWins++;
      stats.advUpgrades += res.upgrade;
      if (res.upgrade >= 3) stats.advDoubleUps++;
    }
    if (botTeam === 0) seat0Won = botWon;
    else {
      if (seat0Won && botWon) stats.pairedBothWon++;
      else if (seat0Won || botWon) stats.pairedSplit++;
      else stats.pairedBothLost++;
    }
  }

  const wr = ((stats.botWins * 100) / stats.hands).toFixed(1);
  const netUpg = stats.botUpgrades - stats.advUpgrades;
  const elapsed = ((performance.now() - t0) / 1000).toFixed(1);
  console.log(
    \`[Pair \${p + 1}/\${pairs}] Bot \${stats.botWins}:\${stats.advWins} Adv (\${wr}%) | DoubleUps \${stats.botDoubleUps}:\${stats.advDoubleUps} | Upgrades \${stats.botUpgrades}:\${stats.advUpgrades} (\${netUpg >= 0 ? '+' : ''}\${netUpg}) | Pairs W/S/L=\${stats.pairedBothWon}/\${stats.pairedSplit}/\${stats.pairedBothLost} | \${elapsed}s\`
  );
}

const pct = (arr, q) => {
  const s = [...arr].sort((a, b) => a - b);
  return s[Math.max(0, Math.ceil(s.length * q) - 1)] ?? 0;
};
const avg = (arr) => arr.reduce((a, b) => a + b, 0) / Math.max(1, arr.length);

const summary = {
  budgetMs,
  totalHands: stats.hands,
  botWins: stats.botWins,
  advWins: stats.advWins,
  winRatePct: Number(((stats.botWins * 100) / stats.hands).toFixed(2)),
  botDoubleUps: stats.botDoubleUps,
  advDoubleUps: stats.advDoubleUps,
  botUpgrades: stats.botUpgrades,
  advUpgrades: stats.advUpgrades,
  netUpgrades: stats.botUpgrades - stats.advUpgrades,
  pairedBothWon: stats.pairedBothWon,
  pairedSplit: stats.pairedSplit,
  pairedBothLost: stats.pairedBothLost,
  botMeanMs: Number(avg(stats.botMs).toFixed(1)),
  botP95Ms: Number(pct(stats.botMs, 0.95).toFixed(1)),
  advMeanMs: Number(avg(stats.advMs).toFixed(1)),
  advP95Ms: Number(pct(stats.advMs, 0.95).toFixed(1)),
  elapsedSec: Number(((performance.now() - t0) / 1000).toFixed(1)),
};
console.log('\\nH2H_SUMMARY:' + JSON.stringify(summary));
`.trim();

function buildSetupScript() {
  return `
import os, shutil, subprocess, time, urllib.request

def run(cmd, cwd=None, env=None):
    print(f"$ {' '.join(cmd)}", flush=True)
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"Exit {rc}: {' '.join(cmd)}")

# 1. Extract GuandamBot + weights
bot_dir = "/content/guandambot"
os.makedirs(os.path.join(bot_dir, "weights"), exist_ok=True)
run(["tar", "-xzf", "/content/guandambot_h2h.tar.gz", "-C", bot_dir])
for w in ["belief_net.gbnn", "value_net.gbnn", "policy_net.gbnn"]:
    src = f"/content/h2h_{w}"
    if os.path.exists(src):
        shutil.copy2(src, os.path.join(bot_dir, "weights", w))
        print(f"[WEIGHTS] Installed weights/{w} ({os.path.getsize(src)/1024:.1f} KB)", flush=True)

# 2. Extract guandancomp engine & ai + workspace symlinks
comp_dir = "/content/guandancomp"
os.makedirs(comp_dir, exist_ok=True)
run(["tar", "-xzf", "/content/guandancomp_h2h.tar.gz", "-C", comp_dir])
nm_scope = os.path.join(comp_dir, "node_modules", "@guandan")
os.makedirs(nm_scope, exist_ok=True)
for pkg in ["engine", "ai"]:
    link = os.path.join(nm_scope, pkg)
    if os.path.lexists(link):
        os.unlink(link)
    os.symlink(os.path.join(comp_dir, "packages", pkg), link)

# 3. Ensure Node >= 22.18 (for native TypeScript execution)
node_bin = "/content/node24/bin/node"
if not os.path.exists(node_bin):
    ver = "v24.1.0"
    url = f"https://nodejs.org/dist/{ver}/node-{ver}-linux-x64.tar.xz"
    tar_path = f"/content/node-{ver}.tar.xz"
    print(f"[NODE] Downloading Node {ver}...", flush=True)
    urllib.request.urlretrieve(url, tar_path)
    run(["tar", "-xJf", tar_path, "-C", "/content"])
    if os.path.exists("/content/node24"):
        shutil.rmtree("/content/node24")
    shutil.move(f"/content/node-{ver}-linux-x64", "/content/node24")
    os.remove(tar_path)
run([node_bin, "-v"])

# 4. Ensure Rust & build guandan-server --release
env = os.environ.copy()
env["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + env.get("PATH", "")
if not shutil.which("cargo", path=env["PATH"]):
    run(["bash", "-lc", "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal"], env=env)
t0 = time.time()
run(["cargo", "build", "--release", "--bin", "guandan-server"], cwd=bot_dir, env=env)
print(f"[RUST] Release build ready in {time.time() - t0:.1f}s (CPUs={os.cpu_count()})", flush=True)
`.trim();
}

function buildSuiteScript(pairs, budgetMs, startSeed) {
  return `
import os, subprocess, time, urllib.request

bot_dir = "/content/guandambot"
comp_dir = "/content/guandancomp"
bin_path = os.path.join(bot_dir, "target", "release", "guandan-server")
node_bin = "/content/node24/bin/node"

# Start guandan-server on 127.0.0.1:8787
srv = subprocess.Popen(
    [bin_path, "--weights-dir", os.path.join(bot_dir, "weights")],
    cwd=bot_dir,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
)

try:
    # Wait for /health
    ready = False
    for _ in range(30):
        try:
            with urllib.request.urlopen("http://127.0.0.1:8787/health", timeout=2) as r:
                if r.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(0.3)
    if not ready:
        raise RuntimeError("guandan-server failed to start on 8787")

    cmd = [
        node_bin,
        os.path.join(comp_dir, "h2h_match.ts"),
        "--pairs", "${pairs}",
        "--budget-ms", "${budgetMs}",
        "--start-seed", "${startSeed}",
        "--bot-url", "http://127.0.0.1:8787",
    ]
    print(f"$ {' '.join(cmd)}", flush=True)
    p = subprocess.Popen(cmd, cwd=comp_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"H2H suite exited with code {rc}")
finally:
    srv.terminate()
    try:
        srv.wait(timeout=5)
    except Exception:
        srv.kill()
`.trim();
}

async function main() {
  const { accessToken } = await getValidAccessToken();
  const runtimes = await listRuntimes(accessToken);
  const rt = runtimes.find((r) => r.runtimeSpec?.variant === 'VARIANT_GPU') || runtimes[0];
  if (!rt) throw new Error('No active Colab runtime found! Connect in Colab Web UI first.');
  console.log(`[COLAB] Attaching to ${rt.runtimeSpec?.accelerator || 'CPU'} runtime: ${rt.name}`);

  let fullRt = rt.connectionInfo?.url ? rt : await getRuntime(accessToken, rt.name);
  let conn = fullRt.connectionInfo;

  console.log('[PACK] Packaging GuandamBot + guandancomp + Phase 5 weights...');
  const botTar = await tarGz(
    GUANDAMBOT_ROOT,
    ['Cargo.toml', 'Cargo.lock', 'crates'],
    ['crates/guandan-core/tests/fixtures', 'target']
  );
  const compTar = await tarGz(GUANDANCOMP_ROOT, [
    'package.json',
    'packages/engine/package.json',
    'packages/engine/src',
    'packages/ai/package.json',
    'packages/ai/src',
  ]);

  await uploadFileToColab(conn, 'content/guandambot_h2h.tar.gz', botTar);
  await uploadFileToColab(conn, 'content/guandancomp_h2h.tar.gz', compTar);
  await uploadFileToColab(conn, 'content/guandancomp/h2h_match.ts', Buffer.from(REMOTE_H2H_TS, 'utf8'));

  for (const w of ['belief_net.gbnn', 'value_net.gbnn', 'policy_net.gbnn']) {
    const fp = path.join(GUANDAMBOT_ROOT, 'weights', w);
    const buf = fs.readFileSync(fp);
    console.log(`[UPLOAD] weights/${w} (${(buf.length / 1024).toFixed(1)} KB)`);
    await uploadFileToColab(conn, `content/h2h_${w}`, buf);
  }

  console.log('\n[STEP 1] Setting up Node 24 & compiling GuandamBot release on Colab...');
  await executeOnColabRuntime(conn, buildSetupScript(), {
    onLog: (l) => console.log(l),
    timeoutMs: 15 * 60 * 1000,
  });

  // Suite 1: 20 pairs (40 hands) @ 200ms
  console.log('\n[STEP 2] Running Suite 1: 20 pairs (40 hands) @ 200ms/move...');
  fullRt = await getRuntime((await getValidAccessToken()).accessToken, rt.name);
  conn = fullRt.connectionInfo || conn;
  await executeOnColabRuntime(conn, buildSuiteScript(20, 200, 0), {
    onLog: (l) => console.log(l),
    timeoutMs: 25 * 60 * 1000,
  });

  // Suite 2: 10 pairs (20 hands) @ 1000ms
  console.log('\n[STEP 3] Running Suite 2: 10 pairs (20 hands) @ 1000ms/move...');
  fullRt = await getRuntime((await getValidAccessToken()).accessToken, rt.name);
  conn = fullRt.connectionInfo || conn;
  await executeOnColabRuntime(conn, buildSuiteScript(10, 1000, 100), {
    onLog: (l) => console.log(l),
    timeoutMs: 25 * 60 * 1000,
  });

  console.log('\n[DONE] Both formal H2H suites completed cleanly! (Colab runtime left running)');
}

main().catch((err) => {
  console.error('[ERROR]', err);
  process.exit(1);
});
