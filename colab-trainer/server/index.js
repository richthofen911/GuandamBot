import express from 'express';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { getSubscription, getValidAccessToken, listRuntimes } from './colabClient.js';
import { TrainingOrchestrator } from './orchestrator.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PUBLIC_DIR = path.join(__dirname, '..', 'public');
const PORT = Number(process.env.PORT || 3002);

const app = express();
app.use(express.json({ limit: '2mb' }));
app.use(express.static(PUBLIC_DIR));

const orchestrator = new TrainingOrchestrator();

app.get('/api/status', async (_req, res) => {
  let colab = { connected: false, email: '', tier: '', runtimes: [], error: '' };
  try {
    const { accessToken, email } = await getValidAccessToken();
    const [sub, runtimes] = await Promise.all([
      getSubscription(accessToken).catch(() => ({})),
      listRuntimes(accessToken).catch(() => []),
    ]);
    colab = {
      connected: true,
      email,
      tier: sub?.tier || sub?.subscriptionTier || 'PRO',
      runtimes: runtimes.map((r) => ({
        name: r.name,
        accelerator: r.runtimeSpec?.accelerator || 'CPU',
        shape: r.runtimeSpec?.shape || '',
        state: r.state || 'ACTIVE',
      })),
      error: '',
    };
  } catch (err) {
    colab.error = err.message;
  }
  res.json({
    colab,
    job: orchestrator.getPublicState(),
  });
});

app.get('/api/events', (req, res) => {
  res.setHeader('Content-Type', 'text/event-stream');
  res.setHeader('Cache-Control', 'no-cache');
  res.setHeader('Connection', 'keep-alive');
  res.flushHeaders?.();
  orchestrator.subscribe(res);

  const keepalive = setInterval(() => {
    try {
      res.write(': ping\n\n');
    } catch {
      clearInterval(keepalive);
    }
  }, 15_000);

  req.on('close', () => {
    clearInterval(keepalive);
    orchestrator.unsubscribe(res);
  });
});

app.post('/api/start', async (req, res) => {
  try {
    const state = await orchestrator.startJob(req.body || {});
    res.json({ ok: true, state });
  } catch (err) {
    res.status(400).json({ ok: false, error: err.message });
  }
});

app.post('/api/auto-terminate', (req, res) => {
  const enabled = Boolean(req.body?.enabled);
  if (orchestrator.state.config) {
    orchestrator.state.config.autoTerminate = enabled;
  }
  orchestrator.log(`Auto-terminate updated live -> ${enabled ? 'ON' : 'OFF'}`);
  orchestrator.broadcast({ type: 'state', state: orchestrator.getPublicState() });
  res.json({ ok: true, autoTerminate: enabled });
});

app.post('/api/stop', async (_req, res) => {
  await orchestrator.stopJob();
  res.json({ ok: true, state: orchestrator.getPublicState() });
});

app.post('/api/terminate-all', async (_req, res) => {
  try {
    const terminated = await orchestrator.terminateAllRuntimes();
    res.json({ ok: true, terminated });
  } catch (err) {
    res.status(500).json({ ok: false, error: err.message });
  }
});

const server = app.listen(PORT, '127.0.0.1', () => {
  console.log(`GuandamBot Colab Trainer Dashboard running at http://127.0.0.1:${PORT}`);
});

// Safety guard: terminate active runtime on shutdown ONLY if autoTerminate is enabled
async function shutdown() {
  if (orchestrator.state.runtimeName && orchestrator.state.config?.autoTerminate !== false) {
    console.log('Shutting down: terminating active Colab runtime...');
    await orchestrator.stopJob();
  }
  server.close(() => process.exit(0));
}
process.on('SIGINT', shutdown);
process.on('SIGTERM', shutdown);
