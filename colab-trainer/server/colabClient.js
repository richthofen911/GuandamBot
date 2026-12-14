import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import WebSocket from 'ws';

const COLAB_API_BASE = 'https://colaboratory.googleapis.com';
const GOOGLE_TOKEN_URL = 'https://oauth2.googleapis.com/token';

export const DEFAULT_COLAB_CONFIG_PATH =
  process.env.COLAB_CONFIG_PATH ||
  path.resolve('C:/Users/angel/Projects/ColabGPUInvoke/.colab-config.json');

export function readColabConfig() {
  if (!fs.existsSync(DEFAULT_COLAB_CONFIG_PATH)) {
    throw new Error(
      `Colab OAuth config not found at ${DEFAULT_COLAB_CONFIG_PATH}. Sign in via ColabGPUInvoke first.`
    );
  }
  return JSON.parse(fs.readFileSync(DEFAULT_COLAB_CONFIG_PATH, 'utf8'));
}

function writeColabConfig(cfg) {
  try {
    fs.writeFileSync(DEFAULT_COLAB_CONFIG_PATH, JSON.stringify(cfg, null, 2), 'utf8');
  } catch {
    // Non-fatal if read-only
  }
}

export async function getValidAccessToken() {
  const cfg = readColabConfig();
  const { accessToken, refreshToken, expiresAt, clientId, clientSecret } = cfg.oauth || {};
  if (!accessToken && !refreshToken) {
    throw new Error('No Google Colab OAuth tokens found in .colab-config.json.');
  }
  const now = Date.now();
  if (accessToken && (!expiresAt || expiresAt - now > 90_000)) {
    return { accessToken, email: cfg.oauth?.userEmail || '' };
  }
  if (!refreshToken || !clientId || !clientSecret) {
    if (accessToken) return { accessToken, email: cfg.oauth?.userEmail || '' };
    throw new Error('Cannot refresh Colab OAuth token: missing refreshToken/clientId/clientSecret.');
  }
  const body = new URLSearchParams({
    refresh_token: refreshToken,
    client_id: clientId,
    client_secret: clientSecret,
    grant_type: 'refresh_token',
  });
  const resp = await fetch(GOOGLE_TOKEN_URL, {
    method: 'POST',
    headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
    body: body.toString(),
  });
  const data = await resp.json();
  if (!resp.ok) {
    throw new Error(data.error_description || data.error || `Token refresh failed (${resp.status})`);
  }
  cfg.oauth.accessToken = data.access_token;
  cfg.oauth.expiresAt = Date.now() + Number(data.expires_in || 3600) * 1000;
  writeColabConfig(cfg);
  return { accessToken: cfg.oauth.accessToken, email: cfg.oauth?.userEmail || '' };
}

async function colabFetch(accessToken, apiPath, options = {}) {
  const url = `${COLAB_API_BASE}${apiPath}`;
  const resp = await fetch(url, {
    ...options,
    headers: {
      Authorization: `Bearer ${accessToken}`,
      'Content-Type': 'application/json',
      ...(options.headers || {}),
    },
  });
  const text = await resp.text();
  let json = null;
  try {
    json = text ? JSON.parse(text) : {};
  } catch {
    json = { raw: text };
  }
  if (!resp.ok) {
    const errMsg =
      json?.error?.message ||
      json?.message ||
      `Colab API ${options.method || 'GET'} ${apiPath} failed (${resp.status})`;
    const err = new Error(errMsg);
    err.status = resp.status;
    err.details = json;
    throw err;
  }
  return json;
}

export async function getSubscription(accessToken) {
  return colabFetch(accessToken, '/v1beta/subscription');
}

export async function listRuntimes(accessToken) {
  const data = await colabFetch(accessToken, '/v1beta/runtimes');
  return data.runtimes || [];
}

export async function getRuntime(accessToken, runtimeName) {
  const cleanName = runtimeName.startsWith('runtimes/') ? runtimeName : `runtimes/${runtimeName}`;
  return colabFetch(accessToken, `/v1beta/${cleanName}`);
}

export async function deleteRuntime(accessToken, runtimeName) {
  const cleanName = runtimeName.startsWith('runtimes/') ? runtimeName : `runtimes/${runtimeName}`;
  return colabFetch(accessToken, `/v1beta/${cleanName}?allowMissing=true`, {
    method: 'DELETE',
  });
}

export async function createGpuRuntime(
  accessToken,
  { accelerator = 'L4', shape = 'SHAPE_STANDARD', onLog, signal } = {}
) {
  const requestId = crypto.randomUUID();
  onLog?.(`Requesting Colab ${accelerator} GPU runtime (${shape})...`);
  const op = await colabFetch(accessToken, `/v1beta/runtimes?requestId=${encodeURIComponent(requestId)}`, {
    method: 'POST',
    body: JSON.stringify({
      runtimeSpec: {
        variant: 'VARIANT_GPU',
        accelerator,
        shape,
      },
    }),
  });

  if (op.done) {
    if (op.error) throw new Error(op.error.message || 'Colab runtime creation failed.');
    return op.response;
  }

  const opName = op.name;
  onLog?.(`Waiting for ${accelerator} allocation (${opName})...`);

  const maxAttempts = 90;
  for (let i = 0; i < maxAttempts; i++) {
    if (signal?.aborted) throw new Error('Job aborted during runtime provisioning.');
    await new Promise((r) => setTimeout(r, 2000));
    const current = await colabFetch(accessToken, `/v1/${opName}`);
    if (current.done) {
      if (current.error) {
        const detailReason = current.error?.details?.[0]?.reason;
        throw new Error(
          `${current.error.message || 'Runtime allocation failed'}${detailReason ? ` (${detailReason})` : ''}`
        );
      }
      onLog?.(`Colab ${accelerator} runtime ready: ${current.response?.name || 'assigned'}`);
      return current.response;
    }
    if (i > 0 && i % 5 === 0) {
      onLog?.(`Still provisioning ${accelerator} GPU... (${i * 2}s)`);
    }
  }
  throw new Error(`Timed out waiting for Colab ${accelerator} runtime allocation.`);
}

function makeJupyterHeaders(connectionInfo) {
  return {
    'X-Colab-Runtime-Proxy-Token': connectionInfo.token,
    'X-Colab-Client-Agent': 'GuandamBotTrainer/1.0',
    'Content-Type': 'application/json',
  };
}

/**
 * Upload a binary file to the Colab runtime via Jupyter Contents API (relative to /content).
 */
export async function uploadFileToColab(connectionInfo, remoteRelPath, buffer) {
  const baseUrl = String(connectionInfo.url || '').replace(/\/+$/, '');
  const cleanRel = remoteRelPath.replace(/^\/+/, '');
  const url = `${baseUrl}/api/contents/${cleanRel}`;
  const resp = await fetch(url, {
    method: 'PUT',
    headers: makeJupyterHeaders(connectionInfo),
    body: JSON.stringify({
      type: 'file',
      format: 'base64',
      content: buffer.toString('base64'),
    }),
  });
  if (!resp.ok) {
    const errText = await resp.text().catch(() => '');
    throw new Error(`Upload ${cleanRel} failed (${resp.status}): ${errText.slice(0, 200)}`);
  }
  return resp.json();
}

/**
 * Download a binary file from the Colab runtime via Jupyter Contents API (relative to /content).
 */
export async function downloadFileFromColab(connectionInfo, remoteRelPath) {
  const baseUrl = String(connectionInfo.url || '').replace(/\/+$/, '');
  const cleanRel = remoteRelPath.replace(/^\/+/, '');
  const url = `${baseUrl}/api/contents/${cleanRel}?content=1&format=base64`;
  const resp = await fetch(url, {
    method: 'GET',
    headers: makeJupyterHeaders(connectionInfo),
  });
  if (!resp.ok) {
    const errText = await resp.text().catch(() => '');
    throw new Error(`Download ${cleanRel} failed (${resp.status}): ${errText.slice(0, 200)}`);
  }
  const data = await resp.json();
  if (!data.content) {
    throw new Error(`Downloaded ${cleanRel} had empty content.`);
  }
  return Buffer.from(data.content, 'base64');
}

/**
 * Execute Python code on the Colab runtime over Jupyter WebSocket, streaming every line to onLog.
 */
export async function executeOnColabRuntime(
  connectionInfo,
  pythonCode,
  { onLog, timeoutMs = 45 * 60 * 1000, signal } = {}
) {
  const baseUrl = String(connectionInfo.url || '').replace(/\/+$/, '');
  const proxyToken = connectionInfo.token;
  if (!baseUrl || !proxyToken) {
    throw new Error('Runtime connectionInfo is missing url or token.');
  }

  const jupyterHeaders = makeJupyterHeaders(connectionInfo);

  let kernelId = null;
  const listResp = await fetch(`${baseUrl}/api/kernels`, { headers: jupyterHeaders });
  if (listResp.ok) {
    const kernels = await listResp.json();
    if (Array.isArray(kernels) && kernels.length > 0) {
      kernelId = kernels[0].id;
      onLog?.(`Attached to Jupyter kernel ${kernelId}`);
    }
  }
  if (!kernelId) {
    const createResp = await fetch(`${baseUrl}/api/kernels`, {
      method: 'POST',
      headers: jupyterHeaders,
      body: JSON.stringify({ name: 'python3' }),
    });
    if (!createResp.ok) {
      const errText = await createResp.text().catch(() => '');
      throw new Error(`Failed to start Jupyter kernel (${createResp.status}): ${errText.slice(0, 200)}`);
    }
    const created = await createResp.json();
    kernelId = created.id;
    onLog?.(`Started Jupyter kernel ${kernelId}`);
  }

  const sessionId = crypto.randomUUID();
  const wsUrl =
    baseUrl.replace(/^http/i, 'ws') +
    `/api/kernels/${kernelId}/channels?session_id=${encodeURIComponent(sessionId)}`;
  const msgId = crypto.randomUUID();

  return new Promise((resolve, reject) => {
    let stdoutBuf = '';
    let stderrBuf = '';
    let lineRemainder = '';
    let settled = false;

    const ws = new WebSocket(wsUrl, {
      headers: {
        'X-Colab-Runtime-Proxy-Token': proxyToken,
        'X-Colab-Client-Agent': 'GuandamBotTrainer/1.0',
      },
    });

    const pingInterval = setInterval(() => {
      if (ws.readyState === WebSocket.OPEN) {
        try {
          ws.ping();
        } catch {
          // ignore
        }
      }
    }, 20_000);

    const timer = setTimeout(() => {
      finish(new Error('Headless Colab execution timed out.'));
    }, timeoutMs);

    const onAbort = () => {
      finish(new Error('Execution aborted by user.'));
    };
    if (signal) {
      if (signal.aborted) {
        return finish(new Error('Execution aborted by user.'));
      }
      signal.addEventListener('abort', onAbort, { once: true });
    }

    function finish(err, result) {
      if (settled) return;
      settled = true;
      clearInterval(pingInterval);
      clearTimeout(timer);
      if (signal) signal.removeEventListener('abort', onAbort);
      if (lineRemainder.trim()) {
        onLog?.(lineRemainder);
        lineRemainder = '';
      }
      try {
        ws.close();
      } catch {
        // ignore
      }
      if (err) reject(err);
      else resolve(result);
    }

    ws.on('open', () => {
      const executeMsg = {
        header: {
          msg_id: msgId,
          username: 'guandambot',
          session: sessionId,
          msg_type: 'execute_request',
          version: '5.3',
        },
        parent_header: {},
        metadata: {},
        content: {
          code: pythonCode,
          silent: false,
          store_history: false,
          user_expressions: {},
          allow_stdin: false,
          stop_on_error: true,
        },
        buffers: [],
        channel: 'shell',
      };
      ws.send(JSON.stringify(executeMsg));
    });

    ws.on('message', (raw) => {
      try {
        const msg = JSON.parse(raw.toString());
        if (msg.parent_header?.msg_id !== msgId) return;

        const msgType = msg.header?.msg_type;
        if (msgType === 'stream') {
          const text = msg.content?.text || '';
          if (msg.content?.name === 'stderr') stderrBuf += text;
          else stdoutBuf += text;

          // Proper line buffering so METRIC:{...} JSON lines are never split mid-chunk!
          const combined = lineRemainder + text;
          const parts = combined.split(/\r?\n/);
          lineRemainder = parts.pop() || '';
          for (const line of parts) {
            if (line.trim()) onLog?.(line);
          }
        } else if (msgType === 'error') {
          const evalue = `${msg.content?.ename || 'Error'}: ${msg.content?.evalue || ''}`;
          stderrBuf += `\n${evalue}\n`;
          onLog?.(`[ERROR] ${evalue}`);
        } else if (msgType === 'execute_reply') {
          if (msg.content?.status === 'error') {
            finish(new Error(`${msg.content.ename}: ${msg.content.evalue}`));
          } else {
            finish(null, { stdout: stdoutBuf, stderr: stderrBuf });
          }
        }
      } catch {
        // ignore non-JSON frames
      }
    });

    ws.on('error', (err) => {
      finish(new Error(`Jupyter WebSocket error: ${err.message}`));
    });

    ws.on('close', (code, reason) => {
      if (!settled) {
        const why = reason ? reason.toString() : '';
        finish(
          new Error(
            `Jupyter WebSocket closed before execution finished (code ${code}${why ? `: ${why}` : ''}).`
          )
        );
      }
    });
  });
}
