import argparse
import json
import os
import struct
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

BELIEF_STATIC_DIM = 342
BELIEF_SEQ_LEN = 32
BELIEF_STEP_DIM = 24
BELIEF_IN = BELIEF_STATIC_DIM + BELIEF_SEQ_LEN * BELIEF_STEP_DIM  # 1110
BELIEF_OUT = 162
VALUE_IN = 348
POLICY_IN = 194
POLICY_MAX_CANDS = 8


def emit_metric(payload: dict):
    print("METRIC:" + json.dumps(payload, separators=(",", ":")), flush=True)


class ResBlock(nn.Module):
    """Pre-Norm Residual MLP block: x + Linear2(SiLU(Linear1(LayerNorm(x))))"""

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.15):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        h = self.norm(x)
        h = F.silu(self.fc1(h))
        h = self.drop(h)
        return x + self.fc2(h)


class BeliefNetSeqV2(nn.Module):
    """Static (342) + 1-layer GRU over recent 32 actions (24-dim/step) -> ResNet-MLP."""

    def __init__(
        self,
        static_dim: int = BELIEF_STATIC_DIM,
        seq_len: int = BELIEF_SEQ_LEN,
        step_dim: int = BELIEF_STEP_DIM,
        gru_hidden: int = 128,
        dim: int = 384,
        num_blocks: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.static_dim = static_dim
        self.seq_len = seq_len
        self.step_dim = step_dim
        self.gru_hidden = gru_hidden
        self.gru = nn.GRU(step_dim, gru_hidden, num_layers=1, batch_first=True)
        self.in_proj = nn.Linear(static_dim + gru_hidden, dim)
        self.blocks = nn.ModuleList([ResBlock(dim, dim, dropout) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, BELIEF_OUT)

    def forward(self, x):
        static_x = x[:, : self.static_dim]
        seq_x = x[:, self.static_dim :].view(x.size(0), self.seq_len, self.step_dim)
        lengths = (seq_x[:, :, 0] > 0.5).sum(dim=1)
        h_seq = torch.zeros(x.size(0), self.gru_hidden, device=x.device, dtype=x.dtype)
        non_empty = lengths > 0
        if non_empty.any():
            packed = nn.utils.rnn.pack_padded_sequence(
                seq_x[non_empty],
                lengths[non_empty].cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            _, h_n = self.gru(packed)
            h_seq[non_empty] = h_n.squeeze(0)
        fused = torch.cat([static_x, h_seq], dim=-1)
        h = F.silu(self.in_proj(fused))
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.out_norm(h))


class ValueNetV2(nn.Module):
    def __init__(self, dim: int = 256, num_blocks: int = 2, dropout: float = 0.20):
        super().__init__()
        self.in_proj = nn.Linear(VALUE_IN, dim)
        self.blocks = nn.ModuleList([ResBlock(dim, dim, dropout) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 1)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        h = F.silu(self.in_proj(x))
        for blk in self.blocks:
            h = blk(h)
        return torch.tanh(self.head(self.out_norm(h))).squeeze(-1)


class PolicyNetV2(nn.Module):
    def __init__(self, dim: int = 256, num_blocks: int = 2, dropout: float = 0.15):
        super().__init__()
        self.in_proj = nn.Linear(POLICY_IN, dim)
        self.blocks = nn.ModuleList([ResBlock(dim, dim, dropout) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 1)

    def forward(self, x):
        # x: [..., POLICY_IN] -> [...]
        h = F.silu(self.in_proj(x))
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.out_norm(h)).squeeze(-1)


def _write_linear(f, lin: nn.Linear):
    w = lin.weight.detach().cpu().numpy().astype(np.float32)  # [out, in]
    b = lin.bias.detach().cpu().numpy().astype(np.float32)    # [out]
    out_dim, in_dim = w.shape
    f.write(struct.pack("<II", in_dim, out_dim))
    f.write(w.tobytes())
    f.write(b.tobytes())


def _write_layernorm(f, ln: nn.LayerNorm):
    gamma = ln.weight.detach().cpu().numpy().astype(np.float32)
    beta = ln.bias.detach().cpu().numpy().astype(np.float32)
    f.write(struct.pack("<If", len(gamma), float(ln.eps)))
    f.write(gamma.tobytes())
    f.write(beta.tobytes())


def export_gbnn_v2(model: nn.Module, path: str):
    """Export ResNet-MLP V2 (optional GruFuse -> Linear -> SiLU -> ResBlocks -> LayerNorm -> Linear) to .gbnn v2."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    has_gru = hasattr(model, "gru")
    num_ops = (1 if has_gru else 0) + 2 + len(model.blocks) + 2
    with open(path, "wb") as f:
        f.write(b"GBNN")
        f.write(struct.pack("<II", 2, num_ops))

        if has_gru:
            # 6: GruFuse
            f.write(struct.pack("<I", 6))
            f.write(struct.pack("<IIII", model.static_dim, model.seq_len, model.step_dim, model.gru_hidden))
            f.write(model.gru.weight_ih_l0.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(model.gru.bias_ih_l0.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(model.gru.weight_hh_l0.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(model.gru.bias_hh_l0.detach().cpu().numpy().astype(np.float32).tobytes())

        # 1: Linear(in_proj)
        f.write(struct.pack("<I", 1))
        _write_linear(f, model.in_proj)

        # 3: SiLU
        f.write(struct.pack("<I", 3))

        # 5: ResBlock x N
        for blk in model.blocks:
            f.write(struct.pack("<I", 5))
            dim = blk.norm.normalized_shape[0]
            hid = blk.fc1.out_features
            f.write(struct.pack("<IIf", dim, hid, float(blk.norm.eps)))
            f.write(blk.norm.weight.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(blk.norm.bias.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(blk.fc1.weight.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(blk.fc1.bias.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(blk.fc2.weight.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(blk.fc2.bias.detach().cpu().numpy().astype(np.float32).tobytes())

        # 4: LayerNorm(out_norm)
        f.write(struct.pack("<I", 4))
        _write_layernorm(f, model.out_norm)

        # 1: Linear(head)
        f.write(struct.pack("<I", 1))
        _write_linear(f, model.head)

    size_kb = os.path.getsize(path) / 1024.0
    print(f"Exported gbnn v2 {path} ({num_ops} ops, {size_kb:.1f} KB)", flush=True)
    return size_kb


def gpu_mem_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 1)
    return 0.0


def load_concat_bin(data_dirs: list[str], filename: str, stride: int) -> np.ndarray:
    chunks = []
    for d in data_dirs:
        p = os.path.join(d, filename)
        if os.path.exists(p):
            raw = np.fromfile(p, dtype=np.float32)
            if raw.size == 0 or raw.size % stride != 0:
                print(f"[WARN] Skipping {p}: float count {raw.size} not divisible by stride {stride}", flush=True)
                continue
            n = raw.size // stride
            chunks.append(raw.reshape(n, stride))
    if not chunks:
        return np.empty((0, stride), dtype=np.float32)
    return np.concatenate(chunks, axis=0)


def train_belief(data_dirs: list[str], out_path: str, device: torch.device, epochs: int, batch_size: int, lr: float, iteration: int):
    stride = BELIEF_IN + BELIEF_OUT
    arr = load_concat_bin(data_dirs, "belief_data.bin", stride)
    n = len(arr)
    if n < 64:
        print(f"[BeliefNet] Skip: too few samples ({n})", flush=True)
        return
    print(f"\n=== Training BeliefNetSeqV2 (GRU+Static, iter={iteration}, samples={n}) on {device} ===", flush=True)
    perm = np.random.default_rng(2026 + iteration).permutation(n)
    split = max(1, int(n * 0.92))
    tr_idx = perm[:split]
    va_idx = perm[split:]
    X_tr = torch.from_numpy(arr[tr_idx, :BELIEF_IN])
    Y_tr = torch.from_numpy((arr[tr_idx, BELIEF_IN:] > 0.0).astype(np.float32))
    X_va = torch.from_numpy(arr[va_idx, :BELIEF_IN])
    Y_va = torch.from_numpy((arr[va_idx, BELIEF_IN:] > 0.0).astype(np.float32))
    del arr

    train_ds = TensorDataset(X_tr, Y_tr)
    val_ds = TensorDataset(X_va, Y_va)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False)

    model = BeliefNetSeqV2().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    bce = nn.BCEWithLogitsLoss(reduction="none")

    best_val = float("inf")
    best_state = None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss, tr_cnt = 0.0, 0
        for bx, by in train_loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            bm = (bx[:, 108:162] > 0.0).float().repeat(1, 3)
            opt.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = (bce(logits, by) * bm).sum() / bm.sum().clamp_min(1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss += loss.item() * bx.size(0)
            tr_cnt += bx.size(0)
        sched.step()

        model.eval()
        va_loss, va_cnt = 0.0, 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                bm = (bx[:, 108:162] > 0.0).float().repeat(1, 3)
                logits = model(bx)
                loss = (bce(logits, by) * bm).sum() / bm.sum().clamp_min(1.0)
                va_loss += loss.item() * bx.size(0)
                va_cnt += bx.size(0)

        avg_tr = tr_loss / max(1, tr_cnt)
        avg_va = va_loss / max(1, va_cnt)
        if avg_va < best_val:
            best_val = avg_va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(f"  [Belief] Epoch {ep:2d}/{epochs} | train_bce={avg_tr:.4f} | val_bce={avg_va:.4f} | {time.time()-t0:.1f}s", flush=True)
        emit_metric({
            "type": "train_epoch",
            "model": "belief",
            "iteration": iteration,
            "epoch": ep,
            "epochs": epochs,
            "trainLoss": round(avg_tr, 5),
            "valLoss": round(avg_va, 5),
            "samples": n,
            "vramMb": gpu_mem_mb(device),
            "elapsedSec": round(time.time() - t0, 2),
        })

    if best_state is not None:
        model.load_state_dict(best_state)
    export_gbnn_v2(model, out_path)


def train_value(data_dirs: list[str], out_path: str, device: torch.device, epochs: int, batch_size: int, lr: float, iteration: int):
    stride = VALUE_IN + 1
    arr = load_concat_bin(data_dirs, "value_data.bin", stride)
    n = len(arr)
    if n < 64:
        print(f"[ValueNet] Skip: too few samples ({n})", flush=True)
        return
    print(f"\n=== Training ValueNetV2 (iter={iteration}, samples={n}) on {device} ===", flush=True)
    perm = np.random.default_rng(3026 + iteration).permutation(n)
    arr = arr[perm]
    X = torch.from_numpy(arr[:, :VALUE_IN].copy())
    Y = torch.from_numpy(arr[:, VALUE_IN].copy())

    split = max(1, int(n * 0.92))
    train_ds = TensorDataset(X[:split], Y[:split])
    val_ds = TensorDataset(X[split:], Y[split:])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False)

    model = ValueNetV2().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=min(lr, 5e-4), weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    loss_fn = nn.SmoothL1Loss(beta=0.25)

    best_val = float("inf")
    best_state = None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss, tr_cnt = 0.0, 0
        for bx, by in train_loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            pred = model(bx)
            loss = loss_fn(pred, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss += loss.item() * bx.size(0)
            tr_cnt += bx.size(0)
        sched.step()

        model.eval()
        va_loss, va_sign_ok, va_cnt = 0.0, 0, 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                pred = model(bx)
                va_loss += loss_fn(pred, by).item() * bx.size(0)
                va_sign_ok += ((pred > 0) == (by > 0)).sum().item()
                va_cnt += bx.size(0)

        avg_tr = tr_loss / max(1, tr_cnt)
        avg_va = va_loss / max(1, va_cnt)
        win_acc = va_sign_ok * 100.0 / max(1, va_cnt)
        if avg_va < best_val:
            best_val = avg_va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(f"  [Value]  Epoch {ep:2d}/{epochs} | train_loss={avg_tr:.4f} | val_loss={avg_va:.4f} | win_acc={win_acc:.1f}% | {time.time()-t0:.1f}s", flush=True)
        emit_metric({
            "type": "train_epoch",
            "model": "value",
            "iteration": iteration,
            "epoch": ep,
            "epochs": epochs,
            "trainLoss": round(avg_tr, 5),
            "valLoss": round(avg_va, 5),
            "winAcc": round(win_acc, 2),
            "samples": n,
            "vramMb": gpu_mem_mb(device),
            "elapsedSec": round(time.time() - t0, 2),
        })

    if best_state is not None:
        model.load_state_dict(best_state)
    export_gbnn_v2(model, out_path)


def train_policy(data_dirs: list[str], out_path: str, device: torch.device, epochs: int, batch_size: int, lr: float, iteration: int):
    stride = 1 + POLICY_MAX_CANDS * POLICY_IN + POLICY_MAX_CANDS
    arr = load_concat_bin(data_dirs, "policy_data.bin", stride)
    n = len(arr)
    if n < 64:
        print(f"[PolicyNet] Skip: too few samples ({n})", flush=True)
        return
    print(f"\n=== Training PolicyNetV2 (iter={iteration}, samples={n}) on {device} ===", flush=True)
    perm = np.random.default_rng(4026 + iteration).permutation(n)
    arr = arr[perm]
    n_cands = torch.from_numpy(arr[:, 0].astype(np.int64))
    X = torch.from_numpy(arr[:, 1 : 1 + POLICY_MAX_CANDS * POLICY_IN].reshape(n, POLICY_MAX_CANDS, POLICY_IN).copy())
    Y = torch.from_numpy(arr[:, 1 + POLICY_MAX_CANDS * POLICY_IN :].copy())

    split = max(1, int(n * 0.92))
    train_ds = TensorDataset(X[:split], Y[:split], n_cands[:split])
    val_ds = TensorDataset(X[split:], Y[split:], n_cands[split:])
    train_loader = DataLoader(train_ds, batch_size=max(256, batch_size // 2), shuffle=True, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = PolicyNetV2().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    arange_k = torch.arange(POLICY_MAX_CANDS, device=device).unsqueeze(0)
    best_val = float("inf")
    best_state = None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss, tr_cnt = 0.0, 0
        for bx, by, bn in train_loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            bn = bn.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(bx)  # [B, 8]
            mask = arange_k < bn.unsqueeze(1)
            masked_logits = logits.masked_fill(~mask, -1e9)
            log_probs = F.log_softmax(masked_logits, dim=-1)
            loss = -(by * log_probs).sum(dim=-1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss += loss.item() * bx.size(0)
            tr_cnt += bx.size(0)
        sched.step()

        model.eval()
        va_loss, top1_ok, top3_ok, va_cnt = 0.0, 0, 0, 0
        with torch.no_grad():
            for bx, by, bn in val_loader:
                bx, by, bn = bx.to(device), by.to(device), bn.to(device)
                logits = model(bx)
                mask = arange_k < bn.unsqueeze(1)
                masked_logits = logits.masked_fill(~mask, -1e9)
                log_probs = F.log_softmax(masked_logits, dim=-1)
                loss = -(by * log_probs).sum(dim=-1).mean()
                va_loss += loss.item() * bx.size(0)

                target_best = by.argmax(dim=-1)
                pred_top1 = masked_logits.argmax(dim=-1)
                pred_top3 = masked_logits.topk(min(3, POLICY_MAX_CANDS), dim=-1).indices
                top1_ok += (pred_top1 == target_best).sum().item()
                top3_ok += (pred_top3 == target_best.unsqueeze(1)).any(dim=-1).sum().item()
                va_cnt += bx.size(0)

        avg_tr = tr_loss / max(1, tr_cnt)
        avg_va = va_loss / max(1, va_cnt)
        t1 = top1_ok * 100.0 / max(1, va_cnt)
        t3 = top3_ok * 100.0 / max(1, va_cnt)
        if avg_va < best_val:
            best_val = avg_va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(f"  [Policy] Epoch {ep:2d}/{epochs} | train_ce={avg_tr:.4f} | val_ce={avg_va:.4f} | top1={t1:.1f}% | top3={t3:.1f}% | {time.time()-t0:.1f}s", flush=True)
        emit_metric({
            "type": "train_epoch",
            "model": "policy",
            "iteration": iteration,
            "epoch": ep,
            "epochs": epochs,
            "trainLoss": round(avg_tr, 5),
            "valLoss": round(avg_va, 5),
            "top1Acc": round(t1, 2),
            "top3Acc": round(t3, 2),
            "samples": n,
            "vramMb": gpu_mem_mb(device),
            "elapsedSec": round(time.time() - t0, 2),
        })

    if best_state is not None:
        model.load_state_dict(best_state)
    export_gbnn_v2(model, out_path)


def main():
    parser = argparse.ArgumentParser(description="GuandamBot Phase 4 Neural Trainer (gbnn v2)")
    parser.add_argument("--data-dir", default=os.path.join(os.path.dirname(__file__), "data"), help="Comma-separated replay buffer dirs")
    parser.add_argument("--belief-extra-dir", default="", help="Optional extra bootstrap dir for BeliefNet")
    parser.add_argument("--weights-dir", default=os.path.join(os.path.dirname(__file__), "..", "weights"))
    parser.add_argument("--only", choices=["all", "belief", "value", "policy"], default="all")
    parser.add_argument("--epochs-belief", type=int, default=12)
    parser.add_argument("--epochs-value", type=int, default=10)
    parser.add_argument("--epochs-policy", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--iteration", type=int, default=1)
    args = parser.parse_args()

    data_dirs = [d.strip() for d in args.data_dir.split(",") if d.strip()]
    belief_dirs = list(data_dirs)
    if args.belief_extra_dir and os.path.isdir(args.belief_extra_dir):
        belief_dirs.append(args.belief_extra_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Using device: {device} ({gpu_name}) | replay_dirs={len(data_dirs)}", flush=True)
    emit_metric({"type": "gpu_info", "device": str(device), "gpuName": gpu_name})

    if args.only in ("all", "belief"):
        train_belief(
            belief_dirs,
            os.path.join(args.weights_dir, "belief_net.gbnn"),
            device,
            args.epochs_belief,
            args.batch_size,
            args.lr,
            args.iteration,
        )
    if args.only in ("all", "value"):
        train_value(
            data_dirs,
            os.path.join(args.weights_dir, "value_net.gbnn"),
            device,
            args.epochs_value,
            args.batch_size,
            args.lr,
            args.iteration,
        )
    if args.only in ("all", "policy"):
        train_policy(
            data_dirs,
            os.path.join(args.weights_dir, "policy_net.gbnn"),
            device,
            args.epochs_policy,
            args.batch_size,
            args.lr,
            args.iteration,
        )


if __name__ == "__main__":
    main()
