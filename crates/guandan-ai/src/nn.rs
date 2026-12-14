use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use std::sync::{OnceLock, RwLock};

/// Pure-Rust, zero-dependency, SIMD-auto-vectorizable Neural Network inference engine.
/// Supports both:
/// - `.gbnn` v1: Sequential Linear + ReLU MLP
/// - `.gbnn` v2: Composable ops (Linear, ReLU, SiLU, LayerNorm, Pre-Norm ResBlock)
///
/// Single forward pass runs in ~15-60 microseconds with zero GPU PCIe overhead,
/// enabling high-throughput multi-core CPU inference across all rayon threads.
#[derive(Debug, Clone)]
pub struct LinearLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    /// Row-major weights [out_dim * in_dim]
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl LinearLayer {
    #[inline]
    pub fn forward(&self, input: &[f32], output: &mut [f32], relu: bool) {
        debug_assert_eq!(input.len(), self.in_dim);
        debug_assert_eq!(output.len(), self.out_dim);
        for (o, out_val) in output.iter_mut().enumerate() {
            let row = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
            let mut sum = self.bias[o];
            // Auto-vectorizes cleanly to AVX2/FMA under opt-level=3
            for i in 0..self.in_dim {
                sum += row[i] * input[i];
            }
            *out_val = if relu && sum < 0.0 { 0.0 } else { sum };
        }
    }
}

#[derive(Debug, Clone)]
pub struct LayerNormOp {
    pub dim: usize,
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
    pub eps: f32,
}

impl LayerNormOp {
    #[inline]
    pub fn forward(&self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len(), self.dim);
        debug_assert_eq!(output.len(), self.dim);
        let inv_n = 1.0 / (self.dim as f32);
        let mut mean = 0.0f32;
        for &v in input {
            mean += v;
        }
        mean *= inv_n;

        let mut var = 0.0f32;
        for &v in input {
            let d = v - mean;
            var += d * d;
        }
        let inv_std = 1.0 / (var * inv_n + self.eps).sqrt();

        for i in 0..self.dim {
            output[i] = (input[i] - mean) * inv_std * self.gamma[i] + self.beta[i];
        }
    }
}

#[derive(Debug, Clone)]
pub struct ResBlockOp {
    pub norm: LayerNormOp,
    pub fc1: LinearLayer,
    pub fc2: LinearLayer,
}

impl ResBlockOp {
    #[inline]
    pub fn forward_with_scratch(
        &self,
        input: &[f32],
        output: &mut [f32],
        normed: &mut Vec<f32>,
        h: &mut Vec<f32>,
        delta: &mut Vec<f32>,
    ) {
        let dim = self.norm.dim;
        let hid = self.fc1.out_dim;
        normed.resize(dim, 0.0);
        h.resize(hid, 0.0);
        delta.resize(dim, 0.0);

        self.norm.forward(input, normed);
        self.fc1.forward(normed, h, false);
        for v in h.iter_mut() {
            *v = silu(*v);
        }
        self.fc2.forward(h, delta, false);
        for i in 0..dim {
            output[i] = input[i] + delta[i];
        }
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
}

/// Fused GRU sequence encoder + static feature concatenation op (gbnn v2 op_type = 6).
/// Input layout: `[static_feats (static_dim), seq_steps (seq_len * step_dim)]`.
/// Stops scanning sequence when `step[0] <= 0.5` (right-padded sentinel), matching PyTorch
/// `pack_padded_sequence` bit-for-bit.
/// Output layout: `[static_feats (static_dim), final_h (hidden_dim)]`.
#[derive(Debug, Clone)]
pub struct GruFuseOp {
    pub static_dim: usize,
    pub seq_len: usize,
    pub step_dim: usize,
    pub hidden_dim: usize,
    /// Row-major `[3 * hidden_dim, step_dim]` in PyTorch gate order `(r, z, n)`
    pub w_ih: Vec<f32>,
    pub b_ih: Vec<f32>,
    /// Row-major `[3 * hidden_dim, hidden_dim]` in PyTorch gate order `(r, z, n)`
    pub w_hh: Vec<f32>,
    pub b_hh: Vec<f32>,
}

impl GruFuseOp {
    pub fn forward(&self, input: &[f32], output: &mut [f32]) {
        let s_dim = self.static_dim;
        let h_dim = self.hidden_dim;
        let d = self.step_dim;
        debug_assert_eq!(input.len(), s_dim + self.seq_len * d);
        debug_assert_eq!(output.len(), s_dim + h_dim);

        output[..s_dim].copy_from_slice(&input[..s_dim]);
        let mut h = vec![0.0f32; h_dim];
        let mut h_next = vec![0.0f32; h_dim];
        let mut gi = vec![0.0f32; 3 * h_dim];
        let mut gh = vec![0.0f32; 3 * h_dim];

        for t in 0..self.seq_len {
            let offset = s_dim + t * d;
            let step = &input[offset..offset + d];
            if step[0] <= 0.5 {
                break;
            }
            for o in 0..(3 * h_dim) {
                let row_ih = &self.w_ih[o * d..(o + 1) * d];
                let mut sum_i = self.b_ih[o];
                for k in 0..d {
                    sum_i += row_ih[k] * step[k];
                }
                gi[o] = sum_i;

                let row_hh = &self.w_hh[o * h_dim..(o + 1) * h_dim];
                let mut sum_h = self.b_hh[o];
                for k in 0..h_dim {
                    sum_h += row_hh[k] * h[k];
                }
                gh[o] = sum_h;
            }
            for j in 0..h_dim {
                let r = sigmoid(gi[j] + gh[j]);
                let z = sigmoid(gi[h_dim + j] + gh[h_dim + j]);
                let n = (gi[2 * h_dim + j] + r * gh[2 * h_dim + j]).tanh();
                h_next[j] = (1.0 - z) * n + z * h[j];
            }
            std::mem::swap(&mut h, &mut h_next);
        }

        output[s_dim..s_dim + h_dim].copy_from_slice(&h);
    }
}

#[derive(Debug, Clone)]
pub enum ModelOp {
    Linear(LinearLayer),
    ReLU,
    SiLU,
    LayerNorm(LayerNormOp),
    ResBlock(ResBlockOp),
    GruFuse(GruFuseOp),
}

#[derive(Debug, Clone)]
pub struct MlpModel {
    pub version: u32,
    pub ops: Vec<ModelOp>,
}

impl MlpModel {
    /// Binary format `.gbnn`:
    /// Magic: b"GBNN" (4 bytes)
    /// Version: u32 LE (1 or 2)
    ///
    /// Version 1:
    ///   NumLayers: u32 LE
    ///   For each layer: in_dim (u32), out_dim (u32), weight ([f32; out*in]), bias ([f32; out])
    ///   (Implicit ReLU between hidden layers)
    ///
    /// Version 2:
    ///   NumOps: u32 LE
    ///   For each op: op_type (u32 LE):
    ///     1 = Linear: in_dim (u32), out_dim (u32), weight, bias
    ///     2 = ReLU
    ///     3 = SiLU
    ///     4 = LayerNorm: dim (u32), eps (f32), gamma ([f32; dim]), beta ([f32; dim])
    ///     5 = ResBlock: dim (u32), hidden_dim (u32), eps (f32),
    ///                   ln_gamma ([f32; dim]), ln_beta ([f32; dim]),
    ///                   w1 ([f32; hid*dim]), b1 ([f32; hid]),
    ///                   w2 ([f32; dim*hid]), b2 ([f32; dim])
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let file = File::open(path.as_ref()).map_err(|e| format!("open failed: {e}"))?;
        let mut r = BufReader::new(file);

        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)
            .map_err(|e| format!("read magic failed: {e}"))?;
        if &magic != b"GBNN" {
            return Err("invalid magic header".to_string());
        }
        let ver = read_u32(&mut r)?;
        match ver {
            1 => {
                let num_layers = read_u32(&mut r)? as usize;
                let mut ops = Vec::with_capacity(num_layers * 2);
                for idx in 0..num_layers {
                    let lin = read_linear(&mut r)?;
                    ops.push(ModelOp::Linear(lin));
                    if idx + 1 < num_layers {
                        ops.push(ModelOp::ReLU);
                    }
                }
                Ok(Self { version: 1, ops })
            }
            2 => {
                let num_ops = read_u32(&mut r)? as usize;
                let mut ops = Vec::with_capacity(num_ops);
                for _ in 0..num_ops {
                    let op_type = read_u32(&mut r)?;
                    match op_type {
                        1 => ops.push(ModelOp::Linear(read_linear(&mut r)?)),
                        2 => ops.push(ModelOp::ReLU),
                        3 => ops.push(ModelOp::SiLU),
                        4 => ops.push(ModelOp::LayerNorm(read_layernorm(&mut r)?)),
                        5 => ops.push(ModelOp::ResBlock(read_resblock(&mut r)?)),
                        6 => ops.push(ModelOp::GruFuse(read_gru_fuse(&mut r)?)),
                        other => return Err(format!("unsupported gbnn v2 op_type {other}")),
                    }
                }
                Ok(Self { version: 2, ops })
            }
            other => Err(format!("unsupported gbnn version {other}")),
        }
    }

    pub fn expected_input_dim(&self) -> Option<usize> {
        for op in &self.ops {
            match op {
                ModelOp::GruFuse(g) => return Some(g.static_dim + g.seq_len * g.step_dim),
                ModelOp::Linear(l) => return Some(l.in_dim),
                ModelOp::LayerNorm(ln) => return Some(ln.dim),
                ModelOp::ResBlock(rb) => return Some(rb.norm.dim),
                ModelOp::ReLU | ModelOp::SiLU => {}
            }
        }
        None
    }

    pub fn forward(&self, input: &[f32]) -> Vec<f32> {
        let mut cur = input.to_vec();
        let mut next = Vec::with_capacity(512);
        let mut s1 = Vec::new();
        let mut s2 = Vec::new();
        let mut s3 = Vec::new();
        for op in &self.ops {
            match op {
                ModelOp::Linear(layer) => {
                    next.resize(layer.out_dim, 0.0);
                    layer.forward(&cur, &mut next, false);
                    std::mem::swap(&mut cur, &mut next);
                }
                ModelOp::ReLU => {
                    for v in &mut cur {
                        if *v < 0.0 {
                            *v = 0.0;
                        }
                    }
                }
                ModelOp::SiLU => {
                    for v in &mut cur {
                        *v = silu(*v);
                    }
                }
                ModelOp::LayerNorm(ln) => {
                    next.resize(ln.dim, 0.0);
                    ln.forward(&cur, &mut next);
                    std::mem::swap(&mut cur, &mut next);
                }
                ModelOp::ResBlock(rb) => {
                    next.resize(rb.norm.dim, 0.0);
                    rb.forward_with_scratch(&cur, &mut next, &mut s1, &mut s2, &mut s3);
                    std::mem::swap(&mut cur, &mut next);
                }
                ModelOp::GruFuse(g) => {
                    next.resize(g.static_dim + g.hidden_dim, 0.0);
                    g.forward(&cur, &mut next);
                    std::mem::swap(&mut cur, &mut next);
                }
            }
        }
        cur
    }
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf).map_err(|e| format!("eof: {e}"))?;
    Ok(u32::from_le_bytes(buf))
}

fn read_f32<R: Read>(r: &mut R) -> Result<f32, String> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf).map_err(|e| format!("eof: {e}"))?;
    Ok(f32::from_le_bytes(buf))
}

fn read_f32_slice<R: Read>(r: &mut R, out: &mut [f32]) -> Result<(), String> {
    let mut raw = vec![0u8; out.len() * 4];
    r.read_exact(&mut raw).map_err(|e| format!("eof: {e}"))?;
    for (i, chunk) in raw.chunks_exact(4).enumerate() {
        out[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    Ok(())
}

fn read_linear<R: Read>(r: &mut R) -> Result<LinearLayer, String> {
    let in_dim = read_u32(r)? as usize;
    let out_dim = read_u32(r)? as usize;
    let mut weight = vec![0.0f32; in_dim * out_dim];
    let mut bias = vec![0.0f32; out_dim];
    read_f32_slice(r, &mut weight)?;
    read_f32_slice(r, &mut bias)?;
    Ok(LinearLayer {
        in_dim,
        out_dim,
        weight,
        bias,
    })
}

fn read_layernorm<R: Read>(r: &mut R) -> Result<LayerNormOp, String> {
    let dim = read_u32(r)? as usize;
    let eps = read_f32(r)?;
    let mut gamma = vec![0.0f32; dim];
    let mut beta = vec![0.0f32; dim];
    read_f32_slice(r, &mut gamma)?;
    read_f32_slice(r, &mut beta)?;
    Ok(LayerNormOp {
        dim,
        gamma,
        beta,
        eps,
    })
}

fn read_resblock<R: Read>(r: &mut R) -> Result<ResBlockOp, String> {
    let dim = read_u32(r)? as usize;
    let hidden_dim = read_u32(r)? as usize;
    let eps = read_f32(r)?;
    let mut gamma = vec![0.0f32; dim];
    let mut beta = vec![0.0f32; dim];
    read_f32_slice(r, &mut gamma)?;
    read_f32_slice(r, &mut beta)?;

    let mut w1 = vec![0.0f32; hidden_dim * dim];
    let mut b1 = vec![0.0f32; hidden_dim];
    read_f32_slice(r, &mut w1)?;
    read_f32_slice(r, &mut b1)?;

    let mut w2 = vec![0.0f32; dim * hidden_dim];
    let mut b2 = vec![0.0f32; dim];
    read_f32_slice(r, &mut w2)?;
    read_f32_slice(r, &mut b2)?;

    Ok(ResBlockOp {
        norm: LayerNormOp {
            dim,
            gamma,
            beta,
            eps,
        },
        fc1: LinearLayer {
            in_dim: dim,
            out_dim: hidden_dim,
            weight: w1,
            bias: b1,
        },
        fc2: LinearLayer {
            in_dim: hidden_dim,
            out_dim: dim,
            weight: w2,
            bias: b2,
        },
    })
}

fn read_gru_fuse<R: Read>(r: &mut R) -> Result<GruFuseOp, String> {
    let static_dim = read_u32(r)? as usize;
    let seq_len = read_u32(r)? as usize;
    let step_dim = read_u32(r)? as usize;
    let hidden_dim = read_u32(r)? as usize;

    let mut w_ih = vec![0.0f32; 3 * hidden_dim * step_dim];
    let mut b_ih = vec![0.0f32; 3 * hidden_dim];
    let mut w_hh = vec![0.0f32; 3 * hidden_dim * hidden_dim];
    let mut b_hh = vec![0.0f32; 3 * hidden_dim];

    read_f32_slice(r, &mut w_ih)?;
    read_f32_slice(r, &mut b_ih)?;
    read_f32_slice(r, &mut w_hh)?;
    read_f32_slice(r, &mut b_hh)?;

    Ok(GruFuseOp {
        static_dim,
        seq_len,
        step_dim,
        hidden_dim,
        w_ih,
        b_ih,
        w_hh,
        b_hh,
    })
}

/// Global optional neural models loaded at startup (and optionally swappable for arena evaluation).
#[derive(Debug, Clone, Default)]
pub struct NeuralModels {
    pub belief: Option<MlpModel>,
    pub value: Option<MlpModel>,
    pub policy: Option<MlpModel>,
}

static MODELS: OnceLock<RwLock<NeuralModels>> = OnceLock::new();
static OPPONENT_MODELS: OnceLock<RwLock<NeuralModels>> = OnceLock::new();

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelSlot {
    Primary,
    Opponent,
    Disabled,
}

fn models_lock() -> &'static RwLock<NeuralModels> {
    MODELS.get_or_init(|| RwLock::new(NeuralModels::default()))
}

fn opponent_models_lock() -> &'static RwLock<NeuralModels> {
    OPPONENT_MODELS.get_or_init(|| RwLock::new(NeuralModels::default()))
}

fn load_models_into(
    lock: &'static RwLock<NeuralModels>,
    belief_path: Option<&Path>,
    value_path: Option<&Path>,
    policy_path: Option<&Path>,
) -> NeuralModels {
    let belief = belief_path.and_then(|p| MlpModel::load(p).ok());
    let value = value_path.and_then(|p| MlpModel::load(p).ok());
    let policy = policy_path.and_then(|p| MlpModel::load(p).ok());
    let loaded = NeuralModels {
        belief,
        value,
        policy,
    };
    if let Ok(mut guard) = lock.write() {
        *guard = loaded.clone();
    }
    loaded
}

pub fn init_neural_models(
    belief_path: Option<&Path>,
    value_path: Option<&Path>,
    policy_path: Option<&Path>,
) -> NeuralModels {
    load_models_into(models_lock(), belief_path, value_path, policy_path)
}

pub fn init_opponent_neural_models(
    belief_path: Option<&Path>,
    value_path: Option<&Path>,
    policy_path: Option<&Path>,
) -> NeuralModels {
    load_models_into(opponent_models_lock(), belief_path, value_path, policy_path)
}

pub fn get_neural_models_summary() -> (bool, bool, bool) {
    if let Ok(guard) = models_lock().read() {
        (
            guard.belief.is_some(),
            guard.value.is_some(),
            guard.policy.is_some(),
        )
    } else {
        (false, false, false)
    }
}

// Thread-local slot selector to switch between Primary NN, Opponent NN, or Disabled (Pure Search)
// during in-process paired Arena evaluations.
std::thread_local! {
    static MODEL_SLOT_TLS: std::cell::Cell<ModelSlot> = const { std::cell::Cell::new(ModelSlot::Primary) };
}

pub fn set_thread_model_slot(slot: ModelSlot) {
    MODEL_SLOT_TLS.with(|c| c.set(slot));
}

#[inline]
pub fn get_thread_model_slot() -> ModelSlot {
    MODEL_SLOT_TLS.with(|c| c.get())
}

pub fn set_thread_nn_enabled(enabled: bool) {
    set_thread_model_slot(if enabled {
        ModelSlot::Primary
    } else {
        ModelSlot::Disabled
    });
}

#[inline]
pub fn is_thread_nn_enabled() -> bool {
    get_thread_model_slot() != ModelSlot::Disabled
}

#[inline]
fn active_models_lock() -> Option<&'static RwLock<NeuralModels>> {
    match get_thread_model_slot() {
        ModelSlot::Primary => Some(models_lock()),
        ModelSlot::Opponent => Some(opponent_models_lock()),
        ModelSlot::Disabled => None,
    }
}

#[inline]
pub fn is_value_net_active() -> bool {
    let Some(lock) = active_models_lock() else {
        return false;
    };
    lock.read().map(|g| g.value.is_some()).unwrap_or(false)
}

/// Predict 3x54 sigmoid probabilities of hidden card ownership from Belief Net.
/// Automatically supports both legacy 342-dim static BeliefNetV2 and new 1110-dim GRU BeliefNetSeqV2.
pub fn predict_belief_probs(features: &[f32]) -> Option<Vec<f32>> {
    let lock = active_models_lock()?;
    let guard = lock.read().ok()?;
    let model = guard.belief.as_ref()?;
    let expected = model.expected_input_dim()?;
    let slice = if expected == features.len() {
        features
    } else if expected == crate::features::BELIEF_STATIC_DIM
        && features.len() >= crate::features::BELIEF_STATIC_DIM
    {
        &features[..crate::features::BELIEF_STATIC_DIM]
    } else {
        return None;
    };
    let logits = model.forward(slice);
    Some(
        logits
            .into_iter()
            .map(|z| 1.0 / (1.0 + (-z.clamp(-12.0, 12.0)).exp()))
            .collect(),
    )
}

/// Predict state value in [-3.0, +3.0] from Value Net (tanh output * 3.0).
/// Automatically supports both legacy 324-dim ValueNetV2 and Phase 5 348-dim ValueNetV2.
pub fn predict_state_value(features: &[f32]) -> Option<f32> {
    let lock = active_models_lock()?;
    let guard = lock.read().ok()?;
    let model = guard.value.as_ref()?;
    let expected = model.expected_input_dim()?;
    let slice = if expected == features.len() {
        features
    } else if expected == crate::features::VALUE_BASE_DIM
        && features.len() >= crate::features::VALUE_BASE_DIM
    {
        &features[..crate::features::VALUE_BASE_DIM]
    } else {
        return None;
    };
    let out = model.forward(slice);
    out.first().map(|&v| v.tanh() * 3.0)
}

/// Predict scalar preference logit for a `(PlayerView, AIDecision)` candidate from Policy Net.
pub fn predict_policy_logit(features: &[f32]) -> Option<f32> {
    let lock = active_models_lock()?;
    let guard = lock.read().ok()?;
    let model = guard.policy.as_ref()?;
    let out = model.forward(features);
    out.first().copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_slot_tls_switching_works() {
        set_thread_model_slot(ModelSlot::Primary);
        assert_eq!(get_thread_model_slot(), ModelSlot::Primary);
        assert!(is_thread_nn_enabled());

        set_thread_model_slot(ModelSlot::Opponent);
        assert_eq!(get_thread_model_slot(), ModelSlot::Opponent);
        assert!(is_thread_nn_enabled());

        set_thread_nn_enabled(false);
        assert_eq!(get_thread_model_slot(), ModelSlot::Disabled);
        assert!(!is_thread_nn_enabled());
        assert!(!is_value_net_active());

        set_thread_nn_enabled(true);
        assert_eq!(get_thread_model_slot(), ModelSlot::Primary);
    }

    #[test]
    fn gru_fuse_op_handles_empty_and_padded_sequences() {
        let gru = GruFuseOp {
            static_dim: 2,
            seq_len: 3,
            step_dim: 2,
            hidden_dim: 1,
            // [3*1, 2]: r, z, n weights
            w_ih: vec![0.5, -0.2, 0.3, 0.4, -0.1, 0.6],
            b_ih: vec![0.1, -0.1, 0.2],
            // [3*1, 1]
            w_hh: vec![0.2, -0.3, 0.5],
            b_hh: vec![0.0, 0.05, -0.05],
        };

        // Case 1: empty sequence (all step[0] == 0.0) -> h = 0.0
        let inp_empty = vec![7.0, 9.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let mut out = vec![0.0f32; 3];
        gru.forward(&inp_empty, &mut out);
        assert_eq!(out[0], 7.0);
        assert_eq!(out[1], 9.0);
        assert_eq!(out[2], 0.0);

        // Case 2: 1 valid step followed by 2 padded steps
        let inp_one = vec![7.0, 9.0, 1.0, 0.5, 0.0, 99.0, 0.0, 99.0];
        gru.forward(&inp_one, &mut out);
        let r = sigmoid(0.5 * 1.0 - 0.2 * 0.5 + 0.1 + 0.0);
        let z = sigmoid(0.3 * 1.0 + 0.4 * 0.5 - 0.1 + 0.05);
        let n = (-0.1 * 1.0 + 0.6 * 0.5 + 0.2 + r * (-0.05)).tanh();
        let expected_h = (1.0 - z) * n;
        assert!((out[2] - expected_h).abs() < 1e-6);
    }
}
