"""
Core implementations for Weight-Space Geometry, Representation Repulsion,
and Renormalization Group (RG) Spectral Pruning.

Covers three experimental suites:
1. Gauge-Fixing in Weight Space (Balanced-Norm / Coulomb Gauge & Orbit-Orthogonal Projection)
2. Fermionic Pauli/Slater Log-Det Repulsion for Sparse Top-2 MoE & Multi-Head Attention
3. Renormalization Group (RG) Spectral Relevance Pruning
"""

from __future__ import annotations

import gzip
import math
import os
import pickle
import random
import struct
import tarfile
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


# =============================================================================
# Reproducibility & Data Loaders (Zero external dataset-library dependencies)
# =============================================================================

DATA_ROOT = Path(__file__).resolve().parents[1] / "experiments" / "structure" / "data"


def set_seed(seed: int) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch CUDA (with TF32/cuDNN speed)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def _download_if_missing(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dest)
    return dest


def load_fashion_mnist(
    root: Path = DATA_ROOT,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Download and load Fashion-MNIST as normalized float32 tensors (N, 784) & int64 labels."""
    base = "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/"
    files = {
        "train_img": "train-images-idx3-ubyte.gz",
        "train_lbl": "train-labels-idx1-ubyte.gz",
        "test_img": "t10k-images-idx3-ubyte.gz",
        "test_lbl": "t10k-labels-idx1-ubyte.gz",
    }
    fdir = root / "fashion_mnist"
    paths = {k: _download_if_missing(base + v, fdir / v) for k, v in files.items()}

    def _read_idx_images(p: Path) -> np.ndarray:
        with gzip.open(p, "rb") as f:
            magic, n, r, c = struct.unpack(">IIII", f.read(16))
            assert magic == 2051
            data = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, r * c)
        return data.astype(np.float32) / 255.0

    def _read_idx_labels(p: Path) -> np.ndarray:
        with gzip.open(p, "rb") as f:
            magic, n = struct.unpack(">II", f.read(8))
            assert magic == 2049
            data = np.frombuffer(f.read(), dtype=np.uint8)
        return data.astype(np.int64)

    x_train = _read_idx_images(paths["train_img"])
    y_train = _read_idx_labels(paths["train_lbl"])
    x_test = _read_idx_images(paths["test_img"])
    y_test = _read_idx_labels(paths["test_lbl"])

    mean = x_train.mean()
    std = x_train.std()
    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std

    xt = torch.from_numpy(x_train)
    yt = torch.from_numpy(y_train)
    xv = torch.from_numpy(x_test)
    yv = torch.from_numpy(y_test)
    if device is not None:
        xt, yt, xv, yv = xt.to(device), yt.to(device), xv.to(device), yv.to(device)
    return xt, yt, xv, yv


def load_cifar10(
    root: Path = DATA_ROOT,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Download and load CIFAR-10 as normalized float32 tensors (N, 3, 32, 32) & int64 labels."""
    cdir = root / "cifar10"
    tar_path = _download_if_missing(
        "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
        cdir / "cifar-10-python.tar.gz",
    )
    extracted = cdir / "cifar-10-batches-py"
    if not extracted.exists():
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(cdir)

    xs, ys = [], []
    for i in range(1, 6):
        with open(extracted / f"data_batch_{i}", "rb") as f:
            d = pickle.load(f, encoding="bytes")
            xs.append(d[b"data"])
            ys.extend(d[b"labels"])
    x_train = np.concatenate(xs, axis=0).reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    y_train = np.array(ys, dtype=np.int64)

    with open(extracted / "test_batch", "rb") as f:
        d = pickle.load(f, encoding="bytes")
        x_test = d[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
        y_test = np.array(d[b"labels"], dtype=np.int64)

    mean = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32).reshape(1, 3, 1, 1)
    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std

    xt = torch.from_numpy(x_train)
    yt = torch.from_numpy(y_train)
    xv = torch.from_numpy(x_test)
    yv = torch.from_numpy(y_test)
    if device is not None:
        xt, yt, xv, yv = xt.to(device), yt.to(device), xv.to(device), yv.to(device)
    return xt, yt, xv, yv


def gpu_cifar_augment(x: torch.Tensor, gen: Optional[torch.Generator] = None) -> torch.Tensor:
    """Fast deterministic GPU-native CIFAR-10 random crop (pad=4) + horizontal flip."""
    b, c, h, w = x.shape
    # Random horizontal flip
    flip = torch.rand(b, device=x.device, generator=gen) < 0.5
    x = torch.where(flip.view(b, 1, 1, 1), x.flip(-1), x)
    # Random crop with reflect/zero padding=4
    x_pad = F.pad(x, (4, 4, 4, 4), mode="reflect")
    dy = torch.randint(0, 9, (b,), device=x.device, generator=gen)
    dx = torch.randint(0, 9, (b,), device=x.device, generator=gen)
    # Vectorized gather
    ys = dy.view(b, 1, 1) + torch.arange(h, device=x.device).view(1, h, 1)
    xs = dx.view(b, 1, 1) + torch.arange(w, device=x.device).view(1, 1, w)
    batch_idx = torch.arange(b, device=x.device).view(b, 1, 1)
    # x_pad: (B, C, H+8, W+8) -> permute to (B, H+8, W+8, C) for fast advanced indexing
    xp = x_pad.permute(0, 2, 3, 1)
    out = xp[batch_idx, ys, xs].permute(0, 3, 1, 2).contiguous()
    return out


def load_tinyshakespeare(
    root: Path = DATA_ROOT,
    val_fraction: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor, int, Dict[str, int]]:
    """Download and encode TinyShakespeare character-level corpus."""
    tdir = root / "tinyshakespeare"
    path = _download_if_missing(
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        tdir / "input.txt",
    )
    text = path.read_text(encoding="utf-8")
    chars = sorted(list(set(text)))
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
    n = int((1.0 - val_fraction) * len(data))
    return data[:n], data[n:], len(chars), stoi


# =============================================================================
# SUITE 1: Gauge-Fixing in Weight Space (Scale Symmetry & Balanced-Norm Gauge)
# =============================================================================

class ReLUMLP(nn.Module):
    """Multi-layer positive-homogeneous ReLU MLP with exact continuous scale symmetries."""

    def __init__(self, in_dim: int = 784, hidden_dims: Sequence[int] = (256, 256, 256), out_dim: int = 10):
        super().__init__()
        dims = [in_dim] + list(hidden_dims) + [out_dim]
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() > 2:
            x = x.flatten(1)
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.relu(x)
        return x


class ConvNetCIFAR(nn.Module):
    """
    4-Conv + 2-FC ConvNet for CIFAR-10 supporting two architectural modes:
    - use_layernorm=False: Pure ReLU positive-homogeneous pairs (exact cross-layer scale symmetry)
    - use_layernorm=True: LayerNorm (GroupNorm(1, C)) after each Conv/Linear (exact per-layer radial scale symmetry)
    """

    def __init__(self, widths: Sequence[int] = (64, 128, 128, 256), hidden_fc: int = 256, num_classes: int = 10, use_layernorm: bool = False):
        super().__init__()
        self.use_layernorm = use_layernorm
        c1, c2, c3, c4 = widths
        self.conv1 = nn.Conv2d(3, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, 3, padding=1)
        self.conv4 = nn.Conv2d(c3, c4, 3, padding=1)
        self.fc1 = nn.Linear(c4, hidden_fc)
        self.fc2 = nn.Linear(hidden_fc, num_classes)

        if use_layernorm:
            # GroupNorm(1, C) is exact Channel-wise LayerNorm over (C, H, W) -> scale invariant for (W, b) -> c*(W, b)!
            self.n1 = nn.GroupNorm(1, c1)
            self.n2 = nn.GroupNorm(1, c2)
            self.n3 = nn.GroupNorm(1, c3)
            self.n4 = nn.GroupNorm(1, c4)
            self.nf1 = nn.LayerNorm(hidden_fc)
        else:
            self.n1 = self.n2 = self.n3 = self.n4 = self.nf1 = nn.Identity()

    def weight_layers(self) -> List[nn.Module]:
        return [self.conv1, self.conv2, self.conv3, self.conv4, self.fc1, self.fc2]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.n1(self.conv1(x)))
        x = F.max_pool2d(F.relu(self.n2(self.conv2(x))), 2)  # 16x16
        x = F.max_pool2d(F.relu(self.n3(self.conv3(x))), 2)  # 8x8
        x = F.relu(self.n4(self.conv4(x)))
        x = x.mean(dim=(2, 3))  # Global Avg Pool (linear, commutes with positive scaling!)
        x = F.relu(self.nf1(self.fc1(x)))
        return self.fc2(x)


def _rescale_adam_state(
    optimizer: Optional[torch.optim.Optimizer],
    param: torch.Tensor,
    scale: torch.Tensor,
    covariant: bool,
) -> None:
    """
    If W -> s * W, then dL/d(s*W) = (1/s) * dL/dW.
    Covariant transport of Adam/Momentum state maps:
      exp_avg (or momentum_buffer) -> (1/s) * m
      exp_avg_sq -> (1/s^2) * v
    """
    if optimizer is None or not covariant:
        return
    state = optimizer.state.get(param)
    if not state:
        return
    inv_s = 1.0 / scale
    if "exp_avg" in state:
        state["exp_avg"].mul_(inv_s)
    if "exp_avg_sq" in state:
        state["exp_avg_sq"].mul_(inv_s * inv_s)
    if "momentum_buffer" in state:
        state["momentum_buffer"].mul_(inv_s)


@torch.no_grad()
def balanced_norm_gauge_fix_mlp(
    model: ReLUMLP,
    mode: str = "neuron",
    n_sweeps: int = 3,
    optimizer: Optional[torch.optim.Optimizer] = None,
    covariant_moments: bool = False,
    eps: float = 1e-8,
) -> None:
    """
    Exact function-preserving Balanced-Norm (Coulomb) gauge fixing for ReLUMLP.
    Preserves f_theta(x) identically up to floating-point precision.

    mode="layer":
        Rescales adjacent layers by positive scalars s_l so all layers share the
        exact same Frobenius norm G = (prod_l ||W_l||_F)^{1/K}.
    mode="neuron":
        Exact neuron-wise AM-GM Coulomb gauge minimizing sum_l (||W_l||_F^2 + ||b_l||_2^2)
        along the positive scale orbit of every hidden unit i:
            (W_l[i,:], b_l[i]) <- c_i * (W_l[i,:], b_l[i])
            W_{l+1}[:, i]      <- (1/c_i) * W_{l+1}[:, i]
        with c_i = sqrt(||W_{l+1}[:,i]||_2 / sqrt(||W_l[i,:]||_2^2 + b_l[i]^2)).
    """
    layers = list(model.layers)
    K = len(layers)
    if mode == "layer":
        norms = [torch.linalg.vector_norm(l.weight).clamp_min(eps) for l in layers]
        log_g = sum(torch.log(n) for n in norms) / K
        G = torch.exp(log_g)
        s_prev = torch.ones_like(G)
        for idx, l in enumerate(layers):
            if idx < K - 1:
                s_curr = s_prev * (G / norms[idx])
            else:
                s_curr = torch.ones_like(G)
            ratio = s_curr / s_prev
            l.weight.mul_(ratio)
            _rescale_adam_state(optimizer, l.weight, ratio, covariant_moments)
            if l.bias is not None and idx < K - 1:
                l.bias.mul_(s_curr)
                _rescale_adam_state(optimizer, l.bias, s_curr, covariant_moments)
            s_prev = s_curr
    elif mode in ("neuron", "neuron_rms"):
        use_rms = mode == "neuron_rms"
        for _ in range(n_sweeps):
            for idx in range(K - 1):
                l_in = layers[idx]
                l_out = layers[idx + 1]
                in_sq = l_in.weight.pow(2).sum(dim=1)
                in_deg = float(l_in.weight.shape[1])
                if l_in.bias is not None:
                    in_sq = in_sq + l_in.bias.pow(2)
                    in_deg += 1.0
                out_sq = l_out.weight.pow(2).sum(dim=0)
                out_deg = float(l_out.weight.shape[0])
                if use_rms:
                    in_norm = torch.sqrt((in_sq / in_deg).clamp_min(eps * eps))
                    out_norm = torch.sqrt((out_sq / out_deg).clamp_min(eps * eps))
                else:
                    in_norm = torch.sqrt(in_sq.clamp_min(eps * eps))
                    out_norm = torch.sqrt(out_sq.clamp_min(eps * eps))
                # Only balance active neurons (avoid extreme rescaling of dead zeros)
                c = torch.sqrt(out_norm / in_norm).clamp(0.1, 10.0)
                active = (in_sq > eps * eps) & (out_sq > eps * eps)
                c = torch.where(active, c, torch.ones_like(c))

                l_in.weight.mul_(c.unsqueeze(1))
                _rescale_adam_state(optimizer, l_in.weight, c.unsqueeze(1), covariant_moments)
                if l_in.bias is not None:
                    l_in.bias.mul_(c)
                    _rescale_adam_state(optimizer, l_in.bias, c, covariant_moments)
                inv_c = (1.0 / c).unsqueeze(0)
                l_out.weight.mul_(inv_c)
                _rescale_adam_state(optimizer, l_out.weight, inv_c, covariant_moments)
    else:
        raise ValueError(f"Unknown mode: {mode}")


@torch.no_grad()
def balanced_norm_gauge_fix_conv(
    model: ConvNetCIFAR,
    mode: str = "neuron",
    n_sweeps: int = 3,
    target_ln_norms: Optional[Dict[str, float]] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    covariant_moments: bool = False,
    eps: float = 1e-8,
) -> None:
    """
    Exact function-preserving gauge-fixing for ConvNetCIFAR.
    - When use_layernorm=False: exact positive scale rebalancing across consecutive Conv/Linear layers
      (note: ReLU, MaxPool2d, and GlobalAvgPool are ALL strictly positive-homogeneous!).
    - When use_layernorm=True: GroupNorm(1, C) / LayerNorm makes each pre-norm (W, b) individually
      scale-invariant under (W, b) -> c*(W, b) for any c > 0! Fixing ||(W, b)||_F to its initial norm
      (target_ln_norms) is an exact function-preserving Coulomb/sphere gauge fix.
    """
    layers = model.weight_layers()
    if model.use_layernorm:
        # Layers 0..4 are immediately followed by GroupNorm(1, C) or LayerNorm!
        for idx in range(len(layers) - 1):
            l = layers[idx]
            sq = l.weight.pow(2).sum()
            if l.bias is not None:
                sq = sq + l.bias.pow(2).sum()
            cur_norm = torch.sqrt(sq.clamp_min(eps * eps))
            tgt = target_ln_norms[f"l{idx}"] if target_ln_norms else 1.0
            c = (tgt / cur_norm).clamp(0.1, 10.0)
            l.weight.mul_(c)
            _rescale_adam_state(optimizer, l.weight, c, covariant_moments)
            if l.bias is not None:
                l.bias.mul_(c)
                _rescale_adam_state(optimizer, l.bias, c, covariant_moments)
        return

    # Pure ReLU + MaxPool + GAP: exact cross-layer positive-homogeneity!
    K = len(layers)
    if mode == "layer":
        norms = [torch.linalg.vector_norm(l.weight).clamp_min(eps) for l in layers]
        G = torch.exp(sum(torch.log(n) for n in norms) / K)
        s_prev = torch.ones_like(G)
        for idx, l in enumerate(layers):
            s_curr = s_prev * (G / norms[idx]) if idx < K - 1 else torch.ones_like(G)
            ratio = s_curr / s_prev
            l.weight.mul_(ratio)
            _rescale_adam_state(optimizer, l.weight, ratio, covariant_moments)
            if l.bias is not None and idx < K - 1:
                l.bias.mul_(s_curr)
                _rescale_adam_state(optimizer, l.bias, s_curr, covariant_moments)
            s_prev = s_curr
    elif mode in ("neuron", "neuron_rms"):
        use_rms = mode == "neuron_rms"
        for _ in range(n_sweeps):
            for idx in range(K - 1):
                l_in = layers[idx]
                l_out = layers[idx + 1]
                # Out-channel dimension is 0 for both Conv2d (C_out, C_in, k, k) and Linear (out, in)
                w_in_flat = l_in.weight.view(l_in.weight.shape[0], -1)
                in_sq = w_in_flat.pow(2).sum(dim=1)
                in_deg = float(w_in_flat.shape[1])
                if l_in.bias is not None:
                    in_sq = in_sq + l_in.bias.pow(2)
                    in_deg += 1.0
                # In-channel dimension is 1 for both Conv2d and Linear
                w_out_t = l_out.weight.transpose(0, 1).contiguous().view(l_out.weight.shape[1], -1)
                out_sq = w_out_t.pow(2).sum(dim=1)
                out_deg = float(w_out_t.shape[1])
                if use_rms:
                    in_norm = torch.sqrt((in_sq / in_deg).clamp_min(eps * eps))
                    out_norm = torch.sqrt((out_sq / out_deg).clamp_min(eps * eps))
                else:
                    in_norm = torch.sqrt(in_sq.clamp_min(eps * eps))
                    out_norm = torch.sqrt(out_sq.clamp_min(eps * eps))
                c = torch.sqrt(out_norm / in_norm).clamp(0.1, 10.0)
                active = (in_sq > eps * eps) & (out_sq > eps * eps)
                c = torch.where(active, c, torch.ones_like(c))

                view_in = [-1] + [1] * (l_in.weight.dim() - 1)
                view_out = [1, -1] + [1] * (l_out.weight.dim() - 2)
                c_in = c.view(*view_in)
                inv_c_out = (1.0 / c).view(*view_out)

                l_in.weight.mul_(c_in)
                _rescale_adam_state(optimizer, l_in.weight, c_in, covariant_moments)
                if l_in.bias is not None:
                    l_in.bias.mul_(c)
                    _rescale_adam_state(optimizer, l_in.bias, c, covariant_moments)
                l_out.weight.mul_(inv_c_out)
                _rescale_adam_state(optimizer, l_out.weight, inv_c_out, covariant_moments)
    else:
        raise ValueError(f"Unknown mode: {mode}")


@torch.no_grad()
def project_tensors_gauge_orthogonal(
    layers: Sequence[nn.Module],
    tensors_w: List[torch.Tensor],
    tensors_b: List[Optional[torch.Tensor]],
    use_layernorm: bool = False,
    n_passes: int = 2,
    eps: float = 1e-12,
) -> None:
    """
    In-place projection of gradient or update tensors (tensors_w, tensors_b) strictly
    orthogonal to the continuous scale-gauge tangent directions:
    - If use_layernorm=True: for each pre-LN layer l < K-1, the radial scale tangent is
      v_l = (W_l, b_l), so we subtract ((<g_W, W> + <g_b, b>) / (||W||^2 + ||b||^2)) * (W, b).
    - If use_layernorm=False (ReLU positive homogeneity): for each hidden unit/channel i
      between layer l and l+1, the scale-orbit tangent is
      v_{l,i} = (+W_l[i], +b_l[i], -W_{l+1}[:,i]).
      We iteratively project out <u, v_{l,i}> / ||v_{l,i}||^2 * v_{l,i}.
    """
    K = len(layers)
    if use_layernorm:
        for idx in range(K - 1):
            l = layers[idx]
            gw = tensors_w[idx]
            gb = tensors_b[idx]
            dot = (gw * l.weight).sum()
            norm_sq = l.weight.pow(2).sum()
            if gb is not None and l.bias is not None:
                dot = dot + (gb * l.bias).sum()
                norm_sq = norm_sq + l.bias.pow(2).sum()
            alpha = dot / norm_sq.clamp_min(eps)
            gw.add_(l.weight, alpha=-alpha)
            if gb is not None and l.bias is not None:
                gb.add_(l.bias, alpha=-alpha)
        return

    for _ in range(n_passes):
        for idx in range(K - 1):
            l_in = layers[idx]
            l_out = layers[idx + 1]
            gw_in = tensors_w[idx]
            gb_in = tensors_b[idx]
            gw_out = tensors_w[idx + 1]

            c_dim = l_in.weight.shape[0]
            w_in_f = l_in.weight.view(c_dim, -1)
            gw_in_f = gw_in.view(c_dim, -1)

            w_out_f = l_out.weight.transpose(0, 1).contiguous().view(c_dim, -1)
            gw_out_f = gw_out.transpose(0, 1).contiguous().view(c_dim, -1)

            dot = (gw_in_f * w_in_f).sum(dim=1) - (gw_out_f * w_out_f).sum(dim=1)
            norm_sq = w_in_f.pow(2).sum(dim=1) + w_out_f.pow(2).sum(dim=1)
            if gb_in is not None and l_in.bias is not None:
                dot = dot + gb_in * l_in.bias
                norm_sq = norm_sq + l_in.bias.pow(2)

            alpha = dot / norm_sq.clamp_min(eps)
            view_in = [-1] + [1] * (l_in.weight.dim() - 1)
            view_out = [1, -1] + [1] * (l_out.weight.dim() - 2)

            gw_in.addcmul_(l_in.weight, alpha.view(*view_in), value=-1.0)
            if gb_in is not None and l_in.bias is not None:
                gb_in.addcmul_(l_in.bias, alpha, value=-1.0)
            gw_out.addcmul_(l_out.weight, alpha.view(*view_out), value=1.0)


@torch.no_grad()
def compute_gauge_metrics(
    layers: Sequence[nn.Module],
    prev_weights: Optional[List[torch.Tensor]] = None,
    use_layernorm: bool = False,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """
    Measure weight-space gauge geometry diagnostics:
    - layer_norm_cv: coefficient of variation (std/mean) of layer Frobenius norms
    - layer_log_norm_var: variance of log ||W_l||_F across layers
    - neuron_imbalance: mean |log(||w_in|| / ||w_out||)| across all hidden units/channels
    - eff_step_var: variance of relative layer step sizes ||Delta W_l||_F / ||W_l||_F (if prev_weights given)
    - orbit_drift: fraction of update energy ||Delta theta||^2 lying along the flat gauge-orbit tangent
    """
    norms = [torch.linalg.vector_norm(l.weight).item() for l in layers]
    norms_arr = np.array(norms, dtype=np.float64)
    layer_norm_cv = float(norms_arr.std() / (norms_arr.mean() + eps))
    layer_log_norm_var = float(np.var(np.log(np.maximum(norms_arr, eps))))

    imbalances = []
    if not use_layernorm:
        for idx in range(len(layers) - 1):
            l_in, l_out = layers[idx], layers[idx + 1]
            c_dim = l_in.weight.shape[0]
            in_sq = l_in.weight.view(c_dim, -1).pow(2).sum(dim=1)
            if l_in.bias is not None:
                in_sq = in_sq + l_in.bias.pow(2)
            out_sq = l_out.weight.transpose(0, 1).contiguous().view(c_dim, -1).pow(2).sum(dim=1)
            mask = (in_sq > 1e-12) & (out_sq > 1e-12)
            if mask.any():
                imb = 0.5 * (torch.log(in_sq[mask]) - torch.log(out_sq[mask])).abs()
                imbalances.append(imb.mean().item())
    neuron_imbalance = float(np.mean(imbalances)) if imbalances else 0.0

    out = {
        "layer_norm_cv": layer_norm_cv,
        "layer_log_norm_var": layer_log_norm_var,
        "neuron_imbalance": neuron_imbalance,
        "total_weight_norm_sq": float(sum(n * n for n in norms)),
    }

    if prev_weights is not None:
        deltas = [l.weight.detach() - pw for l, pw in zip(layers, prev_weights)]
        rel_steps = [
            torch.linalg.vector_norm(d).item() / (torch.linalg.vector_norm(pw).item() + eps)
            for d, pw in zip(deltas, prev_weights)
        ]
        out["eff_step_var"] = float(np.var(rel_steps))
        out["eff_step_cv"] = float(np.std(rel_steps) / (np.mean(rel_steps) + eps))

        # Compute fraction of update energy lying in gauge-orbit tangent subspace
        deltas_proj = [d.clone() for d in deltas]
        bs_zero = [None for _ in layers]
        project_tensors_gauge_orthogonal(layers, deltas_proj, bs_zero, use_layernorm=use_layernorm, n_passes=3)
        total_e = sum(d.pow(2).sum().item() for d in deltas)
        ortho_e = sum(dp.pow(2).sum().item() for dp in deltas_proj)
        out["gauge_orbit_energy_frac"] = float(max(0.0, total_e - ortho_e) / (total_e + eps))

    return out


@torch.no_grad()
def align_mlp_permutations(model_ref: ReLUMLP, model_b: ReLUMLP) -> ReLUMLP:
    """
    Weight-matching permutation alignment (Ainsworth et al., Git Re-Basin) for ReLUMLP.
    Returns a functionally identical permuted copy of model_b aligned to model_ref.
    """
    import copy
    aligned = copy.deepcopy(model_b)
    K = len(aligned.layers)
    perms = [torch.arange(aligned.layers[i].out_features, device=aligned.layers[i].weight.device) for i in range(K - 1)]

    # Coordinate ascent over layer permutations
    for _ in range(10):
        changed = False
        for idx in range(K - 1):
            w_in_ref = model_ref.layers[idx].weight
            w_out_ref = model_ref.layers[idx + 1].weight
            w_in_b = aligned.layers[idx].weight
            w_out_b = aligned.layers[idx + 1].weight
            sim = w_in_ref @ w_in_b.T + w_out_ref.T @ w_out_b
            if model_ref.layers[idx].bias is not None and aligned.layers[idx].bias is not None:
                sim = sim + torch.outer(model_ref.layers[idx].bias, aligned.layers[idx].bias)
            _, col_ind = linear_sum_assignment(-sim.detach().cpu().numpy())
            p = torch.tensor(col_ind, dtype=torch.long, device=w_in_b.device)
            if not torch.equal(p, torch.arange(len(p), device=p.device)):
                changed = True
                aligned.layers[idx].weight.copy_(aligned.layers[idx].weight[p])
                if aligned.layers[idx].bias is not None:
                    aligned.layers[idx].bias.copy_(aligned.layers[idx].bias[p])
                aligned.layers[idx + 1].weight.copy_(aligned.layers[idx + 1].weight[:, p])
        if not changed:
            break
    return aligned


@torch.no_grad()
def evaluate_lmc_barrier(
    model_a: nn.Module,
    model_b: nn.Module,
    eval_fn: Callable[[nn.Module], Tuple[float, float]],
    n_points: int = 11,
) -> Dict[str, object]:
    """
    Evaluate Linear Mode Connectivity (LMC) along theta(alpha) = (1 - alpha)*theta_A + alpha*theta_B.
    Returns loss/acc curves and max loss barrier:
        Barrier = max_alpha [ L(theta(alpha)) - ((1-alpha)*L(theta_A) + alpha*L(theta_B)) ]
    """
    import copy
    interp = copy.deepcopy(model_a)
    sd_a = {k: v.detach().clone() for k, v in model_a.state_dict().items()}
    sd_b = {k: v.detach().clone() for k, v in model_b.state_dict().items()}

    alphas = np.linspace(0.0, 1.0, n_points).tolist()
    losses, accs = [], []
    for a in alphas:
        sd = {}
        for k in sd_a:
            if sd_a[k].is_floating_point():
                sd[k] = (1.0 - a) * sd_a[k] + a * sd_b[k]
            else:
                sd[k] = sd_a[k]
        interp.load_state_dict(sd)
        loss, acc = eval_fn(interp)
        losses.append(float(loss))
        accs.append(float(acc))

    loss_a, loss_b = losses[0], losses[-1]
    acc_a, acc_b = accs[0], accs[-1]
    loss_barriers = [losses[i] - ((1.0 - alphas[i]) * loss_a + alphas[i] * loss_b) for i in range(n_points)]
    acc_drops = [((1.0 - alphas[i]) * acc_a + alphas[i] * acc_b) - accs[i] for i in range(n_points)]
    return {
        "alphas": alphas,
        "losses": losses,
        "accs": accs,
        "max_loss_barrier": float(max(loss_barriers)),
        "midpoint_loss_barrier": float(loss_barriers[n_points // 2]),
        "max_acc_drop": float(max(acc_drops)),
        "midpoint_acc": float(accs[n_points // 2]),
    }


# =============================================================================
# SUITE 2: Fermionic Pauli/Slater Log-Det Repulsion for MoE & Attention
# =============================================================================

def slater_logdet_loss(
    vecs: torch.Tensor,
    eps: float = 1e-2,
) -> torch.Tensor:
    """
    Fermionic Slater / Pauli exclusion repulsion loss:
        L_fermi = -log det(H_hat^T H_hat + eps * I) + log det((1 + eps) * I)

    Args:
        vecs: Tensor of shape (..., M, D) where M is number of experts/heads and D is feature dim.
        eps: Diagonal ridge ensuring strict SPD (G + eps*I > 0).

    Returns:
        Scalar mean loss >= 0, achieving exact minimum 0 iff all M vectors are pairwise orthogonal!
    """
    with torch.amp.autocast(device_type=vecs.device.type, enabled=False):
        x = vecs.float()
        norms = x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        h_hat = x / norms  # (..., M, D)
        G = torch.matmul(h_hat, h_hat.transpose(-1, -2))  # (..., M, M)
        M = G.shape[-1]
        eye = torch.eye(M, device=G.device, dtype=G.dtype)
        G_reg = G + eps * eye
        # Exact logdet via Cholesky (fast, numerically stable, smooth gradient on SPD matrices)
        L = torch.linalg.cholesky(G_reg)
        logdet = 2.0 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1).clamp_min(1e-12)).sum(dim=-1)
        max_logdet = M * math.log(1.0 + eps)
        return (max_logdet - logdet).mean()


@torch.no_grad()
def effective_rank(mat: torch.Tensor, eps: float = 1e-12) -> float:
    """Roy & Vetterli (2007) effective rank: exp(H(sigma / sum(sigma)))."""
    s = torch.linalg.svdvals(mat.float())
    s = s[s > eps]
    if s.numel() == 0:
        return 0.0
    p = s / s.sum()
    ent = -(p * torch.log(p)).sum().item()
    return float(math.exp(ent))


@torch.no_grad()
def mean_offdiag_cosine(vecs: torch.Tensor) -> float:
    """Mean absolute pairwise off-diagonal cosine similarity for (..., M, D)."""
    x = vecs.float()
    h = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    G = torch.matmul(h, h.transpose(-1, -2))
    M = G.shape[-1]
    mask = ~torch.eye(M, dtype=torch.bool, device=G.device)
    return float(G[..., mask].abs().mean().item())


class FermionicMultiHeadAttention(nn.Module):
    """Causal or non-causal Multi-Head Attention with per-head Slater repulsion telemetry."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, causal: bool = True):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.causal = causal
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        return_head_outputs: bool = False,
        probe_tokens: int = 32,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, T, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=self.causal,
        )  # (B, H, T, Dh)
        # Concatenate and project
        merged = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        out = self.proj(merged)

        head_vecs = None
        if return_head_outputs:
            # Project each head individually through its slice of W_O on a probe subset of tokens
            # attn_out_bt: (B*T, H, Dh)
            flat = attn_out.transpose(1, 2).contiguous().view(B * T, self.n_heads, self.d_head)
            n_probe = min(probe_tokens, flat.shape[0])
            step = max(1, flat.shape[0] // n_probe)
            sub = flat[::step][:n_probe]  # (S, H, Dh)
            # proj.weight has shape (D, D) = (D, H * Dh) -> (D, H, Dh)
            w_o = self.proj.weight.view(D, self.n_heads, self.d_head)
            # head_vecs: (S, H, D) — each head's actual additive contribution in R^D!
            head_vecs = torch.einsum("shd,ohd->sho", sub, w_o)

        return out, head_vecs


class SparseTop2MoE(nn.Module):
    """
    Sparse Top-2 Mixture-of-Experts FFN layer with:
    - Exact Switch-Transformer auxiliary load-balancing loss
    - Fermionic Slater Log-Det repulsion on L2-normalized expert outputs (probe tokens)
    - Optional Fermionic Router-Niche repulsion on expert token-assignment profiles
    - Full routing & representation diagnostics
    """

    def __init__(
        self,
        d_model: int,
        d_hidden: int,
        n_experts: int = 8,
        top_k: int = 2,
        router_jitter: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_hidden = d_hidden
        self.n_experts = n_experts
        self.top_k = top_k
        self.router_jitter = router_jitter
        self.router = nn.Linear(d_model, n_experts, bias=False)
        # Batched expert parameters for fast GPU execution: (E, D, H) and (E, H, D)
        self.w1 = nn.Parameter(torch.empty(n_experts, d_model, d_hidden))
        self.b1 = nn.Parameter(torch.zeros(n_experts, d_hidden))
        self.w2 = nn.Parameter(torch.empty(n_experts, d_hidden, d_model))
        self.b2 = nn.Parameter(torch.zeros(n_experts, d_model))
        self._init_params()

    def _init_params(self) -> None:
        for e in range(self.n_experts):
            nn.init.kaiming_uniform_(self.w1[e], a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.w2[e], a=math.sqrt(5))
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)

    def _eval_all_experts(self, x_sub: torch.Tensor) -> torch.Tensor:
        """Evaluate ALL E experts on a small probe tensor (S, D) -> (S, E, D)."""
        h = torch.einsum("sd,edh->seh", x_sub, self.w1) + self.b1.unsqueeze(0)
        h = F.gelu(h)
        y = torch.einsum("seh,ehd->sed", h, self.w2) + self.b2.unsqueeze(0)
        return y

    def forward(
        self,
        x: torch.Tensor,
        compute_fermi: bool = False,
        probe_tokens: int = 48,
        fermi_eps: float = 1e-2,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, T, D = x.shape
        x_flat = x.view(-1, D)  # (N, D)
        N = x_flat.shape[0]

        logits = self.router(x_flat)  # (N, E)
        if self.training and self.router_jitter > 0.0:
            logits = logits + self.router_jitter * torch.randn_like(logits)
        probs = F.softmax(logits, dim=-1)  # (N, E)

        topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)  # (N, k)
        # Normalize top-k gate weights and build exact sparse Top-k routing mask (zero CPU-GPU sync!)
        gates = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        sparse_gates = torch.zeros_like(probs)
        sparse_gates.scatter_(1, topk_idx, gates)

        # Exact masked Top-2 expert evaluation (identical outputs & gradients to index-gather dispatch:
        # unselected experts have exact 0 gate -> exact 0 task gradient, zero .nonzero() sync stalls!)
        h_all = F.gelu(torch.einsum("nd,edh->neh", x_flat, self.w1) + self.b1.unsqueeze(0))
        y_all = torch.einsum("neh,ehd->ned", h_all, self.w2) + self.b2.unsqueeze(0)
        out_flat = torch.einsum("ne,ned->nd", sparse_gates, y_all)

        # Exact Switch-Transformer auxiliary load-balancing loss (Fedus et al. 2022)
        expert_counts = torch.zeros(self.n_experts, device=x.device, dtype=torch.float32)
        expert_counts.scatter_add_(
            0,
            topk_idx.reshape(-1),
            torch.ones(topk_idx.numel(), device=x.device, dtype=torch.float32),
        )
        f_e = expert_counts / (N * self.top_k)
        P_e = probs.mean(dim=0)
        lb_loss = self.n_experts * torch.sum(f_e.detach() * P_e)

        aux: Dict[str, torch.Tensor] = {
            "lb_loss": lb_loss,
            "f_e": f_e.detach(),
            "P_e": P_e.detach(),
        }

        if compute_fermi:
            # Reuse y_all on evenly strided probe subset (already computed for all experts!)
            n_probe = min(probe_tokens, N)
            step = max(1, N // n_probe)
            exp_vecs = y_all[::step][:n_probe]  # (S, E, D)
            aux["fermi_expert_loss"] = slater_logdet_loss(exp_vecs, eps=fermi_eps)
            aux["expert_probe_vecs"] = exp_vecs.detach()

            # Router-niche Slater repulsion: column-wise token assignment profiles (E, S)
            p_sub = probs[::step][:n_probe].transpose(0, 1)  # (E, S)
            aux["fermi_router_loss"] = slater_logdet_loss(p_sub.unsqueeze(0), eps=fermi_eps)

        return out_flat.view(B, T, D), aux


class MoETransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_hidden: int, n_experts: int = 8, top_k: int = 2, dropout: float = 0.0, causal: bool = True):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = FermionicMultiHeadAttention(d_model, n_heads, dropout=dropout, causal=causal)
        self.ln2 = nn.LayerNorm(d_model)
        self.moe = SparseTop2MoE(d_model, d_hidden, n_experts=n_experts, top_k=top_k)

    def forward(
        self,
        x: torch.Tensor,
        compute_fermi_expert: bool = False,
        compute_fermi_attn: bool = False,
        probe_tokens: int = 48,
        fermi_eps: float = 1e-2,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        attn_out, head_vecs = self.attn(
            self.ln1(x),
            return_head_outputs=compute_fermi_attn,
            probe_tokens=probe_tokens,
        )
        x = x + attn_out
        moe_out, aux = self.moe(
            self.ln2(x),
            compute_fermi=compute_fermi_expert,
            probe_tokens=probe_tokens,
            fermi_eps=fermi_eps,
        )
        x = x + moe_out
        if compute_fermi_attn and head_vecs is not None:
            aux["fermi_attn_loss"] = slater_logdet_loss(head_vecs, eps=fermi_eps)
            aux["head_probe_vecs"] = head_vecs.detach()
        return x, aux


class MoETransformerLM(nn.Module):
    """4-layer causal Transformer Language Model with Sparse Top-2 MoE & Fermionic Repulsion hooks."""

    def __init__(
        self,
        vocab_size: int,
        block_size: int = 128,
        d_model: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        d_hidden: int = 128,
        n_experts: int = 8,
        top_k: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.block_size = block_size
        self.n_experts = n_experts
        self.n_heads = n_heads
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList([
            MoETransformerBlock(d_model, n_heads, d_hidden, n_experts=n_experts, top_k=top_k, dropout=dropout, causal=True)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(
        self,
        idx: torch.Tensor,
        compute_fermi_expert: bool = False,
        compute_fermi_attn: bool = False,
        probe_tokens: int = 48,
        fermi_eps: float = 1e-2,
    ) -> Tuple[torch.Tensor, List[Dict[str, torch.Tensor]]]:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos).unsqueeze(0)
        aux_list = []
        for blk in self.blocks:
            x, aux = blk(
                x,
                compute_fermi_expert=compute_fermi_expert,
                compute_fermi_attn=compute_fermi_attn,
                probe_tokens=probe_tokens,
                fermi_eps=fermi_eps,
            )
            aux_list.append(aux)
        logits = self.head(self.ln_f(x))
        return logits, aux_list


# =============================================================================
# SUITE 3: Renormalization Group (RG) Spectral Relevance Pruning
# =============================================================================

def get_prunable_layers(model: nn.Module) -> List[Tuple[str, nn.Module]]:
    """Return all Linear and Conv2d layers in order."""
    out = []
    for name, m in model.named_modules():
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            out.append((name, m))
    return out


def compute_magnitude_scores(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Static Magnitude Pruning baseline: |W_ij|."""
    scores = {}
    for name, m in get_prunable_layers(model):
        scores[name] = m.weight.detach().abs().clone()
    return scores


def compute_taylor_scores(
    model: nn.Module,
    x_cal: torch.Tensor,
    y_cal: torch.Tensor,
    criterion: nn.Module,
    batch_size: int = 32,
    mode: str = "molchanov",
) -> Dict[str, torch.Tensor]:
    """
    First-order Taylor / Gradient*Weight saliency:
    - mode="molchanov": E_b[ |W * g_b| ] (strong positive-definite Taylor baseline, Molchanov et al. 2019)
    - mode="signed_avg": |W * E_b[g_b]| (mean gradient * weight)
    """
    model.eval()
    prunable = get_prunable_layers(model)
    accum = {name: torch.zeros_like(m.weight) for name, m in prunable}
    n_batches = 0
    N = x_cal.shape[0]
    for start in range(0, N, batch_size):
        xb = x_cal[start : start + batch_size]
        yb = y_cal[start : start + batch_size]
        model.zero_grad(set_to_none=True)
        loss = criterion(model(xb), yb)
        loss.backward()
        for name, m in prunable:
            if m.weight.grad is None:
                continue
            if mode == "molchanov":
                accum[name].add_((m.weight.detach() * m.weight.grad.detach()).abs())
            elif mode == "signed_avg":
                accum[name].add_(m.weight.detach() * m.weight.grad.detach())
            else:
                raise ValueError(f"Unknown mode: {mode}")
        n_batches += 1

    model.zero_grad(set_to_none=True)
    scores = {}
    for name in accum:
        if mode == "signed_avg":
            scores[name] = (accum[name] / max(1, n_batches)).abs()
        else:
            scores[name] = accum[name] / max(1, n_batches)
    return scores


def _subsample_spatial_preserving_order(mat_bld: torch.Tensor, max_rows: int = 512) -> torch.Tensor:
    """
    Subsample (B, L, D) to <= max_rows while preserving batch/class order AND avoiding
    power-of-2 spatial stride aliasing (which would repeatedly hit padding borders x=0).
    """
    B, L, D = mat_bld.shape
    if B * L <= max_rows:
        return mat_bld.reshape(-1, D)
    k = max(1, max_rows // B)
    # Prime stride 131 is coprime to all power-of-2 H, W, L (8, 16, 32, 64, 256, 1024)
    pos = (torch.arange(k, device=mat_bld.device) * 131 + 17) % L
    return mat_bld[:, pos, :].reshape(-1, D)


def _extract_input_matrix(m: nn.Module, inp: torch.Tensor, max_rows: int = 512) -> torch.Tensor:
    """Flatten layer inputs into (N_eff, D_in) matching m.weight reshaped to (D_out, D_in)."""
    if isinstance(m, nn.Linear):
        mat = inp.reshape(-1, inp.shape[-1])
        if mat.shape[0] > max_rows:
            step = max(1, mat.shape[0] // max_rows)
            mat = mat[::step][:max_rows]
        return mat
    elif isinstance(m, nn.Conv2d):
        # Unfold spatial patches: (B, C_in*kH*kW, L) -> (B, L, D_in)
        patches = F.unfold(
            inp,
            kernel_size=m.kernel_size,
            dilation=m.dilation,
            padding=m.padding,
            stride=m.stride,
        ).transpose(1, 2)  # (B, L, D_in)
        return _subsample_spatial_preserving_order(patches, max_rows=max_rows)
    else:
        raise TypeError(type(m))


def _extract_grad_out_matrix(m: nn.Module, gout: torch.Tensor, max_rows: int = 512) -> torch.Tensor:
    """Flatten output gradients into (N_eff, D_out)."""
    if isinstance(m, nn.Linear):
        mat = gout.reshape(-1, gout.shape[-1])
        if mat.shape[0] > max_rows:
            step = max(1, mat.shape[0] // max_rows)
            mat = mat[::step][:max_rows]
        return mat
    elif isinstance(m, nn.Conv2d):
        # gout: (B, C_out, H, W) -> (B, H*W, C_out)
        B, C, H, W = gout.shape
        mat_bld = gout.permute(0, 2, 3, 1).reshape(B, H * W, C)
        return _subsample_spatial_preserving_order(mat_bld, max_rows=max_rows)
    else:
        raise TypeError(type(m))


def _coarse_grain_blocks(mat: torch.Tensor, group_size: int) -> torch.Tensor:
    """
    Wilsonian block-spin coarse-graining along the sample/spatial axis:
    averages contiguous blocks of size `group_size`, attenuating incoherent UV fluctuations
    as 1/sqrt(group_size) while preserving coherent IR macroscopic signal.
    """
    n = (mat.shape[0] // group_size) * group_size
    if n < group_size:
        return mat
    return mat[:n].view(-1, group_size, mat.shape[1]).mean(dim=1)


def compute_rg_spectral_scores(
    model: nn.Module,
    x_cal: torch.Tensor,
    y_cal: torch.Tensor,
    criterion: nn.Module,
    batch_size: int = 64,
    coarse_block: int = 8,
    gamma: float = 1.0,
    mode: str = "rg_flow",
    eps: float = 1e-10,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Dict[str, float]]]:
    """
    Renormalization Group (RG) Spectral Relevance Pruning.

    Measures how activation & backpropagated sensitivity subspaces scale under
    coarse-graining from UV (fine per-sample/patch scale) to IR (coarse class-ordered
    block-averaged macro-scale):
      1. Sort calibration samples by class label y_cal so block-averaging averages
         within semantic macroscopic states (equivalent to IR block-spin averaging
         over fine-grained nuisance variations within each phase/class!).
      2. For each layer l, compute SVD of UV input activations A_UV and IR coarse-grained
         activations A_IR, and similarly UV vs IR output sensitivities D_UV, D_IR.
      3. For each singular mode k of the UV covariance, compute the normalized RG
         survival ratio:
            r_k = (E_k^{IR} / sum_j E_j^{IR}) / (E_k^{UV} / sum_j E_j^{UV})
         Modes with r_k > 1 are RG-RELEVANT (coherent macroscopic operators);
         modes with r_k < 1 are RG-IRRELEVANT (decaying UV noise).
      4. Project RG-weighted mode energies back to parameter coordinates:
            s_in[j]  = sqrt( sum_k V[j,k]^2 * E_k^{IR} * r_k^gamma )
            s_out[i] = sqrt( sum_k U[i,k]^2 * E_out_k^{IR} * r_out_k^gamma )
         and score each weight as:
            - mode="rg_flow":     |W_ij| * s_out[i] * s_in[j]  (exact ReLU scale-gauge invariant!)
            - mode="rg_act":      |W_ij| * s_in[j]             (forward RG-weighted Wanda)
            - mode="uv_wanda":    |W_ij| * sqrt(E[a_j^2])      (ablation: pure UV Wanda, no RG)
            - mode="uv_bilinear": |W_ij| * sqrt(E[g_i^2]) * sqrt(E[a_j^2]) (ablation: pure UV bilinear)

    Returns:
        scores: Dict[layer_name, weight_importance_tensor]
        rg_diagnostics: Dict[layer_name, spectral RG summary stats]
    """
    model.eval()
    prunable = get_prunable_layers(model)
    name_to_mod = dict(prunable)

    # Sort calibration set by label y_cal so block coarse-graining averages within macroscopic classes
    order = torch.argsort(y_cal)
    x_ord = x_cal[order]
    y_ord = y_cal[order]

    # Collect per-layer UV activations and output gradients
    in_bufs: Dict[str, List[torch.Tensor]] = {n: [] for n, _ in prunable}
    gout_bufs: Dict[str, List[torch.Tensor]] = {n: [] for n, _ in prunable}
    hooks = []

    for name, m in prunable:
        def _make_fwd_hook(nm, mod):
            def _hook(_m, inputs, _out):
                with torch.no_grad():
                    in_bufs[nm].append(_extract_input_matrix(mod, inputs[0].detach(), max_rows=512).cpu())
            return _hook

        def _make_bwd_hook(nm, mod):
            def _hook(_m, _gin, gout):
                with torch.no_grad():
                    gout_bufs[nm].append(_extract_grad_out_matrix(mod, gout[0].detach(), max_rows=512).cpu())
            return _hook

        hooks.append(m.register_forward_hook(_make_fwd_hook(name, m)))
        hooks.append(m.register_full_backward_hook(_make_bwd_hook(name, m)))

    N = x_ord.shape[0]
    for start in range(0, N, batch_size):
        xb = x_ord[start : start + batch_size]
        yb = y_ord[start : start + batch_size]
        model.zero_grad(set_to_none=True)
        loss = criterion(model(xb), yb)
        loss.backward()

    for h in hooks:
        h.remove()
    model.zero_grad(set_to_none=True)

    scores: Dict[str, torch.Tensor] = {}
    rg_diag: Dict[str, Dict[str, float]] = {}

    for name, m in prunable:
        device = m.weight.device
        A_uv = torch.cat(in_bufs[name], dim=0).to(device=device, dtype=torch.float32)
        G_uv = torch.cat(gout_bufs[name], dim=0).to(device=device, dtype=torch.float32)

        # Coarse-grain UV -> IR
        A_ir = _coarse_grain_blocks(A_uv, coarse_block)
        G_ir = _coarse_grain_blocks(G_uv, coarse_block)

        # Normalize sample counts so second moments are scale-consistent
        C_in_uv = (A_uv.T @ A_uv) / max(1, A_uv.shape[0])
        C_in_ir = (A_ir.T @ A_ir) / max(1, A_ir.shape[0])
        C_out_uv = (G_uv.T @ G_uv) / max(1, G_uv.shape[0])
        C_out_ir = (G_ir.T @ G_ir) / max(1, G_ir.shape[0])

        # Eigendecomposition of UV covariance -> project IR covariance into UV eigenbasis
        evals_in_uv, V_in = torch.linalg.eigh(C_in_uv)
        evals_in_uv = evals_in_uv.clamp_min(eps)
        E_in_ir = torch.diagonal(V_in.T @ C_in_ir @ V_in).clamp_min(eps)
        p_in_uv = evals_in_uv / evals_in_uv.sum()
        p_in_ir = E_in_ir / E_in_ir.sum()
        r_in = (p_in_ir / p_in_uv.clamp_min(eps)).clamp(0.05, 20.0)

        evals_out_uv, V_out = torch.linalg.eigh(C_out_uv)
        evals_out_uv = evals_out_uv.clamp_min(eps)
        E_out_ir = torch.diagonal(V_out.T @ C_out_ir @ V_out).clamp_min(eps)
        p_out_uv = evals_out_uv / evals_out_uv.sum()
        p_out_ir = E_out_ir / E_out_ir.sum()
        r_out = (p_out_ir / p_out_uv.clamp_min(eps)).clamp(0.05, 20.0)

        # RG-weighted coordinate sensitivities
        if mode == "rg_flow":
            w_in_modes = E_in_ir * r_in.pow(gamma)
            w_out_modes = E_out_ir * r_out.pow(gamma)
            s_in = torch.sqrt((V_in.pow(2) @ w_in_modes).clamp_min(eps))
            s_out = torch.sqrt((V_out.pow(2) @ w_out_modes).clamp_min(eps))
            W_flat = m.weight.detach().abs().view(m.weight.shape[0], -1)
            sc = (W_flat * s_out.unsqueeze(1) * s_in.unsqueeze(0)).view_as(m.weight)
        elif mode == "rg_act":
            w_in_modes = E_in_ir * r_in.pow(gamma)
            s_in = torch.sqrt((V_in.pow(2) @ w_in_modes).clamp_min(eps))
            W_flat = m.weight.detach().abs().view(m.weight.shape[0], -1)
            sc = (W_flat * s_in.unsqueeze(0)).view_as(m.weight)
        elif mode == "uv_wanda":
            s_in = torch.sqrt(torch.diagonal(C_in_uv).clamp_min(eps))
            W_flat = m.weight.detach().abs().view(m.weight.shape[0], -1)
            sc = (W_flat * s_in.unsqueeze(0)).view_as(m.weight)
        elif mode == "uv_bilinear":
            s_in = torch.sqrt(torch.diagonal(C_in_uv).clamp_min(eps))
            s_out = torch.sqrt(torch.diagonal(C_out_uv).clamp_min(eps))
            W_flat = m.weight.detach().abs().view(m.weight.shape[0], -1)
            sc = (W_flat * s_out.unsqueeze(1) * s_in.unsqueeze(0)).view_as(m.weight)
        elif mode == "rg_hybrid":
            # RG-spectral weighted Taylor-Wanda: blends exact UV activation-gradient energy with
            # RG relevant-mode survival factor (1 + r_k^gamma)/2 so neither strong UV pathways nor
            # macro IR modes are blindly zeroed.
            w_in_modes = evals_in_uv * (0.5 * (1.0 + r_in.pow(gamma)))
            w_out_modes = evals_out_uv * (0.5 * (1.0 + r_out.pow(gamma)))
            s_in = torch.sqrt((V_in.pow(2) @ w_in_modes).clamp_min(eps))
            s_out = torch.sqrt((V_out.pow(2) @ w_out_modes).clamp_min(eps))
            W_flat = m.weight.detach().abs().view(m.weight.shape[0], -1)
            sc = (W_flat * s_out.unsqueeze(1) * s_in.unsqueeze(0)).view_as(m.weight)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        scores[name] = sc.detach()
        rg_diag[name] = {
            "in_relevant_frac": float((r_in > 1.0).float().mean().item()),
            "out_relevant_frac": float((r_out > 1.0).float().mean().item()),
            "in_ir_to_uv_energy_ratio": float((E_in_ir.sum() / evals_in_uv.sum()).item()),
            "out_ir_to_uv_energy_ratio": float((E_out_ir.sum() / evals_out_uv.sum()).item()),
            "in_erank_uv": effective_rank(A_uv),
            "in_erank_ir": effective_rank(A_ir),
        }

    return scores, rg_diag


@torch.no_grad()
def build_pruning_masks(
    model: nn.Module,
    scores: Dict[str, torch.Tensor],
    sparsity: float,
    global_pruning: bool = True,
) -> Dict[str, torch.Tensor]:
    """Create binary float masks keeping (1 - sparsity) fraction of weights."""
    prunable = get_prunable_layers(model)
    masks: Dict[str, torch.Tensor] = {}
    if sparsity <= 0.0:
        for name, m in prunable:
            masks[name] = torch.ones_like(m.weight)
        return masks

    if global_pruning:
        all_scores = torch.cat([scores[n].reshape(-1) for n, _ in prunable])
        k = int(round(sparsity * all_scores.numel()))
        if k <= 0:
            thresh = -1.0
        elif k >= all_scores.numel():
            thresh = float("inf")
        else:
            thresh = torch.kthvalue(all_scores, k).values.item()
        for name, _ in prunable:
            masks[name] = (scores[name] > thresh).to(scores[name].dtype)
    else:
        for name, _ in prunable:
            sc = scores[name].reshape(-1)
            k = int(round(sparsity * sc.numel()))
            if k <= 0:
                masks[name] = torch.ones_like(scores[name])
            elif k >= sc.numel():
                masks[name] = torch.zeros_like(scores[name])
            else:
                thresh = torch.kthvalue(sc, k).values.item()
                masks[name] = (scores[name] > thresh).to(scores[name].dtype)
    return masks


@torch.no_grad()
def apply_masks_(model: nn.Module, masks: Dict[str, torch.Tensor]) -> float:
    """Multiply prunable weights in-place by binary masks and return exact achieved sparsity."""
    total, zeros = 0, 0
    for name, m in get_prunable_layers(model):
        mask = masks[name]
        m.weight.mul_(mask)
        total += mask.numel()
        zeros += int((mask == 0).sum().item())
    return float(zeros / max(1, total))
