"""GBA support for STAEformer and the anti-zigzag training.

The STAEformer folder is the official code with three local edits: memory-efficient attention in
model/STAEformer.py, a GBA2021 block in model/STAEformer.yaml, and a fixed seed ("seed" in each block of
model/STAEformer.yaml, applied by model/train.py instead of its random seed). Everything
else is applied at run time, from outside:

  1. GBA settings      a STAEformer config block for GBA (2352 sensors); the official yaml has none
  2. Data              on-demand windows read from data/GBA<year>/data.npz + index.npz
                       (made by gba/prepare_gba.py). STAEformer's own loader copies every window into
                       memory (~47 GB for GBA); this cuts each batch from one (T, N, 3) array instead.
                       Same windows, same scaler (fitted on the training inputs exactly as the official loader).
  3. Masked loss       zero targets (missing or misread readings) are skipped in training: MaskedMAELoss,
                       the loss STAEformer uses for METRLA / PEMSBAY (instead of the plain Huber of PEMS0x)
  4. Masked stability  revision / reversal share / zig-zag / FFI skip targets whose truth is 0, like MAE does.
                       MAE / RMSE / MAPE are the official functions, unchanged (they already skip zeros).
  5. Attention memory  NOT done here any more: STAEformer/model/STAEformer.py itself now computes attention with
                       torch's scaled_dot_product_attention (the official full-score code is kept there as a
                       comment). check_attention() verifies that model file against the official full-score
                       formula and fails on an unedited official clone (which would need ~17 GB per layer).
  6. Checkpointing     optional (setup(checkpoint=True)), only if training does not fit in GPU memory: even
                       with 5, a batch of 8 keeps ~11.6 GB of activations for the backward pass. Each
                       SelfAttentionLayer is recomputed during backward instead of storing its activations
                       (measured at batch 8: 11.6 GB kept -> ~1 GB + ~1.8 GB for the layer being recomputed;
                       one extra forward pass, typically ~30% slower). Same maths and same dropout masks (the random state is
                       restored for the recomputation), so the training recipe is unchanged; checked by
                       check_checkpointing().
  7. Mixed precision   optional (train_baseline(amp=True)), off by default: the six attention blocks train in
                       float16, everything else stays float32. Faster on GPUs; results are no longer
                       bit-identical to float32, so use one setting for a whole run. See set_amp().
  Evaluation           predictions are written into one preallocated array and the truths are cut per sensor
                       block from the series, so the final val/test evaluation needs ~2.4 GB of RAM per split
                       on top of the data instead of ~7 GB.

Use (Kaggle notebook or locally), from the AntiZigzag-STAEformer repository with the official STAEformer cloned
into STAEformer/ at fc49d39 AND staeformer_edits.patch applied (README; without the patch the memory-efficient
attention and the yaml seed / GBA2021 block are missing, and check_attention() fails):

    import sys; sys.path.insert(0, "<repo>/gba")
    import gba_patch as gp
    gp.setup(data_dir="<repo>/data/GBA2021")   # on Kaggle: the attached dataset folder
                                               # defaults: <repo>/STAEformer and <repo>/anti_zigzag

    # (a) baseline STAEformer on GBA, official recipe, masked loss  ->  <out_dir>/<run>/best_state.pt
    #     Resumable and crash-safe: last_state.pt (everything, saved every epoch and every 20 min inside an
    #     epoch) + last_state.pt.prev. Call again with the same out_dir and seed in a new session to continue
    #     exactly where it stopped. time_limit_h stops cleanly (returns None) before the session would run out.
    res = gp.train_baseline(out_dir="/kaggle/working/runs", time_limit_h=11)   # seed from the yaml (42)

    # (b) anti-zigzag fine-tuning from that checkpoint, the unchanged release script.
    #     Use ABSOLUTE paths: tz.main() changes the working directory to anti_zigzag/.
    import train_anti_zigzag as tz
    gp.install(tz)
    tz.SEED, tz.LAMBDA = 42, 0.3
    tz.CKPT = "/kaggle/working/runs/GBA2021-baseline-seed42/best_state.pt"
    tz.OUT_DIR = "/kaggle/working/runs"
    tz.main()

    gp.benchmark(steps=20)   # time 20 training steps before committing to full runs
"""
import copy
import json
import os
import random
import sys
import time
import types

import numpy as np
import torch

STEPS_PER_DAY = 288
IN_STEPS = OUT_STEPS = 12

# ------------------------------------------------------------------ 1. GBA settings
# Model: identical to STAEformer's PEMS08 block except num_nodes.
# Training: PEMS08 recipe (batch 16; on Kaggle T4 x2 8 per GPU) except milestones: [4, 8, 11] is the official
# PEMS08 schedule [25, 45, 65] kept in parameter updates (669 updates/epoch on PEMS08, 3,942 on GBA at batch 16
# -> LR drops after 16,725 / 30,105 / 43,485 updates = GBA epochs 4.2 / 7.6 / 11.0). Not tuned.
# max_epochs 50 ~ the official 300 PEMS08 epochs in updates (200,700 / 3,942 = 50.9); early_stop 10 is more
# patient than the official 30 PEMS08 epochs in updates (20,070 / 3,942 = 5.1), so the baseline is not cut short.
# KEEP IN STEP with the GBA2021 block of STAEformer/model/STAEformer.yaml: that block is used when present
# (local runs); on Kaggle the official repository is cloned without it, so this dict is used instead.
GBA_CFG = {
    "num_nodes": 2352, "in_steps": IN_STEPS, "out_steps": OUT_STEPS,
    "train_size": 0.6, "val_size": 0.2,
    "time_of_day": True, "day_of_week": True,
    "lr": 0.001, "weight_decay": 0.0015, "milestones": [4, 8, 11], "lr_decay_rate": 0.1,
    "batch_size": 16, "seed": 42, "max_epochs": 50, "early_stop": 10, "use_cl": False, "cl_step_size": 2500,
    "model_args": {
        "num_nodes": 2352, "in_steps": IN_STEPS, "out_steps": OUT_STEPS, "steps_per_day": STEPS_PER_DAY,
        "input_dim": 3, "output_dim": 1, "input_embedding_dim": 24, "tod_embedding_dim": 24,
        "dow_embedding_dim": 24, "spatial_embedding_dim": 0, "adaptive_embedding_dim": 80,
        "feed_forward_dim": 256, "num_heads": 4, "num_layers": 3, "dropout": 0.1,
    },
}

_S = types.SimpleNamespace(repo=None, data_dir=None, name=None, data=None)


def get_cfg():
    """The dataset's block from <STAEformer>/model/STAEformer.yaml if it has one (e.g. GBA2021 added locally),
    otherwise GBA_CFG above (e.g. on Kaggle, where the official repository is cloned without it)."""
    import yaml
    path = os.path.join(_S.repo, "model", "STAEformer.yaml")
    blocks = yaml.safe_load(open(path)) if os.path.exists(path) else {}
    if _S.name in blocks:
        cfg = blocks[_S.name]
        if cfg != GBA_CFG:
            print(f"[gba_patch] WARNING: {path} [{_S.name}] differs from gba_patch.GBA_CFG (used on Kaggle): "
                  + ", ".join(k for k in sorted(set(cfg) | set(GBA_CFG)) if cfg.get(k) != GBA_CFG.get(k)), flush=True)
        return copy.deepcopy(cfg), f"{path} [{_S.name}]"
    return copy.deepcopy(GBA_CFG), "gba_patch.GBA_CFG"

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))        # AntiZigzag-STAEformer/


def setup(data_dir, stae_repo=os.path.join(_REPO, "STAEformer"), name=None, checkpoint=False,
          az_dir=os.path.join(_REPO, "anti_zigzag")):
    """Point at the STAEformer folder (lib/, model/; its STAEformer.py with memory-efficient attention), the
    prepared GBA folder and the anti-zigzag release folder (anti_zigzag.py, metrics.py, train_anti_zigzag.py).
    checkpoint=True: activation checkpointing (section 6), only if the batch does not fit in GPU memory (e.g. batch 16 on one T4)."""
    if os.path.abspath(az_dir) not in sys.path:
        sys.path.insert(0, os.path.abspath(az_dir))
    _S.repo = os.path.abspath(stae_repo)
    _S.data_dir = os.path.abspath(data_dir)
    _S.name = (name or os.path.basename(os.path.normpath(data_dir))).upper()      # e.g. GBA2021
    try:
        import torchinfo  # noqa: F401   (imported by the official model file, not used here)
    except ImportError:
        sys.modules["torchinfo"] = types.SimpleNamespace(summary=None)
    if _S.repo not in sys.path:
        sys.path.insert(0, _S.repo)
    if checkpoint:
        install_checkpointing()
    print(f"[gba_patch] STAEformer code: {_S.repo}\n[gba_patch] data: {_S.data_dir} as {_S.name}", flush=True)


# ------------------------------------------------------------------ 2. data: on-demand windows
class _Windows:
    """Behaves like the window tensors the official loader builds (X: (S,12,N,3) scaled; Y: (S,12,N) raw),
    but each access cuts the windows from one shared array. Supports len(), [slice], [index tensor],
    y[..., 0], .to(device) and .cpu() (= full tensor, used only for the metrics)."""

    def __init__(self, src, starts, offset, device=None):
        self.src, self.starts, self.offset, self.device = src, starts, offset, device

    def __len__(self):
        return len(self.starts)

    def to(self, device):
        return _Windows(self.src, self.starts, self.offset, device)

    def __getitem__(self, key):
        if isinstance(key, tuple) and len(key) == 2 and key[0] is Ellipsis and key[1] == 0:
            return self                                   # y[..., 0]: Y windows already hold flow only
        s = self.starts[key.cpu() if torch.is_tensor(key) else key]
        steps = s.reshape(-1, 1) + self.offset + torch.arange(IN_STEPS)
        out = self.src[steps]
        if isinstance(key, int):
            out = out[0]
        return out.to(self.device, non_blocking=True) if self.device is not None else out

    def cpu(self):
        host = _Windows(self.src, self.starts, self.offset)          # cut on the CPU, no GPU round trip
        return torch.cat([host[i:i + 512] for i in range(0, len(self), 512)])

    @property
    def shape(self):
        return (len(self),) + tuple(self[0:1].shape[1:])


def load_data():
    """Windows and scaler for train / val / test (cached). Returns dict with X/Y per split and the scaler."""
    if _S.data is not None:
        return _S.data
    from lib.utils import StandardScaler
    t0 = time.time()
    data = np.load(os.path.join(_S.data_dir, "data.npz"))["data"].astype(np.float32, copy=False)  # (T, N, 3)
    idx = np.load(os.path.join(_S.data_dir, "index.npz"))
    T = data.shape[0]

    # scaler exactly as the official loader: mean/std over all training INPUT windows (overlapping, so each
    # time step counts as often as it appears in an input window)
    tr = idx["train"]
    w = np.zeros(T + 1, np.float64)
    np.add.at(w, tr[:, 0], 1); np.add.at(w, tr[:, 1], -1)
    w = np.cumsum(w)[:T]                                   # number of training input windows containing step t
    s1 = np.zeros(T); s2 = np.zeros(T)                     # per-step sum and sum of squares, in row blocks
    for a in range(0, T, 4096):
        f = data[a:a + 4096, :, 0].astype(np.float64)
        s1[a:a + 4096] = f.sum(1); s2[a:a + 4096] = (f * f).sum(1)
    tot = w.sum() * data.shape[1]
    mean = float(w @ s1 / tot)
    std = float(np.sqrt(max(w @ s2 / tot - mean ** 2, 0.0)))
    scaler = StandardScaler(mean=mean, std=std)

    y_src = torch.from_numpy(data[..., 0].copy())          # raw flow, targets
    data[..., 0] = (data[..., 0] - mean) / std
    x_src = torch.from_numpy(data)                         # scaled flow + tod + dow, inputs
    out = {"scaler": scaler, "T": T, "N": data.shape[1]}
    for k in ("train", "val", "test"):
        starts = torch.from_numpy(idx[k][:, 0].astype(np.int64))
        out["X_" + k] = _Windows(x_src, starts, 0)
        out["Y_" + k] = _Windows(y_src, starts, IN_STEPS)
    print(f"[gba_patch] data {tuple(data.shape)}, windows train/val/test "
          f"{len(out['X_train'])}/{len(out['X_val'])}/{len(out['X_test'])}, "
          f"scaler mean {mean:.3f} std {std:.3f} ({time.time() - t0:.0f}s)", flush=True)
    _S.data = out
    return out


def get_dataloaders(*_, **__):
    """Drop-in for lib.data_prepare.get_dataloaders_from_index_data, for scripts that read
    loader.dataset.tensors (train_anti_zigzag.py). The folder argument is ignored: setup() sets it."""
    d = load_data()
    mk = lambda k: types.SimpleNamespace(dataset=types.SimpleNamespace(tensors=(d["X_" + k], d["Y_" + k])))
    return mk("train"), mk("val"), mk("test"), d["scaler"]


# ------------------------------------------------------------------ 3. masked loss
def criterion():
    from lib.utils import MaskedMAELoss
    return MaskedMAELoss()


# ------------------------------------------------------------------ 4. masked metrics
def masked_all_metrics(y_true, y_pred, chunk=256):
    """Same keys as anti_zigzag metrics.all_metrics. y_true: numpy (S, H, N) or a Y _Windows (cut per block).
    Accuracy: the official STAEformer definitions (MAE, RMSE, MAPE over targets != 0, i.e. the masked mean
    sum(err * mask) / sum(mask)), summed chunk by chunk: the official functions build several full-size
    temporaries (~2.4 GB each on a GBA split). check_metrics() compares both on the same data.
    Stability: every forecast / revision / FFI sequence whose target truth is 0 is left out.
    Computed in sensor chunks to keep memory low on 2352 sensors."""
    from metrics import target_sequences, flip_flop_index
    H = y_pred.shape[1]
    cols = {"": slice(None), "@3": 2, "@6": 5, "@12": 11}
    acc = {c: np.zeros(4) for c in cols}                   # sum |e|, sum e^2, sum |e|/y, count (targets != 0)

    s = dict.fromkeys(["rev", "nrev", "rvs", "nrvs", "zz", "nzz", "ffi", "nffi"], 0.0)
    if isinstance(y_true, _Windows):                       # truths cut per sensor block from the series
        steps = (y_true.starts.reshape(-1, 1) + y_true.offset + torch.arange(OUT_STEPS))
        y_block = lambda a: y_true.src[:, a:a + chunk][steps].numpy()
    else:
        y_block = lambda a: y_true[:, :, a:a + chunk]
    for a in range(0, y_pred.shape[2], chunk):
        P = y_pred[:, :, a:a + chunk].astype(np.float64)
        Y = y_block(a)
        for c, h in cols.items():
            yy, pp = Y[:, h].astype(np.float64), P[:, h]
            ok = yy != 0
            e = np.abs(pp - yy)[ok]
            acc[c] += (e.sum(), (e ** 2).sum(), (e / yy[ok]).sum(), ok.sum())
        # mean |revision| over horizons, on windows H-1.. (as all_metrics); target of P[i,h] is Y[i,h]
        p, y = P[H - 1:], Y[H - 1:]
        d = np.abs(p[1:, :-1] - p[:-1, 1:]); ok = y[1:, :-1] != 0
        s["rev"] += d[ok].sum(); s["nrev"] += ok.sum()
        # reversal share and zig-zag of successive revisions of the same target (all windows)
        d = P[1:, :-1] - P[:-1, 1:]; ok = Y[1:, :-1] != 0
        d1, d2, ok = d[:-1, 1:], d[1:, :-1], ok[:-1, 1:]
        nz = (d1 != 0) & (d2 != 0) & ok
        s["rvs"] += ((d1 * d2) < 0)[nz].sum(); s["nrvs"] += nz.sum()
        zz = 0.5 * (np.abs(d1) + np.abs(d2) - np.abs(d1 + d2))
        s["zz"] += zz[ok].sum(); s["nzz"] += ok.sum()
        # FFI over the full forecast history of each target (n = H)
        f = flip_flop_index(target_sequences(P)); ok = target_sequences(Y)[:, 0] != 0
        s["ffi"] += f[ok].sum(); s["nffi"] += ok.sum()
    m = {}
    for c, (ae, se, ape, n) in acc.items():
        m.update({"MAE" + c: ae / n, "RMSE" + c: np.sqrt(se / n), "MAPE" + c: ape / n * 100})
    m.update({"revision": s["rev"] / s["nrev"], "reversal_share": s["rvs"] / s["nrvs"],
              "zigzag": s["zz"] / s["nzz"], f"FFI_n{H}": s["ffi"] / s["nffi"]})
    return {k: float(v) for k, v in m.items()}


def check_metrics(S=400, N=300, seed=0):
    """masked_all_metrics vs the official accuracy functions (and all_metrics' stability on zero-free data)."""
    from metrics import all_metrics
    rng = np.random.default_rng(seed)
    truth = rng.uniform(20, 400, (S + 12, N)); truth[rng.random(truth.shape) < 0.01] = 0
    Y = np.stack([truth[i:i + 12] for i in range(S)]).astype(np.float32)
    P = (Y + rng.normal(0, 15, Y.shape)).astype(np.float32)
    a, b = all_metrics(Y, P), masked_all_metrics(Y, P, chunk=64)
    keys = [k for k in a if k.startswith(("MAE", "RMSE", "MAPE"))]
    diff = max(abs(a[k] - b[k]) / abs(a[k]) for k in keys)
    print(f"[gba_patch] metrics check: max relative difference to official MAE/RMSE/MAPE = {diff:.1e}", flush=True)
    return diff


# ------------------------------------------------------------------ 5. attention check (the code is in STAEformer.py)
def _official_attention(layer, query, key, value):
    """The official STAEformer full-score attention (commented out in STAEformer.py), as a reference."""
    batch_size, tgt_length, src_length = query.shape[0], query.shape[-2], key.shape[-2]
    query, key, value = layer.FC_Q(query), layer.FC_K(key), layer.FC_V(value)
    query = torch.cat(torch.split(query, layer.head_dim, dim=-1), dim=0)
    key = torch.cat(torch.split(key, layer.head_dim, dim=-1), dim=0)
    value = torch.cat(torch.split(value, layer.head_dim, dim=-1), dim=0)
    attn_score = (query @ key.transpose(-1, -2)) / layer.head_dim ** 0.5
    if layer.mask:
        mask = torch.ones(tgt_length, src_length, dtype=torch.bool, device=query.device).tril()
        attn_score.masked_fill_(~mask, -torch.inf)
    out = torch.softmax(attn_score, dim=-1) @ value
    out = torch.cat(torch.split(out, batch_size, dim=0), dim=-1)
    return layer.out_proj(out)


def check_attention(n=50, dev="cpu"):
    """Check the model file's AttentionLayer: (1) it is the memory-efficient version (an unedited official
    clone builds full score matrices and runs out of GPU memory on GBA), (2) it equals the official
    full-score formula on random input. Returns max abs difference (inf if (1) fails)."""
    import inspect
    from model.STAEformer import AttentionLayer
    src = inspect.getsource(AttentionLayer.forward)
    if "scaled_dot_product_attention" not in src:
        print(f"[gba_patch] attention check: {inspect.getsourcefile(AttentionLayer)} uses the official full-score "
              "attention, not the memory-efficient one: run  git -C STAEformer apply ../staeformer_edits.patch",
              flush=True)
        return float("inf")
    torch.manual_seed(0)
    diff = 0.0
    for mask in (False, True):
        layer = AttentionLayer(152, 4, mask).to(dev).eval()
        x = torch.randn(2, 12, n, 152, device=dev)
        with torch.no_grad():
            for t in (x, x.transpose(1, 2)):               # temporal and spatial attention shapes
                diff = max(diff, (layer(t, t, t) - _official_attention(layer, t, t, t)).abs().max().item())
    print(f"[gba_patch] attention check: max |model file - official formula| = {diff:.2e}", flush=True)
    return diff


# ------------------------------------------------------------------ 6. activation checkpointing (optional)
def _checkpointed_forward(self, x, dim=-2):
    if self.training and torch.is_grad_enabled():
        from torch.utils.checkpoint import checkpoint
        return checkpoint(type(self)._orig_forward, self, x, dim, use_reentrant=False, preserve_rng_state=True)
    return type(self)._orig_forward(self, x, dim)


def install_checkpointing():
    from model.STAEformer import SelfAttentionLayer
    if getattr(SelfAttentionLayer, "_gba_ckpt", False):
        return
    SelfAttentionLayer._orig_forward = SelfAttentionLayer.forward
    SelfAttentionLayer.forward = _checkpointed_forward
    SelfAttentionLayer._gba_ckpt = True
    print("[gba_patch] activation checkpointing on (SelfAttentionLayer recomputed in backward)", flush=True)


def check_checkpointing(n=40, dev="cpu", seed=0):
    """One training step (dropout on) with and without checkpointing from the same weights and random state:
    returns the max abs difference of the loss and of all gradients (0 up to float rounding)."""
    from model.STAEformer import STAEformer, SelfAttentionLayer
    args = copy.deepcopy(GBA_CFG["model_args"]); args.update(num_nodes=n)
    torch.manual_seed(seed)
    model = STAEformer(**args).to(dev).train()
    x = torch.randn(2, 12, n, 3, device=dev)
    x[..., 1] = torch.randint(0, 288, (2, 12, n), device=dev) / 288.0
    x[..., 2] = torch.randint(0, 7, (2, 12, n), device=dev).float()
    on = getattr(SelfAttentionLayer, "_gba_ckpt", False)
    grads = []
    for use in (False, True):
        if use and not on:
            install_checkpointing()
        if not use and on:
            SelfAttentionLayer.forward = SelfAttentionLayer._orig_forward
        model.zero_grad(); torch.manual_seed(seed + 1)
        loss = model(x).abs().mean(); loss.backward()
        grads.append([loss.detach().clone()] + [p.grad.clone() for p in model.parameters()])
        if not use and on:
            SelfAttentionLayer.forward = _checkpointed_forward
    if not on:                                            # leave the class as it was before the check
        SelfAttentionLayer.forward = SelfAttentionLayer._orig_forward; SelfAttentionLayer._gba_ckpt = False
    diff = max((a - b).abs().max().item() for a, b in zip(*grads))
    print(f"[gba_patch] checkpointing check: max |plain - checkpointed| over loss and gradients = {diff:.1e}", flush=True)
    return diff


# ------------------------------------------------------------------ 7. mixed precision (optional)
def _amp_forward(self, x, dim=-2):
    cls = type(self)
    if cls._amp_on and self.training:
        with torch.autocast(x.device.type, dtype=torch.float16):      # inside forward: also active in DataParallel
            return cls._fp32_forward(self, x, dim)
    return cls._fp32_forward(self, x, dim)


def set_amp(on):
    """Float16 mixed precision for TRAINING, inside the six SelfAttentionLayer blocks only:
      float16   Q/K/V/output projections, attention scores, feed-forward layers (>99% of the operations)
      float32   LayerNorm (autocast keeps it), weights, gradients, Adam; and, because they are outside the blocks,
                the inputs, input layer, embeddings and their integer lookups, final output layer and loss
    Validation and test (model.eval()) always run in float32. The training loop must use a GradScaler
    (train_baseline and benchmark do; train_anti_zigzag.py does not, so do not turn this on for it)."""
    from model.STAEformer import SelfAttentionLayer
    if not hasattr(SelfAttentionLayer, "_amp_on"):
        if not on:
            return                                        # never switched on: leave the class untouched
        SelfAttentionLayer._fp32_forward = SelfAttentionLayer.forward
        SelfAttentionLayer.forward = _amp_forward
    SelfAttentionLayer._amp_on = bool(on)


def check_amp(n=200, dev="cuda", seed=0):
    """One forward + backward pass in float32 and in mixed precision from the same weights (dropout off).
    Prints the data type each part really runs in, and returns the relative difference of the gradients."""
    from model.STAEformer import STAEformer, SelfAttentionLayer
    args = copy.deepcopy(GBA_CFG["model_args"]); args.update(num_nodes=n, dropout=0.0)
    torch.manual_seed(seed)
    model = STAEformer(**args).to(dev).train()
    x = torch.randn(2, 12, n, 3, device=dev)
    x[..., 1] = torch.randint(0, 288, (2, 12, n), device=dev) / 288.0
    x[..., 2] = torch.randint(0, 7, (2, 12, n), device=dev).float()
    y = torch.randn(2, 12, n, 1, device=dev)
    blk = model.attn_layers_s[0]
    parts = {"input layer": model.input_proj, "Q projection": blk.attn.FC_Q, "attention output": blk.attn.out_proj,
             "feed-forward": blk.feed_forward[0], "LayerNorm": blk.ln1, "output layer": model.output_proj}
    was, res, seen = getattr(SelfAttentionLayer, "_amp_on", False), [], {}
    try:
        for on in (False, True):
            set_amp(on)
            gs = torch.amp.GradScaler(torch.device(dev).type, enabled=on, init_scale=1024.0)
            hooks = [m.register_forward_hook(lambda m, i, o, k=k: seen.__setitem__((on, k), str(o.dtype)[6:]))
                     for k, m in parts.items()]
            model.zero_grad()
            loss = (model(x) - y).abs().mean()
            gs.scale(loss).backward()
            for h in hooks:
                h.remove()
            res.append((loss.item(), torch.cat([p.grad.flatten() for p in model.parameters()]) / gs.get_scale()))
    finally:
        set_amp(was)
    (l0, g0), (l1, g1) = res
    diff = ((g1 - g0).norm() / g0.norm()).item()
    print("[gba_patch] mixed precision runs: " + ", ".join(f"{k} {seen[(True, k)]}" for k in parts), flush=True)
    print(f"[gba_patch] mixed precision check: loss {l0:.6f} (float32) vs {l1:.6f}, "
          f"relative gradient difference {diff:.1e}", flush=True)
    return diff


# ------------------------------------------------------------------ hook into train_anti_zigzag.py
def install(tz):
    """Make the unchanged release script train_anti_zigzag.py run on GBA: config, data, masked loss, masked
    stability metrics. Only names inside that module are replaced; the module's code is not touched."""
    import yaml as _yaml
    tz.DATASET = _S.name
    cfg, src = get_cfg()
    tz.yaml = types.SimpleNamespace(safe_load=lambda fh: {**_yaml.safe_load(fh), _S.name: cfg})
    tz.get_dataloaders_from_index_data = get_dataloaders
    tz.nn = types.SimpleNamespace(HuberLoss=criterion)      # its non-METRLA branch now builds the masked loss
    tz.all_metrics = masked_all_metrics
    print(f"[gba_patch] train_anti_zigzag patched for {_S.name}: masked MAE loss, on-demand windows, "
          f"masked stability metrics; hyperparameters from {src}", flush=True)


# ------------------------------------------------------------------ baseline STAEformer on GBA
@torch.no_grad()
def _predict(model, X, scaler, dev, bs=64):
    """Raw-unit forecasts (S, H, N) as numpy float32, written into one preallocated array (no list + cat copy)."""
    model.eval()
    out = None
    for i in range(0, len(X), bs):
        p = scaler.inverse_transform(model(X[i:i + bs].to(dev)))[..., 0].cpu().numpy()
        if out is None:
            out = np.empty((len(X),) + p.shape[1:], np.float32)
        out[i:i + len(p)] = p
    return out


def evaluate(model, X, Y, scaler, dev, chunk=128):
    """masked_all_metrics of the model's forecasts on one split; Y (a _Windows) is never built in full."""
    return masked_all_metrics(Y, _predict(model, X, scaler, dev), chunk=chunk)


def _rng_state():
    return {"cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": np.random.get_state(), "python": random.getstate()}


def _set_rng_state(s):
    torch.set_rng_state(s["cpu"])
    if s["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])
    np.random.set_state(s["numpy"])
    if "python" in s:
        random.setstate(s["python"])


def _parallel(model, multi_gpu):
    """multi_gpu and more than one GPU: torch.nn.DataParallel, which splits each batch over the GPUs (batch 16 on
    2 GPUs = 8 per GPU) and gathers the forecasts on GPU 0, so the loss is computed over the whole batch exactly as
    on one GPU. The returned wrapper is used for the forward pass only; weights, optimiser and checkpoints use the
    plain model (state dict keys unchanged, so best_state.pt and resume work with 1 or 2 GPUs)."""
    n = torch.cuda.device_count()
    if multi_gpu and n > 1:
        print(f"[gba_patch] DataParallel over {n} GPUs", flush=True)
        return torch.nn.DataParallel(model)
    return model


def _cpu(sd):
    """Detached CPU copy of a state dict (a snapshot that later training steps cannot change)."""
    return {k: v.detach().to("cpu", copy=True) for k, v in sd.items()}


def _atomic_save(obj, path, keep_prev=False):
    """Crash-safe save. The new file is written to path.tmp and flushed to disk (fsync) first; only then is it
    renamed over path (os.replace is atomic), so path is either the old complete file or the new complete file,
    never half-written. keep_prev: the old file is first moved to path.prev, so there is always one more
    complete copy to fall back on (see _load_last)."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        torch.save(obj, fh)
        fh.flush(); os.fsync(fh.fileno())
    if keep_prev and os.path.exists(path):
        os.replace(path, path + ".prev")
    os.replace(tmp, path)


def _load_last(last_path, dev, say):
    """Newest readable training checkpoint: last_state.pt, else last_state.pt.prev (one save older). Returns
    (checkpoint, file) or (None, None) when there is none. An unreadable file is reported and skipped."""
    for p in (last_path, last_path + ".prev"):
        if not os.path.exists(p):
            continue
        try:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            if ck.get("format") != 2:
                raise ValueError("not a format-2 training checkpoint")
            return ck, p
        except Exception as e:                       # damaged or old-format file: try the older copy
            say(f"WARNING: cannot use {p} ({type(e).__name__}: {e}); trying the previous copy")
    return None, None


def train_baseline(out_dir="runs", seed=None, cfg=None, max_epochs=None, early_stop=None, log_every=500,
                   time_limit_h=None, resume=True, save_every_min=20, multi_gpu=False, amp=False):
    """Train STAEformer from scratch on GBA with the official recipe (Adam, MultiStepLR, early stopping on
    validation loss, best state kept) and the masked MAE loss. Writes out_dir/<name>-baseline-seed<seed>/.

    seed: by default the "seed" of the dataset's block in STAEformer.yaml (as train.py); pass seed=7 etc. to
    override it for another run (the seed actually used is stored in the run's config and result.json).

    Resumable across sessions (e.g. Kaggle's 12 h limit) and safe against crashes:
      last_state.pt   EVERYTHING needed to continue exactly where training stopped: model, Adam, MultiStepLR,
                      early-stopping counters, best weights so far, history, the epoch's shuffled order and
                      position inside it, and all random generators (torch CPU / CUDA, numpy, python, the
                      shuffle generator). Written at the end of every epoch AND every save_every_min minutes
                      inside an epoch, so a crash loses at most save_every_min minutes of training.
      last_state.pt.prev   the save before that one: if last_state.pt is ever unreadable, resume uses this.
      best_state.pt   best weights so far (for the anti-zigzag script); always rewritten from last_state.pt,
                      so the two never disagree.
      progress.json   human-readable status (epoch, step, best epoch, hours used).
    Every file is written crash-safely (temporary file, fsync, atomic rename): a crash or a killed session at any
    moment leaves the previous complete checkpoint intact.

    Calling again with the same out_dir and seed continues from last_state.pt (resume=False starts over).
    time_limit_h: stop cleanly (save, return None) before this many hours of this call are used, leaving room
    for the validation pass of the current epoch; the final val/test evaluation is only started if it also fits,
    otherwise the next call does it. When training and evaluation are done, result.json is written and the
    result dict is returned (a later call just returns it).

    multi_gpu: split each batch over all GPUs (DataParallel, see _parallel); same maths as one GPU with the same
    batch size. It may differ between sessions of one run (the checkpoint holds the plain model).

    amp: train in float16 mixed precision (see set_amp); validation and test stay float32. The run is named
    <name>-baseline-seed<seed>-amp16, so it never mixes with a float32 run of the same seed."""
    from lib.utils import seed_everything
    from model.STAEformer import STAEformer
    T_START = time.time()
    if cfg is None:
        cfg, src = get_cfg()
    else:
        cfg, src = copy.deepcopy(cfg), "argument"
    max_epochs = max_epochs or cfg["max_epochs"]; early_stop = early_stop or cfg["early_stop"]
    if seed is None:
        if "seed" not in cfg:
            raise ValueError(f"no seed: add 'seed' to the {_S.name} block of STAEformer.yaml or pass seed=")
        seed = cfg["seed"]
    cfg["seed"] = seed
    run = f"{_S.name}-baseline-seed{seed}" + ("-amp16" if amp else "")
    od = os.path.abspath(os.path.join(out_dir, run)); os.makedirs(od, exist_ok=True)
    last_path, best_path = os.path.join(od, "last_state.pt"), os.path.join(od, "best_state.pt")
    res_path = os.path.join(od, "result.json")
    logf = open(os.path.join(od, "train.log"), "a")
    def say(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()

    if resume and os.path.exists(res_path):
        say(f"{run} already finished: {res_path}")
        logf.close()
        return json.load(open(res_path))

    seed_everything(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = load_data(); scaler = d["scaler"]
    model = STAEformer(**cfg["model_args"]).to(dev)
    net = _parallel(model, multi_gpu)                 # forward pass only (1 GPU: the model itself)
    set_amp(amp)
    gs = torch.amp.GradScaler(dev.type, enabled=amp)  # amp=False: does nothing (plain backward and step)
    crit = criterion()
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0),
                           eps=cfg.get("eps", 1e-8))
    sch = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=cfg["milestones"], gamma=cfg.get("lr_decay_rate", 0.1))
    bs, clip = cfg["batch_size"], cfg.get("clip_grad")
    Xtr, Ytr, Xva, Yva = d["X_train"], d["Y_train"], d["X_val"], d["Y_val"]
    n_tr_b, n_va_b = (len(Xtr) + bs - 1) // bs, (len(Xva) + bs - 1) // bs
    gen = torch.Generator().manual_seed(seed)

    # S: the training state besides model / optimiser / scheduler / generators
    S = {"best": float("inf"), "wait": 0, "best_ep": 0, "best_model": None, "hist": [], "done": False,
         "ep": 0, "perm": None, "b": 0, "losses": [], "ep_sec": 0.0, "sessions": 0, "hours": 0.0, "skipped": 0}
    ck, ck_file = (_load_last(last_path, dev, say) if resume else (None, None))
    if ck is not None:
        if ck["cfg"] != cfg or ck["max_epochs"] != max_epochs or ck["early_stop"] != early_stop:
            raise ValueError(f"{ck_file} was made with other hyperparameters; use another out_dir or resume=False")
        if ck.get("amp", False) != amp:
            raise ValueError(f"{ck_file} was made with other hyperparameters (amp={ck.get('amp', False)})")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sch.load_state_dict(ck["sch"])
        if amp:
            gs.load_state_dict(ck["gs"])
        gen.set_state(ck["gen"]); _set_rng_state(ck["rng"])
        S.update(ck["S"])
        if S["best_model"] is not None:              # best_state.pt always matches the checkpoint
            _atomic_save(S["best_model"], best_path)
        where = (f"inside epoch {S['ep'] + 1} at step {S['b'] // bs}/{n_tr_b}" if S["perm"] is not None
                 else f"after epoch {S['ep']}")
        say(f"resumed from {os.path.basename(ck_file)} (session {S['sessions'] + 1}, {S['hours']:.2f} h trained "
            f"before): {where}; best epoch {S['best_ep']} (val {S['best']:.5f}), wait {S['wait']}"
            + ("; training finished, evaluation pending" if S["done"] else ""))
        del ck
    else:
        if os.path.exists(last_path) or os.path.exists(last_path + ".prev"):
            say("starting over (resume=False or no readable checkpoint)")
        say(f"hyperparameters from {src}")
        say(f"run {run} | device {dev} | params {sum(p.numel() for p in model.parameters()):,} | "
            f"batch {bs} on {torch.cuda.device_count() if net is not model else 1} GPU(s) | max_epochs {max_epochs} | early_stop {early_stop} | {n_tr_b} steps/epoch"
            + (" | float16 mixed precision" if amp else ""))
    S["sessions"] += 1
    h_before = S["hours"]

    def used():
        return time.time() - T_START

    def save(where):
        S["hours"] = h_before + used() / 3600
        _atomic_save({"format": 2, "model": model.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(),
                      "gen": gen.get_state(), "rng": _rng_state(), "S": S, "cfg": cfg,
                      "max_epochs": max_epochs, "early_stop": early_stop, "amp": amp, "gs": gs.state_dict()},
                     last_path, keep_prev=True)
        prog = {"run": run, "saved": time.strftime("%Y-%m-%d %H:%M:%S"), "where": where,
                "epochs_done": len(S["hist"]), "step_in_epoch": (S["b"] // bs) if S["perm"] is not None else 0,
                "steps_per_epoch": n_tr_b, "best_epoch": S["best_ep"], "best_val_loss": S["best"],
                "wait": S["wait"], "training_done": S["done"], "sessions": S["sessions"],
                "hours_trained": round(S["hours"], 3),
                "last_epochs": S["hist"][-5:]}
        with open(os.path.join(od, "progress.json.tmp"), "w") as fh:
            json.dump(prog, fh, indent=1); fh.flush(); os.fsync(fh.fileno())
        os.replace(os.path.join(od, "progress.json.tmp"), os.path.join(od, "progress.json"))

    def stop(why):
        save(why)
        say(f"time limit: {used() / 3600:.2f} h used of {time_limit_h} h; {why}. Saved to last_state.pt. "
            f"Call again with the same out_dir and seed to resume.")
        logf.close()

    # time estimates: validation pass (forward only) and one training step; refined as training runs
    val_sec = max([h.get("val_sec", 0) for h in S["hist"]] + [0])
    step_sec = None

    while not S["done"] and S["ep"] < max_epochs:
        ep = S["ep"]
        if S["perm"] is None:                         # start a new epoch
            S["perm"], S["b"], S["losses"], S["ep_sec"] = torch.randperm(len(Xtr), generator=gen), 0, [], 0.0
        perm = S["perm"]
        model.train()
        t0, t_seg, last_save = time.time(), time.time(), time.time()
        n0 = S["b"]
        while S["b"] < len(perm):
            # stop before the session runs out, keeping room for this epoch's validation pass
            if time_limit_h is not None and S["b"] > n0:
                step_sec = (time.time() - t_seg) / ((S["b"] - n0) // bs)
                need_val = val_sec or step_sec * n_va_b       # forward-only pass, first estimate generous
                if used() + 1.2 * need_val + 300 > time_limit_h * 3600:
                    S["ep_sec"] += time.time() - t0
                    stop(f"stopped inside epoch {ep + 1} at step {S['b'] // bs}/{n_tr_b}")
                    return None
            i = perm[S["b"]:S["b"] + bs]
            out = scaler.inverse_transform(net(Xtr[i].to(dev)))
            loss = crit(out, Ytr[i].to(dev).unsqueeze(-1))
            opt.zero_grad(); gs.scale(loss).backward()
            if clip:
                gs.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scale = gs.get_scale()
            gs.step(opt); gs.update(); S["losses"].append(loss.item())
            S["skipped"] += gs.get_scale() < scale    # float16 overflow: GradScaler skipped this update
            S["b"] += bs
            k = S["b"] // bs
            if log_every and k % log_every == 0:
                print(f"  epoch {ep + 1} step {k}/{n_tr_b} loss {np.mean(S['losses'][-log_every:]):.4f} "
                      f"({S['ep_sec'] + time.time() - t0:.0f}s)", flush=True)
            if save_every_min and time.time() - last_save > save_every_min * 60 and S["b"] < len(perm):
                S["ep_sec"] += time.time() - t0; t0 = time.time()
                save(f"inside epoch {ep + 1} at step {k}/{n_tr_b}")
                last_save = time.time()
        sch.step()
        # validation loss as the official eval_model: mean of per-batch criterion values
        tv = time.time()
        model.eval(); vl = []
        with torch.no_grad():
            for b in range(0, len(Xva), bs):
                out = scaler.inverse_transform(net(Xva[b:b + bs].to(dev)))
                vl.append(crit(out, Yva[b:b + bs].to(dev).unsqueeze(-1)).item())
        val_sec = max(val_sec, time.time() - tv)
        tl, vl = float(np.mean(S["losses"])), float(np.mean(vl))
        sec = S["ep_sec"] + time.time() - t0
        S["hist"].append({"epoch": ep + 1, "train_loss": tl, "val_loss": vl, "sec": sec, "val_sec": time.time() - tv})
        say(f"epoch {ep + 1} train {tl:.5f} val {vl:.5f} lr {opt.param_groups[0]['lr']:.0e} ({sec:.0f}s)"
            + (f" | loss scale {gs.get_scale():.0f}, {S['skipped']} updates skipped so far" if amp else ""))
        if vl < S["best"]:
            S["best"], S["wait"], S["best_ep"], S["best_model"] = vl, 0, ep + 1, _cpu(model.state_dict())
        else:
            S["wait"] += 1
            S["done"] = S["wait"] >= early_stop
        S["ep"], S["perm"], S["b"], S["losses"], S["ep_sec"] = ep + 1, None, 0, [], 0.0
        save(f"after epoch {ep + 1}")                  # checkpoint first: it holds the best weights too
        if S["best_ep"] == ep + 1:
            _atomic_save(S["best_model"], best_path)

    if not S["done"]:
        S["done"] = True
        save("training finished (max_epochs)")
    say(f"training finished after {len(S['hist'])} epochs "
        f"({'early stop' if S['wait'] >= early_stop else 'max_epochs'}), {S['hours']:.2f} h in {S['sessions']} session(s)")

    # final evaluation (val + test, masked metrics); only if it fits in this session
    if time_limit_h is not None and used() + 3 * (val_sec or 600) + 600 > time_limit_h * 3600:
        stop("training done, final evaluation left for the next call")
        return None
    model.load_state_dict(S["best_model"])
    res = {"run": run, "dataset": _S.name, "seed": seed, "best_epoch": S["best_ep"], "epochs_run": len(S["hist"]),
           "sessions": S["sessions"], "hours": h_before + used() / 3600, "amp": amp, "skipped_updates": S["skipped"],
           "val": evaluate(model, Xva, Yva, scaler, dev),
           "test": evaluate(model, d["X_test"], d["Y_test"], scaler, dev),
           "history": S["hist"]}
    with open(res_path + ".tmp", "w") as fh:
        json.dump(res, fh, indent=1); fh.flush(); os.fsync(fh.fileno())
    os.replace(res_path + ".tmp", res_path)
    v, t = res["val"], res["test"]
    say(f"best epoch {S['best_ep']} | VAL MAE {v['MAE']:.4f} | TEST MAE {t['MAE']:.4f} RMSE {t['RMSE']:.4f} "
        f"MAPE {t['MAPE']:.4f} zigzag {t['zigzag']:.4f} FFI_n12 {t['FFI_n12']:.4f} revision {t['revision']:.4f}")
    logf.close()
    return res


def benchmark(steps=20, batch_size=None, antizigzag=True, multi_gpu=False, amp=False):
    """Time training steps on GBA: plain step (baseline) and, if antizigzag, the 3-pass anti-zigzag step.
    amp: in float16 mixed precision (see set_amp). Prints seconds/step, estimated hours/epoch (training steps only,
    without validation) and peak GPU memory."""
    from model.STAEformer import STAEformer
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = load_data(); scaler = d["scaler"]; Xtr, Ytr = d["X_train"], d["Y_train"]
    cfg, src = get_cfg()
    bs = batch_size or cfg["batch_size"]
    model = STAEformer(**cfg["model_args"]).to(dev)
    net = _parallel(model, multi_gpu)
    print(f"[benchmark] hyperparameters from {src}", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    crit = criterion()
    set_amp(amp)
    gs = torch.amp.GradScaler(dev.type, enabled=amp)
    n_ep = (len(Xtr) + bs - 1) // bs

    def run(kind):
        if dev.type == "cuda":
            for g in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(g); torch.cuda.synchronize(g)
        ts = []
        for s in range(steps + 2):                          # first 2 steps = warm-up, not timed
            t0 = time.time()
            i = torch.randint(2, len(Xtr), (bs,))
            if kind == "baseline":
                loss = crit(scaler.inverse_transform(net(Xtr[i].to(dev))), Ytr[i].to(dev).unsqueeze(-1))
            else:
                P = [scaler.inverse_transform(net(Xtr[i - k].to(dev)))[..., 0] for k in (2, 1, 0)]
                Y = [Ytr[i - k].to(dev) for k in (2, 1, 0)]
                err = sum(crit(p, y) for p, y in zip(P, Y)) / 3
                d1, d2 = P[1][:, 1:-1] - P[0][:, 2:], P[2][:, :-2] - P[1][:, 1:-1]
                loss = 0.7 * err + 0.3 * 0.5 * (d1.abs() + d2.abs() - (d1 + d2).abs()).mean()
            opt.zero_grad(); gs.scale(loss).backward(); gs.step(opt); gs.update()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            if s >= 2:
                ts.append(time.time() - t0)
        sec = float(np.mean(ts))
        mem = (max(torch.cuda.max_memory_allocated(g) for g in range(torch.cuda.device_count())) / 1e9
               if dev.type == "cuda" else float("nan"))          # the fullest GPU
        print(f"[benchmark] {kind:10s} batch {bs} {'float16 AMP' if amp else 'float32'}: {sec:.3f} s/step -> {sec * n_ep / 3600:.2f} h/epoch "
              f"({n_ep} steps), peak GPU memory {mem:.1f} GB", flush=True)
        return {"kind": kind, "batch": bs, "amp": amp, "sec_per_step": sec,
                "hours_per_epoch": sec * n_ep / 3600, "peak_gb": mem}

    try:
        out = [run("baseline")]
        if antizigzag:
            out.append(run("antizigzag"))
    finally:
        set_amp(False)
    return out
