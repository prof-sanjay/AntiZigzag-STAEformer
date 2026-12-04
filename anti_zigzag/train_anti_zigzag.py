"""Anti-zigzag fine-tuning of a trained STAEformer (the proposed method).

Starts from a STAEformer checkpoint trained with the official recipe, fine-tunes it with the anti-zigzag loss
(anti_zigzag.py), then evaluates the best epoch on the test set. The official STAEformer code (model, data,
scaler, criterion, config) is imported unchanged.

Edit the CONFIGURATION block below. The baseline checkpoint (CKPT) is not part of this folder: the Kaggle notebook
(AntiZigzag_STAEformer_kaggle.ipynb) finds it in the attached input dataset and sets it before calling main().
"""
import copy, json, os, sys, time, types
import numpy as np
import torch
import torch.nn as nn
import yaml

# ============================== CONFIGURATION (edit here) ==============================
SEED     = 42            # random seed: 42, 7 or 123 in the paper
LAMBDA   = 0.3           # weight of the anti-zigzag term (0 = plain fine-tuning, no stability term)
DATASET  = "PEMS08"
OUT_DIR  = "runs"        # results are written to OUT_DIR/<DATASET>-antizigzag-lam<LAMBDA>-seed<SEED>/

LR       = 3e-5          # Adam learning rate (weight decay comes from the official config)
EPOCHS   = 12            # maximum number of fine-tuning epochs
PATIENCE = 4             # early stopping: stop after this many epochs without validation improvement
# =======================================================================================

CKPT = None   # baseline STAEformer checkpoint for SEED; set by the Kaggle notebook, not stored locally

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "STAEformer")       # official STAEformer code, shipped unchanged
sys.path.insert(0, HERE)
from anti_zigzag import zigzag_step, zigzag_loss
from metrics import all_metrics

try:
    import torchinfo  # noqa: F401   (imported by the official model file, not used here)
except ImportError:
    sys.modules["torchinfo"] = types.SimpleNamespace(summary=None)
sys.path.insert(0, REPO)
from lib.data_prepare import get_dataloaders_from_index_data
from lib.utils import MaskedMAELoss, seed_everything
from model.STAEformer import STAEformer


@torch.no_grad()
def forecasts(f, X, scaler, bs=64):
    """Raw-unit forecasts (S,H,N) for all windows X."""
    f.eval()
    return torch.cat([scaler.inverse_transform(f(X[i:i + bs]))[..., 0] for i in range(0, len(X), bs)])


@torch.no_grad()
def val_objective(lam, P, Y, criterion, bs=64):
    """The training loss evaluated on validation forecasts P (used to pick the best epoch)."""
    tot, n = 0.0, 0
    for i in range(2, len(P), bs):
        j = min(i + bs, len(P))
        l, _, _ = zigzag_loss(lam, P[i - 2:j - 2], P[i - 1:j - 1], P[i:j], Y[i - 2:j - 2], Y[i - 1:j - 1], Y[i:j], criterion)
        tot += l.item() * (j - i); n += j - i
    return tot / n


def main():
    assert CKPT, "CKPT is not set: run through the Kaggle notebook, which attaches the baseline checkpoints"
    os.chdir(HERE)
    ds = DATASET.upper()
    cfg = yaml.safe_load(open(os.path.join(REPO, "model", "STAEformer.yaml")))[ds]
    run = f"{ds}-antizigzag-lam{LAMBDA:g}-seed{SEED}"
    out_dir = os.path.join(OUT_DIR, run); os.makedirs(out_dir, exist_ok=True)
    seed_everything(SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # data: official loaders and scaler; windows come from consecutive origins (needed for i-2, i-1, i)
    tl, vl, sl, scaler = get_dataloaders_from_index_data(os.path.join(REPO, "data", ds), tod=cfg.get("time_of_day"),
                                                         dow=cfg.get("day_of_week"), batch_size=cfg.get("batch_size", 64))
    def tensors(loader):
        x, y = loader.dataset.tensors
        return x.to(dev), y[..., 0].to(dev)
    Xtr, Ytr = tensors(tl); Xva, Yva = tensors(vl); Xte, Yte = tensors(sl)
    criterion = MaskedMAELoss() if ds in ("METRLA", "PEMSBAY") else nn.HuberLoss()   # official criterion

    f = STAEformer(**cfg["model_args"]).to(dev)
    f.load_state_dict(torch.load(CKPT, map_location=dev, weights_only=True))
    metrics = lambda P, Y: all_metrics(Y.cpu().numpy(), P.cpu().numpy())
    opt = torch.optim.Adam(f.parameters(), lr=LR, weight_decay=cfg.get("weight_decay", 0))

    log = open(os.path.join(out_dir, "train.log"), "a")
    def say(msg):
        print(msg, flush=True); log.write(msg + "\n"); log.flush()

    # ---- fine-tuning ----
    best = val_objective(LAMBDA, forecasts(f, Xva, scaler), Yva, criterion)
    best_state, wait, hist = copy.deepcopy(f.state_dict()), 0, []
    say(f"run {run} | device {dev} | start val objective {best:.5f}")
    gen = torch.Generator().manual_seed(SEED)
    bs = cfg.get("batch_size", 64)
    for ep in range(EPOCHS):
        t0 = time.time()
        f.train()
        perm = (torch.randperm(len(Xtr) - 2, generator=gen) + 2).to(dev)      # origin i needs i-1 and i-2
        nb = (len(perm) + bs - 1) // bs
        tot = 0.0
        for b in range(nb):
            loss, _, _ = zigzag_step(f, Xtr, Ytr, perm[b * bs:(b + 1) * bs], scaler, LAMBDA, criterion)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        P = forecasts(f, Xva, scaler)
        vobj, vm = val_objective(LAMBDA, P, Yva, criterion), metrics(P, Yva)
        hist.append({"epoch": ep + 1, "train_loss": tot / nb, "val_objective": vobj, **{f"val_{k}": v for k, v in vm.items()}})
        say(f"epoch {ep + 1} train {tot / nb:.4f} val obj {vobj:.5f} MAE {vm['MAE']:.4f} "
            f"FFI(n=3) {vm['zigzag']:.4f} FFI(n=12) {vm['FFI_n12']:.4f} ({time.time() - t0:.0f}s)")
        if vobj < best:
            best, wait, best_state = vobj, 0, copy.deepcopy(f.state_dict())
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    # ---- test set, best epoch ----
    torch.save(best_state, os.path.join(out_dir, "best_state.pt"))
    f.load_state_dict(best_state)
    res = {"run": run, "dataset": ds, "seed": SEED, "lambda": LAMBDA, "lr": LR, "epochs_run": len(hist),
           "val": metrics(forecasts(f, Xva, scaler), Yva), "test": metrics(forecasts(f, Xte, scaler), Yte),
           "history": hist}
    json.dump(res, open(os.path.join(out_dir, "result.json"), "w"), indent=1)
    t = res["test"]
    say(f"TEST  MAE {t['MAE']:.4f}  RMSE {t['RMSE']:.4f}  MAPE {t['MAPE']:.4f}  "
        f"FFI(n=3) {t['zigzag']:.4f}  FFI(n=12) {t['FFI_n12']:.4f}  revision {t['revision']:.4f}")


if __name__ == "__main__":
    main()
