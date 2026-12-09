"""Run-readiness check for STAEformer on GBA, on the machine that will train it. Changes nothing; writes nothing
(except creating the --out folder if it does not exist, to measure its free disk).

    python gba/preflight.py                         # data in <repo>/data/GBA2021
    python gba/preflight.py --data /path/GBA2021    # data elsewhere
    python gba/preflight.py --steps 50              # more timed steps for a steadier estimate

Checks, in order (each prints OK / FAIL):
  1. software      Python, torch >= 2.1 with CUDA, numpy, pyyaml, pandas
  2. hardware      GPU name and memory, system RAM, free disk at the output folder
  3. files         official STAEformer code in <repo>/STAEformer, data.npz + index.npz
  4. correctness   STAEformer.py attention is the memory-efficient one and equals the official full-score formula
                   on the GPU; masked metrics == official; checkpointing == plain
  5. data          loads the GBA data, checks shapes, times the load, reports process memory
  6. training      times real training steps at the configured batch size (16) and reports peak GPU memory,
                   then estimates hours per epoch and for the whole run
"""
import argparse
import os
import platform
import shutil
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
results = []


def report(name, ok, msg):
    results.append((name, ok))
    print(f"[{'OK  ' if ok else 'FAIL'}] {name}: {msg}", flush=True)


def rss_gb():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6      # Linux: KB -> GB (peak)
    except Exception:
        return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(REPO, "data", "GBA2021"))
    ap.add_argument("--stae", default=os.path.join(REPO, "STAEformer"))
    ap.add_argument("--out", default=os.path.join(REPO, "runs"), help="where training will write checkpoints")
    ap.add_argument("--steps", type=int, default=20)
    args = ap.parse_args()

    # ---------------------------------------------------------------- 1. software
    print(f"Python {platform.python_version()} on {platform.platform()}")
    try:
        import torch, numpy, yaml, pandas  # noqa: F401
    except ImportError as e:
        report("software", False, f"missing package: {e.name} (pip install -r requirements.txt)"); return finish()
    v = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    report("torch version", v >= (2, 1), f"{torch.__version__} (needs >= 2.1 for the memory-efficient attention in STAEformer.py)")
    cuda = torch.cuda.is_available()
    report("CUDA", cuda, f"torch CUDA {torch.version.cuda}, available {cuda}"
           + ("" if cuda else "  -> install a CUDA build of torch (pytorch.org) / check the NVIDIA driver"))

    # ---------------------------------------------------------------- 2. hardware
    if cuda:
        p = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info(0)
        report("GPU", total / 2**30 >= 11, f"{p.name}, {total / 2**30:.1f} GiB total, {free / 2**30:.1f} GiB free now"
               + ("" if free / total > 0.9 else "  -> other processes hold GPU memory (nvidia-smi)"))
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
        avail = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES") / 2**30
        report("RAM", ram >= 15.5, f"{ram:.1f} GiB total, {avail:.1f} GiB free "
               "(the run needs ~5 GiB while training, ~8 GiB at the final evaluation; 16 GiB minimum)")
    except (ValueError, OSError, AttributeError):
        report("RAM", True, "could not read (not Linux?): check that at least 16 GB is installed")
    os.makedirs(args.out, exist_ok=True)
    disk = shutil.disk_usage(args.out).free / 2**30
    report("disk", disk >= 2, f"{disk:.1f} GiB free at {args.out} (a run writes < 0.2 GiB)")

    # ---------------------------------------------------------------- 3. files
    need = [os.path.join(args.stae, "model", "STAEformer.py"), os.path.join(args.stae, "lib", "utils.py"),
            os.path.join(args.data, "data.npz"), os.path.join(args.data, "index.npz")]
    miss = [f for f in need if not os.path.exists(f)]
    report("files", not miss, "all present" if not miss else "missing: " + ", ".join(miss))
    if miss or not cuda:
        return finish()

    # ---------------------------------------------------------------- 4. correctness of the patches
    sys.path.insert(0, HERE)
    import gba_patch as gp
    gp.setup(data_dir=args.data, stae_repo=args.stae)
    cfg, src = gp.get_cfg()
    print(f"hyperparameters from {src}: batch {cfg['batch_size']}, lr {cfg['lr']}, milestones {cfg['milestones']}, "
          f"max_epochs {cfg['max_epochs']}, early_stop {cfg['early_stop']}")
    d = gp.check_attention(dev="cuda")
    report("attention (STAEformer.py)", d < 1e-4,
           f"max |model file - official full-score formula| = {d:.1e} on the GPU" if d != float("inf") else
           "STAEformer.py has the official full-score attention: run  git -C STAEformer apply ../staeformer_edits.patch")
    d = gp.check_metrics()
    report("masked metrics", d < 1e-4, f"max relative difference to official MAE/RMSE/MAPE = {d:.1e}")
    d = gp.check_checkpointing(dev="cuda")
    report("checkpointing (fallback)", d < 1e-4, f"max |plain - checkpointed| over loss and gradients = {d:.1e}")

    # ---------------------------------------------------------------- 5. data
    t0 = time.time()
    data = gp.load_data()
    ok = data["N"] == cfg["num_nodes"] and len(data["X_train"]) > 0
    x = data["X_train"][0:2]
    ok = ok and tuple(x.shape) == (2, 12, cfg["num_nodes"], 3) and tuple(data["Y_train"][0:2].shape) == (2, 12, cfg["num_nodes"])
    report("data", ok, f"T {data['T']}, N {data['N']}, windows {len(data['X_train'])}/{len(data['X_val'])}/"
           f"{len(data['X_test'])}, loaded in {time.time() - t0:.0f}s, process peak RAM {rss_gb():.1f} GB")

    # ---------------------------------------------------------------- 6. training speed and GPU memory
    def timed(label):
        r = gp.benchmark(steps=args.steps, antizigzag=False)[0]
        total = torch.cuda.mem_get_info(0)[1] / 1e9
        head = total - r["peak_gb"]
        report(label, head > 0.3, f"batch {r['batch']}: {r['sec_per_step']:.3f} s/step, {r['hours_per_epoch']:.2f} h/epoch, "
               f"peak GPU {r['peak_gb']:.1f} GB of {total:.1f} GB (headroom {head:.1f} GB)")
        print(f"      run length: early stopping decides; e.g. 15 epochs = {15 * r['hours_per_epoch']:.0f} h, "
              f"30 epochs = {30 * r['hours_per_epoch']:.0f} h")
        return head > 0.3

    try:
        if timed("training step"):
            print("      -> train with gp.setup(data_dir=...)  (no checkpointing needed)")
    except torch.cuda.OutOfMemoryError:
        report("training step", False, f"OUT OF GPU MEMORY at batch {cfg['batch_size']} without checkpointing")
        torch.cuda.empty_cache()
        gp.install_checkpointing()
        try:
            if timed("training step, checkpointing on"):
                results[:] = [(n, ok) for n, ok in results if n != "training step"]   # the fallback fits
                print("      -> train with gp.setup(data_dir=..., checkpoint=True)  (same recipe, slower)")
        except torch.cuda.OutOfMemoryError:
            report("training step, checkpointing on", False, "still out of GPU memory: report before changing "
                   "anything (the remaining option, a smaller batch, changes the training recipe)")
    return finish()


def finish():
    bad = [n for n, ok in results if not ok]
    print("\nREADY TO TRAIN" if not bad else "\nNOT READY: " + ", ".join(bad), flush=True)
    return 0 if not bad else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(2)
