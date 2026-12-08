"""Build STAEformer-format data files for a LargeST GBA year (default 2021).

Input: LargeST GBA files gba_his_raw_<year>.h5 and gba_meta.csv in --src (default <repo>/../LargeSTGBA).
Output folder (default <repo>/data/GBA2021/, git-ignored):
  data.npz   key "data", float32, shape (T, N, 3)
             channel 0 = traffic flow (vehicles / 5 min); missing readings set to 0, zeros kept as 0
             channel 1 = time of day  = slot / 288          (0.0 ... 0.99653, as in STAEformer's data)
             channel 2 = day of week  = Monday 0 ... Sunday 6 (as in STAEformer's METRLA / PEMSBAY)
  index.npz  keys "train", "val", "test"; each row [start, start+12, start+24]
             inputs = steps start..start+11, targets = steps start+12..start+23
             one window per step (stride 1); windows split in time order 6:2:2 by count,
             same rounding as STAEformer's PEMS files (train = round(0.6 n), val = round(0.2 n), test = rest)
  sensors.csv          column order of the sensors (ID, ID2, freeway, county, lat, lng ...)
  prepare_report.txt   what was built, checks, split dates

Done ELSEWHERE, not in this file (no change needed here):
  - Normalisation: STAEformer's loader (lib/data_prepare.py) fits mean/std on the training inputs itself.
  - Skipping zeros: zero targets must be masked in the training loss (masked MAE, as STAEformer does for
    METRLA/PEMSBAY), in MAE/RMSE/MAPE (STAEformer's metrics already mask y == 0) and in the zig-zag /
    revision measures. That is set up in the training launcher, not in the data.

Usage:
  python gba/prepare_gba.py                    # GBA 2021
  python gba/prepare_gba.py --year 2019 --src /path/to/LargeSTGBA
"""
import argparse
import os
import time

import h5py
import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))        # AntiZigzag-STAEformer/
STEPS_PER_DAY = 288
IN_STEPS, OUT_STEPS = 12, 12
TRAIN_RATIO, VAL_RATIO = 0.6, 0.2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2021)
    ap.add_argument("--src", default=os.path.join(os.path.dirname(REPO), "LargeSTGBA"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-compress", action="store_true", help="write data.npz uncompressed (faster, ~3 GB)")
    args = ap.parse_args()
    out = args.out or os.path.join(REPO, "data", f"GBA{args.year}")
    os.makedirs(out, exist_ok=True)
    log = []

    def say(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        log.append(s)

    t0 = time.time()
    # ------------------------------------------------------------------ 1. load
    src = os.path.join(args.src, f"gba_his_raw_{args.year}.h5")
    with h5py.File(src, "r") as f:
        flow = f["traffic"][:].astype(np.float32)          # (T, N)
        ts = pd.to_datetime(f["timestamps"][:])            # naive local time, as stored by LargeST
        ids = f["sensor_ids"][:]
        id2 = f["sensor_id2"][:]
    T, N = flow.shape
    say(f"Loaded {src}")
    say(f"  shape {T} x {N}, {ts[0]} -> {ts[-1]}")

    # checks on the raw time axis: complete year, regular 5-min steps, starts at midnight
    step = np.diff(ts.asi8)
    assert (step == 300 * 10**9).all(), "time steps are not all 5 minutes"
    assert ts[0].hour == 0 and ts[0].minute == 0, "data does not start at midnight"
    days_in_year = 366 if pd.Timestamp(args.year, 12, 31).dayofyear == 366 else 365
    assert T == days_in_year * STEPS_PER_DAY, f"expected {days_in_year * STEPS_PER_DAY} steps, got {T}"
    assert N == 2352, f"expected 2352 GBA sensors, got {N}"

    # ------------------------------------------------------------------ 2. missing -> 0, zeros stay 0
    n_nan = int(np.isnan(flow).sum())
    n_zero_raw = int((flow == 0).sum())
    flow = np.nan_to_num(flow, nan=0.0)
    n_zero = int((flow == 0).sum())
    assert n_zero == n_nan + n_zero_raw
    assert flow.min() >= 0
    say(f"Missing readings set to 0: {n_nan:,} ({n_nan / flow.size * 100:.2f}%)")
    say(f"Zero readings kept as 0:   {n_zero_raw:,} ({n_zero_raw / flow.size * 100:.2f}%)")
    say(f"Total 0 values (will be masked as targets): {n_zero:,} ({n_zero / flow.size * 100:.2f}%)")
    say(f"Flow min/max/mean of non-zero readings: {flow.min():.0f} / {flow.max():.0f} / {flow[flow > 0].mean():.2f}")

    # ------------------------------------------------------------------ 3. time of day, day of week
    slot = (ts.hour * 60 + ts.minute).to_numpy() // 5
    tod = (slot / STEPS_PER_DAY).astype(np.float32)        # 0, 1/288, ..., 287/288
    dow = ts.dayofweek.to_numpy().astype(np.float32)       # Monday 0 ... Sunday 6
    say(f"Time of day: {tod.min():.5f} .. {tod.max():.5f};  first day is {ts[0].day_name()} -> dow {dow[0]:.0f}")

    data = np.empty((T, N, 3), np.float32)
    data[..., 0] = flow
    data[..., 1] = tod[:, None]
    data[..., 2] = dow[:, None]
    del flow

    # ------------------------------------------------------------------ 4. windows (12 in, 12 out, stride 1)
    n_win = T - (IN_STEPS + OUT_STEPS) + 1
    start = np.arange(n_win, dtype=np.int64)
    index = np.stack([start, start + IN_STEPS, start + IN_STEPS + OUT_STEPS], axis=1)

    # ------------------------------------------------------------------ 5. split 6:2:2 in time order
    n_tr = int(round(n_win * TRAIN_RATIO))
    n_va = int(round(n_win * VAL_RATIO))
    tr, va, te = index[:n_tr], index[n_tr:n_tr + n_va], index[n_tr + n_va:]
    assert len(tr) + len(va) + len(te) == n_win and te[-1, 2] == T
    say(f"Windows: {n_win:,} (T - 23); train {len(tr):,} / val {len(va):,} / test {len(te):,}")
    for name, w in (("train", tr), ("val", va), ("test", te)):
        a, b = w[0, 0], w[-1, 2] - 1
        tgt = data[w[0, 1]:w[-1, 2], :, 0]
        say(f"  {name:5s}: steps {a:>6}..{b:>6}  {ts[a]} -> {ts[b]}   "
            f"targets masked (0): {(tgt == 0).mean() * 100:.2f}%")

    # train-input statistics that STAEformer's loader will compute itself (for the record only)
    x_tr = data[: tr[-1, 1], :, 0]
    say(f"Train input flow mean/std (STAEformer computes this itself; zeros included): "
        f"{x_tr.mean():.3f} / {x_tr.std():.3f}")

    # ------------------------------------------------------------------ save
    data_path = os.path.join(out, "data.npz")
    say(f"Writing {data_path} ({'uncompressed' if args.no_compress else 'compressed'}) ...")
    (np.savez if args.no_compress else np.savez_compressed)(data_path, data=data)
    np.savez(os.path.join(out, "index.npz"), train=tr, val=va, test=te)

    meta = pd.read_csv(os.path.join(args.src, "gba_meta.csv")).set_index("ID")
    sensors = meta.loc[ids].reset_index()
    assert (sensors["ID2"].to_numpy() == id2).all(), "sensor order does not match gba_meta.csv"
    sensors.insert(0, "column", np.arange(N))
    sensors.to_csv(os.path.join(out, "sensors.csv"), index=False)

    # ------------------------------------------------------------------ re-load and verify like STAEformer would
    chk = np.load(data_path)["data"]
    idx = np.load(os.path.join(out, "index.npz"))
    assert chk.shape == (T, N, 3) and chk.dtype == np.float32
    assert not np.isnan(chk).any()
    assert np.array_equal(chk[..., 0] == 0, data[..., 0] == 0)
    assert all(k in idx for k in ("train", "val", "test"))
    del chk
    size_gb = os.path.getsize(data_path) / 1e9
    say(f"Verified: reload OK, shape {(T, N, 3)}, float32, no NaN. data.npz = {size_gb:.2f} GB")
    say(f"Done in {time.time() - t0:.0f} s -> {out}")
    say("Next: train with dataset folder = this output, num_nodes 2352, in/out steps 12, "
        "time_of_day + day_of_week on, masked MAE loss, masked stability measures.")

    with open(os.path.join(out, "prepare_report.txt"), "w") as fh:
        fh.write("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
