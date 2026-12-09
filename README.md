# Anti-zigzag training for STAEformer

A traffic forecaster revises its forecast of every future time each time a new 5-minute reading arrives.
**Zig-zags** are revisions that reverse the previous one (for example down 5, then up 9). The proposed loss
penalises **only these reversals**, while same-direction revisions (real trend changes) stay free. It is a
training objective only: the STAEformer architecture and its inference are unchanged.

## Folder

```
AntiZigzag-STAEformer/
├── STAEformer/              official code (github.com/XDZhelheim/STAEformer, commit fc49d39) with our edits (below)
│   ├── model/               STAEformer.py (model), STAEformer.yaml (config), train.py (training)
│   ├── lib/                 data_prepare.py, metrics.py, utils.py
│   └── data/                datasets: NOT stored here, copied from the official repository (see How to run)
├── anti_zigzag/             OURS: the proposed method
│   ├── anti_zigzag.py       the loss (zigzag_loss) and one training step (zigzag_step)
│   ├── train_anti_zigzag.py fine-tuning with the loss, then test-set evaluation (seed and λ set at the top of the file)
│   └── metrics.py           accuracy (official, unchanged) and stability metrics
├── gba/                     OURS: LargeST GBA (2352 sensors)
│   ├── prepare_gba.py       builds data/GBA2021 (data.npz, index.npz) from the LargeST files
│   ├── gba_patch.py         GBA data loading, training (train_baseline), masked loss and metrics
│   └── preflight.py         checks that a machine is ready to train on GBA
├── staeformer_edits.patch   our edits to the official STAEformer code, as a diff against commit fc49d39
AntiZigzag_STAEformer_kaggle.ipynb   runs anti_zigzag/ on a Kaggle GPU
GBA_STAEformer_kaggle.ipynb          trains the STAEformer baseline on GBA on Kaggle, resumable across 12 h sessions
```

`STAEformer/` is the official repository at commit fc49d39 with three edits by us (listed below and shown in full
in `staeformer_edits.patch`); its datasets are not stored here.

## Method (`anti_zigzag/anti_zigzag.py`)

Each training step runs the model on three windows from consecutive origins i−2, i−1, i (forecasts A, B, C).
For every target time all three forecast:

```
a = A[:, h+2],  b = B[:, h+1],  c = C[:, h]       three successive forecasts of the same target
d1 = b - a,     d2 = c - b                         two successive revisions
zigzag = (|d1| + |d2| - |d1 + d2|) / 2             = min(|d1|, |d2|) if they reverse, 0 otherwise

Loss = (1 - λ) * err + λ * mean zigzag            err = official criterion (Huber for PEMS08), averaged over A, B, C
```

Example: forecasts 100 → 95 → 104 (d1 = −5, d2 = +9): zigzag = (5 + 9 − 4) / 2 = 5, the part of the movement that
was undone. A steady trend such as 100 → 102 → 104 costs nothing. The loss is used only in training; at forecast
time the model runs exactly like the original STAEformer.

## Protocol

| Setting | Value |
|---|---|
| Start point | STAEformer trained with the official PEMS08 recipe, one checkpoint per seed |
| Optimiser | Adam, lr 3e-5, weight decay 0.0015 (official) |
| Batch | 16 origins (official batch size); each uses 3 windows |
| Epochs | up to 12, early stopping with patience 4 |
| Best epoch | lowest validation value of the run's own loss |
| λ | fixed, the same for every seed: **0.3** (main result); 0.2 and 0.5 also reported; λ = 0 is the reference (same fine-tuning, error term only) |
| Seeds | 42, 7, 123 |
| Data split | official: first 60% train, next 20% validation, last 20% test (in time order) |

## How to run

**Quickest: Kaggle.** Open `AntiZigzag_STAEformer_kaggle.ipynb` on Kaggle (GPU T4, Internet On), attach the baseline
checkpoints as an input dataset (`kaggle_input_baselines.zip`: the three trained STAEformer baselines, seeds 42, 7 and 123,
with their training logs; not stored in this repository), set `REPO_URL`, `SEEDS` and `LAMBDAS` in the first code cell and run all cells. It clones
this repository and the official STAEformer code, runs every (seed, λ) pair and saves only the results.

**Local setup.** Clone this repository (it includes the STAEformer code with our edits), then copy the
datasets you need from the official repository into `STAEformer/data/`:
```
git clone <this repository URL> AntiZigzag-STAEformer
cd AntiZigzag-STAEformer
git clone https://github.com/XDZhelheim/STAEformer.git /tmp/STAEformer-official
cp -r /tmp/STAEformer-official/data/PEMS08 STAEformer/data/          # PEMS08; other datasets the same way
```
For GBA, copy the prepared `data/GBA2021/` folder (or build it with `python gba/prepare_gba.py`).

Our edits to the official STAEformer code (`staeformer_edits.patch` shows them as a diff against commit fc49d39)
are in three files:
- `model/STAEformer.py`: attention computed with PyTorch's `scaled_dot_product_attention` instead of full score
  matrices: the same maths (equal to the original up to float rounding, ~1e-7), needed to fit GBA's 2352 sensors
  in GPU memory; the original code is kept there as a comment. Needs torch >= 2.1.
- `model/STAEformer.yaml`: a `seed: 42` key in every dataset block, and a `GBA2021` block (LargeST GBA, 2352 sensors).
- `model/train.py`: the fixed seed from the yaml replaces the official random seed, and GBA2021 uses the masked
  MAE loss (as the official code does for METR-LA / PEMS-BAY: missing readings, stored as 0, are skipped).

The PEMS08 results below were produced with the unmodified official code (before this patch).

Install: `pip install -r requirements.txt`. A GPU is recommended: one fine-tuning run takes about 1–1.5 h on a
T4 GPU and much longer on CPU.

**1. Baseline STAEformer (official code).** From `STAEformer/model/`:
```
python train.py -d pems08 -g 0
```
It saves the best weights to `STAEformer/saved_models/STAEformer-PEMS08-<time>.pt`. The seed is the `seed` of the
dataset's block in `STAEformer/model/STAEformer.yaml` (42; the official script drew a random one); our baselines
used seeds 42, 7 and 123. Trained baseline checkpoints will be provided separately.

**2. Anti-zigzag fine-tuning.** Open `anti_zigzag/train_anti_zigzag.py` and edit the configuration block at the top:
```python
SEED     = 42            # random seed: 42, 7 or 123 in the paper
LAMBDA   = 0.3           # weight of the anti-zigzag term (0 = plain fine-tuning, no stability term)
DATASET  = "PEMS08"
OUT_DIR  = "runs"
```
The baseline checkpoint is not stored in this folder. The Kaggle notebook (above) finds it in the attached input
dataset and passes it to the script. It fine-tunes, keeps the best epoch (lowest validation loss), evaluates it on the test set and writes
`runs/PEMS08-antizigzag-lam<λ>-seed<s>/` with `best_state.pt`, `result.json` (validation and test metrics,
per-epoch history) and `train.log`. Repeat for each seed and λ you want to report.

## Metrics (`anti_zigzag/metrics.py`)

- **Accuracy:** MAE, RMSE, MAPE (official masked versions), overall and at 15 / 30 / 60 minutes (steps 3, 6, 12).
- **Stability:** a revision is d = P[i,h] − P[i−1,h+1], the change in the forecast of one target time when the
  origin advances 5 minutes.
  - **Mean revision** (`revision`): mean |d|, every revision in either direction.
  - **Reversal share** (`reversal_share`): share of successive revision pairs with opposite signs.
  - **Flip-Flop Index** (Griffiths, Foley, Ioannou and Leeuwenburg, 2019, *Meteorological Applications* 26,
    30–35, doi:10.1002/met.1732): for n successive forecasts of a target, (sum of |revisions| − (max − min)) / (n − 2);
    0 for a monotone sequence. **n = 3** is the zig-zag amount (key `zigzag`, the quantity the loss trains on);
    **n = 12** uses all 12 forecasts of a target (key `FFI_n12`, evaluation only).

## Result (PEMS08 test, mean of 3 seeds, same λ for every seed)

| | MAE | Flip-Flop Index (n = 3) | Flip-Flop Index (n = 12) | Reversal share | Mean revision |
|---|---|---|---|---|---|
| Original STAEformer (no fine-tuning) | 13.473 | 0.478 | 0.965 | 48.2% | 1.935 |
| Reference (λ = 0) | 13.478 | 0.474 | 0.958 | 48.1% | 1.928 |
| Anti-zigzag, λ = 0.2 | 13.463 | 0.313 | 0.779 | 41.8% | 1.738 |
| **Anti-zigzag, λ = 0.3** | **13.453** | **0.246** | **0.706** | **38.1%** | **1.665** |
| Anti-zigzag, λ = 0.5 | 13.468 | 0.179 | 0.696 | 32.0% | 1.696 |
| *λ = 0.3, change vs original* | −0.15% | −48.6% | −26.8% | −10.2 pt | −13.9% |
| *λ = 0.3, change vs reference* | −0.18% | −48.2% | −26.3% | −10.0 pt | −13.7% |

- **Original STAEformer:** the baseline checkpoint that fine-tuning starts from.
- **Reference (λ = 0):** the same fine-tuning with the error term only. It is almost identical to the original,
  so the extra fine-tuning alone does not reduce flip-flopping; the reduction comes from the anti-zigzag term.

At every λ the MAE stays at or below the reference. λ = 0.3 roughly halves the back-and-forth between neighbouring
forecasts (n = 3); larger λ removes more. Over all 12 forecasts of a target (n = 12) the reduction is about 27%:
short swings are removed, slower oscillations across the whole hour less so.
