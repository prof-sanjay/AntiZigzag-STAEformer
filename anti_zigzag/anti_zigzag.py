"""Anti-zigzag loss: the proposed training objective.

A forecast is revised every time the origin advances one step. A zig-zag is a revision that reverses the
previous one (up then down, or down then up). The loss penalises only these reversals; revisions that keep
moving in the same direction (tracking a real trend) cost nothing.

Three forward passes per step: windows at origins i-2, i-1 and i (A, B, C). They share H-2 target times;
for each, with h = 0..H-3,
    a = A[:, h+2],  b = B[:, h+1],  c = C[:, h]      (three successive forecasts of target time i+h)
    d1 = b - a,  d2 = c - b                          (two successive revisions)
    zigzag = (|d1| + |d2| - |d1 + d2|) / 2           (= min(|d1|,|d2|) if they reverse, 0 if same direction)
i.e. distance travelled minus net movement.

    Loss = (1 - lam) * err + lam * mean zigzag
    err  = forecast error (the backbone's official criterion) averaged over A, B, C
"""


def zigzag_step(f, Xtr, Ytr, i, scaler, lam, criterion):
    """Loss of one training step. i = batch of origins (each >= 2); Xtr/Ytr = windows from consecutive origins."""
    Pa, Pb, Pc = (scaler.inverse_transform(f(Xtr[i - k]))[..., 0] for k in (2, 1, 0))
    loss, err, extra = zigzag_loss(lam, Pa, Pb, Pc, Ytr[i - 2], Ytr[i - 1], Ytr[i], criterion)
    return loss, err, extra


def zigzag_loss(lam, Pa, Pb, Pc, Ya, Yb, Yc, criterion):
    """Raw-unit forecasts (B,H,N) at origins i-2, i-1, i and their truths. Returns (loss, err, mean zigzag)."""
    err = (criterion(Pa, Ya) + criterion(Pb, Yb) + criterion(Pc, Yc)) / 3
    a, b, c = Pa[:, 2:], Pb[:, 1:-1], Pc[:, :-2]
    d1, d2 = b - a, c - b
    extra = 0.5 * (d1.abs() + d2.abs() - (d1 + d2).abs()).mean()
    return (1 - lam) * err + lam * extra, err, extra
