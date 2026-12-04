"""GRU with person context, a personalized-calendar prior offset and a phase auxiliary head

    python -m classification.train_gru_plus [--tasks ...] [--windows 14 28] [--folds n]
                                            [--no-prior] [--no-context] [--no-phase]

Model: GRU over the window -> last hidden state h; z = [h, standardized context features]; class scores
    logits = head(z) + log p_personalized_calendar          (the head starts at 0, so the untrained model IS the
                                                             personalized calendar; training learns the correction)
and a phase head on z (Mira's 4 phases, training days only; loss weight PHASE_WEIGHT). Class-weighted
cross-entropy on the main output, as for the other deep models. Context features: classification/context.py
(leave-one-out on training rows).

For each task, window and fold: nested tuning over GRID on the inner validation loss (main output), early stopping;
refit on all training rows for the median best epoch, once per seed. Ablation flags drop one change each and save
as gru_plus__noprior / __nocontext / __nophase.
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from torch import nn

from common import config as C
from common.data import examples, folds, save_predictions, windows
from common.tasks import CLASSIFICATION_TASKS, PHASES, make_target, n_classes
from classification.context import context_features

torch.set_num_threads(1)
GRID = [{"hidden": h, "dropout": d, "weight_decay": 1e-4} for h in (24, 48) for d in (0.1, 0.3)]
CNN_GRID = [{"channels": c, "dropout": d, "weight_decay": 1e-4} for c in (16, 32) for d in (0.1, 0.3)]   # CNN+
WINDOWS = [14, 28]
PHASE_WEIGHT = 0.3


class GRUPlus(nn.Module):
    """arch "gru": GRU, last hidden state. arch "cnn" (CNN+): the original 1D CNN encoder (models/sequence_models.py:
    two Conv1d layers, kernel 3, ReLU, last-step and mean pooling). Everything after the encoder is shared."""
    def __init__(self, n_channels, n_ctx, k, dropout, use_prior, use_phase, arch="gru", hidden=24, channels=16, **_):
        super().__init__()
        self.arch = arch
        if arch == "cnn":
            self.cnn = nn.Sequential(nn.Conv1d(n_channels, channels, 3, padding=1), nn.ReLU(),
                                     nn.Conv1d(channels, channels, 3, padding=1), nn.ReLU())
            enc = 2 * channels
        else:
            self.gru = nn.GRU(n_channels, hidden, batch_first=True)
            enc = hidden
        self.drop = nn.Dropout(dropout)
        size = enc + n_ctx
        self.head = nn.Linear(size, k)
        self.phase_head = nn.Linear(size, len(PHASES)) if use_phase else None
        self.use_prior = use_prior
        if use_prior:                                  # start exactly at the personalized calendar
            nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def forward(self, x, ctx, log_prior):
        if self.arch == "cnn":
            e = self.cnn(x.transpose(1, 2))
            e = torch.cat((e[:, :, -1], e.mean(dim=2)), dim=1)
        else:
            _, h = self.gru(x)
            e = h[-1]
        z = self.drop(torch.cat([e, ctx], dim=1))
        logits = self.head(z)
        if self.use_prior:
            logits = logits + log_prior
        return logits, (self.phase_head(z) if self.phase_head is not None else None)


def tensors(*arrays):
    return [torch.as_tensor(np.asarray(a), dtype=torch.float32) for a in arrays]


def fit(data, k, settings, flags, seed, max_epochs, cw, validation=None, history=None, patience=None):
    """data/validation: (x, ctx, log_prior, y, phase). Returns (model, best_epoch, best_validation_loss).
    history: optional list; one dict per epoch is appended (loss curves): train_loss = the class loss, mean over
    batches as trained (dropout on); train_total_loss = class + phase loss; validation_loss = the class loss on the
    validation rows (the early-stopping criterion). patience: overrides config.PATIENCE."""
    patience = C.PATIENCE if patience is None else patience
    torch.manual_seed(seed)
    x, ctx, lp, y, ph = tensors(*data)
    model = GRUPlus(x.shape[-1], ctx.shape[1], k, use_prior=flags["prior"], use_phase=flags["phase"],
                    arch=flags.get("arch", "gru"), **settings)
    opt = torch.optim.Adam(model.parameters(), lr=C.LEARNING_RATE, weight_decay=settings["weight_decay"])
    ce = nn.CrossEntropyLoss(weight=torch.as_tensor(cw, dtype=torch.float32))
    ce_phase = nn.CrossEntropyLoss()
    if validation is not None:
        xv, cv, lv, yv, _ = tensors(*validation)
    best, best_epoch = float("inf"), max_epochs
    for epoch in range(1, max_epochs + 1):
        model.train()
        sums = np.zeros(2)
        for idx in torch.randperm(len(x)).split(C.BATCH_SIZE):
            opt.zero_grad(set_to_none=True)
            out, pout = model(x[idx], ctx[idx], lp[idx])
            loss = ce(out, y[idx].long())
            class_loss = loss.item()
            if pout is not None:
                m = torch.isfinite(ph[idx])
                if m.any():
                    loss = loss + PHASE_WEIGHT * ce_phase(pout[m], ph[idx][m].long())
            loss.backward()
            opt.step()
            sums += np.array([class_loss, loss.item()]) * len(idx)
        score = np.nan
        if validation is not None:
            model.eval()
            with torch.no_grad():
                score = ce(model(xv, cv, lv)[0], yv.long()).item()
            if score < best - 1e-5:
                best, best_epoch = score, epoch
        if history is not None:
            history.append({"epoch": epoch, "train_loss": sums[0] / len(x), "train_total_loss": sums[1] / len(x),
                            "validation_loss": score})
        if validation is not None and epoch - best_epoch >= patience:
            break
    model.eval()
    return model, best_epoch, best


def prepare(task, ex, x, fit_mask, rows, flags, scaler=None):
    """Inputs and targets for `rows`, with context made from fit_mask. scaler: (mean, sd) of the context features,
    from the fit rows (computed here when None)."""
    k = n_classes(task)
    y, _ = make_target(task, ex, fit_mask)
    ctx, lp, _ = context_features(task, ex, fit_mask, y)
    if scaler is None:
        fit_rows = fit_mask & np.isfinite(y)
        scaler = (ctx[fit_rows].mean(0), ctx[fit_rows].std(0) + 1e-6)
    ctx = (ctx - scaler[0]) / scaler[1]
    if not flags["context"]:
        ctx = np.zeros((len(ex), 0), np.float32)
    if not flags["prior"]:
        lp = np.zeros_like(lp)
    phase = ex.phase.map({p: i for i, p in enumerate(PHASES)}).to_numpy(float)
    return (x[rows], ctx[rows], lp[rows], y[rows], phase[rows]), y, scaler


def class_weights(y, k):
    counts = np.bincount(y.astype(int), minlength=k).astype(float)
    return np.where(counts > 0, counts.sum() / (k * np.maximum(counts, 1)), 0.0)


def run(task, ex, w, n_folds, flags, name):
    k = n_classes(task)
    x, _ = windows(w)
    rows = []
    tdir = C.RESULTS / "tuning" / "temporal" / task; tdir.mkdir(parents=True, exist_ok=True)
    for fold, train, test, inner in folds("temporal", n_folds):
        results = []
        for s in (CNN_GRID if flags.get("arch") == "cnn" else GRID):
            losses, epochs = [], []
            for itr, iva in inner:
                y, _ = make_target(task, ex, itr)
                a, b = itr & np.isfinite(y), iva & np.isfinite(y)
                tr_data, _, scaler = prepare(task, ex, x, itr, a, flags)
                va_data, _, _ = prepare(task, ex, x, itr, b, flags, scaler)
                _, ep, loss = fit(tr_data, k, s, flags, C.SEEDS[0], C.MAX_EPOCHS, class_weights(tr_data[3], k),
                                  validation=va_data)
                losses.append(loss); epochs.append(ep)
            results.append((np.mean(losses), int(np.median(epochs)), s))
        loss, epoch, best = min(results, key=lambda r: r[0])
        (tdir / f"{name}_w{w}_fold{fold}.json").write_text(json.dumps(
            {"settings": best, "epochs": epoch, "validation_score": -float(loss), "higher_is_better": True}))
        y, _ = make_target(task, ex, train)
        a = train & np.isfinite(y)
        tr_data, _, scaler = prepare(task, ex, x, train, a, flags)
        te_data, _, _ = prepare(task, ex, x, train, test, flags, scaler)
        for seed in C.SEEDS:
            m, _, _ = fit(tr_data, k, best, flags, seed, epoch, class_weights(tr_data[3], k))
            with torch.no_grad():
                prob = torch.softmax(m(*tensors(*te_data[:3]))[0], dim=1).numpy()
            d = pd.DataFrame({"row": np.flatnonzero(test), "fold": fold, "window": w, "seed": seed,
                              "pred": prob.argmax(1).astype(float)})
            for c in range(k):
                d[f"prob_{c}"] = prob[:, c]
            rows.append(d)
        print(f"  {name} {task} {w}d fold {fold}: {best}, epochs={epoch}, val loss {loss:.3f}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="*", default=CLASSIFICATION_TASKS + ["phase", "lh_surge_11", "lh_surge_25"])
    ap.add_argument("--windows", nargs="*", type=int, default=WINDOWS)
    ap.add_argument("--folds", type=int, default=None)
    ap.add_argument("--arch", choices=["gru", "cnn"], default="gru", help="encoder: gru (GRU+) or cnn (CNN+)")
    for f in ("prior", "context", "phase"):
        ap.add_argument(f"--no-{f}", action="store_true", help=f"ablation: without the {f} change")
    a = ap.parse_args()
    flags = {"prior": not a.no_prior, "context": not a.no_context, "phase": not a.no_phase}
    off = [f for f, on in flags.items() if not on]
    name = ("cnn_plus" if a.arch == "cnn" else "gru_plus") + "".join(f"__no{f}" for f in off)
    flags["arch"] = a.arch
    ex = examples()
    for task in a.tasks:
        fl = {**flags, "phase": flags["phase"] and task != "phase"}     # phase task: the aux head would repeat it
        rows = []
        for w in a.windows:
            rows += run(task, ex, w, a.folds, fl, name)
        save_predictions("temporal", task, name, rows)
        print(f"{name}: {task} done", flush=True)


if __name__ == "__main__":
    main()
