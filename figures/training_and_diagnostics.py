"""Training and diagnostic figures and tables: compact loss curves, input ablations, LH-surge ROC / precision-recall,
and confusion matrices.

    python -m figures.training_and_diagnostics      (from the repository root; after models.loss_curves and evaluation.evaluate)

Reads saved results only (no training):
  results/tables/loss_curves_temporal.csv   training / validation loss per epoch (early stopping switched off)
  results/tables/temporal_summary.csv       test scores of each task's model and its input ablations
Writes results/figures/ (figures, ablations.csv, ablations_table.tex, numbers_training_and_diagnostics.md).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
INK, GRID, TRAIN, VAL, REFIT = "#222222", "#e6e6e6", "#222222", "#1f5fbf", "#c0392b"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 7.5, "axes.linewidth": 0.6, "axes.edgecolor": INK})
NAME = {"gru_md": "GRU + MD", "gru": "GRU", "cnn_md": "1D CNN + MD"}

# ---------------------------------------------------------------- compact loss curves
lc = pd.read_csv(ROOT / "results" / "tables" / "loss_curves_temporal.csv")
PANELS = [("lh_level", "LH level"), ("e3g_trend7", "E3G 7-day mean"), ("lh_surge", "LH surge (classification)"),
          ("phase", "Mira phase (classification)")]
fig, axes = plt.subplots(1, 4, figsize=(6.4, 1.85), gridspec_kw={"wspace": 0.38})
lines = []
for ax, (task, title) in zip(axes, PANELS):
    d = lc[lc.task == task]
    model = d.model.iloc[0]
    for _, f in d.groupby("fold"):
        ax.plot(f.epoch, f.train_loss, color=TRAIN, lw=0.4, alpha=0.25)
        ax.plot(f.epoch, f.validation_loss, color=VAL, lw=0.4, alpha=0.25)
    m = d.groupby("epoch")[["train_loss", "validation_loss"]].mean()
    ax.plot(m.index, m.train_loss, color=TRAIN, lw=1.4, label="Training")
    ax.plot(m.index, m.validation_loss, color=VAL, lw=1.4, label="Validation")
    refit = d.epochs_used_in_refit.median()
    ax.axvline(refit, color=REFIT, lw=0.8, ls="--", label="Epochs used in refit")
    vmin = m.validation_loss.idxmin()
    lines.append(f"{title} ({NAME[model]}): mean validation loss lowest at epoch {vmin}, "
                 f"{m.validation_loss.min():.2f} (epoch 1: {m.validation_loss.iloc[0]:.2f}, epoch {int(m.index.max())}: "
                 f"{m.validation_loss.iloc[-1]:.2f}); training loss {m.train_loss.iloc[0]:.2f} -> {m.train_loss.iloc[-1]:.2f}; "
                 f"refit epochs (median over folds) {refit:g}")
    ax.set_title(f"{title}\n{NAME[model]}", fontsize=7.2, pad=3)
    ax.set_xlabel("Epoch", fontsize=7)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=6.5)
axes[0].set_ylabel("Loss", fontsize=7)
h, lab = axes[0].get_legend_handles_labels()
fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.04))
fig.subplots_adjust(left=0.07, right=0.99, top=0.72, bottom=0.2)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig_loss_compact.{ext}", dpi=300)
plt.close(fig)

# ---------------------------------------------------------------- input ablations
s = pd.read_csv(ROOT / "results" / "tables" / "temporal_summary.csv")
ABL = [("", "All inputs"), ("__no_fitbit", "No Fitbit"), ("__no_glucose", "No glucose"),
       ("__no_symptoms", "No symptoms"), ("__no_calendar", "No days since period"),
       ("__wearables_only", "Wearables only")]
TASKS = [("lh_level", "gru_md", "within_person_spearman", "LH level (Spearman)"),
         ("e3g_level", "gru_md", "within_person_spearman", "E3G level (Spearman)"),
         ("lh_level_rel", "gru_md", "within_person_spearman", "LH level, relative (Spearman)"),
         ("lh_surge", "gru_md", "balanced_accuracy", "LH surge (bal. acc.)"),
         ("lh_tertile_rel", "gru_md", "balanced_accuracy", "LH low / mid / high, relative (bal. acc.)"),
         ("phase", "gru", "balanced_accuracy", "Mira phase (bal. acc.)")]
rows = []
for task, model, metric, label in TASKS:
    row = {"task": label, "model": NAME[model]}
    for suf, name in ABL:
        r = s[(s.task == task) & (s.model == model + suf)]
        row[name] = (f"{r[metric].iloc[0]:.2f} {r[metric + '_ci'].iloc[0]}" if len(r) else "")
    rows.append(row)
ab = pd.DataFrame(rows)
ab.to_csv(OUT / "ablations.csv", index=False)
tex = ["\\begin{table}[t]", "\\centering", "\\small",
       "\\caption{Input ablations: the model retrained without one input stream (test scores, 95\\% CI in the CSV). "
       "Descriptive; settings re-tuned for each ablation.}", "\\label{tab:ablations}",
       "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{ll" + "c" * len(ABL) + "}", "\\toprule",
       "Task & Model & " + " & ".join(n for _, n in ABL) + " \\\\", "\\midrule"]
for _, r in ab.iterrows():
    tex.append(f"{r.task} & {r.model} & " + " & ".join(r[n].split(" ")[0] if r[n] else "--" for _, n in ABL) + " \\\\")
tex += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
(OUT / "ablations_table.tex").write_text("\n".join(tex) + "\n")
(OUT / "numbers_training_and_diagnostics.md").write_text(
    "# Numbers: loss curves and ablations (generated by figures.training_and_diagnostics)\n\n" + "\n".join(f"- {l}" for l in lines)
    + "\n\nAblations (test score with 95% CI):\n\n" + ab.to_string(index=False) + "\n")
print("\n".join(lines)); print(ab.to_string(index=False))

# ---------------------------------------------------------------- LH surge ROC / PR, and confusion matrices (GRU + MD)
import sys  # noqa: E402
import numpy as np  # noqa: E402
sys.path.insert(0, str(ROOT))
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve  # noqa: E402
from common.data import examples  # noqa: E402
from evaluation.evaluate import average_seeds, chosen_window, with_targets  # noqa: E402

ex = examples()


def cls_preds(task, model):
    p = pd.read_csv(ROOT / "results" / "predictions" / "temporal" / task / f"{model}.csv")
    if "window" in p:
        p = p[p.window == chosen_window("temporal", task, model, sorted(p.window.unique()))]
    return average_seeds(with_targets(p, task, "temporal", ex), "classification")


COLS = {"calendar": ("Calendar", "#b0b0b0"), "person_calendar": ("Personalized calendar", "#6b6b6b"),
        "linear": ("Logistic regression", "#2a9d8f"), "gru": ("GRU", "#8fb4e8"), "gru_md": ("GRU + MD", "#1f5fbf")}
fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.4), gridspec_kw={"wspace": 0.35})
surge_lines = []
for m, (name, col) in COLS.items():
    d = cls_preds("lh_surge", m)
    y, s_ = d.y.astype(int).to_numpy(), d.prob_1.to_numpy()
    fpr, tpr, _ = roc_curve(y, s_); pr, rc, _ = precision_recall_curve(y, s_)
    a, ap = auc(fpr, tpr), average_precision_score(y, s_)
    yh = d.pred.astype(int).to_numpy()
    sens, spec = (yh[y == 1] == 1).mean(), (yh[y == 0] == 0).mean()
    prec = (y[yh == 1] == 1).mean() if (yh == 1).any() else np.nan
    surge_lines.append(f"LH surge, {name}: AUC {a:.2f}, average precision {ap:.2f}; at the balanced decision rule: "
                       f"sensitivity {sens:.2f}, specificity {spec:.2f}, precision {prec:.2f}, flagged {(yh == 1).mean():.0%} of days")
    axes[0].plot(fpr, tpr, color=col, lw=1.4, label=f"{name} (AUC {a:.2f})")
    axes[1].plot(rc, pr, color=col, lw=1.4, label=f"{name} (AP {ap:.2f})")
base = y.mean()
axes[0].plot([0, 1], [0, 1], color="#aaaaaa", lw=0.6, ls=":")
axes[1].axhline(base, color="#aaaaaa", lw=0.6, ls=":")
axes[1].text(0.98, base - 0.012, f"chance (surge rate {base:.1%})", ha="right", va="top", fontsize=6, color="#777777")
axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall", ylim=(0, 0.5))
for ax in axes:
    ax.legend(frameon=False, fontsize=6, loc="lower right" if ax is axes[0] else "upper right")
    ax.grid(color=GRID, lw=0.5); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=6.5)
    ax.title.set_fontsize(7.5); ax.xaxis.label.set_fontsize(7); ax.yaxis.label.set_fontsize(7)
fig.subplots_adjust(left=0.1, right=0.99, top=0.88, bottom=0.2)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig_surge_roc_pr.{ext}", dpi=300)
plt.close(fig)

CM = [("lh_surge", ["no surge", "surge"], "LH surge"), ("e3g_tertile", ["low", "mid", "high"], "E3G low / mid / high"),
      ("lh_tertile_rel", ["low", "mid", "high"], "LH low / mid / high, rel."),
      ("phase", ["menstrual", "follicular", "fertility", "luteal"], "Mira phase")]
fig, axes = plt.subplots(1, 4, figsize=(6.4, 1.9), gridspec_kw={"wspace": 0.55, "width_ratios": [2, 3, 3, 4]})
cm_lines = []
for ax, (task, labels, title) in zip(axes, CM):
    d = cls_preds(task, "gru_md")
    k = len(labels)
    cm = np.zeros((k, k))
    for a_, b_ in zip(d.y.astype(int), d.pred.astype(int)):
        cm[a_, b_] += 1
    rown = cm / cm.sum(1, keepdims=True)
    ax.imshow(rown, cmap="Blues", vmin=0, vmax=1)
    for i in range(k):
        for j in range(k):
            ax.text(j, i, f"{rown[i, j]:.2f}", ha="center", va="center", fontsize=5.8,
                    color="white" if rown[i, j] > 0.55 else INK)
    ax.set_xticks(range(k), labels, rotation=45, ha="right", fontsize=5.8)
    ax.set_yticks(range(k), labels, fontsize=5.8)
    ax.set_title(title, fontsize=7, pad=3)
    ax.set_xlabel("Predicted", fontsize=6.5)
    cm_lines.append(f"Confusion (GRU + MD), {title}: recall per true class " +
                    ", ".join(f"{l} {rown[i, i]:.2f}" for i, l in enumerate(labels)))
axes[0].set_ylabel("True", fontsize=6.5)
fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.33)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig_confusion_matrices.{ext}", dpi=300)
plt.close(fig)
with open(OUT / "numbers_training_and_diagnostics.md", "a") as fh:
    fh.write("\n## LH surge ROC / PR and confusion matrices\n\n" + "\n".join(f"- {l}" for l in surge_lines + cm_lines) + "\n")
print("\n".join(surge_lines + cm_lines))
