#!/bin/bash
# Reproduce every reported result, in order, from the repository root.
#   bash run_all.sh /path/to/mcphases-1.0.0            (the raw mcPHASES v1.0.0 folder from PhysioNet)
# Outputs: data/ (derived inputs), results/predictions/, results/tuning/, results/tables/, results/figures/.
# Optional environment variables:
#   PYTHON          interpreter (default: python)
#   TABPFN_DEVICE   cuda (or cpu) to run the TabPFN regression models; skipped if unset (slow without a GPU)
#   TABPFN_CKPT     path to a local TabPFN v2 classifier checkpoint for the TabPFN classification models; skipped if unset
set -eo pipefail
PY=${PYTHON:-python}
RAW=${1:?usage: bash run_all.sh /path/to/mcphases-1.0.0}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
mkdir -p results/logs
log() { tee "results/logs/$1.log"; }

# 1-3. inputs, temporal folds, baselines
$PY -m preprocess.build_model_inputs --data-dir "$RAW" | log 01_inputs
$PY -m splits.make_folds | log 02_folds
$PY -m baselines.run_baselines | log 03_baselines

# 4. ridge / logistic regression (main tasks, surge-threshold checks, phase) and the severity grades
$PY -m models.train_linear | log 04_linear
$PY -m models.train_linear --tasks lh_severity e3g_severity | log 04_linear_severity

# 5. 1D CNN and GRU, with and without modality dropout
for m in cnn gru cnn_md gru_md; do
  $PY -m models.train_deep --model $m | log 05_deep_$m
  $PY -m models.train_deep --model $m --tasks lh_severity e3g_severity lh_surge_11 lh_surge_25 | log 05_deep_${m}_extra
done
$PY -m models.choose_best_deep --write | log 05_best_deep

# 6. input ablations of each task's best deep model
for ab in no_fitbit no_glucose no_symptoms no_calendar wearables_only; do
  $PY -m models.train_ablations --model best --ablation $ab | log 06_ablation_$ab
done

# 7. TabPFN v2 (regression), then the balanced class decision for any TabPFN predictions saved without it
if [ -n "${TABPFN_DEVICE:-}" ]; then $PY -m models.train_tabpfn --device "$TABPFN_DEVICE" | log 07_tabpfn; fi
$PY -m models.rebalance_tabpfn | log 07_rebalance_tabpfn

# 8. CNN+ and GRU+ (correction of the personalized calendar), their ensemble, and the TabPFN classifier
CLS="lh_surge e3g_tertile lh_tertile_rel e3g_tertile_rel lh_severity e3g_severity lh_surge_11 lh_surge_25 phase"
$PY -m classification.train_gru_plus --tasks $CLS | log 08_gru_plus
$PY -m classification.train_gru_plus --arch cnn --tasks $CLS | log 08_cnn_plus
if [ -n "${TABPFN_CKPT:-}" ]; then $PY -m classification.train_tabpfn --checkpoint "$TABPFN_CKPT" --tasks $CLS | log 08_tabpfn_cls; fi
$PY -m classification.ensemble | log 08_ensemble

# 9. positive control (Mira phase), loss curves, tuning summary
PYTHON=$PY bash positive_control/run_positive_control.sh
$PY -m models.loss_curves --epochs 80 | log 09_loss_curves            # 80 epochs, early stopping off
$PY -m models.loss_curves --tasks e3g_trend7 --epochs 60 | log 09_loss_curves_e3g_trend7
$PY -m models.summarize_tuning | log 09_tuning

# 10. evaluation: CIs, Holm-corrected comparisons, deep vs linear, cycle regularity, classification models
$PY -m evaluation.evaluate | log 10_evaluate
$PY -m evaluation.deep_vs_linear | log 10_deep_vs_linear
$PY -m evaluation.by_regularity | log 10_by_regularity
$PY -m classification.evaluate_classification | log 10_classification

# 11. figures
$PY -m figures.participant_timeline b | log 11_fig_timeline
$PY -m figures.error_analysis | log 11_fig_errors
$PY -m figures.training_and_diagnostics | log 11_fig_training
$PY -m figures.regularity_change | log 11_fig_regularity
