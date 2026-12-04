#!/bin/bash
# Positive control: predict Mira's 4 menstrual phases from the same inputs as the hormone tasks.
# Run from the repository root:   bash positive_control/run_positive_control.sh
# Needs the inputs from step 1 (preprocess.build_model_inputs) and the baselines (step 3).
# Set PYTHON to choose the interpreter. Logs go to results/logs/.
set -euo pipefail
PY=${PYTHON:-python}
mkdir -p results/logs

# 1. All four deep models on phase, all windows, all modalities (the GRU is also run by run_all.sh; rerunning it
#    gives the same predictions, so it is skipped if its file exists)
for m in cnn cnn_md gru gru_md; do
  if [ "$m" = gru ] && [ -f results/predictions/temporal/phase/gru.csv ]; then continue; fi
  $PY -m models.train_deep --model $m --tasks phase | tee results/logs/pc_deep_$m.log
done

# 2. Which inputs carry the phase signal: the GRU with inputs removed (window = the one the full GRU chose)
for ab in no_calendar wearables_only fitbit_only no_fitbit no_glucose no_symptoms; do
  $PY -m models.train_ablations --model gru --ablation $ab --tasks phase | tee results/logs/pc_ablation_$ab.log
done

# 3. Tables and figure
$PY -m positive_control.summarize | tee results/logs/pc_summary.log
