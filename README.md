# Beyond Phase Tracking: Predicting Menstrual Hormone Levels from Multimodal Wearable Signals

Code for our CS230 (Stanford, Fall 2026) project. We estimate same-day urinary luteinizing hormone (LH) and
estrone-3-glucuronide (E3G) from Fitbit, continuous glucose monitor, and symptom-diary data in the mcPHASES dataset, as
regression and classification tasks, and compare 1D CNNs and GRUs (with modality dropout, and CNN+ / GRU+, which learn
a correction to a personalized calendar baseline) with linear models, TabPFN, and cycle-day and participant baselines.

Authors: Tanya Bhatia, Ayeeshi Poosarla, Zhiyong Xia.

## Data

mcPHASES v1.0.0 is a restricted-access dataset on PhysioNet (https://doi.org/10.13026/zx6a-2c81). Access requires a
PhysioNet account and signing its data use agreement; the data cannot be redistributed, so this repository contains
code only. Download the dataset and pass its folder to `run_all.sh`. All derived data and outputs are written to
`data/` and `results/`, which are git-ignored.

## Setup

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

## Reproducing the results

    bash run_all.sh /path/to/mcphases-1.0.0

runs every step in order (each step can also be run on its own with `python -m <module>` from the repository root):

| Step | Module | What it does |
|---|---|---|
| 1 | `preprocess.build_model_inputs` | cleaning, 29 daily features, days since period, windows of 7-28 days, targets |
| 2 | `splits.make_folds` | five temporal folds (test days 41-50, ..., 81-90) with two inner splits for tuning |
| 3 | `baselines.run_baselines` | calendar, person's median, personalized calendar |
| 4 | `models.train_linear` | ridge / logistic regression, nested tuning, shuffled-label check |
| 5 | `models.train_deep --model {cnn,gru,cnn_md,gru_md}` | 1D CNN and GRU, with and without modality dropout |
| 6 | `models.train_ablations` | the best deep model retrained without one input stream |
| 7 | `models.train_tabpfn`, `models.rebalance_tabpfn` | TabPFN v2 regression (GPU recommended) |
| 8 | `classification.*` | CNN+ / GRU+, their ensemble, TabPFN classification |
| 9 | `positive_control/`, `models.loss_curves`, `models.summarize_tuning` | Mira phase positive control, training curves, chosen hyperparameters |
| 10 | `evaluation.*`, `classification.evaluate_classification` | bootstrap CIs, Holm-corrected comparisons, deep vs linear, regular vs irregular cycles |
| 11 | `figures.*` | report figures |

All settings (windows, hyperparameter grids, thresholds, seeds) are in `common/config.py`; task definitions are in
`common/tasks.py`. TabPFN steps are skipped unless `TABPFN_DEVICE` (regression) or `TABPFN_CKPT` (path to a TabPFN v2
classifier checkpoint) is set.

## Layout

    common/            configuration, data loading, folds, metrics, task definitions
    preprocess/        raw mcPHASES -> daily table -> model inputs
    splits/            temporal folds
    baselines/         non-learned baselines
    models/            linear models, 1D CNN / GRU, TabPFN, ablations, loss curves
    classification/    CNN+ / GRU+, person-context features, ensemble, classification evaluation
    evaluation/        evaluation and statistical comparisons
    positive_control/  Mira phase as a positive control
    figures/           figures in the report
