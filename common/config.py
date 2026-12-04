"""Every setting of the experiments in one place. Change a value here, never inside a script."""
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]                     # repository root
DATA_DIR_DEFAULT = HERE / "data" / "raw"                       # raw mcPHASES v1.0.0 CSVs from PhysioNet (restricted; never commit)
PREPROCESS = HERE / "preprocess"                               # preprocess_cs230.py: cleaning and the 29 daily features
DATA = HERE / "data"                                           # derived data (participant-level: never commit)
RESULTS = HERE / "results"

# inputs
WINDOWS = [7, 10, 14, 20, 28]
CYCLE_DAY_CAP = 38
PERIOD_FLOW_MIN = 2                                            # flow >= 2 ("Light") counts as bleeding
PERIOD_FREE_DAYS = 2                                           # days of flow 0-1 before a new period
PERIOD_MAX_DAYS = 10                                           # bleeding within 10 days of a start is the same period (Clue, Li K 2020)

# targets
LH_SURGE = 15.0                                                # mIU/mL
LH_SURGE_CHECKS = [11.0, 25.0]
TREND_DAYS, TREND_MIN_DAYS = 7, 4                              #,
SEVERITY_QUANTILES = (0.5, 0.9)                                # low / moderate / high: Zhiyong's cutoffs (training median, 90th pct)
N_BINS = 3                                                     #, tertiles

# evaluation
TEST_BLOCK = 10                                                #,
N_OUTER_FOLDS = 5                                              #: test days 41-50 ... 81-90
N_INNER_SPLITS = 2
LOSO_N_VALIDATION = 8
N_BOOTSTRAP = 2000
N_NULL = 20
SEEDS = [0, 1, 2]

# deep learning; learning rate and batch size from the team's earlier code (Zhiyong Xia)
LEARNING_RATE = 2e-3
BATCH_SIZE = 128
MAX_EPOCHS = 200
PATIENCE = 10
CNN_GRID = [{"channels": c, "dropout": d, "weight_decay": w} for c in (16, 32) for d in (0.1, 0.3) for w in (0.0, 1e-4)]
GRU_GRID = [{"hidden": h, "dropout": d, "weight_decay": 1e-4} for h in (16, 24, 48) for d in (0.1, 0.3)]
MODALITY_DROPOUT_GRID = [0.1, 0.2, 0.3]
TABPFN_GRID = [{"components": c, "context": n} for c in (32, 48) for n in (512, 1024)]
RIDGE_ALPHAS = [0.1, 1, 10, 100, 1000]
LOGISTIC_C = [0.001, 0.01, 0.1, 1.0]
