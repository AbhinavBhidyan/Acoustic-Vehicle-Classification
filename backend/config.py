import os
import torch

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR           = os.path.dirname(os.path.abspath(__file__))
RAW_DATA_DIR       = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
FEATURES_DIR       = os.path.join(BASE_DIR, "data", "features")
CHECKPOINT_DIR     = os.path.join(BASE_DIR, "checkpoints")
LOGS_DIR           = os.path.join(BASE_DIR, "logs")
OUTPUTS_DIR        = os.path.join(BASE_DIR, "outputs")

CONFUSION_MATRIX_DIR = os.path.join(OUTPUTS_DIR, "confusion_matrix")
ROC_DIR              = os.path.join(OUTPUTS_DIR, "roc")
PLOTS_DIR            = os.path.join(OUTPUTS_DIR, "plots")

# ── Audio ─────────────────────────────────────────────────────────────────────
DATASET_PATH   = RAW_DATA_DIR
AUDIO_DURATION = 3.0
SAMPLE_RATE    = 22050
DURATION       = AUDIO_DURATION
NUM_SAMPLES    = int(SAMPLE_RATE * DURATION)
MONO           = True
N_FFT          = 2048
HOP_LENGTH     = 512
N_MELS         = 128
MFCC_COUNT     = 40
N_MFCC         = MFCC_COUNT

# ── Training ──────────────────────────────────────────────────────────────────
BATCH_SIZE             = 128
LEARNING_RATE          = 0.0005   # Reduced from 0.001 for stability
LR                     = LEARNING_RATE
NUM_EPOCHS             = 50
EPOCHS                 = NUM_EPOCHS
EARLY_STOPPING_PATIENCE = 15      # Tighter patience — stops faster if stuck
SEED                   = 42

# ── Classes ───────────────────────────────────────────────────────────────────
CLASS_NAMES = ['bicycle', 'motorcycle', 'car', 'bus', 'truck', 'tram']
CLASSES     = CLASS_NAMES

# ── Model architecture ────────────────────────────────────────────────────────
USE_ATTENTION  = False   # Gated fusion (ablation winner)
BASE_CHANNELS  = 16
HANDCRAFTED_DIM = 260
AUGMENT_FACTOR  = 1      # Row-duplication disabled — RFS handles oversampling

# ── Loss ──────────────────────────────────────────────────────────────────────
# Primary loss: ClassBalancedFocalLoss (stable, no NaN risk)
# LDAM and BalancedSoftmax available as alternatives via LOSS_TYPE.
LOSS_TYPE = "ClassBalancedFocal"   # Options: ClassBalancedFocal | LDAM | BalancedSoftmax | CrossEntropy
GAMMA     = 2.0    # Focal modulation exponent
BETA      = 0.9999 # Effective-number beta (higher = stronger minority weighting)
LDAM_S    = 15.0   # LDAM scale factor (reduced from 30 → prevents saturation)
LDAM_MAX_M = 0.5   # LDAM max margin

# Disabled — SupCon caused NaN losses; removed entirely
USE_COMBINED_LOSS = False
USE_SUPCON        = False

# ── Sampling ──────────────────────────────────────────────────────────────────
USE_WEIGHTED_SAMPLER = False   # Legacy — superseded by RFS
USE_RFS              = True    # Repeat Factor Sampler (Lin et al., ICCV 2019)
# RFS_T must exceed the majority class frequency to force oversampling of
# minority classes.  Car ≈ 83% of training data → t=0.1 gives bicycle
# repeat factor = sqrt(0.1 / 0.023) ≈ 2.1x, car = 1.0x (no oversampling).
RFS_T                = 0.1    # RFS frequency threshold (raised from 0.01)

# ── Augmentation ─────────────────────────────────────────────────────────────
AUGMENTATION_PROBABILITY = 0.5
STRONG_AUGMENT           = True
USE_CAA                  = True    # Class-Aware Augmentation probabilities
USE_FREQUENCY_EQUALIZATION = True
USE_PITCH_SHIFT          = True
USE_TIME_STRETCH         = True
USE_MIXUP_MINORITY       = True
MINORITY_CLASSES         = ['bicycle', 'bus', 'truck']
SECONDARY_MINORITY       = ['motorcycle', 'tram']

# ── Threshold optimisation ────────────────────────────────────────────────────
USE_THRESHOLD_OPT    = True
THRESHOLD_OPT_METRIC = "f1"

# ── Checkpoint metric ─────────────────────────────────────────────────────────
# Save best model by weighted F1, not accuracy, so minority classes matter.
CHECKPOINT_METRIC = "weighted_f1"  # Options: weighted_f1 | accuracy | macro_f1

# ── Backward-compatibility flags ─────────────────────────────────────────────
USE_CRT            = False
CRT_EPOCHS         = 15
USE_MULTI_SCALE    = False
USE_SLIDING_WINDOW = False
USE_LDAM_C         = 1.0
USE_LDAM           = (LOSS_TYPE == "LDAM")
USE_BALANCED_SOFTMAX = (LOSS_TYPE == "BalancedSoftmax")

# ── Device ────────────────────────────────────────────────────────────────────
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")
