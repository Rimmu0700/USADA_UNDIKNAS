# ============================================================
# config.py — Konfigurasi Usada Detect
# Arsitektur: EfficientNetV2-B0 + VMamba-Tiny + DSSF
# ============================================================

import os

# ── Path ─────────────────────────────────────────────────────
BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
DATASET_SOURCE   = os.path.join(BASE_DIR, "dataset_source")
DATASET_AUG      = os.path.join(BASE_DIR, "dataset_augmented")
MODEL_DIR        = os.path.join(BASE_DIR, "models")
LOG_DIR          = os.path.join(BASE_DIR, "logs")
STATIC_UPLOAD    = os.path.join(BASE_DIR, "static", "uploads")
STATIC_RESULT    = os.path.join(BASE_DIR, "static", "results")

# ── Spesies tanaman ──────────────────────────────────────────
SPECIES = [
    "Bangle", "Binahong", "Buni", "Dadap", "Daun_Komprei",
    "Daun_Sendok", "Daun_Tulak", "Gandarusa", "Isen_Barak",
    "Isen_Putih", "Jahe", "Jempiring_Alas", "Jonghe",
    "Kapulaga", "Kayu_Manis", "Lempuyang", "Sembung",
    "Sirih", "Temu", "Temu_Kunci"
]

SPECIES_INFO = {
    "Bangle":         {"latin": "Zingiber purpureum",     "khasiat": "Pereda demam, anti-inflamasi"},
    "Binahong":       {"latin": "Anredera cordifolia",    "khasiat": "Penyembuh luka, antioksidan"},
    "Buni":           {"latin": "Antidesma bunius",       "khasiat": "Antioksidan, penurun tekanan darah"},
    "Dadap":          {"latin": "Erythrina variegata",    "khasiat": "Sedatif ringan, penurun panas"},
    "Daun_Komprei":   {"latin": "Symphytum officinale",   "khasiat": "Penyembuh tulang, anti-inflamasi"},
    "Daun_Sendok":    {"latin": "Plantago major",         "khasiat": "Ekspektoran, luka bakar"},
    "Daun_Tulak":     {"latin": "Lannea coromandelica",   "khasiat": "Antiseptik, pereda nyeri"},
    "Gandarusa":      {"latin": "Justicia gendarussa",    "khasiat": "Anti-rematik, kontrasepsi alami"},
    "Isen_Barak":     {"latin": "Piper retrofractum",     "khasiat": "Penghangat badan, tonikum"},
    "Isen_Putih":     {"latin": "Piper cubeba",           "khasiat": "Antiseptik saluran napas"},
    "Jahe":           {"latin": "Zingiber officinale",    "khasiat": "Anti-mual, anti-inflamasi"},
    "Jempiring_Alas": {"latin": "Gardenia jasminoides",  "khasiat": "Penenang, antipiretik"},
    "Jonghe":         {"latin": "Cananga odorata",        "khasiat": "Antispasmodik, aromaterapi"},
    "Kapulaga":       {"latin": "Elettaria cardamomum",   "khasiat": "Pencernaan, antibakteri"},
    "Kayu_Manis":     {"latin": "Cinnamomum verum",       "khasiat": "Antidiabetes, antioksidan"},
    "Lempuyang":      {"latin": "Zingiber zerumbet",      "khasiat": "Anti-inflamasi, antifungi"},
    "Sembung":        {"latin": "Blumea balsamifera",     "khasiat": "Ekspektoran, antirematik"},
    "Sirih":          {"latin": "Piper betle",            "khasiat": "Antiseptik, antioksidan"},
    "Temu":           {"latin": "Curcuma zedoaria",       "khasiat": "Hepatoprotektor, antioksidan"},
    "Temu_Kunci":     {"latin": "Boesenbergia rotunda",   "khasiat": "Antifungi, pencernaan"},
}

NUM_CLASSES = len(SPECIES)   # 20

# ── Image ─────────────────────────────────────────────────────
IMG_SIZE = 224
MEAN     = [0.485, 0.456, 0.406]
STD      = [0.229, 0.224, 0.225]

# ── Augmentasi ───────────────────────────────────────────────
AUGMENT_FACTOR = 15
TRAIN_SPLIT    = 0.70
VAL_SPLIT      = 0.15
TEST_SPLIT     = 0.15

# ── Training ─────────────────────────────────────────────────
BATCH_SIZE       = 4
GRAD_ACCUM_STEPS = 8
NUM_WORKERS      = 2
PIN_MEMORY       = True

# ── Learning rate ────────────────────────────────────────────
LR            = 1e-4
LR_BACKBONE   = 1e-5
WEIGHT_DECAY  = 1e-4

# ── Progressive fine-tuning ───────────────────────────────────
EPOCHS_STAGE1 = 20
EPOCHS_STAGE2 = 15
EPOCHS_STAGE3 = 15

# ── Regularisasi ────────────────────────────────────────────
LABEL_SMOOTHING = 0.1

# ── Scheduler ────────────────────────────────────────────────
T_MAX   = 10
ETA_MIN = 1e-6

# ── VMamba-Tiny ───────────────────────────────────────────────
VMAMBA_DEPTHS = [2, 2, 4, 2]
VMAMBA_DIMS   = [96, 192, 384, 768]
VMAMBA_D_STATE = 8
VMAMBA_EXPAND  = 2

# ── DualBranchSSF ────────────────────────────────────────────
DSSF_EMBED_DIM = 512
DSSF_NUM_HEADS = 8

# ── Test-Time Augmentation ───────────────────────────────────
TTA_ENABLED = True
TTA_STEPS   = 5

# ── Gradient checkpointing ───────────────────────────────────
USE_GRAD_CKPT = True

# ── Output paths ─────────────────────────────────────────────
MODEL_PATH       = os.path.join(MODEL_DIR, "usada_best_model.pth")
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, "class_names.json")
HISTORY_PATH     = os.path.join(MODEL_DIR, "training_history.json")
EVAL_REPORT_PATH = os.path.join(MODEL_DIR, "eval_report.txt")
CONFMAT_PATH     = os.path.join(MODEL_DIR, "confusion_matrix.png")
TSNE_PATH        = os.path.join(MODEL_DIR, "tsne.png")
SHAP_PATH        = os.path.join(MODEL_DIR, "shap_summary.png")

# ── Device ───────────────────────────────────────────────────
import torch
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ═════════════════════════════════════════════════════════════
# Alias untuk kompatibilitas augment_pipeline.py
# (jangan hapus blok ini)
# ═════════════════════════════════════════════════════════════
SOURCE_DATASET_DIR = DATASET_SOURCE
DATASET_AUGMENTED  = DATASET_AUG

TRAIN_DIR    = os.path.join(DATASET_AUG, "train")
VAL_DIR      = os.path.join(DATASET_AUG, "val")
TEST_DIR     = os.path.join(DATASET_AUG, "test")

TRAIN_RATIO  = TRAIN_SPLIT    # 0.70
VAL_RATIO    = VAL_SPLIT      # 0.15
TEST_RATIO   = TEST_SPLIT     # 0.15

AUGMENT_SEED = 42
IMAGE_SIZE   = IMG_SIZE       # 224

# Format TANPA titik — augment_pipeline memakai f.suffix.lstrip('.')
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp", "bmp"}