# Usada Detect — Sistem Deteksi Tanaman Obat Bali
### Versi 2.0 — UsadaVMamba: EfficientNetV2-B0 + VMamba-Tiny + DSSF + Grad-CAM + SHAP + t-SNE

---

## Daftar Isi

1. [Apa yang Berubah dari Versi Lama](#apa-yang-berubah-dari-versi-lama)
2. [Perbandingan Arsitektur](#perbandingan-arsitektur)
3. [Persyaratan Sistem](#persyaratan-sistem)
4. [Struktur Proyek](#struktur-proyek)
5. [Cara Instalasi](#cara-instalasi)
6. [Cara Menjalankan Pipeline Lengkap](#cara-menjalankan-pipeline-lengkap)
7. [Penjelasan Config](#penjelasan-config)
8. [Troubleshooting](#troubleshooting)

---

## Apa yang Berubah dari Versi Lama

### Ringkasan Perubahan

| Komponen | Versi Lama (v1) | Versi Baru (v2) | Alasan |
|---|---|---|---|
| Global backbone | Swin Transformer-Tiny | **VMamba-Tiny** | Kompleksitas O(N²) → O(N), lebih efisien |
| Mekanisme fusi | Cross-Attention Fusion | **Dual-branch SSF (DSSF)** | Selective gating dinamis, lebih novel untuk Scopus |
| XAI lokal | LIME | **SHAP GradientExplainer** | Berbasis Shapley values, lebih kuat secara matematis |
| Loss function | CrossEntropyLoss biasa | **LabelSmoothingCrossEntropy** | Mengurangi overconfidence pada dataset kecil |
| LR Scheduler | Tidak ada / manual | **CosineAnnealingWarmRestarts** | Menghindari local minima, konvergensi lebih stabil |
| Inference | Prediksi tunggal | **Test-Time Augmentation (TTA)** | Rata-rata 5 augmentasi → +1–2% akurasi tanpa training ulang |
| Memory GPU | Tidak dioptimasi | **Gradient Checkpointing** | Hemat VRAM ~30%, wajib untuk  4GB |
| Batch training | Batch langsung | **Gradient Accumulation (×8)** | Efektif batch 32 meskipun GPU VRAM terbatas |

---

### Detail Setiap Perubahan

#### 1. Swin Transformer → VMamba-Tiny

**Versi lama** menggunakan Swin Transformer-Tiny sebagai branch global. Swin menggunakan mekanisme self-attention dengan kompleksitas O(N²) terhadap jumlah patch, yang berarti semakin besar gambar, semakin berat komputasinya secara kuadrat.

**Versi baru** menggunakan VMamba-Tiny, backbone berbasis State Space Models (SSMs) yang memindai fitur gambar dari 4 arah (kiri-kanan, kanan-kiri, atas-bawah, bawah-atas) menggunakan mekanisme selective scanning. Kompleksitasnya adalah O(N) — linear terhadap jumlah token, bukan kuadrat.

Untuk paper Scopus: VMamba belum pernah digunakan pada klasifikasi tanaman obat Bali (celah riset yang bersih).

Referensi: Liu et al. (2024) — VMamba: Visual State Space Model. arXiv:2401.13260

---

#### 2. Cross-Attention Fusion → Dual-branch SSF (DSSF)

**Versi lama** menggunakan Cross-Attention standar dimana Swin Transformer berperan sebagai Query dan EfficientNetV2 berperan sebagai Key-Value. Mekanisme ini sudah umum digunakan dan kurang novelty untuk publikasi.

**Versi baru** menggunakan Dual-branch Selective State Fusion (DSSF) yang dirancang khusus untuk proyek ini:
- Kedua fitur (CNN lokal + VMamba global) diproyeksikan ke dimensi yang sama (512)
- Selective gate berbasis sigmoid belajar secara dinamis seberapa besar kontribusi CNN vs VMamba untuk setiap input
- Hasil gating difusikan dengan Hadamard product kemudian diproses dengan Multi-head Attention dan Feed-forward

DSSF belum ada di literatur Usada Bali — ini adalah novelty fusion mechanism yang dapat diklaim sebagai kontribusi utama paper.

---

#### 3. LIME → SHAP GradientExplainer

**Versi lama** menggunakan LIME (Local Interpretable Model-agnostic Explanations). LIME bekerja dengan membagi gambar menjadi superpixel dan menguji secara iteratif area mana yang paling penting — prosesnya lambat dan hasilnya tidak konsisten antar run.

**Versi baru** menggunakan SHAP GradientExplainer. SHAP didasarkan pada teori permainan kooperatif (Shapley values) sehingga atribusinya konsisten secara matematis. Untuk model deep learning, SHAP menggunakan informasi gradient — jauh lebih cepat dari LIME dan lebih stabil pada dataset kecil.

Keuntungan tambahan: SHAP menghasilkan summary plot yang bisa menunjukkan distribusi nilai atribusi per spesies — visualisasi yang lebih informatif untuk paper.

---

#### 4. Loss Function: CrossEntropy → Label Smoothing Cross Entropy

**Versi lama** menggunakan CrossEntropy standar. Pada dataset kecil, model cenderung menjadi terlalu percaya diri (overconfident) — memprediksi probabilitas mendekati 1.0 bahkan untuk contoh yang ambigu.

**Versi baru** menggunakan Label Smoothing dengan nilai 0.1. Ini berarti alih-alih target one-hot [0, 0, 1, 0, ...], model dilatih dengan target yang "dilembutkan" [0.005, 0.005, 0.90, 0.005, ...]. Hasilnya model lebih terkalibrasi dan generalisasi lebih baik ke data baru.

---

#### 5. Scheduler: Manual → CosineAnnealingWarmRestarts

**Versi lama** tidak memiliki scheduler LR yang eksplisit, atau menggunakan StepLR sederhana.

**Versi baru** menggunakan CosineAnnealingWarmRestarts dengan T_0=10. Learning rate turun mengikuti kurva cosinus dari LR_max ke LR_min, lalu restart. Setiap restart memberikan kesempatan model keluar dari local minima dan mengeksplorasi loss landscape yang berbeda.

---

#### 6. Inference: Prediksi Tunggal → Test-Time Augmentation (TTA)

**Versi lama** memprediksi dari satu versi foto yang diupload.

**Versi baru** menerapkan 5 augmentasi berbeda (center crop, horizontal flip, brightness, rotasi ringan, zoom ringan) pada foto yang sama, lalu merata-ratakan probabilitas dari kelima prediksi. TTA secara konsisten meningkatkan akurasi 1–2% tanpa perlu training ulang.

---

#### 7. Gradient Checkpointing & Gradient Accumulation

Dua teknik hemat memory baru yang wajib untuk  (4GB VRAM):

**Gradient Checkpointing** (`USE_GRAD_CKPT = True` di config): Alih-alih menyimpan semua activation selama forward pass, PyTorch hanya menyimpan checkpoint tertentu dan menghitung ulang sisanya saat backward pass. Hemat VRAM ~30% dengan trade-off waktu komputasi +15%.

**Gradient Accumulation** (`GRAD_ACCUM_STEPS = 8`): Karena batch size harus kecil (4) agar muat di VRAM 4GB, gradient diakumulasikan selama 8 step sebelum update optimizer. Ini mensimulasikan efektif batch size = 4 × 8 = 32.

---

## Perbandingan Arsitektur

```
VERSI LAMA (v1):
Input → EfficientNetV2-B0 + Swin-Tiny → Cross-Attention → Classifier
         (CNN lokal)       (Transformer)   (Query/KV)       (20 kelas)
XAI: Grad-CAM + LIME + t-SNE

VERSI BARU (v2 — UsadaVMamba):
Input → EfficientNetV2-B0 + VMamba-Tiny → DSSF → Classifier
         (CNN lokal)       (SSM global)    (Selective Gate + Attn)  (20 kelas)
XAI: Grad-CAM + SHAP GradientExplainer + t-SNE
Training: Label Smoothing + CosineWarmRestarts + GradAccum + GradCkpt
Inference: TTA (5 augmentasi)
```

---

## Persyaratan Sistem

### Minimum (bisa jalan, lambat):
- CPU: Intel Core i5 generasi ke-7 atau setara
- RAM: 8 GB
- Storage: 10 GB kosong
- GPU: Tidak wajib, tapi training bisa 3–6 jam di CPU

### Rekomendasi (untuk ):
- GPU: NVIDIA  (4GB VRAM) atau lebih tinggi
- RAM: 16 GB
- Storage: 20 GB kosong (untuk dataset augmented)
- Driver NVIDIA: ≥ 450.80
- CUDA: 11.8

### Software:
- Python: 3.9 – 3.11 (Python 3.12 belum fully supported oleh beberapa dependency)
- PyTorch: 2.6.0+cu118 (untuk )
- OS: Windows 10/11, Ubuntu 20.04+

---

## Struktur Proyek

```
USADA_SYSTEM/
│
├── dataset_source/          ← ‼ LETAKKAN DATASET ANDA DI SINI
│   ├── Bangle/
│   │   ├── foto_001.jpg
│   │   └── ...
│   ├── Binahong/
│   └── ... (20 folder spesies)
│
├── dataset_augmented/       ← Diisi otomatis oleh augment_pipeline.py
│   ├── train/               ← Foto augmented (×15)
│   ├── val/                 ← Foto asli saja
│   └── test/                ← Foto asli saja
│
├── models/                  ← Hasil training (otomatis dibuat)
│   ├── usada_best_model.pth
│   ├── class_names.json
│   ├── training_history.json
│   ├── eval_report.txt
│   ├── confusion_matrix.png
│   ├── tsne.png
│   └── shap_summary.png
│
├── logs/
│   └── train_log.txt
│
├── static/
│   ├── uploads/             ← Foto yang diunggah user
│   └── results/             ← Output Grad-CAM + SHAP
│
├── templates/
│   └── index.html
│
├── utils/
│   ├── augment_pipeline.py  ← Pipeline augmentasi
│   └── xai.py               ← Grad-CAM, SHAP, t-SNE
│
├── config.py                ← Semua konfigurasi
├── model.py                 ← Arsitektur UsadaVMamba
├── train.py                 ← Training 3 tahap
├── evaluate.py              ← Evaluasi lengkap
├── inference.py             ← Prediksi + XAI
├── app.py                   ← Web app Flask
└── requirements.txt
```

---

## Cara Instalasi

### Langkah 0 — Buat Virtual Environment

Buka terminal di folder proyek (`D:\USADA_SYSTEM`):

```bash
# Buat virtual environment
python -m venv .venv

# Aktifkan (Windows)
.venv\Scripts\activate

# Aktifkan (Linux/Mac)
source .venv/bin/activate
```

Setelah aktif, prompt terminal akan berubah menjadi `(.venv) PS D:\USADA_SYSTEM>`.

---

### Langkah 1 — Install PyTorch dengan CUDA

> ⚠️ WAJIB dilakukan SEBELUM install requirements.txt
> Jangan skip langkah ini — PyTorch dari pip biasa tidak akan mendeteksi GPU.

**Untuk  (sm_61) dengan CUDA 11.8:**

```bash
pip install torch==2.6.0+cu118 torchvision==0.21.0+cu118 --index-url https://download.pytorch.org/whl/cu118
```

**Verifikasi GPU terdeteksi:**

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Tidak ada')"
```

Output yang benar:
```
CUDA: True
GPU: NVIDIA GeForce 
```

Jika output `CUDA: False`, cek driver NVIDIA dengan `nvidia-smi` — driver harus ≥ 450.80.

---

### Langkah 2 — Install Dependencies

```bash
pip install -r requirements.txt
```

Jika ada error per-package, install manual:

```bash
pip install timm==0.9.16
pip install einops==0.7.0
pip install opencv-python==4.9.0.80
pip install Pillow==10.3.0
pip install scikit-image==0.22.0
pip install scikit-learn==1.4.2
pip install numpy==1.26.4
pip install shap==0.45.1
pip install matplotlib==3.8.4
pip install seaborn==0.13.2
pip install Flask==3.0.3
pip install tqdm==4.66.4
pip install pandas==2.2.2
```

---

### Langkah 3 — Siapkan Dataset

Buat folder `dataset_source/` di dalam `USADA_SYSTEM/`, lalu isi dengan subfolder per spesies:

```
dataset_source/
├── Bangle/
│   ├── IMG_001.jpg
│   ├── IMG_002.jpg
│   └── ...
├── Binahong/
│   └── ...
└── (20 spesies total)
```

> ⚠️ Nama folder harus SAMA PERSIS dengan daftar `SPECIES` di `config.py`.
> Contoh: folder bernama `bangle` (huruf kecil) tidak akan dikenali jika config mengharapkan `Bangle`.

---

## Cara Menjalankan Pipeline Lengkap

### Step 1 — Augmentasi Data

```bash
python utils/augment_pipeline.py
```

Yang terjadi:
- Dataset asli dibagi: 70% train / 15% val / 15% test
- Folder `val/` dan `test/` diisi foto asli yang diresize saja (tidak diaugmentasi)
- Folder `train/` diisi foto asli + 15 versi augmentasi per foto
- Dari misalnya 280 foto asli → menjadi ~4.200 foto training

Estimasi waktu: 5–20 menit tergantung jumlah foto.

Output yang diharapkan di terminal:
```
Spesies              Src  Train(aug)   Val  Test
----------------------------------------------------
  Bangle              14         224     2     2
  Binahong            18         288     2     4
  ...
  TOTAL              280        4480    40    40
[SELESAI] Waktu: 180.3 detik
```

---

### Step 2 — Training Model

```bash
python train.py
```

Training berlangsung dalam **3 tahap progressive**:

| Tahap | Epoch | Yang Dilatih | Learning Rate |
|-------|-------|--------------|---------------|
| 1 | 20 | Hanya DSSF + Classifier head | 1e-4 |
| 2 | 15 | Head + DSSF + 50% layer terakhir backbone | 1e-4 |
| 3 | 15 | Semua parameter | 1e-5 |

Estimasi waktu:
- 
- CPU saja: 4–8 jam

Output yang diharapkan:
```
Device: cuda
GPU   : NVIDIA GeForce 
VRAM  : 4.0 GB

=======================================================
  TAHAP 1  |  20 epoch  |  LR=1e-04
=======================================================
  Trainable: 3.21M  |  Total: 28.45M
S1 Ep01/20 | train_loss=2.9871 acc=12.45% | val_loss=2.8234 acc=18.20% | ...
S1 Ep02/20 | train_loss=2.7432 acc=21.30% | val_loss=2.6781 acc=24.50% | ...
  ✓ Best model saved (val_acc=24.50%)
...
```

Model terbaik otomatis disimpan di `models/usada_best_model.pth`.

Jika muncul error `CUDA out of memory`, buka `config.py` dan turunkan batch size:
```python
BATCH_SIZE = 2   # dari 4 ke 2
```

---

### Step 3 — Evaluasi Model

```bash
python evaluate.py
```

Output yang dihasilkan:
- Akurasi overall, precision, recall, F1 per spesies
- `models/confusion_matrix.png` — confusion matrix visual
- `models/tsne.png` — t-SNE plot separabilitas 20 spesies
- `models/shap_summary.png` — SHAP summary per spesies
- `models/eval_report.txt` — laporan teks lengkap

Target metrik untuk publikasi Scopus:
- Overall accuracy: ≥ 95%
- t-SNE silhouette score: ≥ 0.80
- Per-class F1: ≥ 0.90 untuk mayoritas spesies

---

### Step 4 — Jalankan Web App

```bash
python app.py
```

Buka browser: **http://localhost:5000**

Fitur web app:
- Upload foto daun → prediksi spesies dengan TTA
- Confidence score + top-3 prediksi alternatif
- Grad-CAM: heatmap area daun yang mempengaruhi prediksi
- SHAP: attribution map kontribusi pixel (merah = positif, biru = negatif)
- Info nama latin dan khasiat dari Lontar Usada Bali

---

### Step 5 (Opsional) — Prediksi via Command Line

```bash
python inference.py path/ke/foto_daun.jpg
```

Output:
```
=== Hasil Prediksi ===
Spesies   : Binahong
Confidence: 97.34%
TTA       : True
Top-3     :
  1. Binahong — 97.34%
  2. Daun_Komprei — 1.82%
  3. Sembung — 0.84%
Latin     : Anredera cordifolia
Khasiat   : Penyembuh luka, antioksidan
```

---

## Penjelasan Config

File `config.py` adalah pusat kendali seluruh sistem. Parameter penting yang sering perlu disesuaikan:

```python
# Jumlah augmentasi per foto (kurangi jika disk penuh)
AUGMENT_FACTOR = 15      # 15 = default untuk dataset <500 foto

# Ukuran batch per forward pass GPU
BATCH_SIZE = 4           # Turunkan ke 2 jika CUDA out of memory

# Gradient accumulation (jangan ubah sembarangan)
GRAD_ACCUM_STEPS = 8     # Efektif batch = BATCH_SIZE × GRAD_ACCUM_STEPS = 32

# Jumlah epoch per tahap training
EPOCHS_STAGE1 = 20       # Tambah jika val loss masih turun
EPOCHS_STAGE2 = 15
EPOCHS_STAGE3 = 15

# Label smoothing (0 = CrossEntropy biasa, 0.1 = optimal untuk dataset kecil)
LABEL_SMOOTHING = 0.1

# Gradient checkpointing (WAJIB True untuk 4GB VRAM)
USE_GRAD_CKPT = True

# TTA saat inference
TTA_ENABLED = True
TTA_STEPS = 5
```

---

## Upgrade Setelah Dataset Diperbesar

Setelah mengumpulkan minimal 50 foto/spesies (1.000 total):

Di `config.py`:
```python
BATCH_SIZE = 8           # Bisa naik karena lebih banyak variasi data
AUGMENT_FACTOR = 10      # Bisa dikurangi karena data sudah lebih banyak
```

Di `model.py`, ganti dua baris backbone:
```python
# CNN Branch: dari B0 ke B2 (lebih kuat, tapi lebih berat)
"tf_efficientnetv2_b0"  →  "tf_efficientnetv2_b2"

# VMamba: dari Tiny ke Small (depths dan dims lebih besar)
# Di config.py:
VMAMBA_DEPTHS = [2, 2, 27, 2]    # Small config (dari [2,2,9,2])
VMAMBA_DIMS   = [96, 192, 384, 768]  # Tetap sama

# Di DSSF:
DSSF_EMBED_DIM = 768     # Naik dari 512
```

Lalu jalankan ulang pipeline dari Step 1.

---

## Troubleshooting

### `ModuleNotFoundError: No module named 'einops'`
```bash
pip install einops==0.7.0
```

### `RuntimeError: Unknown model (efficientnetv2_b0)`
Di `model.py`, ganti nama model menjadi:
```python
"tf_efficientnetv2_b0"
```

### `ImportError: cannot import name 'SOURCE_DATASET_DIR' from 'config'`
Pastikan di bagian bawah `config.py` sudah ada blok alias lengkap:
```python
SOURCE_DATASET_DIR  = DATASET_SOURCE
DATASET_AUGMENTED   = DATASET_AUG
TRAIN_DIR    = os.path.join(DATASET_AUG, "train")
VAL_DIR      = os.path.join(DATASET_AUG, "val")
TEST_DIR     = os.path.join(DATASET_AUG, "test")
TRAIN_RATIO  = TRAIN_SPLIT
VAL_RATIO    = VAL_SPLIT
TEST_RATIO   = TEST_SPLIT
AUGMENT_SEED = 42
IMAGE_SIZE   = IMG_SIZE
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp", "bmp"}
```

### `CUDA out of memory`
Turunkan batch size di `config.py`:
```python
BATCH_SIZE = 2
```

### `Device: cpu` (GPU tidak terdeteksi)
Reinstall PyTorch dengan CUDA support:
```bash
pip uninstall torch torchvision -y
pip install torch==2.6.0+cu118 torchvision==0.21.0+cu118 --index-url https://download.pytorch.org/whl/cu118
```
Lalu verifikasi: `python -c "import torch; print(torch.cuda.is_available())"`

### `nvidia-smi` tidak dikenali
Driver NVIDIA belum terinstall atau belum ditambahkan ke PATH. Download driver terbaru dari https://www.nvidia.com/drivers dan install ulang.

### Status "Model belum dilatih" di web app
Jalankan pipeline secara berurutan:
```bash
python utils/augment_pipeline.py   # Step 1
python train.py                     # Step 2
python app.py                       # Step 3
```

---

## Referensi Arsitektur

| Komponen | Referensi |
|---|---|
| EfficientNetV2 | Tan & Le (2021), ICML |
| VMamba | Liu et al. (2024), arXiv:2401.13260 |
| Dual-branch SSF (DSSF) | Kontribusi original proyek ini |
| Grad-CAM | Selvaraju et al. (2020), IJCV — DOI: 10.1007/s11263-019-01228-7 |
| SHAP | Lundberg & Lee (2017), NeurIPS |
| t-SNE XAI | Ahmmed et al. (2025), Scientific Reports (LSeTNet) |
| Progressive Fine-Tuning | Hossen et al. (2025), Artificial Intelligence Review |
| Label Smoothing | Szegedy et al. (2016), CVPR |
| Test-Time Augmentation | Shanmugam et al. (2021), NeurIPS Workshop |

---

*Usada Detect v2.0 — Sistem Deteksi Tanaman Obat Bali berbasis Deep Learning*
*Dikembangkan untuk publikasi Scopus Q1/Q2*