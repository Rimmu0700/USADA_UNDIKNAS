# ============================================================
# inference.py — Prediksi + TTA + XAI
#
# Perubahan dari versi lama:
#   + predict_with_tta()  — Test-Time Augmentation
#   + explain_shap()      — SHAP explanation
#   + Grad-CAM tetap ada
# ============================================================

import os, json
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision import transforms

import config
from model import UsadaVMamba
from utils.xai import GradCAM, SHAPExplainer


# ─────────────────────────────────────────────────────────────
# Load model
# ─────────────────────────────────────────────────────────────

def load_model(model_path: str = None, device=None) -> UsadaVMamba:
    device     = device or config.DEVICE
    model_path = model_path or config.MODEL_PATH

    model = UsadaVMamba()
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    print(f"Model dimuat dari: {model_path}")
    return model


def load_class_names(path: str = None) -> list:
    path = path or config.CLASS_NAMES_PATH
    with open(path) as f:
        return json.load(f)


# ─────────────────────────────────────────────────────────────
# Transform: standar dan TTA variants
# ─────────────────────────────────────────────────────────────

_base_transform = transforms.Compose([
    transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(config.MEAN, config.STD),
])


def _get_tta_transforms() -> list:
    """
    5 augmentasi berbeda untuk Test-Time Augmentation.
    Setiap foto diproses dengan 5 cara, prediksi dirata-ratakan.
    """
    size = config.IMG_SIZE
    return [
        # 1. Original (center crop)
        transforms.Compose([
            transforms.Resize((size + 20, size + 20)),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(config.MEAN, config.STD),
        ]),
        # 2. Horizontal flip
        transforms.Compose([
            transforms.Resize((size, size)),
            transforms.RandomHorizontalFlip(p=1.0),
            transforms.ToTensor(),
            transforms.Normalize(config.MEAN, config.STD),
        ]),
        # 3. Sedikit brightness lebih
        transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ColorJitter(brightness=(1.1, 1.2)),
            transforms.ToTensor(),
            transforms.Normalize(config.MEAN, config.STD),
        ]),
        # 4. Sedikit rotate
        transforms.Compose([
            transforms.Resize((size, size)),
            transforms.RandomRotation(degrees=(10, 10)),
            transforms.ToTensor(),
            transforms.Normalize(config.MEAN, config.STD),
        ]),
        # 5. Zoom in ringan
        transforms.Compose([
            transforms.Resize((int(size * 1.15), int(size * 1.15))),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(config.MEAN, config.STD),
        ]),
    ]


# ─────────────────────────────────────────────────────────────
# Prediksi tanpa TTA (cepat)
# ─────────────────────────────────────────────────────────────

def predict_single(
    model:      UsadaVMamba,
    img_path:   str,
    device,
) -> dict:
    """
    Prediksi cepat tanpa TTA.
    Returns: {class, confidence, top3}
    """
    img  = Image.open(img_path).convert("RGB")
    x    = _base_transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs  = F.softmax(logits, dim=1)[0]

    top3_idx  = probs.topk(3).indices.tolist()
    top3_prob = probs.topk(3).values.tolist()

    return {
        "class_idx":   top3_idx[0],
        "confidence":  round(top3_prob[0] * 100, 2),
        "top3":        [
            {"rank": i+1, "class_idx": idx, "confidence": round(p*100, 2)}
            for i, (idx, p) in enumerate(zip(top3_idx, top3_prob))
        ],
    }


# ─────────────────────────────────────────────────────────────
# Prediksi dengan TTA (lebih akurat)
# ─────────────────────────────────────────────────────────────

def predict_with_tta(
    model:    UsadaVMamba,
    img_path: str,
    device,
    enabled:  bool = None,
) -> dict:
    """
    Test-Time Augmentation: rata-ratakan softmax dari 5 augmentasi.

    Meningkatkan akurasi 1–2% tanpa training ulang.
    Cocok untuk foto yang sedikit berbeda sudut/cahaya dari training set.
    """
    enabled = enabled if enabled is not None else config.TTA_ENABLED

    if not enabled:
        return predict_single(model, img_path, device)

    img       = Image.open(img_path).convert("RGB")
    tta_tfs   = _get_tta_transforms()
    all_probs = []

    model.eval()
    with torch.no_grad():
        for tf in tta_tfs:
            x    = tf(img).unsqueeze(0).to(device)
            logits = model(x)
            probs  = F.softmax(logits, dim=1)[0]
            all_probs.append(probs.cpu())

    # Rata-ratakan probabilitas dari semua augmentasi
    avg_probs = torch.stack(all_probs).mean(dim=0)   # (num_classes,)

    top3_idx  = avg_probs.topk(3).indices.tolist()
    top3_prob = avg_probs.topk(3).values.tolist()

    return {
        "class_idx":  top3_idx[0],
        "confidence": round(top3_prob[0] * 100, 2),
        "tta_used":   True,
        "n_augments": len(tta_tfs),
        "top3":       [
            {"rank": i+1, "class_idx": idx, "confidence": round(p*100, 2)}
            for i, (idx, p) in enumerate(zip(top3_idx, top3_prob))
        ],
    }


# ─────────────────────────────────────────────────────────────
# Full inference + XAI
# ─────────────────────────────────────────────────────────────

def run_inference_with_xai(
    img_path:    str,
    model_path:  str = None,
    bg_loader    = None,    # DataLoader untuk background SHAP
    save_dir:    str = None,
) -> dict:
    """
    Prediksi lengkap + generate semua XAI (Grad-CAM, SHAP).

    bg_loader: DataLoader kecil dari val/test set (≥50 samples)
               Dibutuhkan untuk SHAP GradientExplainer.
               Jika None, SHAP dilewati.
    """
    save_dir = save_dir or config.STATIC_RESULT
    os.makedirs(save_dir, exist_ok=True)

    device = config.DEVICE
    model  = load_model(model_path, device)

    # Prediksi dengan TTA
    result = predict_with_tta(model, img_path, device)

    class_names = load_class_names()
    pred_name   = class_names[result["class_idx"]]
    result["class_name"] = pred_name
    result["species_info"] = config.SPECIES_INFO.get(pred_name, {})

    # Grad-CAM
    basename     = os.path.splitext(os.path.basename(img_path))[0]
    gradcam_path = os.path.join(save_dir, f"{basename}_gradcam.jpg")
    gradcam      = GradCAM(model, device)
    gradcam.generate(
        img_path, class_idx=result["class_idx"], save_path=gradcam_path
    )
    result["gradcam_path"] = gradcam_path

    # SHAP (jika background loader tersedia)
    if bg_loader is not None:
        shap_path = os.path.join(save_dir, f"{basename}_shap.jpg")
        explainer = SHAPExplainer(model, bg_loader, device)
        explainer.explain(
            img_path, class_idx=result["class_idx"], save_path=shap_path
        )
        result["shap_path"] = shap_path

    return result


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python inference.py <path_to_image>")
        sys.exit(1)

    res = run_inference_with_xai(sys.argv[1])
    print(f"\n=== Hasil Prediksi ===")
    print(f"Spesies   : {res['class_name']}")
    print(f"Confidence: {res['confidence']}%")
    print(f"TTA       : {res.get('tta_used', False)}")
    print(f"Top-3     :")
    names = load_class_names()
    for t in res["top3"]:
        print(f"  {t['rank']}. {names[t['class_idx']]} — {t['confidence']}%")
    if "species_info" in res:
        info = res["species_info"]
        print(f"Latin     : {info.get('latin','')}")
        print(f"Khasiat   : {info.get('khasiat','')}")