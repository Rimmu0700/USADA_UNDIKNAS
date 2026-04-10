# ============================================================
# app.py — Web App Usada Detect
# Menampilkan: prediksi TTA + Grad-CAM + SHAP + info khasiat
# ============================================================

import os, json, uuid
from flask import Flask, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename
from torch.utils.data import DataLoader
from torchvision import datasets

import config
from inference import load_model, load_class_names, predict_with_tta
from utils.xai import GradCAM, SHAPExplainer

# ── Inisialisasi Flask ─────────────────────────────────────
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024   # 16MB max upload

os.makedirs(config.STATIC_UPLOAD, exist_ok=True)
os.makedirs(config.STATIC_RESULT, exist_ok=True)

ALLOWED_EXT = {"jpg", "jpeg", "png", "webp"}

# ── Lazy load model (diload saat request pertama) ──────────
_model        = None
_class_names  = None
_shap_explainer = None
_device       = config.DEVICE


def _get_model():
    global _model, _class_names
    if _model is None:
        if not os.path.exists(config.MODEL_PATH):
            return None, None
        _model       = load_model(device=_device)
        _class_names = load_class_names()
    return _model, _class_names


def _get_shap_explainer(model):
    """
    SHAP explainer membutuhkan background samples dari val set.
    Diinisialisasi sekali saat pertama dibutuhkan.
    """
    global _shap_explainer
    if _shap_explainer is None:
        val_dir = os.path.join(config.DATASET_AUG, "val")
        if not os.path.exists(val_dir):
            return None
        from torchvision import transforms
        tf  = transforms.Compose([
            transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(config.MEAN, config.STD),
        ])
        val_set = datasets.ImageFolder(val_dir, transform=tf)
        bg_loader = DataLoader(
            val_set, batch_size=8, shuffle=True,
            num_workers=0   # Flask pakai main thread
        )
        _shap_explainer = SHAPExplainer(model, bg_loader, _device, n_bg=50)
    return _shap_explainer


def _allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


# ── Routes ─────────────────────────────────────────────────

@app.route("/")
def index():
    model, _ = _get_model()
    model_ready = model is not None
    return render_template("index.html", model_ready=model_ready)


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "Tidak ada file yang diupload"}), 400

    file = request.files["file"]
    if not file or not _allowed_file(file.filename):
        return jsonify({"error": "Format file tidak didukung (jpg/png/webp)"}), 400

    model, class_names = _get_model()
    if model is None:
        return jsonify({
            "error": "Model belum dilatih. Jalankan augment_pipeline.py → train.py terlebih dahulu."
        }), 503

    # Simpan file upload
    ext       = file.filename.rsplit(".", 1)[1].lower()
    fname     = f"{uuid.uuid4().hex}.{ext}"
    img_path  = os.path.join(config.STATIC_UPLOAD, fname)
    file.save(img_path)

    try:
        # Prediksi dengan TTA
        result = predict_with_tta(model, img_path, _device)

        pred_idx  = result["class_idx"]
        pred_name = class_names[pred_idx]
        info      = config.SPECIES_INFO.get(pred_name, {})

        # Grad-CAM
        basename     = fname.rsplit(".", 1)[0]
        gradcam_file = f"{basename}_gradcam.jpg"
        gradcam_path = os.path.join(config.STATIC_RESULT, gradcam_file)
        gc = GradCAM(model, _device)
        gc.generate(img_path, class_idx=pred_idx, save_path=gradcam_path)

        # SHAP
        shap_file = None
        try:
            explainer = _get_shap_explainer(model)
            if explainer:
                shap_file = f"{basename}_shap.jpg"
                shap_path = os.path.join(config.STATIC_RESULT, shap_file)
                explainer.explain(img_path, class_idx=pred_idx, save_path=shap_path)
        except Exception as e:
            print(f"[SHAP warning] {e}")

        # Format top-3 untuk response
        top3 = []
        for t in result["top3"]:
            top3.append({
                "rank":       t["rank"],
                "name":       class_names[t["class_idx"]],
                "confidence": t["confidence"],
                "latin":      config.SPECIES_INFO.get(class_names[t["class_idx"]], {}).get("latin", ""),
            })

        response = {
            "status":         "ok",
            "class_name":     pred_name,
            "confidence":     result["confidence"],
            "latin":          info.get("latin", ""),
            "khasiat":        info.get("khasiat", ""),
            "tta_used":       result.get("tta_used", False),
            "top3":           top3,
            "gradcam_url":    f"/static/results/{gradcam_file}",
            "shap_url":       f"/static/results/{shap_file}" if shap_file else None,
            "uploaded_url":   f"/static/uploads/{fname}",
        }
        return jsonify(response)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/static/uploads/<filename>")
def serve_upload(filename):
    return send_from_directory(config.STATIC_UPLOAD, filename)


@app.route("/static/results/<filename>")
def serve_result(filename):
    return send_from_directory(config.STATIC_RESULT, filename)


@app.route("/health")
def health():
    model, names = _get_model()
    return jsonify({
        "status":       "ok",
        "model_loaded": model is not None,
        "n_classes":    len(names) if names else 0,
        "device":       str(_device),
    })


if __name__ == "__main__":
    print("Usada Detect — Web App")
    print(f"Model path: {config.MODEL_PATH}")
    app.run(debug=False, host="0.0.0.0", port=5000)