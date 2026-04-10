# ============================================================
# utils/xai.py — Explainable AI
#
# 3 metode XAI (novelty untuk Scopus):
#   1. Grad-CAM  — heatmap area daun yang mempengaruhi prediksi
#   2. SHAP      — GradientExplainer (gantikan LIME)
#                  lebih kuat secara matematis (Shapley values)
#   3. t-SNE     — visualisasi separabilitas fitur antar spesies
# ============================================================

import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image
from torchvision import transforms
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
import shap
import config


# ─────────────────────────────────────────────────────────────
# Transform helpers
# ─────────────────────────────────────────────────────────────

_val_transform = transforms.Compose([
    transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(config.MEAN, config.STD),
])

_inv_normalize = transforms.Normalize(
    mean=[-m / s for m, s in zip(config.MEAN, config.STD)],
    std=[1.0 / s for s in config.STD],
)


def _load_tensor(img_path: str, device) -> torch.Tensor:
    img = Image.open(img_path).convert("RGB")
    return _val_transform(img).unsqueeze(0).to(device)


def _tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Denormalize dan konversi ke PIL."""
    img = _inv_normalize(tensor.squeeze(0).cpu())
    img = img.clamp(0, 1).permute(1, 2, 0).numpy()
    return Image.fromarray((img * 255).astype(np.uint8))


# ─────────────────────────────────────────────────────────────
# 1.  Grad-CAM
# ─────────────────────────────────────────────────────────────

class GradCAM:
    """
    Grad-CAM untuk CNN branch EfficientNetV2-B0.
    Menggunakan forward + backward hook pada layer conv terakhir.
    """

    def __init__(self, model, device):
        self.model  = model
        self.device = device
        self._feats = None
        self._grads = None

    def _find_target_layer(self):
        """Layer conv terakhir di EfficientNetV2-B0."""
        target = None
        for name, module in self.model.cnn_branch.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                target = module
        return target

    def _register_hooks(self, layer):
        def fwd(module, inp, out):
            self._feats = out.detach()

        def bwd(module, grad_in, grad_out):
            self._grads = grad_out[0].detach()

        h_fwd = layer.register_forward_hook(fwd)
        h_bwd = layer.register_full_backward_hook(bwd)
        return h_fwd, h_bwd

    def generate(
        self,
        img_path:   str,
        class_idx:  int = None,
        save_path:  str = None,
        alpha:      float = 0.4,
    ) -> np.ndarray:
        """
        Hasilkan Grad-CAM heatmap.
        Returns: heatmap (H, W, 3) numpy array
        """
        self.model.eval()
        x = _load_tensor(img_path, self.device)
        x.requires_grad = True

        layer    = self._find_target_layer()
        h_f, h_b = self._register_hooks(layer)

        # Forward
        logits = self.model(x)
        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        # Backward
        self.model.zero_grad()
        logits[0, class_idx].backward()

        h_f.remove()
        h_b.remove()

        # Hitung CAM
        weights  = self._grads.mean(dim=[2, 3], keepdim=True)  # (1,C,1,1)
        cam      = (weights * self._feats).sum(dim=1, keepdim=True)  # (1,1,h,w)
        cam      = F.relu(cam)
        cam      = F.interpolate(
            cam, size=(config.IMG_SIZE, config.IMG_SIZE),
            mode="bilinear", align_corners=False
        )
        cam      = cam.squeeze().cpu().numpy()
        cam      = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        # Overlay
        orig_img = np.array(_tensor_to_pil(_val_transform(
            Image.open(img_path).convert("RGB")
        ).unsqueeze(0).squeeze(0)))

        heatmap  = cm.jet(cam)[:, :, :3]
        overlay  = (1 - alpha) * orig_img / 255.0 + alpha * heatmap
        overlay  = np.clip(overlay, 0, 1)

        if save_path:
            plt.imsave(save_path, overlay)

        return overlay


# ─────────────────────────────────────────────────────────────
# 2.  SHAP — GradientExplainer
# ─────────────────────────────────────────────────────────────

class SHAPExplainer:
    """
    SHAP GradientExplainer untuk model hybrid UsadaVMamba.

    Menggunakan gradient-based Shapley value estimation.
    Output: pixel attribution map yang menunjukkan kontribusi
    setiap region gambar terhadap prediksi.

    Keunggulan vs LIME:
      - Berbasis teori game (Shapley values) — konsisten secara matematis
      - Tidak perlu perturbation iteratif (lebih cepat di inference)
      - Lebih stabil pada dataset kecil
    """

    def __init__(self, model, background_dataset, device, n_bg=50):
        """
        model           : UsadaVMamba
        background_dataset : DataLoader atau list tensor background
        n_bg            : jumlah background samples untuk estimasi
        """
        self.model  = model
        self.device = device

        # Siapkan background samples
        bg_tensors = self._sample_background(background_dataset, n_bg)
        self.explainer = shap.GradientExplainer(
            model=self.model,
            data=bg_tensors,
        )

    def _sample_background(self, dataset, n: int) -> torch.Tensor:
        """Ambil n random samples sebagai background."""
        samples = []
        for imgs, _ in dataset:
            samples.append(imgs)
            if len(samples) * imgs.size(0) >= n:
                break
        bg = torch.cat(samples, dim=0)[:n].to(self.device)
        return bg

    def explain(
        self,
        img_path:  str,
        class_idx: int = None,
        save_path: str = None,
    ) -> np.ndarray:
        """
        Hasilkan SHAP attribution map.
        Returns: attribution (H, W) numpy array [-1, 1]
        """
        self.model.eval()
        x = _load_tensor(img_path, self.device)

        # SHAP values shape: (1, 3, H, W) per class
        shap_values = self.explainer.shap_values(x)  # list of arrays

        if class_idx is None:
            with torch.no_grad():
                logits = self.model(x)
            class_idx = logits.argmax(dim=1).item()

        # shap_values[class_idx]: (1, 3, H, W)
        sv = shap_values[class_idx][0]       # (3, H, W)
        attribution = sv.mean(axis=0)        # (H, W) — rata-rata channel

        # Normalisasi
        vmax = np.abs(attribution).max()
        attribution = attribution / (vmax + 1e-8)

        if save_path:
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))

            # Original image
            orig = _tensor_to_pil(x.squeeze(0).cpu())
            axes[0].imshow(orig)
            axes[0].set_title("Input", fontsize=12)
            axes[0].axis("off")

            # SHAP attribution
            img_ax = axes[1].imshow(
                attribution,
                cmap="RdBu_r",
                vmin=-1, vmax=1,
            )
            axes[1].set_title(
                "SHAP attribution\n(biru = negatif, merah = positif)",
                fontsize=11
            )
            axes[1].axis("off")
            plt.colorbar(img_ax, ax=axes[1], fraction=0.046, pad=0.04)
            plt.tight_layout()
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            plt.close()

        return attribution

    def summary_plot(
        self,
        loader,
        class_names: list,
        save_path:   str,
        n_samples:   int = 100,
    ):
        """
        SHAP summary plot untuk semua kelas.
        Menunjukkan distribusi SHAP values per spesies.
        """
        all_shap, all_feats = [], []
        n = 0

        self.model.eval()
        for imgs, labels in loader:
            imgs = imgs.to(self.device)
            shap_vals = self.explainer.shap_values(imgs)
            # Ambil mean absolute SHAP per sample
            for i in range(imgs.size(0)):
                sv_mean = np.array([
                    np.abs(shap_vals[c][i]).mean()
                    for c in range(len(class_names))
                ])
                all_shap.append(sv_mean)
                n += 1
            if n >= n_samples:
                break

        shap_matrix = np.array(all_shap)   # (N, num_classes)

        fig, ax = plt.subplots(figsize=(10, 7))
        im = ax.imshow(shap_matrix.T, aspect="auto", cmap="hot_r")
        ax.set_yticks(range(len(class_names)))
        ax.set_yticklabels(class_names, fontsize=9)
        ax.set_xlabel("Sample index")
        ax.set_title("SHAP Mean |Value| per Spesies", fontsize=13)
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"SHAP summary plot disimpan: {save_path}")


# ─────────────────────────────────────────────────────────────
# 3.  t-SNE Feature Visualization
# ─────────────────────────────────────────────────────────────

def visualize_tsne(
    model,
    loader,
    class_names: list,
    save_path:   str,
    device,
    n_samples:   int = 500,
    perplexity:  int = 30,
    print_score: bool = True,
) -> float:
    """
    t-SNE dari fused feature (output DSSF) antar 20 spesies.
    Returns: silhouette score (target ≥ 0.87 sesuai LSeTNet)
    """
    model.eval()
    all_feats, all_labels = [], []
    n = 0

    with torch.no_grad():
        for imgs, labels in loader:
            imgs   = imgs.to(device)
            feats  = model.get_features(imgs)           # (B, 512)
            all_feats.append(feats.cpu().numpy())
            all_labels.append(labels.numpy())
            n += imgs.size(0)
            if n >= n_samples:
                break

    feats  = np.concatenate(all_feats,  axis=0)[:n_samples]
    labels = np.concatenate(all_labels, axis=0)[:n_samples]

    # t-SNE
    tsne   = TSNE(n_components=2, perplexity=perplexity,
                  random_state=42, n_iter=1000)
    emb    = tsne.fit_transform(feats)   # (N, 2)

    # Silhouette score
    sil = silhouette_score(feats, labels)
    if print_score:
        print(f"t-SNE silhouette score: {sil:.4f}  (target ≥ 0.87)")

    # Plot
    cmap   = plt.cm.get_cmap("tab20", len(class_names))
    fig, ax = plt.subplots(figsize=(12, 10))

    for cls_idx, name in enumerate(class_names):
        mask = labels == cls_idx
        ax.scatter(
            emb[mask, 0], emb[mask, 1],
            c=[cmap(cls_idx)],
            label=name, s=25, alpha=0.8, edgecolors="none"
        )

    ax.set_title(
        f"t-SNE — Usada Detect (20 spesies)\n"
        f"Silhouette score: {sil:.4f}",
        fontsize=13
    )
    ax.legend(
        bbox_to_anchor=(1.01, 1), loc="upper left",
        fontsize=8, framealpha=0.7
    )
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"t-SNE plot disimpan: {save_path}")
    return sil