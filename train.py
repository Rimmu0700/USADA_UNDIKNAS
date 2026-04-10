# ============================================================
# train.py — Training 3 Tahap Progressive Fine-Tuning
#
# Kompatibel dengan: PyTorch 2.6.0+cu118 ()
# API yang dipakai: torch.amp (bukan torch.cuda.amp yang deprecated)
# ============================================================

import os, json, time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

import config
from model import UsadaVMamba, count_parameters

os.makedirs(config.MODEL_DIR, exist_ok=True)
os.makedirs(config.LOG_DIR,   exist_ok=True)


# ─────────────────────────────────────────────────────────────
# Loss dengan Label Smoothing
# ─────────────────────────────────────────────────────────────

class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, pred, target):
        n  = pred.size(1)
        lp = F.log_softmax(pred, dim=1)
        with torch.no_grad():
            sl = torch.full_like(lp, self.smoothing / (n - 1))
            sl.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
        return -(sl * lp).sum(1).mean()


# ─────────────────────────────────────────────────────────────
# Transforms
# ─────────────────────────────────────────────────────────────

def get_transforms():
    tr = transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(config.MEAN, config.STD),
    ])
    vl = transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(config.MEAN, config.STD),
    ])
    return tr, vl


# ─────────────────────────────────────────────────────────────
# Training / eval loop
# ─────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion,
                    device, accum_steps, scaler=None):
    model.train()
    total_loss = correct = total = 0
    optimizer.zero_grad()

    for step, (imgs, labels) in enumerate(tqdm(loader, leave=False, desc="  train")):
        imgs, labels = imgs.to(device), labels.to(device)

        if scaler is not None:
            # torch.amp.autocast — API baru, tidak ada FutureWarning
            with torch.amp.autocast(device_type="cuda"):
                logits = model(imgs)
                loss   = criterion(logits, labels) / accum_steps
            scaler.scale(loss).backward()
        else:
            logits = model(imgs)
            loss   = criterion(logits, labels) / accum_steps
            loss.backward()

        total_loss += loss.item() * accum_steps
        correct    += (logits.argmax(1) == labels).sum().item()
        total      += labels.size(0)

        if (step + 1) % accum_steps == 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            optimizer.zero_grad()

    return total_loss / len(loader), correct / total


def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = correct = total = 0
    with torch.no_grad():
        for imgs, labels in tqdm(loader, leave=False, desc="  val  "):
            imgs, labels = imgs.to(device), labels.to(device)
            logits      = model(imgs)
            total_loss += criterion(logits, labels).item()
            correct    += (logits.argmax(1) == labels).sum().item()
            total      += labels.size(0)
    return total_loss / len(loader), correct / total


# ─────────────────────────────────────────────────────────────
# Satu tahap training
# ─────────────────────────────────────────────────────────────

def run_stage(stage_num, model, train_loader, val_loader,
              epochs, lr, device, history, log_file):
    print(f"\n{'='*60}")
    print(f"  TAHAP {stage_num}  |  {epochs} epoch  |  LR={lr:.1e}")
    info = count_parameters(model)
    print(f"  Trainable: {info['trainable_M']}  Total: {info['total_M']}")
    print(f"{'='*60}")

    criterion = LabelSmoothingCrossEntropy(config.LABEL_SMOOTHING).to(device)
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=config.WEIGHT_DECAY
    )
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=config.T_MAX, eta_min=config.ETA_MIN
    )

    # GradScaler — API baru (torch.amp bukan torch.cuda.amp)
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    best_val = 0.0

    for epoch in range(1, epochs+1):
        t0 = time.time()
        tl, ta = train_one_epoch(model, train_loader, optimizer, criterion,
                                  device, config.GRAD_ACCUM_STEPS, scaler)
        vl, va = eval_epoch(model, val_loader, criterion, device)
        scheduler.step(epoch)
        elapsed = time.time() - t0

        log = (f"S{stage_num} Ep{epoch:02d}/{epochs} | "
               f"train={tl:.4f}/{ta*100:.2f}% | "
               f"val={vl:.4f}/{va*100:.2f}% | "
               f"LR={scheduler.get_last_lr()[0]:.2e} | {elapsed:.0f}s")
        print(log)
        log_file.write(log + "\n"); log_file.flush()

        for k, v in zip(
            ["stage","epoch","train_loss","train_acc","val_loss","val_acc"],
            [stage_num, epoch, round(tl,4), round(ta,4), round(vl,4), round(va,4)]
        ):
            history[k].append(v)

        if va > best_val:
            best_val = va
            torch.save(
                {k: v.cpu().clone() for k,v in model.state_dict().items()},
                config.MODEL_PATH
            )
            print(f"  ✓ Best saved  val={va*100:.2f}%")

    return best_val


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def main():
    device = config.DEVICE
    print(f"Device : {device}")
    if device.type == "cuda":
        print(f"GPU    : {torch.cuda.get_device_name(0)}")
        print(f"VRAM   : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
    else:
        print("⚠ CUDA tidak terdeteksi — training di CPU akan SANGAT lambat!")
        print("  Pastikan torch CUDA sudah terinstall:")
        print("  pip install torch==2.6.0+cu118 torchvision==0.21.0+cu118 "
              "--index-url https://download.pytorch.org/whl/cu118")

    train_tf, val_tf = get_transforms()
    train_set = datasets.ImageFolder(
        os.path.join(config.DATASET_AUG, "train"), transform=train_tf)
    val_set   = datasets.ImageFolder(
        os.path.join(config.DATASET_AUG, "val"),   transform=val_tf)

    train_loader = DataLoader(
        train_set, batch_size=config.BATCH_SIZE, shuffle=True,
        num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY,
        drop_last=True)
    val_loader   = DataLoader(
        val_set, batch_size=config.BATCH_SIZE*2, shuffle=False,
        num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY)

    with open(config.CLASS_NAMES_PATH, "w") as f:
        json.dump(train_set.classes, f, indent=2)
    print(f"Classes ({len(train_set.classes)}): {train_set.classes}")

    model   = UsadaVMamba().to(device)
    history = {k: [] for k in
               ["stage","epoch","train_loss","train_acc","val_loss","val_acc"]}

    log_path = os.path.join(config.LOG_DIR, "train_log.txt")
    with open(log_path, "w") as lf:
        # Tahap 1: hanya DSSF + classifier
        model._freeze_backbone()
        run_stage(1, model, train_loader, val_loader,
                  config.EPOCHS_STAGE1, config.LR, device, history, lf)

        # Tahap 2: + 50% backbone
        model.unfreeze_partial(0.5)
        run_stage(2, model, train_loader, val_loader,
                  config.EPOCHS_STAGE2, config.LR, device, history, lf)

        # Tahap 3: semua parameter
        model.unfreeze_all()
        run_stage(3, model, train_loader, val_loader,
                  config.EPOCHS_STAGE3, config.LR_BACKBONE, device, history, lf)

    with open(config.HISTORY_PATH, "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n✓ Training selesai. Model: {config.MODEL_PATH}")


if __name__ == "__main__":
    main()