# ============================================================
# model.py — Usada Detect  (versi final, )
#
# Riwayat perbaikan:
#   v1 → v2 : for-loop SSM → chunked scan (~50× lebih cepat)
#              patch stride 4→8, depths [2,2,9,2]→[2,2,4,2]
#   v2 → v3 : efficientnetv2_b0 → tf_efficientnetv2_b0
#              (nama yang benar di timm 0.9.x)
# ============================================================

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from einops import repeat
import timm
import config


# ─────────────────────────────────────────────────────────────
# Chunked SSM Scan  — inti optimisasi kecepatan
# ─────────────────────────────────────────────────────────────

def chunked_ssm_scan(dA, dB_u, chunk_size=64):
    """
    Rekuren h_t = dA_t * h_{t-1} + dBu_t  dengan chunked scan.

    Lama : for i in range(L=3136) → lambat di Python
    Baru : for i in range(~13)    → ~50× lebih cepat

    dA, dB_u : (B, L, D, N)
    returns  : (B, L, D, N)
    """
    B, L, D, N = dA.shape

    pad = (chunk_size - L % chunk_size) % chunk_size
    if pad:
        dA   = F.pad(dA,   (0,0,0,0,0,pad))
        dB_u = F.pad(dB_u, (0,0,0,0,0,pad))

    Lp = L + pad
    nc = Lp // chunk_size

    dA_c  = dA.view(B, nc, chunk_size, D, N)
    dBu_c = dB_u.view(B, nc, chunk_size, D, N)

    # Prefix product dA dalam setiap chunk
    dAp = torch.cumprod(dA_c, dim=2)              # (B, nc, cs, D, N)

    # Local hidden states
    norm  = dBu_c / (dAp + 1e-8)
    h_loc = torch.cumsum(norm, dim=2) * dAp       # (B, nc, cs, D, N)

    # Carry hidden state antar chunk
    h_ends  = h_loc[:, :, -1, :, :]               # (B, nc, D, N)
    h_carry = torch.zeros_like(h_ends)
    h_carry[:, 1:] = h_ends[:, :-1]

    # Kontribusi carry ke semua posisi dalam chunk
    h_out = (h_loc + h_carry.unsqueeze(2) * dAp).view(B, Lp, D, N)
    return h_out[:, :L]


# ─────────────────────────────────────────────────────────────
# SS2D — 2D Selective Scan
# ─────────────────────────────────────────────────────────────

class SS2D(nn.Module):
    def __init__(self, d_model, d_state=8, expand=2, chunk_size=64):
        super().__init__()
        self.d_inner    = int(expand * d_model)
        self.d_state    = d_state
        self.dt_rank    = max(1, math.ceil(d_model / 16))
        self.chunk_size = chunk_size

        self.in_proj  = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv2d   = nn.Conv2d(self.d_inner, self.d_inner,
                                   3, padding=1, groups=self.d_inner, bias=True)
        self.act      = nn.SiLU()
        self.x_proj   = nn.Linear(self.d_inner,
                                   self.dt_rank + d_state * 2, bias=False)
        self.dt_proj  = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # Init dt bias
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        ).clamp(min=1e-4)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.dt_proj.bias._no_reinit = True

        A = repeat(torch.arange(1, d_state+1), "n->d n", d=self.d_inner).float()
        self.A_log = nn.Parameter(torch.log(A))
        self.D     = nn.Parameter(torch.ones(self.d_inner))

        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, x):
        # x: (B, H, W, C)
        B, H, W, C = x.shape
        xz        = self.in_proj(x)
        xf, z     = xz.chunk(2, dim=-1)
        xf        = self.act(self.conv2d(xf.permute(0,3,1,2))).permute(0,2,3,1)
        y         = self._scan4(xf, H, W)
        return self.out_norm(self.out_proj(y * F.silu(z)))

    def _scan4(self, x, H, W):
        B    = x.shape[0]
        flat = x.reshape(B, H*W, -1)
        dirs = [
            flat,
            flat.flip(1),
            flat.reshape(B,H,W,-1).permute(0,2,1,3).reshape(B,H*W,-1),
            flat.reshape(B,H,W,-1).permute(0,2,1,3).reshape(B,H*W,-1).flip(1),
        ]
        ys = [self._ssm(d) for d in dirs]
        y  = (
            ys[0]
            + ys[1].flip(1)
            + ys[2].reshape(B,W,H,-1).permute(0,2,1,3).reshape(B,H*W,-1)
            + ys[3].flip(1).reshape(B,W,H,-1).permute(0,2,1,3).reshape(B,H*W,-1)
        ) / 4.0
        return y.reshape(B, H, W, -1)

    def _ssm(self, u):
        B, L, D = u.shape
        A    = -torch.exp(self.A_log.float())
        xdbl = self.x_proj(u)
        dt, Bs, Cs = xdbl.split([self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt  = F.softplus(self.dt_proj(dt)).float()
        Bs  = Bs.float(); Cs = Cs.float(); uf = u.float()
        dA  = torch.exp(torch.einsum("bld,dn->bldn", dt, A))
        dBu = torch.einsum("bld,bln,bld->bldn", dt, Bs, uf)
        h   = chunked_ssm_scan(dA, dBu, self.chunk_size)
        y   = torch.einsum("bldn,bln->bld", h, Cs) + uf * self.D.float()
        return y.to(u.dtype if u.is_floating_point() else y.dtype)


# ─────────────────────────────────────────────────────────────
# VSSBlock
# ─────────────────────────────────────────────────────────────

class VSSBlock(nn.Module):
    def __init__(self, dim, d_state=8, mlp_ratio=4.0, drop=0.0,
                 expand=2, use_ckpt=False):
        super().__init__()
        self.use_ckpt = use_ckpt
        self.norm1    = nn.LayerNorm(dim)
        self.ss2d     = SS2D(d_model=dim, d_state=d_state, expand=expand)
        self.norm2    = nn.LayerNorm(dim)
        h = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, h), nn.GELU(), nn.Dropout(drop),
            nn.Linear(h, dim), nn.Dropout(drop),
        )

    def _fwd(self, x):
        x = x + self.ss2d(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

    def forward(self, x):
        if self.use_ckpt and self.training:
            return checkpoint.checkpoint(self._fwd, x, use_reentrant=False)
        return self._fwd(x)


# ─────────────────────────────────────────────────────────────
# VMambaTiny  (stride=8, L=784)
# ─────────────────────────────────────────────────────────────

class PatchEmbed(nn.Module):
    """stride=8 → 224/8 = 28, L = 784  (vs 3136 dengan stride=4)"""
    def __init__(self, in_ch=3, embed_dim=96):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_ch, embed_dim//2, 3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dim//2), nn.GELU(),
            nn.Conv2d(embed_dim//2, embed_dim//2, 3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dim//2), nn.GELU(),
            nn.Conv2d(embed_dim//2, embed_dim, 3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dim),
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.proj(x)
        B, C, H, W = x.shape
        x = x.permute(0,2,3,1)
        return self.norm(x), H, W


class PatchMerge(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm      = nn.LayerNorm(4*dim)
        self.reduction = nn.Linear(4*dim, 2*dim, bias=False)

    def forward(self, x, H, W):
        B, H, W, C = x.shape
        if H % 2: x = F.pad(x, (0,0,0,0,0,1))
        if W % 2: x = F.pad(x, (0,0,0,1))
        x = torch.cat([x[:,0::2,0::2], x[:,1::2,0::2],
                        x[:,0::2,1::2], x[:,1::2,1::2]], dim=-1)
        return self.reduction(self.norm(x)), H//2, W//2


class VMambaTiny(nn.Module):
    def __init__(self, in_channels=3, depths=None, dims=None,
                 d_state=8, expand=2, use_ckpt=False):
        super().__init__()
        depths = depths or config.VMAMBA_DEPTHS   # [2,2,4,2]
        dims   = dims   or config.VMAMBA_DIMS     # [96,192,384,768]

        self.patch_embed = PatchEmbed(in_channels, dims[0])
        self.stages      = nn.ModuleList()
        self.merges      = nn.ModuleList()

        for i, (d, dim) in enumerate(zip(depths, dims)):
            self.stages.append(nn.ModuleList([
                VSSBlock(dim, d_state, expand=expand, use_ckpt=use_ckpt)
                for _ in range(d)
            ]))
            if i < len(depths)-1:
                self.merges.append(PatchMerge(dim))

        self.norm    = nn.LayerNorm(dims[-1])
        self.out_dim = dims[-1]   # 768
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if hasattr(m, "bias") and m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x):
        x, H, W = self.patch_embed(x)
        for i, stage in enumerate(self.stages):
            for blk in stage:
                x = blk(x)
            if i < len(self.stages)-1:
                x, H, W = self.merges[i](x, H, W)
        return self.norm(x).mean(dim=[1,2])   # (B, 768)


# ─────────────────────────────────────────────────────────────
# DualBranchSSF
# ─────────────────────────────────────────────────────────────

class DualBranchSSF(nn.Module):
    def __init__(self, cnn_dim, vmamba_dim,
                 embed_dim=None, num_heads=None, dropout=0.1):
        super().__init__()
        embed_dim = embed_dim or config.DSSF_EMBED_DIM   # 512
        num_heads = num_heads or config.DSSF_NUM_HEADS   # 8

        self.proj_cnn    = nn.Sequential(
            nn.Linear(cnn_dim,    embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.proj_vmamba = nn.Sequential(
            nn.Linear(vmamba_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.gate        = nn.Sequential(
            nn.Linear(embed_dim*2, embed_dim*2), nn.GELU(),
            nn.Linear(embed_dim*2, embed_dim*2), nn.Sigmoid())
        self.attn        = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.ff          = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim*4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(embed_dim*4, embed_dim), nn.Dropout(dropout))
        self.norm = nn.LayerNorm(embed_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, fc, fv):
        c  = self.proj_cnn(fc)
        v  = self.proj_vmamba(fv)
        g  = self.gate(torch.cat([c, v], dim=-1))
        gc, gv = g.chunk(2, dim=-1)
        fused  = gc*c + gv*v
        fs     = fused.unsqueeze(1)
        ao, _  = self.attn(fs, fs, fs)
        fused  = self.norm(fused + self.drop(ao.squeeze(1)))
        return fused + self.ff(fused)


# ─────────────────────────────────────────────────────────────
# UsadaVMamba — Model utama
# ─────────────────────────────────────────────────────────────

class UsadaVMamba(nn.Module):
    """
    EfficientNetV2-B0 (CNN lokal) + VMamba-Tiny (global SSM)
    → DualBranchSSF → Classifier (20 spesies Usada Bali)
    """

    def __init__(self, num_classes=None, dropout=0.3, use_ckpt=None):
        super().__init__()
        num_classes = num_classes or config.NUM_CLASSES
        use_ckpt    = use_ckpt if use_ckpt is not None else config.USE_GRAD_CKPT

        # ── CNN Branch ──
        # PENTING: nama model yang benar di timm 0.9.x adalah tf_efficientnetv2_b0
        effnet = timm.create_model(
            "tf_efficientnetv2_b0",
            pretrained=True,
            num_classes=0,
            global_pool="avg",
        )
        self.cnn_branch = effnet
        self.cnn_dim    = effnet.num_features   # 1280

        # ── VMamba Branch ──
        self.vmamba     = VMambaTiny(use_ckpt=use_ckpt)
        self.vmamba_dim = self.vmamba.out_dim   # 768

        # ── Fusion ──
        self.dssf = DualBranchSSF(self.cnn_dim, self.vmamba_dim)

        # ── Classifier ──
        E = config.DSSF_EMBED_DIM
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(E, 256), nn.GELU(),
            nn.Dropout(dropout/2),
            nn.Linear(256, num_classes),
        )

        self._freeze_backbone()

    # ── Freeze helpers ─────────────────────────────────────
    def _freeze_backbone(self):
        for p in self.cnn_branch.parameters(): p.requires_grad = False
        for p in self.vmamba.parameters():     p.requires_grad = False
        for p in self.dssf.parameters():       p.requires_grad = True
        for p in self.classifier.parameters(): p.requires_grad = True

    def unfreeze_partial(self, fraction=0.5):
        for branch in [self.cnn_branch, self.vmamba]:
            params = list(branch.parameters())
            n = int(len(params) * fraction)
            for p in params[-n:]: p.requires_grad = True

    def unfreeze_all(self):
        for p in self.parameters(): p.requires_grad = True

    # ── Forward ────────────────────────────────────────────
    def forward(self, x):
        return self.classifier(self.dssf(self.cnn_branch(x), self.vmamba(x)))

    def get_features(self, x):
        with torch.no_grad():
            return self.dssf(self.cnn_branch(x), self.vmamba(x))

    def get_cnn_feature_map(self, x):
        maps = []
        def hook(m, i, o): maps.append(o)
        tgt = None
        for m in self.cnn_branch.modules():
            if isinstance(m, (nn.Conv2d, nn.BatchNorm2d)): tgt = m
        h   = tgt.register_forward_hook(hook)
        out = self.forward(x)
        h.remove()
        return out, maps[0] if maps else None


# ─────────────────────────────────────────────────────────────
# Utility
# ─────────────────────────────────────────────────────────────

def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_M":          f"{total/1e6:.2f}M",
        "trainable_M":      f"{train/1e6:.2f}M",
        "total_params":     total,
        "trainable_params": train,
    }


if __name__ == "__main__":
    import time
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")
    if device.type == "cuda":
        print(f"GPU    : {torch.cuda.get_device_name(0)}")

    model = UsadaVMamba().to(device)
    info  = count_parameters(model)
    print(f"Total     : {info['total_M']}")
    print(f"Trainable : {info['trainable_M']} (stage 1)")

    dummy = torch.randn(4, 3, 224, 224).to(device)
    with torch.no_grad(): _ = model(dummy)   # warmup

    t0 = time.time()
    for _ in range(3):
        with torch.no_grad(): _ = model(dummy)
    if device.type == "cuda": torch.cuda.synchronize()
    per_batch = (time.time()-t0) / 3

    print(f"Waktu/batch (B=4) : {per_batch:.2f}s")
    print(f"Estimasi/epoch    : {per_batch * (4200//4) / 60:.1f} menit")
    print("Sanity check PASSED ✓")